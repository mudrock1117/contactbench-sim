"""Read-only A3/R4 full training-step performance profiler.

This module deliberately does not change the production trainer.  Run each
variant in a separate process so model construction, compilation, allocator
state, and checkpoint restoration are isolated.
"""
from __future__ import annotations

import argparse
import contextlib
import dataclasses
import functools
import importlib.util
import json
from pathlib import Path
import sys
import time

from .official import activate_openpi

_OPENPI_ROOT = activate_openpi()

import flax.nnx as nnx
from flax import traverse_util
import jax
import jax.numpy as jnp
import numpy as np

from openpi.models import pi0 as _pi0
from openpi.training import data_loader as _data_loader
from openpi.training import sharding

from .config import install_dataset_factory, make_config
from .progress_memory import STATE_CONTRACT_QUALIFIED31
from .temporal_model import TemporalPi05, inject_last_valid_token


_VARIANTS = ("a3", "r4_stop_gradient", "r4_normal")
_PROFILE_STAGE = "module_import"
_PROFILE_VARIANT = "unknown"


def _numeric_value(value):
    if isinstance(value, nnx.VariableState):
        value = value.value
    if value is None or not hasattr(value, "shape") or not hasattr(value, "dtype"):
        return None
    return value


def _state_inventory(state):
    """Return numeric tensor counts/bytes without treating None slots as tensors."""
    pure = state.to_pure_dict() if hasattr(state, "to_pure_dict") else state
    flat = traverse_util.flatten_dict(pure, sep="/")
    paths = []
    count = 0
    size_bytes = 0
    structural_none = []
    for path, leaf in sorted(flat.items()):
        value = _numeric_value(leaf)
        if value is None:
            raw = leaf.value if isinstance(leaf, nnx.VariableState) else leaf
            if raw is None:
                structural_none.append(path)
            continue
        paths.append(path)
        count += int(np.prod(value.shape))
        size_bytes += int(np.prod(value.shape)) * int(np.dtype(value.dtype).itemsize)
    return {
        "numeric_leaf_count": len(paths),
        "parameter_count": count,
        "bytes": size_bytes,
        "paths": paths,
        "structural_none_paths": structural_none,
    }


def _tree_array_bytes(tree):
    count = 0
    size_bytes = 0
    leaves = 0
    for leaf in jax.tree.leaves(tree):
        value = _numeric_value(leaf)
        if value is None:
            continue
        leaves += 1
        count += int(np.prod(value.shape))
        size_bytes += int(np.prod(value.shape)) * int(np.dtype(value.dtype).itemsize)
    return {"numeric_leaf_count": leaves, "element_count": count, "bytes": size_bytes}


def _jsonable(value):
    if value is None or isinstance(value, (str, bool, int, float)):
        return value
    if dataclasses.is_dataclass(value):
        return _jsonable(dataclasses.asdict(value))
    if isinstance(value, dict):
        return {str(key): _jsonable(item) for key, item in value.items()}
    if isinstance(value, (tuple, list)):
        return [_jsonable(item) for item in value]
    if hasattr(value, "_asdict"):
        return _jsonable(value._asdict())
    if hasattr(value, "__dict__"):
        return _jsonable(vars(value))
    if isinstance(value, np.generic):
        return value.item()
    return str(value)


def _timing_summary(samples):
    values = np.asarray(samples, dtype=np.float64)
    return {
        "count": int(values.size),
        "mean_s": float(values.mean()),
        "median_s": float(np.median(values)),
        "min_s": float(values.min()),
        "max_s": float(values.max()),
    }


@contextlib.contextmanager
def _diagnostic_stop_gradient(variant):
    """Patch only this profiler process; production TemporalPi05 is unchanged."""
    if variant != "r4_stop_gradient":
        yield
        return

    original = TemporalPi05.embed_prefix

    def embed_prefix_stop_gradient(self, obs):
        tokens, input_mask, ar_mask = _pi0.Pi0.embed_prefix(self, obs)
        if obs.temporal_history is None:
            raise ValueError("R4 stop-gradient profile requires temporal_history")
        injection = self.history_output_projection(
            self.encode_history(obs.temporal_history))
        injection = jax.lax.stop_gradient(injection)
        return (
            inject_last_valid_token(tokens, input_mask, injection),
            input_mask,
            ar_mask,
        )

    TemporalPi05.embed_prefix = embed_prefix_stop_gradient
    try:
        yield
    finally:
        TemporalPi05.embed_prefix = original


def _load_upstream_train_module():
    path = Path(_OPENPI_ROOT) / "scripts" / "train.py"
    spec = importlib.util.spec_from_file_location(
        "_contactbench_profile_openpi_train", path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot load pinned OpenPI trainer from {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _compressed_exception(exc, limit=1200):
    message = " ".join(str(exc).split())
    if len(message) > limit:
        message = message[:limit] + "...<truncated>"
    return {"type": type(exc).__name__, "message": message}


def _optional_compile_analysis(ptrain_step, train_rng, state, batch, mesh):
    """Best-effort HLO analysis; production itself never explicitly lowers."""
    try:
        with sharding.set_mesh(mesh):
            started = time.perf_counter()
            lowered = ptrain_step.lower(train_rng, state, batch)
            lower_s = time.perf_counter() - started
            hlo_text_bytes = len(lowered.as_text().encode("utf-8"))
            started = time.perf_counter()
            compiled = lowered.compile()
            compile_s = time.perf_counter() - started
        try:
            cost_analysis = _jsonable(compiled.cost_analysis())
        except Exception as exc:
            cost_analysis = {
                "unavailable": True,
                "error": _compressed_exception(exc),
            }
        return {
            "available": True,
            "lower_s": float(lower_s),
            "compile_s": float(compile_s),
            "hlo_text_bytes": int(hlo_text_bytes),
            "memory_analysis": _jsonable(compiled.memory_analysis()),
            "cost_analysis": cost_analysis,
            "error": None,
        }
    except Exception as exc:
        return {
            "available": False,
            "lower_s": None,
            "compile_s": None,
            "hlo_text_bytes": None,
            "memory_analysis": None,
            "cost_analysis": None,
            "error": _compressed_exception(exc),
        }


def _production_step(ptrain_step, train_rng, state, batch, mesh):
    """Execute exactly like upstream train.py; failures are intentionally fatal."""
    with sharding.set_mesh(mesh):
        new_state, info = ptrain_step(train_rng, state, batch)
    jax.block_until_ready((new_state, info))
    return new_state, info


def _concise_failure(exc):
    # Typeguard/JAX can include the entire TrainState repr in an exception.
    # Preserve the exception class and message while bounding terminal output.
    compressed = _compressed_exception(exc)
    message = compressed["message"]
    return {
        "event": "full_step_profile_failed",
        "variant": _PROFILE_VARIANT,
        "stage": _PROFILE_STAGE,
        "exception_type": type(exc).__name__,
        "exception_message": message,
    }


def _make_parser():
    parser = argparse.ArgumentParser(
        description="Profile one isolated A3/R4 full training-step variant")
    parser.add_argument("--variant", choices=_VARIANTS, required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--data", required=True)
    parser.add_argument("--split-manifest", required=True)
    parser.add_argument("--model-root", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--warmup-steps", type=int, default=3)
    parser.add_argument("--measure-steps", type=int, default=30)
    parser.add_argument("--seed", type=int, default=0)
    return parser


def main(argv=None):
    global _PROFILE_STAGE, _PROFILE_VARIANT
    _PROFILE_STAGE = "argument_parse"
    args = _make_parser().parse_args(argv)
    _PROFILE_VARIANT = args.variant
    if args.batch_size <= 0 or args.warmup_steps < 1 or args.measure_steps < 1:
        raise ValueError("batch-size/measure-steps must be positive; warmup-steps >= 1")

    temporal = args.variant != "a3"
    _PROFILE_STAGE = "config"
    with _diagnostic_stop_gradient(args.variant):
        config = install_dataset_factory(make_config(
            "paper_lora",
            exp_name=f"_diagnostic_full_step_{args.variant}",
            data_path=args.data,
            model_root=args.model_root,
            resume=False,
            overwrite=False,
            task="tighten_screw_with_allen_key_from_table",
            split_manifest=args.split_manifest,
            policy_hz=24,
            batch_size=args.batch_size,
            num_train_steps=max(2, args.warmup_steps + args.measure_steps),
            num_workers=4,
            save_interval=max(2, args.warmup_steps + args.measure_steps),
            log_interval=max(2, args.warmup_steps + args.measure_steps),
            state_contract=STATE_CONTRACT_QUALIFIED31,
            warm_start_checkpoint=args.checkpoint,
            temporal_history=temporal,
        ))

        _PROFILE_STAGE = "init"
        upstream = _load_upstream_train_module()
        rng = jax.random.key(args.seed)
        train_rng, init_rng = jax.random.split(rng)
        mesh = sharding.make_mesh(config.fsdp_devices)
        data_sharding = jax.sharding.NamedSharding(
            mesh, jax.sharding.PartitionSpec(sharding.DATA_AXIS))
        replicated = jax.sharding.NamedSharding(
            mesh, jax.sharding.PartitionSpec())

        loader = _data_loader.create_data_loader(
            config, sharding=data_sharding, shuffle=True)
        iterator = iter(loader)
        first_batch = next(iterator)
        state, state_sharding = upstream.init_train_state(
            config, init_rng, mesh, resume=False)
        jax.block_until_ready(state)

        total_inventory = _state_inventory(state.params)
        trainable_state = state.params.filter(config.trainable_filter)
        trainable_inventory = _state_inventory(trainable_state)
        frozen_inventory = _state_inventory(
            state.params.filter(config.freeze_filter))
        optimizer_inventory = _tree_array_bytes(state.opt_state)

        ptrain_step = jax.jit(
            functools.partial(upstream.train_step, config),
            in_shardings=(replicated, state_sharding, data_sharding),
            out_shardings=(state_sharding, replicated),
            donate_argnums=(1,),
        )

        _PROFILE_STAGE = "optional_compile_analysis"
        compile_analysis = _optional_compile_analysis(
            ptrain_step, train_rng, state, first_batch, mesh)

        step_times = []
        data_times = []
        full_times = []
        batch = first_batch
        for index in range(args.warmup_steps + args.measure_steps):
            _PROFILE_STAGE = (
                "warmup" if index < args.warmup_steps else "measure")
            full_started = time.perf_counter()
            step_started = time.perf_counter()
            state, info = _production_step(
                ptrain_step, train_rng, state, batch, mesh)
            step_s = time.perf_counter() - step_started
            data_started = time.perf_counter()
            batch = next(iterator)
            data_s = time.perf_counter() - data_started
            full_s = time.perf_counter() - full_started
            if index >= args.warmup_steps:
                step_times.append(step_s)
                data_times.append(data_s)
                full_times.append(full_s)

        report = {
            "diagnostic_only": True,
            "production_training_semantics_modified": False,
            "variant": args.variant,
            "checkpoint": str(Path(args.checkpoint)),
            "batch_size": int(args.batch_size),
            "warmup_steps": int(args.warmup_steps),
            "measure_steps": int(args.measure_steps),
            "temporal_history": temporal,
            "history_gradient_stopped": args.variant == "r4_stop_gradient",
            "freeze_filter": repr(config.freeze_filter),
            "trainable_filter": repr(config.trainable_filter),
            "parameters": {
                "total": total_inventory,
                "trainable": trainable_inventory,
                "frozen": frozen_inventory,
            },
            "optimizer_state": optimizer_inventory,
            "gradient_tree_expected": {
                "numeric_leaf_count": trainable_inventory["numeric_leaf_count"],
                "bytes": trainable_inventory["bytes"],
                "paths": trainable_inventory["paths"],
            },
            "compile": compile_analysis,
            "timing": {
                "device_train_step": _timing_summary(step_times),
                "next_batch": _timing_summary(data_times),
                "full_iteration": _timing_summary(full_times),
            },
        }
        payload = json.dumps(report, indent=2, allow_nan=False) + "\n"
        output = Path(args.output)
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(payload, encoding="utf-8")
        print(payload, end="")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as exc:
        print(json.dumps(_concise_failure(exc), allow_nan=False), file=sys.stderr)
        raise SystemExit(1) from None
