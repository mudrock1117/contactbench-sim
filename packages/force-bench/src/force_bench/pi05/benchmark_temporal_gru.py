"""Read-only R4-A1 reference/scan temporal encoder benchmark."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import time

import jax
import jax.numpy as jnp
import numpy as np

from openpi.models import model as openpi_model

from .temporal_model import TemporalPi05Config


def _block(value):
    return jax.block_until_ready(value)


def _timings(function, argument, *, warmup, iterations):
    started = time.perf_counter()
    _block(function(argument))
    compile_and_first_s = time.perf_counter() - started
    for _ in range(warmup):
        _block(function(argument))
    samples = []
    for _ in range(iterations):
        started = time.perf_counter()
        _block(function(argument))
        samples.append(time.perf_counter() - started)
    values = np.asarray(samples, dtype=np.float64)
    return {
        "compile_and_first_s": float(compile_and_first_s),
        "steady_mean_s": float(values.mean()),
        "steady_median_s": float(np.median(values)),
        "steady_min_s": float(values.min()),
        "steady_max_s": float(values.max()),
    }


def _relative_error(actual, expected):
    numerator = np.max(np.abs(actual - expected))
    denominator = max(float(np.max(np.abs(expected))), np.finfo(np.float32).tiny)
    return float(numerator / denominator)


def _checkpoint_parameter_gate(checkpoint):
    config = TemporalPi05Config(
        pi05=True,
        action_dim=32,
        action_horizon=32,
        paligemma_variant="gemma_2b_lora",
        action_expert_variant="gemma_300m_lora",
    )
    params = openpi_model.restore_params(
        Path(checkpoint) / "params", dtype=jnp.bfloat16)
    # remove_extra_params=False makes any missing, extra, or shape-mismatched
    # parameter fail through OpenPI's strict pytree equality check.
    config.load(params, remove_extra_params=False)
    return "PASS"


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--iterations", type=int, default=30)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--checkpoint")
    parser.add_argument("--output")
    args = parser.parse_args(argv)
    if args.batch_size <= 0 or args.warmup < 0 or args.iterations <= 0:
        parser.error("batch-size/iterations must be positive and warmup nonnegative")

    config = TemporalPi05Config(
        pi05=True,
        action_dim=32,
        action_horizon=32,
        paligemma_variant="dummy",
        action_expert_variant="dummy",
    )
    model = config.create(jax.random.key(args.seed))
    history = jax.random.normal(
        jax.random.key(args.seed + 1),
        (args.batch_size, 48, 7),
        dtype=jnp.float32,
    )

    reference_forward = jax.jit(model.encode_history_reference)
    optimized_forward = jax.jit(model.encode_history)
    reference_backward = jax.jit(jax.grad(
        lambda value: jnp.sum(
            model.encode_history_reference(value) ** 2)))
    optimized_backward = jax.jit(jax.grad(
        lambda value: jnp.sum(model.encode_history(value) ** 2)))

    reference_value = np.asarray(_block(reference_forward(history)))
    optimized_value = np.asarray(_block(optimized_forward(history)))
    absolute = np.abs(optimized_value - reference_value)
    forward_close = bool(np.allclose(
        optimized_value, reference_value, rtol=2e-5, atol=2e-6))

    reference_gradient = np.asarray(_block(reference_backward(history)))
    optimized_gradient = np.asarray(_block(optimized_backward(history)))
    gradient_absolute = np.abs(optimized_gradient - reference_gradient)
    gradient_close = bool(np.allclose(
        optimized_gradient, reference_gradient, rtol=5e-5, atol=5e-6))

    reference_forward_timing = _timings(
        reference_forward, history,
        warmup=args.warmup, iterations=args.iterations)
    optimized_forward_timing = _timings(
        optimized_forward, history,
        warmup=args.warmup, iterations=args.iterations)
    reference_backward_timing = _timings(
        reference_backward, history,
        warmup=args.warmup, iterations=args.iterations)
    optimized_backward_timing = _timings(
        optimized_backward, history,
        warmup=args.warmup, iterations=args.iterations)

    report = {
        "batch_size": int(args.batch_size),
        "history_shape": [int(args.batch_size), 48, 7],
        "hidden_dim": 64,
        "numerical_equivalence": {
            "max_abs_diff": float(absolute.max()),
            "mean_abs_diff": float(absolute.mean()),
            "max_relative_error": _relative_error(
                optimized_value, reference_value),
            "allclose": forward_close,
        },
        "gradient_equivalence": {
            "max_abs_diff": float(gradient_absolute.max()),
            "mean_abs_diff": float(gradient_absolute.mean()),
            "max_relative_error": _relative_error(
                optimized_gradient, reference_gradient),
            "allclose": gradient_close,
            "reference_norm": float(np.linalg.norm(reference_gradient)),
            "optimized_norm": float(np.linalg.norm(optimized_gradient)),
        },
        "reference_forward": reference_forward_timing,
        "optimized_forward": optimized_forward_timing,
        "forward_speedup": (
            reference_forward_timing["steady_mean_s"]
            / optimized_forward_timing["steady_mean_s"]),
        "reference_backward": reference_backward_timing,
        "optimized_backward": optimized_backward_timing,
        "backward_speedup": (
            reference_backward_timing["steady_mean_s"]
            / optimized_backward_timing["steady_mean_s"]),
        "checkpoint_parameter_compatibility": (
            None if args.checkpoint is None
            else _checkpoint_parameter_gate(args.checkpoint)),
    }
    if not forward_close or not gradient_close:
        raise RuntimeError(
            "R4-A1 scan failed numerical/gradient equivalence gate")
    payload = json.dumps(report, indent=2, allow_nan=False) + "\n"
    print(payload, end="")
    if args.output:
        output = Path(args.output)
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(payload, encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
