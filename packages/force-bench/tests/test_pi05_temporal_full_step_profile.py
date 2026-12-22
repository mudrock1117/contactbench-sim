import dataclasses

import numpy as np
import pytest

pytest.importorskip("jax")
import flax.nnx as nnx
import jax
import jax.numpy as jnp
import optax

from openpi.models import pi0_config
from openpi.training import sharding, utils as training_utils
from force_bench.pi05.benchmark_full_training_step import (
    _diagnostic_stop_gradient,
    _lower_and_compile,
    _make_parser,
    _state_inventory,
)
from force_bench.pi05.temporal_model import TemporalPi05, TemporalPi05Config


def test_profile_inventory_separates_numeric_leaves_and_structural_none_slots():
    inventory = _state_inventory({
        "projection": {
            "kernel": np.zeros((2, 3), np.float32),
            "bias": None,
        },
    })
    assert inventory["parameter_count"] == 6
    assert inventory["bytes"] == 24
    assert inventory["paths"] == ["projection/kernel"]
    assert inventory["structural_none_paths"] == ["projection/bias"]


def test_profile_variants_are_explicit_and_require_isolated_output():
    parser = _make_parser()
    required = [
        "--variant", "r4_stop_gradient",
        "--checkpoint", "/tmp/checkpoint",
        "--data", "/tmp/data",
        "--split-manifest", "/tmp/manifest.json",
        "--model-root", "/tmp/models",
        "--output", "/tmp/report.json",
    ]
    args = parser.parse_args(required)
    assert args.variant == "r4_stop_gradient"
    assert args.output == "/tmp/report.json"
    with pytest.raises(SystemExit):
        parser.parse_args([
            "--variant", "unknown",
            *required[2:],
        ])


def test_stop_gradient_profile_patch_is_process_local_and_restored():
    original = TemporalPi05.embed_prefix
    with _diagnostic_stop_gradient("r4_stop_gradient"):
        assert TemporalPi05.embed_prefix is not original
    assert TemporalPi05.embed_prefix is original
    with pytest.raises(RuntimeError):
        with _diagnostic_stop_gradient("r4_stop_gradient"):
            raise RuntimeError("sentinel")
    assert TemporalPi05.embed_prefix is original


def test_temporal_wrapper_preserves_upstream_lora_freeze_filter():
    base = pi0_config.Pi0Config(
        pi05=True,
        action_dim=32,
        action_horizon=32,
        paligemma_variant="gemma_2b_lora",
        action_expert_variant="gemma_300m_lora",
    )
    temporal = TemporalPi05Config(
        pi05=True,
        action_dim=32,
        action_horizon=32,
        paligemma_variant="gemma_2b_lora",
        action_expert_variant="gemma_300m_lora",
    )
    assert repr(temporal.get_freeze_filter()) == repr(base.get_freeze_filter())


def test_production_train_state_signature_can_trace_and_lower_with_static_fields():
    class TinyModel(nnx.Module):
        def __init__(self, rngs):
            self.projection = nnx.Linear(2, 2, rngs=rngs)

    model = TinyModel(nnx.Rngs(0))
    graphdef, params = nnx.split(model)
    tx = optax.adam(1e-3)
    state = training_utils.TrainState(
        step=jnp.asarray(0),
        params=params,
        model_def=graphdef,
        opt_state=tx.init(params),
        tx=tx,
        ema_decay=None,
        ema_params=None,
    )

    def step(rng, train_state, batch):
        del rng
        return dataclasses.replace(
            train_state, step=train_state.step + 1), batch + 1

    pstep = jax.jit(step)
    mesh = sharding.make_mesh(1)
    _, compiled, _, _, hlo_bytes = _lower_and_compile(
        pstep, jax.random.key(0), state, jnp.asarray(2), mesh)
    assert compiled is not None
    assert hlo_bytes > 0


def test_parameter_inventory_uses_production_trainable_filter():
    config = TemporalPi05Config(
        pi05=True,
        action_dim=32,
        action_horizon=32,
        paligemma_variant="dummy",
        action_expert_variant="dummy",
    )
    model = config.create(jax.random.key(5))
    state = nnx.state(model)
    trainable_filter = nnx.Not(config.get_freeze_filter())
    trainable = _state_inventory(state.filter(trainable_filter))
    # Dummy variants have no frozen paths, hence the production complement
    # selects the full numeric state rather than a profiler-specific path list.
    full = _state_inventory(state)
    assert trainable["parameter_count"] == full["parameter_count"]
    assert full["parameter_count"] > 0
    assert "temporal_hidden_projection/bias" in full["structural_none_paths"]
