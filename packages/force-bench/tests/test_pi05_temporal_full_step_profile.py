import numpy as np
import pytest

pytest.importorskip("jax")

from openpi.models import pi0_config
from force_bench.pi05.benchmark_full_training_step import (
    _diagnostic_stop_gradient,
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
