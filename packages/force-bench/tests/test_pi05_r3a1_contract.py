"""R3-A1 state-contract and tokenizer fail-fast tests."""
from types import SimpleNamespace
import numpy as np
import pytest

from force_bench.pi05.progress_memory import (
    STATE_CONTRACT_LEGACY,
    STATE_CONTRACT_PROGRESS24,
)


def _protocol(contract, asset_id):
    return {
        "task": "tighten_screw_with_allen_key_from_table",
        "asset_id": asset_id,
        "policy_hz": 24,
        "physics_hz": 60,
        "prediction_horizon": 32,
        "observation_horizon": 1,
        "action_representation":
            "fixed_chunk_anchor_relative_eef_xyz_rot6d_absolute_gripper_width_m",
        "sampling_protocol": "causal_v2_tolerant",
        "dataset_identity": "/datasets/d3",
        "split_manifest_identity": "/datasets/d3/split.json",
        "fit_split": "train",
        "seed35_read": False,
        "state_dim": 24 if contract == STATE_CONTRACT_PROGRESS24 else 10,
        "state_contract": contract,
        "progress_memory_version": (
            "measured_path_memory_v1"
            if contract == STATE_CONTRACT_PROGRESS24 else None),
        "progress_memory_hz": (
            60 if contract == STATE_CONTRACT_PROGRESS24 else None),
    }


def test_r3a1_protocol_mismatch_fails_without_shape_guessing():
    from force_bench.pi05.config import R3A1_PROGRESS24_ASSET_ID
    from force_bench.pi05.inference import _validate_protocol_metadata

    protocol = _protocol(
        STATE_CONTRACT_PROGRESS24, R3A1_PROGRESS24_ASSET_ID)
    _validate_protocol_metadata(
        protocol, asset_id=R3A1_PROGRESS24_ASSET_ID,
        expected_policy_hz=24,
        expected_task="tighten_screw_with_allen_key_from_table",
        expected_state_contract=STATE_CONTRACT_PROGRESS24)
    with pytest.raises(ValueError, match="mismatch"):
        _validate_protocol_metadata(
            protocol, asset_id=R3A1_PROGRESS24_ASSET_ID,
            expected_policy_hz=24,
            expected_task="tighten_screw_with_allen_key_from_table",
            expected_state_contract=STATE_CONTRACT_LEGACY)


def test_legacy_protocol_without_new_fields_remains_compatible():
    from force_bench.pi05.config import ALLEN_KEY_ASSET_ID
    from force_bench.pi05.inference import _validate_protocol_metadata

    protocol = _protocol(STATE_CONTRACT_LEGACY, ALLEN_KEY_ASSET_ID)
    protocol.pop("state_dim")
    protocol.pop("state_contract")
    _validate_protocol_metadata(
        protocol, asset_id=ALLEN_KEY_ASSET_ID,
        expected_policy_hz=24,
        expected_task="tighten_screw_with_allen_key_from_table",
        expected_state_contract=STATE_CONTRACT_LEGACY)


def test_contactbench_input_accepts_only_explicit_10_or_24_state():
    from force_bench.pi05.dataset import ContactBenchInputs
    from force_bench.pi05.official import activate_openpi
    activate_openpi()
    from openpi.models import model

    transform = ContactBenchInputs(model.ModelType.PI05)
    base = {
        "wrist_rgb": np.zeros((240, 320, 3), np.uint8),
        "prompt": "tighten the screw with the Allen key.",
    }
    assert transform({**base, "state": np.zeros(10, np.float32)})[
        "state"].shape == (10,)
    assert transform({**base, "state": np.zeros(24, np.float32)})[
        "state"].shape == (24,)
    with pytest.raises(ValueError, match=r"\[10\] or \[24\]"):
        transform({**base, "state": np.zeros(11, np.float32)})


def test_strict_token_guard_uses_actual_tokenizer_and_refuses_truncation():
    from force_bench.pi05.config import StrictPi05TokenizePrompt

    class Processor:
        def encode(self, text, add_bos):
            assert "State:" in text
            return list(range(len(text.split())))

    class Wrapped:
        tokenizer = SimpleNamespace(_tokenizer=Processor())
        discrete_state_input = True

        def __call__(self, data):
            return {**data, "called": True}

    typical = StrictPi05TokenizePrompt(Wrapped(), max_token_len=200)
    result = typical({
        "prompt": "tighten the screw with the Allen key.",
        "state": np.zeros(24, np.float32),
    })
    assert result["called"]

    too_short = StrictPi05TokenizePrompt(Wrapped(), max_token_len=5)
    with pytest.raises(ValueError, match="refusing truncation"):
        too_short({
            "prompt": "tighten the screw with the Allen key.",
            "state": np.ones(24, np.float32),
        })
