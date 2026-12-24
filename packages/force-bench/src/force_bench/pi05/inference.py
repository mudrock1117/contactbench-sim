"""Shared official pi0.5 checkpoint loading for offline and socket inference."""
from __future__ import annotations

import json
from pathlib import Path
import numpy as np

from .config import (ASSET_ID, ALLEN_KEY_ASSET_ID, ALLEN_KEY_ASSET_ID_12HZ,
                     R3A1_PROGRESS24_ASSET_ID, R3A2_CYCLE30_ASSET_ID,
                     R3A3_QUALIFIED31_ASSET_ID,
                     R3B1_RECOVERY32_ASSET_ID,
                     R3C1_PERSISTENCE32_ASSET_ID, R4A1_HISTORY48_ASSET_ID,
                     DEFAULT_DATA, DEFAULT_MODEL_ROOT, make_config)
from .progress_memory import (
    PROGRESS_MEMORY_VERSION, STATE_CONTRACT_LEGACY,
    STATE_CONTRACT_PROGRESS24, STATE_CONTRACT_CYCLE30,
    STATE_CONTRACT_QUALIFIED31, STATE_CONTRACT_RECOVERY32,
    STATE_CONTRACT_PERSISTENCE32,
    state_dim_for_contract,
)
from .cycle_memory import (
    CYCLE_MEMORY_VERSION, CYCLE_AXIS_CALIBRATION,
    DEFAULT_SMOOTHING_WINDOW_S, DEFAULT_DIRECTION_DEADBAND_RAD,
    DEFAULT_MIN_REVERSAL_ROTATION_RAD,
)
from .qualified_cycle_memory import (
    QUALIFIED_CYCLE_MEMORY_VERSION, QUALIFICATION_CALIBRATION_VERSION,
    _validate_calibration,
)
from .qualified_cycle_recovery_memory import (
    QUALIFIED_CYCLE_RECOVERY_MEMORY_VERSION,
    NEGATIVE_RESET_CALIBRATION_VERSION,
    validate_negative_reset_calibration,
)
from .directional_persistence_memory import (
    DIRECTIONAL_PERSISTENCE_MEMORY_VERSION,
)
from .official import activate_openpi
from .temporal_model import TemporalPolicy


def _validate_protocol_metadata(
    protocol,
    *,
    asset_id,
    expected_policy_hz,
    expected_task=None,
    expected_dataset_identity=None,
    expected_split_manifest_identity=None,
    expected_state_contract=STATE_CONTRACT_LEGACY,
    expected_temporal_history=False,
):
    expected_state_contract = str(expected_state_contract)
    expected = {
        "asset_id": asset_id,
        "policy_hz": int(expected_policy_hz),
        "physics_hz": 60,
        "prediction_horizon": 32,
        "observation_horizon": 1,
        "action_representation":
            "fixed_chunk_anchor_relative_eef_xyz_rot6d_absolute_gripper_width_m",
        "sampling_protocol": "causal_v2_tolerant",
        "fit_split": "train",
        "seed35_read": False,
    }
    if (expected_state_contract != STATE_CONTRACT_LEGACY
            or "state_contract" in protocol or "state_dim" in protocol):
        expected["state_dim"] = state_dim_for_contract(expected_state_contract)
        expected["state_contract"] = expected_state_contract
    if expected_state_contract in (
            STATE_CONTRACT_PROGRESS24, STATE_CONTRACT_CYCLE30,
            STATE_CONTRACT_QUALIFIED31, STATE_CONTRACT_RECOVERY32,
            STATE_CONTRACT_PERSISTENCE32):
        expected["progress_memory_version"] = PROGRESS_MEMORY_VERSION
        expected["progress_memory_hz"] = 60
    if expected_state_contract == STATE_CONTRACT_CYCLE30:
        expected.update({
            "cycle_memory_version": CYCLE_MEMORY_VERSION,
            "cycle_axis_calibration": CYCLE_AXIS_CALIBRATION,
            "cycle_axis_fit_split": "train",
            "cycle_axis_privileged_labels_used": False,
            "cycle_smoothing_window_s": DEFAULT_SMOOTHING_WINDOW_S,
            "cycle_direction_deadband_rad": DEFAULT_DIRECTION_DEADBAND_RAD,
            "cycle_minimum_reversal_rotation_rad":
                DEFAULT_MIN_REVERSAL_ROTATION_RAD,
        })
    if expected_state_contract in (STATE_CONTRACT_QUALIFIED31, STATE_CONTRACT_RECOVERY32,
            STATE_CONTRACT_PERSISTENCE32):
        expected.update({
            "qualified_cycle_memory_version": QUALIFIED_CYCLE_MEMORY_VERSION,
            "qualification_calibration_version": QUALIFICATION_CALIBRATION_VERSION,
            "privileged_labels_used": False,
            "validation_refit": False,
        })
        _validate_calibration(protocol.get("qualification_calibration"))
    if expected_state_contract == STATE_CONTRACT_PERSISTENCE32:
        expected["directional_persistence_memory_version"] = (
            DIRECTIONAL_PERSISTENCE_MEMORY_VERSION)
    if expected_state_contract == STATE_CONTRACT_RECOVERY32:
        expected.update({
            "qualified_cycle_recovery_memory_version":
                QUALIFIED_CYCLE_RECOVERY_MEMORY_VERSION,
            "negative_reset_calibration_version":
                NEGATIVE_RESET_CALIBRATION_VERSION,
        })
        validate_negative_reset_calibration(
            protocol.get("negative_reset_calibration"))
    if expected_temporal_history:
        expected.update({
            "temporal_history_enabled": True,
            "temporal_history_version": "measured_proprio_history48_v1",
            "temporal_encoder_version": "causal_gru64_last_valid_prefix_zero_injection_v1",
            "temporal_history_length": 48,
            "temporal_history_dim": 7,
            "temporal_history_hz": 24,
            "temporal_history_fit_split": "train",
            "temporal_history_seed35_read": False,
        })
    if expected_task is not None:
        expected["task"] = str(expected_task)
    missing = sorted(set(expected) - set(protocol))
    if missing:
        raise ValueError(
            f"normalization protocol metadata is missing fields: {missing}"
        )
    mismatched = {
        key: {"expected": value, "actual": protocol[key]}
        for key, value in expected.items()
        if protocol[key] != value
    }
    if mismatched:
        raise ValueError(
            f"normalization protocol metadata mismatch: {mismatched}"
        )
    if expected_state_contract == STATE_CONTRACT_CYCLE30:
        axis = np.asarray(protocol.get("cycle_axis"), dtype=np.float64)
        if (axis.shape != (3,) or not np.isfinite(axis).all()
                or abs(float(np.linalg.norm(axis)) - 1.0) > 1e-6):
            raise ValueError(
                "normalization protocol cycle_axis must be finite unit shape [3]")
    identity = protocol.get("dataset_identity")
    if not isinstance(identity, str) or not identity:
        raise ValueError(
            "normalization protocol metadata requires dataset_identity"
        )
    if (expected_dataset_identity is not None
            and identity != str(expected_dataset_identity)):
        raise ValueError(
            "normalization protocol dataset_identity mismatch: "
            f"expected={expected_dataset_identity!r}, actual={identity!r}"
        )
    if (expected_task is not None
            and str(expected_task).startswith("tighten_screw")):
        manifest_identity = protocol.get("split_manifest_identity")
        if not isinstance(manifest_identity, str) or not manifest_identity:
            raise ValueError(
                "Allen Key normalization protocol requires "
                "split_manifest_identity"
            )
        if (expected_split_manifest_identity is not None
                and manifest_identity != str(expected_split_manifest_identity)):
            raise ValueError(
                "normalization protocol split_manifest_identity mismatch: "
                f"expected={expected_split_manifest_identity!r}, "
                f"actual={manifest_identity!r}"
            )


def _validate_stats(
    checkpoint,
    asset_id=ASSET_ID,
    expected_policy_hz=None,
    expected_task=None,
    expected_dataset_identity=None,
    expected_split_manifest_identity=None,
    expected_state_contract=STATE_CONTRACT_LEGACY,
    expected_temporal_history=False,
):
    activate_openpi()
    from openpi.shared import normalize
    asset_path = Path(checkpoint) / "assets" / asset_id
    stats = normalize.load(asset_path)
    protocol_path = asset_path / "contactbench_protocol.json"
    if expected_policy_hz == 24 and not protocol_path.exists():
        raise ValueError("24 Hz checkpoint normalization lacks protocol metadata")
    if protocol_path.exists():
        protocol = json.loads(protocol_path.read_text())
        if expected_policy_hz is not None:
            _validate_protocol_metadata(
                protocol,
                asset_id=asset_id,
                expected_policy_hz=expected_policy_hz,
                expected_task=expected_task,
                expected_dataset_identity=expected_dataset_identity,
                expected_split_manifest_identity=expected_split_manifest_identity,
                expected_state_contract=expected_state_contract,
                expected_temporal_history=expected_temporal_history,
            )
    expected = {
        "state": state_dim_for_contract(expected_state_contract),
        "actions": 10,
    }
    if expected_temporal_history:
        expected["history"] = 7
    for key, width in expected.items():
        if key not in stats:
            raise ValueError(f"checkpoint normalization is missing {key}")
        value = stats[key]
        for name in ("mean", "std", "q01", "q99"):
            array = np.asarray(getattr(value, name))
            if array.shape != (width,) or not np.isfinite(array).all():
                raise ValueError(
                    f"invalid {key} {name}: shape={array.shape}, finite={np.isfinite(array).all()}")
    return stats


def load_policy(config_profile, checkpoint, *, device=None,
                data_path=DEFAULT_DATA, model_root=DEFAULT_MODEL_ROOT,
                task="retrieve_card_from_deck", split_manifest=None, policy_hz=None,
                state_contract=STATE_CONTRACT_LEGACY,
                temporal_history=False):
    activate_openpi()
    from openpi.policies import policy_config
    profile = str(config_profile)
    config = make_config(
        profile, exp_name="inference", data_path=data_path,
        model_root=model_root, task=task, split_manifest=split_manifest,
        policy_hz=policy_hz, state_contract=state_contract,
        temporal_history=temporal_history)
    resolved_hz = int(config.policy_metadata["policy_hz"])
    asset_id = (R4A1_HISTORY48_ASSET_ID if temporal_history else
                (R3C1_PERSISTENCE32_ASSET_ID
                 if state_contract == STATE_CONTRACT_PERSISTENCE32
                 else R3B1_RECOVERY32_ASSET_ID
                 if state_contract == STATE_CONTRACT_RECOVERY32
                 else R3A3_QUALIFIED31_ASSET_ID
                 if state_contract == STATE_CONTRACT_QUALIFIED31
                 else R3A2_CYCLE30_ASSET_ID
                 if state_contract == STATE_CONTRACT_CYCLE30
                 else R3A1_PROGRESS24_ASSET_ID
                 if state_contract == STATE_CONTRACT_PROGRESS24
                 else ALLEN_KEY_ASSET_ID if resolved_hz == 24
                 else ALLEN_KEY_ASSET_ID_12HZ)
                if task.startswith("tighten_screw") else ASSET_ID)
    dataset_identity = str(Path(data_path).resolve())
    manifest_identity = (
        None if split_manifest is None else str(Path(split_manifest).resolve()))
    stats = _validate_stats(
        checkpoint, asset_id, resolved_hz, task,
        dataset_identity, manifest_identity,
        expected_state_contract=state_contract,
        expected_temporal_history=temporal_history)
    policy = policy_config.create_trained_policy(
        config, checkpoint,
        default_prompt=config.data.prompt,
        norm_stats=stats,
        pytorch_device=device)
    if temporal_history:
        policy = TemporalPolicy.from_policy(policy)
    return config, policy
