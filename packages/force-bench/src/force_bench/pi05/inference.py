"""Shared official pi0.5 checkpoint loading for offline and socket inference."""
from __future__ import annotations

import json
from pathlib import Path
import numpy as np

from .config import (ASSET_ID, ALLEN_KEY_ASSET_ID, ALLEN_KEY_ASSET_ID_12HZ,
                     DEFAULT_DATA, DEFAULT_MODEL_ROOT, make_config)
from .official import activate_openpi


def _validate_protocol_metadata(
    protocol,
    *,
    asset_id,
    expected_policy_hz,
    expected_task=None,
):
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
    identity = protocol.get("dataset_identity")
    if not isinstance(identity, str) or not identity:
        raise ValueError(
            "normalization protocol metadata requires dataset_identity"
        )
    if (expected_task is not None
            and str(expected_task).startswith("tighten_screw")):
        manifest_identity = protocol.get("split_manifest_identity")
        if not isinstance(manifest_identity, str) or not manifest_identity:
            raise ValueError(
                "Allen Key normalization protocol requires "
                "split_manifest_identity"
            )


def _validate_stats(
    checkpoint,
    asset_id=ASSET_ID,
    expected_policy_hz=None,
    expected_task=None,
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
            )
    expected = {"state": 10, "actions": 10}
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
                task="retrieve_card_from_deck", split_manifest=None, policy_hz=None):
    activate_openpi()
    from openpi.policies import policy_config
    profile = str(config_profile)
    config = make_config(
        profile, exp_name="inference", data_path=data_path,
        model_root=model_root, task=task, split_manifest=split_manifest,
        policy_hz=policy_hz)
    resolved_hz = int(config.policy_metadata["policy_hz"])
    asset_id = ((ALLEN_KEY_ASSET_ID if resolved_hz == 24 else ALLEN_KEY_ASSET_ID_12HZ)
                if task.startswith("tighten_screw") else ASSET_ID)
    stats = _validate_stats(checkpoint, asset_id, resolved_hz, task)
    policy = policy_config.create_trained_policy(
        config, checkpoint,
        default_prompt=config.data.prompt,
        norm_stats=stats,
        pytorch_device=device)
    return config, policy
