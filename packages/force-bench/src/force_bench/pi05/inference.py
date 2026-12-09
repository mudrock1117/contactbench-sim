"""Shared official pi0.5 checkpoint loading for offline and socket inference."""
from __future__ import annotations

import json
from pathlib import Path
import numpy as np

from .config import (ASSET_ID, ALLEN_KEY_ASSET_ID, ALLEN_KEY_ASSET_ID_12HZ,
                     DEFAULT_DATA, DEFAULT_MODEL_ROOT, make_config)
from .official import activate_openpi


def _validate_stats(checkpoint, asset_id=ASSET_ID, expected_policy_hz=None):
    activate_openpi()
    from openpi.shared import normalize
    asset_path = Path(checkpoint) / "assets" / asset_id
    stats = normalize.load(asset_path)
    protocol_path = asset_path / "contactbench_protocol.json"
    if expected_policy_hz == 24 and not protocol_path.exists():
        raise ValueError("24 Hz checkpoint normalization lacks protocol metadata")
    if protocol_path.exists():
        protocol = json.loads(protocol_path.read_text())
        if (expected_policy_hz is not None and
                int(protocol.get("policy_hz",-1)) != int(expected_policy_hz)):
            raise ValueError(
                f"normalization policy_hz mismatch: expected {expected_policy_hz}, "
                f"found {protocol.get('policy_hz')}")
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
    root = activate_openpi()
    from openpi.policies import policy_config
    profile = str(config_profile)
    config = make_config(
        profile, exp_name="inference", data_path=data_path,
        model_root=model_root, task=task, split_manifest=split_manifest,
        policy_hz=policy_hz)
    resolved_hz = int(config.policy_metadata["policy_hz"])
    asset_id = ((ALLEN_KEY_ASSET_ID if resolved_hz == 24 else ALLEN_KEY_ASSET_ID_12HZ)
                if task.startswith("tighten_screw") else ASSET_ID)
    stats = _validate_stats(checkpoint, asset_id, resolved_hz)
    policy = policy_config.create_trained_policy(
        config, checkpoint,
        default_prompt=config.data.prompt,
        norm_stats=stats,
        pytorch_device=device)
    return config, policy
