"""Compute official quantile statistics from ContactBench training episodes."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import numpy as np

from .config import (ASSET_ID, ALLEN_KEY_ASSET_ID, ALLEN_KEY_ASSET_ID_12HZ,
                     R3A1_PROGRESS24_ASSET_ID, DEFAULT_DATA, DEFAULT_MODEL_ROOT)
from .dataset import ContactBenchInputs, ContactBenchPi05Dataset
from .official import activate_openpi
from .progress_memory import (
    PROGRESS_MEMORY_VERSION, STATE_CONTRACT_LEGACY,
    STATE_CONTRACT_PROGRESS24, state_dim_for_contract,
)


def _protocol_json_default(value):
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, np.generic):
        return value.item()
    raise TypeError(
        f"unsupported protocol metadata type: {type(value).__name__}"
    )


def write_protocol_metadata(output, protocol):
    """Write strict JSON metadata next to the OpenPI normalization assets."""
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    path = output / "contactbench_protocol.json"
    path.write_text(
        json.dumps(
            protocol,
            indent=2,
            allow_nan=False,
            default=_protocol_json_default,
        ) + "\n",
        encoding="utf-8",
    )
    return path


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--data", default=str(DEFAULT_DATA))
    p.add_argument("--output", default=str(DEFAULT_MODEL_ROOT / "assets"))
    p.add_argument("--prompt")
    p.add_argument("--task", choices=("retrieve_card_from_deck","tighten_screw_with_allen_key_from_table"), default="retrieve_card_from_deck")
    p.add_argument("--split-manifest")
    p.add_argument("--policy-hz", type=int, choices=(12,24))
    p.add_argument("--state-contract", choices=(
        STATE_CONTRACT_LEGACY, STATE_CONTRACT_PROGRESS24),
        default=STATE_CONTRACT_LEGACY)
    a = p.parse_args(argv)
    activate_openpi()
    from openpi.models import model
    from openpi.shared import normalize
    transform = ContactBenchInputs(model.ModelType.PI05)
    dataset = ContactBenchPi05Dataset(
        a.data, prompt=a.prompt, task=a.task,
        policy_hz=(a.policy_hz if a.policy_hz is not None else 24),
        split_manifest=a.split_manifest, split="train",
        state_contract=a.state_contract)
    stats = {"state": normalize.RunningStats(),
             "actions": normalize.RunningStats()}
    for index in range(len(dataset)):
        item = transform(dataset[index])
        stats["state"].update(np.asarray(item["state"], np.float32))
        stats["actions"].update(np.asarray(item["actions"], np.float32))
    result = {key: value.get_statistics() for key, value in stats.items()}
    asset_id = ((R3A1_PROGRESS24_ASSET_ID
                 if a.state_contract == STATE_CONTRACT_PROGRESS24
                 else ALLEN_KEY_ASSET_ID if dataset.policy_hz == 24
                 else ALLEN_KEY_ASSET_ID_12HZ)
                if a.task.startswith("tighten_screw") else ASSET_ID)
    output = Path(a.output) / asset_id
    normalize.save(output, result)
    protocol = {
        "task": a.task,
        "asset_id": asset_id,
        "policy_hz": int(dataset.policy_hz),
        "physics_hz": 60,
        "prediction_horizon": 32,
        "observation_horizon": 1,
        "action_representation":
            "fixed_chunk_anchor_relative_eef_xyz_rot6d_absolute_gripper_width_m",
        "sampling_protocol": dataset.timing.sampling_protocol,
        "dataset_identity": str(Path(a.data).resolve()),
        "split_manifest_identity": (
            None if a.split_manifest is None
            else str(Path(a.split_manifest).resolve())),
        "fit_split": "train",
        "seed35_read": False,
        "state_dim": state_dim_for_contract(a.state_contract),
        "state_contract": a.state_contract,
        "progress_memory_version": (
            PROGRESS_MEMORY_VERSION
            if a.state_contract == STATE_CONTRACT_PROGRESS24 else None),
        "progress_memory_hz": (
            60 if a.state_contract == STATE_CONTRACT_PROGRESS24 else None),
        "progress_memory_formula": (
            "initial_relative_pose+translation_path+so3_arc+"
            "signed_local_z_rotation+gripper_path"
            if a.state_contract == STATE_CONTRACT_PROGRESS24 else None),
    }
    write_protocol_metadata(output, protocol)
    print({
        "output": str(output / "norm_stats.json"),
        "windows": len(dataset),
        "state_dim": state_dim_for_contract(a.state_contract),
        "state_contract": a.state_contract,
        "action_shape": [32, 10], "fit_split": "train_episodes_only",
        "task": a.task, "asset_id": asset_id, "policy_hz": dataset.policy_hz,
        "physics_hz": 60, "sampling_protocol": dataset.timing.sampling_protocol})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
