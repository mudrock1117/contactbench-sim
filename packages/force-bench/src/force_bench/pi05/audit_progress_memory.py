"""Read-only statistics for R3-A1 measured path memory (Seed26-34 only)."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import numpy as np

from .dataset import ContactBenchPi05Dataset
from .progress_memory import (
    PROGRESS_MEMORY_DIM,
    STATE_CONTRACT_PROGRESS24,
)

NAMES = (
    "initial_relative_x_m", "initial_relative_y_m", "initial_relative_z_m",
    "initial_relative_rot6d_0", "initial_relative_rot6d_1",
    "initial_relative_rot6d_2", "initial_relative_rot6d_3",
    "initial_relative_rot6d_4", "initial_relative_rot6d_5",
    "translation_path_m", "rotation_arc_rad",
    "positive_local_z_rotation_rad", "negative_local_z_rotation_rad",
    "gripper_path_m",
)


def _stats(values):
    values = np.asarray(values, dtype=np.float64)
    if values.ndim != 2 or values.shape[1] != PROGRESS_MEMORY_DIM:
        raise ValueError("memory values must be [N,14]")
    if not np.isfinite(values).all():
        raise ValueError("memory report contains NaN or Inf")
    return {
        name: {
            "min": float(values[:, index].min()),
            "max": float(values[:, index].max()),
            "mean": float(values[:, index].mean()),
            "std": float(values[:, index].std()),
            "q01": float(np.quantile(values[:, index], 0.01)),
            "q50": float(np.quantile(values[:, index], 0.50)),
            "q99": float(np.quantile(values[:, index], 0.99)),
        }
        for index, name in enumerate(NAMES)
    }


def _collect(dataset):
    rows = []
    records = []
    for index in range(len(dataset)):
        item = dataset[index]
        memory = np.asarray(item["state"], dtype=np.float32)[10:]
        if memory.shape != (PROGRESS_MEMORY_DIM,):
            raise RuntimeError("R3-A1 dataset did not produce state24")
        rows.append(memory)
        episode_index, _ = dataset.base.samples[index]
        episode = dataset.base.episodes[episode_index]["episode"]
        records.append({
            "episode_id": str(episode.metadata["episode_id"]),
            "seed": episode.metadata.get("seed"),
            "timestamp": float(item["timestamp"]),
            "memory": memory,
        })
    return np.stack(rows), records


def _nearest_validation(records, timestamp):
    candidates = [
        item for item in records
        if int(item["seed"]) == 34
    ]
    if not candidates:
        raise ValueError("validation split does not contain Seed34")
    return min(candidates, key=lambda item: abs(item["timestamp"] - timestamp))


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", required=True)
    parser.add_argument("--split-manifest", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--task",
                        default="tighten_screw_with_allen_key_from_table")
    parser.add_argument("--policy-hz", type=int, default=24, choices=(12, 24))
    args = parser.parse_args(argv)
    common = dict(
        data_path=args.data, task=args.task, policy_hz=args.policy_hz,
        split_manifest=args.split_manifest,
        state_contract=STATE_CONTRACT_PROGRESS24,
    )
    train_values, _ = _collect(ContactBenchPi05Dataset(
        split="train", **common))
    validation_values, validation_records = _collect(
        ContactBenchPi05Dataset(split="validation", **common))
    first = _nearest_validation(validation_records, 6.125)
    second = _nearest_validation(validation_records, 48.583333333333336)
    difference = np.asarray(second["memory"]) - np.asarray(first["memory"])
    payload = {
        "state_contract": STATE_CONTRACT_PROGRESS24,
        "progress_memory_hz": 60,
        "policy_lookup_hz": args.policy_hz,
        "seed35_read": False,
        "train": {
            "split": "train",
            "window_count": int(len(train_values)),
            "memory14": _stats(train_values),
        },
        "validation": {
            "split": "validation",
            "window_count": int(len(validation_values)),
            "memory14": _stats(validation_values),
        },
        "seed34_pair": {
            "requested_timestamps_s": [6.125, 48.583333333333336],
            "actual_timestamps_s": [first["timestamp"], second["timestamp"]],
            "memory_a": np.asarray(first["memory"], dtype=float).tolist(),
            "memory_b": np.asarray(second["memory"], dtype=float).tolist(),
            "difference_b_minus_a": difference.astype(float).tolist(),
            "l2_difference": float(np.linalg.norm(difference)),
        },
    }
    path = Path(args.output)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, indent=2, allow_nan=False) + "\n",
        encoding="utf-8")
    print(json.dumps({
        "output": str(path),
        "train_windows": len(train_values),
        "validation_windows": len(validation_values),
        "seed35_read": False,
    }, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
