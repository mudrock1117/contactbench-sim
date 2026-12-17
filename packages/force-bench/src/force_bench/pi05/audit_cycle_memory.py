"""Read-only R3-A2 cycle-memory audit for D3 train/validation episodes."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import numpy as np

from .cycle_memory import (
    CYCLE_AXIS_CALIBRATION,
    CYCLE_MEMORY_VERSION,
    build_cycle_memory,
    calibrate_cycle_axis,
)
from .dataset import ContactBenchPi05Dataset
from .progress_memory import STATE_CONTRACT_PROGRESS24

TASK = "tighten_screw_with_allen_key_from_table"


def _numeric_expert_labels(episode):
    path = (
        Path(episode.path) / "artifacts" / "appendix_tasks" / TASK
        / "expert_log.npz")
    if not path.is_file():
        return None
    with np.load(path, allow_pickle=False) as data:
        required = ("t", "q", "ph")
        if not all(name in data.files for name in required):
            return None
        return {
            name: np.asarray(data[name]).copy()
            for name in required
        }


def _label_at(labels, timestamp):
    if labels is None:
        return {
            "expert_phase_index": None,
            "screw_angle_rad_report_only": None,
        }
    times = np.asarray(labels["t"], dtype=np.float64)
    index = int(np.argmin(np.abs(times - float(timestamp))))
    return {
        "expert_phase_index": int(labels["ph"][index]),
        "screw_angle_rad_report_only": float(labels["q"][index]),
    }


def _episode_report(episode, axis):
    count = len(episode["actions"])
    poses = np.asarray(
        episode["action_anchor_tcp_pose_world_xyzw"][:count],
        dtype=np.float64)
    timestamps = np.asarray(episode["timestamps"][:count], dtype=np.float64)
    _, values, memory = build_cycle_memory(poses, timestamps, axis)
    labels = _numeric_expert_labels(episode)
    reversals = [
        {
            "timestamp_s": float(timestamp),
            **_label_at(labels, timestamp),
        }
        for timestamp in memory.reversal_timestamps
    ]
    intervals = np.diff(np.asarray(memory.reversal_timestamps, dtype=np.float64))
    return {
        "episode_id": str(episode.metadata["episode_id"]),
        "seed": (
            None if episode.metadata.get("seed") is None
            else int(episode.metadata["seed"])),
        "frame_count": int(count),
        "reversal_count": int(memory.reversal_count),
        "reversals": reversals,
        "signed_displacement_between_reversals_rad": [
            float(value) for value in memory.segment_displacements
        ],
        "final_segment_signed_displacement_rad": float(values[-1, 3]),
        "cycle_memory_min": values.min(axis=0).astype(float).tolist(),
        "cycle_memory_max": values.max(axis=0).astype(float).tolist(),
        "cycle_memory_mean": values.mean(axis=0).astype(float).tolist(),
        "cycle_memory_std": values.std(axis=0).astype(float).tolist(),
        "minimum_reversal_interval_s": (
            None if not len(intervals) else float(intervals.min())),
        "reversal_chatter_detected": bool(
            len(intervals) and np.any(intervals < 0.5)),
        "report_only_labels_available": labels is not None,
        "privileged_labels_enter_model_state": False,
    }


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", required=True)
    parser.add_argument("--split-manifest", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--policy-hz", type=int, default=24, choices=(24,))
    args = parser.parse_args(argv)
    common = dict(
        data_path=args.data,
        task=TASK,
        policy_hz=args.policy_hz,
        split_manifest=args.split_manifest,
        state_contract=STATE_CONTRACT_PROGRESS24,
    )
    train = ContactBenchPi05Dataset(split="train", **common)
    axis, calibration = calibrate_cycle_axis([
        np.asarray(
            episode["action_anchor_tcp_pose_world_xyzw"][
                :len(episode["actions"])],
            dtype=np.float64)
        for episode in train.episodes.values()
    ])
    validation = ContactBenchPi05Dataset(split="validation", **common)
    train_reports = [
        _episode_report(episode, axis)
        for episode in train.episodes.values()
    ]
    validation_reports = [
        _episode_report(episode, axis)
        for episode in validation.episodes.values()
    ]
    selected = [
        report for report in train_reports
        if report["seed"] in (26, 27)
    ]
    payload = {
        "task": TASK,
        "state_contract":
            "relative_eef_10d_measured_path_cycle_30d",
        "cycle_memory_version": CYCLE_MEMORY_VERSION,
        "cycle_axis_calibration": CYCLE_AXIS_CALIBRATION,
        "cycle_axis": axis.astype(float).tolist(),
        "calibration": calibration,
        "calibration_split": "train",
        "validation_axis_refit": False,
        "seed35_read": False,
        "privileged_labels_usage": (
            "q/ph are optional report-only labels; they never enter "
            "axis calibration, cycle memory, normalization, or model state"),
        "train": train_reports,
        "validation": validation_reports,
        "seed26_seed27_comparison": selected,
        "summary": {
            "train_episode_count": len(train_reports),
            "validation_episode_count": len(validation_reports),
            "train_reversal_counts": [
                item["reversal_count"] for item in train_reports],
            "validation_reversal_counts": [
                item["reversal_count"] for item in validation_reports],
            "episodes_with_reversal_chatter": [
                item["episode_id"]
                for item in train_reports + validation_reports
                if item["reversal_chatter_detected"]
            ],
        },
    }
    path = Path(args.output)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, indent=2, allow_nan=False) + "\n",
        encoding="utf-8")
    print(json.dumps({
        "output": str(path),
        "cycle_axis": payload["cycle_axis"],
        "train_episodes": len(train_reports),
        "validation_episodes": len(validation_reports),
        "seed35_read": False,
    }, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
