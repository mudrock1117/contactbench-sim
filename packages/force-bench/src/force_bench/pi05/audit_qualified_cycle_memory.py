"""Read-only R3-A3 train calibration, validation, and failure-rollout audit."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import numpy as np

from .cycle_memory import CycleMemory
from .dataset import ContactBenchPi05Dataset
from .progress_memory import STATE_CONTRACT_PROGRESS24
from .qualified_cycle_memory import (
    QualifiedCycleMemory,
    build_qualified_cycle_memory,
    calibrate_qualified_cycle_memory,
)


def _episode_sequences(dataset):
    poses, times, ids = [], [], []
    for episode_id, episode in dataset.episodes.items():
        count = len(episode["actions"])
        poses.append(np.asarray(
            episode["action_anchor_tcp_pose_world_xyzw"][:count],
            dtype=np.float64))
        times.append(np.asarray(episode["timestamps"][:count], dtype=np.float64))
        ids.append(episode_id)
    return poses, times, ids


def _summary(poses, times, ids, calibration):
    rows = []
    for episode_id, episode_poses, episode_times in zip(ids, poses, times):
        _, values, memory = build_qualified_cycle_memory(
            episode_poses, episode_times, calibration)
        rows.append({
            "episode_id": episode_id,
            "reversal_count": int(memory.reversal_count),
            "effective_stroke_sum": float(memory.effective_stroke_sum),
            "qualified_progress_final": float(values[-1, 5]),
            "current_completion_final": float(values[-1, 6]),
            "events": [dict(event) for event in memory.events],
            "state_min": values.min(axis=0).astype(float).tolist(),
            "state_max": values.max(axis=0).astype(float).tolist(),
        })
    return rows


def replay_failure_rollout(path, calibration):
    with np.load(path, allow_pickle=False) as data:
        timestamps = np.asarray(data["timestamp"], np.float64)
        poses = np.asarray(data["tcp_world"], np.float64)
        if poses.ndim == 3 and poses.shape[1:] == (4, 4):
            # Preserve measured translation and convert matrix quaternion explicitly.
            raise ValueError("failure replay requires tcp_world xyz+xyzw [N,7]")
        if poses.shape != (len(timestamps), 7):
            raise ValueError("failure replay tcp_world must be [N,7]")
        screw = (np.asarray(data["screw_angle_rad"], np.float64)
                 if "screw_angle_rad" in data else None)
    raw = CycleMemory(axis=np.asarray(calibration["cycle_axis"]))
    qualified = QualifiedCycleMemory(calibration)
    rows = []
    previous_events = 0
    for index, (timestamp, pose) in enumerate(zip(timestamps, poses)):
        raw_state = raw.update(pose, timestamp)
        qualified_state = qualified.update(pose, timestamp)
        event = (qualified.events[-1]
                 if len(qualified.events) > previous_events else None)
        previous_events = len(qualified.events)
        rows.append({
            "timestamp": float(timestamp),
            "raw_reversal_count": int(raw.reversal_count),
            "raw_normalized_reversal_count": float(raw_state[5]),
            "completed_segment_signed_rotation_rad": (
                None if event is None else float(event["signed_rotation_rad"])),
            "qualification_score": (
                None if event is None else float(event["qualification_score"])),
            "effective_stroke_sum": float(qualified.effective_stroke_sum),
            "qualified_progress": float(qualified_state[5]),
            "current_stroke_completion": float(qualified_state[6]),
            "report_only_screw_progress_rad": (
                None if screw is None
                else float(screw[index] - screw[0])),
        })
    def nearest(time_s):
        index = int(np.argmin(np.abs(timestamps - time_s)))
        return rows[index]
    post = [event for event in qualified.events
            if float(event["timestamp"]) >= 23.93]
    return {
        "source": str(path),
        "privileged_screw_is_report_only": screw is not None,
        "at_23_93_s": nearest(23.93),
        "at_27_58_s": nearest(27.58),
        "final": rows[-1],
        "post_23_93_completed_segments": post,
        "post_23_93_qualified_increment": float(sum(
            event["qualification_score"] for event in post)),
    }


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", required=True)
    parser.add_argument("--split-manifest", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--policy-hz", type=int, default=24, choices=(24,))
    parser.add_argument("--failure-rollout")
    args = parser.parse_args(argv)
    common = dict(
        data_path=args.data,
        task="tighten_screw_with_allen_key_from_table",
        policy_hz=args.policy_hz,
        split_manifest=args.split_manifest,
        state_contract=STATE_CONTRACT_PROGRESS24,
    )
    train = ContactBenchPi05Dataset(**common, split="train")
    validation = ContactBenchPi05Dataset(**common, split="validation")
    train_poses, train_times, train_ids = _episode_sequences(train)
    val_poses, val_times, val_ids = _episode_sequences(validation)
    calibration = calibrate_qualified_cycle_memory(train_poses, train_times)
    report = {
        "state_contract":
            "relative_eef_10d_measured_path_qualified_cycle_31d",
        "state_dim": 31,
        "calibration": calibration,
        "train_episode_summary":
            _summary(train_poses, train_times, train_ids, calibration),
        "validation_summary":
            _summary(val_poses, val_times, val_ids, calibration),
        "representative_train_episodes": [
            row for row in _summary(
                train_poses, train_times, train_ids, calibration)
            if "seed26" in row["episode_id"].lower()
            or "seed27" in row["episode_id"].lower()
        ],
        "failure_rollout_replay": (
            None if args.failure_rollout is None
            else replay_failure_rollout(args.failure_rollout, calibration)),
        "privileged_label_provenance": {
            "q": "report_only_when_present",
            "ph": "report_only_when_present",
            "entered_calibration": False,
            "entered_state": False,
        },
        "seed35_read": False,
        "validation_refit": False,
    }
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n",
        encoding="utf-8")
    print(json.dumps({
        "output": str(output),
        "train_episodes": len(train_ids),
        "validation_episodes": len(val_ids),
        "state_dim": 31,
        "seed35_read": False,
        "validation_refit": False,
    }, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
