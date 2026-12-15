"""Read-only R3-A3 train calibration, validation, and failure-rollout audit."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import numpy as np

from force_bench.robot.eef_action import pose_xyzw_to_matrix
from .cycle_memory import CycleMemory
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



def _rotation_matrix_to_xyzw(rotation):
    """Convert a validated SO(3) matrix to the repository xyzw convention."""
    rotation = np.asarray(rotation, dtype=np.float64)
    if rotation.shape != (3, 3) or not np.isfinite(rotation).all():
        raise ValueError("rotation matrix must be finite shape [3,3]")
    if (not np.allclose(rotation.T @ rotation, np.eye(3), rtol=0.0, atol=1e-6)
            or not np.isclose(np.linalg.det(rotation), 1.0, rtol=0.0, atol=1e-6)):
        raise ValueError("tcp_world rotation is not a proper SO(3) matrix")
    trace = float(np.trace(rotation))
    if trace > 0.0:
        scale = 2.0 * np.sqrt(trace + 1.0)
        w = 0.25 * scale
        x = (rotation[2, 1] - rotation[1, 2]) / scale
        y = (rotation[0, 2] - rotation[2, 0]) / scale
        z = (rotation[1, 0] - rotation[0, 1]) / scale
    else:
        index = int(np.argmax(np.diag(rotation)))
        if index == 0:
            scale = 2.0 * np.sqrt(1.0 + rotation[0, 0]
                                  - rotation[1, 1] - rotation[2, 2])
            x = 0.25 * scale
            y = (rotation[0, 1] + rotation[1, 0]) / scale
            z = (rotation[0, 2] + rotation[2, 0]) / scale
            w = (rotation[2, 1] - rotation[1, 2]) / scale
        elif index == 1:
            scale = 2.0 * np.sqrt(1.0 + rotation[1, 1]
                                  - rotation[0, 0] - rotation[2, 2])
            x = (rotation[0, 1] + rotation[1, 0]) / scale
            y = 0.25 * scale
            z = (rotation[1, 2] + rotation[2, 1]) / scale
            w = (rotation[0, 2] - rotation[2, 0]) / scale
        else:
            scale = 2.0 * np.sqrt(1.0 + rotation[2, 2]
                                  - rotation[0, 0] - rotation[1, 1])
            x = (rotation[0, 2] + rotation[2, 0]) / scale
            y = (rotation[1, 2] + rotation[2, 1]) / scale
            z = 0.25 * scale
            w = (rotation[1, 0] - rotation[0, 1]) / scale
    quaternion = np.asarray([x, y, z, w], dtype=np.float64)
    norm = float(np.linalg.norm(quaternion))
    if not np.isfinite(quaternion).all() or norm < 1e-12:
        raise ValueError("matrix conversion produced an invalid quaternion")
    quaternion /= norm
    if quaternion[3] < 0.0:
        quaternion = -quaternion
    return quaternion


def _canonical_tcp_poses(tcp_world):
    """Return finite canonical xyz+xyzw poses from either supported schema."""
    values = np.asarray(tcp_world, dtype=np.float64)
    if values.ndim == 2 and values.shape[1] == 7:
        if not np.isfinite(values).all():
            raise ValueError("tcp_world xyz+xyzw poses must be finite")
        poses = values.copy()
        norms = np.linalg.norm(poses[:, 3:7], axis=1)
        if np.any(~np.isfinite(norms)) or np.any(norms < 1e-12):
            raise ValueError("tcp_world contains a degenerate quaternion")
        poses[:, 3:7] /= norms[:, None]
        return poses
    if values.ndim != 3 or values.shape[1:] != (4, 4):
        raise ValueError("failure replay tcp_world must be [N,7] or [N,4,4]")
    if not np.isfinite(values).all():
        raise ValueError("tcp_world SE(3) matrices must be finite")
    poses = np.empty((len(values), 7), dtype=np.float64)
    for index, transform in enumerate(values):
        if not np.allclose(
                transform[3], np.asarray([0.0, 0.0, 0.0, 1.0]),
                rtol=0.0, atol=1e-8):
            raise ValueError(
                f"tcp_world[{index}] has an invalid homogeneous last row")
        quaternion = _rotation_matrix_to_xyzw(transform[:3, :3])
        pose = np.r_[transform[:3, 3], quaternion]
        reconstructed = pose_xyzw_to_matrix(pose)
        if not np.allclose(reconstructed, transform, rtol=0.0, atol=1e-6):
            raise ValueError(
                f"tcp_world[{index}] matrix/xyzw round-trip mismatch")
        poses[index] = pose
    return poses

def replay_failure_rollout(path, calibration):
    with np.load(path, allow_pickle=False) as data:
        timestamps = np.asarray(data["timestamp"], np.float64)
        poses = _canonical_tcp_poses(data["tcp_world"])
        if poses.shape != (len(timestamps), 7):
            raise ValueError(
                "failure replay tcp_world length must match timestamp")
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
    from .dataset import ContactBenchPi05Dataset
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
        "current_completion_semantics": (
            "qualified causal positive-stroke completion; overshoot beyond "
            "the train positive-rotation median is downweighted by its "
            "train robust scale"),
        "segment_signed_rotation_semantics": (
            "R3-A3 tracker segment boundaries include causal reversal "
            "confirmation and are not numerically interchangeable with "
            "legacy R3-A2 diagnostic displacement"),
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
