"""R3-B1 train-only reset calibration and read-only rollout feasibility audit."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import numpy as np

from .audit_qualified_cycle_memory import _canonical_tcp_poses
from .progress_memory import STATE_CONTRACT_PROGRESS24
from .qualified_cycle_memory import calibrate_qualified_cycle_memory
from .qualified_cycle_recovery_memory import (
    QualifiedCycleRecoveryMemory,
    calibrate_negative_reset_memory,
)


def _sequences(dataset):
    poses, times, ids = [], [], []
    for episode_id, episode in dataset.episodes.items():
        count = len(episode["actions"])
        poses.append(np.asarray(
            episode["action_anchor_tcp_pose_world_xyzw"][:count], np.float64))
        times.append(np.asarray(episode["timestamps"][:count], np.float64))
        ids.append(episode_id)
    return poses, times, ids


def _episode_summary(episode_id, poses, times, positive, negative):
    memory = QualifiedCycleRecoveryMemory(positive, negative)
    for pose, timestamp in zip(poses, times):
        memory.update(pose, timestamp)
    negative_events = [dict(event) for event in memory.events
                       if event["direction"] < 0]
    return {
        "episode_id": episode_id,
        "negative_segment_count": len(negative_events),
        "negative_segments": negative_events,
    }


def _rollout_segments(path, positive, negative):
    with np.load(path, allow_pickle=False) as data:
        times = np.asarray(data["timestamp"], np.float64)
        poses = _canonical_tcp_poses(data["tcp_world"])
        screw = (np.asarray(data["screw_angle_rad"], np.float64)
                 if "screw_angle_rad" in data else None)
        valid = (np.asarray(data["valid_insertion"], bool)
                 if "valid_insertion" in data else None)
    memory = QualifiedCycleRecoveryMemory(positive, negative)
    peak_reset = 0.0
    previous_count = 0
    rows = []
    for index, (timestamp, pose) in enumerate(zip(times, poses)):
        state = memory.update(pose, timestamp)
        peak_reset = max(peak_reset, float(state[7]))
        if len(memory.events) > previous_count:
            event = dict(memory.events[-1])
            event.update({
                "segment_index": int(previous_count),
                "reset_completion_peak": float(peak_reset),
                "reset_completion_at_confirmation": float(state[7]),
                "qualified_progress_after": float(state[5]),
                "positive_completion_after": float(state[6]),
                "report_only_screw_progress_rad": (
                    None if screw is None else float(screw[index] - screw[0])),
                "report_only_valid_insertion": (
                    None if valid is None else bool(valid[index])),
                "_index": int(index),
            })
            rows.append(event)
            peak_reset = float(state[7])
            previous_count = len(memory.events)
    # Report-only success label: screw gain in the following positive segment.
    negatives = []
    for row_index, row in enumerate(rows):
        if row["direction"] >= 0:
            continue
        next_positive = next(
            (candidate for candidate in rows[row_index + 1:]
             if candidate["direction"] > 0), None)
        screw_delta = None
        if screw is not None and next_positive is not None:
            screw_delta = float(
                screw[next_positive["_index"]] - screw[row["_index"]])
        item = {key: value for key, value in row.items() if key != "_index"}
        item["report_only_following_positive_screw_delta_rad"] = screw_delta
        item["report_only_following_positive_success"] = (
            None if screw_delta is None else bool(screw_delta > 0.10))
        negatives.append(item)
    successful = [x["reset_completion_peak"] for x in negatives
                  if x["report_only_following_positive_success"] is True]
    failed = [x["reset_completion_peak"] for x in negatives
              if x["report_only_following_positive_success"] is False]
    if successful and failed:
        success_median = float(np.median(successful))
        failed_median = float(np.median(failed))
        passed = success_median >= 0.75 and success_median >= failed_median + 0.25
        gate = "PASS" if passed else "FAIL"
        reason = {
            "successful_reset_completion_median": success_median,
            "failed_reset_completion_median": failed_median,
            "audit_only_success_definition":
                "following positive segment screw delta > 0.10 rad",
        }
    else:
        gate = "FAIL"
        reason = {
            "reason": "insufficient successful/failed report-only groups",
            "successful_count": len(successful),
            "failed_count": len(failed),
        }
    return {
        "source": str(path),
        "negative_segments": negatives,
        "B1_FEASIBILITY_GATE": gate,
        "gate_evidence": reason,
        "privileged_physics_used_for_calibration": False,
        "privileged_physics_used_for_gate_report_only": screw is not None,
    }


def main(argv=None):
    from .dataset import ContactBenchPi05Dataset
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", required=True)
    parser.add_argument("--split-manifest", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--failure-rollout")
    args = parser.parse_args(argv)
    common = dict(
        data_path=args.data,
        task="tighten_screw_with_allen_key_from_table",
        policy_hz=24,
        split_manifest=args.split_manifest,
        state_contract=STATE_CONTRACT_PROGRESS24,
    )
    train = ContactBenchPi05Dataset(**common, split="train")
    validation = ContactBenchPi05Dataset(**common, split="validation")
    train_poses, train_times, train_ids = _sequences(train)
    val_poses, val_times, val_ids = _sequences(validation)
    positive = calibrate_qualified_cycle_memory(train_poses, train_times)
    negative = calibrate_negative_reset_memory(
        train_poses, train_times, positive)
    report = {
        "state_contract":
            "relative_eef_10d_measured_path_qualified_cycle_recovery_32d",
        "state_dim": 32,
        "positive_qualification_calibration": positive,
        "negative_reset_calibration": negative,
        "train_episode_summary": [
            _episode_summary(*values, positive, negative)
            for values in zip(train_ids, train_poses, train_times)],
        "validation_summary": [
            _episode_summary(*values, positive, negative)
            for values in zip(val_ids, val_poses, val_times)],
        "failure_rollout": (
            None if args.failure_rollout is None else
            _rollout_segments(args.failure_rollout, positive, negative)),
        "fit_split": "train",
        "privileged_labels_used": False,
        "validation_refit": False,
        "seed35_read": False,
        "leakage_statement":
            "screw/contact/valid insertion are report-only and never enter calibration or state",
    }
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n",
        encoding="utf-8")
    print(json.dumps({
        "output": str(output),
        "negative_segment_count": negative["negative_segment_count"],
        "canonical_segment_count": negative["canonical_segment_count"],
        "B1_FEASIBILITY_GATE": (
            None if report["failure_rollout"] is None
            else report["failure_rollout"]["B1_FEASIBILITY_GATE"]),
    }, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
