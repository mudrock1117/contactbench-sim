"""R3-C1 train-only directional-persistence feasibility audit."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import numpy as np

from .audit_qualified_cycle_memory import _canonical_tcp_poses
from .audit_cycle_recovery_geometry import extract_segment_slices, segment_geometry
from .progress_memory import STATE_CONTRACT_PROGRESS24
from .qualified_cycle_memory import calibrate_qualified_cycle_memory
from .qualified_cycle_recovery_memory import (
    QualifiedCycleRecoveryMemory, calibrate_negative_reset_memory)
from .directional_persistence_memory import (
    DIRECTIONAL_PERSISTENCE_EPS_MOTION_RAD,
    DirectionalPersistenceMemory,
)

AUDIT_MOTION_THRESHOLD_RAD = 1e-4


def _distribution(values):
    values = np.asarray(values, np.float64)
    if not len(values) or not np.isfinite(values).all():
        return None
    return {
        "median": float(np.median(values)),
        "p10": float(np.percentile(values, 10)),
        "p25": float(np.percentile(values, 25)),
        "p75": float(np.percentile(values, 75)),
        "p90": float(np.percentile(values, 90)),
        "min": float(values.min()),
        "max": float(values.max()),
    }


def _segment_persistence(geometry):
    dominant_abs = float(geometry["dominant_abs_arc_rad"])
    if dominant_abs < DIRECTIONAL_PERSISTENCE_EPS_MOTION_RAD:
        return 0.0
    return float(np.clip(
        abs(float(geometry["signed_dominant_rotation_rad"])) / dominant_abs,
        0.0, 1.0))


def _expert_records(dataset, calibration):
    records = []
    axis = np.asarray(calibration["cycle_axis"], np.float64)
    segmenter = calibration["segmenter"]
    for episode_id, episode in dataset.episodes.items():
        count = len(episode["actions"])
        poses = np.asarray(
            episode["action_anchor_tcp_pose_world_xyzw"][:count], np.float64)
        times = np.asarray(episode["timestamps"][:count], np.float64)
        for index, segment in enumerate(
                extract_segment_slices(poses, times, axis, segmenter)):
            start, end = segment["start_index"], segment["end_index"]
            geometry = segment_geometry(
                poses[start:end + 1], times[start:end + 1], axis)
            records.append({
                "episode_id": str(episode_id),
                "segment_index": int(index),
                "start_timestamp": float(times[start]),
                "end_timestamp": float(times[end]),
                "direction": int(segment["event"]["direction"]),
                "signed_dominant_rotation_rad":
                    float(geometry["signed_dominant_rotation_rad"]),
                "dominant_abs_arc_rad":
                    float(geometry["dominant_abs_arc_rad"]),
                "so3_arc_rad": float(geometry["so3_arc_rad"]),
                "directional_persistence": _segment_persistence(geometry),
            })
    return records


def _rollout_trace(poses, times, positive, negative):
    persistence = DirectionalPersistenceMemory(positive)
    recovery = QualifiedCycleRecoveryMemory(positive, negative)
    rows = []
    for pose, timestamp in zip(poses, times):
        persistence_state = persistence.update(pose, timestamp)
        recovery_state = recovery.update(pose, timestamp)
        rows.append({
            "persistence": float(persistence_state[7]),
            "dominant_abs": float(persistence.dominant_abs),
            "positive_completion": float(persistence_state[6]),
            "reset_completion": float(recovery_state[7]),
        })
    return rows


def _rollout_records(poses, times, screw, positive, negative):
    axis = np.asarray(positive["cycle_axis"], np.float64)
    segments = extract_segment_slices(
        poses, times, axis, positive["segmenter"])
    trace = _rollout_trace(poses, times, positive, negative)
    records = []
    for index, segment in enumerate(segments):
        start, end = segment["start_index"], segment["end_index"]
        geometry = segment_geometry(
            poses[start:end + 1], times[start:end + 1], axis)
        trajectory = np.asarray([
            trace[i]["persistence"] for i in range(start, end + 1)
        ], np.float64)
        motion = np.asarray([
            trace[i]["dominant_abs"] for i in range(start, end + 1)
        ], np.float64)
        valid = motion >= AUDIT_MOTION_THRESHOLD_RAD
        valid_values = trajectory[valid]
        record = {
            "segment_index": int(index),
            "start_timestamp": float(times[start]),
            "end_timestamp": float(times[end]),
            "direction": int(segment["event"]["direction"]),
            "signed_dominant_rotation_rad":
                float(geometry["signed_dominant_rotation_rad"]),
            "dominant_abs_arc_rad":
                float(geometry["dominant_abs_arc_rad"]),
            "so3_arc_rad": float(geometry["so3_arc_rad"]),
            "persistence_end": float(trajectory[-1]),
            "persistence_min_after_motion_threshold": (
                None if not len(valid_values) else float(valid_values.min())),
            "persistence_mean_after_motion_threshold": (
                None if not len(valid_values) else float(valid_values.mean())),
            "fraction_below_0_5": (
                None if not len(valid_values)
                else float(np.mean(valid_values < 0.5))),
            "fraction_below_0_7": (
                None if not len(valid_values)
                else float(np.mean(valid_values < 0.7))),
            "persistence_trajectory": trajectory.astype(float).tolist(),
            "positive_completion_peak_report_only": float(max(
                trace[i]["positive_completion"] for i in range(start, end + 1))),
            "reset_completion_peak_report_only": float(max(
                trace[i]["reset_completion"] for i in range(start, end + 1))),
        }
        records.append(record)
    for i, record in enumerate(records):
        following = next(
            (candidate for candidate in records[i + 1:]
             if candidate["direction"] > 0), None)
        delta = None
        if screw is not None and following is not None:
            start_index = int(np.searchsorted(
                times, record["end_timestamp"], side="right") - 1)
            end_index = int(np.searchsorted(
                times, following["end_timestamp"], side="right") - 1)
            delta = float(screw[end_index] - screw[start_index])
        record["following_positive_screw_delta_rad_report_only"] = delta
        record["group_report_only"] = (
            None if record["direction"] >= 0 or delta is None
            else "S" if delta > 0.10 else "F")
    return records


def _gate(expert_positive, expert_negative, rollout):
    positive = _distribution([
        row["directional_persistence"] for row in expert_positive])
    negative = _distribution([
        row["directional_persistence"] for row in expert_negative])
    successful = [
        row["persistence_mean_after_motion_threshold"] for row in rollout
        if row["direction"] < 0 and row["group_report_only"] == "S"
        and row["persistence_mean_after_motion_threshold"] is not None]
    failed = [
        row["persistence_mean_after_motion_threshold"] for row in rollout
        if row["direction"] < 0 and row["group_report_only"] == "F"
        and row["persistence_mean_after_motion_threshold"] is not None]
    key = [
        row for row in rollout
        if row["direction"] < 0
        and min(row["end_timestamp"], 37.67)
        - max(row["start_timestamp"], 17.60) > 0.0]
    evidence = {
        "expert_positive_median_at_least_0_85":
            positive is not None and positive["median"] >= 0.85,
        "expert_negative_median_at_least_0_85":
            negative is not None and negative["median"] >= 0.85,
        "successful_rollout_mean_median_at_least_0_75":
            bool(successful) and float(np.median(successful)) >= 0.75,
        "failed_rollout_mean_median_below_0_70":
            bool(failed) and float(np.median(failed)) < 0.70,
        "expert_failed_separation_at_least_0_15": (
            negative is not None and bool(failed)
            and negative["median"] - float(np.median(failed)) >= 0.15),
        "key_failure_interval_distinguished": bool(key) and any(
            row["persistence_min_after_motion_threshold"] is not None
            and row["persistence_min_after_motion_threshold"] < 0.5
            and row["persistence_mean_after_motion_threshold"] < 0.7
            for row in key),
    }
    return ("PASS" if all(evidence.values()) else "FAIL"), evidence


def main(argv=None):
    from .dataset import ContactBenchPi05Dataset
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", required=True)
    parser.add_argument("--split-manifest", required=True)
    parser.add_argument("--failure-rollout", required=True)
    parser.add_argument("--output", required=True)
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

    def sequences(dataset):
        poses, times = [], []
        for episode in dataset.episodes.values():
            count = len(episode["actions"])
            poses.append(np.asarray(
                episode["action_anchor_tcp_pose_world_xyzw"][:count],
                np.float64))
            times.append(np.asarray(episode["timestamps"][:count], np.float64))
        return poses, times

    train_poses, train_times = sequences(train)
    positive = calibrate_qualified_cycle_memory(train_poses, train_times)
    negative = calibrate_negative_reset_memory(
        train_poses, train_times, positive)
    train_records = _expert_records(train, positive)
    validation_records = _expert_records(validation, positive)
    expert_positive = [row for row in train_records if row["direction"] > 0]
    expert_negative = [row for row in train_records if row["direction"] < 0]

    with np.load(args.failure_rollout, allow_pickle=False) as data:
        times = np.asarray(data["timestamp"], np.float64)
        poses = _canonical_tcp_poses(data["tcp_world"])
        screw = (np.asarray(data["screw_angle_rad"], np.float64)
                 if "screw_angle_rad" in data else None)
    rollout = _rollout_records(
        poses, times, screw, positive, negative)
    gate, evidence = _gate(expert_positive, expert_negative, rollout)
    report = {
        "fit_split": "train",
        "validation_refit": False,
        "seed35_read": False,
        "privileged_labels_used_for_state": False,
        "privileged_screw_used_for_grouping_report_only": screw is not None,
        "directional_persistence_semantics":
            "abs(current_segment_signed_dominant_rotation) / "
            "current_segment_dominant_absolute_arc",
        "near_zero_motion_epsilon_rad":
            DIRECTIONAL_PERSISTENCE_EPS_MOTION_RAD,
        "audit_motion_threshold_rad": AUDIT_MOTION_THRESHOLD_RAD,
        "cycle_axis": positive["cycle_axis"],
        "expert_positive_segments": expert_positive,
        "expert_negative_segments": expert_negative,
        "expert_positive_persistence":
            _distribution([x["directional_persistence"] for x in expert_positive]),
        "expert_negative_persistence":
            _distribution([x["directional_persistence"] for x in expert_negative]),
        "validation_report_only": validation_records,
        "failure_rollout_segments": rollout,
        "R3_C1_FEASIBILITY_GATE": gate,
        "gate_evidence": evidence,
        "TRAIN_R3_C1": "WAIT",
    }
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n",
        encoding="utf-8")
    print(json.dumps({
        "output": str(output),
        "R3_C1_FEASIBILITY_GATE": gate,
        "TRAIN_R3_C1": "WAIT",
    }, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
