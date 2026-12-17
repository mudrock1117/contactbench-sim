"""R3-B2 read-only cycle recovery geometry audit."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import numpy as np

from force_bench.robot.eef_action import pose_xyzw_to_matrix
from .audit_qualified_cycle_memory import _canonical_tcp_poses
from .progress_memory import _so3_log, STATE_CONTRACT_PROGRESS24
from .qualified_cycle_memory import (
    QualifiedCycleMemory, _SegmentTracker,
    calibrate_qualified_cycle_memory, qualification_score)
from .qualified_cycle_recovery_memory import (
    QualifiedCycleRecoveryMemory, calibrate_negative_reset_memory)


def _safe_ratio(numerator, denominator):
    denominator = float(denominator)
    return 0.0 if abs(denominator) < 1e-12 else float(numerator) / denominator


def rotation_geometry(poses_xyzw, axis):
    poses = np.asarray(poses_xyzw, np.float64)
    axis = np.asarray(axis, np.float64)
    axis_norm = float(np.linalg.norm(axis))
    if axis.shape != (3,) or not np.isfinite(axis).all() or axis_norm < 1e-12:
        raise ValueError("cycle axis must be finite nonzero shape [3]")
    axis = axis / axis_norm
    if poses.ndim != 2 or poses.shape[1] != 7 or not len(poses):
        raise ValueError("segment poses must be nonempty [N,7]")
    transforms = np.stack([pose_xyzw_to_matrix(pose) for pose in poses])
    rotvecs = np.stack([
        _so3_log(transforms[i, :3, :3].T @ transforms[i + 1, :3, :3])
        for i in range(len(transforms) - 1)
    ]) if len(transforms) > 1 else np.zeros((0, 3), np.float64)
    magnitudes = np.linalg.norm(rotvecs, axis=1)
    projections = rotvecs @ axis
    parallel = projections[:, None] * axis if len(rotvecs) else rotvecs.copy()
    orthogonal = rotvecs - parallel
    orthogonal_magnitudes = np.linalg.norm(orthogonal, axis=1)
    so3_arc = float(magnitudes.sum())
    signed = float(projections.sum())
    dominant_abs = float(np.abs(projections).sum())
    parallel_arc = dominant_abs
    orthogonal_arc = float(orthogonal_magnitudes.sum())
    valid = magnitudes > 1e-12
    alignment = (
        (rotvecs[valid] / magnitudes[valid, None]) @ (-axis)
        if valid.any() else np.zeros(0, np.float64))
    weighted_alignment = (
        float(np.sum(alignment * magnitudes[valid]) / magnitudes[valid].sum())
        if valid.any() and magnitudes[valid].sum() > 1e-12 else 0.0)
    relative = transforms[0, :3, :3].T @ transforms[-1, :3, :3]
    relative_rotvec = _so3_log(relative)
    return {
        "signed_dominant_rotation_rad": signed,
        "dominant_abs_arc_rad": dominant_abs,
        "so3_arc_rad": so3_arc,
        "parallel_rotation_arc_rad": parallel_arc,
        "orthogonal_rotation_arc_rad": orthogonal_arc,
        "axis_efficiency": abs(_safe_ratio(signed, so3_arc)),
        "off_axis_fraction": _safe_ratio(orthogonal_arc, so3_arc),
        "dominant_cancellation_ratio": float(np.clip(
            1.0 - abs(_safe_ratio(signed, dominant_abs)), 0.0, 1.0)),
        "alignment_mean": float(np.mean(alignment)) if len(alignment) else 0.0,
        "alignment_median": float(np.median(alignment)) if len(alignment) else 0.0,
        "alignment_p10": float(np.percentile(alignment, 10)) if len(alignment) else 0.0,
        "alignment_p90": float(np.percentile(alignment, 90)) if len(alignment) else 0.0,
        "alignment_fraction_gt_0_8": float(np.mean(alignment > 0.8)) if len(alignment) else 0.0,
        "alignment_fraction_gt_0_5": float(np.mean(alignment > 0.5)) if len(alignment) else 0.0,
        "alignment_fraction_lt_0": float(np.mean(alignment < 0.0)) if len(alignment) else 0.0,
        "alignment_weighted_mean": weighted_alignment,
        "relative_orientation_rotvec": relative_rotvec.astype(float).tolist(),
        "relative_orientation_angle_rad": float(np.linalg.norm(relative_rotvec)),
        "_rotvecs": rotvecs,
        "_transforms": transforms,
    }


def translation_geometry(poses_xyzw):
    poses = np.asarray(poses_xyzw, np.float64)
    transforms = np.stack([pose_xyzw_to_matrix(pose) for pose in poses])
    positions = transforms[:, :3, 3]
    steps = np.diff(positions, axis=0)
    path = float(np.linalg.norm(steps, axis=1).sum()) if len(steps) else 0.0
    net_world = positions[-1] - positions[0]
    net_start = transforms[0, :3, :3].T @ net_world
    displacements_start = (
        transforms[0, :3, :3].T @ (positions - positions[0]).T).T
    net = float(np.linalg.norm(net_world))
    return {
        "translation_path_m": path,
        "net_translation_m": net,
        "path_efficiency": _safe_ratio(net, path),
        "endpoint_translation_start_frame_m": net_start.astype(float).tolist(),
        "max_excursion_from_start_m": float(
            np.linalg.norm(displacements_start, axis=1).max()),
        "_displacements_start": displacements_start,
    }


def _resample(values, count=64):
    values = np.asarray(values, np.float64)
    if values.ndim == 1:
        values = values[:, None]
    if not len(values):
        return np.zeros((count, values.shape[1]), np.float64)
    if len(values) == 1:
        return np.repeat(values, count, axis=0)
    source = np.linspace(0.0, 1.0, len(values))
    target = np.linspace(0.0, 1.0, count)
    return np.stack([
        np.interp(target, source, values[:, column])
        for column in range(values.shape[1])
    ], axis=1)


def segment_geometry(poses_xyzw, timestamps, axis, *, trajectory_points=64):
    poses = np.asarray(poses_xyzw, np.float64)
    times = np.asarray(timestamps, np.float64)
    rotation = rotation_geometry(poses, axis)
    translation = translation_geometry(poses)
    rotvecs = rotation.pop("_rotvecs")
    rotation.pop("_transforms")
    displacements = translation.pop("_displacements_start")
    projections = rotvecs @ (np.asarray(axis) / np.linalg.norm(axis))
    orthogonal = rotvecs - projections[:, None] * (
        np.asarray(axis) / np.linalg.norm(axis))
    cumulative = np.c_[
        np.r_[0.0, np.cumsum(projections)],
        np.r_[0.0, np.cumsum(np.linalg.norm(rotvecs, axis=1))],
        np.r_[0.0, np.cumsum(np.linalg.norm(orthogonal, axis=1))],
    ]
    trajectory = np.c_[cumulative, displacements]
    return {
        **rotation,
        **translation,
        "duration_s": float(times[-1] - times[0]) if len(times) > 1 else 0.0,
        "trajectory_columns": [
            "cumulative_signed_dominant_rotation_rad",
            "cumulative_so3_arc_rad",
            "cumulative_orthogonal_arc_rad",
            "displacement_start_x_m",
            "displacement_start_y_m",
            "displacement_start_z_m",
        ],
        "trajectory_64": _resample(trajectory, trajectory_points).astype(float).tolist(),
    }


def extract_segment_slices(poses, timestamps, axis, segmenter):
    """Use the frozen tracker and recover its pre-confirmation frame slices."""
    tracker = _SegmentTracker(axis=np.asarray(axis), **dict(segmenter))
    start = 0
    pending_start = None
    rows = []
    for index, (pose, timestamp) in enumerate(zip(poses, timestamps)):
        pending_before = abs(tracker._pending_signed)
        event = tracker.update(pose, timestamp)
        pending_after = abs(tracker._pending_signed)
        if pending_before <= 1e-15 and pending_after > 1e-15:
            pending_start = index
        elif pending_after <= 1e-15 and event is None:
            pending_start = None
        if event is not None:
            end = max(start, (pending_start if pending_start is not None else index) - 1)
            rows.append({
                "event": dict(event),
                "start_index": int(start),
                "end_index": int(end),
                "confirmation_index": int(index),
            })
            start = pending_start if pending_start is not None else index
            pending_start = None
    return rows


def _orientation_distance(a, b):
    ra = pose_xyzw_to_matrix(np.r_[np.zeros(3), a])[:3, :3]
    rb = pose_xyzw_to_matrix(np.r_[np.zeros(3), b])[:3, :3]
    return float(np.linalg.norm(_so3_log(ra.T @ rb)))


def _canonical_model(records):
    if not records:
        raise ValueError("no train canonical negative reset segments")
    endpoints = np.asarray([
        record["geometry"]["endpoint_translation_start_frame_m"]
        for record in records], np.float64)
    rel_rotvecs = np.asarray([
        record["geometry"]["relative_orientation_rotvec"]
        for record in records], np.float64)
    # Local SO(3) medoid avoids averaging Euler angles.
    matrices = []
    for rotvec in rel_rotvecs:
        angle = np.linalg.norm(rotvec)
        if angle < 1e-12:
            quaternion = np.array([0., 0., 0., 1.])
        else:
            quaternion = np.r_[np.sin(angle/2) * rotvec/angle, np.cos(angle/2)]
        matrices.append(quaternion)
    pairwise = np.zeros((len(matrices), len(matrices)))
    for i in range(len(matrices)):
        for j in range(i + 1, len(matrices)):
            pairwise[i, j] = pairwise[j, i] = _orientation_distance(
                matrices[i], matrices[j])
    medoid = int(np.argmin(pairwise.sum(axis=1)))
    trajectories = np.asarray([
        record["geometry"]["trajectory_64"] for record in records], np.float64)
    paths = np.asarray([
        record["geometry"]["translation_path_m"] for record in records])
    endpoint_median = np.median(endpoints, axis=0)
    endpoint_scale = np.maximum(
        1.4826 * np.median(np.abs(endpoints - endpoint_median), axis=0),
        1e-4,
    )
    path_median = float(np.median(paths))
    path_scale = max(
        float(1.4826 * np.median(np.abs(paths - path_median))),
        0.10 * abs(path_median),
        1e-4,
    )
    return {
        "endpoint_translation_median_start_frame_m":
            endpoint_median.astype(float).tolist(),
        "endpoint_translation_robust_scale_m":
            endpoint_scale.astype(float).tolist(),
        "relative_orientation_medoid_rotvec":
            rel_rotvecs[medoid].astype(float).tolist(),
        "translation_path_median_m": path_median,
        "translation_path_robust_scale_m": path_scale,
        "trajectory_median": np.median(trajectories, axis=0).astype(float).tolist(),
        "trajectory_p10": np.percentile(trajectories, 10, axis=0).astype(float).tolist(),
        "trajectory_p90": np.percentile(trajectories, 90, axis=0).astype(float).tolist(),
    }


def _compare_to_canonical(record, canonical):
    geometry = record["geometry"]
    endpoint = np.asarray(geometry["endpoint_translation_start_frame_m"])
    canonical_endpoint = np.asarray(
        canonical["endpoint_translation_median_start_frame_m"])
    relative = np.asarray(geometry["relative_orientation_rotvec"])
    reference = np.asarray(canonical["relative_orientation_medoid_rotvec"])
    def quat(rotvec):
        angle = np.linalg.norm(rotvec)
        return (np.array([0.,0.,0.,1.]) if angle < 1e-12 else
                np.r_[np.sin(angle/2)*rotvec/angle, np.cos(angle/2)])
    trajectory = np.asarray(geometry["trajectory_64"])
    median = np.asarray(canonical["trajectory_median"])
    p10 = np.asarray(canonical["trajectory_p10"])
    p90 = np.asarray(canonical["trajectory_p90"])
    outside = np.any((trajectory < p10) | (trajectory > p90), axis=1)
    first_outside = int(np.argmax(outside)) if outside.any() else None
    endpoint_delta = endpoint - canonical_endpoint
    endpoint_scale = np.asarray(
        canonical["endpoint_translation_robust_scale_m"])
    trajectory_rmse = np.sqrt(np.mean((trajectory - median) ** 2, axis=0))
    orientation_error = _orientation_distance(quat(relative), quat(reference))
    geometry.update({
        "endpoint_translation_error_m": float(
            np.linalg.norm(endpoint_delta)),
        "endpoint_translation_robust_z": (
            endpoint_delta / endpoint_scale).astype(float).tolist(),
        "endpoint_translation_robust_deviation": float(np.linalg.norm(
            endpoint_delta / endpoint_scale)),
        "endpoint_orientation_error_rad": orientation_error,
        "endpoint_orientation_error_deg": float(np.degrees(orientation_error)),
        "path_inflation_ratio": _safe_ratio(
            geometry["translation_path_m"],
            canonical["translation_path_median_m"]),
        "path_robust_z": _safe_ratio(
            geometry["translation_path_m"]
            - canonical["translation_path_median_m"],
            canonical["translation_path_robust_scale_m"]),
        "trajectory_rmse_to_expert_median": float(np.sqrt(np.mean(
            (trajectory - median) ** 2))),
        "trajectory_rmse_by_column": trajectory_rmse.astype(float).tolist(),
        "first_trajectory_point_outside_expert_band": first_outside,
    })
    return record


def _episode_records(episode_id, poses, times, positive, negative):
    slices = extract_segment_slices(
        poses, times, positive["cycle_axis"], positive["segmenter"])
    rows = []
    for index, segment in enumerate(slices):
        start, end = segment["start_index"], segment["end_index"]
        event = segment["event"]
        rows.append({
            "source": "expert",
            "episode_id": episode_id,
            "segment_index": index,
            "direction": event["direction"],
            "start_timestamp": float(times[start]),
            "end_timestamp": float(times[end]),
            "segmenter_event": dict(event),
            "geometry": segment_geometry(
                poses[start:end+1], times[start:end+1],
                positive["cycle_axis"]),
            "positive_qualification_score":
                qualification_score(event, positive),
        })
    return rows


def main(argv=None):
    from .dataset import ContactBenchPi05Dataset
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", required=True)
    parser.add_argument("--split-manifest", required=True)
    parser.add_argument("--physics-steps", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args(argv)
    common = dict(
        data_path=args.data,
        task="tighten_screw_with_allen_key_from_table",
        policy_hz=24,
        split_manifest=args.split_manifest,
        state_contract=STATE_CONTRACT_PROGRESS24)
    train = ContactBenchPi05Dataset(**common, split="train")
    validation = ContactBenchPi05Dataset(**common, split="validation")
    def sequences(dataset):
        rows = []
        for episode_id, episode in dataset.episodes.items():
            count = len(episode["actions"])
            rows.append((episode_id,
                         np.asarray(episode["action_anchor_tcp_pose_world_xyzw"][:count]),
                         np.asarray(episode["timestamps"][:count])))
        return rows
    train_sequences = sequences(train)
    validation_sequences = sequences(validation)
    positive = calibrate_qualified_cycle_memory(
        [x[1] for x in train_sequences], [x[2] for x in train_sequences])
    negative = calibrate_negative_reset_memory(
        [x[1] for x in train_sequences], [x[2] for x in train_sequences],
        positive)
    expert_all = sum([
        _episode_records(*row, positive, negative)
        for row in train_sequences], [])
    negative_magnitudes = np.asarray([
        -record["geometry"]["signed_dominant_rotation_rad"]
        for record in expert_all if record["direction"] < 0])
    initial = float(np.median(negative_magnitudes))
    expert_canonical = [
        record for record in expert_all
        if record["direction"] < 0
        and -record["geometry"]["signed_dominant_rotation_rad"] >= 0.60 * initial]
    canonical = _canonical_model(expert_canonical)
    expert_canonical = [
        _compare_to_canonical(record, canonical)
        for record in expert_canonical]

    with np.load(args.physics_steps, allow_pickle=False) as data:
        rollout_times = np.asarray(data["timestamp"], np.float64)
        rollout_poses = _canonical_tcp_poses(data["tcp_world"])
        screw = (np.asarray(data["screw_angle_rad"], np.float64)
                 if "screw_angle_rad" in data else None)
    slices = extract_segment_slices(
        rollout_poses, rollout_times, positive["cycle_axis"],
        positive["segmenter"])
    recovery = QualifiedCycleRecoveryMemory(positive, negative)
    recovery_states = np.stack([
        recovery.update(pose, timestamp)
        for pose, timestamp in zip(rollout_poses, rollout_times)])
    rollout_records = []
    for index, segment in enumerate(slices):
        start, end = segment["start_index"], segment["end_index"]
        event = segment["event"]
        record = {
            "source": "rollout",
            "segment_index": index,
            "direction": event["direction"],
            "start_timestamp": float(rollout_times[start]),
            "end_timestamp": float(rollout_times[end]),
            "segmenter_event": dict(event),
            "geometry": segment_geometry(
                rollout_poses[start:end+1], rollout_times[start:end+1],
                positive["cycle_axis"]),
            "positive_qualification_score":
                qualification_score(event, positive),
            "reset_completion_peak": float(
                recovery_states[start:end+1, 7].max()),
            "reset_completion_end": float(recovery_states[end, 7]),
            "qualified_progress_start": float(recovery_states[start, 5]),
            "qualified_progress_end": float(recovery_states[end, 5]),
        }
        rollout_records.append(_compare_to_canonical(record, canonical))
    for i, record in enumerate(rollout_records):
        next_positive = next(
            (candidate for candidate in rollout_records[i+1:]
             if candidate["direction"] > 0), None)
        delta = None
        if screw is not None and next_positive is not None:
            start_index = int(np.searchsorted(
                rollout_times, record["end_timestamp"], side="right") - 1)
            next_index = int(np.searchsorted(
                rollout_times, next_positive["end_timestamp"], side="right") - 1)
            delta = float(screw[next_index] - screw[start_index])
        record["report_only_following_positive_screw_delta_rad"] = delta
        record["report_only_group"] = (
            None if delta is None else "S" if delta > 0.10 else "F")

    focus_intervals = (
        (0.02, 6.57), (10.67, 14.80), (23.33, 43.80),
        (47.67, 58.32), (58.53, 59.28),
    )
    if not rollout_records:
        raise ValueError("failure rollout contains no completed cycle segments")
    focus_segments = []
    for requested_start, requested_end in focus_intervals:
        overlaps = [
            (max(0.0, min(row["end_timestamp"], requested_end)
                     - max(row["start_timestamp"], requested_start)), row)
            for row in rollout_records
        ]
        overlap, selected = max(overlaps, key=lambda item: item[0])
        focus_segments.append({
            "requested_interval_s": [requested_start, requested_end],
            "matched_overlap_s": float(overlap),
            "segment": selected if overlap > 0.0 else None,
        })

    validation_records = sum([
        _episode_records(*row, positive, negative)
        for row in validation_sequences], [])
    validation_negative_report_only = [
        _compare_to_canonical(record, canonical)
        for record in validation_records if record["direction"] < 0
    ]
    report = {
        "fit_split": "train",
        "seed35_read": False,
        "validation_refit": False,
        "privileged_labels_used_for_geometry": False,
        "privileged_labels_used_for_grouping_report_only": True,
        "cycle_axis": positive["cycle_axis"],
        "canonical_negative_calibration": negative,
        "canonical_geometry": canonical,
        "group_E_expert_canonical": expert_canonical,
        "validation_report_only": validation_negative_report_only,
        "rollout_segments": rollout_records,
        "focus_rollout_segments": focus_segments,
        "group_S_successful_rollout_resets": [
            row for row in rollout_records
            if row["direction"] < 0 and row["report_only_group"] == "S"],
        "group_F_failed_rollout_resets": [
            row for row in rollout_records
            if row["direction"] < 0 and row["report_only_group"] == "F"],
        "R3_B2_PRIMARY_FAILURE_MODE": "INCONCLUSIVE",
        "NEXT_STATE_RECOMMENDATION": {
            "candidate": None,
            "reason": "requires server audit evidence; no state is proposed by code",
        },
    }
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n",
        encoding="utf-8")
    print(json.dumps({
        "output": str(output),
        "expert_canonical_resets": len(expert_canonical),
        "rollout_segments": len(rollout_records),
        "primary_failure_mode": report["R3_B2_PRIMARY_FAILURE_MODE"],
    }, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())


