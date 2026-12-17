"""R3-C2 read-only canonical recovery geometry feasibility audit."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import numpy as np

from force_bench.robot.eef_action import pose_xyzw_to_matrix
from .audit_qualified_cycle_memory import _canonical_tcp_poses
from .audit_cycle_recovery_geometry import extract_segment_slices, segment_geometry
from .progress_memory import _so3_log, STATE_CONTRACT_PROGRESS24
from .qualified_cycle_memory import (
    calibrate_qualified_cycle_memory, qualification_score)
from .qualified_cycle_recovery_memory import calibrate_negative_reset_memory

CANONICAL_POINTS = 64
PHASE_GRID = np.linspace(0.0, 1.0, CANONICAL_POINTS)
REPORT_PHASE_GRID = np.linspace(0.0, 1.0, 11)
ROLE_QUALIFICATION_MIN = 0.5
SEPARATION_CONSECUTIVE_SAMPLES = 3
ROTATION_SCALE_FLOOR_RAD = np.deg2rad(0.25)
TRANSLATION_SCALE_FLOOR_M = 0.00025


def _reject_seed35_path(path):
    parts = {part.lower() for part in Path(path).parts}
    if parts & {"seed35", "seed_35"}:
        raise ValueError("Seed35 is sealed and cannot be used")


def _so3_exp(rotvec):
    vector = np.asarray(rotvec, np.float64)
    angle = float(np.linalg.norm(vector))
    if angle < 1e-12:
        skew = np.array([
            [0.0, -vector[2], vector[1]],
            [vector[2], 0.0, -vector[0]],
            [-vector[1], vector[0], 0.0],
        ])
        return np.eye(3) + skew
    axis = vector / angle
    skew = np.array([
        [0.0, -axis[2], axis[1]],
        [axis[2], 0.0, -axis[0]],
        [-axis[1], axis[0], 0.0],
    ])
    return np.eye(3) + np.sin(angle) * skew + (1.0 - np.cos(angle)) * (skew @ skew)


def orientation_error_rad(reference, actual):
    reference = np.asarray(reference, np.float64)
    actual = np.asarray(actual, np.float64)
    if reference.shape != (3, 3) or actual.shape != (3, 3):
        raise ValueError("orientation error requires two [3,3] matrices")
    return float(np.linalg.norm(_so3_log(reference.T @ actual)))


def _monotonic_phase(phase):
    values = np.asarray(phase, np.float64)
    if values.ndim != 1 or not len(values) or not np.isfinite(values).all():
        raise ValueError("phase must be finite nonempty [N]")
    return np.maximum.accumulate(np.clip(values, 0.0, 1.0))


def interpolate_pose_trajectory(phase, translations, rotations, query):
    """Interpolate an observed prefix trajectory at a causal phase value."""
    phase = _monotonic_phase(phase)
    translations = np.asarray(translations, np.float64)
    rotations = np.asarray(rotations, np.float64)
    query = float(np.clip(query, 0.0, 1.0))
    if translations.shape != (len(phase), 3):
        raise ValueError("translations must be [N,3]")
    if rotations.shape != (len(phase), 3, 3):
        raise ValueError("rotations must be [N,3,3]")
    upper = int(np.searchsorted(phase, query, side="left"))
    if upper <= 0:
        return translations[0].copy(), rotations[0].copy()
    if upper >= len(phase):
        return translations[-1].copy(), rotations[-1].copy()
    lower = upper - 1
    span = float(phase[upper] - phase[lower])
    alpha = 0.0 if span < 1e-12 else (query - phase[lower]) / span
    translation = (
        (1.0 - alpha) * translations[lower] + alpha * translations[upper])
    relative = rotations[lower].T @ rotations[upper]
    rotation = rotations[lower] @ _so3_exp(alpha * _so3_log(relative))
    return translation, rotation


def causal_phase_proxy(signed_dominant_rotation_rad, reference_negative_rotation_rad):
    reference = float(reference_negative_rotation_rad)
    if not np.isfinite(reference) or reference <= 0:
        raise ValueError("negative rotation reference must be finite and positive")
    signed = float(signed_dominant_rotation_rad)
    if not np.isfinite(signed):
        raise ValueError("signed rotation must be finite")
    return float(np.clip(abs(signed) / reference, 0.0, 1.0))


def _trajectory_frames(poses, axis, reference_negative_rotation_rad, cycle_anchor):
    transforms = np.stack([pose_xyzw_to_matrix(pose) for pose in poses])
    axis = np.asarray(axis, np.float64)
    axis = axis / np.linalg.norm(axis)
    rotvecs = np.asarray([
        _so3_log(transforms[i, :3, :3].T @ transforms[i + 1, :3, :3])
        for i in range(len(transforms) - 1)
    ])
    increments = rotvecs @ axis
    signed = np.r_[0.0, np.cumsum(increments)]
    dominant_abs = np.r_[0.0, np.cumsum(np.abs(increments))]
    so3_arc = np.r_[0.0, np.cumsum(np.linalg.norm(rotvecs, axis=1))]
    phase = np.asarray([
        causal_phase_proxy(value, reference_negative_rotation_rad)
        for value in signed
    ])
    start = transforms[0]
    anchor = pose_xyzw_to_matrix(cycle_anchor)
    local_t = np.stack([
        start[:3, :3].T @ (transform[:3, 3] - start[:3, 3])
        for transform in transforms
    ])
    local_r = np.stack([
        start[:3, :3].T @ transform[:3, :3] for transform in transforms])
    anchor_t = np.stack([
        anchor[:3, :3].T @ (transform[:3, 3] - anchor[:3, 3])
        for transform in transforms
    ])
    anchor_r = np.stack([
        anchor[:3, :3].T @ transform[:3, :3] for transform in transforms])
    return {
        "phase": phase,
        "signed": signed,
        "dominant_abs": dominant_abs,
        "so3_arc": so3_arc,
        "local_translation": local_t,
        "local_rotation": local_r,
        "anchor_translation": anchor_t,
        "anchor_rotation": anchor_r,
    }


def _resample_frames(frames, grid):
    result = {}
    for reference in ("local", "anchor"):
        translations, rotations = [], []
        for phase in grid:
            translation, rotation = interpolate_pose_trajectory(
                frames["phase"], frames[f"{reference}_translation"],
                frames[f"{reference}_rotation"], phase)
            translations.append(translation)
            rotations.append(rotation)
        result[f"{reference}_translation"] = np.asarray(translations)
        result[f"{reference}_rotation"] = np.asarray(rotations)
    return result


def _rotation_medoid(rotations):
    rotations = np.asarray(rotations, np.float64)
    distances = np.zeros((len(rotations), len(rotations)), np.float64)
    for i in range(len(rotations)):
        for j in range(i + 1, len(rotations)):
            value = orientation_error_rad(rotations[i], rotations[j])
            distances[i, j] = distances[j, i] = value
    return rotations[int(np.argmin(distances.sum(axis=1)))].copy()


def _robust_scale(values, floor):
    values = np.asarray(values, np.float64)
    median = np.median(values, axis=0)
    mad = np.median(np.abs(values - median), axis=0)
    return np.maximum(1.4826 * mad, floor)


def build_canonical_trajectory(resampled_records, grid=PHASE_GRID):
    if not resampled_records:
        raise ValueError("canonical recovery requires train records")
    output = {"phase": np.asarray(grid, np.float64).astype(float).tolist()}
    for reference in ("local", "anchor"):
        translations = np.stack([
            record[f"{reference}_translation"] for record in resampled_records])
        rotations = np.stack([
            record[f"{reference}_rotation"] for record in resampled_records])
        translation_median = np.median(translations, axis=0)
        translation_scale = _robust_scale(
            translations, TRANSLATION_SCALE_FLOOR_M)
        orientation_medoid = np.stack([
            _rotation_medoid(rotations[:, phase])
            for phase in range(len(grid))
        ])
        orientation_errors = np.asarray([
            [orientation_error_rad(
                orientation_medoid[phase], episode[phase])
             for phase in range(len(grid))]
            for episode in rotations
        ])
        orientation_scale = _robust_scale(
            orientation_errors, ROTATION_SCALE_FLOOR_RAD)
        output[reference] = {
            "translation_median": translation_median.astype(float).tolist(),
            "translation_scale": translation_scale.astype(float).tolist(),
            "translation_p10": np.percentile(
                translations, 10, axis=0).astype(float).tolist(),
            "translation_p90": np.percentile(
                translations, 90, axis=0).astype(float).tolist(),
            "orientation_medoid": orientation_medoid.astype(float).tolist(),
            "orientation_error_p95_rad": np.percentile(
                orientation_errors, 95, axis=0).astype(float).tolist(),
            "orientation_scale_rad":
                np.asarray(orientation_scale).astype(float).tolist(),
        }
    return output


def geometry_errors(resampled, canonical, reference):
    translations = np.asarray(resampled[f"{reference}_translation"])
    rotations = np.asarray(resampled[f"{reference}_rotation"])
    expected_t = np.asarray(canonical[reference]["translation_median"])
    scale_t = np.asarray(canonical[reference]["translation_scale"])
    expected_r = np.asarray(canonical[reference]["orientation_medoid"])
    orientation = np.asarray([
        orientation_error_rad(expected_r[i], rotations[i])
        for i in range(len(rotations))
    ])
    translation_xyz = translations - expected_t
    translation_norm = np.linalg.norm(translation_xyz, axis=1)
    translation_robust = np.linalg.norm(translation_xyz / scale_t, axis=1)
    rotation_scale = np.asarray(
        canonical[reference]["orientation_scale_rad"])
    combined = np.sqrt(
        (orientation / rotation_scale) ** 2 + translation_robust ** 2)
    return {
        "orientation_error_rad": orientation.astype(float).tolist(),
        "orientation_error_deg": np.degrees(orientation).astype(float).tolist(),
        "translation_error_xyz_m": translation_xyz.astype(float).tolist(),
        "translation_error_norm_m": translation_norm.astype(float).tolist(),
        "translation_robust_deviation":
            translation_robust.astype(float).tolist(),
        "combined_geometry_error": combined.astype(float).tolist(),
    }


def first_clear_separation_phase(values, envelope, *, consecutive=3):
    values = np.asarray(values, np.float64)
    envelope = np.asarray(envelope, np.float64)
    if values.shape != envelope.shape:
        raise ValueError("values and envelope must have equal shape")
    exceed = values > envelope
    for start in range(0, len(exceed) - consecutive + 1):
        if bool(np.all(exceed[start:start + consecutive])):
            return float(PHASE_GRID[start])
    return None


def first_clear_separation_index(values, envelope, *, consecutive=3):
    values = np.asarray(values, np.float64)
    envelope = np.asarray(envelope, np.float64)
    if values.shape != envelope.shape:
        raise ValueError("values and envelope must have equal shape")
    exceed = values > envelope
    for start in range(0, len(exceed) - consecutive + 1):
        if bool(np.all(exceed[start:start + consecutive])):
            return int(start)
    return None


def _phase_checkpoint(record, canonical, train_records, phase):
    local = geometry_errors(record["resampled"], canonical, "local")
    anchor = geometry_errors(record["resampled"], canonical, "anchor")
    local_envelope = _metric_envelopes(
        train_records, canonical, "local")["translation"]
    anchor_envelope = _metric_envelopes(
        train_records, canonical, "anchor")["translation"]
    grid_index = int(np.argmin(np.abs(PHASE_GRID - float(phase))))
    observed_phase = _monotonic_phase(record["frames"]["phase"])
    observed_index = int(np.searchsorted(
        observed_phase, PHASE_GRID[grid_index], side="left"))
    observed_index = min(observed_index, len(observed_phase) - 1)
    timestamps = np.asarray(record["_timestamps"], np.float64)
    elapsed = float(timestamps[observed_index] - timestamps[0])
    duration = float(timestamps[-1] - timestamps[0])
    final_so3 = float(record["frames"]["so3_arc"][-1])
    final_abs = float(record["frames"]["dominant_abs"][-1])
    return {
        "segment_index": int(record["segment_index"]),
        "group_report_only": record.get("group_report_only"),
        "start_timestamp": float(timestamps[0]),
        "separation_timestamp": float(timestamps[observed_index]),
        "elapsed_seconds_from_segment_start": elapsed,
        "causal_rotation_phase": float(
            record["frames"]["phase"][observed_index]),
        "elapsed_segment_fraction_report_only": (
            0.0 if duration <= 1e-12 else elapsed / duration),
        "so3_arc_observed_rad": float(
            record["frames"]["so3_arc"][observed_index]),
        "so3_arc_fraction_of_final_segment_report_only": (
            0.0 if final_so3 <= 1e-12
            else float(record["frames"]["so3_arc"][observed_index]) / final_so3),
        "dominant_abs_arc_observed_rad": float(
            record["frames"]["dominant_abs"][observed_index]),
        "dominant_abs_arc_fraction_of_final_segment_report_only": (
            0.0 if final_abs <= 1e-12
            else float(record["frames"]["dominant_abs"][observed_index])
            / final_abs),
        "signed_dominant_rotation_observed_rad": float(
            record["frames"]["signed"][observed_index]),
        "anchor_translation_error_m": float(
            anchor["translation_error_norm_m"][grid_index]),
        "anchor_translation_expert_p95_m": float(
            anchor_envelope[grid_index]),
        "local_translation_error_m": float(
            local["translation_error_norm_m"][grid_index]),
        "local_translation_expert_p95_m": float(
            local_envelope[grid_index]),
        "future_segment_information_used_for_candidate": False,
        "future_segment_information_used_for_sanity_report_only": True,
    }


def phase_proxy_sanity_record(record, canonical, train_records):
    output = {"first_translation_separation": {}}
    for reference in ("local", "anchor"):
        errors = geometry_errors(
            record["resampled"], canonical, reference)
        envelope = _metric_envelopes(
            train_records, canonical, reference)["translation"]
        index = first_clear_separation_index(
            errors["translation_error_norm_m"], envelope,
            consecutive=SEPARATION_CONSECUTIVE_SAMPLES)
        output["first_translation_separation"][reference] = (
            None if index is None else
            _phase_checkpoint(
                record, canonical, train_records, PHASE_GRID[index]))
    output["phase_checkpoints"] = [
        _phase_checkpoint(record, canonical, train_records, phase)
        for phase in (0.05, 0.10, 0.25, 0.50)
    ]
    return output


def phase_proxy_sanity_status(failed_sanity):
    observations = [
        row["first_translation_separation"]["anchor"]
        for row in failed_sanity
        if row["first_translation_separation"]["anchor"] is not None
    ]
    if not observations:
        return "INCONCLUSIVE"
    if any(
            row["causal_rotation_phase"] <= 0.1
            and (row["elapsed_segment_fraction_report_only"] > 0.5
                 or row["so3_arc_fraction_of_final_segment_report_only"] > 0.5)
            for row in observations):
        return "FAIL"
    if all(
            row["elapsed_segment_fraction_report_only"] <= 0.30
            and row["so3_arc_fraction_of_final_segment_report_only"] <= 0.30
            for row in observations):
        return "PASS"
    return "INCONCLUSIVE"


def select_expert_canonical_recoveries(dataset, calibration, negative_reference):
    axis = np.asarray(calibration["cycle_axis"], np.float64)
    rows = []
    for episode_id, episode in dataset.episodes.items():
        count = len(episode["actions"])
        poses = np.asarray(
            episode["action_anchor_tcp_pose_world_xyzw"][:count], np.float64)
        times = np.asarray(episode["timestamps"][:count], np.float64)
        slices = extract_segment_slices(
            poses, times, axis, calibration["segmenter"])
        enriched = []
        for segment in slices:
            event = segment["event"]
            enriched.append({
                **segment,
                "qualification": qualification_score(event, calibration),
            })
        for index, segment in enumerate(enriched):
            if int(segment["event"]["direction"]) >= 0 or index == 0:
                continue
            previous = enriched[index - 1]
            following = next((
                candidate for candidate in enriched[index + 1:]
                if int(candidate["event"]["direction"]) > 0), None)
            following_exists = following is not None
            if (int(previous["event"]["direction"]) <= 0
                    or previous["qualification"] < ROLE_QUALIFICATION_MIN
                    or not following_exists):
                continue
            start, end = segment["start_index"], segment["end_index"]
            frames = _trajectory_frames(
                poses[start:end + 1], axis, negative_reference, poses[0])
            rows.append({
                "episode_id": str(episode_id),
                "start_timestamp": float(times[start]),
                "end_timestamp": float(times[end]),
                "event": dict(segment["event"]),
                "following_positive_end_timestamp": float(
                    times[following["end_index"]]),
                "frames": frames,
                "resampled": _resample_frames(frames, PHASE_GRID),
                "endpoint_geometry": segment_geometry(
                    poses[start:end + 1], times[start:end + 1], axis),
            })
    return rows



def build_rollout_segment_records(poses, times, calibration, negative_reference):
    """Extract every frozen A3 segment without expert-geometry filtering."""
    axis = np.asarray(calibration["cycle_axis"], np.float64)
    slices = extract_segment_slices(
        poses, times, axis, calibration["segmenter"])
    rows = []
    for index, segment in enumerate(slices):
        start, end = segment["start_index"], segment["end_index"]
        frames = _trajectory_frames(
            poses[start:end + 1], axis, negative_reference, poses[0])
        rows.append({
            "segment_index": int(index),
            "start_index": int(start),
            "end_index": int(end),
            "start_timestamp": float(times[start]),
            "end_timestamp": float(times[end]),
            "direction": int(segment["event"]["direction"]),
            "qualification_report_only": float(
                qualification_score(segment["event"], calibration)),
            "event": dict(segment["event"]),
            "frames": frames,
            "_timestamps": times[start:end + 1].copy(),
            "resampled": _resample_frames(frames, PHASE_GRID),
            "endpoint_geometry": segment_geometry(
                poses[start:end + 1], times[start:end + 1], axis),
        })
    return rows


def select_rollout_post_tightening_recoveries(records, times, screw):
    """Select cycle-role negative recoveries; screw is report-only grouping."""
    if screw is None:
        raise ValueError(
            "rollout screw_angle_rad is required for report-only S/F grouping")
    screw = np.asarray(screw, np.float64)
    if screw.shape != (len(times),) or not np.isfinite(screw).all():
        raise ValueError("rollout screw_angle_rad must be finite and aligned")
    effective_positive_seen = False
    selected = []
    excluded_initial = 0
    excluded_terminal = 0
    for index, record in enumerate(records):
        if record["direction"] > 0:
            delta = float(
                screw[record["end_index"]] - screw[record["start_index"]])
            record["positive_screw_delta_rad_report_only"] = delta
            if delta > 0.10:
                effective_positive_seen = True
            continue
        if record["direction"] >= 0:
            continue
        if not effective_positive_seen:
            excluded_initial += 1
            continue
        following = next((
            candidate for candidate in records[index + 1:]
            if candidate["direction"] > 0), None)
        if following is None:
            excluded_terminal += 1
            continue
        delta = float(
            screw[following["end_index"]] - screw[record["end_index"]])
        record["following_positive_end_timestamp"] = float(
            following["end_timestamp"])
        record["following_positive_screw_delta_rad_report_only"] = delta
        record["group_report_only"] = "S" if delta > 0.10 else "F"
        selected.append(record)
    return selected, {
        "rollout_post_tightening_negative_count": len(selected),
        "excluded_initial_count": int(excluded_initial),
        "excluded_terminal_count": int(excluded_terminal),
    }


def _serialize_record(record, canonical):
    output = {
        key: value for key, value in record.items()
        if key not in {"frames", "resampled", "_timestamps"}
    }
    output["phase_samples"] = PHASE_GRID.astype(float).tolist()
    output["local_geometry"] = geometry_errors(
        record["resampled"], canonical, "local")
    output["anchor_geometry"] = geometry_errors(
        record["resampled"], canonical, "anchor")
    output["phase_report_0p1"] = {
        "phase": REPORT_PHASE_GRID.astype(float).tolist(),
        "local_orientation_error_deg": np.interp(
            REPORT_PHASE_GRID, PHASE_GRID,
            output["local_geometry"]["orientation_error_deg"]).astype(float).tolist(),
        "local_translation_error_m": np.interp(
            REPORT_PHASE_GRID, PHASE_GRID,
            output["local_geometry"]["translation_error_norm_m"]).astype(float).tolist(),
        "anchor_orientation_error_deg": np.interp(
            REPORT_PHASE_GRID, PHASE_GRID,
            output["anchor_geometry"]["orientation_error_deg"]).astype(float).tolist(),
        "anchor_translation_error_m": np.interp(
            REPORT_PHASE_GRID, PHASE_GRID,
            output["anchor_geometry"]["translation_error_norm_m"]).astype(float).tolist(),
    }
    return output


def _metric_envelopes(train_records, canonical, reference):
    errors = [
        geometry_errors(record["resampled"], canonical, reference)
        for record in train_records
    ]
    return {
        "orientation": np.percentile(np.asarray([
            row["orientation_error_rad"] for row in errors]), 95, axis=0),
        "translation": np.percentile(np.asarray([
            row["translation_error_norm_m"] for row in errors]), 95, axis=0),
        "combined": np.percentile(np.asarray([
            row["combined_geometry_error"] for row in errors]), 95, axis=0),
    }


def _feasibility(train_records, validation_records, successful, failed, canonical, reference):
    results = {}
    for metric, key in (
            ("orientation", "orientation_error_rad"),
            ("translation", "translation_error_norm_m"),
            ("combined", "combined_geometry_error")):
        envelope = _metric_envelopes(train_records, canonical, reference)[metric]
        val_errors = [
            geometry_errors(row["resampled"], canonical, reference)[key]
            for row in validation_records
        ]
        success_first = [
            first_clear_separation_phase(
                geometry_errors(row["resampled"], canonical, "local")[key],
                envelope)
            for row in successful
        ]
        failed_first = [
            first_clear_separation_phase(
                geometry_errors(row["resampled"], canonical, "local")[key],
                envelope)
            for row in failed
        ]
        val_exceed_fraction = (
            0.0 if not val_errors else float(np.mean(
                np.asarray(val_errors) > envelope[None])))
        passed = (
            bool(failed_first)
            and all(value is not None and value <= 0.5 for value in failed_first)
            and all(value is None or value >= 0.8 for value in success_first)
            and val_exceed_fraction <= 0.10
        )
        results[metric] = {
            "result": "PASS" if passed else "FAIL",
            "train_p95_envelope": envelope.astype(float).tolist(),
            "validation_exceed_fraction": val_exceed_fraction,
            "successful_first_clear_separation_phase": success_first,
            "failed_first_clear_separation_phase": failed_first,
        }
    return results


def feasibility_gate_status(failed_records, recommendation):
    if not failed_records:
        return "INVALID"
    return "PASS" if recommendation.get("candidate") is not None else "FAIL"


def main(argv=None):
    from .dataset import ContactBenchPi05Dataset
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", required=True)
    parser.add_argument("--split-manifest", required=True)
    parser.add_argument("--failure-rollout", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args(argv)
    for path in (args.data, args.split_manifest, args.failure_rollout):
        _reject_seed35_path(path)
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
            times.append(np.asarray(
                episode["timestamps"][:count], np.float64))
        return poses, times

    train_poses, train_times = sequences(train)
    positive = calibrate_qualified_cycle_memory(train_poses, train_times)
    negative = calibrate_negative_reset_memory(
        train_poses, train_times, positive)
    negative_reference = float(
        negative["negative_rotation_magnitude"]["median"])
    expert_train = select_expert_canonical_recoveries(
        train, positive, negative_reference)
    expert_validation = select_expert_canonical_recoveries(
        validation, positive, negative_reference)
    canonical_inputs = [row["resampled"] for row in expert_train]
    canonical = build_canonical_trajectory(canonical_inputs)

    with np.load(args.failure_rollout, allow_pickle=False) as data:
        rollout_times = np.asarray(data["timestamp"], np.float64)
        rollout_poses = _canonical_tcp_poses(data["tcp_world"])
        screw = (np.asarray(data["screw_angle_rad"], np.float64)
                 if "screw_angle_rad" in data else None)
    rollout_all = build_rollout_segment_records(
        rollout_poses, rollout_times, positive, negative_reference)
    rollout, selection_summary = select_rollout_post_tightening_recoveries(
        rollout_all, rollout_times, screw)
    successful = [row for row in rollout if row["group_report_only"] == "S"]
    failed = [row for row in rollout if row["group_report_only"] == "F"]
    successful_sanity = [
        phase_proxy_sanity_record(row, canonical, expert_train)
        for row in successful]
    failed_sanity = [
        phase_proxy_sanity_record(row, canonical, expert_train)
        for row in failed]
    phase_proxy_status = phase_proxy_sanity_status(failed_sanity)
    critical_sanity = next((
        sanity for row, sanity in zip(failed, failed_sanity)
        if int(row["segment_index"]) == 4), None)
    critical_anchor = (
        None if critical_sanity is None else
        critical_sanity["first_translation_separation"]["anchor"])
    critical_segment_4 = (
        None if critical_anchor is None else {
            **critical_anchor,
            "rotation_phase_at_anchor_translation_separation":
                critical_anchor["causal_rotation_phase"],
            "elapsed_fraction_at_separation":
                critical_anchor["elapsed_segment_fraction_report_only"],
            "so3_arc_fraction_at_separation":
                critical_anchor[
                    "so3_arc_fraction_of_final_segment_report_only"],
            "dominant_abs_arc_fraction_at_separation":
                critical_anchor[
                    "dominant_abs_arc_fraction_of_final_segment_report_only"],
            "elapsed_seconds_at_separation":
                critical_anchor["elapsed_seconds_from_segment_start"],
            "anchor_translation_error":
                critical_anchor["anchor_translation_error_m"],
            "anchor_translation_p95":
                critical_anchor["anchor_translation_expert_p95_m"],
        })
    results = {
        "local": _feasibility(
            expert_train, expert_validation, successful, failed,
            canonical, "local"),
        "anchor": _feasibility(
            expert_train, expert_validation, successful, failed,
            canonical, "anchor"),
    }
    feasible = {
        metric: [reference for reference in ("local", "anchor")
                 if results[reference][metric]["result"] == "PASS"]
        for metric in ("orientation", "translation", "combined")
    }
    if feasible["orientation"] and not feasible["translation"]:
        candidate = "orientation_error"
        candidate_metric = "orientation"
    elif feasible["translation"] and not feasible["orientation"]:
        candidate = "translation_error"
        candidate_metric = "translation"
    elif feasible["combined"]:
        candidate = "combined_geometry_error"
        candidate_metric = "combined"
    else:
        candidate = candidate_metric = None
    candidate_reference = (
        None if candidate_metric is None else feasible[candidate_metric][0])
    recommendation = (
        {"candidate": None,
         "reason": "no single causal scalar passed the conservative gate",
         "causal_definition": None,
         "reference": None}
        if candidate is None else
        {"candidate": candidate,
         "reason": "candidate separated failed recovery by phase 0.5 while "
                   "preserving train/validation canonical recovery",
         "reference": candidate_reference,
         "causal_definition": (
             "scalar SO3/translation error to the train-only canonical "
             f"{candidate_reference} trajectory queried by "
             "abs(current negative signed rotation) divided by the "
             "train reference negative rotation")}
    )
    selection_valid = bool(failed)
    if not selection_valid:
        recommendation = {
            "candidate": None,
            "reason": "no failed post-tightening recovery samples were selected",
            "causal_definition": None,
            "reference": None,
        }

    focus = {}
    for name, interval in (
            ("successful_8p88_12p03", (8.88, 12.03)),
            ("failed_17p60_37p67", (17.60, 37.67))):
        candidates = [
            (max(0.0, min(row["end_timestamp"], interval[1])
                 - max(row["start_timestamp"], interval[0])), row)
            for row in rollout]
        if not candidates:
            focus[name] = None
        else:
            overlap, row = max(candidates, key=lambda item: item[0])
            focus[name] = (
                None if overlap <= 0 else _serialize_record(row, canonical))

    report = {
        "fit_split": "train",
        "train_seeds": list(range(26, 34)),
        "validation_seed": 34,
        "seed35_read": False,
        "validation_refit": False,
        "privileged_task_state_used_for_geometry": False,
        "privileged_task_state_used_for_grouping_report_only": screw is not None,
        "canonical_negative_recovery_count": len(expert_train),
        "rollout_selection_summary": selection_summary,
        "canonical_representation": {
            "points": int(len(PHASE_GRID)),
            "translation": "per-phase median/MAD in local and initial-TCP frames",
            "orientation": "per-phase SO3 geodesic medoid",
        },
        "causal_phase_proxy": (
            "clip(abs(current_negative_signed_dominant_rotation) / "
            "train_negative_rotation_median, 0, 1)"),
        "expert_train_local_geometry": canonical["local"],
        "expert_train_anchor_geometry": canonical["anchor"],
        "validation_report_only": [
            _serialize_record(row, canonical) for row in expert_validation],
        "successful_post_tightening_recoveries": [
            _serialize_record(row, canonical) for row in successful],
        "failed_post_tightening_recoveries": [
            _serialize_record(row, canonical) for row in failed],
        **focus,
        "R3_C2_ORIENTATION_FEASIBLE": (
            "PASS" if feasible["orientation"] else "FAIL"),
        "R3_C2_TRANSLATION_FEASIBLE": (
            "PASS" if feasible["translation"] else "FAIL"),
        "R3_C2_COMBINED_FEASIBLE": (
            "PASS" if feasible["combined"] else "FAIL"),
        "R3_C2_FEASIBILITY_GATE": feasibility_gate_status(
            failed, recommendation),
        "candidate_evidence": results,
        "phase_proxy_sanity": {
            "future_segment_information_used_for_candidate": False,
            "future_segment_information_used_for_sanity_report_only": True,
            "successful": successful_sanity,
            "failed": failed_sanity,
            "CRITICAL_FAILED_SEGMENT_4": critical_segment_4,
        },
        "R3_C2_PHASE_PROXY_SANITY": phase_proxy_status,
        "NEXT_STATE_RECOMMENDATION": recommendation,
        "TRAIN_R3_C2": "NO",
        "TRAIN_R3_C1": "NO",
    }
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n",
        encoding="utf-8")
    summary = {
        "expert_validation_geometry_count": len(expert_validation),
        **selection_summary,
        "successful_canonical_recovery_count": len(successful),
        "failed_canonical_recovery_count": len(failed),
        "selected_rollout_segments": [{
            "segment_index": row["segment_index"],
            "start_timestamp": row["start_timestamp"],
            "end_timestamp": row["end_timestamp"],
            "direction": row["direction"],
            "following_positive_screw_delta_rad_report_only":
                row["following_positive_screw_delta_rad_report_only"],
            "group_report_only": row["group_report_only"],
        } for row in rollout],
        "selection_error": (
            None if selection_valid else
            "no failed post-tightening recovery samples were selected"),
        "R3_C2_PHASE_PROXY_SANITY": phase_proxy_status,
        "CRITICAL_FAILED_SEGMENT_4": critical_segment_4,
        "first_separation_phase": {
            reference: {
                name: row["failed_first_clear_separation_phase"]
                for name, row in metrics.items()}
            for reference, metrics in results.items()},
        "orientation_candidate": (
            "PASS" if feasible["orientation"] else "FAIL"),
        "translation_candidate": (
            "PASS" if feasible["translation"] else "FAIL"),
        "combined_candidate": (
            "PASS" if feasible["combined"] else "FAIL"),
        "NEXT_STATE_RECOMMENDATION": recommendation,
        "TRAIN_R3_C2": "NO",
    }
    print(json.dumps(summary, indent=2, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
