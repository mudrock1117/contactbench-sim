"""Offline early engagement and physical-progress divergence diagnostics."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from .physical_progress_alignment import _load_expert_numeric


PROGRESS_NEAR_INITIAL_THRESHOLD = 0.05
PROGRESS_STALL_RANGE_THRESHOLD = 0.02
TCP_SIGNIFICANT_MOTION_M = 0.005
KEY_SIGNIFICANT_MOTION_M = 0.005
MIN_STALL_DURATION_S = 0.5
PROGRESS_CANDIDATE_TOLERANCE = 0.02
MAJOR_PROGRESS_THRESHOLD = 0.8
ESTABLISHED_PROGRESS_THRESHOLD = 0.2
EARLY_WINDOWS_S = (1.0, 2.0, 3.0, 5.0, 8.0, 10.0)


def _is_seed35_reference(path):
    return any(
        part.lower() in {"seed35", "seed_35"}
        for part in Path(path).parts)


def _json(value):
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, dict):
        return {str(key): _json(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json(item) for item in value]
    return value


def _strict_json(path, value):
    Path(path).write_text(
        json.dumps(_json(value), indent=2, allow_nan=False) + "\n",
        encoding="utf-8")


def _load_npz(path):
    with np.load(path, allow_pickle=False) as data:
        return {key: data[key] for key in data.files}


def progress_from_expert_endpoints(q, z, expert_q, expert_z):
    q = np.asarray(q, dtype=np.float64)
    z = np.asarray(z, dtype=np.float64)
    expert_q = np.asarray(expert_q, dtype=np.float64)
    expert_z = np.asarray(expert_z, dtype=np.float64)
    q_delta = float(expert_q[-1] - expert_q[0])
    z_delta = float(expert_z[-1] - expert_z[0])
    if abs(q_delta) <= 1.0e-12 or abs(z_delta) <= 1.0e-12:
        raise ValueError("expert q/z endpoint deltas must be nonzero")
    q_progress = (q - expert_q[0]) / q_delta
    z_progress = (z - expert_z[0]) / z_delta
    combined = 0.5 * (q_progress + z_progress)
    return {
        "q_progress": q_progress,
        "z_progress": z_progress,
        "combined_progress": combined,
        "q_progress_clamped": np.clip(q_progress, 0.0, 1.0),
        "z_progress_clamped": np.clip(z_progress, 0.0, 1.0),
        "combined_progress_clamped": np.clip(combined, 0.0, 1.0),
    }


def _monotonicity(values):
    values = np.asarray(values, dtype=np.float64)
    delta = np.diff(values)
    return {
        "sample_count": int(len(values)),
        "nondecreasing_fraction": (
            None if not len(delta) else float(np.mean(delta >= -1.0e-9))),
        "negative_step_count": int(np.sum(delta < -1.0e-9)),
        "maximum_drawdown": float(np.max(
            np.maximum.accumulate(values) - values)),
        "cumulative_envelope_final": float(
            np.maximum.accumulate(values)[-1]),
    }


def _path_metrics(position, start, stop):
    segment = np.asarray(position[start:stop + 1], dtype=np.float64)
    if not len(segment):
        return {"displacement_m": None, "path_length_m": None}
    return {
        "displacement_m": float(np.linalg.norm(segment[-1] - segment[0])),
        "path_length_m": float(
            np.linalg.norm(np.diff(segment, axis=0), axis=1).sum()
            if len(segment) > 1 else 0.0),
    }


def _window_report(timestamp, q, z, progress, tcp, key, relative, end_s):
    indices = np.flatnonzero(timestamp <= end_s + 1.0e-12)
    if not len(indices):
        return {"end_s": float(end_s), "sample_count": 0}
    stop = int(indices[-1])
    result = {
        "end_s": float(end_s),
        "actual_end_s": float(timestamp[stop]),
        "sample_count": stop + 1,
        "q_start": float(q[0]), "q_end": float(q[stop]),
        "q_delta": float(q[stop] - q[0]),
        "z_start": float(z[0]), "z_end": float(z[stop]),
        "z_delta": float(z[stop] - z[0]),
        "q_progress_end": float(progress["q_progress"][stop]),
        "z_progress_end": float(progress["z_progress"][stop]),
        "combined_progress_end":
            float(progress["combined_progress"][stop]),
        "tcp_motion": _path_metrics(tcp, 0, stop),
        "key_motion": _path_metrics(key, 0, stop),
        "key_relative_tcp_motion": _path_metrics(relative, 0, stop),
    }
    return result


def detect_progress_stall(timestamp, combined, tcp, key, *,
                          duration_s=MIN_STALL_DURATION_S,
                          progress_range=PROGRESS_STALL_RANGE_THRESHOLD,
                          tcp_motion_m=TCP_SIGNIFICANT_MOTION_M,
                          key_motion_m=KEY_SIGNIFICANT_MOTION_M):
    timestamp = np.asarray(timestamp, dtype=np.float64)
    combined = np.asarray(combined, dtype=np.float64)
    for start in range(len(timestamp)):
        stop = int(np.searchsorted(
            timestamp, timestamp[start] + duration_s, side="left"))
        if stop >= len(timestamp):
            break
        progress_span = float(
            np.max(combined[start:stop + 1])
            - np.min(combined[start:stop + 1]))
        tcp_displacement = float(np.linalg.norm(tcp[stop] - tcp[start]))
        key_displacement = float(np.linalg.norm(key[stop] - key[start]))
        motion = (
            tcp_displacement >= tcp_motion_m
            or key_displacement >= key_motion_m)
        if progress_span <= progress_range and motion:
            return {
                "detected": True,
                "onset_index": start,
                "end_index": stop,
                "onset_s": float(timestamp[start]),
                "window_end_s": float(timestamp[stop]),
                "progress_at_onset": float(combined[start]),
                "progress_range": progress_span,
                "tcp_displacement_m": tcp_displacement,
                "key_displacement_m": key_displacement,
                "progress_stalled_near_initial":
                    bool(abs(combined[start])
                         <= PROGRESS_NEAR_INITIAL_THRESHOLD),
            }
    return {
        "detected": False, "onset_index": None, "end_index": None,
        "onset_s": None, "window_end_s": None,
        "progress_at_onset": None, "progress_range": None,
        "tcp_displacement_m": None, "key_displacement_m": None,
        "progress_stalled_near_initial": None,
    }


def _first_motion(timestamp, position, threshold):
    displacement = np.linalg.norm(position - position[0], axis=1)
    indices = np.flatnonzero(displacement >= threshold)
    if not len(indices):
        return None
    index = int(indices[0])
    return {
        "index": index, "timestamp_s": float(timestamp[index]),
        "displacement_m": float(displacement[index]),
    }


def _distance_stats(values):
    values = np.asarray(values, dtype=np.float64)
    if not len(values):
        return {"min_m": None, "median_m": None, "max_m": None}
    return {
        "min_m": float(np.min(values)),
        "median_m": float(np.median(values)),
        "max_m": float(np.max(values)),
    }


def _progress_conditioned_geometry(
        rollout_indices, rollout_progress, rollout_tcp, rollout_key,
        rollout_relative, expert_progress, expert_tcp, expert_key,
        expert_relative):
    output = []
    for index in rollout_indices:
        difference = np.abs(
            expert_progress - rollout_progress[index])
        candidates = np.flatnonzero(
            difference <= PROGRESS_CANDIDATE_TOLERANCE)
        output.append({
            "rollout_index": int(index),
            "rollout_combined_progress":
                float(rollout_progress[index]),
            "candidate_count": int(len(candidates)),
            "minimum_progress_difference": (
                None if not len(difference)
                else float(np.min(difference))),
            "tcp_translation_distance": _distance_stats(
                np.linalg.norm(
                    expert_tcp[candidates] - rollout_tcp[index], axis=1)),
            "key_translation_distance": _distance_stats(
                np.linalg.norm(
                    expert_key[candidates] - rollout_key[index], axis=1)),
            "key_relative_tcp_translation_distance": _distance_stats(
                np.linalg.norm(
                    expert_relative[candidates] - rollout_relative[index],
                    axis=1)),
            "timestamp_used_for_matching": False,
        })
    return output


def _engagement_report(physics):
    available = [
        key for key in (
            "key_screw_contact_force_N", "insertion_depth_m",
            "valid_insertion", "drive_torque_Nm")
        if key in physics
    ]
    first_loss = None
    if "valid_insertion" in physics:
        inserted = np.asarray(physics["valid_insertion"], dtype=bool)
        transitions = np.flatnonzero(inserted[:-1] & ~inserted[1:]) + 1
        if len(transitions):
            first_loss = {
                "index": int(transitions[0]),
                "timestamp_s":
                    float(physics["timestamp"][transitions[0]]),
                "source": "valid_insertion_true_to_false",
            }
    return {
        "direct_engagement_measurement_available": bool(available),
        "available_fields": available,
        "first_engagement_loss": first_loss,
        "interpretation_limit": (
            "robot-screw force is not used as a proxy for key-screw contact"),
    }


def build_early_progress_report(rollout, expert_reference):
    rollout = Path(rollout)
    expert_path = Path(expert_reference)
    if _is_seed35_reference(expert_path):
        raise ValueError("Seed35 is sealed and cannot be used")
    expert = _load_expert_numeric(expert_path)
    if expert["schema"] != "legacy_allen_key_expert_log":
        raise ValueError("R2-E10 requires the canonical Seed34 expert_log")
    physics = _load_npz(rollout / "physics_steps.npz")
    required = {
        "timestamp", "screw_angle_rad", "screw_head_rise_m",
        "tcp_world", "allen_key_world",
    }
    missing = sorted(required - set(physics))
    if missing:
        raise ValueError(f"rollout physics evidence lacks {missing}")
    timestamp = np.asarray(physics["timestamp"], dtype=np.float64)
    q = np.asarray(physics["screw_angle_rad"], dtype=np.float64)
    z = np.asarray(physics["screw_head_rise_m"], dtype=np.float64)
    tcp = np.asarray(physics["tcp_world"], dtype=np.float64)[:, :3, 3]
    key = np.asarray(physics["allen_key_world"], dtype=np.float64)[:, :3, 3]
    relative = key - tcp
    expert_q = expert["screw_angle_rad"]
    expert_z = expert["screw_head_rise_m"]
    expert_tcp = (
        expert["tool_relative_to_tcp_translation"] * 0.0)
    # Legacy loader intentionally exposes relative translation only. Recover
    # absolute translations from numeric fields without touching object metadata.
    with np.load(expert_path, allow_pickle=False) as archive:
        expert_tcp = np.column_stack((
            archive["tcp_x"], archive["tcp_y"], archive["tcp_z"])).astype(
                np.float64, copy=False)
        expert_key = np.column_stack((
            archive["key_x"], archive["key_y"], archive["key_z"])).astype(
                np.float64, copy=False)
    expert_relative = expert["tool_relative_to_tcp_translation"]
    expert_progress = progress_from_expert_endpoints(
        expert_q, expert_z, expert_q, expert_z)
    rollout_progress = progress_from_expert_endpoints(
        q, z, expert_q, expert_z)
    stall = detect_progress_stall(
        timestamp, rollout_progress["combined_progress"], tcp, key)
    first_tcp = _first_motion(
        timestamp, tcp, TCP_SIGNIFICANT_MOTION_M)
    first_key = _first_motion(
        timestamp, key, KEY_SIGNIFICANT_MOTION_M)
    checkpoints = []
    for end_s in EARLY_WINDOWS_S:
        candidates = np.flatnonzero(timestamp <= end_s + 1.0e-12)
        if len(candidates):
            checkpoints.append(int(candidates[-1]))
    checkpoints.append(len(timestamp) - 1)
    checkpoints = sorted(set(checkpoints))
    geometry = _progress_conditioned_geometry(
        checkpoints, rollout_progress["combined_progress"], tcp, key,
        relative, expert_progress["combined_progress"], expert_tcp,
        expert_key, expert_relative)
    engagement = _engagement_report(physics)
    transition = None
    alignment_path = rollout / "physical_progress_alignment.json"
    if alignment_path.is_file():
        transition = json.loads(
            alignment_path.read_text(encoding="utf-8")).get(
                "transition_intent")
    policy = _load_npz(rollout / "policy_steps.npz")
    failed = np.flatnonzero(
        ~np.asarray(policy.get("action_success", []), dtype=bool))
    failure = None
    if len(failed):
        index = int(failed[0])
        failure = {
            "action_index": index,
            "replan_index": int(policy["replan_index"][index]),
            "timestamp_s": float(policy["command_timestamp"][index])
                if "command_timestamp" in policy else None,
        }
    max_progress_before_stall = (
        None if not stall["detected"]
        else float(np.max(
            rollout_progress["combined_progress"][
                :stall["onset_index"] + 1])))
    if not stall["detected"]:
        if (failure is not None and float(np.max(
                rollout_progress["combined_progress"]))
                >= MAJOR_PROGRESS_THRESHOLD):
            decision = "EXECUTION_FAILURE_AFTER_VALID_PROGRESS"
        else:
            decision = "INSUFFICIENT_EVIDENCE"
    elif (stall["progress_stalled_near_initial"]
          and (max_progress_before_stall is None
               or max_progress_before_stall
               < ESTABLISHED_PROGRESS_THRESHOLD)):
        decision = "EARLY_PHYSICAL_PROGRESS_STALL"
    elif (max_progress_before_stall is not None
          and max_progress_before_stall
          >= ESTABLISHED_PROGRESS_THRESHOLD):
        decision = "PROGRESS_ESTABLISHED_THEN_LOST"
    else:
        decision = "INSUFFICIENT_EVIDENCE"
    transition_onset_time = None
    if (transition is not None
            and transition.get("first_onset_replan") is not None
            and (rollout / "replans.npz").is_file()):
        replans = _load_npz(rollout / "replans.npz")
        candidates = np.flatnonzero(
            np.asarray(replans["replan_index"], dtype=np.int64)
            == int(transition["first_onset_replan"]))
        if len(candidates):
            transition_onset_time = float(
                replans["timestamp"][candidates[0]])
    ordering = [{
        "event": name, "timestamp_s": value,
    } for name, value in (
        ("first_significant_tcp_motion",
         None if first_tcp is None else first_tcp["timestamp_s"]),
        ("first_significant_key_motion",
         None if first_key is None else first_key["timestamp_s"]),
        ("first_physical_progress_stall_onset", stall["onset_s"]),
        ("first_engagement_loss",
         None if engagement["first_engagement_loss"] is None
         else engagement["first_engagement_loss"]["timestamp_s"]),
        ("transition_intent_first_onset", transition_onset_time),
        ("ik_action_failure",
         None if failure is None else failure["timestamp_s"]),
    ) if value is not None]
    ordering.sort(key=lambda row: row["timestamp_s"])
    return {
        "protocol": "pi05_early_physical_progress_divergence_v1",
        "expert_reference": {
            "path": str(expert_path), "split": "validation", "seed": 34,
            "timestamp_used_for_alignment": False,
            "object_metadata_loaded": False,
        },
        "diagnostic_thresholds": {
            "progress_near_initial": PROGRESS_NEAR_INITIAL_THRESHOLD,
            "progress_stall_range": PROGRESS_STALL_RANGE_THRESHOLD,
            "tcp_significant_motion_m": TCP_SIGNIFICANT_MOTION_M,
            "key_significant_motion_m": KEY_SIGNIFICANT_MOTION_M,
            "minimum_stall_duration_s": MIN_STALL_DURATION_S,
            "progress_candidate_tolerance":
                PROGRESS_CANDIDATE_TOLERANCE,
            "major_progress": MAJOR_PROGRESS_THRESHOLD,
            "established_progress": ESTABLISHED_PROGRESS_THRESHOLD,
        },
        "expert_progress_definition": {
            "q_progress": "(q - q_initial) / (q_final - q_initial)",
            "z_progress": "(z - z_initial) / (z_final - z_initial)",
            "combined_progress": "0.5*q_progress + 0.5*z_progress",
            "clamping_used_for_decision": False,
        },
        "expert_initial_state": {
            "q_rad": float(expert_q[0]), "z_m": float(expert_z[0])},
        "expert_final_state": {
            "q_rad": float(expert_q[-1]), "z_m": float(expert_z[-1])},
        "expert_delta": {
            "q_rad": float(expert_q[-1] - expert_q[0]),
            "z_m": float(expert_z[-1] - expert_z[0])},
        "expert_progress_trajectory": {
            "timestamp_s": expert["timestamp"],
            "q_rad": expert_q,
            "z_m": expert_z,
            "q_progress": expert_progress["q_progress"],
            "z_progress": expert_progress["z_progress"],
            "combined_progress":
                expert_progress["combined_progress"],
            "combined_progress_envelope":
                np.maximum.accumulate(
                    expert_progress["combined_progress"]),
        },
        "expert_monotonicity": {
            "q_progress": _monotonicity(
                expert_progress["q_progress"]),
            "z_progress": _monotonicity(
                expert_progress["z_progress"]),
            "combined_progress": _monotonicity(
                expert_progress["combined_progress"]),
        },
        "rollout_initial_state": {
            "q_rad": float(q[0]), "z_m": float(z[0])},
        "rollout_final_state": {
            "q_rad": float(q[-1]), "z_m": float(z[-1])},
        "rollout_progress": {
            "timestamp_s": timestamp,
            "q_rad": q,
            "z_m": z,
            "q_progress": rollout_progress["q_progress"],
            "z_progress": rollout_progress["z_progress"],
            "combined_progress":
                rollout_progress["combined_progress"],
            "combined_progress_envelope":
                np.maximum.accumulate(
                    rollout_progress["combined_progress"]),
            "q_final": float(rollout_progress["q_progress"][-1]),
            "z_final": float(rollout_progress["z_progress"][-1]),
            "combined_final":
                float(rollout_progress["combined_progress"][-1]),
            "combined_max":
                float(np.max(rollout_progress["combined_progress"])),
        },
        "early_windows": [
            _window_report(
                timestamp, q, z, rollout_progress, tcp, key, relative, end_s)
            for end_s in EARLY_WINDOWS_S
        ] + [_window_report(
            timestamp, q, z, rollout_progress, tcp, key, relative,
            float(timestamp[-1]))],
        "motion_onsets": {
            "first_significant_tcp_motion": first_tcp,
            "first_significant_key_motion": first_key,
        },
        "progress_stall": stall,
        "engagement_measurement": engagement,
        "progress_conditioned_geometry": geometry,
        "transition_intent_reference": transition,
        "failure_reference": failure,
        "causal_ordering": ordering,
        "decision": {
            "classification": decision,
            "based_on_offline_diagnostics_only": True,
            "does_not_modify_success_criteria": True,
        },
    }


def write_report(rollout, report):
    rollout = Path(rollout)
    _strict_json(rollout / "early_progress_diagnostics.json", report)
    lines = [
        f"decision: {report['decision']['classification']}",
        f"expert_delta_q_rad: {report['expert_delta']['q_rad']}",
        f"expert_delta_z_m: {report['expert_delta']['z_m']}",
        f"rollout_combined_final: "
        f"{report['rollout_progress']['combined_final']}",
        f"stall_detected: {report['progress_stall']['detected']}",
        f"stall_onset_s: {report['progress_stall']['onset_s']}",
        f"first_tcp_motion_s: "
        f"{None if report['motion_onsets']['first_significant_tcp_motion'] is None else report['motion_onsets']['first_significant_tcp_motion']['timestamp_s']}",
        f"first_key_motion_s: "
        f"{None if report['motion_onsets']['first_significant_key_motion'] is None else report['motion_onsets']['first_significant_key_motion']['timestamp_s']}",
    ]
    (rollout / "early_progress_summary.txt").write_text(
        "\n".join(lines) + "\n", encoding="utf-8")


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("rollout")
    parser.add_argument("--expert-reference", required=True)
    args = parser.parse_args(argv)
    report = build_early_progress_report(
        args.rollout, args.expert_reference)
    write_report(args.rollout, report)
    print(json.dumps(_json(report), indent=2, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
