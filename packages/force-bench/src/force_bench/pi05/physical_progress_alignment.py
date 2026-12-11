"""Offline physical-progress and H32 policy-intent alignment diagnostics."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np


_ALLOWED_EXPERT_SEEDS = frozenset(range(26, 35))
_ALLOWED_SPLITS = frozenset(("train", "validation"))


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


def _write_json(path, value):
    Path(path).write_text(
        json.dumps(_json(value), indent=2, allow_nan=False) + "\n",
        encoding="utf-8")


def _load_npz(path):
    with np.load(path, allow_pickle=False) as data:
        return {key: data[key] for key in data.files}


def _rotation_angle_deg(first, second):
    relative = np.asarray(first)[:3, :3].T @ np.asarray(second)[:3, :3]
    cosine = np.clip((np.trace(relative) - 1.0) / 2.0, -1.0, 1.0)
    return float(np.degrees(np.arccos(cosine)))


def summarize_h32_intent(anchor, targets, gripper_widths, actual_width, *,
                         open_threshold_m=0.001,
                         retreat_distance_m=0.005,
                         sustained_steps=4):
    """Summarize observable H32 motion; no direction is labeled extraction."""
    anchor = np.asarray(anchor, dtype=np.float64)
    targets = np.asarray(targets, dtype=np.float64)
    widths = np.asarray(gripper_widths, dtype=np.float64)
    if anchor.shape != (4, 4):
        raise ValueError("anchor must have shape [4,4]")
    if targets.shape != (32, 4, 4) or widths.shape != (32,):
        raise ValueError("H32 targets/widths must be [32,4,4] and [32]")
    if not (np.isfinite(anchor).all() and np.isfinite(targets).all()
            and np.isfinite(widths).all() and np.isfinite(actual_width)):
        raise ValueError("intent inputs must be finite")
    relative = targets[:, :3, 3] - anchor[:3, 3]
    points = np.vstack((np.zeros((1, 3)), relative))
    increments = np.diff(points, axis=0)
    cumulative_abs = np.sum(np.abs(increments), axis=0)
    endpoint = relative[-1]
    distance = np.linalg.norm(relative, axis=1)
    first_open = np.flatnonzero(widths - float(actual_width) >= open_threshold_m)
    sustained = False
    if sustained_steps > 0 and len(distance) >= sustained_steps:
        tail = distance[-sustained_steps:]
        sustained = bool(
            distance[-1] >= retreat_distance_m
            and np.all(np.diff(tail) >= -1.0e-6))
    rotation_steps = [
        _rotation_angle_deg(
            anchor if index == 0 else targets[index - 1], targets[index])
        for index in range(32)
    ]
    return {
        "cumulative_abs_xyz_displacement_m": cumulative_abs,
        "endpoint_xyz_displacement_m": endpoint,
        "endpoint_z_displacement_m": float(endpoint[2]),
        "maximum_z_displacement_m": float(np.max(relative[:, 2])),
        "minimum_z_displacement_m": float(np.min(relative[:, 2])),
        "horizontal_endpoint_displacement_m":
            float(np.linalg.norm(endpoint[:2])),
        "endpoint_distance_from_anchor_m": float(np.linalg.norm(endpoint)),
        "internal_position_path_length_m":
            float(np.linalg.norm(np.diff(targets[:, :3, 3], axis=0),
                                 axis=1).sum()),
        "cumulative_rotation_deg": float(np.sum(rotation_steps)),
        "endpoint_rotation_from_anchor_deg":
            _rotation_angle_deg(anchor, targets[-1]),
        "gripper_start_m": float(widths[0]),
        "gripper_endpoint_m": float(widths[-1]),
        "gripper_delta_from_actual_m": float(widths[-1] - actual_width),
        "gripper_sequence_delta_m": float(widths[-1] - widths[0]),
        "gripper_opening_trend": bool(widths[-1] > widths[0]),
        "gripper_closing_trend": bool(widths[-1] < widths[0]),
        "first_significant_gripper_open_index":
            None if not len(first_open) else int(first_open[0]),
        "sustained_retreat_like_displacement": sustained,
        "retreat_definition": {
            "direction_agnostic": True,
            "endpoint_distance_threshold_m": float(retreat_distance_m),
            "nondecreasing_tail_steps": int(sustained_steps),
        },
    }


def _causal_indices(source, query):
    indices = np.searchsorted(source, query, side="right") - 1
    if np.any(indices < 0):
        raise ValueError("replan precedes available physical history")
    return indices.astype(np.int64)


def _rollout_replans(root):
    root = Path(root)
    replans = _load_npz(root / "replans.npz")
    physics = _load_npz(root / "physics_steps.npz")
    policy = _load_npz(root / "policy_steps.npz")
    required_replans = {
        "replan_index", "timestamp", "anchor_world", "gripper_width_m",
        "predicted_actions_10d", "decoded_target_tcp_world",
        "decoded_gripper_width_m",
    }
    required_physics = {
        "timestamp", "screw_angle_rad", "screw_head_rise_m",
        "tcp_world", "allen_key_world",
    }
    missing = sorted(
        (required_replans - set(replans)) | (required_physics - set(physics)))
    if missing:
        raise ValueError(f"rollout diagnostic arrays are incomplete: {missing}")
    indices = _causal_indices(physics["timestamp"], replans["timestamp"])
    relative = np.asarray([
        np.linalg.inv(physics["tcp_world"][index])
        @ physics["allen_key_world"][index]
        for index in indices], dtype=np.float64)
    failed = np.flatnonzero(~np.asarray(policy["action_success"], dtype=bool))
    failure_action = None if not len(failed) else int(failed[0])
    failure_replan = (
        None if failure_action is None
        else int(policy["replan_index"][failure_action]))
    rows = []
    for position, replan_index in enumerate(replans["replan_index"]):
        intent = summarize_h32_intent(
            replans["anchor_world"][position],
            replans["decoded_target_tcp_world"][position],
            replans["decoded_gripper_width_m"][position],
            replans["gripper_width_m"][position])
        rows.append({
            "replan_index": int(replan_index),
            "timestamp_s": float(replans["timestamp"][position]),
            "physics_index": int(indices[position]),
            "actual_tcp_anchor_world": replans["anchor_world"][position],
            "actual_gripper_width_m":
                float(replans["gripper_width_m"][position]),
            "screw_angle_rad":
                float(physics["screw_angle_rad"][indices[position]]),
            "screw_head_rise_m":
                float(physics["screw_head_rise_m"][indices[position]]),
            "tool_relative_tcp": relative[position],
            "predicted_actions_10d":
                replans["predicted_actions_10d"][position],
            "decoded_target_tcp_world":
                replans["decoded_target_tcp_world"][position],
            "predicted_gripper_width_m":
                replans["decoded_gripper_width_m"][position],
            "intent": intent,
        })
    return rows, failure_action, failure_replan


def parse_expert_reference(value):
    """Parse SEED:SPLIT:PATH and reject sealed or mislabeled references."""
    parts = str(value).split(":", 2)
    if len(parts) != 3:
        raise ValueError("expert reference must be SEED:SPLIT:PATH")
    seed, split, path = int(parts[0]), parts[1], Path(parts[2])
    if seed not in _ALLOWED_EXPERT_SEEDS:
        raise ValueError("expert references are restricted to Seed26-34")
    if split not in _ALLOWED_SPLITS:
        raise ValueError("expert split must be train or validation")
    expected = "validation" if seed == 34 else "train"
    if split != expected:
        raise ValueError(f"Seed{seed} must use declared {expected} split")
    physics = path / "physics_steps.npz" if path.is_dir() else path
    return {"seed": seed, "split": split, "path": physics}


def _expert_points(specifications):
    rows = []
    for specification in specifications:
        data = _load_npz(specification["path"])
        required = {
            "timestamp", "screw_angle_rad", "screw_head_rise_m",
            "tcp_world", "allen_key_world",
        }
        missing = sorted(required - set(data))
        if missing:
            raise ValueError(
                f"expert reference {specification['path']} lacks {missing}")
        relative = np.asarray([
            np.linalg.inv(tcp) @ tool
            for tcp, tool in zip(data["tcp_world"], data["allen_key_world"])])
        for index, timestamp in enumerate(data["timestamp"]):
            values = np.r_[
                data["screw_angle_rad"][index],
                data["screw_head_rise_m"][index],
                relative[index, :3, 3],
            ]
            if np.isfinite(values).all():
                rows.append({
                    "seed": specification["seed"],
                    "split": specification["split"],
                    "source": str(specification["path"]),
                    "physics_index": index,
                    "timestamp_s": float(timestamp),
                    "values": values,
                })
    if not rows:
        raise ValueError("expert references contain no finite progress samples")
    return rows


def match_physical_progress(replans, expert_rows, *,
                            ambiguity_distance=0.05):
    """Match in physical-progress space, never by timestamp proximity."""
    reference = np.asarray([row["values"] for row in expert_rows])
    scale = np.maximum(
        np.std(reference, axis=0),
        np.asarray([np.deg2rad(5.0), 0.00025, 0.001, 0.001, 0.001]))
    matches = []
    for row in replans:
        query = np.r_[
            row["screw_angle_rad"], row["screw_head_rise_m"],
            row["tool_relative_tcp"][:3, 3],
        ]
        distance = np.linalg.norm((reference - query) / scale, axis=1)
        order = np.argsort(distance)
        best = int(order[0])
        nearby = order[distance[order] <= distance[best] + ambiguity_distance]
        regions = {
            (expert_rows[index]["seed"],
             int(np.floor(expert_rows[index]["timestamp_s"])))
            for index in nearby
        }
        selected = expert_rows[best]
        matches.append({
            "replan_index": row["replan_index"],
            "distance": float(distance[best]),
            "ambiguous": len(regions) > 1,
            "ambiguity_candidate_count": int(len(nearby)),
            "reference_seed": selected["seed"],
            "reference_split": selected["split"],
            "reference_source": selected["source"],
            "reference_physics_index": selected["physics_index"],
            "reference_timestamp_s": selected["timestamp_s"],
            "matched_by": [
                "screw_angle_rad", "screw_head_rise_m",
                "tool_relative_tcp_translation_m",
            ],
        })
    return matches


def build_alignment(root, expert_specifications):
    replans, failure_action, failure_replan = _rollout_replans(root)
    expert = _expert_points(expert_specifications)
    matches = match_physical_progress(replans, expert)
    by_index = {row["replan_index"]: row for row in replans}
    match_by_index = {row["replan_index"]: row for row in matches}
    failure_state = (
        None if failure_replan is None else by_index.get(failure_replan))
    onset = [
        row["replan_index"] for row in replans
        if (row["intent"]["first_significant_gripper_open_index"] is not None
            or row["intent"]["sustained_retreat_like_displacement"])
    ]
    onset_index = None if not onset else int(onset[0])
    sustained_onset = None
    for first, second in zip(onset, onset[1:]):
        if second == first + 1:
            sustained_onset = int(first)
            break
    angles = np.asarray([row["values"][0] for row in expert])
    angle_min, angle_max = float(np.min(angles)), float(np.max(angles))
    failure_fraction = None
    if failure_state is not None and angle_max > angle_min:
        failure_fraction = float(np.clip(
            (failure_state["screw_angle_rad"] - angle_min)
            / (angle_max - angle_min), 0.0, 1.0))
    tail = replans[-20:]
    aligned_replans = [{
        "replan_index": row["replan_index"],
        "timestamp_s": row["timestamp_s"],
        "actual_tcp_anchor_world": row["actual_tcp_anchor_world"],
        "actual_gripper_width_m": row["actual_gripper_width_m"],
        "screw_angle_rad": row["screw_angle_rad"],
        "screw_head_rise_m": row["screw_head_rise_m"],
        "tool_relative_tcp": row["tool_relative_tcp"],
        "intent": row["intent"],
        "expert_progress_match": match_by_index[row["replan_index"]],
    } for row in replans]
    compact_tail = aligned_replans[-20:]
    return {
        "protocol": "pi05_closed_loop_physical_progress_alignment_v1",
        "reference_sources": [{
            "seed": item["seed"], "split": item["split"],
            "path": str(item["path"]),
        } for item in expert_specifications],
        "matching_uses_raw_timestamp": False,
        "matching_dimensions": [
            "screw_angle_rad", "screw_head_rise_m",
            "tool_relative_tcp_translation_m",
        ],
        "failure_action_index": failure_action,
        "failure_replan_index": failure_replan,
        "failure_physical_state": None if failure_state is None else {
            "timestamp_s": failure_state["timestamp_s"],
            "screw_angle_rad": failure_state["screw_angle_rad"],
            "screw_head_rise_m": failure_state["screw_head_rise_m"],
            "actual_gripper_width_m":
                failure_state["actual_gripper_width_m"],
            "tool_relative_tcp": failure_state["tool_relative_tcp"],
            "expert_progress_match":
                match_by_index.get(failure_replan),
        },
        "tightening_progress_evidence": {
            "expert_reference_angle_min_rad": angle_min,
            "expert_reference_angle_max_rad": angle_max,
            "failure_angle_fraction_of_reference_range": failure_fraction,
            "major_progress_threshold": 0.8,
            "major_tightening_progress_observed": (
                None if failure_fraction is None
                else bool(failure_fraction >= 0.8)),
            "classification_is_diagnostic_not_success_criterion": True,
        },
        "transition_intent": {
            "definition":
                "significant gripper opening or direction-agnostic sustained "
                "distance increase from the actual chunk anchor",
            "first_onset_replan": onset_index,
            "first_sustained_onset_replan": sustained_onset,
            "sustained": sustained_onset is not None,
            "failure_relative_to_first_onset": (
                "unavailable"
                if failure_replan is None or onset_index is None
                else "after" if failure_replan >= onset_index else "before"),
        },
        "last_20_replans": compact_tail,
        "ambiguous_match_count":
            int(sum(row["ambiguous"] for row in matches)),
        "ambiguous_fields": [
            "expert stage identity is not inferred",
            "positive Z is reported as motion only, not labeled extraction",
            "matches with multiple nearby progress regions are marked ambiguous",
        ],
        "replan_count": len(replans),
        "replan_intent_alignment": aligned_replans,
    }


def write_alignment(root, report):
    root = Path(root)
    _write_json(root / "physical_progress_alignment.json", report)
    failure = report["failure_physical_state"]
    progress = report["tightening_progress_evidence"]
    transition = report["transition_intent"]
    lines = [
        f"failure_replan: {report['failure_replan_index']}",
        f"failure_action: {report['failure_action_index']}",
        f"failure_timestamp_s: {None if failure is None else failure['timestamp_s']}",
        "failure_angle_fraction_of_reference_range: "
        f"{progress['failure_angle_fraction_of_reference_range']}",
        f"major_tightening_progress_observed: "
        f"{progress['major_tightening_progress_observed']}",
        f"transition_intent_first_onset_replan: "
        f"{transition['first_onset_replan']}",
        f"transition_intent_sustained: {transition['sustained']}",
        f"failure_relative_to_transition: "
        f"{transition['failure_relative_to_first_onset']}",
        f"ambiguous_match_count: {report['ambiguous_match_count']}",
    ]
    (root / "physical_progress_summary.txt").write_text(
        "\n".join(lines) + "\n", encoding="utf-8")


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("rollout")
    parser.add_argument(
        "--expert-reference", action="append", required=True,
        metavar="SEED:SPLIT:PATH")
    args = parser.parse_args(argv)
    specifications = [
        parse_expert_reference(value) for value in args.expert_reference]
    report = build_alignment(args.rollout, specifications)
    write_alignment(args.rollout, report)
    print(json.dumps(_json(report), indent=2, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
