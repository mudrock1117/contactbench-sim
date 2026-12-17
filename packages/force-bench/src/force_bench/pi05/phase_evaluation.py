"""Key-stage teacher-forced diagnostics for official pi0.5 validation."""
from __future__ import annotations

import json
from pathlib import Path
import time

import numpy as np

from force_bench.dp.official_dataset import _pose_matrix
from force_bench.robot.eef_action import (
    decode_relative_eef,
    rotation_matrix_to_6d,
)
from .action_protocol import sample_action_window
from .official_evaluate import (
    ACTION_DIM,
    ACTION_HORIZON,
    _rotation_geodesic_deg,
    _set_policy_seed,
    _stats,
    action_errors,
)


PHASES = (
    ("approach_initial_insertion_0_5s", 0.0, 5.0),
    ("early_repeated_tightening_5_20s", 5.0, 20.0),
    ("middle_repeated_tightening_20_40s", 20.0, 40.0),
    ("late_tightening_40_62s", 40.0, 62.0),
    ("extraction_return_62_68s", 62.0, 68.0),
    ("return_release_transition_68_72s", 68.0, 72.0),
    ("final_3s_static", None, None),
)
HORIZONS = (8, 16, 32)
PHASE_PROTOCOL = "pi05_key_stage_teacher_forced_v1"


def _dataset_window_identity(dataset, index):
    episode_index, policy_tick = dataset.base.samples[index]
    base_item = dataset.base.episodes[episode_index]
    episode = base_item["episode"]
    timestamp = float(base_item["policy_ticks"][policy_tick])
    return {
        "dataset_index": int(index),
        "episode_index": int(episode_index),
        "policy_tick": int(policy_tick),
        "episode_id": str(episode.metadata["episode_id"]),
        "seed": episode.metadata.get("seed"),
        "timestamp": timestamp,
        "episode": episode,
    }


def _uniform_indices(candidates, maximum):
    candidates = list(candidates)
    maximum = int(maximum)
    if maximum < 1:
        raise ValueError("phase maximum windows must be positive")
    if len(candidates) <= maximum:
        return candidates
    positions = np.linspace(0, len(candidates) - 1, maximum)
    positions = np.rint(positions).astype(np.int64)
    selected = [candidates[int(position)] for position in positions]
    if len({row["dataset_index"] for row in selected}) != len(selected):
        raise RuntimeError("uniform phase sampling produced duplicate windows")
    return selected


def select_phase_windows(dataset, maximum=32):
    """Select deterministic windows without loading RGB or action labels."""
    if getattr(dataset, "split", None) not in ("train", "validation"):
        raise ValueError("phase evaluation accepts only train or validation")
    identities = [
        _dataset_window_identity(dataset, index)
        for index in range(len(dataset))
    ]
    if any(row["seed"] == 35 for row in identities):
        raise ValueError("seed35 test episode is sealed from phase evaluation")
    episode_end = {}
    for row in identities:
        episode_end[row["episode_id"]] = float(
            row["episode"]["timestamps"][-1])
    result = []
    for phase_id, (name, start, stop) in enumerate(PHASES):
        candidates = []
        for row in identities:
            timestamp = row["timestamp"]
            if name == "final_3s_static":
                end = episode_end[row["episode_id"]]
                selected = end - 3.0 <= timestamp <= end + 1.0e-12
            else:
                selected = start <= timestamp < stop
            if selected:
                candidates.append(row)
        candidates.sort(key=lambda row: (
            row["episode_id"], row["timestamp"], row["dataset_index"]))
        for row in _uniform_indices(candidates, maximum):
            result.append({
                **row,
                "phase_id": phase_id,
                "phase_name": name,
            })
    return result


def _decode_targets(anchor, actions):
    targets = []
    for action in np.asarray(actions):
        target, _ = decode_relative_eef(anchor, action)
        targets.append(target)
    return np.asarray(targets, dtype=np.float64)


def _signed_stats(values):
    values = np.asarray(values, dtype=np.float64)
    if not values.size:
        return {
            "mean": None, "median": None, "p05": None,
            "p95": None, "min": None, "max": None,
        }
    if not np.isfinite(values).all():
        raise ValueError("signed metric contains non-finite values")
    return {
        "mean": float(np.mean(values)),
        "median": float(np.median(values)),
        "p05": float(np.percentile(values, 5)),
        "p95": float(np.percentile(values, 95)),
        "min": float(np.min(values)),
        "max": float(np.max(values)),
    }


def _window_source(dataset, identity):
    episode = identity["episode"]
    timestamp = identity["timestamp"]
    window = sample_action_window(
        np.asarray(episode["timestamps"][:-1], dtype=np.float64),
        timestamp, policy_hz=dataset.policy_hz, horizon=ACTION_HORIZON,
        protocol=dataset.timing.sampling_protocol)
    anchor = _pose_matrix(
        episode["action_anchor_tcp_pose_world_xyzw"][window.anchor_index])
    fixed_target = _pose_matrix(
        episode["action_tcp_target_world_xyzw"][-1])
    return window, anchor, fixed_target


def evaluate_phase_windows(policy, dataset, selections, *,
                           random_seed=0, release_width_m=0.02916,
                           progress_every=16, progress=print):
    if not 0.0 <= release_width_m <= 0.08:
        raise ValueError("release_width_m must be in [0,0.08]")
    rng_method = _set_policy_seed(policy, random_seed)
    records = []
    started = time.perf_counter()
    total = len(selections)
    for ordinal, selection in enumerate(selections):
        index = selection["dataset_index"]
        item = dataset[index]
        if abs(float(item["timestamp"]) - selection["timestamp"]) > 1.0e-10:
            raise RuntimeError("selected dataset timestamp changed during loading")
        if float(item["rgb_timestamp"]) > float(item["timestamp"]) + 1.0e-12:
            raise RuntimeError("phase evaluation selected a future RGB frame")
        policy_input = {
            "wrist_rgb": item["wrist_rgb"],
            "state": item["state"],
            "prompt": item["prompt"],
        }
        if "history" in item:
            policy_input["history"] = item["history"]
        prediction = policy.infer(policy_input)
        predicted = np.asarray(prediction["actions"], dtype=np.float32)
        expert = np.asarray(item["actions"], dtype=np.float32)
        action_errors(predicted, expert)
        window, anchor, fixed_target = _window_source(dataset, selection)
        if window.anchor_index != int(window.source_indices[0]):
            raise RuntimeError("phase action anchor/source index mismatch")
        predicted_world = _decode_targets(anchor, predicted)
        expert_world = _decode_targets(anchor, expert)
        records.append({
            **{key: value for key, value in selection.items()
               if key != "episode"},
            "source_indices": window.source_indices.copy(),
            "rgb_timestamp": float(item["rgb_timestamp"]),
            "rgb_age_s": float(item["rgb_age_s"]),
            "expert_actions": expert,
            "predicted_actions": predicted,
            "anchor_world": anchor,
            "fixed_expert_target_world": fixed_target,
            "expert_targets_world": expert_world,
            "predicted_targets_world": predicted_world,
            "release_width_m": float(release_width_m),
        })
        completed = ordinal + 1
        if progress_every and (
                completed % int(progress_every) == 0 or completed == total):
            elapsed = time.perf_counter() - started
            remaining = elapsed / completed * (total - completed)
            progress(json.dumps({
                "event": "phase_evaluation_progress",
                "completed": completed, "total": total,
                "elapsed_s": elapsed, "remaining_s": remaining,
            }, allow_nan=False))
    return {
        "records": records,
        "rng_method": rng_method,
        "elapsed_s": time.perf_counter() - started,
    }


def _horizon_action_errors(predicted, expert):
    """Official action-error math on real H-step prefixes, without padding."""
    predicted = np.asarray(predicted, dtype=np.float64)
    expert = np.asarray(expert, dtype=np.float64)
    if (predicted.shape != expert.shape or predicted.ndim not in (2, 3)
            or predicted.shape[-1] != ACTION_DIM
            or predicted.shape[-2] not in HORIZONS):
        raise ValueError(
            "phase actions must share shape [H,10] or [N,H,10] "
            "with H in {8,16,32}")
    if not np.isfinite(predicted).all() or not np.isfinite(expert).all():
        raise ValueError("phase actions must be finite")
    predicted = predicted.reshape(-1, ACTION_DIM)
    expert = expert.reshape(-1, ACTION_DIM)
    delta = predicted - expert
    return {
        "absolute": np.abs(delta),
        "squared": np.square(delta),
        "xyz_mm": np.linalg.norm(delta[:, :3], axis=1) * 1000.0,
        "rotation_deg": _rotation_geodesic_deg(
            predicted[:, 3:9], expert[:, 3:9]),
        "gripper_mm": np.abs(delta[:, 9]) * 1000.0,
    }


def _vector_metrics(values):
    values = np.asarray(values, dtype=np.float64)
    return {
        "x": _signed_stats(values[:, 0]),
        "y": _signed_stats(values[:, 1]),
        "z": _signed_stats(values[:, 2]),
        "norm": _stats(np.linalg.norm(values, axis=1)),
    }


def _phase_horizon_metrics(records, horizon, release_width_m):
    for row in records:
        if (np.shape(row["predicted_actions"]) !=
                (ACTION_HORIZON, ACTION_DIM)
                or np.shape(row["expert_actions"]) !=
                (ACTION_HORIZON, ACTION_DIM)):
            raise ValueError(
                "phase records must preserve complete [32,10] action chunks")
        if (np.shape(row["predicted_targets_world"]) !=
                (ACTION_HORIZON, 4, 4)
                or np.shape(row["expert_targets_world"]) !=
                (ACTION_HORIZON, 4, 4)):
            raise ValueError(
                "phase records must preserve complete [32,4,4] world targets")
    predicted_chunks = np.stack(
        [row["predicted_actions"][:horizon] for row in records], axis=0)
    expert_chunks = np.stack(
        [row["expert_actions"][:horizon] for row in records], axis=0)
    predicted_world_chunks = np.stack(
        [row["predicted_targets_world"][:horizon] for row in records], axis=0)
    expert_world_chunks = np.stack(
        [row["expert_targets_world"][:horizon] for row in records], axis=0)
    errors = _horizon_action_errors(predicted_chunks, expert_chunks)
    predicted = predicted_chunks.reshape(-1, ACTION_DIM)
    expert = expert_chunks.reshape(-1, ACTION_DIM)
    predicted_world = predicted_world_chunks.reshape(-1, 4, 4)
    expert_world = expert_world_chunks.reshape(-1, 4, 4)
    predicted_release = predicted[:, 9] >= release_width_m
    expert_release = expert[:, 9] >= release_width_m
    endpoint_predicted = []
    endpoint_expert = []
    travel_predicted = []
    travel_expert = []
    for row in records:
        anchor_position = row["anchor_world"][:3, 3]
        predicted_position = row["predicted_targets_world"][:horizon, :3, 3]
        expert_position = row["expert_targets_world"][:horizon, :3, 3]
        endpoint_predicted.append(predicted_position[-1] - anchor_position)
        endpoint_expert.append(expert_position[-1] - anchor_position)
        travel_predicted.append(float(np.linalg.norm(
            np.diff(predicted_position, axis=0), axis=1).sum()))
        travel_expert.append(float(np.linalg.norm(
            np.diff(expert_position, axis=0), axis=1).sum()))
    return {
        "window_count": len(records),
        "action_slot_count": len(predicted),
        "xyz_error_mm": _stats(errors["xyz_mm"]),
        "rotation_error_deg": _stats(errors["rotation_deg"]),
        "gripper_error_mm": _stats(errors["gripper_mm"]),
        "predicted_gripper_width_mm": _stats(predicted[:, 9] * 1000.0),
        "expert_gripper_width_mm": _stats(expert[:, 9] * 1000.0),
        "predicted_early_release_count": int(np.sum(
            predicted_release & ~expert_release)),
        "predicted_missed_release_count": int(np.sum(
            ~predicted_release & expert_release)),
        "expert_release_slot_count": int(np.sum(expert_release)),
        "predicted_release_slot_count": int(np.sum(predicted_release)),
        "signed_world_z_error_mm": _signed_stats(
            (predicted_world[:, 2, 3] - expert_world[:, 2, 3]) * 1000.0),
        "predicted_endpoint_relative_anchor_mm": _vector_metrics(
            np.asarray(endpoint_predicted) * 1000.0),
        "expert_endpoint_relative_anchor_mm": _vector_metrics(
            np.asarray(endpoint_expert) * 1000.0),
        "predicted_internal_travel_mm":
            _stats(np.asarray(travel_predicted) * 1000.0),
        "expert_internal_travel_mm":
            _stats(np.asarray(travel_expert) * 1000.0),
    }


def _static_metrics(records):
    identity6 = rotation_matrix_to_6d(np.eye(3))
    anchor_position_error = []
    anchor_rotation_error = []
    expert_translation = []
    expert_rotation = []
    predicted_displacement = []
    predicted_fixed_error = []
    predicted_positive_z = []
    predicted_travel = []
    predicted_endpoint = []
    expert_travel = []
    for row in records:
        anchor = row["anchor_world"]
        fixed = row["fixed_expert_target_world"]
        anchor_position_error.append(
            np.linalg.norm(anchor[:3, 3] - fixed[:3, 3]) * 1000.0)
        anchor_rotation_error.append(_rotation_geodesic_deg(
            rotation_matrix_to_6d(anchor[:3, :3])[None],
            rotation_matrix_to_6d(fixed[:3, :3])[None])[0])
        expert = row["expert_actions"]
        expert_translation.extend(
            np.linalg.norm(expert[:, :3], axis=1) * 1000.0)
        expert_rotation.extend(_rotation_geodesic_deg(
            expert[:, 3:9],
            np.repeat(identity6[None], ACTION_HORIZON, axis=0)))
        predicted_position = row["predicted_targets_world"][:, :3, 3]
        expert_position = row["expert_targets_world"][:, :3, 3]
        displacement = (
            predicted_position - anchor[:3, 3]) * 1000.0
        predicted_displacement.append(displacement)
        predicted_fixed_error.extend(
            np.linalg.norm(
                predicted_position - fixed[:3, 3], axis=1) * 1000.0)
        predicted_positive_z.extend(displacement[:, 2] > 0.0)
        predicted_travel.append(
            np.linalg.norm(np.diff(predicted_position, axis=0), axis=1).sum()
            * 1000.0)
        predicted_endpoint.append(
            np.linalg.norm(predicted_position[-1] - predicted_position[0])
            * 1000.0)
        expert_travel.append(
            np.linalg.norm(np.diff(expert_position, axis=0), axis=1).sum()
            * 1000.0)
    displacement = np.concatenate(predicted_displacement, axis=0)
    return {
        "expert_anchor_to_fixed_target_position_mm":
            _stats(anchor_position_error),
        "expert_anchor_to_fixed_target_rotation_deg":
            _stats(anchor_rotation_error),
        "expert_relative_translation_norm_mm": _stats(expert_translation),
        "expert_relative_rotation_deg": _stats(expert_rotation),
        "predicted_signed_world_displacement_mm": {
            axis: _signed_stats(displacement[:, index])
            for index, axis in enumerate(("x", "y", "z"))
        },
        "predicted_positive_z_slot_fraction":
            float(np.mean(predicted_positive_z)),
        "predicted_distance_to_fixed_expert_target_mm":
            _stats(predicted_fixed_error),
        "predicted_internal_travel_mm": _stats(predicted_travel),
        "predicted_sequence_endpoint_motion_mm":
            _stats(predicted_endpoint),
        "expert_internal_travel_mm": _stats(expert_travel),
    }


def build_phase_metrics(evaluation, *, metadata, release_width_m):
    records = evaluation["records"]
    phases = {}
    for phase_id, (name, _, _) in enumerate(PHASES):
        selected = [row for row in records if row["phase_id"] == phase_id]
        phase = {
            "phase_id": phase_id,
            "diagnostic_group": name,
            "window_count": len(selected),
            "sample_indices": [row["dataset_index"] for row in selected],
            "timestamps_s": [row["timestamp"] for row in selected],
            "horizons": {},
        }
        if selected:
            phase["horizons"] = {
                str(horizon): _phase_horizon_metrics(
                    selected, horizon, release_width_m)
                for horizon in HORIZONS
            }
            if name == "final_3s_static":
                phase["static_checks"] = _static_metrics(selected)
        phases[name] = phase
    return {
        **metadata,
        "evaluation_protocol": PHASE_PROTOCOL,
        "phase_groups_are_diagnostic_not_expert_labels": True,
        "release_width_m": float(release_width_m),
        "rng_method": evaluation["rng_method"],
        "inference_elapsed_s": evaluation["elapsed_s"],
        "actual_sample_count": len(records),
        "phases": phases,
    }


def save_phase_outputs(output, evaluation, metrics):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    records = evaluation["records"]
    np.savez_compressed(
        output / "phase_windows.npz",
        dataset_index=np.asarray(
            [row["dataset_index"] for row in records], np.int64),
        policy_tick=np.asarray(
            [row["policy_tick"] for row in records], np.int64),
        timestamp=np.asarray(
            [row["timestamp"] for row in records], np.float64),
        rgb_timestamp=np.asarray(
            [row["rgb_timestamp"] for row in records], np.float64),
        phase_id=np.asarray([row["phase_id"] for row in records], np.int64),
        phase_name=np.asarray([row["phase_name"] for row in records]),
        episode_id=np.asarray([row["episode_id"] for row in records]),
        seed=np.asarray([
            -1 if row["seed"] is None else row["seed"] for row in records
        ], np.int64),
        source_indices=np.asarray(
            [row["source_indices"] for row in records], np.int64),
        expert_actions=np.asarray(
            [row["expert_actions"] for row in records], np.float32),
        predicted_actions=np.asarray(
            [row["predicted_actions"] for row in records], np.float32),
        anchor_world=np.asarray(
            [row["anchor_world"] for row in records], np.float64),
        fixed_expert_target_world=np.asarray(
            [row["fixed_expert_target_world"] for row in records],
            np.float64),
        expert_targets_world=np.asarray(
            [row["expert_targets_world"] for row in records], np.float64),
        predicted_targets_world=np.asarray(
            [row["predicted_targets_world"] for row in records],
            np.float64),
    )
    (output / "phase_metrics.json").write_text(
        json.dumps(metrics, indent=2, allow_nan=False) + "\n",
        encoding="utf-8")
    lines = [
        f"protocol: {metrics['evaluation_protocol']}",
        f"split: {metrics['split']}",
        f"samples: {metrics['actual_sample_count']}",
        f"release_width_m: {metrics['release_width_m']}",
    ]
    for name, phase in metrics["phases"].items():
        lines.append(f"\n[{name}] windows={phase['window_count']}")
        for horizon, values in phase["horizons"].items():
            lines.append(
                f"H{horizon}: xyz={values['xyz_error_mm']['mean']:.6g} mm, "
                f"rot={values['rotation_error_deg']['mean']:.6g} deg, "
                f"grip={values['gripper_error_mm']['mean']:.6g} mm, "
                f"early_release={values['predicted_early_release_count']}, "
                f"missed_release={values['predicted_missed_release_count']}")
    (output / "phase_summary.txt").write_text(
        "\n".join(lines) + "\n", encoding="utf-8")
