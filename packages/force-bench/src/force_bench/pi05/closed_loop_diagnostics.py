"""Read-only diagnostics for learned pi0.5 closed-loop rollouts."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from force_bench.dp.diagnostics import rotation_geodesic_deg
from force_bench.robot.eef_action import decode_relative_eef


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


def _pose_error(target, actual):
    target = np.asarray(target, dtype=np.float64)
    actual = np.asarray(actual, dtype=np.float64)
    return (
        float(np.linalg.norm(target[:3, 3] - actual[:3, 3])),
        float(rotation_geodesic_deg(
            target[None, :3, :2].transpose(0, 2, 1).reshape(1, 6),
            actual[None, :3, :2].transpose(0, 2, 1).reshape(1, 6))[0]),
    )


def decoded_targets(anchor, actions):
    anchor = np.asarray(anchor, dtype=np.float64)
    actions = np.asarray(actions, dtype=np.float32)
    if anchor.shape != (4, 4) or actions.shape != (32, 10):
        raise ValueError("diagnostic replan requires anchor [4,4], actions [32,10]")
    targets, widths = [], []
    for action in actions:
        target, width = decode_relative_eef(anchor, action)
        targets.append(target)
        widths.append(width)
    return np.asarray(targets), np.asarray(widths)


class Pi05ClosedLoopDiagnostics:
    """Side-channel recorder that never owns a simulator or action executor."""

    def __init__(self, output, *, execution_horizon=8,
                 save_wrist_rgb=False, save_video=False, policy_hz=24):
        self.root = Path(output)
        self.root.mkdir(parents=True, exist_ok=True)
        self.execution_horizon = int(execution_horizon)
        self.save_wrist_rgb = bool(save_wrist_rgb)
        self.save_video = bool(save_video)
        self.policy_hz = int(policy_hz)
        self.replans = []
        self.steps = []
        self.wrist_frames = []
        self.fixed_frames = []

    def replan(self, *, index, timestamp, rgb_timestamp, rgb_age_s,
               state, anchor, gripper_width, actions, request_elapsed_s):
        actions = np.asarray(actions, dtype=np.float32)
        targets, widths = decoded_targets(anchor, actions)
        self.replans.append({
            "replan_index": int(index),
            "timestamp": float(timestamp),
            "rgb_timestamp": float(rgb_timestamp),
            "rgb_age_s": float(rgb_age_s),
            "state": np.asarray(state, dtype=np.float32).copy(),
            "anchor": np.asarray(anchor, dtype=np.float64).copy(),
            "gripper_width": float(gripper_width),
            "actions": actions.copy(),
            "executed_actions": actions[:self.execution_horizon].copy(),
            "decoded_targets": targets,
            "decoded_gripper_widths": widths,
            "request_elapsed_s": float(request_elapsed_s),
            "executed_count": 0,
        })

    def model_rgb(self, rgb):
        if self.save_wrist_rgb:
            self.wrist_frames.append(np.asarray(rgb, dtype=np.uint8).copy())

    def fixed_rgb(self, observation):
        if not self.save_video:
            return
        cameras = observation.get("cameras")
        if not isinstance(cameras, dict) or "fixed" not in cameras:
            raise RuntimeError(
                "--save-video requires a real fixed diagnostic camera stream")
        frame = cameras["fixed"]
        if not bool(frame["rgb_valid"]):
            raise RuntimeError("fixed diagnostic camera frame is invalid")
        self.fixed_frames.append(
            np.asarray(frame["rgb"], dtype=np.uint8).transpose(1, 2, 0).copy())

    def action(self, *, action_index, replan_index, chunk_action_index,
               raw_action, target_tcp, tcp_before, tcp_after,
               target_gripper_width, actual_gripper_before,
               actual_gripper_after, info, observation):
        position_error, rotation_error = _pose_error(target_tcp, tcp_after)
        diagnostic = dict(info.get("action_diagnostics") or {})
        duration = float(info["effective_until"] - info["command_timestamp"])
        substeps = int(round(duration * 60.0))
        if not self.replans or self.replans[-1]["replan_index"] != int(replan_index):
            raise RuntimeError("policy action is not aligned with the active replan")
        self.replans[-1]["executed_count"] += 1
        step = {
            "action_index": int(action_index),
            "replan_index": int(replan_index),
            "chunk_action_index": int(chunk_action_index),
            "command_timestamp": float(info["command_timestamp"]),
            "effective_until": float(info["effective_until"]),
            "raw_action": np.asarray(raw_action, dtype=np.float32).copy(),
            "target_tcp": np.asarray(target_tcp, dtype=np.float64).copy(),
            "tcp_before": np.asarray(tcp_before, dtype=np.float64).copy(),
            "tcp_after": np.asarray(tcp_after, dtype=np.float64).copy(),
            "target_gripper_width": float(target_gripper_width),
            "actual_gripper_before": float(actual_gripper_before),
            "actual_gripper_after": float(actual_gripper_after),
            "xyz_tracking_error_m": position_error,
            "rotation_tracking_error_deg": rotation_error,
            "action_success": bool(info.get("action_success", False)),
            "action_clipped": bool(info.get("action_clipped", False)),
            "ik_success": bool(info.get("action_success", False)),
            "ik_position_error_m": diagnostic.get("ik_position_error_m"),
            "ik_rotation_error_rad": diagnostic.get("ik_rotation_error_rad"),
            "physics_substep_count": substeps,
            "terminated": bool(info.get("evaluation", {}).get(
                "strict_success") is True),
            "truncated": bool(info.get("truncated", False)),
            "simulation_timestamp": float(observation["timestamp"]),
            "action_failure_reason": (
                "" if bool(info.get("action_success", False))
                else str(info.get("reason") or "unavailable")),
        }
        for key in (
                "requested_translation_m", "applied_translation_m",
                "requested_rotation_vector_rad",
                "applied_rotation_vector_rad",
                "tcp_tracking_translation_request_m",
                "tcp_tracking_rotation_request_rad",
                "fixed_chunk_anchor_timestamp",
                "ik_solution_finite",
                "ik_position_within_tolerance",
                "ik_rotation_within_tolerance",
                "ik_lower_limits_ok",
                "ik_upper_limits_ok",
                "ik_joint_limits_ok",
                "ik_solution_q",
                "ik_joint_lower",
                "ik_joint_upper",
                "ik_joint_margin_to_lower_rad",
                "ik_joint_margin_to_upper_rad",
                "ik_joint_violation_indices",
                "ik_joint_violation_directions",
                "ik_joint_violation_magnitude_rad"):
            step[key] = diagnostic.get(key)
        self.steps.append(step)

    @staticmethod
    def _stack(rows, key, dtype=np.float64):
        return np.asarray([row[key] for row in rows], dtype=dtype)

    def _save_replans(self):
        rows = self.replans
        np.savez_compressed(
            self.root / "replans.npz",
            replan_index=self._stack(rows, "replan_index", np.int64),
            timestamp=self._stack(rows, "timestamp"),
            rgb_timestamp=self._stack(rows, "rgb_timestamp"),
            rgb_age_s=self._stack(rows, "rgb_age_s"),
            state=self._stack(rows, "state", np.float32),
            anchor_world=self._stack(rows, "anchor"),
            gripper_width_m=self._stack(rows, "gripper_width"),
            predicted_actions_10d=self._stack(rows, "actions", np.float32),
            executed_actions_10d=self._stack(
                rows, "executed_actions", np.float32),
            executed_action_count=self._stack(
                rows, "executed_count", np.int64),
            executed_action_valid=np.asarray([
                np.arange(self.execution_horizon) < row["executed_count"]
                for row in rows], dtype=bool),
            decoded_target_tcp_world=self._stack(rows, "decoded_targets"),
            decoded_gripper_width_m=self._stack(
                rows, "decoded_gripper_widths"),
            request_elapsed_s=self._stack(rows, "request_elapsed_s"),
        )
        if self.save_wrist_rgb:
            np.savez_compressed(
                self.root / "wrist_rgb.npz",
                rgb=np.asarray(self.wrist_frames, dtype=np.uint8),
                replan_index=np.arange(len(self.wrist_frames), dtype=np.int64),
            )

    def _save_policy_steps(self):
        rows = self.steps
        scalar = {
            "action_index": np.int64, "replan_index": np.int64,
            "chunk_action_index": np.int64, "command_timestamp": np.float64,
            "effective_until": np.float64, "target_gripper_width": np.float64,
            "actual_gripper_before": np.float64,
            "actual_gripper_after": np.float64,
            "xyz_tracking_error_m": np.float64,
            "rotation_tracking_error_deg": np.float64,
            "action_success": bool, "action_clipped": bool,
            "ik_success": bool, "physics_substep_count": np.int64,
            "terminated": bool, "truncated": bool,
            "simulation_timestamp": np.float64,
        }
        arrays = {key: self._stack(rows, key, dtype)
                  for key, dtype in scalar.items()}
        for key in (
                "ik_position_error_m", "ik_rotation_error_rad",
                "fixed_chunk_anchor_timestamp"):
            arrays[key] = np.asarray([
                np.nan if row[key] is None else row[key] for row in rows],
                dtype=np.float64)
            arrays[f"{key}_valid"] = np.asarray(
                [row[key] is not None for row in rows], dtype=bool)
        for key in (
                "requested_translation_m", "applied_translation_m",
                "requested_rotation_vector_rad",
                "applied_rotation_vector_rad",
                "tcp_tracking_translation_request_m",
                "tcp_tracking_rotation_request_rad"):
            values = np.full((len(rows), 3), np.nan, dtype=np.float64)
            valid = np.zeros(len(rows), dtype=bool)
            for index, row in enumerate(rows):
                value = row[key]
                if value is None:
                    continue
                vector = np.asarray(value, dtype=np.float64)
                if vector.shape == (3,):
                    values[index] = vector
                    valid[index] = True
            arrays[key] = values
            arrays[f"{key}_valid"] = valid
        for key in (
                "ik_solution_finite",
                "ik_position_within_tolerance",
                "ik_rotation_within_tolerance",
                "ik_lower_limits_ok",
                "ik_upper_limits_ok",
                "ik_joint_limits_ok"):
            arrays[key] = np.asarray([
                False if row[key] is None else bool(row[key]) for row in rows
            ], dtype=bool)
            arrays[f"{key}_valid"] = np.asarray(
                [row[key] is not None for row in rows], dtype=bool)
        for key in (
                "ik_solution_q", "ik_joint_lower", "ik_joint_upper",
                "ik_joint_margin_to_lower_rad",
                "ik_joint_margin_to_upper_rad"):
            values = np.full((len(rows), 7), np.nan, dtype=np.float64)
            valid = np.zeros(len(rows), dtype=bool)
            for index, row in enumerate(rows):
                value = row[key]
                if value is None:
                    continue
                vector = np.asarray(value, dtype=np.float64)
                if vector.shape == (7,):
                    values[index] = vector
                    valid[index] = True
            arrays[key] = values
            arrays[f"{key}_valid"] = valid
        violation_indices = np.full((len(rows), 7), -1, dtype=np.int64)
        violation_directions = np.full((len(rows), 7), "", dtype="<U5")
        violation_magnitudes = np.full(
            (len(rows), 7), np.nan, dtype=np.float64)
        violation_count = np.zeros(len(rows), dtype=np.int64)
        violation_valid = np.zeros(len(rows), dtype=bool)
        for row_index, row in enumerate(rows):
            indices = row["ik_joint_violation_indices"]
            directions = row["ik_joint_violation_directions"]
            magnitudes = row["ik_joint_violation_magnitude_rad"]
            if indices is None or directions is None or magnitudes is None:
                continue
            indices = np.asarray(indices, dtype=np.int64)
            directions = np.asarray(directions, dtype="<U5")
            magnitudes = np.asarray(magnitudes, dtype=np.float64)
            if not (indices.ndim == directions.ndim == magnitudes.ndim == 1
                    and len(indices) == len(directions) == len(magnitudes)
                    and len(indices) <= 7):
                continue
            count = len(indices)
            violation_indices[row_index, :count] = indices
            violation_directions[row_index, :count] = directions
            violation_magnitudes[row_index, :count] = magnitudes
            violation_count[row_index] = count
            violation_valid[row_index] = True
        arrays.update(
            ik_joint_violation_indices=violation_indices,
            ik_joint_violation_directions=violation_directions,
            ik_joint_violation_magnitude_rad=violation_magnitudes,
            ik_joint_violation_count=violation_count,
            ik_joint_violation_valid=violation_valid,
        )
        arrays["action_failure_reason"] = np.asarray(
            [row["action_failure_reason"] for row in rows], dtype=np.str_)
        arrays.update(
            raw_action_10d=self._stack(rows, "raw_action", np.float32),
            target_tcp_world=self._stack(rows, "target_tcp"),
            actual_tcp_before_world=self._stack(rows, "tcp_before"),
            actual_tcp_after_world=self._stack(rows, "tcp_after"),
        )
        np.savez_compressed(self.root / "policy_steps.npz", **arrays)

    def _save_physics(self, runtime):
        if runtime is None or not runtime.history:
            np.savez_compressed(
                self.root / "physics_steps.npz",
                timestamp=np.empty(0, dtype=np.float64),
                available=np.asarray(False))
            _strict_json(self.root / "events.json", [])
            return {
                "available": False,
                "reason": "Allen Key runtime history unavailable",
            }
        rows = list(runtime.history)
        tcp = np.asarray([row.tcp_world for row in rows], dtype=np.float64)
        tool = np.asarray([row.tool_world for row in rows], dtype=np.float64)
        relative = np.asarray([
            np.linalg.inv(tcp_pose) @ tool_pose
            for tcp_pose, tool_pose in zip(tcp, tool)], dtype=np.float64)
        np.savez_compressed(
            self.root / "physics_steps.npz",
            timestamp=np.asarray([row.timestamp for row in rows], np.float64),
            tcp_world=tcp,
            allen_key_world=tool,
            tool_relative_tcp=relative,
            screw_angle_rad=np.asarray(
                [row.screw_angle_rad for row in rows], np.float64),
            screw_head_rise_m=np.asarray(
                [row.screw_head_rise_m for row in rows], np.float64),
            insertion_depth_m=np.asarray(
                [row.insertion_depth_m for row in rows], np.float64),
            radial_error_m=np.asarray(
                [row.radial_error_m for row in rows], np.float64),
            flats_error_deg=np.asarray(
                [row.flats_error_deg for row in rows], np.float64),
            valid_insertion=np.asarray(
                [row.inserted for row in rows], dtype=bool),
            key_screw_contact_force_N=np.asarray(
                [row.key_screw_force_N for row in rows], np.float64),
            robot_screw_contact_force_N=np.asarray(
                [row.robot_screw_force_N for row in rows], np.float64),
            robot_key_contact_force_N=np.asarray(
                [row.robot_key_force_N for row in rows], np.float64),
            gel_contact_force_N=np.asarray(
                [row.pad_forces_N for row in rows], np.float64),
            drive_torque_Nm=np.asarray(
                [row.drive_torque_Nm for row in rows], np.float64),
            key_end_world=np.asarray(
                [row.key_end_world for row in rows], np.float64),
            policy_end_history_index=np.int64(
                len(rows) if runtime.policy_end_history_index is None
                else runtime.policy_end_history_index),
        )
        _strict_json(self.root / "events.json", runtime.events)
        return {
            "available": True,
            "frame_count": len(rows),
            "collision_object_identity": "unavailable",
            "contact_points_world": "unavailable",
            "contact_normal_force_breakdown": "unavailable",
            "screw_full_world_pose": "unavailable",
        }

    def finalize(self, *, runtime, summary, error=None):
        self._save_replans()
        self._save_policy_steps()
        physics = self._save_physics(runtime)
        if self.save_video and self.fixed_frames:
            import imageio.v3 as iio
            iio.imwrite(
                self.root / "fixed_rollout.mp4",
                np.asarray(self.fixed_frames, dtype=np.uint8),
                fps=self.policy_hz)
        payload = {
            **dict(summary),
            "diagnostics_enabled": True,
            "replan_count": len(self.replans),
            "policy_step_count": len(self.steps),
            "physics": physics,
            "error": error,
        }
        _strict_json(self.root / "summary.json", payload)
        failure = analyze_rollout(self.root)
        _strict_json(self.root / "failure_summary.json", failure)
        return payload


def _stats(values):
    values = np.asarray(values, dtype=np.float64)
    values = values[np.isfinite(values)]
    if not len(values):
        return {"mean": None, "p95": None, "max": None}
    return {
        "mean": float(np.mean(values)),
        "p95": float(np.percentile(values, 95)),
        "max": float(np.max(values)),
    }


def _nearest_action(policy, timestamp):
    end = np.asarray(policy["effective_until"], dtype=np.float64)
    if not len(end):
        return None
    return int(np.clip(np.searchsorted(end, timestamp, side="left"),
                       0, len(end) - 1))


def analyze_rollout(root, *, robot_contact_threshold_N=0.1,
                    context_s=1.0, action_jump_threshold_mm=5.0):
    root = Path(root)
    physics_path = root / "physics_steps.npz"
    policy_path = root / "policy_steps.npz"
    if not physics_path.is_file() or not policy_path.is_file():
        return {
            "available": False,
            "reason": "physics_steps.npz and policy_steps.npz are required",
        }
    with np.load(physics_path, allow_pickle=False) as physics:
        p = {key: physics[key] for key in physics.files}
    with np.load(policy_path, allow_pickle=False) as policy:
        a = {key: policy[key] for key in policy.files}
    required_physics = {
        "timestamp", "robot_screw_contact_force_N", "valid_insertion",
        "screw_angle_rad", "key_screw_contact_force_N",
        "drive_torque_Nm", "tool_relative_tcp",
    }
    required_policy = {
        "effective_until", "raw_action_10d", "xyz_tracking_error_m",
        "rotation_tracking_error_deg",
    }
    missing = sorted(
        (required_physics - set(p)) | (required_policy - set(a)))
    if missing:
        return {
            "available": False,
            "reason": f"diagnostic arrays are incomplete: {missing}",
        }
    timestamp = p["timestamp"]
    force = p["robot_screw_contact_force_N"]
    above = np.flatnonzero(force > float(robot_contact_threshold_N))
    peak = int(np.argmax(force)) if len(above) else None
    force_max = float(np.max(force)) if len(force) else None
    inserted = np.asarray(p["valid_insertion"], dtype=bool)
    valid = np.flatnonzero(inserted)
    interruptions = []
    if len(valid):
        start_limit, stop_limit = int(valid[0]), int(valid[-1])
        missing = ~inserted[start_limit:stop_limit + 1]
        padded = np.r_[False, missing, False]
        starts = np.flatnonzero(~padded[:-1] & padded[1:]) + start_limit
        stops = np.flatnonzero(padded[:-1] & ~padded[1:]) + start_limit
        for start, stop in zip(starts, stops):
            interruptions.append({
                "start_s": float(timestamp[start]),
                "end_s": float(timestamp[min(stop, len(timestamp) - 1)]),
            })
    raw = np.asarray(a["raw_action_10d"], dtype=np.float64)
    jump = (np.linalg.norm(np.diff(raw[:, :3], axis=0), axis=1) * 1000.0
            if len(raw) > 1 else np.empty(0))
    rotation_jump = (
        rotation_geodesic_deg(raw[1:, 3:9], raw[:-1, 3:9])
        if len(raw) > 1 else np.empty(0))
    jump_indices = np.flatnonzero(jump > float(action_jump_threshold_mm)) + 1
    jump_events = [{
        "action_index": int(index),
        "timestamp_s": float(a["command_timestamp"][index]),
        "translation_jump_mm": float(jump[index - 1]),
        "rotation_jump_deg": float(rotation_jump[index - 1]),
    } for index in jump_indices]
    keyframes = []
    for label, index in (
            ("first_robot_screw_contact", None if not len(above) else int(above[0])),
            ("peak_robot_screw_contact", peak),
            ("last_valid_insertion", None if not len(valid) else int(valid[-1]))):
        if index is None:
            continue
        center = float(timestamp[index])
        mask = (timestamp >= center - context_s) & (timestamp <= center + context_s)
        action_index = _nearest_action(a, center)
        keyframes.append({
            "event": label,
            "timestamp_s": center,
            "physics_index": index,
            "policy_action_index": action_index,
            "window_start_s": float(timestamp[mask][0]),
            "window_end_s": float(timestamp[mask][-1]),
            "screw_angle_deg_start":
                float(np.degrees(p["screw_angle_rad"][mask][0])),
            "screw_angle_deg_end":
                float(np.degrees(p["screw_angle_rad"][mask][-1])),
            "robot_screw_force_N_max": float(np.max(force[mask])),
            "key_screw_force_N_max":
                float(np.max(p["key_screw_contact_force_N"][mask])),
            "drive_torque_mNm_max":
                float(np.max(np.abs(p["drive_torque_Nm"][mask])) * 1000.0),
        })
    early = (timestamp >= 0.0) & (timestamp <= 25.0)
    relative = np.asarray(p["tool_relative_tcp"], dtype=np.float64)
    relative_shift = np.linalg.norm(
        relative[:, :3, 3] - relative[0, :3, 3], axis=1) * 1000.0
    return {
        "available": True,
        "robot_contact_threshold_N": float(robot_contact_threshold_N),
        "first_abnormal_robot_screw_contact_s":
            None if not len(above) else float(timestamp[above[0]]),
        "robot_screw_contact_peak_N": force_max,
        "robot_screw_contact_peak_s":
            None if peak is None else float(timestamp[peak]),
        "robot_screw_contact_peak_action_index":
            None if peak is None else _nearest_action(a, timestamp[peak]),
        "last_valid_insertion_s":
            None if not len(valid) else float(timestamp[valid[-1]]),
        "insertion_interruptions": interruptions,
        "tcp_tracking_error_mm": _stats(
            np.asarray(a["xyz_tracking_error_m"]) * 1000.0),
        "rotation_tracking_error_deg": _stats(
            a["rotation_tracking_error_deg"]),
        "action_translation_jump_mm": _stats(jump),
        "action_jump_indices": jump_indices.tolist(),
        "action_jump_events": jump_events,
        "action_rotation_jump_deg": _stats(rotation_jump),
        "tool_relative_tcp_translation_change_mm": _stats(relative_shift),
        "early_0_25s": {
            "sample_count": int(np.sum(early)),
            "timestamp_s": timestamp[early].tolist(),
            "screw_angle_deg":
                np.degrees(p["screw_angle_rad"][early]).tolist(),
            "robot_screw_force_N": force[early].tolist(),
            "key_screw_force_N":
                p["key_screw_contact_force_N"][early].tolist(),
            "drive_torque_mNm":
                (p["drive_torque_Nm"][early] * 1000.0).tolist(),
        },
        "key_event_context": keyframes,
        "unavailable_fields": [
            "collision object/link identity",
            "contact point positions",
            "per-contact normal force",
            "full screw world pose",
        ],
    }
