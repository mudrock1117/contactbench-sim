"""Read-only diagnostics shared by official DP offline and online tools."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import time

import numpy as np

from force_bench.robot.eef_action import rotation_6d_to_matrix


def require_finite(name, value):
    array = np.asarray(value)
    bad = np.argwhere(~np.isfinite(array))
    if len(bad):
        suffix = "".join(f"[{int(i)}]" for i in bad[0])
        raise ValueError(f"{name}{suffix} is non-finite")
    return array


def official_executable_slice(action_pred, n_obs_steps=2, n_action_steps=8):
    action_pred = require_finite("action_pred", action_pred)
    start = int(n_obs_steps) - 1
    stop = start + int(n_action_steps)
    if action_pred.ndim < 2 or start < 0 or stop > action_pred.shape[-2]:
        raise ValueError("official action slice exceeds prediction horizon")
    return action_pred[..., start:stop, :]


def official_prediction_sequence(prediction_result):
    """Return the full diffusion horizon, never the pre-sliced executable action."""
    if not isinstance(prediction_result, dict):
        raise TypeError("official prediction result must be a mapping")
    if "action_pred" not in prediction_result:
        raise KeyError(
            "official prediction result is missing full-horizon 'action_pred'; "
            "the 'action' field is already executable and must not be sliced again")
    return prediction_result["action_pred"]


def rotation_geodesic_deg(first, second):
    first, second = np.asarray(first), np.asarray(second)
    if first.shape != second.shape or first.shape[-1] != 6:
        raise ValueError("rotation arrays must share shape [...,6]")
    flat_a, flat_b = first.reshape(-1, 6), second.reshape(-1, 6)
    result = []
    for a, b in zip(flat_a, flat_b):
        relative = rotation_6d_to_matrix(a).T @ rotation_6d_to_matrix(b)
        result.append(np.degrees(np.arccos(np.clip(
            (np.trace(relative) - 1.0) / 2.0, -1.0, 1.0))))
    return np.asarray(result).reshape(first.shape[:-1])


def action_error(predicted, expert):
    predicted = require_finite("predicted", predicted).astype(float)
    expert = require_finite("expert", expert).astype(float)
    if predicted.shape != expert.shape or predicted.ndim != 2 or predicted.shape[1] != 10:
        raise ValueError("actions must share finite shape [N,10]")
    translation = np.linalg.norm(predicted[:, :3] - expert[:, :3], axis=1) * 1000.0
    rotation = rotation_geodesic_deg(predicted[:, 3:9], expert[:, 3:9])
    gripper = np.abs(predicted[:, 9] - expert[:, 9]) * 1000.0
    def stats(values):
        return {"mean": float(np.mean(values)), "max": float(np.max(values)),
                "p50": float(np.percentile(values, 50)),
                "p90": float(np.percentile(values, 90)),
                "p95": float(np.percentile(values, 95))}
    return {
        "translation_mm": translation, "rotation_deg": rotation,
        "gripper_mm": gripper,
        "summary": {"translation_mm": stats(translation),
                    "rotation_deg": stats(rotation),
                    "gripper_mm": stats(gripper)}}


def tensor_summary(value):
    array = require_finite("tensor", value)
    return {"shape": list(array.shape), "dtype": str(array.dtype),
            "min": float(array.min()), "max": float(array.max()),
            "sha256": hashlib.sha256(np.ascontiguousarray(array).tobytes()).hexdigest()}


def model_state_fingerprint(model):
    digest = hashlib.sha256()
    keys = []
    for name, value in sorted(model.state_dict().items()):
        array = value.detach().cpu().numpy()
        require_finite(f"model.{name}", array)
        digest.update(name.encode())
        digest.update(str(array.shape).encode())
        digest.update(np.ascontiguousarray(array).tobytes())
        if "normalizer" in name:
            keys.append(name)
    return {"sha256": digest.hexdigest(), "normalizer_keys": keys}


def physical_snapshot(env):
    runtime = getattr(env, "task_physics", None)
    row = getattr(runtime, "latest", None)
    if runtime is None or row is None:
        return {"available": False}
    th = runtime.thresholds
    return {
        "available": True,
        "tool_end_world_m": np.asarray(row.key_end_world).tolist(),
        "screw_axis_xy_m": np.asarray(runtime.screw_xy).tolist(),
        "radial_error_m": float(row.radial_error_m),
        "insertion_depth_m": float(row.insertion_depth_m),
        "key_screw_force_N": float(row.key_screw_force_N),
        "robot_screw_force_N": float(row.robot_screw_force_N),
        "robot_screw_contact_parts": None,
        "robot_screw_contact_parts_status": "unavailable",
        "inserted": bool(row.inserted),
        "inserted_conditions": {
            "contact": bool(row.key_screw_force_N > th.contact_free_N),
            "depth": bool(row.insertion_depth_m > th.insertion_depth_m),
            "radial": bool(row.radial_error_m < th.radial_error_m),
            "flats": bool(row.flats_error_deg < th.flats_error_deg)},
        "drive_torque_Nm": float(row.drive_torque_Nm),
        "screw_angle_rad": float(row.screw_angle_rad)}


def _json_value(value):
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, dict):
        return {key: _json_value(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_value(item) for item in value]
    return value


class ClosedLoopDiagnosticWriter:
    """Optional evidence writer; owns no simulator or RNG state."""
    def __init__(self, directory):
        self.root = Path(directory)
        self.root.mkdir(parents=True, exist_ok=True)
        self.actions = self.root / "actions.jsonl"

    def replan(self, index, *, timestamp, rgb, agent_pos, anchor,
               gripper_width, actions, request_elapsed_s, tactile=None,
               tactile_valid=None, tactile_timestamp=None,
               tactile_age_s=None):
        rgb = require_finite("rgb", rgb)
        agent_pos = require_finite("agent_pos", agent_pos)
        actions = require_finite("actions", actions)
        arrays = dict(
            timestamp=np.float64(timestamp), rgb=np.asarray(rgb, np.uint8),
            agent_pos=np.asarray(agent_pos, np.float32),
            anchor=np.asarray(anchor, np.float64),
            gripper_width=np.float64(gripper_width),
            actions=np.asarray(actions, np.float32),
            request_elapsed_s=np.float64(request_elapsed_s))
        tactile_fields=(tactile,tactile_valid,tactile_timestamp,tactile_age_s)
        if any(value is not None for value in tactile_fields):
            if not all(value is not None for value in tactile_fields):
                raise ValueError("diagnostic tactile fields must be complete")
            arrays.update(
                tactile=require_finite("tactile",tactile).astype(np.float32),
                tactile_valid=require_finite(
                    "tactile_valid",tactile_valid).astype(np.float32),
                tactile_timestamp=require_finite(
                    "tactile_timestamp",tactile_timestamp).astype(np.float64),
                tactile_age_s=require_finite(
                    "tactile_age_s",tactile_age_s).astype(np.float64))
        np.savez_compressed(self.root / f"replan_{index:04d}.npz", **arrays)

    def action(self, payload):
        with self.actions.open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(_json_value(payload), allow_nan=False) + "\n")

    def summary(self, payload):
        (self.root/"summary.json").write_text(
            json.dumps(_json_value(payload),indent=2,allow_nan=False)+"\n",
            encoding="utf-8")


def timed_prediction(client, agent, images, **kwargs):
    started = time.perf_counter()
    result = client.predict(agent, images, **kwargs)
    return result, time.perf_counter() - started


def predict_with_seed(policy, observation, seed):
    """Sample without advancing the caller's default PyTorch RNG streams."""
    import torch
    device = next(policy.parameters()).device
    devices = []
    if device.type == "cuda":
        devices = [device.index if device.index is not None
                   else torch.cuda.current_device()]
    with torch.random.fork_rng(devices=devices):
        torch.manual_seed(int(seed))
        if device.type == "cuda":
            torch.cuda.manual_seed_all(int(seed))
        with torch.inference_mode():
            return policy.predict_action(observation)
