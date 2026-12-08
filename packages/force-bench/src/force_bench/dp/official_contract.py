"""Pure validation for official DP timing and recorded command fields."""
from __future__ import annotations
import numpy as np

from force_bench.robot.eef_action import (
    encode_absolute_eef, encode_relative_eef, relative_eef_history)

RELATIVE_ACTION_REPRESENTATION = (
    "fixed_chunk_anchor_relative_eef_xyz_rot6d_absolute_gripper_width_m")
ABSOLUTE_ACTION_REPRESENTATION = (
    "world_absolute_eef_xyz_rot6d_absolute_gripper_width_m")
ACTION_REPRESENTATIONS = (
    RELATIVE_ACTION_REPRESENTATION, ABSOLUTE_ACTION_REPRESENTATION)

RELATIVE_OBSERVATION_REPRESENTATION = (
    "current_anchor_relative_eef_history_xyz_rot6d_absolute_gripper_width_m")
ABSOLUTE_OBSERVATION_REPRESENTATION = (
    "world_absolute_eef_history_xyz_rot6d_absolute_gripper_width_m")
OBSERVATION_REPRESENTATIONS = (
    RELATIVE_OBSERVATION_REPRESENTATION,
    ABSOLUTE_OBSERVATION_REPRESENTATION)


def observation_representation_from_contract(contract):
    value = str(contract.get(
        "observation_representation",
        RELATIVE_OBSERVATION_REPRESENTATION))
    if value not in OBSERVATION_REPRESENTATIONS:
        raise ValueError(f"unsupported observation representation {value!r}")
    return value


def encode_eef_observation_history(
        representation, poses_world, widths_m, current_anchor_world):
    """Shared measured 10D proprio encoding for train/eval/online paths."""
    representation = str(representation)
    poses_world = np.asarray(poses_world, dtype=np.float64)
    widths_m = np.asarray(widths_m, dtype=np.float64)
    if poses_world.ndim != 3 or poses_world.shape[1:] != (4, 4):
        raise ValueError("history poses must have shape [H,4,4]")
    if widths_m.shape != (len(poses_world),):
        raise ValueError("history widths must have shape [H]")
    if not np.isfinite(poses_world).all() or not np.isfinite(widths_m).all():
        raise ValueError("observation history must be finite")
    if representation == RELATIVE_OBSERVATION_REPRESENTATION:
        return relative_eef_history(
            poses_world, widths_m, current_anchor_world).astype(np.float32)
    if representation == ABSOLUTE_OBSERVATION_REPRESENTATION:
        return np.stack([
            encode_absolute_eef(pose, width)
            for pose, width in zip(poses_world, widths_m)]).astype(np.float32)
    raise ValueError(f"unsupported observation representation {representation!r}")


def action_representation_from_contract(contract):
    value=contract.get("action_representation",
                       contract.get("action_semantics",
                                    RELATIVE_ACTION_REPRESENTATION))
    value=str(value)
    if value not in ACTION_REPRESENTATIONS:
        raise ValueError(f"unsupported action representation {value!r}")
    return value


def encode_eef_action(representation, *, anchor_world,
                      target_world, gripper_width_m):
    representation=str(representation)
    if representation==RELATIVE_ACTION_REPRESENTATION:
        return encode_relative_eef(
            anchor_world,target_world,gripper_width_m)
    if representation==ABSOLUTE_ACTION_REPRESENTATION:
        return encode_absolute_eef(target_world,gripper_width_m)
    raise ValueError(f"unsupported action representation {representation!r}")

EEF_FIELDS={
    "action_anchor_tcp_pose_world_xyzw": (7,),
    "action_tcp_target_world_xyzw": (7,),
    "action_anchor_gripper_width_m": (),
    "action_gripper_width_m": (),
}
AUX_FIELDS=("action_target_velocity","action_feedforward")

def official_action_query_times(current_time, *, policy_hz, horizon, n_obs_steps):
    """Upstream trajectory: current command is exactly index n_obs_steps-1."""
    if policy_hz<=0 or horizon<1 or not 1<=n_obs_steps<=horizon:
        raise ValueError("invalid official DP time configuration")
    return float(current_time)+(np.arange(horizon)-(n_obs_steps-1))/float(policy_hz)

def validate_eef_episode_arrays(arrays, transition_count, *, auxiliary_tolerance=1e-8):
    missing=[key for key in (*EEF_FIELDS,*AUX_FIELDS) if key not in arrays]
    if missing:
        raise ValueError(f"missing exact command fields {missing}")
    for key,suffix in EEF_FIELDS.items():
        value=np.asarray(arrays[key])
        expected=(int(transition_count),)+suffix
        if value.shape!=expected or not np.isfinite(value).all():
            raise ValueError(f"{key} must be finite shape {expected}, got {value.shape}")
    for key in AUX_FIELDS:
        value=np.asarray(arrays[key])
        if value.shape!=(int(transition_count),9) or not np.isfinite(value).all():
            raise ValueError(f"{key} must be finite shape {(int(transition_count),9)}")
        peak=float(np.max(np.abs(value),initial=0.0))
        if peak>auxiliary_tolerance:
            raise ValueError(
                f"{key} peak {peak:g} is nonzero; 10D pose targets do not encode this "
                "auxiliary expert control and no conversion will be fabricated")
    return True


TACTILE_PAD_ORDER = ("gel_left", "gel_right")
TACTILE_PRESSURE_TRANSFORM = "log1p_pressure_pa_over_scale"
TACTILE_VALID_SEMANTICS = (
    "per-pad 1=sampled finite pressure (zero may mean no contact); "
    "0=no valid pressure observation and pressure tensor must be zero"
)


def tactile_contract_from_contract(contract):
    """Return a validated tactile contract; old visual checkpoints stay disabled."""
    enabled = bool(contract.get("tactile_enabled", False))
    if not enabled:
        return {"enabled": False}
    required = (
        "tactile_shape", "tactile_dtype", "tactile_units",
        "tactile_pad_order", "tactile_valid_shape",
        "tactile_valid_semantics", "tactile_pressure_transform",
        "tactile_pressure_scale_pa", "tactile_encoder_type",
        "tactile_feature_dim", "tactile_sampling_hz",
        "tactile_timestamp_semantics")
    missing = [name for name in required if name not in contract]
    if missing:
        raise ValueError(f"tactile checkpoint contract misses {missing}")
    if list(contract["tactile_shape"]) != [2, 16, 16]:
        raise ValueError("tactile checkpoint requires [2,16,16] pressure")
    if list(contract["tactile_valid_shape"]) != [2]:
        raise ValueError("tactile validity must have shape [2]")
    if str(contract["tactile_dtype"]) != "float32":
        raise ValueError("tactile pressure dtype must be float32")
    if str(contract["tactile_units"]) != "Pa":
        raise ValueError("tactile pressure units must be Pa")
    if tuple(contract["tactile_pad_order"]) != TACTILE_PAD_ORDER:
        raise ValueError("tactile pad order must be gel_left, gel_right")
    if str(contract["tactile_pressure_transform"]) != TACTILE_PRESSURE_TRANSFORM:
        raise ValueError("unsupported tactile pressure transform")
    scale = float(contract["tactile_pressure_scale_pa"])
    if not np.isfinite(scale) or scale <= 0:
        raise ValueError("tactile pressure scale must be finite and positive")
    if int(contract["tactile_feature_dim"]) != 34:
        raise ValueError("shared tactile encoder feature dimension must be 34")
    if float(contract["tactile_sampling_hz"]) != float(contract["policy_hz"]):
        raise ValueError("tactile sampling rate must match policy rate")
    return {"enabled": True, **{name: contract[name] for name in required}}
