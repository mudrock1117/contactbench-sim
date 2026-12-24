"""Shared causal measured-proprioception history for ContactBench R4-A1."""
from __future__ import annotations

from dataclasses import dataclass, field
import numpy as np

from .progress_memory import _so3_log
from force_bench.robot.eef_action import pose_xyzw_to_matrix
from force_bench.data.timebase import causal_indices

TEMPORAL_HISTORY_VERSION = "measured_proprio_history48_v1"
TEMPORAL_ENCODER_VERSION = "causal_gru64_last_valid_prefix_zero_injection_v1"
TEMPORAL_HISTORY_LENGTH = 48
TEMPORAL_HISTORY_DIM = 7
TEMPORAL_HISTORY_HZ = 24
TEMPORAL_HISTORY_SIGNALS = (
    "delta_tcp_translation_xyz_m",
    "delta_tcp_rotation_rotvec_xyz_rad",
    "delta_total_gripper_width_m",
)


def _sample(pose_xyzw, gripper_width_m):
    pose = np.asarray(pose_xyzw, dtype=np.float64)
    width = float(gripper_width_m)
    if pose.shape != (7,) or not np.isfinite(pose).all():
        raise ValueError("measured TCP pose must be finite xyz+xyzw [7]")
    if not np.isfinite(width):
        raise ValueError("measured total gripper width must be finite")
    return pose, width


def measured_delta(previous_pose_xyzw, previous_width_m, pose_xyzw, width_m):
    """Return causal [dxyz, SO(3) log(R_prev.T R), dwidth]."""
    previous_pose, previous_width = _sample(previous_pose_xyzw, previous_width_m)
    pose, width = _sample(pose_xyzw, width_m)
    previous = pose_xyzw_to_matrix(previous_pose)
    current = pose_xyzw_to_matrix(pose)
    delta = np.r_[
        current[:3, 3] - previous[:3, 3],
        _so3_log(previous[:3, :3].T @ current[:3, :3]),
        width - previous_width,
    ].astype(np.float32)
    if delta.shape != (TEMPORAL_HISTORY_DIM,) or not np.isfinite(delta).all():
        raise RuntimeError("temporal history produced invalid delta")
    return delta


@dataclass
class TemporalHistoryBuffer:
    """Online causal ring buffer; reset prevents cross-episode leakage."""

    length: int = TEMPORAL_HISTORY_LENGTH
    _previous_pose: np.ndarray | None = None
    _previous_width: float | None = None
    _rows: list[np.ndarray] = field(default_factory=list)

    def reset(self):
        self._previous_pose = None
        self._previous_width = None
        self._rows.clear()

    def update(self, pose_xyzw, gripper_width_m):
        pose, width = _sample(pose_xyzw, gripper_width_m)
        if self._previous_pose is None:
            delta = np.zeros(TEMPORAL_HISTORY_DIM, dtype=np.float32)
        else:
            delta = measured_delta(
                self._previous_pose, self._previous_width, pose, width)
        self._previous_pose = pose.copy()
        self._previous_width = width
        self._rows.append(delta)
        if len(self._rows) > self.length:
            del self._rows[:-self.length]
        return self.snapshot()

    def snapshot(self):
        output = np.zeros(
            (self.length, TEMPORAL_HISTORY_DIM), dtype=np.float32)
        if self._rows:
            rows = np.stack(self._rows[-self.length:])
            output[-len(rows):] = rows
        return output


def build_temporal_history(poses_xyzw, gripper_widths_m):
    """Offline construction through the exact online accumulator."""
    poses = np.asarray(poses_xyzw, dtype=np.float64)
    widths = np.asarray(gripper_widths_m, dtype=np.float64)
    if poses.ndim != 2 or poses.shape[1] != 7:
        raise ValueError("poses_xyzw must have shape [N,7]")
    if widths.shape != (len(poses),) or len(poses) == 0:
        raise ValueError("gripper widths must be non-empty shape [N]")
    buffer = TemporalHistoryBuffer()
    return np.stack([
        buffer.update(pose, width) for pose, width in zip(poses, widths)
    ]).astype(np.float32)


def history_at(histories, index):
    values = np.asarray(histories, dtype=np.float32)
    if values.ndim != 3 or values.shape[1:] != (
            TEMPORAL_HISTORY_LENGTH, TEMPORAL_HISTORY_DIM):
        raise ValueError("histories must have shape [N,48,7]")
    index = int(index)
    if index < 0 or index >= len(values):
        raise IndexError("temporal history index outside episode")
    return values[index].copy()


def causal_history_at(poses_xyzw, gripper_widths_m, timestamps, query_timestamp,
                      *, policy_hz=TEMPORAL_HISTORY_HZ,
                      sampling_protocol="causal_v2_tolerant"):
    """Construct the current history from causal policy-rate source samples."""
    poses = np.asarray(poses_xyzw, dtype=np.float64)
    widths = np.asarray(gripper_widths_m, dtype=np.float64)
    times = np.asarray(timestamps, dtype=np.float64)
    query = float(query_timestamp)
    if poses.ndim != 2 or poses.shape[1] != 7:
        raise ValueError("poses_xyzw must have shape [N,7]")
    if widths.shape != (len(poses),) or times.shape != (len(poses),):
        raise ValueError("history timeline arrays must have matching length")
    # One preceding sample is required to form 48 causal deltas. Queries before
    # episode start are explicitly left-filled with the first measured sample.
    offsets = np.arange(TEMPORAL_HISTORY_LENGTH, -1, -1, dtype=np.float64)
    queries = query - offsets / float(policy_hz)
    clamped = np.maximum(queries, times[0])
    indices = causal_indices(times, clamped, protocol=sampling_protocol)
    selected_poses = poses[indices]
    selected_widths = widths[indices]
    rows = [
        measured_delta(selected_poses[i - 1], selected_widths[i - 1],
                       selected_poses[i], selected_widths[i])
        for i in range(1, len(selected_poses))
    ]
    output = np.stack(rows).astype(np.float32)
    if output.shape != (TEMPORAL_HISTORY_LENGTH, TEMPORAL_HISTORY_DIM):
        raise RuntimeError("causal history produced invalid shape")
    return output, indices


def normalize_history(history, stats):
    """Normalize all lags with the same train-fitted 7D statistics."""
    value = np.asarray(history, dtype=np.float32)
    mean = np.asarray(stats["mean"], dtype=np.float32)
    std = np.asarray(stats["std"], dtype=np.float32)
    if value.shape[-2:] != (TEMPORAL_HISTORY_LENGTH, TEMPORAL_HISTORY_DIM):
        raise ValueError("history must end in [48,7]")
    if mean.shape != (7,) or std.shape != (7,) or not np.isfinite(mean).all() or not np.isfinite(std).all():
        raise ValueError("history stats must be finite 7D")
    return (value - mean) / (std + 1e-6)

