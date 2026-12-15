"""Causal cycle-aware proprioceptive memory for ContactBench pi0.5."""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
import numpy as np

from force_bench.robot.eef_action import pose_xyzw_to_matrix
from .progress_memory import _so3_log

CYCLE_MEMORY_VERSION = "measured_cycle_memory_v1"
CYCLE_MEMORY_DIM = 6
CYCLE_AXIS_CALIBRATION = "train_measured_tcp_rotvec_uncentered_pca_v1"
DEFAULT_SMOOTHING_WINDOW_S = 0.25
DEFAULT_DIRECTION_DEADBAND_RAD = 0.02
DEFAULT_MIN_REVERSAL_ROTATION_RAD = 0.20


def _normalized_axis(axis):
    value = np.asarray(axis, dtype=np.float64)
    if value.shape != (3,) or not np.isfinite(value).all():
        raise ValueError("cycle axis must be finite shape [3]")
    norm = float(np.linalg.norm(value))
    if norm < 1e-10:
        raise ValueError("cycle axis is degenerate")
    return value / norm


def calibrate_cycle_axis(pose_sequences):
    """Fit a deterministic dominant rotation axis from train measured TCP only."""
    covariance = np.zeros((3, 3), dtype=np.float64)
    sample_count = 0
    for poses_xyzw in pose_sequences:
        poses = np.asarray(poses_xyzw, dtype=np.float64)
        if poses.ndim != 2 or poses.shape[1] != 7 or len(poses) < 2:
            raise ValueError("each calibration pose sequence must be [N,7], N>=2")
        if not np.isfinite(poses).all():
            raise ValueError("cycle-axis calibration poses must be finite")
        previous = pose_xyzw_to_matrix(poses[0])
        for pose in poses[1:]:
            current = pose_xyzw_to_matrix(pose)
            rotvec = _so3_log(previous[:3, :3].T @ current[:3, :3])
            previous = current
            if np.linalg.norm(rotvec) <= 1e-8:
                continue
            covariance += np.outer(rotvec, rotvec)
            sample_count += 1
    if sample_count == 0:
        raise ValueError("cycle-axis calibration has no nonzero measured rotations")
    values, vectors = np.linalg.eigh(covariance)
    axis = vectors[:, int(np.argmax(values))]
    largest = int(np.argmax(np.abs(axis)))
    if axis[largest] < 0:
        axis = -axis
    axis = _normalized_axis(axis)
    return axis.astype(np.float64), {
        "method": CYCLE_AXIS_CALIBRATION,
        "sample_count": int(sample_count),
        "eigenvalues": values.astype(float).tolist(),
        "sign_rule": "largest_absolute_component_positive",
        "fit_split": "train",
        "privileged_labels_used": False,
    }


@dataclass
class CycleMemory:
    """Online cycle memory driven only by measured TCP pose history."""

    axis: np.ndarray
    smoothing_window_s: float = DEFAULT_SMOOTHING_WINDOW_S
    direction_deadband_rad: float = DEFAULT_DIRECTION_DEADBAND_RAD
    minimum_reversal_rotation_rad: float = DEFAULT_MIN_REVERSAL_ROTATION_RAD
    _previous: np.ndarray | None = None
    _previous_pose: np.ndarray | None = None
    _previous_timestamp: float | None = None
    _recent: deque = field(default_factory=deque)
    _direction: int = 0
    _segment_signed: float = 0.0
    _segment_arc: float = 0.0
    _pending_signed: float = 0.0
    _pending_arc: float = 0.0
    _reversal_count: int = 0
    _reversal_timestamps: list = field(default_factory=list)
    _segment_displacements: list = field(default_factory=list)

    def __post_init__(self):
        self.axis = _normalized_axis(self.axis)
        if not np.isfinite(self.smoothing_window_s) or self.smoothing_window_s <= 0:
            raise ValueError("smoothing_window_s must be positive")
        if (not np.isfinite(self.direction_deadband_rad)
                or self.direction_deadband_rad <= 0):
            raise ValueError("direction_deadband_rad must be positive")
        if (not np.isfinite(self.minimum_reversal_rotation_rad)
                or self.minimum_reversal_rotation_rad <= self.direction_deadband_rad):
            raise ValueError(
                "minimum reversal rotation must exceed the direction deadband")

    @property
    def initialized(self):
        return self._previous is not None

    @property
    def reversal_count(self):
        return self._reversal_count

    @property
    def reversal_timestamps(self):
        return tuple(self._reversal_timestamps)

    @property
    def segment_displacements(self):
        return tuple(self._segment_displacements)

    def reset(self, pose_xyzw, timestamp):
        pose = np.asarray(pose_xyzw, dtype=np.float64)
        time_s = float(timestamp)
        if pose.shape != (7,) or not np.isfinite(pose).all():
            raise ValueError("measured TCP pose must be finite xyz+xyzw shape [7]")
        if not np.isfinite(time_s):
            raise ValueError("cycle timestamp must be finite")
        self._previous = pose_xyzw_to_matrix(pose)
        self._previous_pose = pose.copy()
        self._previous_timestamp = time_s
        self._recent.clear()
        self._direction = 0
        self._segment_signed = 0.0
        self._segment_arc = 0.0
        self._pending_signed = 0.0
        self._pending_arc = 0.0
        self._reversal_count = 0
        self._reversal_timestamps.clear()
        self._segment_displacements.clear()
        return self.snapshot()

    def update(self, pose_xyzw, timestamp):
        if not self.initialized:
            return self.reset(pose_xyzw, timestamp)
        pose = np.asarray(pose_xyzw, dtype=np.float64)
        time_s = float(timestamp)
        if pose.shape != (7,) or not np.isfinite(pose).all():
            raise ValueError("measured TCP pose must be finite xyz+xyzw shape [7]")
        if not np.isfinite(time_s):
            raise ValueError("cycle timestamp must be finite")
        if time_s < self._previous_timestamp:
            raise ValueError("cycle timestamp must not move backwards")
        if time_s == self._previous_timestamp:
            if np.array_equal(pose, self._previous_pose):
                return self.snapshot()
            raise ValueError(
                "repeated cycle timestamp must contain identical measured pose")

        current = pose_xyzw_to_matrix(pose)
        rotvec = _so3_log(self._previous[:3, :3].T @ current[:3, :3])
        signed = float(np.dot(rotvec, self.axis))
        arc = float(np.linalg.norm(rotvec))
        self._recent.append((time_s, rotvec.copy()))
        cutoff = time_s - self.smoothing_window_s
        while self._recent and self._recent[0][0] < cutoff - 1e-12:
            self._recent.popleft()
        recent_rotvec = np.sum(
            [entry[1] for entry in self._recent], axis=0)
        recent_signed = float(np.dot(recent_rotvec, self.axis))
        candidate = (
            1 if recent_signed >= self.direction_deadband_rad
            else -1 if recent_signed <= -self.direction_deadband_rad
            else 0
        )

        self._segment_signed += signed
        self._segment_arc += arc
        if self._direction == 0:
            if candidate:
                self._direction = candidate
        else:
            if signed * self._direction < 0:
                self._pending_signed += signed
                self._pending_arc += arc
            elif candidate == self._direction:
                self._pending_signed = 0.0
                self._pending_arc = 0.0
            if (candidate == -self._direction
                    and abs(self._pending_signed)
                    >= self.minimum_reversal_rotation_rad):
                self._segment_displacements.append(self._segment_signed)
                self._reversal_count += 1
                self._reversal_timestamps.append(time_s)
                self._direction = candidate
                self._segment_signed = self._pending_signed
                self._segment_arc = self._pending_arc
                self._pending_signed = 0.0
                self._pending_arc = 0.0

        self._previous = current
        self._previous_pose = pose.copy()
        self._previous_timestamp = time_s
        return self.snapshot()

    def snapshot(self):
        if not self.initialized:
            raise RuntimeError("CycleMemory must be reset before snapshot")
        recent_rotvec = (
            np.sum([entry[1] for entry in self._recent], axis=0)
            if self._recent else np.zeros(3, dtype=np.float64))
        normalized_count = (
            float(self._reversal_count) / float(self._reversal_count + 1))
        output = np.r_[
            recent_rotvec,
            self._segment_signed,
            self._segment_arc,
            normalized_count,
        ].astype(np.float32)
        if output.shape != (CYCLE_MEMORY_DIM,) or not np.isfinite(output).all():
            raise RuntimeError("cycle memory produced invalid output")
        return output


def build_cycle_memory(poses_xyzw, timestamps, axis, **kwargs):
    """Build per-frame cycle memory through the online update implementation."""
    poses = np.asarray(poses_xyzw, dtype=np.float64)
    times = np.asarray(timestamps, dtype=np.float64)
    if poses.ndim != 2 or poses.shape[1] != 7:
        raise ValueError("poses_xyzw must have shape [N,7]")
    if times.shape != (len(poses),) or len(poses) == 0:
        raise ValueError("cycle memory timestamps must match a nonempty pose sequence")
    memory = CycleMemory(axis=axis, **kwargs)
    rows = [
        memory.update(pose, timestamp)
        for pose, timestamp in zip(poses, times)
    ]
    return times.copy(), np.stack(rows).astype(np.float32), memory


def causal_cycle_memory_at(memory_timestamps, memory_values, query_timestamp):
    times = np.asarray(memory_timestamps, dtype=np.float64)
    values = np.asarray(memory_values, dtype=np.float32)
    query = float(query_timestamp)
    if times.ndim != 1 or values.shape != (len(times), CYCLE_MEMORY_DIM):
        raise ValueError("cycle timeline must be [N] and values [N,6]")
    if not np.isfinite(times).all() or not np.isfinite(query):
        raise ValueError("cycle memory timestamps must be finite")
    index = int(np.searchsorted(times, query, side="right") - 1)
    if index < 0:
        raise IndexError("observation precedes cycle memory")
    return values[index].copy(), index
