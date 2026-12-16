"""Causal non-privileged measured path memory for ContactBench pi0.5."""
from __future__ import annotations

from dataclasses import dataclass
import numpy as np

from force_bench.robot.eef_action import (
    pose_xyzw_to_matrix,
    rotation_matrix_to_6d,
)

PROGRESS_MEMORY_VERSION = "measured_path_memory_v1"
PROGRESS_MEMORY_DIM = 14
STATE_CONTRACT_LEGACY = "relative_eef_10d"
STATE_CONTRACT_PROGRESS24 = "relative_eef_10d_measured_path_24d"
STATE_CONTRACT_CYCLE30 = "relative_eef_10d_measured_path_cycle_30d"
STATE_CONTRACT_QUALIFIED31 = "relative_eef_10d_measured_path_qualified_cycle_31d"
STATE_CONTRACT_RECOVERY32 = "relative_eef_10d_measured_path_qualified_cycle_recovery_32d"
STATE_CONTRACT_PERSISTENCE32 = "relative_eef_10d_measured_path_qualified_cycle_persistence_32d"
STATE_DIMS = {
    STATE_CONTRACT_LEGACY: 10,
    STATE_CONTRACT_PROGRESS24: 24,
    STATE_CONTRACT_CYCLE30: 30,
    STATE_CONTRACT_QUALIFIED31: 31,
    STATE_CONTRACT_RECOVERY32: 32,
    STATE_CONTRACT_PERSISTENCE32: 32,
}


def state_dim_for_contract(contract):
    try:
        return STATE_DIMS[str(contract)]
    except KeyError as error:
        raise ValueError(
            f"unsupported pi0.5 state_contract {contract!r}; "
            f"expected one of {tuple(STATE_DIMS)}"
        ) from error


def _so3_log(rotation):
    """Stable SO(3) logarithm, returned as a rotation vector."""
    rotation = np.asarray(rotation, dtype=np.float64)
    if rotation.shape != (3, 3) or not np.isfinite(rotation).all():
        raise ValueError("relative rotation must be finite [3,3]")
    cosine = float(np.clip((np.trace(rotation) - 1.0) * 0.5, -1.0, 1.0))
    angle = float(np.arccos(cosine))
    skew = np.array([
        rotation[2, 1] - rotation[1, 2],
        rotation[0, 2] - rotation[2, 0],
        rotation[1, 0] - rotation[0, 1],
    ], dtype=np.float64)
    if angle < 1e-8:
        return 0.5 * skew
    if np.pi - angle < 1e-6:
        # Near pi, sin(angle) is ill-conditioned. Recover a deterministic
        # eigen-axis from R + I; its sign is fixed by the largest skew term.
        symmetric = 0.5 * (rotation + np.eye(3))
        axis_index = int(np.argmax(np.diag(symmetric)))
        axis = symmetric[:, axis_index]
        norm = float(np.linalg.norm(axis))
        if norm < 1e-10:
            values, vectors = np.linalg.eigh(rotation)
            axis = vectors[:, int(np.argmin(np.abs(values - 1.0)))]
            norm = float(np.linalg.norm(axis))
        axis = axis / norm
        if abs(skew[axis_index]) > 1e-12 and axis[axis_index] * skew[axis_index] < 0:
            axis = -axis
        elif abs(skew[axis_index]) <= 1e-12:
            largest = int(np.argmax(np.abs(axis)))
            if axis[largest] < 0:
                axis = -axis
        return axis * angle
    return skew * (angle / (2.0 * np.sin(angle)))


def _validate_sample(pose_xyzw, gripper_width_m, timestamp):
    pose = np.asarray(pose_xyzw, dtype=np.float64)
    width = float(gripper_width_m)
    time_s = float(timestamp)
    if pose.shape != (7,) or not np.isfinite(pose).all():
        raise ValueError("measured TCP pose must be finite xyz+xyzw shape [7]")
    if not np.isfinite(width):
        raise ValueError("measured total gripper width must be finite")
    if not np.isfinite(time_s):
        raise ValueError("timestamp must be finite")
    return pose, width, time_s


@dataclass
class MeasuredPathMemory:
    """Stateful 60 Hz accumulator using only measured TCP and gripper state."""

    _initial: np.ndarray | None = None
    _previous: np.ndarray | None = None
    _previous_pose: np.ndarray | None = None
    _previous_width: float | None = None
    _previous_timestamp: float | None = None
    _translation_path: float = 0.0
    _rotation_arc: float = 0.0
    _positive_rotation: float = 0.0
    _negative_rotation: float = 0.0
    _gripper_path: float = 0.0

    def reset(self, pose_xyzw, gripper_width_m, timestamp):
        pose, width, time_s = _validate_sample(
            pose_xyzw, gripper_width_m, timestamp)
        transform = pose_xyzw_to_matrix(pose)
        self._initial = transform
        self._previous = transform.copy()
        self._previous_pose = pose.copy()
        self._previous_width = width
        self._previous_timestamp = time_s
        self._translation_path = 0.0
        self._rotation_arc = 0.0
        self._positive_rotation = 0.0
        self._negative_rotation = 0.0
        self._gripper_path = 0.0
        return self.snapshot()

    @property
    def initialized(self):
        return self._initial is not None

    def update(self, pose_xyzw, gripper_width_m, timestamp):
        if not self.initialized:
            return self.reset(pose_xyzw, gripper_width_m, timestamp)
        pose, width, time_s = _validate_sample(
            pose_xyzw, gripper_width_m, timestamp)
        if time_s < self._previous_timestamp:
            raise ValueError("measured path timestamp must not move backwards")
        if time_s == self._previous_timestamp:
            if (np.array_equal(pose, self._previous_pose)
                    and width == self._previous_width):
                return self.snapshot()
            raise ValueError(
                "repeated timestamp must contain the identical measured state")
        current = pose_xyzw_to_matrix(pose)
        omega = _so3_log(self._previous[:3, :3].T @ current[:3, :3])
        signed = float(omega[2])
        self._translation_path += float(np.linalg.norm(
            current[:3, 3] - self._previous[:3, 3]))
        self._rotation_arc += float(np.linalg.norm(omega))
        self._positive_rotation += max(signed, 0.0)
        self._negative_rotation += max(-signed, 0.0)
        self._gripper_path += abs(width - self._previous_width)
        self._previous = current
        self._previous_pose = pose.copy()
        self._previous_width = width
        self._previous_timestamp = time_s
        return self.snapshot()

    def snapshot(self):
        if not self.initialized:
            raise RuntimeError("MeasuredPathMemory must be reset before snapshot")
        relative = np.linalg.inv(self._initial) @ self._previous
        output = np.r_[
            relative[:3, 3],
            rotation_matrix_to_6d(relative[:3, :3]),
            self._translation_path,
            self._rotation_arc,
            self._positive_rotation,
            self._negative_rotation,
            self._gripper_path,
        ].astype(np.float32)
        if output.shape != (PROGRESS_MEMORY_DIM,) or not np.isfinite(output).all():
            raise RuntimeError("measured path memory produced invalid output")
        return output


def build_measured_path_memory(poses_xyzw, gripper_widths_m, timestamps):
    """Build causal per-frame memory by invoking the online accumulator."""
    poses = np.asarray(poses_xyzw, dtype=np.float64)
    widths = np.asarray(gripper_widths_m, dtype=np.float64)
    times = np.asarray(timestamps, dtype=np.float64)
    if poses.ndim != 2 or poses.shape[1] != 7:
        raise ValueError("poses_xyzw must have shape [N,7]")
    if widths.shape != (len(poses),) or times.shape != (len(poses),):
        raise ValueError("offline memory inputs must have matching length")
    if len(poses) == 0:
        raise ValueError("offline memory requires at least one measured state")
    accumulator = MeasuredPathMemory()
    rows = [
        accumulator.update(pose, width, timestamp)
        for pose, width, timestamp in zip(poses, widths, times)
    ]
    return times.copy(), np.stack(rows).astype(np.float32)


def causal_memory_at(memory_timestamps, memory_values, query_timestamp):
    """Return the latest memory whose timestamp is not after the query."""
    times = np.asarray(memory_timestamps, dtype=np.float64)
    values = np.asarray(memory_values, dtype=np.float32)
    query = float(query_timestamp)
    if times.ndim != 1 or values.shape != (len(times), PROGRESS_MEMORY_DIM):
        raise ValueError("memory timeline must be [N] and values [N,14]")
    if not np.isfinite(query) or not np.isfinite(times).all():
        raise ValueError("memory timestamps must be finite")
    index = int(np.searchsorted(times, query, side="right") - 1)
    if index < 0:
        raise IndexError("observation precedes measured path memory")
    return values[index].copy(), index
