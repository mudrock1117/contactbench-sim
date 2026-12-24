"""R3-C1 causal directional-persistence memory.

The first seven values are the unmodified R3-A3 QualifiedCycleMemory
snapshot.  The eighth value measures dominant-axis directional persistence
within the same frozen causal reversal segment.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import numpy as np

from force_bench.robot.eef_action import pose_xyzw_to_matrix
from .progress_memory import _so3_log
from .qualified_cycle_memory import QualifiedCycleMemory, _validate_calibration

DIRECTIONAL_PERSISTENCE_MEMORY_VERSION = "qualified_cycle_directional_persistence_memory_v1"
DIRECTIONAL_PERSISTENCE_MEMORY_DIM = 8
DIRECTIONAL_PERSISTENCE_EPS_MOTION_RAD = 1e-8


@dataclass
class DirectionalPersistenceMemory:
    calibration: dict
    _base: QualifiedCycleMemory = field(init=False)
    _segment_dominant_abs: float = 0.0
    _pending_dominant_abs: float = 0.0

    def __post_init__(self):
        _validate_calibration(self.calibration)
        self._base = QualifiedCycleMemory(self.calibration)

    @property
    def events(self):
        return self._base.events

    @property
    def dominant_abs(self):
        return float(self._segment_dominant_abs)

    @property
    def directional_persistence(self):
        dominant_abs = float(self._segment_dominant_abs)
        if dominant_abs < DIRECTIONAL_PERSISTENCE_EPS_MOTION_RAD:
            return 0.0
        signed = abs(float(self._base._tracker._segment_signed))
        return float(np.clip(signed / dominant_abs, 0.0, 1.0))

    def reset(self, pose_xyzw, timestamp):
        base = self._base.reset(pose_xyzw, timestamp)
        self._segment_dominant_abs = 0.0
        self._pending_dominant_abs = 0.0
        return np.r_[base, np.float32(0.0)].astype(np.float32)

    def update(self, pose_xyzw, timestamp):
        tracker = self._base._tracker
        if tracker._previous is None:
            return self.reset(pose_xyzw, timestamp)
        pose = np.asarray(pose_xyzw, np.float64)
        timestamp = float(timestamp)
        if pose.shape != (7,) or not np.isfinite(pose).all():
            raise ValueError("measured TCP pose must be finite xyz+xyzw shape [7]")
        if not np.isfinite(timestamp):
            raise ValueError("timestamp must be finite")
        if timestamp < tracker._previous_timestamp:
            raise ValueError("cycle timestamp must not move backwards")
        if timestamp == tracker._previous_timestamp:
            self._base.update(pose, timestamp)
            return self.snapshot()

        current = pose_xyzw_to_matrix(pose)
        increment = float(np.dot(
            _so3_log(tracker._previous[:3, :3].T @ current[:3, :3]),
            tracker.axis,
        ))
        old_direction = int(tracker._direction)
        if old_direction and increment * old_direction < 0.0:
            self._pending_dominant_abs += abs(increment)
        event_count = len(self._base.events)
        self._base.update(pose, timestamp)
        if len(self._base.events) > event_count:
            # The frozen tracker has confirmed a reversal. Its new segment
            # already contains the pending opposite-direction increments.
            self._segment_dominant_abs = self._pending_dominant_abs
            self._pending_dominant_abs = 0.0
        else:
            self._segment_dominant_abs += abs(increment)
            if abs(float(tracker._pending_signed)) < 1e-15:
                self._pending_dominant_abs = 0.0
        return self.snapshot()

    def snapshot(self):
        base = self._base.snapshot()
        output = np.r_[base, self.directional_persistence].astype(np.float32)
        if (output.shape != (DIRECTIONAL_PERSISTENCE_MEMORY_DIM,)
                or not np.isfinite(output).all()):
            raise RuntimeError("directional persistence memory produced invalid output")
        return output


def build_directional_persistence_memory(poses_xyzw, timestamps, calibration):
    poses = np.asarray(poses_xyzw, np.float64)
    times = np.asarray(timestamps, np.float64)
    if poses.ndim != 2 or poses.shape[1] != 7:
        raise ValueError("poses_xyzw must have shape [N,7]")
    if times.shape != (len(poses),) or not len(poses):
        raise ValueError("timestamps must match a nonempty pose sequence")
    memory = DirectionalPersistenceMemory(calibration)
    rows = [memory.update(pose, timestamp)
            for pose, timestamp in zip(poses, times)]
    return times.copy(), np.stack(rows).astype(np.float32), memory


def causal_directional_persistence_at(timestamps, values, query_timestamp):
    times = np.asarray(timestamps, np.float64)
    values = np.asarray(values, np.float32)
    if values.shape != (len(times), DIRECTIONAL_PERSISTENCE_MEMORY_DIM):
        raise ValueError("directional persistence timeline must be [N,8]")
    index = int(np.searchsorted(times, float(query_timestamp), side="right") - 1)
    if index < 0:
        raise IndexError("observation precedes directional persistence memory")
    return values[index].copy(), index
