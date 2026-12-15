"""Qualified causal proprioceptive cycle progress for ContactBench pi0.5."""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
import numpy as np

from force_bench.robot.eef_action import pose_xyzw_to_matrix
from .cycle_memory import (
    CYCLE_AXIS_CALIBRATION,
    DEFAULT_DIRECTION_DEADBAND_RAD,
    DEFAULT_MIN_REVERSAL_ROTATION_RAD,
    DEFAULT_SMOOTHING_WINDOW_S,
    _normalized_axis,
    calibrate_cycle_axis,
)
from .progress_memory import _so3_log

QUALIFIED_CYCLE_MEMORY_VERSION = "qualified_proprioceptive_cycle_memory_v2"
QUALIFIED_CYCLE_MEMORY_DIM = 7
QUALIFICATION_CALIBRATION_VERSION = "train_robust_positive_segments_v1"


def _robust_location_scale(values, *, relative_floor=0.10):
    values = np.asarray(values, dtype=np.float64)
    if values.ndim != 1 or not len(values) or not np.isfinite(values).all():
        raise ValueError("robust statistics require finite nonempty values")
    median = float(np.median(values))
    mad = float(np.median(np.abs(values - median)))
    scale = max(1.4826 * mad, relative_floor * abs(median), 1e-4)
    return median, scale


def _validate_calibration(calibration):
    if not isinstance(calibration, dict):
        raise ValueError("qualified cycle calibration must be a mapping")
    required = {
        "version", "memory_version", "fit_split", "privileged_labels_used", "validation_refit",
        "seed35_read", "cycle_axis", "reference_positive_rotation_rad",
        "reference_effective_stroke_scale", "positive_rotation",
        "positive_arc", "segmenter",
    }
    missing = required - set(calibration)
    if missing:
        raise ValueError(f"qualified cycle calibration missing {sorted(missing)}")
    if calibration["version"] != QUALIFICATION_CALIBRATION_VERSION:
        raise ValueError("qualified cycle calibration version mismatch")
    if calibration["memory_version"] != QUALIFIED_CYCLE_MEMORY_VERSION:
        raise ValueError("qualified cycle memory version mismatch")
    if calibration["fit_split"] != "train":
        raise ValueError("qualified cycle calibration must be train-fitted")
    if calibration["privileged_labels_used"] is not False:
        raise ValueError("privileged labels must not enter cycle calibration")
    if calibration["validation_refit"] is not False or calibration["seed35_read"] is not False:
        raise ValueError("validation refit and Seed35 reads are prohibited")
    axis = _normalized_axis(calibration["cycle_axis"])
    for name in ("reference_positive_rotation_rad", "reference_effective_stroke_scale"):
        value = float(calibration[name])
        if not np.isfinite(value) or value <= 0:
            raise ValueError(f"{name} must be finite and positive")
    for name in ("positive_rotation", "positive_arc"):
        stats = calibration[name]
        if not isinstance(stats, dict):
            raise ValueError(f"{name} statistics must be a mapping")
        for key in ("median", "scale"):
            value = float(stats[key])
            if not np.isfinite(value) or (key == "scale" and value <= 0):
                raise ValueError(f"{name}.{key} is invalid")
    return axis


@dataclass
class _SegmentTracker:
    axis: np.ndarray
    smoothing_window_s: float = DEFAULT_SMOOTHING_WINDOW_S
    direction_deadband_rad: float = DEFAULT_DIRECTION_DEADBAND_RAD
    minimum_reversal_rotation_rad: float = DEFAULT_MIN_REVERSAL_ROTATION_RAD
    _previous: np.ndarray | None = None
    _previous_pose: np.ndarray | None = None
    _previous_timestamp: float | None = None
    _segment_start_timestamp: float | None = None
    _recent: deque = field(default_factory=deque)
    _direction: int = 0
    _segment_signed: float = 0.0
    _segment_arc: float = 0.0
    _segment_path_m: float = 0.0
    _pending_signed: float = 0.0
    _pending_arc: float = 0.0
    _pending_path_m: float = 0.0
    _reversal_count: int = 0

    def __post_init__(self):
        self.axis = _normalized_axis(self.axis)

    def reset(self, pose_xyzw, timestamp):
        pose = np.asarray(pose_xyzw, dtype=np.float64)
        timestamp = float(timestamp)
        if pose.shape != (7,) or not np.isfinite(pose).all() or not np.isfinite(timestamp):
            raise ValueError("measured TCP pose/timestamp must be finite")
        self._previous = pose_xyzw_to_matrix(pose)
        self._previous_pose = pose.copy()
        self._previous_timestamp = timestamp
        self._segment_start_timestamp = timestamp
        self._recent.clear()
        self._direction = 0
        self._segment_signed = self._segment_arc = self._segment_path_m = 0.0
        self._pending_signed = self._pending_arc = self._pending_path_m = 0.0
        self._reversal_count = 0
        return None

    def update(self, pose_xyzw, timestamp):
        if self._previous is None:
            self.reset(pose_xyzw, timestamp)
            return None
        pose = np.asarray(pose_xyzw, dtype=np.float64)
        timestamp = float(timestamp)
        if pose.shape != (7,) or not np.isfinite(pose).all() or not np.isfinite(timestamp):
            raise ValueError("measured TCP pose/timestamp must be finite")
        if timestamp < self._previous_timestamp:
            raise ValueError("cycle timestamp must not move backwards")
        if timestamp == self._previous_timestamp:
            if np.array_equal(pose, self._previous_pose):
                return None
            raise ValueError("repeated timestamp must contain identical measured pose")

        current = pose_xyzw_to_matrix(pose)
        rotvec = _so3_log(self._previous[:3, :3].T @ current[:3, :3])
        signed = float(np.dot(rotvec, self.axis))
        arc = float(np.linalg.norm(rotvec))
        path_m = float(np.linalg.norm(pose[:3] - self._previous_pose[:3]))
        self._recent.append((timestamp, rotvec.copy()))
        cutoff = timestamp - self.smoothing_window_s
        while self._recent and self._recent[0][0] < cutoff - 1e-12:
            self._recent.popleft()
        recent = np.sum([item[1] for item in self._recent], axis=0)
        recent_signed = float(np.dot(recent, self.axis))
        candidate = (1 if recent_signed >= self.direction_deadband_rad
                     else -1 if recent_signed <= -self.direction_deadband_rad else 0)

        self._segment_signed += signed
        self._segment_arc += arc
        self._segment_path_m += path_m
        event = None
        if self._direction == 0:
            if candidate:
                self._direction = candidate
        else:
            if signed * self._direction < 0:
                self._pending_signed += signed
                self._pending_arc += arc
                self._pending_path_m += path_m
            elif candidate == self._direction:
                self._pending_signed = self._pending_arc = self._pending_path_m = 0.0
            if (candidate == -self._direction
                    and abs(self._pending_signed) >= self.minimum_reversal_rotation_rad):
                completed_signed = self._segment_signed - self._pending_signed
                completed_arc = self._segment_arc - self._pending_arc
                completed_path = self._segment_path_m - self._pending_path_m
                event = {
                    "timestamp": timestamp,
                    "start_timestamp": self._segment_start_timestamp,
                    "direction": int(self._direction),
                    "signed_rotation_rad": float(completed_signed),
                    "so3_arc_rad": float(completed_arc),
                    "translation_path_m": float(completed_path),
                    "duration_s": float(timestamp - self._segment_start_timestamp),
                }
                self._reversal_count += 1
                self._direction = candidate
                self._segment_start_timestamp = timestamp
                self._segment_signed = self._pending_signed
                self._segment_arc = self._pending_arc
                self._segment_path_m = self._pending_path_m
                self._pending_signed = self._pending_arc = self._pending_path_m = 0.0

        self._previous = current
        self._previous_pose = pose.copy()
        self._previous_timestamp = timestamp
        return event

    def first_five(self):
        recent = (np.sum([item[1] for item in self._recent], axis=0)
                  if self._recent else np.zeros(3, dtype=np.float64))
        return np.r_[recent, self._segment_signed, self._segment_arc]


def _extract_segments(poses, timestamps, axis, segmenter):
    tracker = _SegmentTracker(axis=axis, **segmenter)
    events = []
    for pose, timestamp in zip(poses, timestamps):
        event = tracker.update(pose, timestamp)
        if event is not None:
            events.append(event)
    return events


def qualification_score(segment, calibration):
    if int(segment["direction"]) <= 0:
        return 0.0
    rotation = calibration["positive_rotation"]
    arc = calibration["positive_arc"]
    z_rotation = ((float(segment["signed_rotation_rad"]) - rotation["median"])
                  / rotation["scale"])
    z_arc = ((float(segment["so3_arc_rad"]) - arc["median"]) / arc["scale"])
    distance = 0.5 * (z_rotation * z_rotation + z_arc * z_arc)
    return float(np.clip(np.exp(-0.5 * distance), 0.0, 1.0))


def calibrate_qualified_cycle_memory(pose_sequences, timestamp_sequences):
    """Fit axis and qualification solely from train measured TCP trajectories."""
    if len(pose_sequences) != len(timestamp_sequences) or not pose_sequences:
        raise ValueError("train pose/timestamp sequences must be nonempty and aligned")
    axis, axis_report = calibrate_cycle_axis(pose_sequences)
    segmenter = {
        "smoothing_window_s": DEFAULT_SMOOTHING_WINDOW_S,
        "direction_deadband_rad": DEFAULT_DIRECTION_DEADBAND_RAD,
        "minimum_reversal_rotation_rad": DEFAULT_MIN_REVERSAL_ROTATION_RAD,
    }
    episode_events = []
    positives = []
    for poses, timestamps in zip(pose_sequences, timestamp_sequences):
        events = _extract_segments(poses, timestamps, axis, segmenter)
        episode_events.append(events)
        positives.extend(event for event in events if event["direction"] > 0)
    if len(positives) < 3:
        raise ValueError("insufficient positive train segments for qualification calibration")

    signed_all = np.asarray([e["signed_rotation_rad"] for e in positives])
    initial = float(np.median(signed_all))
    # Pure-proprio robust mode selection rejects small transition rotations.
    candidates = [e for e in positives
                  if e["signed_rotation_rad"] >= 0.60 * initial]
    if len(candidates) < 3:
        raise ValueError("insufficient canonical positive train segments")
    rotation_median, rotation_scale = _robust_location_scale(
        [e["signed_rotation_rad"] for e in candidates])
    arc_median, arc_scale = _robust_location_scale(
        [e["so3_arc_rad"] for e in candidates])
    provisional = {
        "positive_rotation": {"median": rotation_median, "scale": rotation_scale},
        "positive_arc": {"median": arc_median, "scale": arc_scale},
    }
    episode_sums = []
    for events in episode_events:
        episode_sums.append(sum(
            qualification_score(event, provisional)
            for event in events if event["direction"] > 0))
    reference_scale = float(np.median(episode_sums))
    if not np.isfinite(reference_scale) or reference_scale <= 0:
        raise ValueError("invalid train effective-stroke reference scale")

    path_median, path_scale = _robust_location_scale(
        [e["translation_path_m"] for e in candidates])
    duration_median, duration_scale = _robust_location_scale(
        [e["duration_s"] for e in candidates])
    calibration = {
        "version": QUALIFICATION_CALIBRATION_VERSION,
        "memory_version": QUALIFIED_CYCLE_MEMORY_VERSION,
        "method": "median_mode_then_robust_signed_rotation_and_so3_arc_score",
        "fit_split": "train",
        "episode_count": int(len(pose_sequences)),
        "positive_segment_count": int(len(positives)),
        "canonical_segment_count": int(len(candidates)),
        "cycle_axis": axis.astype(float).tolist(),
        "cycle_axis_calibration": axis_report,
        "segmenter": segmenter,
        "positive_rotation": {"median": rotation_median, "scale": rotation_scale},
        "positive_arc": {"median": arc_median, "scale": arc_scale},
        "positive_translation_path_m": {"median": path_median, "scale": path_scale},
        "positive_duration_s": {"median": duration_median, "scale": duration_scale},
        "reference_positive_rotation_rad": rotation_median,
        "reference_effective_stroke_scale": reference_scale,
        "episode_effective_stroke_sums": [float(x) for x in episode_sums],
        "privileged_labels_used": False,
        "validation_refit": False,
        "seed35_read": False,
    }
    _validate_calibration(calibration)
    return calibration


@dataclass
class QualifiedCycleMemory:
    calibration: dict
    _tracker: _SegmentTracker = field(init=False)
    _effective_stroke_sum: float = 0.0
    _events: list = field(default_factory=list)

    def __post_init__(self):
        axis = _validate_calibration(self.calibration)
        self._tracker = _SegmentTracker(
            axis=axis, **dict(self.calibration["segmenter"]))

    @property
    def reversal_count(self):
        return self._tracker._reversal_count

    @property
    def events(self):
        return tuple(self._events)

    @property
    def effective_stroke_sum(self):
        return self._effective_stroke_sum

    def reset(self, pose_xyzw, timestamp):
        self._tracker.reset(pose_xyzw, timestamp)
        self._effective_stroke_sum = 0.0
        self._events.clear()
        return self.snapshot()

    def update(self, pose_xyzw, timestamp):
        event = self._tracker.update(pose_xyzw, timestamp)
        if event is not None:
            score = qualification_score(event, self.calibration)
            event = dict(event, qualification_score=score)
            self._effective_stroke_sum += score
            event["effective_stroke_sum"] = self._effective_stroke_sum
            event["qualified_progress"] = self.qualified_progress
            self._events.append(event)
        return self.snapshot()

    @property
    def qualified_progress(self):
        return float(np.clip(
            self._effective_stroke_sum
            / float(self.calibration["reference_effective_stroke_scale"]),
            0.0, 1.0))

    @property
    def current_completion(self):
        """Qualified completion of the current causal positive stroke.

        This is an instantaneous state feature only.  Completed-segment
        qualification and cumulative progress do not depend on it.
        """
        if self._tracker._direction <= 0:
            return 0.0
        signed = max(float(self._tracker._segment_signed), 0.0)
        median = float(self.calibration["positive_rotation"]["median"])
        scale = float(self.calibration["positive_rotation"]["scale"])
        base = float(np.clip(signed / median, 0.0, 1.0))
        overshoot = max(signed - median, 0.0) / scale
        plausibility = float(np.exp(-0.5 * overshoot * overshoot))
        return float(np.clip(base * plausibility, 0.0, 1.0))

    def snapshot(self):
        output = np.r_[
            self._tracker.first_five(),
            self.qualified_progress,
            self.current_completion,
        ].astype(np.float32)
        if (output.shape != (QUALIFIED_CYCLE_MEMORY_DIM,)
                or not np.isfinite(output).all()):
            raise RuntimeError("qualified cycle memory produced invalid output")
        return output


def build_qualified_cycle_memory(poses_xyzw, timestamps, calibration):
    poses = np.asarray(poses_xyzw, dtype=np.float64)
    times = np.asarray(timestamps, dtype=np.float64)
    if poses.ndim != 2 or poses.shape[1] != 7:
        raise ValueError("poses_xyzw must have shape [N,7]")
    if times.shape != (len(poses),) or not len(poses):
        raise ValueError("timestamps must match a nonempty pose sequence")
    memory = QualifiedCycleMemory(calibration)
    rows = [memory.update(pose, timestamp)
            for pose, timestamp in zip(poses, times)]
    return times.copy(), np.stack(rows).astype(np.float32), memory


def causal_qualified_cycle_memory_at(timestamps, values, query_timestamp):
    times = np.asarray(timestamps, dtype=np.float64)
    values = np.asarray(values, dtype=np.float32)
    index = int(np.searchsorted(times, float(query_timestamp), side="right") - 1)
    if index < 0:
        raise IndexError("observation precedes qualified cycle memory")
    if values.shape != (len(times), QUALIFIED_CYCLE_MEMORY_DIM):
        raise ValueError("qualified cycle timeline must be [N,7]")
    return values[index].copy(), index
