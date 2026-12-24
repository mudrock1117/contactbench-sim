"""R3-B1 causal qualified negative reset/recovery memory."""
from __future__ import annotations

from dataclasses import dataclass, field
import numpy as np

from .qualified_cycle_memory import (
    QualifiedCycleMemory,
    _extract_segments,
    _robust_location_scale,
    _validate_calibration,
)

QUALIFIED_CYCLE_RECOVERY_MEMORY_VERSION = "qualified_cycle_recovery_memory_v1"
NEGATIVE_RESET_CALIBRATION_VERSION = "train_robust_negative_segments_v1"
RECOVERY_MEMORY_DIM = 8


def validate_negative_reset_calibration(calibration):
    if not isinstance(calibration, dict):
        raise ValueError("negative reset calibration must be a mapping")
    required = {
        "version", "memory_version", "fit_split", "privileged_labels_used",
        "validation_refit", "seed35_read", "negative_rotation_magnitude",
        "negative_arc", "episode_count", "negative_segment_count",
        "canonical_segment_count",
    }
    missing = required - set(calibration)
    if missing:
        raise ValueError(f"negative reset calibration missing {sorted(missing)}")
    expected = {
        "version": NEGATIVE_RESET_CALIBRATION_VERSION,
        "memory_version": QUALIFIED_CYCLE_RECOVERY_MEMORY_VERSION,
        "fit_split": "train",
        "privileged_labels_used": False,
        "validation_refit": False,
        "seed35_read": False,
    }
    mismatched = {key: {"expected": value, "actual": calibration.get(key)}
                  for key, value in expected.items()
                  if calibration.get(key) != value}
    if mismatched:
        raise ValueError(f"negative reset calibration mismatch: {mismatched}")
    for name in ("negative_rotation_magnitude", "negative_arc"):
        stats = calibration[name]
        if not isinstance(stats, dict):
            raise ValueError(f"{name} must be a mapping")
        median = float(stats.get("median", np.nan))
        scale = float(stats.get("scale", np.nan))
        if not np.isfinite(median) or median <= 0:
            raise ValueError(f"{name}.median must be finite and positive")
        if not np.isfinite(scale) or scale <= 0:
            raise ValueError(f"{name}.scale must be finite and positive")
    return calibration


def calibrate_negative_reset_memory(
        pose_sequences, timestamp_sequences, positive_calibration):
    """Fit canonical negative resets from train measured TCP only."""
    _validate_calibration(positive_calibration)
    if len(pose_sequences) != len(timestamp_sequences) or not pose_sequences:
        raise ValueError("train pose/timestamp sequences must be aligned")
    axis = np.asarray(positive_calibration["cycle_axis"], np.float64)
    segmenter = dict(positive_calibration["segmenter"])
    episode_events = []
    negative = []
    for poses, timestamps in zip(pose_sequences, timestamp_sequences):
        events = _extract_segments(poses, timestamps, axis, segmenter)
        episode_events.append(events)
        negative.extend(event for event in events if event["direction"] < 0)
    if len(negative) < 3:
        raise ValueError("insufficient negative train segments for reset calibration")
    magnitudes = np.asarray(
        [-float(event["signed_rotation_rad"]) for event in negative],
        np.float64)
    initial = float(np.median(magnitudes))
    canonical = [event for event, magnitude in zip(negative, magnitudes)
                 if magnitude >= 0.60 * initial]
    if len(canonical) < 3:
        raise ValueError("insufficient canonical negative reset segments")
    rotation_median, rotation_scale = _robust_location_scale(
        [-event["signed_rotation_rad"] for event in canonical])
    arc_median, arc_scale = _robust_location_scale(
        [event["so3_arc_rad"] for event in canonical])
    duration_median, duration_scale = _robust_location_scale(
        [event["duration_s"] for event in canonical])
    path_median, path_scale = _robust_location_scale(
        [event["translation_path_m"] for event in canonical])
    return {
        "version": NEGATIVE_RESET_CALIBRATION_VERSION,
        "memory_version": QUALIFIED_CYCLE_RECOVERY_MEMORY_VERSION,
        "method": "median_mode_then_robust_negative_rotation_and_arc",
        "fit_split": "train",
        "episode_count": int(len(pose_sequences)),
        "negative_segment_count": int(len(negative)),
        "canonical_segment_count": int(len(canonical)),
        "negative_rotation_magnitude": {
            "median": rotation_median, "scale": rotation_scale},
        "negative_arc": {"median": arc_median, "scale": arc_scale},
        "negative_duration_s_report_only": {
            "median": duration_median, "scale": duration_scale},
        "negative_translation_path_m_report_only": {
            "median": path_median, "scale": path_scale},
        "per_episode_negative_segments": [
            [dict(event) for event in events if event["direction"] < 0]
            for events in episode_events],
        "privileged_labels_used": False,
        "validation_refit": False,
        "seed35_read": False,
    }


def _qualified_completion(magnitude, median, scale):
    magnitude = max(float(magnitude), 0.0)
    median = float(median)
    scale = float(scale)
    base = float(np.clip(magnitude / median, 0.0, 1.0))
    overshoot = max(magnitude - median, 0.0) / scale
    plausibility = float(np.exp(-0.5 * overshoot * overshoot))
    return float(np.clip(base * plausibility, 0.0, 1.0))


@dataclass
class QualifiedCycleRecoveryMemory:
    """A3 v2 state unchanged, plus causal qualified negative completion."""

    positive_calibration: dict
    negative_calibration: dict
    _base: QualifiedCycleMemory = field(init=False)

    def __post_init__(self):
        _validate_calibration(self.positive_calibration)
        validate_negative_reset_calibration(self.negative_calibration)
        self._base = QualifiedCycleMemory(self.positive_calibration)

    @property
    def events(self):
        return self._base.events

    @property
    def reversal_count(self):
        return self._base.reversal_count

    @property
    def effective_stroke_sum(self):
        return self._base.effective_stroke_sum

    @property
    def qualified_progress(self):
        return self._base.qualified_progress

    @property
    def current_positive_completion(self):
        return self._base.current_completion

    @property
    def current_reset_completion(self):
        tracker = self._base._tracker
        if tracker._direction >= 0:
            return 0.0
        stats = self.negative_calibration["negative_rotation_magnitude"]
        return _qualified_completion(
            max(-float(tracker._segment_signed), 0.0),
            stats["median"], stats["scale"])

    def reset(self, pose_xyzw, timestamp):
        base = self._base.reset(pose_xyzw, timestamp)
        return np.r_[base, np.float32(0.0)].astype(np.float32)

    def update(self, pose_xyzw, timestamp):
        self._base.update(pose_xyzw, timestamp)
        return self.snapshot()

    def snapshot(self):
        base = self._base.snapshot()
        output = np.r_[base, self.current_reset_completion].astype(np.float32)
        if output.shape != (RECOVERY_MEMORY_DIM,) or not np.isfinite(output).all():
            raise RuntimeError("qualified recovery memory produced invalid memory")
        return output


def build_qualified_cycle_recovery_memory(
        poses_xyzw, timestamps, positive_calibration, negative_calibration):
    poses = np.asarray(poses_xyzw, np.float64)
    times = np.asarray(timestamps, np.float64)
    if poses.ndim != 2 or poses.shape[1] != 7:
        raise ValueError("poses_xyzw must have shape [N,7]")
    if times.shape != (len(poses),) or not len(poses):
        raise ValueError("timestamps must match a nonempty pose sequence")
    memory = QualifiedCycleRecoveryMemory(
        positive_calibration, negative_calibration)
    rows = [memory.update(pose, timestamp)
            for pose, timestamp in zip(poses, times)]
    return times.copy(), np.stack(rows).astype(np.float32), memory


def causal_recovery_memory_at(timestamps, values, query_timestamp):
    times = np.asarray(timestamps, np.float64)
    values = np.asarray(values, np.float32)
    if values.shape != (len(times), RECOVERY_MEMORY_DIM):
        raise ValueError("recovery timeline must be [N,8]")
    index = int(np.searchsorted(times, float(query_timestamp), side="right") - 1)
    if index < 0:
        raise IndexError("observation precedes recovery memory")
    return values[index].copy(), index
