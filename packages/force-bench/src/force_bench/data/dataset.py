"""Timestamp-aware learning windows over ContactBench demonstration episodes.

The dataset is intentionally model-agnostic.  NumPy arrays are returned by
default (PyTorch's default collator converts them to tensors); ``as_torch``
performs an explicit lazy conversion without making torch a core dependency.
"""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
from pathlib import Path

import imageio.v3 as iio
import numpy as np

from .episode import discover_episodes, load_episode
from .task_language import task_instruction
from .timebase import PolicyTimeConfig, causal_indices, policy_action_ticks, resample_joint_actions


@dataclass(frozen=True)
class WindowSpec:
    observation_horizon: int = 2
    action_horizon: int = 16
    camera_name: str | tuple[str, ...] | None = "fixed"
    rgb_alignment: str = "previous"
    include_tactile: bool = False
    include_privileged: bool = False
    rgb_channels_first: bool = True
    policy_time_config: PolicyTimeConfig | None = None
    # Appended for positional compatibility with existing WindowSpec callers.
    include_tactile_rgb: bool = False
    include_tactile_markers: bool = False

    def __post_init__(self):
        if self.observation_horizon < 1 or self.action_horizon < 1:
            raise ValueError("window horizons must be positive")
        if self.rgb_alignment != "previous":
            raise ValueError("only causal 'previous' RGB alignment is supported")
        if self.policy_time_config is not None and (
                self.observation_horizon != self.policy_time_config.observation_horizon or
                self.action_horizon != self.policy_time_config.action_horizon):
            raise ValueError("WindowSpec horizons must match policy_time_config")


def policy_observation_indices(metadata, *, include_privileged=False):
    """Indices visible to a policy, derived from field metadata.

    Privileged object poses are excluded unless the caller explicitly opts in.
    Old episodes without field metadata fail closed rather than guessing that
    every recorded scalar is deployable.
    """
    fields = metadata.get("observation_fields")
    if not isinstance(fields, list):
        raise ValueError("episode has no observation_fields; policy inputs cannot be inferred safely")
    indices, selected = [], []
    for field in fields:
        if field.get("privileged", False) and not include_privileged:
            continue
        start, stop = int(field["start"]), int(field["stop"])
        if start < 0 or stop <= start:
            raise ValueError("invalid observation field range")
        indices.extend(range(start, stop))
        selected.append(dict(field))
    return np.asarray(indices, dtype=np.int64), selected


def _episode_key(path, metadata, level):
    if level == "task":
        return str(metadata.get("task", "unknown"))
    if level == "seed":
        return str(metadata.get("seed", "unknown"))
    if level == "episode":
        return str(metadata.get("episode_id", Path(path).name))
    raise ValueError("split level must be task, episode, or seed")


def split_episode_paths(paths, *, level="episode", fractions=(0.8, 0.1, 0.1), seed=0):
    """Deterministically split whole groups; no task/episode/seed crosses splits."""
    names = ("train", "validation", "test")
    fractions = np.asarray(fractions, dtype=float)
    if fractions.shape != (3,) or np.any(fractions < 0) or not np.isclose(fractions.sum(), 1.0):
        raise ValueError("fractions must be three nonnegative values summing to one")
    boundaries = np.cumsum(fractions)
    result = {name: [] for name in names}
    cache = {}
    for path in map(Path, paths):
        metadata = load_episode(path).metadata
        key = _episode_key(path, metadata, level)
        if key not in cache:
            digest = hashlib.sha256(f"{int(seed)}:{level}:{key}".encode()).digest()
            value = int.from_bytes(digest[:8], "big") / 2**64
            cache[key] = names[min(int(np.searchsorted(boundaries, value, side="right")), 2)]
        result[cache[key]].append(path)
    return result


class EpisodeWindowDataset:
    """Map-style dataset anchored at a 60 Hz action/state index.

    For anchor ``k`` the history contains state indices
    ``k-H+1 .. k`` and future actions contain ``k .. k+A-1``.  Action ``i``
    is effective on ``[timestamps[i], timestamps[i+1]]``.  Each state time is
    paired with the newest RGB time not later than it; repeated RGB indices
    are expected when images are 12 Hz and control is 60 Hz.
    """

    def __init__(self, root_or_paths, spec=WindowSpec(), *, success_only=False, as_torch=False):
        self.spec, self.as_torch = spec, bool(as_torch)
        if isinstance(root_or_paths, (str, Path)):
            paths = discover_episodes(root_or_paths, success_only=success_only)
        else:
            paths = [Path(path) for path in root_or_paths]
        self.episodes, self.samples = [], []
        for path in paths:
            episode = load_episode(path)  # validates episode and RGB checksums/timestamps
            if episode["actions"].shape[1] != 9:
                raise ValueError(f"{path}: expected recorded 9D joint action")
            obs_indices, fields = policy_observation_indices(
                episode.metadata, include_privileged=spec.include_privileged)
            if len(obs_indices) == 0 or obs_indices.max() >= episode["observations"].shape[1]:
                raise ValueError(f"{path}: observation field metadata is inconsistent")
            item = {"episode": episode, "observation_indices": obs_indices,
                    "observation_fields": fields}
            names = (() if spec.camera_name is None else
                     ((spec.camera_name,) if isinstance(spec.camera_name, str) else tuple(spec.camera_name)))
            item["cameras"] = {name: self._camera_index(path, episode.metadata, name)
                               for name in names}
            item["tactile_rgb"] = (
                self._tactile_rgb_index(path, episode.metadata)
                if spec.include_tactile_rgb else None)
            marker_fields = (
                "tactile_marker_displacement_px", "tactile_marker_valid")
            if spec.include_tactile_markers:
                missing = [name for name in marker_fields
                           if name not in episode.arrays]
                if missing:
                    raise ValueError(
                        f"{path}: requested tactile markers are missing "
                        f"({', '.join(missing)})")
            episode_index = len(self.episodes)
            self.episodes.append(item)
            if spec.policy_time_config is None:
                first = spec.observation_horizon - 1
                last = len(episode["actions"]) - spec.action_horizon
            else:
                item["policy_ticks"] = policy_action_ticks(
                    episode["timestamps"], spec.policy_time_config)
                first = (spec.observation_horizon - 1
                         if spec.policy_time_config.sampling_protocol
                         == "causal_v1_strict" else 0)
                last = len(item["policy_ticks"]) - spec.action_horizon
            self.samples.extend((episode_index, anchor) for anchor in range(first, last + 1))

    @staticmethod
    def _camera_index(path, metadata, camera_name):
        rgb = metadata.get("rgb")
        if rgb is None or camera_name not in rgb.get("camera_names", []):
            return {"camera_dir": None, "rgb_timestamps": None}
        directory = Path(path) / "rgb" / camera_name
        calibration = json.loads((directory / "camera.json").read_text())
        return {
            "camera_dir": directory,
            "rgb_timestamps": np.load(
                directory / "timestamps.npy", allow_pickle=False),
            "calibration": calibration,
            "shape": (int(calibration["height"]),
                      int(calibration["width"]), 3),
        }

    @staticmethod
    def _tactile_rgb_index(path, metadata):
        from .tactile_rgb import PAD_ORDER

        description = metadata.get("tactile_rgb")
        if description is None:
            raise ValueError(f"{path}: requested tactile RGB is missing")
        shape = tuple(int(value)
                      for value in description.get("native_shape", ()))
        streams = {}
        for pad in PAD_ORDER:
            directory = Path(path) / "rgb" / "tactile" / pad
            if not directory.is_dir():
                raise ValueError(
                    f"{path}: requested tactile RGB stream {pad} is missing")
            streams[pad] = {
                "camera_dir": directory,
                "rgb_timestamps": np.load(
                    directory / "timestamps.npy", allow_pickle=False),
                "shape": shape,
            }
        return streams

    def _causal_images(self, stream, query_timestamps):
        """Load only causal frames; missing history is a true zero placeholder."""
        source_timestamps = stream["rgb_timestamps"]
        protocol = (self.spec.policy_time_config.sampling_protocol
                    if self.spec.policy_time_config is not None else None)
        indices = causal_indices(
            source_timestamps, query_timestamps,
            **({"protocol": protocol} if protocol is not None else {}))
        valid = indices >= 0
        frames = np.zeros(
            (len(query_timestamps), *stream["shape"]), dtype=np.uint8)
        for row, source_index in enumerate(indices):
            if source_index < 0:
                continue
            image = iio.imread(
                stream["camera_dir"] / "images"
                / f"{int(source_index):06d}.png")
            if image.dtype != np.uint8 or image.shape != stream["shape"]:
                raise ValueError(
                    f"image shape changed in {stream['camera_dir']}: "
                    f"{image.shape} {image.dtype}")
            frames[row] = image
        selected_timestamps = np.full(len(indices), np.nan, dtype=np.float64)
        selected_timestamps[valid] = source_timestamps[indices[valid]]
        ages = np.full(len(indices), np.nan, dtype=np.float64)
        ages[valid] = (
            np.asarray(query_timestamps, dtype=np.float64)[valid]
            - selected_timestamps[valid])
        if np.any(ages[valid] < -1.0e-12):
            raise RuntimeError("causal image alignment produced a future frame")
        if self.spec.rgb_channels_first:
            frames = frames.transpose(0, 3, 1, 2)
        return {
            "frames": frames,
            "valid": valid,
            "indices": indices.astype(np.int64),
            "timestamps": selected_timestamps,
            "ages": ages,
        }

    def __len__(self):
        return len(self.samples)

    def _convert(self, value):
        if not self.as_torch:
            return value
        try:
            import torch
        except ImportError as error:
            raise ImportError("as_torch=True requires PyTorch") from error
        if isinstance(value, np.ndarray):
            return torch.from_numpy(value)
        if isinstance(value, dict):
            return {key: self._convert(item) for key, item in value.items()}
        return value

    def __getitem__(self, index):
        episode_index, anchor = self.samples[index]
        item = self.episodes[episode_index]
        episode = item["episode"]
        h, a = self.spec.observation_horizon, self.spec.action_horizon
        if self.spec.policy_time_config is None:
            obs_indices = np.arange(anchor - h + 1, anchor + 1)
            act_indices = np.arange(anchor, anchor + a)
            state_t = episode["timestamps"][obs_indices]
            action_start = episode["timestamps"][act_indices]
            action_end = episode["timestamps"][act_indices + 1]
            actions = episode["actions"][act_indices].copy()
        else:
            ticks = item["policy_ticks"]
            if (self.spec.policy_time_config.sampling_protocol
                    == "causal_v1_strict"):
                state_t = ticks[anchor - h + 1:anchor + 1]
            else:
                history_ticks = np.maximum(
                    np.arange(anchor - h + 1, anchor + 1), 0)
                state_t = ticks[history_ticks]
            obs_indices = causal_indices(
                episode["timestamps"], state_t,
                protocol=self.spec.policy_time_config.sampling_protocol)
            action_start = ticks[anchor:anchor + a]
            action_end = action_start + self.spec.policy_time_config.policy_dt
            actions, act_indices = resample_joint_actions(
                episode["actions"], episode["timestamps"], action_start,
                protocol=self.spec.policy_time_config.sampling_protocol)
        sample = {
            "proprio": episode["observations"][obs_indices][:, item["observation_indices"]].copy(),
            "proprio_timestamps": state_t.copy(),
            "timestamp": state_t.copy(),
            "actions": actions,
            "action_start_timestamps": action_start.copy(),
            "action_end_timestamps": action_end.copy(),
            "episode_id": episode.metadata["episode_id"],
            "task": episode.metadata.get("task"),
            "seed": episode.metadata.get("seed"),
            "anchor_index": np.int64(anchor),
        }
        camera_samples = {}
        for camera_name, camera_item in item["cameras"].items():
            if camera_item["camera_dir"] is None:
                continue
            aligned = self._causal_images(camera_item, state_t)
            calibration = dict(camera_item["calibration"])
            calibration["policy_layout"] = (
                "CHW" if self.spec.rgb_channels_first else "HWC")
            camera_samples[camera_name] = dict(
                rgb=aligned["frames"],
                rgb_valid=aligned["valid"],
                camera_name=camera_name,
                calibration=calibration,
                rgb_indices=aligned["indices"],
                rgb_timestamp=aligned["timestamps"],
                rgb_age_s=aligned["ages"])
        if len(camera_samples) == 1:
            sample.update(next(iter(camera_samples.values())))
            sample["rgb_timestamps"] = sample["rgb_timestamp"]
        elif camera_samples:
            sample["cameras"] = camera_samples
            for key in ("rgb", "rgb_valid", "rgb_timestamp", "rgb_age_s",
                        "rgb_indices", "calibration"):
                sample[key] = {
                    name: values[key]
                    for name, values in camera_samples.items()}

        if self.spec.include_tactile:
            if "tactile" in episode.arrays:
                sample["tactile"] = episode["tactile"][obs_indices].copy()
                sample["tactile_valid"] = (
                    episode["tactile_valid"][obs_indices].copy())
                sample["tactile_timestamp"] = (
                    episode["timestamps"][obs_indices].copy())

        if item["tactile_rgb"] is not None:
            tactile_rgb = {}
            tactile_rgb_valid = {}
            tactile_rgb_timestamp = {}
            tactile_rgb_age_s = {}
            tactile_rgb_indices = {}
            for pad, stream in item["tactile_rgb"].items():
                aligned = self._causal_images(stream, state_t)
                tactile_rgb[pad] = aligned["frames"]
                tactile_rgb_valid[pad] = aligned["valid"]
                tactile_rgb_timestamp[pad] = aligned["timestamps"]
                tactile_rgb_age_s[pad] = aligned["ages"]
                tactile_rgb_indices[pad] = aligned["indices"]
            sample.update(
                tactile_rgb=tactile_rgb,
                tactile_rgb_valid=tactile_rgb_valid,
                tactile_rgb_timestamp=tactile_rgb_timestamp,
                tactile_rgb_age_s=tactile_rgb_age_s,
                tactile_rgb_indices=tactile_rgb_indices)

        if self.spec.include_tactile_markers:
            marker_timestamps = episode["timestamps"][1:]
            marker_indices = causal_indices(
                marker_timestamps, state_t,
                **({"protocol": self.spec.policy_time_config.sampling_protocol}
                   if self.spec.policy_time_config is not None else {}))
            marker_valid_history = marker_indices >= 0
            marker_shape = episode["tactile_marker_displacement_px"].shape[1:]
            marker_rows = np.zeros(
                (h, *marker_shape),
                dtype=episode["tactile_marker_displacement_px"].dtype)
            marker_valid = np.zeros((h, 2), dtype=bool)
            marker_timestamp = np.full(h, np.nan, dtype=np.float64)
            for row, source_index in enumerate(marker_indices):
                if source_index < 0:
                    continue
                marker_rows[row] = episode[
                    "tactile_marker_displacement_px"][source_index]
                marker_valid[row] = episode[
                    "tactile_marker_valid"][source_index].astype(bool)
                marker_timestamp[row] = marker_timestamps[source_index]
            if np.any(marker_timestamp[marker_valid_history]
                      > state_t[marker_valid_history] + 1.0e-12):
                raise RuntimeError(
                    "causal marker alignment produced a future observation")
            sample.update(
                tactile_marker_displacement_px=marker_rows,
                tactile_marker_valid=marker_valid,
                tactile_marker_timestamp=marker_timestamp,
                tactile_marker_indices=marker_indices.astype(np.int64))

        language = episode.metadata.get("language_instruction")
        sample["language_instruction"] = str(
            language if language is not None else task_instruction(episode.metadata.get("task")))
        return self._convert(sample)

    @property
    def schema(self):
        h, a = self.spec.observation_horizon, self.spec.action_horizon
        layout = ([h, 3, "H", "W"] if self.spec.rgb_channels_first
                  else [h, "H", "W", 3])
        return {
            "proprio": {
                "shape": [h, "D_policy"], "dtype": "float32",
                "units": ("per observation_fields; normally q[rad,m] + "
                          "qd[rad/s,m/s]"),
                "time": "causal simulator-state time"},
            "rgb": {
                "shape": layout, "dtype": "uint8", "optional": True,
                "alignment": "latest image timestamp <= query timestamp",
                "valid_mask": "rgb_valid; false history is zero, index -1",
                "time": "rgb_timestamp; age=query-rgb timestamp"},
            "actions": {
                "shape": [a, 9], "dtype": "float32",
                "units": "joint position targets: 7 rad + 2 m",
                "time": ("action[i] is held on [start,end); "
                         "policy_time_config resamples by timestamps")},
            "tactile": {
                "shape": [h, 2, "Ht", "Wt"], "dtype": "float32",
                "units": "Pa",
                "semantics": "GelSight pressure raster, not tactile RGB",
                "alignment": "simulator state timestamp",
                "valid_mask": "tactile_valid per left/right pad",
                "optional": True},
            "tactile_rgb": {
                "shape": layout, "dtype": "uint8", "units": "RGB uint8",
                "semantics": "dict ordered as gel_left, gel_right",
                "alignment": "latest pad image timestamp <= query timestamp",
                "valid_mask": (
                    "tactile_rgb_valid per pad; false history is zero, "
                    "index -1"),
                "time": "per-pad timestamp and age; spatial size is per stream",
                "optional": True},
            "tactile_marker_displacement_px": {
                "shape": [h, 2, "M", 2], "dtype": "float32",
                "units": "px",
                "alignment": (
                    "post-physics marker row i occurs at timestamps[i+1]; "
                    "latest timestamp <= query"),
                "valid_mask": (
                    "tactile_marker_valid per left/right pad; missing "
                    "history is zero with index -1"),
                "optional": True},
            "language_instruction": {
                "shape": [], "dtype": "string", "optional": True},
        }
