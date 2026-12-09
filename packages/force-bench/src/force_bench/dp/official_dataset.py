"""ContactBench adapter for pinned official Diffusion Policy."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from force_bench.data.dataset import EpisodeWindowDataset, WindowSpec
from force_bench.data.episode import discover_episodes
from force_bench.data.timebase import (
    CAUSAL_PROTOCOL as CAUSAL_PROTOCOL,
    CAUSAL_PROTOCOL_LEGACY, PolicyTimeConfig, causal_indices)
from force_bench.dp.official import activate_upstream
from force_bench.dp.official_contract import (
    RELATIVE_ACTION_REPRESENTATION,
    RELATIVE_OBSERVATION_REPRESENTATION,
    encode_eef_action, encode_eef_observation_history,
    official_action_query_times, validate_eef_episode_arrays)

activate_upstream()
from diffusion_policy.dataset.base_dataset import BaseImageDataset
from diffusion_policy.model.common.normalizer import (
    LinearNormalizer, SingleFieldLinearNormalizer)


_SPLITS = ("train", "validation", "test")


def _pose_matrix(xyzw):
    xyzw = np.asarray(xyzw, dtype=np.float64)
    p = xyzw[:3]
    x, y, z, w = xyzw[3:]
    n = x*x + y*y + z*z + w*w
    if n < 1e-12:
        raise ValueError("zero quaternion in recorded TCP pose")
    s = 2.0 / n
    R = np.array([
        [1-s*(y*y+z*z), s*(x*y-z*w), s*(x*z+y*w)],
        [s*(x*y+z*w), 1-s*(x*x+z*z), s*(y*z-x*w)],
        [s*(x*z-y*w), s*(y*z+x*w), 1-s*(x*x+y*y)]])
    T = np.eye(4)
    T[:3, :3], T[:3, 3] = R, p
    return T


def _metadata(path):
    try:
        return json.loads((Path(path) / "metadata.json").read_text())
    except (OSError, json.JSONDecodeError) as error:
        raise ValueError(f"invalid episode metadata at {path}") from error


def _legacy_episode_split(paths, val_ratio, seed):
    """Deterministic whole-episode split; a lone episode remains training-only."""
    ratio = float(val_ratio)
    if not 0.0 <= ratio < 1.0:
        raise ValueError("val_ratio must be in [0,1)")
    paths = list(map(Path, paths))
    if ratio == 0.0 or len(paths) < 2:
        return {"train": paths, "validation": [], "test": []}
    ranked = sorted(paths, key=lambda path: hashlib.sha256(
        f"{int(seed)}:{_metadata(path).get('episode_id', path.name)}".encode()).digest())
    n_val = min(len(paths)-1, max(1, int(round(len(paths)*ratio))))
    validation = set(ranked[:n_val])
    return {
        "train": [path for path in paths if path not in validation],
        "validation": [path for path in paths if path in validation],
        "test": [],
    }


def resolve_episode_splits(data_path, split_manifest=None, *, val_ratio=0.0,
                           seed=0, success_only=True):
    """Resolve and validate disjoint episode splits before any windows are made.

    Manifest schema is JSON with a task string and train/validation/test lists.
    Every entry must contain relative path, episode_id and seed.  A manifest is
    authoritative: missing/empty splits stay empty and never fall back.
    """
    root = Path(data_path).resolve()
    if split_manifest is None:
        paths = discover_episodes(root, success_only=bool(success_only))
        if not paths:
            raise ValueError(f"no episodes under {data_path}")
        return _legacy_episode_split(paths, val_ratio, seed)

    manifest_path = Path(split_manifest)
    try:
        manifest = json.loads(manifest_path.read_text())
    except (OSError, json.JSONDecodeError) as error:
        raise ValueError(f"invalid split manifest {manifest_path}") from error
    if manifest.get("version") != 1 or not isinstance(manifest.get("task"), str):
        raise ValueError("split manifest requires version=1 and a task string")
    declared = manifest.get("splits")
    if not isinstance(declared, dict):
        raise ValueError("split manifest requires a splits object")

    result = {name: [] for name in _SPLITS}
    seen_ids, seen_paths = {}, {}
    for name in _SPLITS:
        entries = declared.get(name, [])
        if not isinstance(entries, list):
            raise ValueError(f"manifest split {name} must be a list")
        for entry in entries:
            if not isinstance(entry, dict) or not {"path", "episode_id", "seed"} <= set(entry):
                raise ValueError(
                    f"manifest {name} entries require path, episode_id and seed")
            candidate = (root / str(entry["path"])).resolve()
            try:
                candidate.relative_to(root)
            except ValueError as error:
                raise ValueError(f"manifest path escapes data root: {entry['path']}") from error
            if not candidate.is_dir() or not (candidate / "episode.npz").is_file():
                raise ValueError(f"manifest episode path is incomplete: {candidate}")
            metadata = _metadata(candidate)
            episode_id = str(entry["episode_id"])
            if str(metadata.get("episode_id")) != episode_id:
                raise ValueError(f"{candidate}: manifest episode_id does not match metadata")
            if metadata.get("seed") != entry["seed"]:
                raise ValueError(f"{candidate}: manifest seed does not match metadata")
            if metadata.get("task") != manifest["task"]:
                raise ValueError(f"{candidate}: task does not match manifest task")
            if metadata.get("outcome", {}).get("success") is not True:
                raise ValueError(f"{candidate}: manifest contains a failed or unvalidated episode")
            key = str(candidate)
            if episode_id in seen_ids:
                raise ValueError(
                    f"duplicate episode_id {episode_id} in {seen_ids[episode_id]} and {name}")
            if key in seen_paths:
                raise ValueError(f"episode path appears in {seen_paths[key]} and {name}")
            seen_ids[episode_id], seen_paths[key] = name, name
            result[name].append(candidate)
    return result


def instantiate_evaluation_dataset(dataset_config, split):
    """Instantiate an evaluation split without mutating checkpoint train config.

    A single-episode filter is part of the training identity.  It remains
    active for train/in-sample evaluation, but must never be searched inside
    validation or test.  Episode selection within those declared splits is a
    separate evaluator concern.
    """
    from hydra.utils import instantiate

    split="validation" if split=="val" else str(split)
    if split not in _SPLITS:
        raise ValueError(f"split must be one of {_SPLITS}")
    overrides={"split":split}
    if split!="train":
        overrides["episode_id"]=None
    return instantiate(dataset_config,**overrides)


class ContactBenchOfficialDPDataset(BaseImageDataset):
    """Official DP tensors with episode-disjoint splits and explicit 10D EEF semantics.

    Agent history remains current-anchor-relative. Action labels are selected
    by action_representation and are never inferred from numeric ranges.
    """

    REQUIRED = (
        "action_anchor_tcp_pose_world_xyzw",
        "action_tcp_target_world_xyzw",
        "action_gripper_width_m",
        "action_anchor_gripper_width_m",
    )

    def __init__(self, data_path, policy_hz=12, observation_horizon=2,
                 horizon=16, camera="wrist", success_only=True, seed=0,
                 val_ratio=0.0, split_manifest=None, split="train",
                 episode_id=None,
                 sampling_protocol=CAUSAL_PROTOCOL_LEGACY,
                 action_representation=RELATIVE_ACTION_REPRESENTATION,
                 observation_representation=RELATIVE_OBSERVATION_REPRESENTATION,
                 include_tactile=False, tactile_size=16):
        super().__init__()
        split = "validation" if split == "val" else str(split)
        if split not in _SPLITS:
            raise ValueError(f"split must be one of {_SPLITS}")
        self.seed, self.val_ratio, self.split = int(seed), float(val_ratio), split
        self.data_path = str(data_path)
        self.split_manifest = None if split_manifest is None else str(split_manifest)
        self.camera = str(camera)
        self.action_representation = str(action_representation)
        self.observation_representation = str(observation_representation)
        self.include_tactile = bool(include_tactile)
        self.tactile_size = int(tactile_size)
        if self.include_tactile and self.tactile_size != 16:
            raise ValueError("official tactile pressure requires a 16x16 grid")
        # Validate before reading episodes; protocol selection is never inferred
        # from action value ranges.
        encode_eef_action(
            self.action_representation,anchor_world=np.eye(4),
            target_world=np.eye(4),gripper_width_m=0.0)
        encode_eef_observation_history(
            self.observation_representation,
            np.stack((np.eye(4),np.eye(4))),np.zeros(2),np.eye(4))
        self.episode_id_filter = None if episode_id is None else str(episode_id)
        self.timing = PolicyTimeConfig(
            60, float(policy_hz), int(observation_horizon), int(horizon),
            sampling_protocol=str(sampling_protocol))
        self.horizon = int(horizon)
        self._init_kwargs = dict(
            data_path=data_path, policy_hz=policy_hz,
            observation_horizon=observation_horizon, horizon=horizon,
            camera=camera, success_only=success_only, seed=seed,
            val_ratio=val_ratio, split_manifest=split_manifest,
            episode_id=episode_id, sampling_protocol=sampling_protocol,
            action_representation=action_representation,
            observation_representation=observation_representation,
            include_tactile=include_tactile, tactile_size=tactile_size)
        splits = resolve_episode_splits(
            data_path, split_manifest, val_ratio=val_ratio, seed=seed,
            success_only=success_only)
        selected = list(splits[split])
        if self.episode_id_filter is not None:
            selected = [path for path in selected
                        if str(_metadata(path).get("episode_id"))
                        == self.episode_id_filter]
            if len(selected) != 1:
                raise ValueError(
                    f"episode_id {self.episode_id_filter!r} matched "
                    f"{len(selected)} episodes in declared {split} split")
        self.episode_paths = tuple(selected)
        identity_rows = []
        for path in self.episode_paths:
            metadata = _metadata(path)
            identity_rows.append({
                "episode_id": str(metadata.get("episode_id")),
                "seed": metadata.get("seed"),
                "task": metadata.get("task"),
                "arrays_sha256": metadata.get("arrays_sha256")})
        self.dataset_identity = hashlib.sha256(
            json.dumps(identity_rows, sort_keys=True,
                       separators=(",", ":")).encode()).hexdigest()
        spec = WindowSpec(
            observation_horizon=int(observation_horizon),
            action_horizon=int(horizon), camera_name=self.camera,
            include_privileged=False, include_tactile=self.include_tactile,
            policy_time_config=self.timing)
        self.base = EpisodeWindowDataset(self.episode_paths, spec)
        self.episodes = {}
        for item in self.base.episodes:
            ep = item["episode"]
            try:
                validate_eef_episode_arrays(ep.arrays, len(ep["actions"]))
            except ValueError as error:
                raise ValueError(
                    f"{ep.path}: {error}; measured state deltas are not substituted") from error
            self.episodes[str(ep.metadata["episode_id"])] = ep

    def __len__(self):
        return len(self.base)

    def _numeric_sample(self, index):
        episode_index, anchor_index = self.base.samples[index]
        base_episode = self.base.episodes[episode_index]
        ep = base_episode["episode"]
        ticks = base_episode["policy_ticks"]
        h = self.timing.observation_horizon
        history_ticks = np.maximum(
            np.arange(anchor_index-h+1, anchor_index+1), 0)
        state_t = ticks[history_ticks]
        current = float(state_t[-1])
        query = official_action_query_times(
            current, policy_hz=self.timing.policy_hz, horizon=self.horizon,
            n_obs_steps=h)
        if not np.isclose(query[h-1], current):
            raise RuntimeError("official action index is not anchored at current observation")
        idx = causal_indices(
            ep["timestamps"][:-1], query,
            protocol=self.timing.sampling_protocol)
        current_idx = int(causal_indices(
            ep["timestamps"][:-1], [current],
            protocol=self.timing.sampling_protocol)[0])
        # Official horizon index 0 is historical for obs_horizon=2. At the
        # initial decision no earlier command exists, so repeat action 0. The
        # official executable slice remains indices 1:9.
        history_slots = np.arange(self.horizon) < h - 1
        idx = idx.copy()
        idx[history_slots & (idx < 0)] = current_idx
        if np.any(idx < 0) or np.any(idx >= len(ep["actions"])):
            raise IndexError("official action horizon crosses episode boundary")
        anchor = _pose_matrix(
            ep["action_anchor_tcp_pose_world_xyzw"][current_idx])
        actions = np.stack([
            encode_eef_action(
                self.action_representation,anchor_world=anchor,
                target_world=_pose_matrix(
                    ep["action_tcp_target_world_xyzw"][i]),
                gripper_width_m=ep["action_gripper_width_m"][i])
            for i in idx])
        hidx = causal_indices(
            ep["timestamps"][:-1], state_t,
            protocol=self.timing.sampling_protocol)
        hposes = np.stack([
            _pose_matrix(ep["action_anchor_tcp_pose_world_xyzw"][i])
            for i in hidx])
        widths = np.asarray(ep["action_anchor_gripper_width_m"])[hidx]
        agent = encode_eef_observation_history(
            self.observation_representation,hposes,widths,anchor)
        return {
            "agent_pos": agent.astype(np.float32),
            "action": actions.astype(np.float32),
            "timestamp": state_t.copy(),
            "state_source_indices": hidx.copy(),
            "action_query_timestamp": query,
            "action_source_indices": idx.copy(),
            "episode_id": str(ep.metadata["episode_id"]),
            "episode_path": str(ep.path),
            "sampling_protocol": self.timing.sampling_protocol,
            "action_representation": self.action_representation,
            "observation_representation": self.observation_representation,
        }

    def __getitem__(self, index):
        numeric = self._numeric_sample(index)
        sample = self.base[index]
        if str(sample["episode_id"]) != numeric["episode_id"]:
            raise RuntimeError("numeric and RGB paths selected different episodes")
        if not np.allclose(sample["timestamp"], numeric["timestamp"]):
            raise RuntimeError("numeric and RGB observation timestamps diverged")
        image = np.asarray(sample["rgb"], dtype=np.float32) / 255.0
        obs = {
            "wrist_rgb": torch.from_numpy(image),
            "agent_pos": torch.from_numpy(numeric["agent_pos"]),
        }
        if self.include_tactile:
            if "tactile" not in sample or "tactile_valid" not in sample:
                raise ValueError(
                    f"{numeric['episode_path']}: tactile pressure was requested "
                    "but the episode has no aligned tactile arrays")
            pressure = np.asarray(sample["tactile"], dtype=np.float32)
            valid_raw = np.asarray(sample["tactile_valid"])
            expected_pressure = (
                self.timing.observation_horizon, 2,
                self.tactile_size, self.tactile_size)
            expected_valid = (self.timing.observation_horizon, 2)
            if pressure.shape != expected_pressure:
                raise ValueError(
                    f"tactile pressure {pressure.shape} != {expected_pressure}")
            if valid_raw.shape != expected_valid:
                raise ValueError(
                    f"tactile_valid {valid_raw.shape} != {expected_valid}")
            if not np.isfinite(pressure).all() or np.any(pressure < 0):
                raise ValueError("tactile pressure must be finite and nonnegative")
            if valid_raw.dtype == np.bool_:
                valid = valid_raw.astype(np.float32)
            else:
                valid = np.asarray(valid_raw, dtype=np.float32)
                if (not np.isfinite(valid).all()
                        or not np.all((valid == 0.0) | (valid == 1.0))):
                    raise ValueError("tactile_valid must contain only 0 or 1")
            pressure = pressure.copy()
            pressure[valid == 0.0] = 0.0
            obs["tactile"] = torch.from_numpy(pressure)
            obs["tactile_valid"] = torch.from_numpy(valid)
        return {"obs": obs, "action": torch.from_numpy(numeric["action"])}

    def get_validation_dataset(self):
        kwargs = dict(self._init_kwargs)
        kwargs["episode_id"] = None
        return type(self)(**kwargs, split="validation")

    def get_normalizer(self, mode="limits", **kwargs):
        if self.split != "train":
            raise ValueError("normalization statistics may only be fitted on the train split")
        if not len(self):
            raise ValueError("cannot fit a normalizer on an empty train split")
        numeric = [self._numeric_sample(i) for i in range(len(self))]
        normalizer = LinearNormalizer()
        normalizer.fit({
            "action": np.concatenate([row["action"] for row in numeric]),
            "agent_pos": np.concatenate([row["agent_pos"] for row in numeric]),
        }, last_n_dims=1, mode=mode, **kwargs)
        normalizer["wrist_rgb"] = SingleFieldLinearNormalizer.create_identity()
        if self.include_tactile:
            # Raw pressure remains Pa. log1p(P/scale) is applied exactly once
            # inside the tactile encoder, shared by training and inference.
            normalizer["tactile"] = SingleFieldLinearNormalizer.create_identity()
            normalizer["tactile_valid"] = SingleFieldLinearNormalizer.create_identity()
        return normalizer

    def get_all_actions(self):
        if not len(self):
            return torch.empty((0, 10), dtype=torch.float32)
        return torch.from_numpy(np.concatenate([
            self._numeric_sample(i)["action"] for i in range(len(self))]))
