"""ContactBench windows and OpenPI transforms for pi0.5."""
from __future__ import annotations

import dataclasses
from pathlib import Path
import numpy as np

from force_bench.data.dataset import EpisodeWindowDataset, WindowSpec
from force_bench.data.episode import discover_episodes
from force_bench.data.timebase import PolicyTimeConfig
from force_bench.dp.official_contract import validate_eef_episode_arrays
from force_bench.dp.official_dataset import _pose_matrix, resolve_episode_splits
from force_bench.robot.eef_action import encode_relative_eef, relative_eef_history
from .official import activate_openpi
from .action_protocol import sample_action_window
from .progress_memory import (
    STATE_CONTRACT_LEGACY, STATE_CONTRACT_PROGRESS24,
    STATE_CONTRACT_CYCLE30, STATE_CONTRACT_QUALIFIED31,
    STATE_CONTRACT_RECOVERY32, STATE_CONTRACT_PERSISTENCE32,
    build_measured_path_memory,
    causal_memory_at, state_dim_for_contract,
)
from .cycle_memory import (
    build_cycle_memory, causal_cycle_memory_at,
)
from .qualified_cycle_memory import (
    build_qualified_cycle_memory, causal_qualified_cycle_memory_at,
)
from .qualified_cycle_recovery_memory import (
    build_qualified_cycle_recovery_memory, causal_recovery_memory_at,
)
from .directional_persistence_memory import (
    build_directional_persistence_memory, causal_directional_persistence_at,
)
from .temporal_history import causal_history_at

CARD_PROMPT = "pick up the thin object on the table"
ALLEN_KEY_PROMPT = "tighten the screw with the Allen key."
PROMPT = CARD_PROMPT
TASK_SPECS = {
    "retrieve_card_from_deck": dict(prompt=CARD_PROMPT, policy_hz=24),
    "tighten_screw_with_allen_key_from_table": dict(prompt=ALLEN_KEY_PROMPT, policy_hz=24),
}
ACTION_REPRESENTATION = "fixed_chunk_anchor_relative_eef_xyz_rot6d_absolute_gripper_width_m"
ACTION_DIM = 10
MODEL_ACTION_DIM = 32
ACTION_HORIZON = 32
POLICY_HZ = 24
PHYSICS_HZ = 60


class ContactBenchPi05Dataset:
    """One causal wrist observation and 32 fixed-anchor 10D EEF targets."""

    def __init__(self, data_path, *, success_only=True, prompt=None, task="retrieve_card_from_deck", policy_hz=None, split_manifest=None, split="train", state_contract=STATE_CONTRACT_LEGACY, cycle_axis=None, qualified_cycle_calibration=None, negative_reset_calibration=None, temporal_history=False):
        state_contract = str(state_contract)
        state_dim_for_contract(state_contract)
        temporal_history = bool(temporal_history)
        if temporal_history and state_contract != STATE_CONTRACT_QUALIFIED31:
            raise ValueError("R4-A1 history requires the unchanged R3-A3 31D state contract")
        memory_contract = state_contract in (
            STATE_CONTRACT_PROGRESS24, STATE_CONTRACT_CYCLE30,
            STATE_CONTRACT_QUALIFIED31, STATE_CONTRACT_RECOVERY32,
            STATE_CONTRACT_PERSISTENCE32)
        if memory_contract and split == "test":
            raise ValueError("Seed35/test split is sealed for R3-A1")
        if memory_contract and task != "tighten_screw_with_allen_key_from_table":
            raise ValueError("R3-A1 measured path memory is Allen Key only")
        if state_contract == STATE_CONTRACT_CYCLE30:
            if cycle_axis is None:
                raise ValueError("R3-A2 state contract requires an explicit train-fitted cycle axis")
            cycle_axis = np.asarray(cycle_axis, dtype=np.float64)
            if cycle_axis.shape != (3,) or not np.isfinite(cycle_axis).all():
                raise ValueError("cycle_axis must be finite shape [3]")
        if state_contract in (STATE_CONTRACT_QUALIFIED31, STATE_CONTRACT_RECOVERY32,
            STATE_CONTRACT_PERSISTENCE32) and qualified_cycle_calibration is None:
            raise ValueError("R3-A3 state contract requires train-fitted qualification calibration")
        if state_contract == STATE_CONTRACT_RECOVERY32 and negative_reset_calibration is None:
            raise ValueError("R3-B1 state contract requires train-fitted negative reset calibration")
        if task not in TASK_SPECS:
            raise ValueError(f"unsupported pi0.5 task {task!r}")
        spec = TASK_SPECS[task]
        policy_hz = int(spec["policy_hz"] if policy_hz is None else policy_hz)
        if task == "tighten_screw_with_allen_key_from_table" and policy_hz not in (12,24):
            raise ValueError("Allen Key pi0.5 policy_hz must be 24 (official) or 12 (legacy)")
        if task == "retrieve_card_from_deck" and policy_hz != 24:
            raise ValueError("Card pi0.5 remains fixed at 24 Hz")
        timing = PolicyTimeConfig(
            physics_hz=PHYSICS_HZ, policy_hz=policy_hz,
            observation_horizon=1, action_horizon=ACTION_HORIZON)
        episode_paths = (
            resolve_episode_splits(
                data_path, split_manifest, val_ratio=0.0, seed=0,
                success_only=success_only)[split]
            if split_manifest else discover_episodes(
                data_path, success_only=success_only))
        if memory_contract:
            for episode_path in episode_paths:
                parts = {part.lower() for part in Path(episode_path).parts}
                if parts & {"seed35", "seed_35"}:
                    raise ValueError("Seed35 is sealed and cannot be used by R3-A1")
        self.base = EpisodeWindowDataset(
            episode_paths,
            WindowSpec(
                observation_horizon=1, action_horizon=ACTION_HORIZON,
                camera_name="wrist", include_privileged=False,
                policy_time_config=timing))
        if not len(self.base):
            raise ValueError(f"no pi0.5 windows under {data_path}")
        self.timing = timing
        self.prompt = str(spec["prompt"] if prompt is None else prompt)
        self.task = task
        self.policy_hz = policy_hz
        self.split = split
        self.state_contract = state_contract
        self.state_dim = state_dim_for_contract(state_contract)
        self.episodes = {}
        self._progress_memory = {}
        self._cycle_memory = {}
        self._qualified_cycle_memory = {}
        self._recovery_memory = {}
        self._directional_persistence_memory = {}
        self.cycle_axis = None if cycle_axis is None else cycle_axis.copy()
        self.qualified_cycle_calibration = qualified_cycle_calibration
        self.negative_reset_calibration = negative_reset_calibration
        self.temporal_history = temporal_history
        for item in self.base.episodes:
            ep = item["episode"]
            if (memory_contract
                    and int(ep.metadata.get("seed", -1)) == 35):
                raise ValueError("Seed35 is sealed and cannot be used by R3-A1")
            validate_eef_episode_arrays(ep.arrays, len(ep["actions"]))
            episode_id = str(ep.metadata["episode_id"])
            self.episodes[episode_id] = ep
            if memory_contract:
                count = len(ep["actions"])
                memory_times, memory_values = build_measured_path_memory(
                    ep["action_anchor_tcp_pose_world_xyzw"][:count],
                    ep["action_anchor_gripper_width_m"][:count],
                    ep["timestamps"][:count])
                self._progress_memory[episode_id] = (memory_times, memory_values)
                if self.state_contract == STATE_CONTRACT_CYCLE30:
                    cycle_times, cycle_values, _ = build_cycle_memory(
                        ep["action_anchor_tcp_pose_world_xyzw"][:count],
                        ep["timestamps"][:count], self.cycle_axis)
                    self._cycle_memory[episode_id] = (
                        cycle_times, cycle_values)
                elif self.state_contract == STATE_CONTRACT_QUALIFIED31:
                    qualified_times, qualified_values, _ = build_qualified_cycle_memory(
                        ep["action_anchor_tcp_pose_world_xyzw"][:count],
                        ep["timestamps"][:count], self.qualified_cycle_calibration)
                    self._qualified_cycle_memory[episode_id] = (
                        qualified_times, qualified_values)
                elif self.state_contract == STATE_CONTRACT_RECOVERY32:
                    recovery_times, recovery_values, _ = build_qualified_cycle_recovery_memory(
                        ep["action_anchor_tcp_pose_world_xyzw"][:count],
                        ep["timestamps"][:count], self.qualified_cycle_calibration,
                        self.negative_reset_calibration)
                    self._recovery_memory[episode_id] = (
                        recovery_times, recovery_values)
                elif self.state_contract == STATE_CONTRACT_PERSISTENCE32:
                    persistence_times, persistence_values, _ = build_directional_persistence_memory(
                        ep["action_anchor_tcp_pose_world_xyzw"][:count],
                        ep["timestamps"][:count], self.qualified_cycle_calibration)
                    self._directional_persistence_memory[episode_id] = (
                        persistence_times, persistence_values)

    def __len__(self):
        return len(self.base)

    def action_window_metadata(self, index):
        """Sampling metadata for diagnostics; never enters model observations."""
        sample = self.base[index]
        ep = self.episodes[str(sample["episode_id"])]
        anchor_s = float(np.asarray(sample["timestamp"])[-1])
        window = sample_action_window(
            np.asarray(ep["timestamps"][:-1], dtype=np.float64), anchor_s,
            policy_hz=self.policy_hz, horizon=ACTION_HORIZON,
            protocol=self.timing.sampling_protocol)
        return sample, ep, window

    def __getitem__(self, index):
        sample, ep, window = self.action_window_metadata(index)
        anchor_s = window.anchor_timestamp
        indices = window.source_indices
        anchor_index = window.anchor_index
        anchor = _pose_matrix(
            ep["action_anchor_tcp_pose_world_xyzw"][anchor_index])
        actions = np.stack([
            encode_relative_eef(
                anchor,
                _pose_matrix(ep["action_tcp_target_world_xyzw"][i]),
                ep["action_gripper_width_m"][i])
            for i in indices]).astype(np.float32)
        anchor_width = float(ep["action_anchor_gripper_width_m"][anchor_index])
        state10 = relative_eef_history(
            anchor[None], np.asarray([anchor_width]), anchor)[0].astype(np.float32)
        if self.state_contract in (
                STATE_CONTRACT_PROGRESS24, STATE_CONTRACT_CYCLE30,
                STATE_CONTRACT_QUALIFIED31, STATE_CONTRACT_RECOVERY32,
            STATE_CONTRACT_PERSISTENCE32):
            memory, memory_index = causal_memory_at(
                *self._progress_memory[str(sample["episode_id"])], anchor_s)
            parts = [state10, memory]
            if self.state_contract == STATE_CONTRACT_CYCLE30:
                cycle, cycle_index = causal_cycle_memory_at(
                    *self._cycle_memory[str(sample["episode_id"])], anchor_s)
                parts.append(cycle)
            elif self.state_contract == STATE_CONTRACT_QUALIFIED31:
                cycle, cycle_index = causal_qualified_cycle_memory_at(
                    *self._qualified_cycle_memory[str(sample["episode_id"])], anchor_s)
                parts.append(cycle)
            elif self.state_contract == STATE_CONTRACT_RECOVERY32:
                recovery, cycle_index = causal_recovery_memory_at(
                    *self._recovery_memory[str(sample["episode_id"])], anchor_s)
                parts.append(recovery)
            elif self.state_contract == STATE_CONTRACT_PERSISTENCE32:
                persistence, cycle_index = causal_directional_persistence_at(
                    *self._directional_persistence_memory[str(sample["episode_id"])],
                    anchor_s)
                parts.append(persistence)
            else:
                cycle_index = None
            state = np.concatenate(parts).astype(np.float32)
        else:
            memory_index = None
            cycle_index = None
            state = state10
        if state.shape != (self.state_dim,):
            raise RuntimeError(f"state contract produced invalid shape {state.shape}")
        history = None
        if self.temporal_history:
            count = len(ep["actions"])
            history, _ = causal_history_at(
                ep["action_anchor_tcp_pose_world_xyzw"][:count],
                ep["action_anchor_gripper_width_m"][:count],
                ep["timestamps"][:count], anchor_s,
                policy_hz=self.policy_hz,
                sampling_protocol=self.timing.sampling_protocol)
        rgb = np.asarray(sample["rgb"], dtype=np.uint8)
        if rgb.shape != (1, 3, 240, 320):
            raise ValueError(f"expected causal wrist RGB [1,3,240,320], got {rgb.shape}")
        image = rgb[0].transpose(1, 2, 0).copy()
        rgb_timestamp = float(np.asarray(sample["rgb_timestamp"])[-1])
        if rgb_timestamp > anchor_s + 1e-12:
            raise ValueError("future wrist image selected for pi0.5")
        result = {
            "wrist_rgb": image,
            "state": state,
            "actions": actions,
            "prompt": self.prompt,
            "timestamp": np.float64(anchor_s),
            "rgb_timestamp": np.float64(rgb_timestamp),
            "rgb_age_s": np.float64(anchor_s - rgb_timestamp),
            "policy_hz": np.float32(self.policy_hz),
            "task": self.task,
            "action_representation": ACTION_REPRESENTATION,
            "state_contract": self.state_contract,
            "state_dim": np.int32(self.state_dim),
            "progress_memory_source_index": (
                np.int64(-1) if memory_index is None else np.int64(memory_index)),
            "cycle_memory_source_index": (
                np.int64(-1) if cycle_index is None else np.int64(cycle_index)),
            "rgb_hz": np.float32(24.0),
        }
        if history is not None:
            result["history"] = history
        return result


activate_openpi()
from openpi import transforms
from openpi.models import model as openpi_model


@dataclasses.dataclass(frozen=True)
class ContactBenchInputs(transforms.DataTransformFn):
    """Map wrist-only ContactBench samples to the official three-camera schema."""

    model_type: openpi_model.ModelType

    def __call__(self, data):
        image = np.asarray(data["wrist_rgb"], dtype=np.uint8)
        if image.shape != (240, 320, 3):
            raise ValueError(f"wrist_rgb must be HWC uint8 [240,320,3], got {image.shape}")
        blank = np.zeros_like(image)
        state = np.asarray(data["state"], dtype=np.float32)
        if (state.ndim != 1 or state.shape[0] not in (10, 24, 30, 31, 32)
                or not np.isfinite(state).all()):
            raise ValueError(
                f"state must be finite shape [10], [24], [30], [31], or [32], got {state.shape}")
        result = {
            "state": state,
            "image": {
                "base_0_rgb": blank,
                "left_wrist_0_rgb": image,
                "right_wrist_0_rgb": blank.copy(),
            },
            "image_mask": {
                "base_0_rgb": np.False_,
                "left_wrist_0_rgb": np.True_,
                "right_wrist_0_rgb": np.False_,
            },
            "prompt": data.get("prompt", PROMPT),
        }
        if "history" in data:
            result["history"] = np.asarray(data["history"], dtype=np.float32)
        if "actions" in data:
            actions = np.asarray(data["actions"], dtype=np.float32)
            if actions.shape[-2:] != (ACTION_HORIZON, ACTION_DIM):
                raise ValueError(f"actions must end in [32,10], got {actions.shape}")
            result["actions"] = actions
        return result


@dataclasses.dataclass(frozen=True)
class ContactBenchOutputs(transforms.DataTransformFn):
    """Remove official 32D padding without altering the 10D action semantics."""

    def __call__(self, data):
        actions = np.asarray(data["actions"])
        if actions.shape[-1] != MODEL_ACTION_DIM:
            raise ValueError(f"OpenPI output must have {MODEL_ACTION_DIM} dimensions")
        result = dict(data)
        result["actions"] = actions[..., :ACTION_DIM].copy()
        return result
