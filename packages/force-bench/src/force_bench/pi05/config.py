"""Official OpenPI pi0.5 ContactBench train configurations."""
from __future__ import annotations

import dataclasses
import json
from pathlib import Path
import numpy as np

from .dataset import (
    ContactBenchInputs, ContactBenchOutputs, ContactBenchPi05Dataset,
    PROMPT, TASK_SPECS, ACTION_REPRESENTATION, ACTION_HORIZON, MODEL_ACTION_DIM)
from .progress_memory import (
    PROGRESS_MEMORY_VERSION, STATE_CONTRACT_LEGACY,
    STATE_CONTRACT_PROGRESS24, STATE_CONTRACT_CYCLE30,
    STATE_CONTRACT_QUALIFIED31, STATE_CONTRACT_RECOVERY32,
    STATE_CONTRACT_PERSISTENCE32, state_dim_for_contract,
)
from .cycle_memory import (
    CYCLE_MEMORY_VERSION, CYCLE_AXIS_CALIBRATION,
    DEFAULT_SMOOTHING_WINDOW_S, DEFAULT_DIRECTION_DEADBAND_RAD,
    DEFAULT_MIN_REVERSAL_ROTATION_RAD,
)
from .qualified_cycle_memory import (
    QUALIFIED_CYCLE_MEMORY_VERSION, QUALIFICATION_CALIBRATION_VERSION,
    _validate_calibration,
)
from .qualified_cycle_recovery_memory import (
    QUALIFIED_CYCLE_RECOVERY_MEMORY_VERSION,
    NEGATIVE_RESET_CALIBRATION_VERSION,
    validate_negative_reset_calibration,
)
from .directional_persistence_memory import (
    DIRECTIONAL_PERSISTENCE_MEMORY_VERSION,
)
from .official import activate_openpi
from .temporal_history import (
    TEMPORAL_HISTORY_VERSION, TEMPORAL_HISTORY_LENGTH,
    TEMPORAL_HISTORY_DIM, TEMPORAL_HISTORY_HZ, TEMPORAL_HISTORY_SIGNALS,
    TEMPORAL_ENCODER_VERSION,
)

DEFAULT_MODEL_ROOT = Path("/home/zdh/contactbench_models/pi05")
DEFAULT_DATA = Path("outputs/datasets/card_multimodal_a4")
ASSET_ID = "contactbench_card"
ALLEN_KEY_ASSET_ID = "contactbench_allen_key_24hz"
ALLEN_KEY_ASSET_ID_12HZ = "contactbench_allen_key"
R3A1_PROGRESS24_ASSET_ID = "contactbench_allen_key_r3a1_progress24_24hz"
R3A2_CYCLE30_ASSET_ID = "contactbench_allen_key_r3a2_cycle30_24hz"
R3A3_QUALIFIED31_ASSET_ID = "contactbench_allen_key_r3a3_qualified_cycle31_24hz"
R3B1_RECOVERY32_ASSET_ID = "contactbench_allen_key_r3b1_qualified_cycle_recovery32_24hz"
R3C1_PERSISTENCE32_ASSET_ID = "contactbench_allen_key_r3c1_qualified_cycle_persistence32_24hz"
R4A1_HISTORY48_ASSET_ID = "contactbench_allen_key_r4a1_history48_24hz"
PROFILE_CHOICES = ("smoke", "smoke_no_ema", "smoke_lora", "paper", "paper_lora")
SMOKE_PROFILES = frozenset(("smoke", "smoke_no_ema", "smoke_lora"))
LORA_PROFILES = frozenset(("smoke_lora", "paper_lora"))


activate_openpi()
from .temporal_model import (
    TemporalPi05Config,
    PrepareTemporalHistoryInput,
    install_temporal_data_loader_transport,
)
from .temporal_weight_loader import R4A1WarmStartWeightLoader
from openpi import transforms
from openpi.models import pi0_config
from openpi.shared import normalize
from openpi.training import config as openpi_config
from openpi.training import optimizer
from openpi.training import weight_loaders


@dataclasses.dataclass(frozen=True)
class StrictPi05TokenizePrompt(transforms.DataTransformFn):
    """Fail before pinned OpenPI can silently truncate a state prompt."""

    wrapped: transforms.TokenizePrompt
    max_token_len: int

    def __call__(self, data):
        prompt = data.get("prompt")
        state = data.get("state")
        if prompt is None or state is None:
            return self.wrapped(data)
        if not isinstance(prompt, str):
            prompt = prompt.item()
        cleaned = prompt.strip().replace("_", " ").replace("\n", " ")
        discretized = np.digitize(
            np.asarray(state), bins=np.linspace(-1, 1, 256 + 1)[:-1]) - 1
        full_prompt = (
            f"Task: {cleaned}, State: "
            + " ".join(map(str, discretized))
            + ";\nAction: "
        )
        tokenizer = self.wrapped.tokenizer
        tokens = tokenizer._tokenizer.encode(full_prompt, add_bos=True)
        if len(tokens) > int(self.max_token_len):
            raise ValueError(
                f"pi0.5 prompt requires {len(tokens)} tokens, exceeding "
                f"max_token_len={self.max_token_len}; refusing truncation")
        return self.wrapped(data)


def _strict_model_transforms(model_config, prompt):
    group = openpi_config.ModelTransformFactory(
        default_prompt=prompt)(model_config)
    inputs = tuple(
        StrictPi05TokenizePrompt(item, model_config.max_token_len)
        if isinstance(item, transforms.TokenizePrompt) and item.discrete_state_input
        else item
        for item in group.inputs
    )
    if isinstance(model_config, TemporalPi05Config):
        inputs = tuple(
            PrepareTemporalHistoryInput(model_config.action_dim)
            if isinstance(item, transforms.PadStatesAndActions) else item
            for item in inputs)
    return dataclasses.replace(group, inputs=inputs)




def _asset_id(task, policy_hz, state_contract, temporal_history=False):
    if not task.startswith("tighten_screw"):
        return ASSET_ID
    if temporal_history:
        if policy_hz != 24 or state_contract != STATE_CONTRACT_QUALIFIED31:
            raise ValueError("R4-A1 history requires 24 Hz and unchanged R3-A3 31D state")
        return R4A1_HISTORY48_ASSET_ID
    if state_contract == STATE_CONTRACT_PERSISTENCE32:
        if policy_hz != 24:
            raise ValueError("R3-C1 persistence state contract requires 24 Hz")
        return R3C1_PERSISTENCE32_ASSET_ID
    if state_contract == STATE_CONTRACT_RECOVERY32:
        if policy_hz != 24:
            raise ValueError("R3-B1 recovery state contract requires 24 Hz")
        return R3B1_RECOVERY32_ASSET_ID
    if state_contract == STATE_CONTRACT_QUALIFIED31:
        if policy_hz != 24:
            raise ValueError("R3-A3 qualified cycle state contract requires 24 Hz")
        return R3A3_QUALIFIED31_ASSET_ID
    if state_contract == STATE_CONTRACT_CYCLE30:
        if policy_hz != 24:
            raise ValueError("R3-A2 cycle state contract requires 24 Hz")
        return R3A2_CYCLE30_ASSET_ID
    if state_contract == STATE_CONTRACT_PROGRESS24:
        return R3A1_PROGRESS24_ASSET_ID
    return ALLEN_KEY_ASSET_ID if policy_hz == 24 else ALLEN_KEY_ASSET_ID_12HZ


def _load_cycle_axis(assets_dir, asset_id, state_contract):
    if state_contract != STATE_CONTRACT_CYCLE30:
        return None
    path = Path(assets_dir) / asset_id / "contactbench_protocol.json"
    if not path.is_file():
        raise FileNotFoundError(
            f"R3-A2 cycle-axis protocol is required before training/inference: {path}")
    protocol = json.loads(path.read_text(encoding="utf-8"))
    expected = {
        "asset_id": asset_id,
        "state_contract": STATE_CONTRACT_CYCLE30,
        "state_dim": 30,
        "cycle_memory_version": CYCLE_MEMORY_VERSION,
        "cycle_axis_calibration": CYCLE_AXIS_CALIBRATION,
        "cycle_axis_fit_split": "train",
        "cycle_axis_privileged_labels_used": False,
    }
    mismatched = {
        key: {"expected": value, "actual": protocol.get(key)}
        for key, value in expected.items()
        if protocol.get(key) != value
    }
    if mismatched:
        raise ValueError(f"R3-A2 cycle-axis protocol mismatch: {mismatched}")
    axis = np.asarray(protocol.get("cycle_axis"), dtype=np.float64)
    if axis.shape != (3,) or not np.isfinite(axis).all():
        raise ValueError("R3-A2 protocol cycle_axis must be finite shape [3]")
    norm = float(np.linalg.norm(axis))
    if abs(norm - 1.0) > 1e-6:
        raise ValueError(f"R3-A2 protocol cycle_axis must be unit length, got {norm}")
    return tuple(float(value) for value in axis)


def _load_qualified_calibration(assets_dir, asset_id, state_contract):
    if state_contract not in (STATE_CONTRACT_QUALIFIED31, STATE_CONTRACT_RECOVERY32,
                              STATE_CONTRACT_PERSISTENCE32):
        return None
    path = Path(assets_dir) / asset_id / "contactbench_protocol.json"
    if not path.is_file():
        raise FileNotFoundError(
            f"R3-A3 qualification protocol is required: {path}")
    protocol = json.loads(path.read_text(encoding="utf-8"))
    expected = {
        "asset_id": asset_id,
        "state_contract": state_contract,
        "state_dim": state_dim_for_contract(state_contract),
        "qualified_cycle_memory_version": QUALIFIED_CYCLE_MEMORY_VERSION,
        "qualification_calibration_version": QUALIFICATION_CALIBRATION_VERSION,
        "fit_split": "train",
        "privileged_labels_used": False,
        "validation_refit": False,
        "seed35_read": False,
    }
    if state_contract == STATE_CONTRACT_PERSISTENCE32:
        expected["directional_persistence_memory_version"] = (
            DIRECTIONAL_PERSISTENCE_MEMORY_VERSION)
    mismatched = {key: {"expected": value, "actual": protocol.get(key)}
                  for key, value in expected.items()
                  if protocol.get(key) != value}
    if mismatched:
        raise ValueError(f"R3-A3 qualification protocol mismatch: {mismatched}")
    calibration = protocol.get("qualification_calibration")
    _validate_calibration(calibration)
    return calibration


def _load_negative_reset_calibration(assets_dir, asset_id, state_contract):
    if state_contract != STATE_CONTRACT_RECOVERY32:
        return None
    path = Path(assets_dir) / asset_id / "contactbench_protocol.json"
    protocol = json.loads(path.read_text(encoding="utf-8"))
    expected = {
        "qualified_cycle_recovery_memory_version":
            QUALIFIED_CYCLE_RECOVERY_MEMORY_VERSION,
        "negative_reset_calibration_version":
            NEGATIVE_RESET_CALIBRATION_VERSION,
    }
    mismatched = {key: {"expected": value, "actual": protocol.get(key)}
                  for key, value in expected.items()
                  if protocol.get(key) != value}
    if mismatched:
        raise ValueError(f"R3-B1 protocol mismatch: {mismatched}")
    calibration = protocol.get("negative_reset_calibration")
    validate_negative_reset_calibration(calibration)
    return calibration

@dataclasses.dataclass(frozen=True)
class ContactBenchDataFactory:
    data_path: str
    assets_dir: str
    prompt: str = PROMPT
    task: str = "retrieve_card_from_deck"
    asset_id: str = ASSET_ID
    split_manifest: str | None = None
    policy_hz: int = 24
    state_contract: str = STATE_CONTRACT_LEGACY
    cycle_axis: tuple[float, float, float] | None = None
    qualified_cycle_calibration: dict | None = None
    negative_reset_calibration: dict | None = None
    temporal_history: bool = False

    def create(self, assets_dirs, model_config):
        stats = None
        path = Path(self.assets_dir) / self.asset_id
        try:
            stats = normalize.load(path)
        except FileNotFoundError:
            pass
        return openpi_config.DataConfig(
            repo_id=f"contactbench/{self.task}",
            asset_id=self.asset_id,
            norm_stats=stats,
            data_transforms=transforms.Group(
                inputs=[ContactBenchInputs(model_config.model_type)],
                outputs=[ContactBenchOutputs()]),
            model_transforms=_strict_model_transforms(
                model_config, self.prompt),
            use_quantile_norm=True,
            action_sequence_keys=("actions",),
            prompt_from_task=False)


def make_config(profile, *, exp_name, data_path=DEFAULT_DATA,
                model_root=DEFAULT_MODEL_ROOT, resume=False, overwrite=False,
                task="retrieve_card_from_deck", split_manifest=None,
                policy_hz=None, batch_size=None, num_train_steps=None,
                num_workers=None, save_interval=None, log_interval=None,
                state_contract=STATE_CONTRACT_LEGACY,
                warm_start_checkpoint=None, temporal_history=False):
    state_contract = str(state_contract)
    state_dim = state_dim_for_contract(state_contract)
    temporal_history = bool(temporal_history)
    if temporal_history and (state_contract != STATE_CONTRACT_QUALIFIED31 or task != "tighten_screw_with_allen_key_from_table"):
        raise ValueError("R4-A1 requires Allen Key R3-A3 31D state")
    if state_contract in (STATE_CONTRACT_PROGRESS24, STATE_CONTRACT_CYCLE30,
                          STATE_CONTRACT_QUALIFIED31,
                          STATE_CONTRACT_RECOVERY32,
                          STATE_CONTRACT_PERSISTENCE32) and task != "tighten_screw_with_allen_key_from_table":
        raise ValueError("R3-A1 progress state contract is Allen Key only")
    if warm_start_checkpoint is not None and resume:
        raise ValueError("warm start is a new experiment and cannot use --resume")
    if profile not in PROFILE_CHOICES:
        raise ValueError(f"profile must be one of {PROFILE_CHOICES}")
    if task not in TASK_SPECS:
        raise ValueError(f"unsupported pi0.5 task {task!r}")
    task_spec = TASK_SPECS[task]
    policy_hz = int(task_spec["policy_hz"] if policy_hz is None else policy_hz)
    if task.startswith("tighten_screw") and policy_hz not in (12,24):
        raise ValueError("Allen Key pi0.5 policy_hz must be 24 or legacy 12")
    if task == "retrieve_card_from_deck" and policy_hz != 24:
        raise ValueError("Card pi0.5 remains fixed at 24 Hz")
    root = Path(model_root)
    smoke_like = profile in SMOKE_PROFILES
    lora = profile in LORA_PROFILES
    no_ema = profile in ("smoke_no_ema", "smoke_lora", "paper_lora")

    defaults = {
        "batch_size": 1 if smoke_like else (4 if profile == "paper_lora" else 64),
        "num_train_steps": 10 if smoke_like else (40_000 if profile == "paper_lora" else 20_000),
        "num_workers": 0 if smoke_like else 4,
        "save_interval": 10 if smoke_like else 1_000,
        "log_interval": 1 if smoke_like else 100,
    }
    overrides = {
        "batch_size": batch_size,
        "num_train_steps": num_train_steps,
        "num_workers": num_workers,
        "save_interval": save_interval,
        "log_interval": log_interval,
    }
    for key, value in overrides.items():
        if value is not None:
            invalid = (isinstance(value, bool) or int(value) != value
                       or int(value) < (0 if key == "num_workers" else 1))
            if invalid:
                requirement = "a nonnegative integer" if key == "num_workers" else "a positive integer"
                raise ValueError(f"{key} must be {requirement}")
            defaults[key] = int(value)
    total_steps = defaults["num_train_steps"]
    if total_steps < 2:
        raise ValueError("num_train_steps must be at least 2")
    warmup_steps = (
        1 if smoke_like
        else min(500, total_steps - 1)
    )
    if not 0 <= warmup_steps < total_steps:
        raise ValueError("warmup_steps must be smaller than num_train_steps")

    asset_id = _asset_id(task, policy_hz, state_contract, temporal_history)
    assets_dir = root / "assets"
    cycle_axis = _load_cycle_axis(assets_dir, asset_id, state_contract)
    qualified_cycle_calibration = _load_qualified_calibration(
        assets_dir, asset_id, state_contract)
    negative_reset_calibration = _load_negative_reset_calibration(
        assets_dir, asset_id, state_contract)

    model_config_cls = TemporalPi05Config if temporal_history else pi0_config.Pi0Config
    model_config = model_config_cls(
        pi05=True, action_dim=MODEL_ACTION_DIM,
        action_horizon=ACTION_HORIZON,
        paligemma_variant="gemma_2b_lora" if lora else "gemma_2b",
        action_expert_variant="gemma_300m_lora" if lora else "gemma_300m")
    return openpi_config.TrainConfig(
        name=f"contactbench_pi05_{profile}",
        project_name="contactbench-pi05",
        exp_name=str(exp_name),
        model=model_config,
        weight_loader=(R4A1WarmStartWeightLoader(
            str(Path(warm_start_checkpoint) / "params"))
            if temporal_history and warm_start_checkpoint is not None
            else weight_loaders.CheckpointWeightLoader(
                str(Path(warm_start_checkpoint) / "params") if warm_start_checkpoint is not None
                else str(root / "pretrained" / "pi05_base" / "params"))),
        data=ContactBenchDataFactory(
            data_path=str(data_path), assets_dir=str(root / "assets"),
            prompt=task_spec["prompt"], task=task,
            asset_id=asset_id,
            split_manifest=(None if split_manifest is None else str(split_manifest)),
            policy_hz=policy_hz, state_contract=state_contract,
            cycle_axis=cycle_axis,
            qualified_cycle_calibration=qualified_cycle_calibration,
            negative_reset_calibration=negative_reset_calibration,
            temporal_history=temporal_history),
        assets_base_dir=str(root / "assets"),
        checkpoint_base_dir=str(root / "checkpoints"),
        seed=0,
        batch_size=defaults["batch_size"],
        num_workers=defaults["num_workers"],
        num_train_steps=defaults["num_train_steps"],
        log_interval=defaults["log_interval"],
        save_interval=defaults["save_interval"],
        keep_period=None if smoke_like else 5_000,
        overwrite=bool(overwrite),
        resume=bool(resume),
        wandb_enabled=False if profile == "paper_lora" else not smoke_like,
        lr_schedule=optimizer.CosineDecaySchedule(
            warmup_steps=warmup_steps,
            peak_lr=5e-5,
            decay_steps=defaults["num_train_steps"],
            decay_lr=5e-6),
        optimizer=optimizer.AdamW(clip_gradient_norm=1.0),
        freeze_filter=model_config.get_freeze_filter(),
        ema_decay=None if no_ema else 0.999,
        fsdp_devices=1,
        policy_metadata={
            "task": task,
            "prompt": task_spec["prompt"],
            "policy_hz": policy_hz,
            "physics_hz": 60,
            "prediction_horizon": ACTION_HORIZON,
            "observation_horizon": 1,
            "sampling_protocol": "causal_v2_tolerant",
            "action_semantics": ACTION_REPRESENTATION,
            "action_representation": ACTION_REPRESENTATION,
            "camera": "wrist",
            "camera_mask": {"base_0_rgb": False, "left_wrist_0_rgb": True, "right_wrist_0_rgb": False},
            "training_split": "train",
            "split_manifest": split_manifest,
            "dataset_identity": f"{task}:{Path(data_path)}",
            "split_manifest_identity": None if split_manifest is None else str(split_manifest),
            "openpi_commit": "15a9616a00943ada6c20a0f158e3adb39df2ccac",
            "physical_action_dim": 10,
            "model_action_dim": 32,
            "state_dim": state_dim,
            "state_contract": state_contract,
            "temporal_history_enabled": temporal_history,
            "temporal_history_version": TEMPORAL_HISTORY_VERSION if temporal_history else None,
            "temporal_encoder_version": TEMPORAL_ENCODER_VERSION if temporal_history else None,
            "temporal_history_length": TEMPORAL_HISTORY_LENGTH if temporal_history else None,
            "temporal_history_dim": TEMPORAL_HISTORY_DIM if temporal_history else None,
            "temporal_history_hz": TEMPORAL_HISTORY_HZ if temporal_history else None,
            "temporal_history_signals": list(TEMPORAL_HISTORY_SIGNALS) if temporal_history else None,
            "temporal_history_fit_split": "train" if temporal_history else None,
            "temporal_history_seed35_read": False if temporal_history else None,
            "progress_memory_version": (
                PROGRESS_MEMORY_VERSION
                if state_contract in (
                    STATE_CONTRACT_PROGRESS24, STATE_CONTRACT_CYCLE30,
                    STATE_CONTRACT_QUALIFIED31, STATE_CONTRACT_RECOVERY32,
                              STATE_CONTRACT_PERSISTENCE32)
                else None),
            "progress_memory_hz": (
                60 if state_contract in (
                    STATE_CONTRACT_PROGRESS24, STATE_CONTRACT_CYCLE30,
                    STATE_CONTRACT_QUALIFIED31, STATE_CONTRACT_RECOVERY32,
                              STATE_CONTRACT_PERSISTENCE32)
                else None),
            "cycle_memory_version": (
                CYCLE_MEMORY_VERSION
                if state_contract == STATE_CONTRACT_CYCLE30 else None),
            "cycle_axis": (
                qualified_cycle_calibration["cycle_axis"]
                if state_contract in (
                    STATE_CONTRACT_RECOVERY32, STATE_CONTRACT_PERSISTENCE32)
                else None if cycle_axis is None else list(cycle_axis)),
            "cycle_axis_calibration": (
                CYCLE_AXIS_CALIBRATION
                if state_contract == STATE_CONTRACT_CYCLE30 else None),
            "cycle_axis_fit_split": (
                "train" if state_contract == STATE_CONTRACT_CYCLE30 else None),
            "cycle_axis_privileged_labels_used": (
                False if state_contract == STATE_CONTRACT_CYCLE30 else None),
            "cycle_smoothing_window_s": (
                DEFAULT_SMOOTHING_WINDOW_S
                if state_contract == STATE_CONTRACT_CYCLE30 else None),
            "cycle_direction_deadband_rad": (
                DEFAULT_DIRECTION_DEADBAND_RAD
                if state_contract == STATE_CONTRACT_CYCLE30 else None),
            "cycle_minimum_reversal_rotation_rad": (
                DEFAULT_MIN_REVERSAL_ROTATION_RAD
                if state_contract == STATE_CONTRACT_CYCLE30 else None),
            "qualified_cycle_memory_version": (
                QUALIFIED_CYCLE_MEMORY_VERSION
                if state_contract in (
                    STATE_CONTRACT_QUALIFIED31, STATE_CONTRACT_RECOVERY32,
                              STATE_CONTRACT_PERSISTENCE32)
                else None),
            "qualification_calibration_version": (
                QUALIFICATION_CALIBRATION_VERSION
                if state_contract in (
                    STATE_CONTRACT_QUALIFIED31, STATE_CONTRACT_RECOVERY32,
                              STATE_CONTRACT_PERSISTENCE32)
                else None),
            "qualification_calibration": qualified_cycle_calibration,
            "directional_persistence_memory_version": (
                DIRECTIONAL_PERSISTENCE_MEMORY_VERSION
                if state_contract == STATE_CONTRACT_PERSISTENCE32 else None),
            "qualified_cycle_recovery_memory_version": (
                QUALIFIED_CYCLE_RECOVERY_MEMORY_VERSION
                if state_contract == STATE_CONTRACT_RECOVERY32 else None),
            "negative_reset_calibration_version": (
                NEGATIVE_RESET_CALIBRATION_VERSION
                if state_contract == STATE_CONTRACT_RECOVERY32 else None),
            "negative_reset_calibration": negative_reset_calibration,
            "model_init": "warm_start" if warm_start_checkpoint is not None else "pretrained_base",
            "warm_start_checkpoint": (
                None if warm_start_checkpoint is None else str(warm_start_checkpoint)),
            "optimizer_restored": False,
            "normalizer_restored": False,
        })


def install_dataset_factory(config):
    """Inject only the raw dataset; retain official transforms and loaders."""
    from openpi.training import data_loader
    if config.data.temporal_history:
        install_temporal_data_loader_transport()
    data_path = config.data.data_path
    prompt = config.data.prompt

    def create_torch_dataset(data_config, action_horizon, model_config):
        if int(action_horizon) != ACTION_HORIZON:
            raise ValueError("ContactBench pi0.5 requires action horizon 32")
        return ContactBenchPi05Dataset(
            data_path, prompt=prompt, task=config.data.task,
            policy_hz=config.data.policy_hz,
            split_manifest=config.data.split_manifest, split="train",
            state_contract=config.data.state_contract,
            cycle_axis=config.data.cycle_axis,
            qualified_cycle_calibration=config.data.qualified_cycle_calibration,
            negative_reset_calibration=config.data.negative_reset_calibration,
            temporal_history=config.data.temporal_history)

    data_loader.create_torch_dataset = create_torch_dataset
    return config
