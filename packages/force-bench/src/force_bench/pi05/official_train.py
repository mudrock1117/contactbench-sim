"""Delegate ContactBench pi0.5 fine-tuning to the locked official JAX trainer."""
from __future__ import annotations

import argparse
import importlib.util
import os
import json
from pathlib import Path

from .config import (DEFAULT_DATA, DEFAULT_MODEL_ROOT, PROFILE_CHOICES,
                     install_dataset_factory, make_config)
from .official import activate_openpi
from .compute_norm_stats import write_protocol_metadata
from .inference import _validate_protocol_metadata
from .progress_memory import (
    STATE_CONTRACT_LEGACY, STATE_CONTRACT_PROGRESS24,
    STATE_CONTRACT_CYCLE30, STATE_CONTRACT_QUALIFIED31,
    STATE_CONTRACT_RECOVERY32, STATE_CONTRACT_PERSISTENCE32,
)


def _training_contract(profile, config):
    contract = {
        "profile": str(profile),
        "task": str(config.policy_metadata["task"]),
        "asset_id": str(config.data.asset_id),
        "policy_hz": int(config.policy_metadata["policy_hz"]),
        "physics_hz": int(config.policy_metadata["physics_hz"]),
        "prediction_horizon": int(config.policy_metadata["prediction_horizon"]),
        "observation_horizon": int(config.policy_metadata["observation_horizon"]),
        "action_representation": str(
            config.policy_metadata["action_representation"]),
        "sampling_protocol": str(
            config.policy_metadata["sampling_protocol"]),
        "dataset_identity": str(config.policy_metadata["dataset_identity"]),
        "split_manifest_identity": config.policy_metadata[
            "split_manifest_identity"],
        "paligemma_variant": str(config.model.paligemma_variant),
        "action_expert_variant": str(config.model.action_expert_variant),
        "batch_size": int(config.batch_size),
        "num_workers": int(config.num_workers),
        "ema_decay": config.ema_decay,
        "freeze_filter": repr(config.freeze_filter),
        "state_dim": int(config.policy_metadata["state_dim"]),
        "state_contract": str(config.policy_metadata["state_contract"]),
        "progress_memory_version": config.policy_metadata["progress_memory_version"],
        "model_init": str(config.policy_metadata["model_init"]),
        "warm_start_checkpoint": config.policy_metadata["warm_start_checkpoint"],
        "optimizer_restored": False,
        "normalizer_restored": False,
        "temporal_history_enabled": bool(config.policy_metadata.get("temporal_history_enabled", False)),
        "temporal_history_version": config.policy_metadata.get("temporal_history_version"),
        "temporal_encoder_version": config.policy_metadata.get("temporal_encoder_version"),
        "temporal_history_length": config.policy_metadata.get("temporal_history_length"),
        "temporal_history_dim": config.policy_metadata.get("temporal_history_dim"),
    }
    if config.policy_metadata["state_contract"] == STATE_CONTRACT_CYCLE30:
        contract.update({
            "cycle_memory_version":
                config.policy_metadata["cycle_memory_version"],
            "cycle_axis": config.policy_metadata["cycle_axis"],
            "cycle_axis_calibration":
                config.policy_metadata["cycle_axis_calibration"],
            "cycle_axis_fit_split":
                config.policy_metadata["cycle_axis_fit_split"],
            "cycle_axis_privileged_labels_used":
                config.policy_metadata["cycle_axis_privileged_labels_used"],
            "cycle_smoothing_window_s":
                config.policy_metadata["cycle_smoothing_window_s"],
            "cycle_direction_deadband_rad":
                config.policy_metadata["cycle_direction_deadband_rad"],
            "cycle_minimum_reversal_rotation_rad":
                config.policy_metadata[
                    "cycle_minimum_reversal_rotation_rad"],
        })
    if config.policy_metadata["state_contract"] in (
            STATE_CONTRACT_QUALIFIED31, STATE_CONTRACT_PERSISTENCE32):
        contract.update({
            "qualified_cycle_memory_version":
                config.policy_metadata["qualified_cycle_memory_version"],
            "qualification_calibration_version":
                config.policy_metadata["qualification_calibration_version"],
            "qualification_calibration":
                config.policy_metadata["qualification_calibration"],
        })
    if config.policy_metadata["state_contract"] == STATE_CONTRACT_PERSISTENCE32:
        contract["directional_persistence_memory_version"] = (
            config.policy_metadata["directional_persistence_memory_version"])
    if config.policy_metadata["state_contract"] == STATE_CONTRACT_RECOVERY32:
        contract.update({
            "qualified_cycle_recovery_memory_version":
                config.policy_metadata["qualified_cycle_recovery_memory_version"],
            "negative_reset_calibration_version":
                config.policy_metadata["negative_reset_calibration_version"],
            "negative_reset_calibration":
                config.policy_metadata["negative_reset_calibration"],
        })
    return contract


def _load_and_validate_protocol(config):
    asset_dir = Path(config.data.assets_dir) / config.data.asset_id
    path = asset_dir / "contactbench_protocol.json"
    if not path.is_file():
        raise FileNotFoundError(
            f"normalization protocol metadata is required: {path}")
    protocol = json.loads(path.read_text(encoding="utf-8"))
    _validate_protocol_metadata(
        protocol,
        asset_id=config.data.asset_id,
        expected_policy_hz=config.policy_metadata["policy_hz"],
        expected_task=config.policy_metadata["task"],
        expected_state_contract=config.policy_metadata["state_contract"],
        expected_temporal_history=config.policy_metadata.get("temporal_history_enabled", False),
    )
    expected_dataset = str(Path(config.data.data_path).resolve())
    expected_manifest = (
        None if config.data.split_manifest is None
        else str(Path(config.data.split_manifest).resolve()))
    mismatched = {}
    if protocol["dataset_identity"] != expected_dataset:
        mismatched["dataset_identity"] = {
            "expected": expected_dataset,
            "actual": protocol["dataset_identity"],
        }
    if protocol.get("split_manifest_identity") != expected_manifest:
        mismatched["split_manifest_identity"] = {
            "expected": expected_manifest,
            "actual": protocol.get("split_manifest_identity"),
        }
    if mismatched:
        raise ValueError(
            f"normalization assets do not match training data: {mismatched}")
    return protocol


def _latest_checkpoint_asset_dir(config):
    root = Path(config.checkpoint_dir)
    if not root.is_dir():
        return None
    steps = sorted(
        (path for path in root.iterdir()
         if path.is_dir() and path.name.isdigit()),
        key=lambda path: int(path.name),
    )
    if not steps:
        return None
    return steps[-1] / "assets" / config.data.asset_id


_INITIALIZATION_PROVENANCE_FIELDS = (
    "model_init",
    "warm_start_checkpoint",
)


def _validate_resume_contract(config, contract):
    """Validate resume fields while preserving experiment initialization provenance."""
    if not config.resume:
        return dict(contract)
    asset_dir = _latest_checkpoint_asset_dir(config)
    path = None if asset_dir is None else asset_dir / "contactbench_training_config.json"
    if path is None or not path.is_file():
        if contract["profile"] == "paper_lora":
            raise ValueError(
                "paper_lora resume requires ContactBench training metadata "
                "in the latest checkpoint")
        return dict(contract)
    saved = json.loads(path.read_text(encoding="utf-8"))
    effective = dict(contract)
    for key in _INITIALIZATION_PROVENANCE_FIELDS:
        if key not in saved:
            raise ValueError(
                f"resume training metadata is missing immutable provenance {key!r}")
        effective[key] = saved[key]
    if saved != effective:
        changed = {
            key: {"saved": saved.get(key), "requested": effective.get(key)}
            for key in sorted(set(saved) | set(effective))
            if saved.get(key) != effective.get(key)
        }
        raise ValueError(f"resume training configuration mismatch: {changed}")
    return effective


def _install_checkpoint_asset_saver(protocol, training_contract):
    """Extend the pinned OpenPI assets callback without changing upstream."""
    from openpi.shared import array_typing as at
    from openpi.shared import normalize
    import openpi.training.checkpoints as checkpoints

    original = checkpoints.save_state

    def save_state(checkpoint_manager, state, data_loader, step):
        def save_assets(directory):
            data_config = data_loader.data_config()
            norm_stats = data_config.norm_stats
            asset_id = data_config.asset_id
            if norm_stats is None or asset_id is None:
                raise ValueError(
                    "ContactBench checkpoint requires normalization assets")
            destination = Path(directory) / asset_id
            normalize.save(destination, norm_stats)
            write_protocol_metadata(destination, protocol)
            (destination / "contactbench_training_config.json").write_text(
                json.dumps(training_contract, indent=2, allow_nan=False) + "\n",
                encoding="utf-8",
            )

        with at.disable_typechecking():
            train_state, params = checkpoints._split_params(state)
        checkpoint_manager.save(step, {
            "assets": save_assets,
            "train_state": train_state,
            "params": {"params": params},
        })

    checkpoints.save_state = save_state
    return original


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--profile", choices=PROFILE_CHOICES, required=True)
    p.add_argument("--exp-name", required=True)
    p.add_argument("--data", default=str(DEFAULT_DATA))
    p.add_argument("--model-root", default=str(DEFAULT_MODEL_ROOT))
    p.add_argument("--task", choices=("retrieve_card_from_deck", "tighten_screw_with_allen_key_from_table"), default="retrieve_card_from_deck")
    p.add_argument("--split-manifest")
    p.add_argument("--policy-hz", type=int, choices=(12,24))
    p.add_argument("--resume", action="store_true")
    p.add_argument("--overwrite", action="store_true")
    p.add_argument("--batch-size", type=int)
    p.add_argument("--num-train-steps", type=int)
    p.add_argument("--num-workers", type=int)
    p.add_argument("--save-interval", type=int)
    p.add_argument("--log-interval", type=int)
    p.add_argument("--state-contract", choices=(
        STATE_CONTRACT_LEGACY, STATE_CONTRACT_PROGRESS24,
        STATE_CONTRACT_CYCLE30, STATE_CONTRACT_QUALIFIED31,
        STATE_CONTRACT_RECOVERY32, STATE_CONTRACT_PERSISTENCE32),
        default=STATE_CONTRACT_LEGACY)
    p.add_argument("--warm-start-model")
    p.add_argument("--temporal-history", action="store_true",
                   help="Enable the isolated R4-A1 [48,7] history-token contract")
    a = p.parse_args(argv)
    if a.temporal_history and not a.resume and a.warm_start_model is None:
        p.error("R4-A1 new experiments require --warm-start-model R3_A3_CHECKPOINT")
    root = activate_openpi()
    config = install_dataset_factory(make_config(
        a.profile, exp_name=a.exp_name, data_path=a.data,
        model_root=a.model_root, resume=a.resume, overwrite=a.overwrite,
        task=a.task, split_manifest=a.split_manifest, policy_hz=a.policy_hz,
        batch_size=a.batch_size, num_train_steps=a.num_train_steps,
        num_workers=a.num_workers, save_interval=a.save_interval,
        log_interval=a.log_interval, state_contract=a.state_contract,
        warm_start_checkpoint=a.warm_start_model,
        temporal_history=a.temporal_history))
    protocol = _load_and_validate_protocol(config)
    training_contract = _validate_resume_contract(
        config, _training_contract(a.profile, config))
    print(json.dumps({
        "model_init": training_contract["model_init"],
        "warm_start_checkpoint": training_contract["warm_start_checkpoint"],
        "resume_requested": bool(config.resume),
        "resume_source": (
            "current_experiment_latest" if config.resume else None),
        "optimizer_restore_requested": bool(config.resume),
        "normalizer_restored": False,
        "state_contract": config.policy_metadata["state_contract"],
        "state_dim": config.policy_metadata["state_dim"],
        "temporal_history_enabled": config.policy_metadata.get("temporal_history_enabled", False),
        "temporal_history_shape": ([48, 7] if config.policy_metadata.get("temporal_history_enabled") else None),
    }), flush=True)
    _install_checkpoint_asset_saver(protocol, training_contract)
    os.environ.setdefault("XLA_PYTHON_CLIENT_MEM_FRACTION", "0.90")
    os.environ.setdefault("JAX_COMPILATION_CACHE_DIR", os.path.join(
        a.model_root, "cache", "jax"))
    os.environ.setdefault("WANDB_DIR", os.path.join(a.model_root, "logs"))
    spec = importlib.util.spec_from_file_location(
        "_contactbench_openpi_train", root / "scripts" / "train.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    module.main(config)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
