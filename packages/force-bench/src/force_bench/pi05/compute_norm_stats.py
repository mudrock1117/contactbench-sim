"""Compute official quantile statistics from ContactBench training episodes."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import numpy as np

from .config import (ASSET_ID, ALLEN_KEY_ASSET_ID, ALLEN_KEY_ASSET_ID_12HZ,
                     R3A1_PROGRESS24_ASSET_ID, R3A2_CYCLE30_ASSET_ID,
                     R3A3_QUALIFIED31_ASSET_ID,
                     R3B1_RECOVERY32_ASSET_ID,
                     R3C1_PERSISTENCE32_ASSET_ID,
                     R4A1_HISTORY48_ASSET_ID,
                     DEFAULT_DATA, DEFAULT_MODEL_ROOT)
from .dataset import ContactBenchInputs, ContactBenchPi05Dataset
from .official import activate_openpi
from .progress_memory import (
    PROGRESS_MEMORY_VERSION, STATE_CONTRACT_LEGACY,
    STATE_CONTRACT_PROGRESS24, STATE_CONTRACT_CYCLE30,
    STATE_CONTRACT_QUALIFIED31, STATE_CONTRACT_RECOVERY32,
    STATE_CONTRACT_PERSISTENCE32,
    state_dim_for_contract,
)
from .cycle_memory import (
    CYCLE_MEMORY_VERSION, CYCLE_AXIS_CALIBRATION,
    DEFAULT_SMOOTHING_WINDOW_S, DEFAULT_DIRECTION_DEADBAND_RAD,
    DEFAULT_MIN_REVERSAL_ROTATION_RAD, calibrate_cycle_axis,
)
from .qualified_cycle_memory import (
    QUALIFIED_CYCLE_MEMORY_VERSION, QUALIFICATION_CALIBRATION_VERSION,
    calibrate_qualified_cycle_memory,
)
from .qualified_cycle_recovery_memory import (
    QUALIFIED_CYCLE_RECOVERY_MEMORY_VERSION,
    NEGATIVE_RESET_CALIBRATION_VERSION,
    calibrate_negative_reset_memory,
)
from .directional_persistence_memory import (
    DIRECTIONAL_PERSISTENCE_MEMORY_VERSION,
)
from .temporal_history import (
    TEMPORAL_HISTORY_VERSION, TEMPORAL_HISTORY_LENGTH,
    TEMPORAL_HISTORY_DIM, TEMPORAL_HISTORY_HZ, TEMPORAL_HISTORY_SIGNALS,
    TEMPORAL_ENCODER_VERSION,
)


def _protocol_json_default(value):
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, np.generic):
        return value.item()
    raise TypeError(
        f"unsupported protocol metadata type: {type(value).__name__}"
    )


def write_protocol_metadata(output, protocol):
    """Write strict JSON metadata next to the OpenPI normalization assets."""
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    path = output / "contactbench_protocol.json"
    path.write_text(
        json.dumps(
            protocol,
            indent=2,
            allow_nan=False,
            default=_protocol_json_default,
        ) + "\n",
        encoding="utf-8",
    )
    return path


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--data", default=str(DEFAULT_DATA))
    p.add_argument("--output", default=str(DEFAULT_MODEL_ROOT / "assets"))
    p.add_argument("--prompt")
    p.add_argument("--task", choices=("retrieve_card_from_deck","tighten_screw_with_allen_key_from_table"), default="retrieve_card_from_deck")
    p.add_argument("--split-manifest")
    p.add_argument("--policy-hz", type=int, choices=(12,24))
    p.add_argument("--state-contract", choices=(
        STATE_CONTRACT_LEGACY, STATE_CONTRACT_PROGRESS24,
        STATE_CONTRACT_CYCLE30, STATE_CONTRACT_QUALIFIED31,
        STATE_CONTRACT_RECOVERY32),
        default=STATE_CONTRACT_LEGACY)
    p.add_argument("--temporal-history", action="store_true")
    a = p.parse_args(argv)
    activate_openpi()
    from openpi.models import model
    from openpi.shared import normalize
    transform = ContactBenchInputs(model.ModelType.PI05)
    dataset_kwargs = dict(
        data_path=a.data, prompt=a.prompt, task=a.task,
        policy_hz=(a.policy_hz if a.policy_hz is not None else 24),
        split_manifest=a.split_manifest, split="train")
    cycle_axis = None
    cycle_axis_report = None
    qualified_cycle_calibration = None
    negative_reset_calibration = None
    if a.state_contract in (STATE_CONTRACT_CYCLE30, STATE_CONTRACT_QUALIFIED31,
                             STATE_CONTRACT_RECOVERY32,
                             STATE_CONTRACT_PERSISTENCE32):
        calibration_dataset = ContactBenchPi05Dataset(
            **dataset_kwargs, state_contract=STATE_CONTRACT_PROGRESS24)
        pose_sequences = [np.asarray(
            episode["action_anchor_tcp_pose_world_xyzw"][:len(episode["actions"])],
            dtype=np.float64)
            for episode in calibration_dataset.episodes.values()]
        timestamp_sequences = [np.asarray(
            episode["timestamps"][:len(episode["actions"])], dtype=np.float64)
            for episode in calibration_dataset.episodes.values()]
        if a.state_contract == STATE_CONTRACT_CYCLE30:
            cycle_axis, cycle_axis_report = calibrate_cycle_axis(pose_sequences)
        else:
            qualified_cycle_calibration = calibrate_qualified_cycle_memory(
                pose_sequences, timestamp_sequences)
            if a.state_contract == STATE_CONTRACT_RECOVERY32:
                negative_reset_calibration = calibrate_negative_reset_memory(
                    pose_sequences, timestamp_sequences,
                    qualified_cycle_calibration)
    dataset = ContactBenchPi05Dataset(
        **dataset_kwargs, state_contract=a.state_contract,
        cycle_axis=cycle_axis,
        qualified_cycle_calibration=qualified_cycle_calibration,
        negative_reset_calibration=negative_reset_calibration,
        temporal_history=a.temporal_history)
    stats = {"state": normalize.RunningStats(),
             "actions": normalize.RunningStats()}
    if a.temporal_history:
        stats["history"] = normalize.RunningStats()
    for index in range(len(dataset)):
        item = transform(dataset[index])
        stats["state"].update(np.asarray(item["state"], np.float32))
        stats["actions"].update(np.asarray(item["actions"], np.float32))
        if a.temporal_history:
            # The latest row contributes each real policy delta once; left
            # padding rows are never included in fitted statistics.
            stats["history"].update(np.asarray(item["history"][-1], np.float32))
    result = {key: value.get_statistics() for key, value in stats.items()}
    asset_id = (R4A1_HISTORY48_ASSET_ID if a.temporal_history else
                (R3C1_PERSISTENCE32_ASSET_ID
                 if a.state_contract == STATE_CONTRACT_PERSISTENCE32
                 else R3B1_RECOVERY32_ASSET_ID
                 if a.state_contract == STATE_CONTRACT_RECOVERY32
                 else R3A3_QUALIFIED31_ASSET_ID
                 if a.state_contract == STATE_CONTRACT_QUALIFIED31
                 else R3A2_CYCLE30_ASSET_ID
                 if a.state_contract == STATE_CONTRACT_CYCLE30
                 else R3A1_PROGRESS24_ASSET_ID
                 if a.state_contract == STATE_CONTRACT_PROGRESS24
                 else ALLEN_KEY_ASSET_ID if dataset.policy_hz == 24
                 else ALLEN_KEY_ASSET_ID_12HZ)
                if a.task.startswith("tighten_screw") else ASSET_ID)
    output = Path(a.output) / asset_id
    normalize.save(output, result)
    protocol = {
        "task": a.task,
        "asset_id": asset_id,
        "policy_hz": int(dataset.policy_hz),
        "physics_hz": 60,
        "prediction_horizon": 32,
        "observation_horizon": 1,
        "action_representation":
            "fixed_chunk_anchor_relative_eef_xyz_rot6d_absolute_gripper_width_m",
        "sampling_protocol": dataset.timing.sampling_protocol,
        "dataset_identity": str(Path(a.data).resolve()),
        "split_manifest_identity": (
            None if a.split_manifest is None
            else str(Path(a.split_manifest).resolve())),
        "fit_split": "train",
        "seed35_read": False,
        "state_dim": state_dim_for_contract(a.state_contract),
        "state_contract": a.state_contract,
        "temporal_history_enabled": bool(a.temporal_history),
        "temporal_history_version": TEMPORAL_HISTORY_VERSION if a.temporal_history else None,
        "temporal_encoder_version": TEMPORAL_ENCODER_VERSION if a.temporal_history else None,
        "temporal_history_length": TEMPORAL_HISTORY_LENGTH if a.temporal_history else None,
        "temporal_history_dim": TEMPORAL_HISTORY_DIM if a.temporal_history else None,
        "temporal_history_hz": TEMPORAL_HISTORY_HZ if a.temporal_history else None,
        "temporal_history_signals": list(TEMPORAL_HISTORY_SIGNALS) if a.temporal_history else None,
        "temporal_history_rotation_convention": "log(R_prev.T@R_current)_rotvec_rad" if a.temporal_history else None,
        "temporal_history_fit_split": "train" if a.temporal_history else None,
        "temporal_history_seed35_read": False if a.temporal_history else None,
        "temporal_history_shared_lag_stats": True if a.temporal_history else None,
        "temporal_history_padding_in_stats": False if a.temporal_history else None,
        "progress_memory_version": (
            PROGRESS_MEMORY_VERSION
            if a.state_contract in (
                STATE_CONTRACT_PROGRESS24, STATE_CONTRACT_CYCLE30,
                STATE_CONTRACT_QUALIFIED31, STATE_CONTRACT_RECOVERY32,
                STATE_CONTRACT_PERSISTENCE32)
            else None),
        "progress_memory_hz": (
            60 if a.state_contract in (
                STATE_CONTRACT_PROGRESS24, STATE_CONTRACT_CYCLE30,
                STATE_CONTRACT_QUALIFIED31, STATE_CONTRACT_RECOVERY32,
                STATE_CONTRACT_PERSISTENCE32)
            else None),
        "cycle_memory_version": (
            CYCLE_MEMORY_VERSION
            if a.state_contract == STATE_CONTRACT_CYCLE30 else None),
        "cycle_axis": (
            qualified_cycle_calibration["cycle_axis"]
            if a.state_contract in (
                STATE_CONTRACT_RECOVERY32, STATE_CONTRACT_PERSISTENCE32)
            else None if cycle_axis is None
            else cycle_axis.astype(float).tolist()),
        "cycle_axis_calibration": (
            CYCLE_AXIS_CALIBRATION
            if a.state_contract == STATE_CONTRACT_CYCLE30 else None),
        "cycle_axis_fit_split": (
            "train" if a.state_contract == STATE_CONTRACT_CYCLE30 else None),
        "cycle_axis_privileged_labels_used": (
            False if a.state_contract == STATE_CONTRACT_CYCLE30 else None),
        "cycle_axis_calibration_report": cycle_axis_report,
        "cycle_smoothing_window_s": (
            DEFAULT_SMOOTHING_WINDOW_S
            if a.state_contract == STATE_CONTRACT_CYCLE30 else None),
        "cycle_direction_deadband_rad": (
            DEFAULT_DIRECTION_DEADBAND_RAD
            if a.state_contract == STATE_CONTRACT_CYCLE30 else None),
        "cycle_minimum_reversal_rotation_rad": (
            DEFAULT_MIN_REVERSAL_ROTATION_RAD
            if a.state_contract == STATE_CONTRACT_CYCLE30 else None),
        "qualified_cycle_memory_version": (
            QUALIFIED_CYCLE_MEMORY_VERSION
            if a.state_contract in (
                STATE_CONTRACT_QUALIFIED31, STATE_CONTRACT_RECOVERY32,
                STATE_CONTRACT_PERSISTENCE32)
            else None),
        "qualification_calibration_version": (
            QUALIFICATION_CALIBRATION_VERSION
            if a.state_contract in (
                STATE_CONTRACT_QUALIFIED31, STATE_CONTRACT_RECOVERY32,
                STATE_CONTRACT_PERSISTENCE32)
            else None),
        "qualification_calibration": qualified_cycle_calibration,
        "directional_persistence_memory_version": (
            DIRECTIONAL_PERSISTENCE_MEMORY_VERSION
            if a.state_contract == STATE_CONTRACT_PERSISTENCE32 else None),
        "privileged_labels_used": (
            False if a.state_contract in (
                STATE_CONTRACT_QUALIFIED31, STATE_CONTRACT_RECOVERY32,
                STATE_CONTRACT_PERSISTENCE32)
            else None),
        "validation_refit": (
            False if a.state_contract in (
                STATE_CONTRACT_QUALIFIED31, STATE_CONTRACT_RECOVERY32,
                STATE_CONTRACT_PERSISTENCE32)
            else None),
        "qualified_cycle_recovery_memory_version": (
            QUALIFIED_CYCLE_RECOVERY_MEMORY_VERSION
            if a.state_contract == STATE_CONTRACT_RECOVERY32 else None),
        "negative_reset_calibration_version": (
            NEGATIVE_RESET_CALIBRATION_VERSION
            if a.state_contract == STATE_CONTRACT_RECOVERY32 else None),
        "negative_reset_calibration": negative_reset_calibration,
        "progress_memory_formula": (
            "initial_relative_pose+translation_path+so3_arc+"
            "signed_local_z_rotation+gripper_path"
            if a.state_contract in (
                STATE_CONTRACT_PROGRESS24, STATE_CONTRACT_CYCLE30)
            else None),
    }
    write_protocol_metadata(output, protocol)
    print({
        "output": str(output / "norm_stats.json"),
        "windows": len(dataset),
        "state_dim": state_dim_for_contract(a.state_contract),
        "state_contract": a.state_contract,
        "action_shape": [32, 10], "fit_split": "train_episodes_only",
        "task": a.task, "asset_id": asset_id, "policy_hz": dataset.policy_hz,
        "physics_hz": 60, "sampling_protocol": dataset.timing.sampling_protocol,
        "history_shape": [48, 7] if a.temporal_history else None})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
