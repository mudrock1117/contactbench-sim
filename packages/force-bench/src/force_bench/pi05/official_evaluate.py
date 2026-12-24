"""Full teacher-forced validation evaluation for official OpenPI pi0.5."""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import time

import numpy as np

from force_bench.robot.eef_action import rotation_6d_to_matrix


EVALUATION_PROTOCOL = "pi05_teacher_forced_validation_v1"
ACTION_HORIZON = 32
EXECUTION_HORIZON = 8
ACTION_DIM = 10


def _stats(values):
    values = np.asarray(values, dtype=np.float64)
    if values.size == 0:
        return {"mean": None, "median": None, "p95": None, "max": None}
    if not np.isfinite(values).all():
        raise ValueError("metric contains non-finite values")
    return {
        "mean": float(np.mean(values)),
        "median": float(np.median(values)),
        "p95": float(np.percentile(values, 95)),
        "max": float(np.max(values)),
    }


def _rotation_geodesic_deg(predicted, expert):
    predicted = np.asarray(predicted, dtype=np.float64)
    expert = np.asarray(expert, dtype=np.float64)
    if predicted.shape != expert.shape or predicted.shape[-1] != 6:
        raise ValueError("rotation inputs must have matching [...,6] shapes")
    result = np.empty(predicted.shape[:-1], dtype=np.float64)
    for index in np.ndindex(result.shape):
        rp = rotation_6d_to_matrix(predicted[index])
        re = rotation_6d_to_matrix(expert[index])
        cosine = np.clip((np.trace(rp.T @ re) - 1.0) / 2.0, -1.0, 1.0)
        result[index] = np.degrees(np.arccos(cosine))
    return result


def action_errors(predicted, expert):
    predicted = np.asarray(predicted, dtype=np.float64)
    expert = np.asarray(expert, dtype=np.float64)
    if predicted.shape != (ACTION_HORIZON, ACTION_DIM):
        raise ValueError(f"prediction must be [32,10], got {predicted.shape}")
    if expert.shape != predicted.shape:
        raise ValueError(f"expert shape {expert.shape} does not match prediction")
    if not np.isfinite(predicted).all() or not np.isfinite(expert).all():
        raise ValueError("prediction and expert actions must be finite")
    delta = predicted - expert
    return {
        "absolute": np.abs(delta),
        "squared": np.square(delta),
        "xyz_mm": np.linalg.norm(delta[:, :3], axis=1) * 1000.0,
        "rotation_deg": _rotation_geodesic_deg(
            predicted[:, 3:9], expert[:, 3:9]),
        "gripper_mm": np.abs(delta[:, 9]) * 1000.0,
    }


def _set_policy_seed(policy, seed):
    seed = int(seed)
    if seed < 0:
        raise ValueError("random seed must be nonnegative")
    setter = getattr(policy, "set_seed", None)
    if callable(setter):
        setter(seed)
        return "policy.set_seed"
    if bool(getattr(policy, "_is_pytorch_model", False)):
        import torch
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
        return "torch.manual_seed"
    if not hasattr(policy, "_rng"):
        raise TypeError("locked OpenPI policy exposes neither _rng nor set_seed")
    import jax
    policy._rng = jax.random.key(seed)
    return "jax.random.key"


def _identity(dataset, index, item):
    episode_index, policy_tick = dataset.base.samples[index]
    episode = dataset.base.episodes[episode_index]["episode"]
    episode_id = str(episode.metadata["episode_id"])
    if episode_id not in dataset.episodes:
        raise RuntimeError("dataset episode identity is inconsistent")
    timestamp = float(item["timestamp"])
    rgb_timestamp = float(item["rgb_timestamp"])
    if rgb_timestamp > timestamp + 1.0e-12:
        raise RuntimeError("validation selected a future wrist RGB frame")
    return {
        "episode_id": episode_id,
        "seed": episode.metadata.get("seed"),
        "policy_tick": int(policy_tick),
        "timestamp_s": timestamp,
        "rgb_timestamp_s": rgb_timestamp,
        "rgb_age_s": float(item["rgb_age_s"]),
    }


def evaluate_dataset(policy, dataset, *, random_seed=0, progress_every=25,
                     time_bin_s=10.0, progress=print):
    if time_bin_s <= 0:
        raise ValueError("time_bin_s must be positive")
    if getattr(dataset, "split", None) != "validation":
        raise ValueError("full evaluator accepts only the validation split")
    for episode in dataset.episodes.values():
        if episode.metadata.get("seed") == 35:
            raise ValueError("seed35 test episode is sealed from validation")
    rng_method = _set_policy_seed(policy, random_seed)
    started = time.perf_counter()
    windows = []
    failures = []
    metrics = []
    total = len(dataset)
    for index in range(total):
        item = dataset[index]
        identity = _identity(dataset, index, item)
        try:
            policy_input = {
                "wrist_rgb": item["wrist_rgb"],
                "state": item["state"],
                "prompt": item["prompt"],
            }
            if "history" in item:
                policy_input["history"] = item["history"]
            result = policy.infer(policy_input)
            predicted = np.asarray(result["actions"], dtype=np.float32)
            errors = action_errors(predicted, item["actions"])
        except Exception as error:
            failures.append({
                **identity, "dataset_index": index,
                "error": f"{type(error).__name__}: {error}",
            })
            continue
        metrics.append(errors)
        first = slice(0, EXECUTION_HORIZON)
        windows.append({
            **identity,
            "dataset_index": index,
            "time_bin_start_s":
                float(np.floor(identity["timestamp_s"] / time_bin_s) * time_bin_s),
            "mixed_mae_first8": float(errors["absolute"][first].mean()),
            "mixed_rmse_first8": float(np.sqrt(errors["squared"][first].mean())),
            "xyz_mean_mm_first8": float(errors["xyz_mm"][first].mean()),
            "rotation_mean_deg_first8":
                float(errors["rotation_deg"][first].mean()),
            "gripper_mean_mm_first8":
                float(errors["gripper_mm"][first].mean()),
            "mixed_mae_full32": float(errors["absolute"].mean()),
            "mixed_rmse_full32": float(np.sqrt(errors["squared"].mean())),
            "xyz_mean_mm_full32": float(errors["xyz_mm"].mean()),
            "rotation_mean_deg_full32":
                float(errors["rotation_deg"].mean()),
            "gripper_mean_mm_full32":
                float(errors["gripper_mm"].mean()),
        })
        completed = index + 1
        if progress_every and (
                completed % int(progress_every) == 0 or completed == total):
            elapsed = time.perf_counter() - started
            remaining = elapsed / completed * (total - completed)
            progress(json.dumps({
                "event": "validation_progress",
                "completed": completed, "total": total,
                "elapsed_s": elapsed, "remaining_s": remaining,
            }, allow_nan=False))
    elapsed = time.perf_counter() - started
    return {
        "rng_method": rng_method,
        "elapsed_s": elapsed,
        "windows": windows,
        "failures": failures,
        "metrics": metrics,
    }


def _metric_summary(metrics, action_slice):
    if not metrics:
        return {
            "mixed_action_mae": _stats([]),
            "mixed_action_rmse": None,
            "per_dimension_mae": [None] * ACTION_DIM,
            "xyz_error_mm": _stats([]),
            "rotation_geodesic_error_deg": _stats([]),
            "gripper_width_error_mm": _stats([]),
        }
    absolute = np.concatenate(
        [value["absolute"][action_slice] for value in metrics], axis=0)
    squared = np.concatenate(
        [value["squared"][action_slice] for value in metrics], axis=0)
    return {
        "mixed_action_mae": _stats(absolute.reshape(-1)),
        "mixed_action_rmse": float(np.sqrt(np.mean(squared))),
        "per_dimension_mae":
            [float(value) for value in np.mean(absolute, axis=0)],
        "xyz_error_mm": _stats(np.concatenate(
            [value["xyz_mm"][action_slice] for value in metrics])),
        "rotation_geodesic_error_deg": _stats(np.concatenate(
            [value["rotation_deg"][action_slice] for value in metrics])),
        "gripper_width_error_mm": _stats(np.concatenate(
            [value["gripper_mm"][action_slice] for value in metrics])),
    }


def build_reports(evaluation, *, metadata):
    metrics = evaluation["metrics"]
    windows = evaluation["windows"]
    per_horizon = []
    for horizon in range(ACTION_HORIZON):
        slot = slice(horizon, horizon + 1)
        report = _metric_summary(metrics, slot)
        per_horizon.append({
            "horizon_index": horizon,
            "action_slot_count": len(metrics),
            "mixed_action_mae": report["mixed_action_mae"]["mean"],
            "mixed_action_rmse": report["mixed_action_rmse"],
            **{
                f"xyz_error_mm_{name}": value
                for name, value in report["xyz_error_mm"].items()
            },
            **{
                f"rotation_error_deg_{name}": value
                for name, value in
                report["rotation_geodesic_error_deg"].items()
            },
            **{
                f"gripper_error_mm_{name}": value
                for name, value in report["gripper_width_error_mm"].items()
            },
        })
    episode_ids = sorted({row["episode_id"] for row in windows})
    per_episode = {}
    for episode_id in episode_ids:
        selected = [
            metric for metric, row in zip(metrics, windows)
            if row["episode_id"] == episode_id]
        rows = [row for row in windows if row["episode_id"] == episode_id]
        per_episode[episode_id] = {
            "window_count": len(rows),
            "timestamp_start_s": min(row["timestamp_s"] for row in rows),
            "timestamp_end_s": max(row["timestamp_s"] for row in rows),
            "first8": _metric_summary(selected, slice(0, EXECUTION_HORIZON)),
            "full32": _metric_summary(selected, slice(None)),
        }
    bins = {}
    for metric, row in zip(metrics, windows):
        bins.setdefault(row["time_bin_start_s"], []).append(metric)
    summary = {
        **metadata,
        "evaluation_protocol": EVALUATION_PROTOCOL,
        "inference_elapsed_s": evaluation["elapsed_s"],
        "rng_method": evaluation["rng_method"],
        "episode_count": len(episode_ids),
        "window_count": len(windows) + len(evaluation["failures"]),
        "valid_prediction_count": len(windows),
        "failed_prediction_count": len(evaluation["failures"]),
        "action_slot_count": len(windows) * ACTION_HORIZON,
        "action_slots_are_overlapping_windows": True,
        "first8": _metric_summary(metrics, slice(0, EXECUTION_HORIZON)),
        "full32": _metric_summary(metrics, slice(None)),
        "time_bins": {
            str(start): _metric_summary(values, slice(None))
            for start, values in sorted(bins.items())
        },
        "failures": evaluation["failures"],
    }
    return summary, per_episode, per_horizon


def write_reports(output, summary, per_episode, per_horizon, windows):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    for name, value in (
            ("summary.json", summary), ("per_episode.json", per_episode)):
        (output / name).write_text(
            json.dumps(value, indent=2, allow_nan=False), encoding="utf-8")
    for name, rows in (
            ("per_horizon.csv", per_horizon), ("per_window.csv", windows)):
        path = output / name
        fields = list(rows[0]) if rows else []
        with path.open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=fields)
            if fields:
                writer.writeheader()
                writer.writerows(rows)


def _checkpoint_step(path):
    name = Path(path).name
    return int(name) if name.isdigit() else None


def main(argv=None):
    from .config import DEFAULT_DATA, DEFAULT_MODEL_ROOT, PROFILE_CHOICES
    from .dataset import ContactBenchPi05Dataset
    from .inference import load_policy
    from .progress_memory import (
        STATE_CONTRACT_LEGACY, STATE_CONTRACT_PROGRESS24,
        STATE_CONTRACT_CYCLE30, STATE_CONTRACT_QUALIFIED31,
    STATE_CONTRACT_RECOVERY32, STATE_CONTRACT_PERSISTENCE32,
    )

    parser = argparse.ArgumentParser()
    parser.add_argument("--profile", choices=PROFILE_CHOICES,
                        default="paper_lora")
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--data", default=str(DEFAULT_DATA))
    parser.add_argument("--split-manifest", required=True)
    parser.add_argument("--model-root", default=str(DEFAULT_MODEL_ROOT))
    parser.add_argument("--task",
                        default="tighten_screw_with_allen_key_from_table")
    parser.add_argument("--policy-hz", type=int, choices=(12, 24), default=24)
    parser.add_argument("--execution-horizon", type=int, default=8)
    parser.add_argument("--state-contract", choices=(
        STATE_CONTRACT_LEGACY, STATE_CONTRACT_PROGRESS24,
        STATE_CONTRACT_CYCLE30, STATE_CONTRACT_QUALIFIED31,
        STATE_CONTRACT_RECOVERY32, STATE_CONTRACT_PERSISTENCE32),
        default=STATE_CONTRACT_LEGACY)
    parser.add_argument("--random-seed", type=int, default=0)
    parser.add_argument("--time-bin-s", type=float, default=10.0)
    parser.add_argument("--progress-every", type=int, default=25)
    parser.add_argument("--expected-windows", type=int, default=1770)
    parser.add_argument("--phase-evaluation", action="store_true")
    parser.add_argument(
        "--phase-split", choices=("train", "validation"),
        default="validation")
    parser.add_argument("--phase-max-windows", type=int, default=32)
    parser.add_argument(
        "--release-width-m", type=float, default=0.02916,
        help="expert/predicted total gripper width release threshold in metres")
    parser.add_argument("--device")
    parser.add_argument("--output", required=True)
    parser.add_argument("--temporal-history", action="store_true")
    args = parser.parse_args(argv)
    if args.task != "tighten_screw_with_allen_key_from_table":
        raise ValueError("this evaluator is scoped to the Allen Key task")
    if (not args.phase_evaluation
            and args.execution_horizon != EXECUTION_HORIZON):
        raise ValueError("complete evaluation requires execution_horizon=8")
    if args.phase_evaluation and args.execution_horizon not in (8, 16, 32):
        raise ValueError("phase evaluation execution_horizon must be 8, 16, or 32")
    config, policy = load_policy(
        args.profile, args.checkpoint, device=args.device,
        data_path=args.data, model_root=args.model_root,
        task=args.task, split_manifest=args.split_manifest,
        policy_hz=args.policy_hz, state_contract=args.state_contract, temporal_history=args.temporal_history)
    split = args.phase_split if args.phase_evaluation else "validation"
    dataset = ContactBenchPi05Dataset(
        args.data, task=args.task, policy_hz=args.policy_hz,
        split_manifest=args.split_manifest, split=split,
        state_contract=args.state_contract,
        cycle_axis=config.data.cycle_axis,
        qualified_cycle_calibration=config.data.qualified_cycle_calibration,
        negative_reset_calibration=config.data.negative_reset_calibration,
        temporal_history=args.temporal_history)
    if not args.phase_evaluation and len(dataset) != args.expected_windows:
        raise ValueError(
            f"validation window count mismatch: expected "
            f"{args.expected_windows}, got {len(dataset)}")
    protocol_path = (
        Path(args.checkpoint) / "assets" / config.data.asset_id
        / "contactbench_protocol.json")
    protocol = json.loads(protocol_path.read_text(encoding="utf-8"))
    metadata = {
        "checkpoint": str(Path(args.checkpoint).resolve()),
        "checkpoint_step": _checkpoint_step(args.checkpoint),
        "normalization_asset_id": config.data.asset_id,
        "dataset_identity": protocol["dataset_identity"],
        "manifest_identity": protocol["split_manifest_identity"],
        "profile": args.profile,
        "split": split,
        "random_seed": args.random_seed,
        "policy_hz": args.policy_hz,
        "physics_hz": 60,
        "prediction_horizon": ACTION_HORIZON,
        "execution_horizon": args.execution_horizon,
        "sampling_protocol": protocol["sampling_protocol"],
        "state_contract": args.state_contract,
        "state_dim": int(dataset.state_dim),
        "temporal_history_enabled": bool(args.temporal_history),
    }
    if args.phase_evaluation:
        from .phase_evaluation import (
            build_phase_metrics,
            evaluate_phase_windows,
            save_phase_outputs,
            select_phase_windows,
        )
        selections = select_phase_windows(
            dataset, maximum=args.phase_max_windows)
        evaluation = evaluate_phase_windows(
            policy, dataset, selections,
            random_seed=args.random_seed,
            release_width_m=args.release_width_m,
            progress_every=args.progress_every)
        metrics = build_phase_metrics(
            evaluation, metadata=metadata,
            release_width_m=args.release_width_m)
        save_phase_outputs(args.output, evaluation, metrics)
    else:
        evaluation = evaluate_dataset(
            policy, dataset, random_seed=args.random_seed,
            progress_every=args.progress_every, time_bin_s=args.time_bin_s)
        summary, per_episode, per_horizon = build_reports(
            evaluation, metadata=metadata)
        write_reports(
            args.output, summary, per_episode, per_horizon,
            evaluation["windows"])
        if evaluation["failures"]:
            raise RuntimeError(
                f"{len(evaluation['failures'])} validation predictions failed; "
                f"see {Path(args.output) / 'summary.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
