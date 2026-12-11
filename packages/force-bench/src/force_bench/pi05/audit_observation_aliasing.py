"""Read-only PI0.5 observation-aliasing audit for ContactBench Allen Key."""
from __future__ import annotations

import argparse
import csv
import heapq
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from .dataset import (
    ACTION_HORIZON,
    ACTION_REPRESENTATION,
    ContactBenchPi05Dataset,
    PHYSICS_HZ,
)


def _validate_split(split):
    split = str(split)
    if split not in {"train", "validation"}:
        raise ValueError(
            "observation-aliasing audit permits train/validation only; "
            "the sealed test split is forbidden")
    return split


def _json_value(value):
    if isinstance(value, np.ndarray):
        return [_json_value(item) for item in value.tolist()]
    if isinstance(value, np.generic):
        return _json_value(value.item())
    if isinstance(value, dict):
        return {str(key): _json_value(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_value(item) for item in value]
    if isinstance(value, float) and not np.isfinite(value):
        return None
    return value


def _stats(values):
    values = np.asarray(values, dtype=np.float64)
    if values.size == 0:
        return {"count": 0, "mean": None, "median": None, "p95": None,
                "max": None}
    if not np.isfinite(values).all():
        raise ValueError("audit statistics require finite values")
    return {
        "count": int(values.size),
        "mean": float(np.mean(values)),
        "median": float(np.median(values)),
        "p95": float(np.percentile(values, 95)),
        "max": float(np.max(values)),
    }


def observation_feature(wrist_rgb, state):
    """Fixed, untrained observation feature; privileged labels are excluded."""
    image = np.asarray(wrist_rgb, dtype=np.uint8)
    state = np.asarray(state, dtype=np.float32)
    if image.shape != (240, 320, 3):
        raise ValueError(f"wrist_rgb must be [240,320,3], got {image.shape}")
    if state.shape != (10,) or not np.isfinite(state).all():
        raise ValueError(f"state must be finite [10], got {state.shape}")
    # Exact area average to 10x10 yields a deterministic, download-free
    # normalized RGB appearance descriptor.
    pooled = image.astype(np.float32).reshape(
        10, 24, 10, 32, 3).mean(axis=(1, 3)) / 255.0
    visual = pooled.reshape(-1)
    norm = float(np.linalg.norm(visual))
    if norm > 1.0e-12:
        visual /= norm
    else:
        # Keep a valid unit descriptor for a truly black frame so two blank
        # frames compare as identical rather than maximally distant.
        visual[0] = 1.0
    return visual.astype(np.float32), state.copy()


def _numeric_label(episode, index, names):
    arrays = episode.arrays
    for name in names:
        if name not in arrays:
            continue
        value = np.asarray(arrays[name])
        if value.dtype.kind not in "iufb" or value.ndim == 0 or index >= len(value):
            continue
        item = np.asarray(value[index])
        if item.size != 1:
            continue
        scalar = float(item.reshape(-1)[0])
        if np.isfinite(scalar):
            return int(scalar) if value.dtype.kind in "iub" else scalar
    return None


def _audit_labels(episode, anchor_index):
    """Optional privileged labels for reporting only, never feature creation."""
    return {
        "phase": _numeric_label(
            episode, anchor_index,
            ("expert_phase_index", "phase_index", "phase", "ph")),
        "screw_angle_rad": _numeric_label(
            episode, anchor_index,
            ("screw_angle_rad", "screw_angle", "q")),
    }


def _selected_indices(length, maximum, seed):
    if length < 1:
        raise ValueError("dataset contains no legal PI0.5 windows")
    if maximum is None or int(maximum) == 0 or int(maximum) >= length:
        return np.arange(length, dtype=np.int64)
    if int(maximum) < 2:
        raise ValueError("max_windows must be zero/all or at least two")
    rng = np.random.default_rng(int(seed))
    return np.sort(rng.choice(length, size=int(maximum), replace=False))


def extract_windows(dataset, *, max_windows=None, seed=0):
    """Extract observations/actions through ContactBenchPi05Dataset itself."""
    indices = _selected_indices(len(dataset), max_windows, seed)
    rows = []
    for dataset_index in indices:
        item = dataset[int(dataset_index)]
        base, episode, window = dataset.action_window_metadata(
            int(dataset_index))
        actions = np.asarray(item["actions"], dtype=np.float32)
        if actions.shape != (ACTION_HORIZON, 10):
            raise ValueError(f"actions must be [32,10], got {actions.shape}")
        visual, state = observation_feature(item["wrist_rgb"], item["state"])
        episode_id = str(base["episode_id"])
        anchor_index = int(window.anchor_index)
        rows.append({
            "dataset_index": int(dataset_index),
            "episode_id": episode_id,
            "timestamp_s": float(item["timestamp"]),
            "rgb_timestamp_s": float(item["rgb_timestamp"]),
            "visual": visual,
            "state": state,
            "actions": actions.copy(),
            "labels": _audit_labels(episode, anchor_index),
        })
    return rows


def future_action_divergence(actions_a, actions_b, release_width_m=0.02916):
    a = np.asarray(actions_a, dtype=np.float64)
    b = np.asarray(actions_b, dtype=np.float64)
    if a.shape != (ACTION_HORIZON, 10) or b.shape != a.shape:
        raise ValueError("future actions must both be [32,10]")
    xyz = np.linalg.norm(a[:, :3] - b[:, :3], axis=1)
    rot6d = np.linalg.norm(a[:, 3:9] - b[:, 3:9], axis=1)
    gripper = np.abs(a[:, 9] - b[:, 9])
    release_a = bool(np.any(a[:, 9] >= float(release_width_m)))
    release_b = bool(np.any(b[:, 9] >= float(release_width_m)))
    return {
        "future_xyz_divergence_mm": float(np.mean(xyz) * 1000.0),
        "future_rotation6d_divergence": float(np.mean(rot6d)),
        "future_gripper_divergence_mm": float(np.mean(gripper) * 1000.0),
        "release_a": release_a,
        "release_b": release_b,
        "release_mismatch": bool(release_a != release_b),
    }


def _candidate_pairs(rows, neighbors_per_window=8, block_size=256):
    count = len(rows)
    if count < 2:
        return []
    k = min(int(neighbors_per_window), count - 1)
    visual = np.stack([row["visual"] for row in rows]).astype(np.float32)
    state = np.stack([row["state"] for row in rows]).astype(np.float32)
    pairs = set()
    for start in range(0, count, int(block_size)):
        stop = min(start + int(block_size), count)
        visual_distance = 1.0 - np.clip(
            visual[start:stop] @ visual.T, -1.0, 1.0)
        state_distance = np.linalg.norm(
            state[start:stop, None, :] - state[None, :, :], axis=2)
        distance = visual_distance + state_distance
        local = np.arange(start, stop)
        distance[np.arange(stop - start), local] = np.inf
        nearest = np.argpartition(distance, kth=k - 1, axis=1)[:, :k]
        for offset, candidates in enumerate(nearest):
            left = start + offset
            for right in candidates:
                pair = (left, int(right))
                pairs.add(tuple(sorted(pair)))
    return sorted(pairs)


def rank_alias_pairs(rows, *, top_k=20, release_width_m=0.02916):
    candidates = _candidate_pairs(rows)
    heap = []
    all_visual, all_state, all_action = [], [], []
    for left, right in candidates:
        a, b = rows[left], rows[right]
        visual_distance = float(max(
            0.0, 1.0 - float(np.dot(a["visual"], b["visual"]))))
        visual_similarity = float(1.0 - visual_distance)
        state_distance = float(np.linalg.norm(a["state"] - b["state"]))
        gripper_difference = float(abs(a["state"][9] - b["state"][9]))
        divergence = future_action_divergence(
            a["actions"], b["actions"], release_width_m)
        action_score = (
            divergence["future_xyz_divergence_mm"]
            + 5.0 * divergence["future_rotation6d_divergence"]
            + divergence["future_gripper_divergence_mm"]
            + (5.0 if divergence["release_mismatch"] else 0.0))
        alias_score = float(
            action_score / (1.0 + 20.0 * visual_distance
                            + 20.0 * state_distance))
        pair = {
            "alias_score": alias_score,
            "dataset_index_a": a["dataset_index"],
            "dataset_index_b": b["dataset_index"],
            "episode_a": a["episode_id"],
            "episode_b": b["episode_id"],
            "timestamp_a_s": a["timestamp_s"],
            "timestamp_b_s": b["timestamp_s"],
            "phase_a": a["labels"]["phase"],
            "phase_b": b["labels"]["phase"],
            "screw_angle_a_rad": a["labels"]["screw_angle_rad"],
            "screw_angle_b_rad": b["labels"]["screw_angle_rad"],
            "visual_cosine_distance": visual_distance,
            "visual_cosine_similarity": visual_similarity,
            "state_l2_distance": state_distance,
            "gripper_width_difference_m": gripper_difference,
            "same_episode": bool(a["episode_id"] == b["episode_id"]),
            **divergence,
        }
        all_visual.append(visual_distance)
        all_state.append(state_distance)
        all_action.append(action_score)
        key = (alias_score, -left, -right)
        if len(heap) < int(top_k):
            heapq.heappush(heap, (key, pair))
        elif key > heap[0][0]:
            heapq.heapreplace(heap, (key, pair))
    ranked = [
        item[1] for item in sorted(heap, key=lambda item: item[0], reverse=True)]
    return ranked, {
        "candidate_pair_count": len(candidates),
        "visual_cosine_distance": _stats(all_visual),
        "state_l2_distance": _stats(all_state),
        "future_action_composite_divergence": _stats(all_action),
    }


def _label_text(row):
    labels = row["labels"]
    phase = "n/a" if labels["phase"] is None else str(labels["phase"])
    angle = (
        "n/a" if labels["screw_angle_rad"] is None
        else f'{labels["screw_angle_rad"]:.4f} rad')
    return (
        f'{row["episode_id"]}\n'
        f't={row["timestamp_s"]:.3f}s  phase={phase}  screw={angle}')


def _save_pair_images(dataset, rows_by_index, pairs, output):
    pairs_dir = Path(output) / "pairs"
    pairs_dir.mkdir(parents=True, exist_ok=True)
    for rank, pair in enumerate(pairs, 1):
        row_a = rows_by_index[pair["dataset_index_a"]]
        row_b = rows_by_index[pair["dataset_index_b"]]
        image_a = Image.fromarray(np.asarray(
            dataset[row_a["dataset_index"]]["wrist_rgb"], dtype=np.uint8))
        image_b = Image.fromarray(np.asarray(
            dataset[row_b["dataset_index"]]["wrist_rgb"], dtype=np.uint8))
        header = 48
        canvas = Image.new(
            "RGB", (image_a.width + image_b.width,
                    max(image_a.height, image_b.height) + header), "white")
        canvas.paste(image_a, (0, header))
        canvas.paste(image_b, (image_a.width, header))
        draw = ImageDraw.Draw(canvas)
        draw.multiline_text((4, 3), _label_text(row_a), fill="black")
        draw.multiline_text(
            (image_a.width + 4, 3), _label_text(row_b), fill="black")
        canvas.save(pairs_dir / f"alias_pair_{rank:02d}.png")


def _write_csv(path, rows):
    fields = list(rows[0]) if rows else [
        "alias_score", "episode_a", "timestamp_a_s",
        "episode_b", "timestamp_b_s"]
    with open(path, "w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def audit_observation_aliasing(
        dataset, output, *, max_windows=None, seed=0, top_k=20,
        release_width_m=0.02916, protocol=None):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    rows = extract_windows(
        dataset, max_windows=max_windows, seed=seed)
    pairs, summary = rank_alias_pairs(
        rows, top_k=top_k, release_width_m=release_width_m)
    rows_by_index = {row["dataset_index"]: row for row in rows}
    _save_pair_images(dataset, rows_by_index, pairs[:20], output)
    report = {
        "protocol": protocol or {
            "task": dataset.task,
            "split": dataset.split,
            "policy_hz": int(dataset.policy_hz),
            "physics_hz": PHYSICS_HZ,
            "observation_horizon": 1,
            "action_horizon": ACTION_HORIZON,
            "action_representation": ACTION_REPRESENTATION,
            "observation_features": (
                "10x10 area-averaged normalized wrist RGB "
                "plus public 10D state"),
            "privileged_labels_used_in_similarity": False,
            "pair_search": "eight nearest observation neighbors per window",
        },
        "number_of_windows": len(rows),
        "number_of_pairs_examined": summary["candidate_pair_count"],
        "total_possible_pairs": len(rows) * (len(rows) - 1) // 2,
        "seed": int(seed),
        "max_windows": None if max_windows is None else int(max_windows),
        "top_alias_pairs": pairs,
        "strongest_alias_pair": pairs[0] if pairs else None,
        "summary_statistics": summary,
        "conclusion": {
            "alias_candidates_found": bool(pairs),
            "interpretation": (
                "High alias_score means locally similar wrist/state "
                "observations have divergent H32 expert futures; privileged "
                "labels are report-only and did not affect neighbor search."),
            "causality_claim": (
                "This audit identifies observational ambiguity; it does not "
                "establish that aliasing caused a learned rollout failure."),
        },
    }
    report = _json_value(report)
    with open(
            output / "observation_aliasing_report.json",
            "w", encoding="utf-8") as stream:
        json.dump(report, stream, indent=2, allow_nan=False)
    _write_csv(output / "top_alias_pairs.csv", report["top_alias_pairs"])
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", required=True)
    parser.add_argument("--split-manifest", required=True)
    parser.add_argument(
        "--split", choices=("train", "validation"), default="validation")
    parser.add_argument(
        "--task", default="tighten_screw_with_allen_key_from_table")
    parser.add_argument("--output", required=True)
    parser.add_argument(
        "--max-windows", type=int, default=2000,
        help="deterministic window cap; use 0 for every legal window")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--top-k", type=int, default=20)
    parser.add_argument("--release-width-m", type=float, default=0.02916)
    args = parser.parse_args(argv)
    split = _validate_split(args.split)
    dataset = ContactBenchPi05Dataset(
        args.data, task=args.task, policy_hz=24,
        split_manifest=args.split_manifest, split=split)
    protocol = {
        "task": args.task,
        "split": split,
        "data": str(Path(args.data).resolve()),
        "split_manifest": str(Path(args.split_manifest).resolve()),
        "policy_hz": int(dataset.policy_hz),
        "physics_hz": PHYSICS_HZ,
        "observation_horizon": 1,
        "action_horizon": ACTION_HORIZON,
        "action_representation": ACTION_REPRESENTATION,
        "sampling_protocol": dataset.timing.sampling_protocol,
        "dataset_class": "ContactBenchPi05Dataset",
        "privileged_labels_used_in_similarity": False,
        "pair_search": "eight nearest observation neighbors per window",
    }
    audit_observation_aliasing(
        dataset, args.output, max_windows=args.max_windows,
        seed=args.seed, top_k=args.top_k,
        release_width_m=args.release_width_m, protocol=protocol)


if __name__ == "__main__":
    main()
