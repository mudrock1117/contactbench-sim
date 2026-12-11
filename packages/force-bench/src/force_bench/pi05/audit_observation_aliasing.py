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


MANIPULATION_PHASES = {
    "align", "insert", "reinsert", "turn", "unwind", "liftout", "back",
}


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


def cycle_indices_from_phases(phase_ids, phase_names):
    """Assign deterministic repeated-manipulation cycles in temporal order.

    A cycle starts when entering align. If a trace goes directly from a
    completed manipulation phase into insert/reinsert, that entry also starts
    a new cycle. Initial manipulation samples before either marker are cycle 0.
    """
    phase_ids = np.asarray(phase_ids, dtype=np.int64)
    names = [
        str(phase_names[int(value)]) if 0 <= int(value) < len(phase_names)
        else None for value in phase_ids]
    result = np.full(len(names), -1, dtype=np.int64)
    cycle = -1
    previous = None
    for index, name in enumerate(names):
        entered = name != previous
        if entered and name == "align":
            cycle += 1
        elif (entered and name in {"insert", "reinsert"}
              and (cycle < 0 or previous not in {"align", "insert", "reinsert"})):
            cycle += 1
        if name in MANIPULATION_PHASES:
            if cycle < 0:
                cycle = 0
            result[index] = cycle
        previous = name
    return result


def _episode_seed_is_sealed(episode):
    seed = getattr(episode, "metadata", {}).get("seed")
    try:
        return int(seed) == 35
    except (TypeError, ValueError):
        return str(seed).lower() in {"seed35", "seed_35"}


def _expert_log_path(episode):
    if _episode_seed_is_sealed(episode):
        raise ValueError("Seed35 is sealed and cannot be used")
    if not hasattr(episode, "path"):
        return None
    expected = (
        Path(episode.path) / "artifacts" / "appendix_tasks"
        / "tighten_screw_with_allen_key_from_table" / "expert_log.npz")
    if expected.is_file():
        return expected
    matches = sorted(
        (Path(episode.path) / "artifacts").glob(
            "**/tighten_screw_with_allen_key_from_table/expert_log.npz"))
    return matches[0] if len(matches) == 1 else None


def load_expert_report_labels(episode):
    """Load isolated report-only expert labels; never observation features."""
    path = _expert_log_path(episode)
    if path is None:
        return None
    with np.load(path, allow_pickle=False) as archive:
        required = {"t", "q", "ph"}
        if not required.issubset(archive.files):
            return None
        timestamps = np.asarray(archive["t"], dtype=np.float64)
        screw_angle = np.asarray(archive["q"], dtype=np.float64)
        phase_ids = np.asarray(archive["ph"], dtype=np.int64)
    if (timestamps.ndim != 1 or timestamps.size == 0
            or screw_angle.shape != timestamps.shape
            or phase_ids.shape != timestamps.shape
            or not np.isfinite(timestamps).all()
            or not np.isfinite(screw_angle).all()
            or np.any(np.diff(timestamps) < 0)):
        raise ValueError(f"{path}: invalid expert report-label time series")
    phase_names = ()
    # Legacy string metadata is isolated to this explicit, validated expert
    # artifact. Numerical trajectories and all other NPZ files stay safe.
    try:
        with np.load(path, allow_pickle=True) as archive:
            if "phases" in archive.files:
                raw = np.asarray(archive["phases"], dtype=object).reshape(-1)
                phase_names = tuple(str(value) for value in raw.tolist())
    except (OSError, ValueError, TypeError):
        phase_names = ()
    cycles = (
        cycle_indices_from_phases(phase_ids, phase_names)
        if phase_names else np.full(len(phase_ids), -1, dtype=np.int64))
    return {
        "path": str(path),
        "timestamp": timestamps,
        "screw_angle_rad": screw_angle,
        "phase_id": phase_ids,
        "phase_names": phase_names,
        "cycle_index": cycles,
        "initial_screw_angle_rad": float(screw_angle[0]),
    }


def _nearest_expert_index(timestamps, timestamp):
    timestamps = np.asarray(timestamps, dtype=np.float64)
    timestamp = float(timestamp)
    right = int(np.searchsorted(timestamps, timestamp, side="left"))
    candidates = [index for index in (right - 1, right)
                  if 0 <= index < len(timestamps)]
    return min(candidates, key=lambda index: (
        abs(float(timestamps[index]) - timestamp), index))


def _expert_labels_at(reference, timestamp):
    index = _nearest_expert_index(reference["timestamp"], timestamp)
    phase_id = int(reference["phase_id"][index])
    phase = (
        reference["phase_names"][phase_id]
        if 0 <= phase_id < len(reference["phase_names"]) else None)
    cycle = int(reference["cycle_index"][index])
    q = float(reference["screw_angle_rad"][index])
    return {
        "phase": phase,
        "phase_id": phase_id,
        "cycle_index": cycle if cycle >= 0 else None,
        "screw_angle_rad": q,
        "screw_progress_rad": (
            q - float(reference["initial_screw_angle_rad"])),
        "expert_timestamp_s": float(reference["timestamp"][index]),
    }


def _fallback_audit_labels(episode, anchor_index):
    phase_id = _numeric_label(
        episode, anchor_index,
        ("expert_phase_index", "phase_index", "phase", "ph"))
    screw_angle = _numeric_label(
        episode, anchor_index,
        ("screw_angle_rad", "screw_angle", "q"))
    return {
        "phase": None,
        "phase_id": phase_id,
        "cycle_index": None,
        "screw_angle_rad": screw_angle,
        "screw_progress_rad": None,
        "expert_timestamp_s": None,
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
    label_cache = {}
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
        cache_key = str(Path(episode.path).resolve()) if hasattr(
            episode, "path") else f"memory:{id(episode)}"
        if cache_key not in label_cache:
            label_cache[cache_key] = load_expert_report_labels(episode)
        reference = label_cache[cache_key]
        labels = (
            _expert_labels_at(reference, float(item["timestamp"]))
            if reference is not None
            else _fallback_audit_labels(episode, anchor_index))
        rows.append({
            "dataset_index": int(dataset_index),
            "episode_id": episode_id,
            "timestamp_s": float(item["timestamp"]),
            "rgb_timestamp_s": float(item["rgb_timestamp"]),
            "visual": visual,
            "state": state,
            "actions": actions.copy(),
            "labels": labels,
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


def _phase_key(row):
    labels = row["labels"]
    return labels["phase"] if labels["phase"] is not None else labels["phase_id"]


def _pair_flags(a, b):
    same_episode = a["episode_id"] == b["episode_id"]
    cycle_a = a["labels"]["cycle_index"]
    cycle_b = b["labels"]["cycle_index"]
    same_cycle = bool(
        same_episode and cycle_a is not None and cycle_b is not None
        and cycle_a == cycle_b)
    cross_cycle = bool(
        same_episode and cycle_a is not None and cycle_b is not None
        and cycle_a != cycle_b)
    phase_a, phase_b = _phase_key(a), _phase_key(b)
    same_phase = bool(
        phase_a is not None and phase_b is not None and phase_a == phase_b)
    return same_episode, same_phase, same_cycle, cross_cycle


def _candidate_pairs(
        rows, neighbors_per_window=8, block_size=256,
        min_pair_separation_s=0.0):
    """Find neighbors only inside the already-legal long-horizon set."""
    count = len(rows)
    if count < 2:
        return []
    k = min(int(neighbors_per_window), count - 1)
    minimum = float(min_pair_separation_s)
    if not np.isfinite(minimum) or minimum < 0.0:
        raise ValueError("min_pair_separation_s must be finite and nonnegative")
    visual = np.stack([row["visual"] for row in rows]).astype(np.float32)
    state = np.stack([row["state"] for row in rows]).astype(np.float32)
    timestamps = np.asarray(
        [row["timestamp_s"] for row in rows], dtype=np.float64)
    episode_ids = np.asarray(
        [row["episode_id"] for row in rows], dtype=object)
    phases = np.asarray([_phase_key(row) for row in rows], dtype=object)
    cycles = np.asarray(
        [row["labels"]["cycle_index"] for row in rows], dtype=object)
    cycle_known = np.asarray(
        [value is not None for value in cycles], dtype=bool)
    phase_known = np.asarray(
        [value is not None for value in phases], dtype=bool)
    long_horizon_mode = minimum > 0.0
    pairs = set()
    for start in range(0, count, int(block_size)):
        stop = min(start + int(block_size), count)
        visual_distance = 1.0 - np.clip(
            visual[start:stop] @ visual.T, -1.0, 1.0)
        state_distance = np.linalg.norm(
            state[start:stop, None, :] - state[None, :, :], axis=2)
        distance = visual_distance + state_distance
        for offset in range(stop - start):
            left = start + offset
            legal = (
                np.abs(timestamps - timestamps[left])
                + 1.0e-12 >= minimum)
            legal[left] = False
            tiers = [legal]
            if long_horizon_mode:
                same_episode = episode_ids == episode_ids[left]
                cross_cycle = (
                    legal & same_episode & cycle_known
                    & (cycles != cycles[left])
                    & (cycles[left] is not None))
                same_phase_cross_cycle = (
                    cross_cycle & phase_known
                    & (phases == phases[left])
                    & (phases[left] is not None))
                # Priority tiers are searched independently, so local or
                # cross-episode neighbors cannot hide a valid repeated-cycle
                # nearest neighbor.
                tiers = [same_phase_cross_cycle, cross_cycle, legal]
            for eligible in tiers:
                candidates = np.flatnonzero(eligible)
                if candidates.size == 0:
                    continue
                take = min(k, candidates.size)
                values = distance[offset, candidates]
                order = np.lexsort((candidates, values))
                chosen = candidates[order[:take]]
                for right in chosen:
                    pairs.add(tuple(sorted((left, int(right)))))
    return sorted(pairs)


def rank_alias_pairs(
        rows, *, top_k=20, release_width_m=0.02916,
        min_pair_separation_s=0.0):
    candidates = _candidate_pairs(
        rows, min_pair_separation_s=min_pair_separation_s)
    heap = []
    all_visual, all_state, all_action = [], [], []
    cross_cycle_count = same_phase_cross_count = 0
    release_mismatch_cross_count = 0
    strongest_cross = None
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
        same_episode, same_phase, same_cycle, cross_cycle = _pair_flags(a, b)
        progress_a = a["labels"]["screw_progress_rad"]
        progress_b = b["labels"]["screw_progress_rad"]
        progress_difference = (
            abs(float(progress_a) - float(progress_b))
            if progress_a is not None and progress_b is not None else None)
        cycle_a = a["labels"]["cycle_index"]
        cycle_b = b["labels"]["cycle_index"]
        cycle_delta = (
            abs(int(cycle_a) - int(cycle_b))
            if same_episode and cycle_a is not None and cycle_b is not None
            else None)
        pair = {
            "alias_score": alias_score,
            "dataset_index_a": a["dataset_index"],
            "dataset_index_b": b["dataset_index"],
            "episode_a": a["episode_id"],
            "episode_b": b["episode_id"],
            "timestamp_a_s": a["timestamp_s"],
            "timestamp_b_s": b["timestamp_s"],
            "time_separation_s": abs(a["timestamp_s"] - b["timestamp_s"]),
            "phase_a": a["labels"]["phase"],
            "phase_b": b["labels"]["phase"],
            "phase_id_a": a["labels"]["phase_id"],
            "phase_id_b": b["labels"]["phase_id"],
            "cycle_index_a": cycle_a,
            "cycle_index_b": cycle_b,
            "cycle_delta": cycle_delta,
            "screw_angle_a_rad": a["labels"]["screw_angle_rad"],
            "screw_angle_b_rad": b["labels"]["screw_angle_rad"],
            "screw_progress_a_rad": progress_a,
            "screw_progress_b_rad": progress_b,
            "screw_progress_difference_rad": progress_difference,
            "visual_cosine_distance": visual_distance,
            "visual_cosine_similarity": visual_similarity,
            "state_l2_distance": state_distance,
            "gripper_width_difference_m": gripper_difference,
            "same_episode": same_episode,
            "same_phase": same_phase,
            "same_cycle": same_cycle,
            "cross_cycle": cross_cycle,
            **divergence,
        }
        if cross_cycle:
            cross_cycle_count += 1
            same_phase_cross_count += int(same_phase)
            release_mismatch_cross_count += int(
                divergence["release_mismatch"])
            if (strongest_cross is None
                    or pair["alias_score"] > strongest_cross["alias_score"]):
                strongest_cross = pair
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
        "cross_cycle_pairs_examined": cross_cycle_count,
        "same_phase_cross_cycle_pairs": same_phase_cross_count,
        "release_mismatch_cross_cycle_pairs": release_mismatch_cross_count,
        "strongest_cross_cycle_alias_pair": strongest_cross,
        "visual_cosine_distance": _stats(all_visual),
        "state_l2_distance": _stats(all_state),
        "future_action_composite_divergence": _stats(all_action),
    }


def _label_text(row):
    labels = row["labels"]
    phase = "n/a" if labels["phase"] is None else str(labels["phase"])
    cycle = (
        "n/a" if labels["cycle_index"] is None
        else str(labels["cycle_index"]))
    angle = (
        "n/a" if labels["screw_angle_rad"] is None
        else f'{labels["screw_angle_rad"]:.4f} rad')
    progress = (
        "n/a" if labels["screw_progress_rad"] is None
        else f'{labels["screw_progress_rad"]:.4f} rad')
    return (
        f'{row["episode_id"]}\n'
        f't={row["timestamp_s"]:.3f}s  phase={phase}  cycle={cycle}\n'
        f'screw={angle}  progress={progress}')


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
        header = 62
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
        release_width_m=0.02916, protocol=None,
        min_pair_separation_s=0.0, manipulation_cycles_only=False):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    sampled_rows = extract_windows(
        dataset, max_windows=max_windows, seed=seed)
    rows = sampled_rows
    if manipulation_cycles_only:
        rows = [
            row for row in sampled_rows
            if row["labels"]["phase"] in MANIPULATION_PHASES]
        if len(rows) < 2:
            raise ValueError(
                "manipulation cycle filter left fewer than two windows; "
                "verify expert_log phase metadata")
    pairs, summary = rank_alias_pairs(
        rows, top_k=top_k, release_width_m=release_width_m,
        min_pair_separation_s=min_pair_separation_s)
    rows_by_index = {row["dataset_index"]: row for row in rows}
    _save_pair_images(dataset, rows_by_index, pairs[:20], output)
    base_protocol = protocol or {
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
    }
    base_protocol = dict(base_protocol)
    base_protocol.update({
        "min_pair_separation_s": float(min_pair_separation_s),
        "manipulation_cycles_only": bool(manipulation_cycles_only),
        "expert_labels": (
            "nearest timestamp in report-only expert_log; labels are excluded "
            "from observation distance and alias score"),
        "long_horizon_search": (
            "eligibility is applied before nearest-neighbor selection; "
            "same-phase cross-cycle and cross-cycle tiers are searched "
            "independently when min_pair_separation_s > 0"),
    })
    report = {
        "protocol": base_protocol,
        "number_of_windows": len(rows),
        "number_of_sampled_windows_before_phase_filter": len(sampled_rows),
        "number_of_pairs_examined": summary["candidate_pair_count"],
        "total_possible_pairs": len(rows) * (len(rows) - 1) // 2,
        "cross_cycle_pairs_examined": summary[
            "cross_cycle_pairs_examined"],
        "same_phase_cross_cycle_pairs": summary[
            "same_phase_cross_cycle_pairs"],
        "release_mismatch_cross_cycle_pairs": summary[
            "release_mismatch_cross_cycle_pairs"],
        "seed": int(seed),
        "max_windows": None if max_windows is None else int(max_windows),
        "top_alias_pairs": pairs,
        "strongest_alias_pair": pairs[0] if pairs else None,
        "strongest_cross_cycle_alias_pair": summary[
            "strongest_cross_cycle_alias_pair"],
        "summary_statistics": {
            key: value for key, value in summary.items()
            if key not in {
                "candidate_pair_count", "cross_cycle_pairs_examined",
                "same_phase_cross_cycle_pairs",
                "release_mismatch_cross_cycle_pairs",
                "strongest_cross_cycle_alias_pair"}},
        "conclusion": {
            "alias_candidates_found": bool(pairs),
            "cross_cycle_alias_candidates_found": bool(
                summary["strongest_cross_cycle_alias_pair"]),
            "interpretation": (
                "High alias_score means locally similar wrist/state "
                "observations have divergent H32 expert futures; privileged "
                "phase/cycle/progress labels only determine optional audit "
                "eligibility and report interpretation."),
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
    parser.add_argument("--min-pair-separation-s", type=float, default=0.0)
    parser.add_argument("--manipulation-cycles-only", action="store_true")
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
        "pair_search": "eight nearest eligible observation neighbors per tier",
    }
    audit_observation_aliasing(
        dataset, args.output, max_windows=args.max_windows,
        seed=args.seed, top_k=args.top_k,
        release_width_m=args.release_width_m, protocol=protocol,
        min_pair_separation_s=args.min_pair_separation_s,
        manipulation_cycles_only=args.manipulation_cycles_only)


if __name__ == "__main__":
    main()
