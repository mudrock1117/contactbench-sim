"""Audit official DP Allen Key splits without training or simulation."""
from __future__ import annotations

import argparse
import json

import numpy as np
from hydra.utils import instantiate
from omegaconf import OmegaConf


def _summary(dataset):
    episode_ids = [str(item["episode"].metadata["episode_id"])
                   for item in dataset.base.episodes]
    seeds = [item["episode"].metadata.get("seed")
             for item in dataset.base.episodes]
    result = {
        "split": dataset.split,
        "episode_count": len(episode_ids),
        "episode_ids": episode_ids,
        "seeds": seeds,
        "window_count": len(dataset),
        "rgb_camera": dataset.camera,
        "policy_hz": dataset.timing.policy_hz,
    }
    if len(dataset):
        rows = [dataset._numeric_sample(i) for i in range(len(dataset))]
        actions = np.concatenate([row["action"] for row in rows])
        states = np.concatenate([row["agent_pos"] for row in rows])
        result.update(
            action_shape=list(rows[0]["action"].shape),
            agent_pos_shape=list(rows[0]["agent_pos"].shape),
            action_min=actions.min(axis=0).tolist(),
            action_max=actions.max(axis=0).tolist(),
            agent_pos_min=states.min(axis=0).tolist(),
            agent_pos_max=states.max(axis=0).tolist(),
            finite=bool(np.isfinite(actions).all() and np.isfinite(states).all()),
            rgb_streams_valid=all(
                dataset.camera in item["cameras"]
                and item["cameras"][dataset.camera]["camera_dir"] is not None
                and len(item["cameras"][dataset.camera]["rgb_timestamps"]) > 0
                for item in dataset.base.episodes),
        )
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="Audit episode splits and train-only numeric statistics")
    parser.add_argument("--config", required=True)
    args = parser.parse_args(argv)
    cfg = OmegaConf.load(args.config)
    reports = {}
    id_sets = {}
    for split in ("train", "validation", "test"):
        dataset = instantiate(cfg.task.dataset, split=split)
        reports[split] = _summary(dataset)
        id_sets[split] = set(reports[split]["episode_ids"])
    leakage = {
        "train_validation": sorted(id_sets["train"] & id_sets["validation"]),
        "train_test": sorted(id_sets["train"] & id_sets["test"]),
        "validation_test": sorted(id_sets["validation"] & id_sets["test"]),
    }
    if any(leakage.values()):
        raise RuntimeError(f"episode leakage detected: {leakage}")
    reports["leakage"] = leakage
    reports["normalizer_source"] = "train"
    if len(instantiate(cfg.task.dataset, split="train")):
        instantiate(cfg.task.dataset, split="train").get_normalizer()
        reports["train_normalizer_checked"] = True
    print(json.dumps(reports, indent=2, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
