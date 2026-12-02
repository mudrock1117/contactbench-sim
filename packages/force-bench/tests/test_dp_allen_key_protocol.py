"""E1-DP1 episode split and Allen Key protocol regression tests."""
import inspect
import json
from pathlib import Path

import pytest

from force_bench.dp.official_dataset import (
    ContactBenchOfficialDPDataset, resolve_episode_splits)


TASK = "tighten_screw_with_allen_key_from_table"


def _episode(root, name, seed, success=True):
    path = root / name
    path.mkdir()
    (path / "episode.npz").write_bytes(b"fixture")
    (path / "metadata.json").write_text(json.dumps({
        "episode_id": name, "seed": seed, "task": TASK,
        "outcome": {"success": success, "status": "success" if success else "failed"},
    }))
    return path


def _manifest(path, rows):
    path.write_text(json.dumps({
        "version": 1, "task": TASK, "splits": rows,
    }))
    return path


def test_explicit_manifest_is_episode_disjoint(tmp_path):
    train = _episode(tmp_path, "train_ep", 1)
    val = _episode(tmp_path, "val_ep", 2)
    manifest = _manifest(tmp_path / "split.json", {
        "train": [{"path": train.name, "episode_id": train.name, "seed": 1}],
        "validation": [{"path": val.name, "episode_id": val.name, "seed": 2}],
        "test": [],
    })
    splits = resolve_episode_splits(tmp_path, manifest)
    assert splits == {"train": [train.resolve()],
                      "validation": [val.resolve()], "test": []}


@pytest.mark.parametrize("mutation,match", [
    ("seed", "seed does not match"),
    ("failed", "failed or unvalidated"),
    ("duplicate", "duplicate episode_id"),
    ("path", "incomplete"),
])
def test_manifest_rejects_invalid_episode_contract(tmp_path, mutation, match):
    ep = _episode(tmp_path, "ep", 7, success=mutation != "failed")
    entry = {"path": ep.name, "episode_id": ep.name, "seed": 7}
    if mutation == "seed":
        entry["seed"] = 8
    rows = {"train": [entry], "validation": [], "test": []}
    if mutation == "duplicate":
        rows["validation"] = [dict(entry)]
    if mutation == "path":
        entry["path"] = "missing"
    manifest = _manifest(tmp_path / "split.json", rows)
    with pytest.raises(ValueError, match=match):
        resolve_episode_splits(tmp_path, manifest)


def test_legacy_split_is_by_episode_and_zero_ratio_has_no_fake_validation(tmp_path):
    paths = [_episode(tmp_path, f"ep{i}", i) for i in range(4)]
    zero = resolve_episode_splits(tmp_path, val_ratio=0.0)
    assert set(zero["train"]) == set(paths)
    assert zero["validation"] == []
    split1 = resolve_episode_splits(tmp_path, val_ratio=0.25, seed=3)
    split2 = resolve_episode_splits(tmp_path, val_ratio=0.25, seed=3)
    assert split1 == split2
    assert not (set(split1["train"]) & set(split1["validation"]))


def test_numeric_statistics_path_does_not_call_rgb_getitem():
    normalizer_source = inspect.getsource(
        ContactBenchOfficialDPDataset.get_normalizer)
    actions_source = inspect.getsource(
        ContactBenchOfficialDPDataset.get_all_actions)
    assert "_numeric_sample" in normalizer_source
    assert "_numeric_sample" in actions_source
    assert "self[i]" not in normalizer_source
    assert "self[i]" not in actions_source


def test_allen_key_configs_preserve_official_dp_contract():
    import yaml
    root = Path(__file__).resolve().parents[3]
    config_root = root / "packages/force-bench/config/dp"
    for name in ("allen_key_smoke.yaml", "allen_key_paper.yaml"):
        cfg = yaml.safe_load((config_root / name).read_text())
        assert cfg["task_name"] == TASK
        assert cfg["horizon"] == 16
        assert cfg["n_obs_steps"] == 2
        assert cfg["n_action_steps"] == 8
        assert cfg["shape_meta"]["action"]["shape"] == [10]
        assert cfg["task"]["dataset"]["split"] == "train"
        assert cfg["task"]["dataset"]["policy_hz"] == 12
        assert cfg["contactbench_contract"]["camera"] == "wrist"
    smoke = yaml.safe_load((config_root / "allen_key_smoke.yaml").read_text())
    assert smoke["dataloader"]["batch_size"] == 4
    assert smoke["training"]["num_epochs"] == 1
    assert smoke["training"]["max_train_steps"] == 100
    paper = yaml.safe_load((config_root / "allen_key_paper.yaml").read_text())
    assert paper["dataloader"]["batch_size"] == 64
    assert paper["training"]["num_epochs"] == 501
    assert paper["training"]["lr_warmup_steps"] == 500


def test_validation_dataset_cannot_fit_normalizer():
    dataset = object.__new__(ContactBenchOfficialDPDataset)
    dataset.split = "validation"
    with pytest.raises(ValueError, match="train split"):
        dataset.get_normalizer()


def test_full_sample_reuses_exact_numeric_conversion(monkeypatch):
    import numpy as np
    dataset = object.__new__(ContactBenchOfficialDPDataset)
    numeric = {
        "episode_id": "ep", "timestamp": np.array([0.0, 1.0]),
        "agent_pos": np.zeros((2, 10), dtype=np.float32),
        "action": np.zeros((16, 10), dtype=np.float32),
    }
    class Base:
        def __getitem__(self, index):
            return {
                "episode_id": "ep", "timestamp": np.array([0.0, 1.0]),
                "rgb": np.zeros((2, 3, 240, 320), dtype=np.uint8),
            }
    dataset.base = Base()
    monkeypatch.setattr(dataset, "_numeric_sample", lambda index: numeric)
    item = dataset[0]
    assert tuple(item["obs"]["agent_pos"].shape) == (2, 10)
    assert tuple(item["action"].shape) == (16, 10)
    assert tuple(item["obs"]["wrist_rgb"].shape) == (2, 3, 240, 320)
