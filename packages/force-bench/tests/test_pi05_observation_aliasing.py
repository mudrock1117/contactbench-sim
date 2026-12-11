from types import SimpleNamespace
import inspect
import json

import numpy as np
import pytest

from force_bench.pi05.audit_observation_aliasing import (
    _selected_indices,
    _validate_split,
    audit_observation_aliasing,
    extract_windows,
    observation_feature,
    rank_alias_pairs,
)
import force_bench.pi05.audit_observation_aliasing as audit_module


class _Episode:
    def __init__(self, phase, angle):
        self.arrays = {
            "ph": np.asarray(phase, dtype=np.int64),
            "q": np.asarray(angle, dtype=np.float64),
        }


class _Dataset:
    task = "tighten_screw_with_allen_key_from_table"
    split = "validation"
    policy_hz = 24

    def __init__(self, *, divergent=True):
        self.calls = []
        self.episode = _Episode([1, 7], [-10.0, -2.0])
        image = np.full((240, 320, 3), 127, dtype=np.uint8)
        state = np.zeros(10, dtype=np.float32)
        action_a = np.zeros((32, 10), dtype=np.float32)
        action_a[:, 9] = 0.01
        action_b = action_a.copy()
        if divergent:
            action_b[:, 0] = 0.01
            action_b[:, 9] = 0.04
        self.items = [
            {
                "wrist_rgb": image.copy(), "state": state.copy(),
                "actions": action_a, "timestamp": np.float64(1.0),
                "rgb_timestamp": np.float64(1.0),
            },
            {
                "wrist_rgb": image.copy(), "state": state.copy(),
                "actions": action_b, "timestamp": np.float64(2.0),
                "rgb_timestamp": np.float64(2.0),
            },
        ]

    def __len__(self):
        return len(self.items)

    def __getitem__(self, index):
        self.calls.append(("getitem", int(index)))
        return self.items[int(index)]

    def action_window_metadata(self, index):
        self.calls.append(("metadata", int(index)))
        index = int(index)
        base = {"episode_id": "episode_a"}
        window = SimpleNamespace(anchor_index=index)
        return base, self.episode, window


def test_main_constructs_contactbench_pi05_dataset():
    source = inspect.getsource(audit_module.main)
    assert "ContactBenchPi05Dataset(" in source
    assert "sample_action_window" not in source
    assert "searchsorted" not in source


def test_extract_uses_dataset_samples_and_metadata():
    dataset = _Dataset()
    rows = extract_windows(dataset, max_windows=0, seed=4)
    assert len(rows) == 2
    assert dataset.calls == [
        ("getitem", 0), ("metadata", 0),
        ("getitem", 1), ("metadata", 1)]
    assert rows[0]["actions"].shape == (32, 10)
    assert rows[1]["labels"] == {"phase": 7, "screw_angle_rad": -2.0}


def test_privileged_labels_do_not_enter_observation_feature():
    image = np.full((240, 320, 3), 85, dtype=np.uint8)
    state = np.arange(10, dtype=np.float32)
    visual_a, state_a = observation_feature(image, state)
    # Phase and screw angle are deliberately not accepted by the feature API.
    visual_b, state_b = observation_feature(image, state)
    np.testing.assert_array_equal(visual_a, visual_b)
    np.testing.assert_array_equal(state_a, state_b)
    assert "phase" not in inspect.signature(observation_feature).parameters
    assert "screw" not in inspect.signature(observation_feature).parameters


def test_identical_observation_divergent_future_is_alias_candidate():
    rows = extract_windows(_Dataset(), max_windows=0, seed=0)
    pairs, summary = rank_alias_pairs(rows, top_k=20)
    assert summary["candidate_pair_count"] == 1
    assert len(pairs) == 1
    pair = pairs[0]
    assert pair["visual_cosine_distance"] == pytest.approx(0.0)
    assert pair["state_l2_distance"] == pytest.approx(0.0)
    assert pair["future_xyz_divergence_mm"] == pytest.approx(10.0)
    assert pair["release_mismatch"] is True
    assert pair["phase_a"] != pair["phase_b"]


def test_window_selection_is_deterministic_for_fixed_seed():
    first = _selected_indices(100, 12, 23)
    second = _selected_indices(100, 12, 23)
    third = _selected_indices(100, 12, 24)
    np.testing.assert_array_equal(first, second)
    assert not np.array_equal(first, third)
    assert np.all(np.diff(first) > 0)


def test_report_is_strict_json_and_writes_pair_artifacts(tmp_path):
    report = audit_observation_aliasing(
        _Dataset(), tmp_path, max_windows=0, seed=9)
    assert report["number_of_windows"] == 2
    assert report["number_of_pairs_examined"] == 1
    assert report["protocol"]["privileged_labels_used_in_similarity"] is False
    path = tmp_path / "observation_aliasing_report.json"
    parsed = json.loads(path.read_text())
    assert parsed["strongest_alias_pair"]["release_mismatch"] is True
    assert (tmp_path / "top_alias_pairs.csv").is_file()
    assert (tmp_path / "pairs" / "alias_pair_01.png").is_file()
    json.dumps(report, allow_nan=False)


def test_sealed_test_split_is_rejected():
    assert _validate_split("train") == "train"
    assert _validate_split("validation") == "validation"
    with pytest.raises(ValueError, match="sealed test split"):
        _validate_split("test")
