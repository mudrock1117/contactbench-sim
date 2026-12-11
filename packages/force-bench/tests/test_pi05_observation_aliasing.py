from types import SimpleNamespace
import inspect
import json

import numpy as np
import pytest

from force_bench.pi05.audit_observation_aliasing import (
    _candidate_pairs,
    _expert_labels_at,
    _selected_indices,
    _validate_split,
    cycle_indices_from_phases,
    load_expert_report_labels,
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
    assert rows[1]["labels"]["phase_id"] == 7
    assert rows[1]["labels"]["screw_angle_rad"] == -2.0
    assert rows[1]["labels"]["cycle_index"] is None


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
    assert pair["phase_a"] is None\n    assert pair["phase_b"] is None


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


def test_expert_log_timestamp_alignment_and_progress(tmp_path):
    episode_path = tmp_path / "seed_34"
    artifact = (
        episode_path / "artifacts" / "appendix_tasks"
        / "tighten_screw_with_allen_key_from_table")
    artifact.mkdir(parents=True)
    np.savez_compressed(
        artifact / "expert_log.npz",
        t=np.asarray([0.0, 1.0, 2.0]),
        q=np.asarray([-10.0, -9.0, -8.0]),
        ph=np.asarray([0, 1, 2], dtype=np.int64),
        phases=np.asarray(["hold", "align", "turn"], dtype=object),
        t_starts=np.asarray([0.0, 1.0, 2.0], dtype=object))
    episode = SimpleNamespace(
        path=episode_path, metadata={"seed": 34}, arrays={})
    reference = load_expert_report_labels(episode)
    labels = _expert_labels_at(reference, 1.4)
    assert labels["phase"] == "align"
    assert labels["phase_id"] == 1
    assert labels["cycle_index"] == 0
    assert labels["screw_angle_rad"] == -9.0
    assert labels["screw_progress_rad"] == 1.0
    assert labels["expert_timestamp_s"] == 1.0


def test_cycle_indexing_is_deterministic():
    names = [
        "hold", "align", "insert", "turn", "unwind", "liftout", "back",
        "reinsert"]
    ids = np.asarray([0, 1, 2, 3, 4, 5, 6, 1, 7, 3, 4, 5, 6])
    first = cycle_indices_from_phases(ids, names)
    second = cycle_indices_from_phases(ids, names)
    np.testing.assert_array_equal(first, second)
    np.testing.assert_array_equal(first[1:7], np.zeros(6, dtype=np.int64))
    np.testing.assert_array_equal(first[7:], np.ones(6, dtype=np.int64))


def _candidate_row(timestamp, cycle, *, phase="turn", action_offset=0.0):
    visual = np.zeros(300, dtype=np.float32)
    visual[0] = 1.0
    actions = np.zeros((32, 10), dtype=np.float32)
    actions[:, 0] = action_offset
    actions[:, 9] = 0.01 if action_offset == 0.0 else 0.04
    return {
        "dataset_index": int(round(timestamp * 10)),
        "episode_id": "episode_a",
        "timestamp_s": float(timestamp),
        "rgb_timestamp_s": float(timestamp),
        "visual": visual,
        "state": np.zeros(10, dtype=np.float32),
        "actions": actions,
        "labels": {
            "phase": phase, "phase_id": 4, "cycle_index": cycle,
            "screw_angle_rad": -10.0 + timestamp,
            "screw_progress_rad": timestamp,
            "expert_timestamp_s": timestamp,
        },
    }


def test_long_horizon_search_filters_before_neighbor_selection():
    # Eight locally identical observations would fill the legacy 8-NN set.
    rows = [_candidate_row(index / 10.0, 0) for index in range(8)]
    rows.append(_candidate_row(10.0, 1, action_offset=0.01))
    pairs = _candidate_pairs(rows, min_pair_separation_s=5.0)
    assert (0, 8) in pairs
    assert all(
        abs(rows[left]["timestamp_s"] - rows[right]["timestamp_s"]) >= 5.0
        for left, right in pairs)


def test_cross_cycle_alias_and_privileged_labels_do_not_change_distance():
    a = _candidate_row(0.0, 0)
    b = _candidate_row(6.0, 1, action_offset=0.01)
    pairs, summary = rank_alias_pairs(
        [a, b], top_k=20, min_pair_separation_s=5.0)
    assert len(pairs) == 1
    assert pairs[0]["visual_cosine_distance"] == pytest.approx(0.0)
    assert pairs[0]["state_l2_distance"] == pytest.approx(0.0)
    assert pairs[0]["cross_cycle"] is True
    assert pairs[0]["same_phase"] is True
    assert pairs[0]["time_separation_s"] == 6.0
    assert summary["cross_cycle_pairs_examined"] == 1
    assert summary["strongest_cross_cycle_alias_pair"] == pairs[0]

    # Arbitrary privileged relabeling changes eligibility/reporting only.
    b["labels"].update(
        phase="liftout", cycle_index=99, screw_angle_rad=123.0,
        screw_progress_rad=456.0)
    relabeled, _ = rank_alias_pairs(
        [a, b], top_k=20, min_pair_separation_s=5.0)
    assert relabeled[0]["visual_cosine_distance"] == pytest.approx(
        pairs[0]["visual_cosine_distance"])
    assert relabeled[0]["state_l2_distance"] == pytest.approx(
        pairs[0]["state_l2_distance"])


def test_minimum_pair_separation_excludes_local_pair():
    rows = [_candidate_row(0.0, 0), _candidate_row(1.0, 1)]
    pairs, summary = rank_alias_pairs(
        rows, min_pair_separation_s=5.0)
    assert pairs == []
    assert summary["candidate_pair_count"] == 0


def test_seed35_expert_labels_rejected_before_file_read(tmp_path):
    episode = SimpleNamespace(
        path=tmp_path / "does_not_exist",
        metadata={"seed": 35}, arrays={})
    with pytest.raises(ValueError, match="Seed35 is sealed"):
        load_expert_report_labels(episode)
