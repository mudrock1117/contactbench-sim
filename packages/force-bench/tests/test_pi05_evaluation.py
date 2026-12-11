"""CPU-only contracts for full pi0.5 validation evaluation."""
from types import SimpleNamespace

import json
import numpy as np
import pytest

from force_bench.pi05.official_evaluate import (
    ACTION_HORIZON,
    action_errors,
    build_reports,
    evaluate_dataset,
    write_reports,
)
from force_bench.robot.eef_action import (
    decode_relative_eef,
    encode_relative_eef,
    rotation_matrix_to_6d,
)


_IDENTITY_6D = rotation_matrix_to_6d(np.eye(3))


def _actions(x=0.0):
    result = np.zeros((ACTION_HORIZON, 10), dtype=np.float32)
    result[:, 0] = x
    result[:, 3:9] = _IDENTITY_6D
    result[:, 9] = 0.03
    return result


class _Policy:
    def __init__(self, invalid=None):
        self.seed = None
        self.invalid = invalid
        self.calls = 0

    def set_seed(self, seed):
        self.seed = int(seed)

    def infer(self, observation):
        assert set(observation) == {"wrist_rgb", "state", "prompt"}
        self.calls += 1
        if self.invalid == "shape":
            return {"actions": np.zeros((31, 10), np.float32)}
        if self.invalid == "finite":
            value = _actions()
            value[0, 0] = np.nan
            return {"actions": value}
        rng = np.random.default_rng(self.seed + self.calls)
        result = _actions()
        result[:, 0] += rng.normal(0.0, 1e-5, ACTION_HORIZON)
        return {"actions": result}


class _Episode:
    def __init__(self, episode_id, seed):
        self.metadata = {"episode_id": episode_id, "seed": seed}


class _Dataset:
    split = "validation"

    def __init__(self, count=3):
        episode = _Episode("validation_seed34", 34)
        self.episodes = {episode.metadata["episode_id"]: episode}
        self.base = SimpleNamespace(
            samples=[(0, index) for index in range(count)],
            episodes=[{"episode": episode}],
        )
        self.items = []
        for index in range(count):
            timestamp = index / 24.0
            self.items.append({
                "wrist_rgb": np.zeros((240, 320, 3), np.uint8),
                "state": np.r_[
                    np.zeros(3), _IDENTITY_6D, 0.03
                ].astype(np.float32),
                "actions": _actions(),
                "prompt": "tighten the screw with the Allen key.",
                "timestamp": np.float64(timestamp),
                "rgb_timestamp": np.float64(timestamp),
                "rgb_age_s": np.float64(0.0),
            })

    def __len__(self):
        return len(self.items)

    def __getitem__(self, index):
        return self.items[index]


def test_physical_action_errors_use_mm_and_so3_geodesic():
    expert = _actions()
    predicted = expert.copy()
    predicted[:, 0] += 0.001
    predicted[:, 9] += 0.002
    rotation = np.array([
        [0.0, -1.0, 0.0],
        [1.0, 0.0, 0.0],
        [0.0, 0.0, 1.0],
    ])
    predicted[:, 3:9] = rotation_matrix_to_6d(rotation)
    errors = action_errors(predicted, expert)
    np.testing.assert_allclose(errors["xyz_mm"], 1.0)
    np.testing.assert_allclose(errors["rotation_deg"], 90.0)
    # Float32 action widths can introduce sub-micrometre rounding in mm.
    np.testing.assert_allclose(
        errors["gripper_mm"],
        2.0,
        rtol=0.0,
        atol=1e-5,
    )


def test_complete_validation_iteration_and_overlapping_slot_accounting():
    dataset = _Dataset(3)
    policy = _Policy()
    evaluation = evaluate_dataset(
        policy, dataset, random_seed=7, progress_every=0)
    summary, episodes, horizon = build_reports(
        evaluation, metadata={"split": "validation"})
    assert policy.calls == len(dataset)
    assert summary["window_count"] == 3
    assert summary["valid_prediction_count"] == 3
    assert summary["failed_prediction_count"] == 0
    assert summary["action_slot_count"] == 3 * 32
    assert summary["action_slots_are_overlapping_windows"] is True
    assert list(episodes) == ["validation_seed34"]
    assert len(horizon) == 32
    assert all(row["action_slot_count"] == 3 for row in horizon)


@pytest.mark.parametrize("invalid", ["shape", "finite"])
def test_prediction_contract_failures_are_reported_not_silently_skipped(invalid):
    evaluation = evaluate_dataset(
        _Policy(invalid), _Dataset(2), random_seed=0, progress_every=0)
    assert len(evaluation["failures"]) == 2
    assert evaluation["windows"] == []
    summary, _, _ = build_reports(
        evaluation, metadata={"split": "validation"})
    assert summary["failed_prediction_count"] == 2
    assert summary["valid_prediction_count"] == 0


def test_seeded_mock_policy_is_reproducible():
    first = evaluate_dataset(
        _Policy(), _Dataset(2), random_seed=11, progress_every=0)
    second = evaluate_dataset(
        _Policy(), _Dataset(2), random_seed=11, progress_every=0)
    assert first["rng_method"] == "policy.set_seed"
    for left, right in zip(first["metrics"], second["metrics"]):
        np.testing.assert_array_equal(left["absolute"], right["absolute"])


def test_rgb_causality_is_strictly_enforced():
    dataset = _Dataset(1)
    dataset.items[0]["rgb_timestamp"] = np.float64(0.01)
    with pytest.raises(RuntimeError, match="future wrist RGB"):
        evaluate_dataset(_Policy(), dataset, progress_every=0)


def test_report_files_are_strict_json_and_csv(tmp_path):
    evaluation = evaluate_dataset(
        _Policy(), _Dataset(1), random_seed=0, progress_every=0)
    summary, episodes, horizon = build_reports(
        evaluation, metadata={"split": "validation"})
    write_reports(tmp_path, summary, episodes, horizon, evaluation["windows"])
    assert json.loads((tmp_path / "summary.json").read_text())[
        "split"] == "validation"
    assert (tmp_path / "per_episode.json").is_file()
    assert (tmp_path / "per_horizon.csv").is_file()
    assert (tmp_path / "per_window.csv").is_file()


def test_fixed_anchor_round_trip_does_not_reanchor_each_action():
    anchor = np.eye(4)
    anchor[0, 3] = 0.2
    target_a = anchor.copy()
    target_b = anchor.copy()
    target_a[1, 3] += 0.01
    target_b[1, 3] += 0.02
    action_a = encode_relative_eef(anchor, target_a, 0.03)
    action_b = encode_relative_eef(anchor, target_b, 0.04)
    decoded_a, width_a = decode_relative_eef(anchor, action_a)
    decoded_b, width_b = decode_relative_eef(anchor, action_b)
    np.testing.assert_allclose(decoded_a, target_a, atol=1e-7)
    np.testing.assert_allclose(decoded_b, target_b, atol=1e-7)
    assert width_a == pytest.approx(0.03)
    assert width_b == pytest.approx(0.04)


def test_evaluator_rejects_train_and_sealed_test_identity():
    train = _Dataset(1)
    train.split = "train"
    with pytest.raises(ValueError, match="validation split"):
        evaluate_dataset(_Policy(), train, progress_every=0)

    sealed = _Dataset(1)
    episode = next(iter(sealed.episodes.values()))
    episode.metadata["seed"] = 35
    with pytest.raises(ValueError, match="seed35"):
        evaluate_dataset(_Policy(), sealed, progress_every=0)
