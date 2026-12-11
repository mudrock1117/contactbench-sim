"""CPU-only contracts for pi0.5 key-stage offline evaluation."""
from types import SimpleNamespace

import json
import numpy as np
import pytest

from force_bench.pi05.phase_evaluation import (
    PHASES,
    _phase_horizon_metrics,
    _static_metrics,
    build_phase_metrics,
    save_phase_outputs,
    select_phase_windows,
)
from force_bench.robot.eef_action import encode_relative_eef


def _action(translation=(0.0, 0.0, 0.0), width=0.03):
    anchor = np.eye(4)
    target = np.eye(4)
    target[:3, 3] = translation
    return encode_relative_eef(anchor, target, width)


def _world_targets(actions):
    result = np.repeat(np.eye(4)[None], len(actions), axis=0)
    result[:, :3, 3] = actions[:, :3]
    return result


class _Episode:
    def __init__(self, seed=34):
        count = 73 * 60
        self.metadata = {"episode_id": f"seed{seed}", "seed": seed}
        self.arrays = {
            "timestamps": np.arange(count + 1, dtype=np.float64) / 60.0,
            "action_anchor_tcp_pose_world_xyzw": np.tile(
                np.asarray([0, 0, 0, 0, 0, 0, 1], np.float64), (count, 1)),
            "action_tcp_target_world_xyzw": np.tile(
                np.asarray([0, 0, 0, 0, 0, 0, 1], np.float64), (count, 1)),
        }

    def __getitem__(self, key):
        return self.arrays[key]


class _PhaseDataset:
    split = "validation"
    policy_hz = 24

    def __init__(self, timestamps, seed=34):
        episode = _Episode(seed)
        ticks = np.asarray(timestamps, dtype=np.float64)
        self.base = SimpleNamespace(
            samples=[(0, index) for index in range(len(ticks))],
            episodes=[{"episode": episode, "policy_ticks": ticks}],
        )
        self.episodes = {episode.metadata["episode_id"]: episode}

    def __len__(self):
        return len(self.base.samples)


def _record(name="final_3s_static"):
    expert = np.stack([_action(width=0.02) for _ in range(32)])
    predicted = expert.copy()
    predicted[:, 2] = np.linspace(0.001, 0.032, 32)
    predicted[:, 9] = 0.031
    return {
        "phase_id": len(PHASES) - 1,
        "phase_name": name,
        "dataset_index": 1,
        "policy_tick": 1,
        "timestamp": 71.0,
        "rgb_timestamp": 71.0,
        "episode_id": "seed34",
        "seed": 34,
        "source_indices": np.arange(32),
        "expert_actions": expert,
        "predicted_actions": predicted,
        "anchor_world": np.eye(4),
        "fixed_expert_target_world": np.eye(4),
        "expert_targets_world": _world_targets(expert),
        "predicted_targets_world": _world_targets(predicted),
    }


def test_phase_sampling_uses_requested_intervals_and_short_final_interval():
    dataset = _PhaseDataset([
        0.0, 1.0, 4.0, 6.0, 19.0, 21.0, 39.0,
        41.0, 61.0, 63.0, 67.0, 69.0, 70.0, 71.0,
    ])
    selected = select_phase_windows(dataset, maximum=32)
    grouped = {
        name: [row["timestamp"] for row in selected
               if row["phase_name"] == name]
        for name, _, _ in PHASES
    }
    assert grouped["approach_initial_insertion_0_5s"] == [0.0, 1.0, 4.0]
    assert grouped["extraction_return_62_68s"] == [63.0, 67.0]
    assert grouped["return_release_transition_68_72s"] == [69.0, 70.0, 71.0]
    # Episode end is 73 s; only valid windows in [70,73] are selected.
    assert grouped["final_3s_static"] == [70.0, 71.0]


def test_uniform_phase_sampling_is_bounded_and_reproducible():
    dataset = _PhaseDataset(np.linspace(5.0, 19.9, 100))
    first = select_phase_windows(dataset, maximum=32)
    second = select_phase_windows(dataset, maximum=32)
    early_first = [
        row["dataset_index"] for row in first
        if row["phase_name"] == "early_repeated_tightening_5_20s"]
    early_second = [
        row["dataset_index"] for row in second
        if row["phase_name"] == "early_repeated_tightening_5_20s"]
    assert len(early_first) == 32
    assert early_first == early_second
    assert len(set(early_first)) == 32


def test_phase_sampling_rejects_test_split_and_seed35():
    test = _PhaseDataset([0.0], seed=34)
    test.split = "test"
    with pytest.raises(ValueError, match="train or validation"):
        select_phase_windows(test)
    sealed = _PhaseDataset([0.0], seed=35)
    with pytest.raises(ValueError, match="seed35"):
        select_phase_windows(sealed)


def test_release_counts_and_signed_world_z_error():
    record = _record()
    values = _phase_horizon_metrics([record], 8, 0.02916)
    assert values["predicted_early_release_count"] == 8
    assert values["predicted_missed_release_count"] == 0
    assert values["expert_release_slot_count"] == 0
    assert values["predicted_release_slot_count"] == 8
    assert values["signed_world_z_error_mm"]["mean"] > 0.0
    assert values["predicted_gripper_width_mm"]["mean"] == pytest.approx(31.0)
    assert values["expert_gripper_width_mm"]["mean"] == pytest.approx(20.0)


def test_static_metrics_separate_anchor_offset_from_internal_motion():
    values = _static_metrics([_record()])
    assert values["expert_anchor_to_fixed_target_position_mm"]["max"] == 0.0
    assert values["expert_relative_translation_norm_mm"]["max"] == 0.0
    assert values["predicted_signed_world_displacement_mm"]["z"]["min"] > 0.0
    assert values["predicted_positive_z_slot_fraction"] == 1.0
    assert values["predicted_internal_travel_mm"]["max"] > 0.0
    assert values["predicted_sequence_endpoint_motion_mm"]["max"] > 0.0


def test_phase_outputs_preserve_indices_actions_anchors_and_world_targets(tmp_path):
    record = _record()
    evaluation = {
        "records": [record],
        "rng_method": "jax.random.key",
        "elapsed_s": 1.0,
    }
    metrics = build_phase_metrics(
        evaluation,
        metadata={
            "checkpoint": "/checkpoint/39999",
            "split": "validation",
            "sampling_protocol": "causal_v2_tolerant",
        },
        release_width_m=0.02916,
    )
    save_phase_outputs(tmp_path, evaluation, metrics)
    with np.load(tmp_path / "phase_windows.npz", allow_pickle=False) as data:
        assert data["dataset_index"].tolist() == [1]
        np.testing.assert_array_equal(
            data["rgb_timestamp"],
            np.asarray([record["rgb_timestamp"]], dtype=np.float64),
        )
        assert data["seed"].tolist() == [34]
        assert data["expert_actions"].shape == (1, 32, 10)
        assert data["predicted_actions"].shape == (1, 32, 10)
        assert data["anchor_world"].shape == (1, 4, 4)
        assert data["expert_targets_world"].shape == (1, 32, 4, 4)
        assert data["predicted_targets_world"].shape == (1, 32, 4, 4)
    report = json.loads((tmp_path / "phase_metrics.json").read_text())
    assert report["split"] == "validation"
    assert report["phase_groups_are_diagnostic_not_expert_labels"] is True
    assert (tmp_path / "phase_summary.txt").is_file()


@pytest.mark.parametrize("horizon", [8, 16, 32])
def test_each_horizon_uses_exact_real_action_count(horizon):
    values = _phase_horizon_metrics([_record()], horizon, 0.02916)
    assert values["action_slot_count"] == horizon
    assert values["predicted_early_release_count"] == horizon
    assert values["predicted_missed_release_count"] == 0


def test_multiple_real_records_aggregate_h8_h16_h32_with_execution_h8():
    first = _record()
    second = _record()
    second["dataset_index"] = 2
    second["policy_tick"] = 2
    evaluation = {
        "records": [first, second],
        "rng_method": "jax.random.key",
        "elapsed_s": 1.0,
    }
    metrics = build_phase_metrics(
        evaluation,
        metadata={
            "checkpoint": "/checkpoint/39999",
            "split": "validation",
            "sampling_protocol": "causal_v2_tolerant",
            "prediction_horizon": 32,
            "execution_horizon": 8,
        },
        release_width_m=0.02916,
    )
    horizons = metrics["phases"]["final_3s_static"]["horizons"]
    assert horizons["8"]["action_slot_count"] == 16
    assert horizons["16"]["action_slot_count"] == 32
    assert horizons["32"]["action_slot_count"] == 64


def test_incomplete_phase_record_action_chunk_still_fails_fast():
    record = _record()
    record["expert_actions"] = record["expert_actions"][:16]
    with pytest.raises(ValueError, match=r"complete \[32,10\]"):
        _phase_horizon_metrics([record], 8, 0.02916)


def test_official_full_chunk_error_contract_remains_32_steps():
    from force_bench.pi05.official_evaluate import action_errors

    with pytest.raises(ValueError, match=r"\[32,10\]"):
        action_errors(
            np.zeros((8, 10), np.float32),
            np.zeros((8, 10), np.float32),
        )
