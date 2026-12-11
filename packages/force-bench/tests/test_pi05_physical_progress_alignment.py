"""CPU-only tests for pi0.5 physical-progress/intent diagnostics."""
import json

import numpy as np
import pytest

from force_bench.pi05.physical_progress_alignment import (
    build_alignment,
    match_physical_progress,
    parse_expert_reference,
    summarize_h32_intent,
    write_alignment,
)


def _targets(z_values):
    targets = np.repeat(np.eye(4)[None], 32, axis=0)
    targets[:, 2, 3] = np.asarray(z_values)
    return targets


def test_h32_motion_and_gripper_intent_summary():
    widths = np.linspace(0.02, 0.04, 32)
    report = summarize_h32_intent(
        np.eye(4), _targets(np.linspace(0.001, 0.032, 32)),
        widths, 0.02)
    np.testing.assert_allclose(
        report["cumulative_abs_xyz_displacement_m"], [0.0, 0.0, 0.032])
    assert report["endpoint_z_displacement_m"] == pytest.approx(0.032)
    assert report["maximum_z_displacement_m"] == pytest.approx(0.032)
    assert report["minimum_z_displacement_m"] == pytest.approx(0.001)
    assert report["endpoint_distance_from_anchor_m"] == pytest.approx(0.032)
    assert report["gripper_opening_trend"] is True
    assert report["first_significant_gripper_open_index"] is not None
    assert report["sustained_retreat_like_displacement"] is True
    assert report["retreat_definition"]["direction_agnostic"] is True


def _replan(index, values):
    tool = np.eye(4)
    tool[:3, 3] = values[2:5]
    return {
        "replan_index": index,
        "screw_angle_rad": values[0],
        "screw_head_rise_m": values[1],
        "tool_relative_tcp": tool,
    }


def _expert(seed, split, timestamp, values):
    return {
        "seed": seed, "split": split, "source": f"seed{seed}.npz",
        "physics_index": 0, "timestamp_s": timestamp,
        "values": np.asarray(values, dtype=np.float64),
    }


def test_physical_progress_matching_uses_state_not_timestamp():
    expert = [
        _expert(26, "train", 50.0, [0.0, 0.0, 0.0, 0.0, 0.0]),
        _expert(34, "validation", 1.0, [2.0, 0.002, 0.01, 0.0, 0.0]),
    ]
    match = match_physical_progress(
        [_replan(7, np.asarray([2.0, 0.002, 0.01, 0.0, 0.0]))],
        expert)[0]
    assert match["reference_seed"] == 34
    assert match["reference_timestamp_s"] == 1.0
    assert match["matched_by"] == [
        "screw_angle_rad", "screw_head_rise_m",
        "tool_relative_tcp_translation_m"]


def test_repeated_physical_progress_is_reported_ambiguous():
    values = [1.0, 0.001, 0.01, 0.0, 0.0]
    expert = [
        _expert(26, "train", 1.0, values),
        _expert(27, "train", 20.0, values),
    ]
    match = match_physical_progress(
        [_replan(3, np.asarray(values))], expert)[0]
    assert match["ambiguous"] is True
    assert match["ambiguity_candidate_count"] == 2


def test_seed35_and_split_mislabel_are_rejected(tmp_path):
    with pytest.raises(ValueError, match="Seed26-34"):
        parse_expert_reference(f"35:validation:{tmp_path}")
    with pytest.raises(ValueError, match="declared train"):
        parse_expert_reference(f"26:validation:{tmp_path}")


def test_alignment_outputs_are_strict_json_and_pickle_free(tmp_path):
    rollout = tmp_path / "rollout"
    rollout.mkdir()
    actions = np.zeros((1, 32, 10), dtype=np.float32)
    actions[:, :, 3] = 1.0
    actions[:, :, 7] = 1.0
    targets = np.repeat(np.eye(4)[None, None], 32, axis=1)
    targets[:, :, 2, 3] = np.linspace(0.0, 0.01, 32)
    np.savez_compressed(
        rollout / "replans.npz",
        replan_index=np.asarray([0], np.int64),
        timestamp=np.asarray([0.0]),
        anchor_world=np.eye(4)[None],
        gripper_width_m=np.asarray([0.02]),
        predicted_actions_10d=actions,
        decoded_target_tcp_world=targets,
        decoded_gripper_width_m=np.linspace(0.02, 0.04, 32)[None],
    )
    poses = np.repeat(np.eye(4)[None], 2, axis=0)
    tool = poses.copy()
    tool[:, 0, 3] = 0.01
    np.savez_compressed(
        rollout / "physics_steps.npz",
        timestamp=np.asarray([0.0, 1 / 60]),
        screw_angle_rad=np.asarray([1.0, 1.01]),
        screw_head_rise_m=np.asarray([0.001, 0.001]),
        tcp_world=poses,
        allen_key_world=tool,
    )
    np.savez_compressed(
        rollout / "policy_steps.npz",
        action_success=np.asarray([False]),
        replan_index=np.asarray([0], np.int64),
    )
    expert_path = tmp_path / "expert.npz"
    np.savez_compressed(
        expert_path,
        timestamp=np.asarray([10.0]),
        screw_angle_rad=np.asarray([1.0]),
        screw_head_rise_m=np.asarray([0.001]),
        tcp_world=np.eye(4)[None],
        allen_key_world=tool[:1],
    )
    specification = parse_expert_reference(
        f"26:train:{expert_path}")
    report = build_alignment(rollout, [specification])
    write_alignment(rollout, report)
    loaded = json.loads(
        (rollout / "physical_progress_alignment.json").read_text())
    assert loaded["failure_replan_index"] == 0
    assert loaded["matching_uses_raw_timestamp"] is False
    assert (rollout / "physical_progress_summary.txt").is_file()
    with np.load(rollout / "replans.npz", allow_pickle=False) as data:
        assert data["predicted_actions_10d"].shape == (1, 32, 10)
