"""CPU-only tests for pi0.5 physical-progress/intent diagnostics."""
import json

import numpy as np
import pytest

from force_bench.pi05.physical_progress_alignment import (
    _causal_indices,
    _load_expert_numeric,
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


def test_startup_fallback_is_limited_to_first_replan_and_one_cadence():
    physics = np.arange(1, 61, dtype=np.float64) / 60.0
    replans = np.asarray([0.0, 1 / 3, 2 / 3])
    indices, modes, offsets = _causal_indices(physics, replans)
    assert indices.tolist() == [0, 19, 39]
    assert modes.tolist() == [
        "startup_first_available", "causal_previous", "causal_previous"]
    np.testing.assert_allclose(offsets, [1 / 60, 0.0, 0.0], atol=1e-12)


def test_causal_alignment_never_uses_nearest_future_sample():
    physics = np.arange(1, 61, dtype=np.float64) / 60.0
    query = np.asarray([0.341])
    indices, modes, offsets = _causal_indices(physics, query)
    assert physics[indices[0]] <= query[0]
    assert physics[indices[0] + 1] > query[0]
    assert modes.tolist() == ["causal_previous"]
    assert offsets[0] <= 0.0


def test_noninitial_missing_history_and_large_startup_gap_fail():
    physics = np.arange(1, 61, dtype=np.float64) / 60.0
    with pytest.raises(ValueError, match="precedes"):
        _causal_indices(physics, np.asarray([1 / 60, 0.0]))
    late_physics = 1.0 + np.arange(60, dtype=np.float64) / 60.0
    with pytest.raises(ValueError, match="precedes"):
        _causal_indices(late_physics, np.asarray([0.0, 1.1]))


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
        "reference_schema": "synthetic",
        "physics_index": 0, "timestamp_s": timestamp,
        "expert_phase_index": -1, "expert_phase_name": None,
        "tool_relative_orientation_available": False,
        "legacy_object_metadata_loaded": False,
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


def test_legacy_expert_log_numeric_fields_map_without_object_metadata(
        tmp_path):
    path = tmp_path / "expert_log.npz"
    np.savez_compressed(
        path,
        t=np.asarray([0.0, 1.0]),
        q=np.asarray([-10.0, -9.0]),
        z=np.asarray([0.004, 0.003]),
        tcp_x=np.asarray([0.1, 0.2]),
        tcp_y=np.asarray([0.0, 0.1]),
        tcp_z=np.asarray([0.3, 0.4]),
        key_x=np.asarray([0.11, 0.23]),
        key_y=np.asarray([0.02, 0.14]),
        key_z=np.asarray([0.35, 0.46]),
        ph=np.asarray([2, 3], dtype=np.int64),
        phases=np.asarray(["turn", "return"], dtype=object),
        t_starts=np.asarray({"turn": 0.0}, dtype=object),
    )
    data = _load_expert_numeric(path)
    assert data["schema"] == "legacy_allen_key_expert_log"
    assert data["legacy_object_metadata_loaded"] is False
    assert data["tool_relative_orientation_available"] is False
    assert data["expert_phase_index"].tolist() == [2, 3]
    assert data["expert_phase_name"] is None
    np.testing.assert_allclose(
        data["tool_relative_to_tcp_translation"],
        [[0.01, 0.02, 0.05], [0.03, 0.04, 0.06]],
        atol=1.0e-12,
    )


def test_canonical_expert_reference_remains_supported(tmp_path):
    path = tmp_path / "physics_steps.npz"
    tcp = np.repeat(np.eye(4)[None], 2, axis=0)
    tool = tcp.copy()
    tool[:, :3, 3] = [[0.01, 0.02, 0.03], [0.04, 0.05, 0.06]]
    np.savez_compressed(
        path,
        timestamp=np.asarray([0.0, 1.0]),
        screw_angle_rad=np.asarray([0.0, 1.0]),
        screw_head_rise_m=np.asarray([0.004, 0.003]),
        tcp_world=tcp,
        allen_key_world=tool,
    )
    data = _load_expert_numeric(path)
    assert data["schema"] == "canonical_physics_steps"
    assert data["tool_relative_orientation_available"] is True
    np.testing.assert_allclose(
        data["tool_relative_to_tcp_translation"], tool[:, :3, 3])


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
        timestamp=np.asarray([1 / 60, 2 / 60]),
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
    first = loaded["replan_intent_alignment"][0]
    assert first["physics_alignment_mode"] == "startup_first_available"
    assert first["physics_timestamp"] == pytest.approx(1 / 60)
    assert first["physics_time_offset_s"] == pytest.approx(1 / 60)
    assert loaded["transition_intent"]["first_onset_replan"] is None
    assert loaded["failure_physical_state"]["expert_progress_match"][
        "reference_schema"] == "canonical_physics_steps"
    assert (rollout / "physical_progress_summary.txt").is_file()
    with np.load(rollout / "replans.npz", allow_pickle=False) as data:
        assert data["predicted_actions_10d"].shape == (1, 32, 10)
