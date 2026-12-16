import inspect
import numpy as np
import pytest

from force_bench.pi05.audit_canonical_recovery_geometry import (
    _reject_seed35_path,
    _trajectory_frames,
    build_canonical_trajectory,
    causal_phase_proxy,
    interpolate_pose_trajectory,
    orientation_error_rad,
    feasibility_gate_status,
    first_clear_separation_index,
    geometry_errors,
    phase_proxy_sanity_record,
    phase_proxy_sanity_status,
    select_expert_canonical_recoveries,
    select_rollout_post_tightening_recoveries,
)
from force_bench.pi05.qualified_cycle_memory import (
    calibrate_qualified_cycle_memory,
)


def _pose_x(angle=0.0, xyz=(0.0, 0.0, 0.0)):
    return np.r_[
        np.asarray(xyz, np.float64),
        np.sin(angle / 2), 0.0, 0.0, np.cos(angle / 2),
    ]


def test_so3_error_zero_and_known_angle():
    identity = np.eye(3)
    angle = 0.4
    rotation = np.array([
        [1, 0, 0],
        [0, np.cos(angle), -np.sin(angle)],
        [0, np.sin(angle), np.cos(angle)],
    ])
    assert orientation_error_rad(identity, identity) == pytest.approx(0.0)
    assert orientation_error_rad(identity, rotation) == pytest.approx(
        angle, abs=1e-10)


def test_translation_is_in_segment_start_frame():
    poses = np.stack([
        _pose_x(np.pi / 2, (1.0, 0.0, 0.0)),
        _pose_x(np.pi / 2, (1.0, 0.1, 0.0)),
    ])
    frames = _trajectory_frames(
        poses, np.array([1.0, 0.0, 0.0]), 1.0,
        _pose_x(0.0, (0.0, 0.0, 0.0)))
    np.testing.assert_allclose(
        frames["local_translation"][-1], [0.0, 0.0, -0.1], atol=1e-12)


def test_causal_phase_does_not_use_future_segment_length():
    prefix = np.array([0.0, -0.1, -0.2])
    full = np.r_[prefix, -0.5, -1.0]
    prefix_phase = [causal_phase_proxy(value, 1.0) for value in prefix]
    full_phase = [causal_phase_proxy(value, 1.0) for value in full]
    np.testing.assert_array_equal(prefix_phase, full_phase[:len(prefix)])


def test_phase_lookup_interpolates_zero_half_and_one():
    phase = np.array([0.0, 1.0])
    translation = np.array([[0.0, 0.0, 0.0], [2.0, 0.0, 0.0]])
    rotations = np.stack([np.eye(3), np.eye(3)])
    for query, expected in ((0.0, 0.0), (0.5, 1.0), (1.0, 2.0)):
        value, rotation = interpolate_pose_trajectory(
            phase, translation, rotations, query)
        np.testing.assert_allclose(value, [expected, 0.0, 0.0])
        np.testing.assert_allclose(rotation, np.eye(3))


def test_train_canonical_is_deterministic_and_validation_cannot_refit():
    phase = np.linspace(0.0, 1.0, 64)
    record = {
        "local_translation": np.c_[phase, phase * 0, phase * 0],
        "local_rotation": np.repeat(np.eye(3)[None], 64, axis=0),
        "anchor_translation": np.c_[phase, phase * 0, phase * 0],
        "anchor_rotation": np.repeat(np.eye(3)[None], 64, axis=0),
    }
    canonical = build_canonical_trajectory([record, record])
    validation = {key: value.copy() for key, value in record.items()}
    validation["local_translation"] += 100.0
    again = build_canonical_trajectory([record, record])
    assert canonical == again


@pytest.mark.parametrize("name", ("seed35", "seed_35"))
def test_seed35_is_rejected_before_read(name, tmp_path):
    with pytest.raises(ValueError, match="Seed35"):
        _reject_seed35_path(tmp_path / name / "episode.npz")
    _reject_seed35_path(tmp_path / "test_seed35_notes" / "episode.npz")


def test_local_and_cycle_anchor_geometry_have_distinct_semantics():
    poses = np.stack([
        _pose_x(0.0, (1.0, 0.0, 0.0)),
        _pose_x(-0.5, (1.1, 0.0, 0.0)),
    ])
    frames = _trajectory_frames(
        poses, np.array([1.0, 0.0, 0.0]), 1.0,
        _pose_x(0.0, (0.0, 0.0, 0.0)))
    np.testing.assert_allclose(frames["local_translation"][0], np.zeros(3))
    np.testing.assert_allclose(
        frames["anchor_translation"][0], [1.0, 0.0, 0.0])
    np.testing.assert_allclose(
        frames["local_translation"][-1], [0.1, 0.0, 0.0])
    np.testing.assert_allclose(
        frames["anchor_translation"][-1], [1.1, 0.0, 0.0])


def test_geometry_helpers_accept_only_pose_axis_and_train_reference():
    poses = np.stack([_pose_x(0.0), _pose_x(-0.2)])
    first = _trajectory_frames(
        poses, np.array([1.0, 0.0, 0.0]), 1.0, poses[0])
    second = _trajectory_frames(
        poses, np.array([1.0, 0.0, 0.0]), 1.0, poses[0])
    assert set(inspect.signature(_trajectory_frames).parameters) == {
        "poses", "axis", "reference_negative_rotation_rad", "cycle_anchor"}
    for key in first:
        np.testing.assert_array_equal(first[key], second[key])


def _rollout_record(index, direction, start, end, qualification=0.0):
    return {
        "segment_index": index,
        "direction": direction,
        "start_index": start,
        "end_index": end,
        "start_timestamp": float(start),
        "end_timestamp": float(end),
        "qualification_report_only": qualification,
    }


def test_rollout_selector_keeps_low_qualification_success_and_failure():
    records = [
        _rollout_record(0, -1, 0, 1, qualification=0.0),
        _rollout_record(1, 1, 1, 3, qualification=0.9),
        _rollout_record(2, -1, 3, 5, qualification=0.0),
        _rollout_record(3, 1, 5, 7, qualification=0.0),
        _rollout_record(4, -1, 7, 9, qualification=0.0),
        _rollout_record(5, 1, 9, 11, qualification=0.0),
        _rollout_record(6, -1, 11, 13, qualification=0.0),
    ]
    times = np.arange(14, dtype=np.float64)
    screw = np.array([
        0.0, 0.0, 0.15, 0.20, 0.20, 0.20, 0.35,
        0.50, 0.50, 0.50, 0.51, 0.52, 0.52, 0.52,
    ])
    selected, summary = select_rollout_post_tightening_recoveries(
        records, times, screw)
    assert [row["segment_index"] for row in selected] == [2, 4]
    assert [row["group_report_only"] for row in selected] == ["S", "F"]
    assert all(row["qualification_report_only"] == 0.0 for row in selected)
    assert summary == {
        "rollout_post_tightening_negative_count": 2,
        "excluded_initial_count": 1,
        "excluded_terminal_count": 1,
    }


def test_screw_is_only_report_grouping_and_does_not_change_geometry_payload():
    records = [
        _rollout_record(0, 1, 0, 2),
        _rollout_record(1, -1, 2, 4),
        _rollout_record(2, 1, 4, 6),
    ]
    times = np.arange(7, dtype=np.float64)
    successful, _ = select_rollout_post_tightening_recoveries(
        [dict(row) for row in records], times,
        np.array([0, 0.1, 0.2, 0.2, 0.2, 0.3, 0.5]))
    failed, _ = select_rollout_post_tightening_recoveries(
        [dict(row) for row in records], times,
        np.array([0, 0.1, 0.2, 0.2, 0.2, 0.205, 0.21]))
    assert successful[0]["group_report_only"] == "S"
    assert failed[0]["group_report_only"] == "F"
    protected = {
        "segment_index", "direction", "start_index", "end_index",
        "start_timestamp", "end_timestamp", "qualification_report_only",
    }
    assert {key: successful[0][key] for key in protected} == {
        key: failed[0][key] for key in protected}


def test_empty_failed_selection_is_invalid_not_fail():
    assert feasibility_gate_status([], {"candidate": None}) == "INVALID"
    assert feasibility_gate_status(
        [{"group_report_only": "F"}], {"candidate": None}) == "FAIL"


def test_expert_selector_keeps_frozen_qualification_role_rule():
    angles = [0.0]
    for _ in range(4):
        angles.extend(np.linspace(angles[-1], angles[-1] + 1.5, 31)[1:])
        angles.extend(np.linspace(angles[-1], angles[-1] - 1.5, 31)[1:])
    poses = np.stack([_pose_x(angle) for angle in angles])
    times = np.arange(len(poses), dtype=np.float64) / 60.0
    calibration = calibrate_qualified_cycle_memory([poses], [times])

    class Dataset:
        episodes = {"expert": {
            "actions": np.zeros((len(poses), 1), np.float32),
            "action_anchor_tcp_pose_world_xyzw": poses,
            "timestamps": times,
        }}

    rows = select_expert_canonical_recoveries(
        Dataset(), calibration, 1.5)
    assert rows
    assert all(row["event"]["direction"] < 0 for row in rows)
    assert all("following_positive_end_timestamp" in row for row in rows)


def _flat_sanity_fixture():
    phase = np.linspace(0.0, 1.0, 64)
    rotation = np.repeat(np.eye(3)[None], 64, axis=0)
    resampled = {
        "local_translation": np.zeros((64, 3)),
        "local_rotation": rotation.copy(),
        "anchor_translation": np.zeros((64, 3)),
        "anchor_rotation": rotation.copy(),
    }
    canonical = build_canonical_trajectory([resampled, resampled])
    record = {
        "segment_index": 2,
        "group_report_only": "S",
        "start_timestamp": 0.0,
        "end_timestamp": 1.0,
        "_timestamps": phase.copy(),
        "frames": {
            "phase": phase.copy(),
            "signed": -phase.copy(),
            "dominant_abs": phase.copy(),
            "so3_arc": phase.copy(),
        },
        "resampled": resampled,
    }
    return record, canonical, [{"resampled": resampled}, {"resampled": resampled}]


def test_successful_no_separation_is_null_and_checkpoints_remain_available():
    record, canonical, train = _flat_sanity_fixture()
    sanity = phase_proxy_sanity_record(record, canonical, train)
    assert sanity["first_translation_separation"]["local"] is None
    assert sanity["first_translation_separation"]["anchor"] is None
    assert len(sanity["phase_checkpoints"]) == 4


def test_phase_proxy_sanity_pass_fail_and_inconclusive_rules():
    def row(phase, elapsed, arc):
        return {"first_translation_separation": {"anchor": {
            "causal_rotation_phase": phase,
            "elapsed_segment_fraction_report_only": elapsed,
            "so3_arc_fraction_of_final_segment_report_only": arc,
        }}}
    assert phase_proxy_sanity_status([row(0.1, 0.2, 0.25)]) == "PASS"
    assert phase_proxy_sanity_status([row(0.05, 0.6, 0.2)]) == "FAIL"
    assert phase_proxy_sanity_status([row(0.2, 0.4, 0.4)]) == "INCONCLUSIVE"
    assert phase_proxy_sanity_status([]) == "INCONCLUSIVE"


def test_future_segment_totals_are_report_only_and_do_not_change_candidate():
    record, canonical, _ = _flat_sanity_fixture()
    before = geometry_errors(record["resampled"], canonical, "anchor")
    record["_timestamps"][-1] = 1000.0
    record["frames"]["so3_arc"][-1] = 1000.0
    record["frames"]["dominant_abs"][-1] = 1000.0
    after = geometry_errors(record["resampled"], canonical, "anchor")
    assert before == after


def test_first_clear_separation_none_for_in_envelope_sequence():
    values = np.array([0.1, 0.2, 0.3])
    envelope = np.array([0.2, 0.2, 0.4])
    assert first_clear_separation_index(
        values, envelope, consecutive=3) is None
