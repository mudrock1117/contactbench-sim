"""CPU-only contracts for pi0.5 learned closed-loop diagnostics."""
from types import SimpleNamespace

import json
import numpy as np

from force_bench.data.timebase import PolicyFrameScheduler, PolicyTimeConfig
from force_bench.pi05.closed_loop_diagnostics import (
    Pi05ClosedLoopDiagnostics,
    analyze_rollout,
    decoded_targets,
)
from force_bench.pi05.run_closed_loop import (
    _diagnostic_writer,
    _model_input,
    _step_outcome,
)
from force_bench.robot.eef_action import encode_relative_eef


def _action(dx=0.0, width=0.03):
    anchor = np.eye(4)
    target = np.eye(4)
    target[0, 3] = dx
    return encode_relative_eef(anchor, target, width)


def _observation(timestamp=0.0):
    return {
        "timestamp": np.float64(timestamp),
        "rgb": np.zeros((3, 240, 320), np.uint8),
        "rgb_valid": np.bool_(True),
        "rgb_timestamp": np.float64(timestamp),
        "rgb_age_s": np.float64(0.0),
        "tcp_pose_world_xyzw":
            np.asarray([0, 0, 0, 0, 0, 0, 1], np.float64),
        "robot_joint_position":
            np.asarray([0, 0, 0, 0, 0, 0, 0, .015, .015], np.float32),
        "tool_world_privileged": np.ones(7),
        "screw_angle_privileged": 123.0,
    }


def _snapshot(timestamp, force=0.0, inserted=True):
    pose = np.eye(4)
    pose[0, 3] = timestamp * 0.001
    tool = pose.copy()
    tool[1, 3] += 0.01
    return SimpleNamespace(
        timestamp=timestamp, tcp_world=pose, tool_world=tool,
        screw_angle_rad=timestamp, screw_head_rise_m=0.0,
        insertion_depth_m=0.003, radial_error_m=0.0001,
        flats_error_deg=1.0, inserted=inserted,
        key_screw_force_N=1.0, robot_screw_force_N=force,
        robot_key_force_N=0.0, pad_forces_N=(1.0, 1.0),
        drive_torque_Nm=0.01, key_end_world=np.zeros(3))


def _writer(tmp_path, *, action_success=True):
    writer = Pi05ClosedLoopDiagnostics(tmp_path, execution_horizon=8)
    actions = np.stack([_action(i * 0.001) for i in range(32)])
    writer.replan(
        index=0, timestamp=0.0, rgb_timestamp=0.0, rgb_age_s=0.0,
        state=_action(), anchor=np.eye(4), gripper_width=0.03,
        actions=actions, request_elapsed_s=0.01)
    info = {
        "command_timestamp": 0.0, "effective_until": 2.0 / 60.0,
        "action_success": action_success, "action_clipped": False,
        "reason": None if action_success else (
            "IK failed: position_error=0.003243 m, "
            "rotation_error=0.01 rad"),
        "truncated": False,
        "action_diagnostics": {
            "ik_position_error_m": 0.003243 if not action_success else 1e-6,
            "ik_rotation_error_rad": 0.01 if not action_success else 2e-6,
            "requested_translation_m": np.asarray([0.004, 0.0, 0.0]),
            "applied_translation_m": np.asarray([0.004, 0.0, 0.0]),
            "requested_rotation_vector_rad": np.asarray([0.0, 0.01, 0.0]),
            "applied_rotation_vector_rad": np.asarray([0.0, 0.01, 0.0]),
            "tcp_tracking_translation_request_m":
                np.asarray([0.003243, 0.0, 0.0]),
            "tcp_tracking_rotation_request_rad":
                np.asarray([0.0, 0.01, 0.0]),
            "fixed_chunk_anchor_timestamp": 0.0,
            "ik_solution_finite": True,
            "ik_position_within_tolerance": True,
            "ik_rotation_within_tolerance": True,
            "ik_lower_limits_ok": True,
            "ik_upper_limits_ok": action_success,
            "ik_joint_limits_ok": action_success,
            "ik_solution_q": np.asarray(
                [2.1, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0]
                if not action_success else np.ones(7)),
            "ik_joint_lower": np.full(7, -1.9999),
            "ik_joint_upper": np.full(7, 1.9999),
            "ik_joint_margin_to_lower_rad": np.asarray(
                [4.0999, 2.9999, 2.9999, 2.9999, 2.9999, 2.9999, 2.9999]
                if not action_success else np.full(7, 2.9999)),
            "ik_joint_margin_to_upper_rad": np.asarray(
                [-0.1001, 0.9999, 0.9999, 0.9999, 0.9999, 0.9999, 0.9999]
                if not action_success else np.full(7, 0.9999)),
            "ik_joint_violation_indices": np.asarray(
                [0] if not action_success else [], dtype=np.int64),
            "ik_joint_violation_directions": np.asarray(
                ["upper"] if not action_success else [], dtype="<U5"),
            "ik_joint_violation_magnitude_rad": np.asarray(
                [0.1001] if not action_success else [], dtype=np.float64),
        },
        "evaluation": {},
    }
    writer.action(
        action_index=0, replan_index=0, chunk_action_index=0,
        raw_action=actions[0], target_tcp=np.eye(4),
        tcp_before=np.eye(4), tcp_after=np.eye(4),
        target_gripper_width=0.03, actual_gripper_before=0.03,
        actual_gripper_after=0.03, info=info,
        observation={"timestamp": 2.0 / 60.0})
    return writer


def test_diagnostics_disabled_constructs_no_writer(tmp_path):
    args = SimpleNamespace(
        diagnostics=False, output=tmp_path, execution_horizon=8,
        save_wrist_rgb=False, save_video=False)
    assert _diagnostic_writer(args, 24) is None


def test_model_input_excludes_privileged_state():
    rgb, state, stream = _model_input(_observation())
    assert rgb.shape == (3, 240, 320)
    assert state.shape == (10,)
    assert stream["rgb_timestamp"] == 0.0
    np.testing.assert_allclose(state[:3], 0.0)


def test_replan_keeps_raw32_and_executed8_on_one_anchor(tmp_path):
    writer = _writer(tmp_path)
    row = writer.replans[0]
    assert row["actions"].shape == (32, 10)
    assert row["executed_actions"].shape == (8, 10)
    assert row["executed_count"] == 1
    assert writer.steps[0]["replan_index"] == 0
    assert writer.steps[0]["chunk_action_index"] == 0
    targets, _ = decoded_targets(row["anchor"], row["actions"])
    np.testing.assert_allclose(targets, row["decoded_targets"])


def test_diagnostics_do_not_change_24_60_scheduler():
    plain = PolicyFrameScheduler(PolicyTimeConfig(60, 24, 1, 32))
    diagnostic = PolicyFrameScheduler(PolicyTimeConfig(60, 24, 1, 32))
    assert [plain.pop() for _ in range(16)] == [
        diagnostic.pop() for _ in range(16)] == [2, 3] * 8


def test_finalize_writes_complete_files_and_missing_fields(tmp_path):
    writer = _writer(tmp_path)
    runtime = SimpleNamespace(
        history=[
            _snapshot(1 / 60, 0.0, True),
            _snapshot(2 / 60, 4.0, False),
            _snapshot(3 / 60, 1.0, True),
        ],
        events=[{"event": "runtime_enabled"}],
        policy_end_history_index=None,
    )
    writer.finalize(
        runtime=runtime, summary={"event": "finished"}, error=None)
    for name in (
            "summary.json", "replans.npz", "policy_steps.npz",
            "physics_steps.npz", "events.json", "failure_summary.json"):
        assert (tmp_path / name).is_file()
    summary = json.loads((tmp_path / "summary.json").read_text())
    assert summary["physics"]["collision_object_identity"] == "unavailable"
    with np.load(tmp_path / "replans.npz", allow_pickle=False) as data:
        assert data["predicted_actions_10d"].shape == (1, 32, 10)
        assert data["executed_actions_10d"].shape == (1, 8, 10)
        assert data["executed_action_valid"].sum() == 1


def test_action_failure_reason_and_ik_evidence_are_pickle_free(tmp_path):
    writer = _writer(tmp_path, action_success=False)
    outcome = _step_outcome(
        {
            "action_success": False,
            "reason": "IK failed: position_error=0.003243 m",
        },
        terminated=True,
        truncated=False,
    )
    assert outcome == {
        "last_action_error": "IK failed: position_error=0.003243 m",
        "termination_source": "action_failure",
        "terminated": False,
        "truncated": False,
    }
    writer.finalize(runtime=None, summary=outcome, error=None)
    with np.load(tmp_path / "policy_steps.npz", allow_pickle=False) as data:
        assert data["action_success"].tolist() == [False]
        assert data["action_failure_reason"].tolist() == [
            "IK failed: position_error=0.003243 m, rotation_error=0.01 rad"]
        assert data["ik_position_error_m_valid"].tolist() == [True]
        assert data["ik_rotation_error_rad_valid"].tolist() == [True]
        assert data["ik_position_error_m"][0] == 0.003243
        assert data["fixed_chunk_anchor_timestamp_valid"].tolist() == [True]
        assert data["tcp_tracking_translation_request_m_valid"].tolist() == [
            True]
        assert data["ik_solution_finite"].tolist() == [True]
        assert data["ik_joint_limits_ok"].tolist() == [False]
        assert data["ik_solution_q"].shape == (1, 7)
        assert data["ik_solution_q_valid"].tolist() == [True]
        np.testing.assert_allclose(
            data["ik_joint_margin_to_upper_rad"][0, 0], -0.1001)
        assert data["ik_joint_violation_count"].tolist() == [1]
        assert data["ik_joint_violation_indices"][0, 0] == 0
        assert data["ik_joint_violation_directions"][0, 0] == "upper"
        np.testing.assert_allclose(
            data["ik_joint_violation_magnitude_rad"][0, 0], 0.1001)
    summary = json.loads((tmp_path / "summary.json").read_text())
    assert summary["termination_source"] == "action_failure"
    assert summary["terminated"] is False
    assert summary["truncated"] is False


def test_successful_action_diagnostics_remain_available(tmp_path):
    writer = _writer(tmp_path)
    writer.finalize(runtime=None, summary={"event": "finished"}, error=None)
    with np.load(tmp_path / "policy_steps.npz", allow_pickle=False) as data:
        assert data["action_failure_reason"].tolist() == [""]
        assert data["ik_position_error_m_valid"].tolist() == [True]
        assert data["ik_joint_limits_ok"].tolist() == [True]
        assert data["ik_joint_violation_count"].tolist() == [0]
        assert data["ik_joint_violation_valid"].tolist() == [True]
        np.testing.assert_allclose(
            data["requested_translation_m"], [[0.004, 0.0, 0.0]])


def test_finalize_without_runtime_preserves_partial_diagnostics(tmp_path):
    writer = _writer(tmp_path)
    writer.finalize(
        runtime=None, summary={"event": "failed"},
        error="RuntimeError: synthetic")
    summary = json.loads((tmp_path / "summary.json").read_text())
    assert summary["error"] == "RuntimeError: synthetic"
    assert summary["physics"]["available"] is False
    assert (tmp_path / "physics_steps.npz").is_file()


def test_offline_analysis_locates_contact_peak(tmp_path):
    writer = _writer(tmp_path)
    runtime = SimpleNamespace(
        history=[
            _snapshot(0.0, 0.0, True),
            _snapshot(1 / 60, 2.0, False),
            _snapshot(2 / 60, 7.0, True),
        ],
        events=[], policy_end_history_index=None)
    writer.finalize(runtime=runtime, summary={}, error=None)
    report = analyze_rollout(tmp_path, robot_contact_threshold_N=0.1)
    assert report["first_abnormal_robot_screw_contact_s"] == 1 / 60
    assert report["robot_screw_contact_peak_N"] == 7.0
    assert report["robot_screw_contact_peak_s"] == 2 / 60
    assert report["robot_screw_contact_peak_action_index"] == 0



def test_offline_analysis_all_zero_contact_has_no_fake_peak(tmp_path):
    writer = _writer(tmp_path)
    runtime = SimpleNamespace(
        history=[
            _snapshot(0.0, 0.0, True),
            _snapshot(1 / 60, 0.0, False),
            _snapshot(2 / 60, 0.0, True),
        ],
        events=[], policy_end_history_index=None)
    writer.finalize(runtime=runtime, summary={}, error=None)
    report = analyze_rollout(tmp_path, robot_contact_threshold_N=0.1)
    assert report["first_abnormal_robot_screw_contact_s"] is None
    assert report["robot_screw_contact_peak_N"] == 0.0
    assert report["robot_screw_contact_peak_s"] is None
    assert report["robot_screw_contact_peak_action_index"] is None
    assert "peak_robot_screw_contact" not in {
        item["event"] for item in report["key_event_context"]}
