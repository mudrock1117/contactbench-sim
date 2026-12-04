import json
from types import SimpleNamespace

import numpy as np
import pytest

from force_bench.policy.evaluation import (
    _allen_runtime_report, nonfinite_report_metrics,
    validate_evaluation_report)


def _short_runtime(*, drive_torque=0.0):
    pose = np.eye(4)
    row = SimpleNamespace(
        timestamp=1 / 60,
        screw_angle_rad=np.radians(-615.4),
        screw_head_rise_m=0.004,
        drive_torque_Nm=drive_torque,
        pad_forces_N=(0.0, 0.0),
        inserted=False,
        seated=False,
        key_table_force_N=0.0,
        key_table_vertical_N=0.0268,
        key_block_force_N=0.0,
        key_screw_force_N=0.0,
        robot_key_force_N=0.0,
        robot_screw_force_N=0.0,
        tool_com_z_m=0.1,
        flats_error_deg=0.0,
        radial_error_m=0.0,
        key_end_world=np.array([0.12, 0.12, 0.1]),
        tool_world=pose.copy(),
        tcp_world=pose.copy(),
        tool_linear_speed_m_s=0.0,
        key_flat_cos=1.0,
        key_lowest_z_m=0.0,
        robot_max_link_speed_m_s=0.0,
        finger_dof_m=(0.04, 0.04),
    )
    thresholds = SimpleNamespace(
        turn_min_deg=30.0,
        head_rise_tolerance_m=0.001,
        drive_torque_min_Nm=0.024,
        drive_contact_min_Nm=0.003,
        probe_max_rotation_deg=1.0,
        probe_torque_Nm=0.003,
        flats_error_deg=10.0,
        radial_error_m=0.002,
        contact_free_N=0.01,
        stop_speed_m_s=0.005,
        stop_duration_s=0.4,
        retreat_min_m=0.03,
        # This fixture models the legacy/bare per-finger joint coordinate.
        # F4's GelSight task overrides this with its mounted F_OPEN_DOF
        # reference; the common tool-stop threshold remains 2 mm/s.
        release_finger_dof_m=0.039,
        tool_stop_speed_m_s=0.002,
    )
    runtime = SimpleNamespace(
        history=[row], thresholds=thresholds, in_hand=True,
        key_weight_N=0.0268, _probe_complete=False, _probe_windows=[],
        head_top_z_m=0.096, screw_xy=np.array([0.0, 0.0]),
        _initial_tool_xy=np.array([0.0, 0.0]),
        geometry=SimpleNamespace(table_z_m=0.0),
        _release_tcp=None, _release_timestamp=None, _still_since=None,
        _probe_preconditions=None, _geometry_report=None, events=[],
        rig=SimpleNamespace(
            fps=60.0, gel_sensors={},
            model=SimpleNamespace(body_label=[])),
        body_q_history=[np.zeros((0, 7), dtype=float)],
        policy_end_history_index=1,
        policy_end_timestamp=row.timestamp,
        policy_end_state=row,
    )
    runtime.main_history = lambda: list(
        runtime.history[:runtime.policy_end_history_index])
    return runtime


def test_short_replay_unmeasured_metrics_are_null_and_strict_json():
    report = _allen_runtime_report(_short_runtime(), 1 / 60)
    tightened = report["checks"]["screw_tightened"]
    extracted = report["checks"]["key_off_screw"]
    released = report["checks"]["released_and_clear"]
    assert tightened["seating_drive_torque_mNm"] is None
    assert tightened["seating_drive_torque_status"] == "not_measured"
    assert tightened["seating_sample_count"] == 0
    assert extracted["key_end_above_head_after_extract_mm"] is None
    assert extracted["key_end_above_head_status"] == "not_measured"
    assert released["robot_contact_after_release_max_N"] is None
    assert released["robot_contact_after_release_status"] == "not_measured"
    assert report["strict_success"] is None
    assert report["evaluation_context"] == "partial"
    assert report["evaluation_finalized"] is False
    assert report["task_complete"] is False
    # A partial report must preserve already measured failures for diagnosis,
    # while refusing to turn unfinished task goals into a final verdict.
    assert report["classified_final_strict_success"] is False
    assert "turned_by_the_tool_in_hand" in report["failed_checks"]
    assert "no_cam_out" in report["failed_checks"]
    validate_evaluation_report(report)
    json.dumps(report, allow_nan=False)


def test_ten_second_partial_replay_stays_unfinalized():
    runtime = _short_runtime()
    template = runtime.history[0]
    runtime.history = [
        SimpleNamespace(**{**vars(template), "timestamp": (index + 1) / 60})
        for index in range(600)
    ]
    runtime.body_q_history = [
        np.zeros((0, 7), dtype=float) for _ in runtime.history]
    runtime.policy_end_history_index = len(runtime.history)
    runtime.policy_end_timestamp = runtime.history[-1].timestamp
    runtime.policy_end_state = runtime.history[-1]

    report = _allen_runtime_report(
        runtime, runtime.policy_end_timestamp, evaluation_context="partial")
    assert report["policy_physics_steps"] == 600
    assert report["policy_sim_duration_s"] == pytest.approx(10.0)
    assert report["strict_success"] is None
    assert report["evaluation_finalized"] is False
    assert report["failed_checks"]
    validate_evaluation_report(report)
    json.dumps(report, allow_nan=False)


def test_final_evaluation_preserves_measured_failure_verdict():
    report = _allen_runtime_report(
        _short_runtime(), 1 / 60, evaluation_context="final")
    assert report["evaluation_context"] == "final"
    assert report["evaluation_finalized"] is True
    assert report["task_complete"] is False
    assert report["strict_success"] is False
    assert report["classified_final_strict_success"] is False
    assert "turned_by_the_tool_in_hand" in report["failed_checks"]
    validate_evaluation_report(report)
    json.dumps(report, allow_nan=False)


def test_invalid_evaluation_context_is_rejected():
    with pytest.raises(ValueError, match="partial or final"):
        _allen_runtime_report(
            _short_runtime(), 1 / 60, evaluation_context="diagnostic")


def test_real_nonfinite_physical_metrics_report_exact_paths():
    report = {
        "checks": {"torque": np.float64(np.nan)},
        "nested": [np.array([1.0, np.inf])],
    }
    invalid = nonfinite_report_metrics(report)
    assert [path for path, _ in invalid] == [
        "$.checks.torque", "$.nested[0][1]"]
    with pytest.raises(ValueError, match=r"\$\.checks\.torque=nan"):
        validate_evaluation_report(report)


def test_finite_numpy_metrics_are_preserved_without_coercion():
    values = np.array([0.0, 0.024, 1.0], dtype=np.float32)
    report = {"metric": np.float64(0.024), "history": values}
    returned = validate_evaluation_report(report)
    assert returned is report
    assert returned["metric"] == np.float64(0.024)
    np.testing.assert_array_equal(returned["history"], values)

