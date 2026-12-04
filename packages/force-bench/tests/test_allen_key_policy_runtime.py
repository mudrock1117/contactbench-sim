"""Static/synthetic regressions for Allen-key policy physics."""
from types import SimpleNamespace
import inspect

import numpy as np
import pytest

from force_bench.policy.allen_key_runtime import (
    AllenKeyPolicyRuntime, AllenKeyPolicyThresholds)
from force_bench.policy.evaluation import AllenKeyPolicyEvaluator
from force_bench.robot.actions import ActionResult
from force_bench.robot.eef_control import RelativeEEF10DActionAdapter


class Array:
    def __init__(self, value):
        self.value = np.asarray(value, float).copy()
    def numpy(self):
        return self.value.copy()
    def assign(self, value):
        self.value = np.asarray(value, float).copy()


class Solver:
    def __init__(self):
        self.notifications = 0
    def notify_model_changed(self, flag):
        self.notifications += 1


class Thread:
    dq = 0
    def __init__(self):
        self.preload = 0.0
        self.calls = []
        self.probe = 0.0
    def set_preload(self, value, angle):
        self.preload = float(value)
        self.calls.append((float(value), float(angle)))


def _thresholds():
    return AllenKeyPolicyThresholds(
        turn_min_deg=600.0, seat_angle_tolerance_deg=0.6,
        head_rise_tolerance_m=0.0002, drive_torque_min_Nm=0.024,
        drive_contact_min_Nm=0.003, contact_free_N=0.01,
        insertion_depth_m=0.002, radial_error_m=0.001,
        flats_error_deg=15.0, preload_fraction=0.7,
        preload_min_Nm=0.0, preload_max_Nm=0.04,
        preload_release_deg=10.0, probe_torque_Nm=0.005,
        probe_window_s=1.0, probe_max_rotation_deg=1.0,
        retreat_min_m=0.05, stop_speed_m_s=0.005,
        stop_duration_s=0.4)


def _mechanism():
    runtime = object.__new__(AllenKeyPolicyRuntime)
    runtime.rig = SimpleNamespace(
        fps=60.0,
        model=SimpleNamespace(joint_target_ke=Array(
            [0, 0, 0, 0, 0, 0, 0, 8000, 8000])),
        solver=Solver())
    runtime.thread = Thread()
    runtime.mode = "tighten"
    runtime.finger_ke_base = np.array([8000.0, 8000.0])
    runtime.finger_ke_scale_target = 1.25
    runtime.notify_flag = object()
    runtime.thresholds = _thresholds()
    runtime.events = []
    runtime._stiffness_scale = 1.0
    runtime._stiffness_dirty = False
    runtime._preload_peak_torque = 0.0
    runtime._preload_anchor_angle = None
    return runtime


def test_fixed_chunk_anchor_does_not_change_between_actions():
    class Base:
        def __init__(self):
            self.pose = np.eye(4)
        def actual_tcp_transform(self):
            return self.pose.copy()
        def apply(self, action, *, control_dt):
            return ActionResult(True, np.zeros(9))
    adapter = object.__new__(RelativeEEF10DActionAdapter)
    adapter.base = Base()
    adapter.anchor = None
    first = adapter.set_chunk_anchor(1.0)
    action = np.array([0.001, 0, 0, 1, 0, 0, 0, 1, 0, 0.04])
    adapter.apply(action, control_dt=1/12)
    adapter.base.pose[:3, 3] = [0.01, 0, 0]
    adapter.apply(action, control_dt=1/12)
    np.testing.assert_array_equal(adapter.anchor.world_from_tcp,
                                  first.world_from_tcp)
    assert adapter.anchor.timestamp == 1.0


def test_stiffness_ramps_and_restores_without_accumulation():
    runtime = _mechanism()
    active = SimpleNamespace(
        seated=True, inserted=True, loading=True, timestamp=1.0)
    for _ in range(12):
        runtime._update_stiffness(active)
    assert runtime._stiffness_scale == pytest.approx(1.25)
    np.testing.assert_allclose(
        runtime.rig.model.joint_target_ke.numpy()[7:9], 10000.0)
    inactive = SimpleNamespace(
        seated=False, inserted=False, loading=False, timestamp=2.0)
    for _ in range(12):
        runtime._update_stiffness(inactive)
    assert runtime._stiffness_scale == pytest.approx(1.0)
    runtime.restore()
    np.testing.assert_allclose(
        runtime.rig.model.joint_target_ke.numpy()[7:9], 8000.0)


def test_preload_requires_measured_seated_inserted_drive_load():
    runtime = _mechanism()
    no_load = SimpleNamespace(
        seated=True, inserted=True, loading=False,
        drive_torque_Nm=0.03, screw_angle_rad=0.0, timestamp=1.0)
    runtime._update_preload(no_load)
    assert runtime.thread.calls == []
    loaded = SimpleNamespace(
        seated=True, inserted=True, loading=True,
        drive_torque_Nm=0.03, screw_angle_rad=0.0, timestamp=1.1)
    runtime._update_preload(loaded)
    assert runtime.thread.preload == pytest.approx(0.021)
    reverse = SimpleNamespace(
        seated=False, inserted=False, loading=False,
        drive_torque_Nm=0.0, screw_angle_rad=np.radians(-11),
        timestamp=2.0)
    runtime._update_preload(reverse)
    assert runtime.thread.preload == 0.0


def test_reset_clears_all_policy_history():
    runtime = _mechanism()
    runtime.history = [object()]
    runtime.body_q_history = [object()]
    runtime.body_qd_history = [object()]
    runtime._probe_windows = [object()]
    runtime.reset()
    assert runtime.history == []
    assert runtime.body_q_history == []
    assert runtime.body_qd_history == []
    assert runtime._probe_windows == []
    assert runtime._geometry_report is None


def test_missing_strict_evidence_cannot_report_success():
    evaluator = AllenKeyPolicyEvaluator()
    runtime = SimpleNamespace(enabled=True, history=[])
    runtime.main_history = lambda: []
    rig = SimpleNamespace(policy_physics=runtime)
    result = evaluator(None, rig, 0.0)
    assert result["strict_success"] is None
    assert result["success"] is None
    assert result["unsupported_checks"]


def test_policy_observation_excludes_privileged_physics():
    from force_bench.policy.env import ClosedLoopPolicyEnv
    source = inspect.getsource(ClosedLoopPolicyEnv.observe)
    assert "policy_physics" not in source
    assert "physical_state" not in source


def test_policy_runtime_never_calls_captured_expert_callbacks():
    source = inspect.getsource(AllenKeyPolicyRuntime)
    assert "control_cb" not in source
    assert "extra_cb" not in source


def test_policy_physics_and_strict_qa_are_opt_in():
    from force_bench.policy.env import PolicyEnvConfig
    config = PolicyEnvConfig()
    assert config.enable_task_physics is False
    assert config.enable_strict_qa is False
    with pytest.raises(ValueError, match="requires task physics"):
        PolicyEnvConfig(enable_strict_qa=True)

def test_probe_preconditions_report_and_can_probe_share_gates():
    runtime = _mechanism()
    runtime.latest = SimpleNamespace(
        timestamp=2.0,
        tcp_world=np.eye(4),
        finger_dof_m=(0.01558, 0.01558),
        key_screw_force_N=0.0,
        robot_key_force_N=0.0,
        robot_screw_force_N=0.0,
        robot_max_link_speed_m_s=0.0,
        tool_linear_speed_m_s=0.0)
    runtime.latest.tcp_world[:3, 3] = [0.06, 0.0, 0.0]
    runtime._release_timestamp = 1.0
    runtime._release_tcp = np.zeros(3)
    runtime._still_since = 1.0
    runtime._probe_preconditions = None
    report = runtime.probe_preconditions_report()
    assert report["can_probe"] is True
    assert runtime.can_probe() is True
    assert report["actual_gripper_width_m"] == pytest.approx(0.03116)
    assert report["failed_preconditions"] == []
    assert report["precondition_checks"]["retreat_complete"] == {
        "pass": True, "value": pytest.approx(0.06),
        "threshold": pytest.approx(0.05), "unit": "m",
        "status": "measured"}

    runtime.latest.tool_linear_speed_m_s = 0.003
    report = runtime.probe_preconditions_report()
    assert report["can_probe"] is False
    assert "tool_still" in report["failed_preconditions"]
    runtime.latest.tool_linear_speed_m_s = 0.0
    runtime.latest.robot_screw_force_N = 0.02
    report = runtime.probe_preconditions_report()
    assert report["can_probe"] is False
    assert runtime.can_probe() is False
    assert "robot_screw_contact_free" in report["failed_preconditions"]


def test_probe_exception_always_clears_external_torque():
    from force_bench.policy.env import ClosedLoopPolicyEnv

    runtime = SimpleNamespace(
        thresholds=SimpleNamespace(probe_window_s=1.0, probe_torque_Nm=0.003),
        thread=SimpleNamespace(probe=0.0),
        policy_end_timestamp=1.0,
        _probe_windows=[],
        _probe_active=None,
        events=[])
    runtime.freeze_policy_end = lambda: 1
    runtime.probe_preconditions_report = lambda: {
        "can_probe": True, "failed_preconditions": []}
    def start(name, torque):
        runtime._probe_active = name
        runtime.thread.probe = torque
    runtime.start_probe_window = start
    runtime.finish_probe_window = lambda: None

    env = ClosedLoopPolicyEnv.__new__(ClosedLoopPolicyEnv)
    env.task_physics = runtime
    env.rig = SimpleNamespace(fps=60.0)
    env._physics_frame = lambda: (_ for _ in ()).throw(
        RuntimeError("synthetic solver failure"))
    with pytest.raises(RuntimeError, match="synthetic solver failure"):
        env.run_post_policy_probe()
    assert runtime.thread.probe == 0.0
    assert runtime._probe_active is None


def test_evidence_uses_full_60hz_seating_torque_history(tmp_path):
    runtime = _mechanism()
    rows = [
        SimpleNamespace(
            timestamp=(index + 1) / 60.0,
            seated=True, inserted=True,
            drive_torque_Nm=value)
        for index, value in enumerate((0.020, -0.025, 0.021))]
    runtime.history = rows
    runtime.main_history = lambda: list(rows)
    runtime.policy_end_history_index = len(rows)
    runtime.policy_end_timestamp = rows[-1].timestamp
    runtime._probe_windows = []
    runtime._probe_preconditions = {"can_probe": False}
    runtime._geometry_report = None
    runtime._evaluation_report = None
    path = tmp_path / "evidence.json"
    runtime.export_evidence(path)
    import json
    evidence = json.loads(path.read_text())
    seating = evidence["seating_torque"]
    assert seating["sample_count"] == 3
    assert seating["peak_abs_Nm"] == pytest.approx(0.025)
    assert seating["peak_signed_Nm"] == pytest.approx(-0.025)
    assert seating["peak_timestamp"] == pytest.approx(2 / 60)
    assert seating["threshold_Nm"] == pytest.approx(0.024)

def test_failed_probe_preconditions_keep_main_evaluation_available():
    from force_bench.policy.env import ClosedLoopPolicyEnv

    runtime = SimpleNamespace(
        _evaluation_report=None,
        _probe_windows=[],
        policy_end_timestamp=1.0,
        events=[],
        thread=SimpleNamespace(probe=0.0))
    runtime.freeze_policy_end = lambda: 1
    runtime.probe_preconditions_report = lambda: {
        "can_probe": False,
        "failed_preconditions": ["release_event_available"]}
    env = ClosedLoopPolicyEnv.__new__(ClosedLoopPolicyEnv)
    env.task_physics = runtime
    env.config = SimpleNamespace(enable_strict_qa=False)
    env.scene = object()
    env.rig = SimpleNamespace(policy_physics=None)
    env.t = 1.0
    env.evaluator = lambda scene, rig, timestamp: {
        "status": "unvalidated",
        "success": None,
        "strict_success": None,
        "physical_success": False,
        "reason": "probe evidence unavailable"}
    env.episode_path = None
    report = env.evaluate(
        run_post_policy_probe=True, evaluation_context="final")
    assert report["strict_success"] is None
    assert runtime._evaluation_report is report
    assert runtime.events[-1]["event"] == "post_policy_probe_skipped"

