"""CPU-only contracts for learning windows, action adapters, and policy env semantics."""
import hashlib
import json
import sys
from types import SimpleNamespace

import imageio.v3 as iio
import numpy as np
import pytest

from force_bench.data.dataset import (EpisodeWindowDataset, WindowSpec,
                                      policy_observation_indices, split_episode_paths)
from force_bench.data.episode import EpisodeWriter, atomic_json, load_episode
from force_bench.policy.env import ClosedLoopPolicyEnv, PolicyEnvConfig
from force_bench.rig import Rig
from force_bench.teleop.scenes import _Captured, _patch_rig_runs
from force_bench.robot.actions import (EndEffectorActionAdapter, EndEffectorActionConfig,
                                       JointPositionActionAdapter, compose_relative_pose)


class Array:
    def __init__(self, value):
        self.value = np.asarray(value, dtype=float)

    def numpy(self):
        return self.value.copy()

    def assign(self, value):
        self.value = np.asarray(value, dtype=float).copy()


def _metadata(task="allen", seed=0):
    fields = [
        {"name": "robot_joint_position", "start": 0, "stop": 9,
         "units": ["rad"] * 7 + ["m"] * 2, "privileged": False},
        {"name": "robot_joint_velocity", "start": 9, "stop": 18,
         "units": ["rad/s"] * 7 + ["m/s"] * 2, "privileged": False},
        {"name": "body_pose/object", "start": 18, "stop": 25,
         "units": ["m"] * 3 + ["unitless"] * 4, "privileged": True},
    ]
    return {"task": task, "seed": seed, "action_dim": 9,
            "action_type": "joint_position_target", "observation_fields": fields}


def _rgb_stage(root, timestamps):
    stage = root / ".rgb-stage"
    images = stage / "images"
    images.mkdir(parents=True)
    for index in range(len(timestamps)):
        iio.imwrite(images / f"{index:06d}.png", np.full((3, 4, 3), index, np.uint8))
    np.save(stage / "timestamps.npy", np.asarray(timestamps, np.float64))
    camera = {"name": "fixed", "mount": "fixed_world", "frame": "world",
              "position": [1, 0, 1], "target": [0, 0, 0], "fov_deg": 40,
              "width": 4, "height": 3, "image_format": "png",
              "color_space": "RGB", "dtype": "uint8"}
    atomic_json(stage / "camera.json", camera)
    files = [stage / "timestamps.npy", stage / "camera.json", *sorted(images.glob("*.png"))]
    atomic_json(stage / "manifest.json", {"files_sha256": {
        str(path.relative_to(stage)).replace("\\", "/"): hashlib.sha256(path.read_bytes()).hexdigest()
        for path in files}})
    return stage


def _episode(root, name="ep", task="allen", seed=0, transitions=10):
    metadata = _metadata(task, seed)
    metadata["rgb"] = {"camera_names": ["fixed"], "camera_type": "fixed_world"}
    writer = EpisodeWriter(root, metadata, np.arange(25), episode_id=name)
    for index in range(transitions):
        writer.append(np.full(9, index), np.arange(25) + index + 1,
                      timestamp=(index + 1) / 60)
    stage = _rgb_stage(root, [0, 5 / 60, 10 / 60])
    return writer.finish(attachments={"rgb/fixed": stage})


def test_dataset_aligns_12hz_rgb_to_60hz_state_without_privileged_pose(tmp_path):
    path = _episode(tmp_path)
    dataset = EpisodeWindowDataset([path], WindowSpec(observation_horizon=3, action_horizon=2))
    assert len(dataset) == 7
    sample = dataset[0]
    assert sample["proprio"].shape == (3, 18)
    assert sample["actions"].shape == (2, 9)
    assert sample["rgb"].shape == (3, 3, 3, 4)
    np.testing.assert_array_equal(sample["rgb_indices"], [0, 0, 0])
    np.testing.assert_allclose(sample["rgb_timestamps"], 0)
    np.testing.assert_allclose(sample["action_start_timestamps"], [2 / 60, 3 / 60])
    np.testing.assert_allclose(sample["action_end_timestamps"], [3 / 60, 4 / 60])
    assert dataset.schema["actions"]["shape"] == [2, 9]


def test_privileged_fields_are_fail_closed_and_only_explicitly_included():
    indices, _ = policy_observation_indices(_metadata())
    np.testing.assert_array_equal(indices, np.arange(18))
    all_indices, _ = policy_observation_indices(_metadata(), include_privileged=True)
    np.testing.assert_array_equal(all_indices, np.arange(25))
    with pytest.raises(ValueError, match="cannot be inferred"):
        policy_observation_indices({})


def test_dataset_rejects_rgb_checksum_failure(tmp_path):
    path = _episode(tmp_path)
    image = path / "rgb/fixed/images/000000.png"
    image.write_bytes(image.read_bytes() + b"corrupt")
    with pytest.raises(ValueError, match="checksum"):
        EpisodeWindowDataset([path])


def test_group_splits_never_leak_task_seed_or_episode(tmp_path):
    paths = [_episode(tmp_path, f"ep{i}", task="a" if i < 2 else "b", seed=i % 2)
             for i in range(4)]
    for level in ("task", "seed", "episode"):
        split = split_episode_paths(paths, level=level, fractions=(0.5, 0.25, 0.25), seed=4)
        owners = {}
        for part, members in split.items():
            for path in members:
                metadata = load_episode(path).metadata
                key = (metadata["task"] if level == "task" else
                       metadata["seed"] if level == "seed" else metadata["episode_id"])
                assert owners.setdefault(key, part) == part


def test_relative_pose_frames_and_rotation_units():
    current = np.eye(4)
    current[:3, :3] = np.array([[0, -1, 0], [1, 0, 0], [0, 0, 1]])
    world = compose_relative_pose(current, [1, 0, 0], [np.pi / 2, 0, 0],
                                  translation_frame="world", rotation_frame="world")
    tool = compose_relative_pose(current, [1, 0, 0], [np.pi / 2, 0, 0],
                                 translation_frame="tool", rotation_frame="tool")
    np.testing.assert_allclose(world[:3, 3], [1, 0, 0])
    np.testing.assert_allclose(tool[:3, 3], [0, 1, 0], atol=1e-12)
    Rx = np.array([[1, 0, 0], [0, 0, -1], [0, 1, 0]])
    np.testing.assert_allclose(tool[:3, :3], current[:3, :3] @ Rx, atol=1e-12)
    np.testing.assert_allclose(world[:3, :3], Rx @ current[:3, :3], atol=1e-12)
    Rwb = np.array([[0, -1, 0], [1, 0, 0], [0, 0, 1]])
    base = compose_relative_pose(np.eye(4), [1, 0, 0], [0, 0, 0],
                                 translation_frame="base", base_rotation=Rwb)
    np.testing.assert_allclose(base[:3, 3], [0, 1, 0])


class FakeIK:
    def __init__(self, fail=False, solution=None):
        self.fail = fail
        self.solution = solution
        self.joint_q = Array(np.zeros((1, 9)))
        self.model = SimpleNamespace(joint_limit_lower=Array(np.full(9, -2.0)),
                                     joint_limit_upper=Array(np.full(9, 2.0)))
        self._tcp = np.array([0, 0, 0, 0, 0, 0, 1.0])

    def body_pose(self, label):
        return np.array([0, 0, 0, 0, 0, 0, 1.0])

    def solve(self, position, quaternion, iterations=16):
        if self.fail:
            return np.full(9, np.nan)
        self._tcp = np.r_[position, quaternion]
        answer = (
            np.r_[np.full(7, 1.0), 0.0, 0.0]
            if self.solution is None else np.asarray(self.solution, dtype=float))
        self.joint_q.assign(answer[None])
        return answer

    def tcp_pose(self):
        return self._tcp.copy()


def _action_rig(fail=False, solution=None):
    body = np.array([[0, 0, 0, 0, 0, 0, 1]], dtype=float)
    return SimpleNamespace(
        model=SimpleNamespace(body_label=["fr3/fr3_link7"],
                              joint_limit_lower=Array(np.full(9, -2.0)),
                              joint_limit_upper=Array(np.full(9, 2.0))),
        ik=FakeIK(fail, solution),
        s0=SimpleNamespace(
            body_q=Array(body),
            joint_q=Array(np.r_[np.zeros(7), 0.02, 0.02])),
        control=SimpleNamespace(joint_target_q=Array(np.zeros(9))))


def test_eef_adapter_clips_actions_and_converts_absolute_gripper_width():
    rig = _action_rig()
    cfg = EndEffectorActionConfig(max_translation_m=0.01, max_rotation_rad=0.1,
                                  joint_velocity_limit_rad_s=np.ones(7))
    result = EndEffectorActionAdapter(rig, cfg).apply(
        [0.5, 0, 0, 0, 0, 1.0, 0.06], control_dt=0.02)
    assert result.success and result.clipped
    np.testing.assert_allclose(result.target_tcp[:3, 3], [0.01, 0, 0])
    np.testing.assert_allclose(result.joint_target[:7], 0.02)
    np.testing.assert_allclose(result.joint_target[7:9], 0.03)
    diagnostics = result.diagnostics
    assert diagnostics["requested_gripper_width_m"] == pytest.approx(0.06)
    assert diagnostics["commanded_gripper_width_m"] == pytest.approx(0.06)
    assert diagnostics["measured_gripper_width_valid"] is True
    assert diagnostics["measured_gripper_width_status"] == "measured"
    assert diagnostics["measured_gripper_width_m"] == pytest.approx(0.04)
    assert diagnostics["gripper_tracking_error_m"] == pytest.approx(-0.02)


def test_eef_diagnostics_missing_joint_measurement_is_nonfatal(capsys):
    from force_bench.policy.replay_allen_key import _print_step

    rig = _action_rig()
    del rig.s0.joint_q
    result = EndEffectorActionAdapter(rig).apply(
        [0, 0, 0, 0, 0, 0, 0.05], control_dt=1 / 12)
    assert result.success
    assert result.diagnostics["commanded_gripper_width_m"] == pytest.approx(0.05)
    assert result.diagnostics["measured_gripper_width_m"] is None
    assert result.diagnostics["measured_gripper_width_valid"] is False
    assert result.diagnostics["measured_gripper_width_status"] == "missing_joint_q"
    assert result.diagnostics["gripper_tracking_error_m"] is None
    _print_step(0, {"action_success": True, "action_clipped": False,
                    "command_timestamp": 0.0, "effective_until": 1 / 12,
                    "action_diagnostics": result.diagnostics})
    payload = json.loads(capsys.readouterr().out)
    assert payload["diagnostics"]["measured_gripper_width_m"] is None


@pytest.mark.parametrize("joint_q", [
    np.zeros(8),
    np.r_[np.zeros(7), np.nan, 0.02],
])
def test_eef_invalid_measured_joint_state_fails_before_command_write(joint_q):
    rig = _action_rig()
    rig.s0.joint_q = Array(joint_q)
    before = rig.control.joint_target_q.numpy()
    with pytest.raises(ValueError, match="measured"):
        EndEffectorActionAdapter(rig).apply(
            [0, 0, 0, 0, 0, 0, 0.05], control_dt=1 / 12)
    np.testing.assert_array_equal(rig.control.joint_target_q.numpy(), before)


def test_eef_ik_failure_does_not_mutate_robot_command():
    rig = _action_rig(fail=True)
    before = rig.control.joint_target_q.numpy()
    result = EndEffectorActionAdapter(rig).apply(np.zeros(7), control_dt=1 / 12)
    assert not result.success and "IK failed" in result.reason
    np.testing.assert_array_equal(rig.control.joint_target_q.numpy(), before)


def test_eef_ik_residual_pass_with_joint_limit_failure_is_attributed():
    solution = np.r_[2.1, np.full(6, 1.0), 0.0, 0.0]
    rig = _action_rig(solution=solution)
    result = EndEffectorActionAdapter(rig).apply(
        np.zeros(7), control_dt=1 / 12)
    assert not result.success
    assert "joint_limit_violation" in result.reason
    assert "position_tolerance" not in result.reason
    assert "rotation_tolerance" not in result.reason
    diagnostics = result.diagnostics
    assert diagnostics["ik_solution_finite"] is True
    assert diagnostics["ik_position_within_tolerance"] is True
    assert diagnostics["ik_rotation_within_tolerance"] is True
    assert diagnostics["ik_upper_limits_ok"] is False
    assert diagnostics["ik_joint_limits_ok"] is False
    assert diagnostics["ik_joint_violation_indices"].tolist() == [0]
    assert diagnostics["ik_joint_violation_directions"].tolist() == ["upper"]
    assert diagnostics["ik_joint_violation_magnitude_rad"][0] == pytest.approx(
        2.1 - (2.0 - EndEffectorActionConfig().joint_margin_rad))


def test_eef_nonfinite_ik_solution_is_attributed_without_limit_claim():
    rig = _action_rig(fail=True)
    result = EndEffectorActionAdapter(rig).apply(
        np.zeros(7), control_dt=1 / 12)
    assert not result.success
    assert "nonfinite_solution" in result.reason
    assert "joint_limit_violation" not in result.reason
    diagnostics = result.diagnostics
    assert diagnostics["ik_solution_finite"] is False
    assert diagnostics["ik_joint_limits_ok"] is False
    assert diagnostics["ik_joint_violation_indices"].size == 0


def test_eef_valid_ik_feasibility_diagnostics_preserve_command():
    rig = _action_rig()
    result = EndEffectorActionAdapter(rig).apply(
        np.zeros(7), control_dt=1 / 12)
    assert result.success
    diagnostics = result.diagnostics
    assert diagnostics["ik_solution_finite"] is True
    assert diagnostics["ik_position_within_tolerance"] is True
    assert diagnostics["ik_rotation_within_tolerance"] is True
    assert diagnostics["ik_joint_limits_ok"] is True
    np.testing.assert_allclose(diagnostics["ik_solution_q"], 1.0)


def test_joint_action_interface_remains_9d_and_clips_limits():
    rig = _action_rig()
    result = JointPositionActionAdapter(rig).apply(np.full(9, 3.0))
    assert result.success and result.clipped
    np.testing.assert_array_equal(result.joint_target, np.full(9, 2.0))
    assert not JointPositionActionAdapter(rig).apply(np.zeros(7)).success


class FakeState:
    def __init__(self):
        self.joint_q, self.joint_qd = Array(np.zeros(9)), Array(np.zeros(9))
        self.body_q = Array(np.array([[0, 0, 0, 0, 0, 0, 1], [1, 2, 3, 0, 0, 0, 1]]))

    def clear_forces(self):
        pass


def _policy_scene():
    state0, state1 = FakeState(), FakeState()
    control = SimpleNamespace(joint_target_q=Array(np.zeros(9)),
                              joint_target_qd=Array(np.zeros(9)), joint_f=Array(np.zeros(9)))

    class Solver:
        def step(self, source, destination, ctl, contacts, dt):
            destination.joint_q.assign(ctl.joint_target_q.numpy())
            destination.joint_qd.assign(np.zeros(9))

        def update_contacts(self, contacts, state):
            pass

    rig = SimpleNamespace(
        name="fake", fps=60, substeps=1, s0=state0, s1=state1, control=control,
        model=SimpleNamespace(joint_label=[f"fr3/j{i}" for i in range(9)],
                              body_label=["fr3/fr3_link7", "object"],
                              joint_limit_lower=Array(np.full(9, -2)),
                              joint_limit_upper=Array(np.full(9, 2))),
        solver=Solver(), contacts=object(), pipeline=SimpleNamespace(collide=lambda *args: None),
        effective_collide_every_substep=lambda: True, substep_hook=None,
        solver_options={})
    return SimpleNamespace(name="fake", rig=rig)


def test_policy_env_timestamps_action_effect_and_truncation():
    env = ClosedLoopPolicyEnv(scene_factory=_policy_scene,
                              config=PolicyEnvConfig(control_hz=30, max_steps=1))
    initial = env.reset()
    assert initial["timestamp"] == 0 and initial["proprio"].shape == (18,)
    obs, reward, terminated, truncated, info = env.step(np.ones(9))
    assert reward == 0 and not terminated and truncated
    assert obs["timestamp"] == pytest.approx(2 / 60)
    assert info["command_timestamp"] == 0
    assert info["effective_until"] == pytest.approx(2 / 60)
    assert info["evaluation"]["status"] == "timeout"
    np.testing.assert_array_equal(obs["robot_joint_position"], np.ones(9))
    assert env.evaluate()["success"] is None


def test_policy_env_invalid_action_terminates_without_physics_step():
    env = ClosedLoopPolicyEnv(scene_factory=_policy_scene,
                              config=PolicyEnvConfig(control_hz=30))
    env.reset()
    obs, _, terminated, truncated, info = env.step(np.zeros(7))
    assert terminated and not truncated and obs["timestamp"] == 0
    assert not info["action_success"]
    assert info["evaluation"]["termination_reason"] == "action_failure"


def test_policy_env_reports_simulation_exception_separately():
    scene = _policy_scene()
    scene.rig.solver.step = lambda *args: (_ for _ in ()).throw(RuntimeError("solver failed"))
    env = ClosedLoopPolicyEnv(scene_factory=lambda: scene,
                              config=PolicyEnvConfig(control_hz=30))
    env.reset()
    _, _, terminated, truncated, info = env.step(np.zeros(9))
    assert terminated and not truncated
    assert info["termination_reason"] == "simulation_exception"


def test_scene_capture_patches_run_override_hidden_behind_module_alias():
    class HiddenGelRig(Rig):
        def run(self, *args, **kwargs):
            raise AssertionError("expert rollout must not execute")

    original = HiddenGelRig.__dict__["run"]

    def capture(self, duration, control_cb, extra_forces_cb=None, print_every=20):
        raise _Captured(self, control_cb, extra_forces_cb)

    fake_rig = SimpleNamespace()
    with _patch_rig_runs(capture):
        with pytest.raises(_Captured) as captured:
            HiddenGelRig.run(fake_rig, 65.0, object())
        assert captured.value.rig is fake_rig
    assert HiddenGelRig.__dict__["run"] is original


def test_policy_env_repeated_reset_clears_time_history_and_action_chunk():
    env = ClosedLoopPolicyEnv(scene_factory=_policy_scene,
                              config=PolicyEnvConfig(control_hz=30, observation_horizon=2))
    first = env.reset()
    env.replan(np.ones((2, 9)))
    env.step_next()
    second = env.reset()
    assert first["timestamp"] == second["timestamp"] == 0
    assert len(second["history"]) == 2
    assert env.chunk_executor.remaining == 0


def _rgb_stage_named(root, name, timestamps, *, shape=(3, 4, 3), offset=0):
    stage = root / f".rgb-{name}-stage"
    images = stage / "images"
    images.mkdir(parents=True)
    for index in range(len(timestamps)):
        iio.imwrite(
            images / f"{index:06d}.png",
            np.full(shape, offset + index + 1, np.uint8))
    np.save(stage / "timestamps.npy", np.asarray(timestamps, np.float64))
    camera = {
        "name": name, "mount": "fixed_world", "frame": "world",
        "position": [1, 0, 1], "target": [0, 0, 0], "fov_deg": 40,
        "width": shape[1], "height": shape[0], "image_format": "png",
        "color_space": "RGB", "dtype": "uint8"}
    atomic_json(stage / "camera.json", camera)
    files = [
        stage / "timestamps.npy", stage / "camera.json",
        *sorted(images.glob("*.png"))]
    atomic_json(stage / "manifest.json", {"files_sha256": {
        path.relative_to(stage).as_posix():
            hashlib.sha256(path.read_bytes()).hexdigest()
        for path in files}})
    return stage


def _tactile_rgb_stage(root, timestamps, *, shape=(5, 2, 3)):
    stage = root / ".tactile-rgb-stage"
    for pad_index, pad in enumerate(("gel_left", "gel_right")):
        directory = stage / pad
        images = directory / "images"
        images.mkdir(parents=True)
        for index in range(len(timestamps)):
            iio.imwrite(
                images / f"{index:06d}.png",
                np.full(shape, 50 * (pad_index + 1) + index, np.uint8))
        np.save(
            directory / "timestamps.npy",
            np.asarray(timestamps, np.float64))
        files = [
            directory / "timestamps.npy", *sorted(images.glob("*.png"))]
        atomic_json(directory / "manifest.json", {"files_sha256": {
            path.relative_to(directory).as_posix():
                hashlib.sha256(path.read_bytes()).hexdigest()
            for path in files}})
    return stage


def _multimodal_episode(root, name="multimodal"):
    metadata = _metadata("card", 25)
    metadata["rgb"] = {
        "camera_names": ["fixed", "wrist"],
        "camera_type": "mixed"}
    metadata["tactile_rgb"] = {
        "enabled": True, "fps": 24.0,
        "timebase": "simulation_seconds",
        "sensor_id": "GelSightMini",
        "pad_order": ["gel_left", "gel_right"],
        "native_shape": [5, 2, 3]}
    initial_tactile = np.zeros((2, 2, 2), np.float32)
    writer = EpisodeWriter(
        root, metadata, np.arange(25), episode_id=name,
        tactile=initial_tactile, tactile_valid=np.zeros(2, bool))
    for index in range(12):
        marker = np.full((2, 3, 2), index + 10, np.float32)
        marker_valid = np.array(
            [index % 2 == 0, index >= 1], dtype=np.float32)
        writer.append(
            np.full(9, index), np.arange(25) + index + 1,
            timestamp=(index + 1) / 60,
            tactile=np.full((2, 2, 2), index + 1, np.float32),
            tactile_valid=np.array([True, index > 0]),
            extra={
                "tactile_marker_displacement_px": marker,
                "tactile_marker_valid": marker_valid,
            })
    visual_timestamps = [index / 60 for index in range(0, 13, 2)]
    tactile_timestamps = [index / 60 for index in range(2, 13, 2)]
    return writer.finish(attachments={
        "rgb/fixed": _rgb_stage_named(
            root, "fixed", visual_timestamps, offset=0),
        "rgb/wrist": _rgb_stage_named(
            root, "wrist", visual_timestamps, offset=20),
        "rgb/tactile": _tactile_rgb_stage(
            root, tactile_timestamps),
    })


def test_multimodal_dataset_causal_placeholders_and_distinct_image_shapes(
        tmp_path):
    path = _multimodal_episode(tmp_path)
    spec = WindowSpec(
        observation_horizon=1, action_horizon=2,
        camera_name=("fixed", "wrist"), include_tactile=True,
        include_tactile_rgb=True, include_tactile_markers=True)
    dataset = EpisodeWindowDataset([path], spec)
    initial = dataset[0]

    assert set(initial["cameras"]) == {"fixed", "wrist"}
    assert initial["rgb"]["fixed"].shape == (1, 3, 3, 4)
    assert initial["tactile"].shape == (1, 2, 2, 2)
    assert initial["tactile_rgb"]["gel_left"].shape == (1, 3, 5, 2)
    for pad in ("gel_left", "gel_right"):
        assert not initial["tactile_rgb_valid"][pad][0]
        assert initial["tactile_rgb_indices"][pad][0] == -1
        assert np.isnan(initial["tactile_rgb_timestamp"][pad][0])
        assert np.isnan(initial["tactile_rgb_age_s"][pad][0])
        assert not initial["tactile_rgb"][pad].any()
    assert initial["tactile_marker_indices"][0] == -1
    assert np.isnan(initial["tactile_marker_timestamp"][0])
    assert not initial["tactile_marker_valid"].any()
    assert not initial["tactile_marker_displacement_px"].any()

    later = dataset[2]
    assert later["tactile_rgb_indices"]["gel_left"][0] == 0
    assert later["tactile_rgb"]["gel_left"][0, 0, 0, 0] == 50
    # Marker row 1 was sampled after action 1 at timestamps[2].
    assert later["tactile_marker_indices"][0] == 1
    np.testing.assert_array_equal(
        later["tactile_marker_displacement_px"][0],
        np.full((2, 3, 2), 11, np.float32))
    assert later["tactile_marker_valid"].dtype == np.bool_
    assert dataset.schema["tactile"]["units"] == "Pa"
    assert dataset.schema["tactile_marker_displacement_px"]["units"] == "px"


def test_multimodal_policy_time_resampling_remains_causal(tmp_path):
    from force_bench.data.timebase import PolicyTimeConfig

    path = _multimodal_episode(tmp_path)
    timing = PolicyTimeConfig(
        physics_hz=60, policy_hz=24,
        observation_horizon=1, action_horizon=2)
    dataset = EpisodeWindowDataset(
        [path], WindowSpec(
            observation_horizon=1, action_horizon=2,
            camera_name=None, policy_time_config=timing,
            include_tactile_rgb=True, include_tactile_markers=True))
    initial = dataset[0]
    assert initial["timestamp"][0] == 0
    assert initial["tactile_rgb_indices"]["gel_left"][0] == -1
    assert initial["tactile_marker_indices"][0] == -1
    second = dataset[1]
    assert second["timestamp"][0] == pytest.approx(1 / 24)
    assert second["tactile_rgb_timestamp"]["gel_left"][0] == pytest.approx(2 / 60)
    assert second["tactile_rgb_age_s"]["gel_left"][0] >= 0
    assert second["tactile_marker_timestamp"][0] == pytest.approx(2 / 60)
    assert second["tactile_marker_timestamp"][0] <= second["timestamp"][0]


def test_tactile_rgb_hwc_layout_is_lazy_and_preserves_uint8(tmp_path):
    path = _multimodal_episode(tmp_path)
    dataset = EpisodeWindowDataset(
        [path], WindowSpec(
            observation_horizon=1, action_horizon=1,
            camera_name=None, rgb_channels_first=False,
            include_tactile_rgb=True))
    initial = dataset[0]
    assert initial["tactile_rgb"]["gel_left"].shape == (1, 5, 2, 3)
    assert initial["tactile_rgb"]["gel_left"].dtype == np.uint8
    assert not initial["tactile_rgb"]["gel_left"].any()
    later = dataset[2]
    assert later["tactile_rgb"]["gel_right"][0, 0, 0, 0] == 100


def test_requested_multimodal_streams_fail_clearly_when_missing(tmp_path):
    path = _episode(tmp_path)
    with pytest.raises(ValueError, match="requested tactile RGB is missing"):
        EpisodeWindowDataset(
            [path], WindowSpec(include_tactile_rgb=True))
    with pytest.raises(ValueError, match="requested tactile markers are missing"):
        EpisodeWindowDataset(
            [path], WindowSpec(include_tactile_markers=True))


def test_no_camera_mode_and_legacy_window_spec_positions_remain_compatible(
        tmp_path):
    path = _episode(tmp_path)
    # The two new switches are appended after all legacy positional fields.
    legacy = WindowSpec(2, 2, None, "previous", False, False, True, None)
    sample = EpisodeWindowDataset([path], legacy)[0]
    assert "rgb" not in sample
    assert sample["proprio"].shape == (2, 18)
    assert sample["actions"].shape == (2, 9)


def test_multimodal_numpy_and_torch_conversion_preserves_window_bounds(
        tmp_path, monkeypatch):
    path = _multimodal_episode(tmp_path)
    spec = WindowSpec(
        observation_horizon=2, action_horizon=3,
        camera_name=None, include_tactile_rgb=True,
        include_tactile_markers=True)
    numpy_dataset = EpisodeWindowDataset([path], spec)
    last = numpy_dataset[len(numpy_dataset) - 1]
    assert last["proprio"].shape == (2, 18)
    assert last["actions"].shape == (3, 9)
    assert last["action_end_timestamps"][-1] <= load_episode(path)["timestamps"][-1]

    fake_torch = SimpleNamespace(
        from_numpy=lambda value: ("tensor", value.shape, value.dtype))
    monkeypatch.setitem(sys.modules, "torch", fake_torch)
    torch_sample = EpisodeWindowDataset(
        [path], spec, as_torch=True)[0]
    assert torch_sample["proprio"][0] == "tensor"
    assert torch_sample["actions"][0] == "tensor"
    assert torch_sample["tactile_rgb"]["gel_left"][0] == "tensor"
