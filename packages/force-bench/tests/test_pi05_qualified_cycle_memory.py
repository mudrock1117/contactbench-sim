import copy
import numpy as np
import pytest

from force_bench.robot.eef_action import pose_xyzw_to_matrix
from force_bench.pi05.audit_qualified_cycle_memory import (
    _canonical_tcp_poses, replay_failure_rollout,
)

from force_bench.pi05.progress_memory import (
    STATE_CONTRACT_QUALIFIED31, STATE_CONTRACT_PERSISTENCE32,
    state_dim_for_contract,
)
from force_bench.pi05.qualified_cycle_memory import (
    QualifiedCycleMemory,
    build_qualified_cycle_memory,
    calibrate_qualified_cycle_memory,
    qualification_score,
    QUALIFIED_CYCLE_MEMORY_VERSION,
)


def _pose(angle, x=0.0):
    return np.array([x, 0.0, 0.0, np.sin(angle/2), 0.0, 0.0,
                     np.cos(angle/2)], dtype=np.float64)


def _trajectory(cycles=4, include_transition=True):
    angles = [0.0]
    positions = [0.0]
    for _ in range(cycles):
        for delta in np.linspace(0.0, 1.49, 76)[1:]:
            angles.append(angles[-1] + 1.49 / 75)
            positions.append(positions[-1] + 0.0066 / 75)
        for delta in np.linspace(0.0, -1.52, 92)[1:]:
            angles.append(angles[-1] - 1.52 / 91)
            positions.append(positions[-1] + 0.008 / 91)
    if include_transition:
        for _ in range(30):
            angles.append(angles[-1] + 0.60 / 30)
            positions.append(positions[-1] + 0.004 / 30)
        for _ in range(20):
            angles.append(angles[-1] - 0.30 / 20)
            positions.append(positions[-1] + 0.03 / 20)
    poses = np.stack([_pose(a, x) for a, x in zip(angles, positions)])
    times = np.arange(len(poses), dtype=np.float64) / 60.0
    return poses, times


def test_train_calibration_deterministic_and_nonprivileged():
    sequences = [_trajectory(cycles=4)[0] for _ in range(3)]
    timestamps = [_trajectory(cycles=4)[1] for _ in range(3)]
    a = calibrate_qualified_cycle_memory(sequences, timestamps)
    b = calibrate_qualified_cycle_memory(sequences, timestamps)
    assert a == b
    assert a["fit_split"] == "train"
    assert a["privileged_labels_used"] is False
    assert a["seed35_read"] is False
    assert np.asarray(a["cycle_axis"])[0] > 0.99
    assert 1.3 < a["reference_positive_rotation_rad"] < 1.6


def test_qualification_rejects_small_and_extraction_like_segments():
    poses, times = _trajectory(cycles=5)
    calibration = calibrate_qualified_cycle_memory([poses], [times])
    canonical = {
        "direction": 1,
        "signed_rotation_rad": calibration["positive_rotation"]["median"],
        "so3_arc_rad": calibration["positive_arc"]["median"],
    }
    extraction = {"direction": 1, "signed_rotation_rad": 0.60,
                  "so3_arc_rad": 0.81}
    assert qualification_score(canonical, calibration) > 0.75
    assert qualification_score(extraction, calibration) < 0.10
    for value in (0.04, 0.16, 0.28):
        small = {"direction": 1, "signed_rotation_rad": value,
                 "so3_arc_rad": value + 0.05}
        assert qualification_score(small, calibration) < 0.05
    assert qualification_score(
        {"direction": -1, "signed_rotation_rad": -1.52,
         "so3_arc_rad": 1.75}, calibration) == 0.0


def test_state_is_7d_bounded_reset_and_privileged_independent():
    poses, times = _trajectory(cycles=3)
    calibration = calibrate_qualified_cycle_memory([poses], [times])
    memory = QualifiedCycleMemory(calibration)
    rows = np.stack([memory.update(p, t) for p, t in zip(poses, times)])
    assert rows.shape == (len(poses), 7)
    assert np.isfinite(rows).all()
    assert np.all((rows[:, 5:] >= 0) & (rows[:, 5:] <= 1))
    before = rows.copy()
    # q/ph are deliberately absent from the API and cannot affect state.
    q = np.linspace(-10, 0, len(poses))
    ph = np.arange(len(poses)) % 5
    assert q.shape == ph.shape == (len(poses),)
    other = QualifiedCycleMemory(copy.deepcopy(calibration))
    after = np.stack([other.update(p, t) for p, t in zip(poses, times)])
    np.testing.assert_array_equal(before, after)
    reset = other.reset(poses[0], 0.0)
    np.testing.assert_array_equal(reset, np.zeros(7, np.float32))


def test_missing_or_privileged_calibration_fails_fast():
    with pytest.raises(ValueError, match="missing"):
        QualifiedCycleMemory({})
    poses, times = _trajectory(cycles=3)
    calibration = calibrate_qualified_cycle_memory([poses], [times])
    calibration["privileged_labels_used"] = True
    with pytest.raises(ValueError, match="Privileged|privileged"):
        QualifiedCycleMemory(calibration)


def test_registered_state_contracts_and_openpi_dimension_are_exact():
    from force_bench.pi05.dataset import ContactBenchInputs, MODEL_ACTION_DIM

    assert state_dim_for_contract(STATE_CONTRACT_QUALIFIED31) == 31
    assert state_dim_for_contract(STATE_CONTRACT_PERSISTENCE32) == 32
    assert MODEL_ACTION_DIM == 32

    transform = ContactBenchInputs(model_type=None)
    base = {
        "wrist_rgb": np.zeros((240, 320, 3), np.uint8),
        "prompt": "test",
    }
    for dimension in (10, 24, 30, 31, 32):
        output = transform({**base, "state": np.zeros(dimension, np.float32)})
        assert output["state"].shape == (dimension,)
    for dimension in (0, 9, 29, 33):
        with pytest.raises(ValueError, match="state must be finite shape"):
            transform({**base, "state": np.zeros(dimension, np.float32)})


def test_failure_like_small_reversals_do_not_accumulate_progress():
    poses, times = _trajectory(cycles=4, include_transition=False)
    calibration = calibrate_qualified_cycle_memory([poses], [times])
    memory = QualifiedCycleMemory(calibration)
    for pose, timestamp in zip(poses, times):
        memory.update(pose, timestamp)
    before = memory.effective_stroke_sum
    angle = float(2 * np.arctan2(poses[-1, 3], poses[-1, 6]))
    timestamp = float(times[-1])
    for amount in (-0.567, 0.039, -0.156, 0.277, -0.168, 0.164, -0.769):
        steps = max(2, int(abs(amount) / 0.02))
        for _ in range(steps):
            angle += amount / steps
            timestamp += 1.0 / 60.0
            memory.update(_pose(angle), timestamp)
    assert memory.effective_stroke_sum - before < 0.10
    assert 0.0 <= memory.qualified_progress <= 1.0
    assert 0.0 <= memory.current_completion <= 1.0


def test_offline_builder_and_online_runtime_are_identical():
    poses, times = _trajectory(cycles=3)
    calibration = calibrate_qualified_cycle_memory([poses], [times])
    _, offline, _ = build_qualified_cycle_memory(poses, times, calibration)
    online_memory = QualifiedCycleMemory(calibration)
    online = np.stack([
        online_memory.update(pose, timestamp)
        for pose, timestamp in zip(poses, times)
    ])
    np.testing.assert_array_equal(offline, online)


def test_r3a3_contract_guards_are_present_without_changing_old_contracts():
    from pathlib import Path
    root = Path(__file__).parents[1] / "src" / "force_bench" / "pi05"
    dataset = (root / "dataset.py").read_text(encoding="utf-8")
    config = (root / "config.py").read_text(encoding="utf-8")
    runtime = (root / "run_closed_loop.py").read_text(encoding="utf-8")
    assert "R3-A3 state contract requires train-fitted qualification calibration" in dataset
    assert "R3A3_QUALIFIED31_ASSET_ID" in config
    assert "QualifiedCycleMemory" in runtime
    assert "add_physics_frame_observer(update_qualified_cycle_memory)" in runtime
    assert "STATE_CONTRACT_CYCLE30: 30" in (root / "progress_memory.py").read_text(encoding="utf-8")
    assert "STATE_CONTRACT_PROGRESS24: 24" in (root / "progress_memory.py").read_text(encoding="utf-8")


def test_failure_replay_accepts_pose7_and_se3_with_identical_qualification(tmp_path):
    poses, timestamps = _trajectory(cycles=3)
    calibration = calibrate_qualified_cycle_memory([poses], [timestamps])
    matrices = np.stack([pose_xyzw_to_matrix(pose) for pose in poses])
    pose_path = tmp_path / "pose7.npz"
    matrix_path = tmp_path / "matrix.npz"
    screw = np.linspace(-1.0, 0.0, len(poses))
    np.savez(pose_path, timestamp=timestamps, tcp_world=poses,
             screw_angle_rad=screw)
    np.savez(matrix_path, timestamp=timestamps, tcp_world=matrices,
             screw_angle_rad=screw)
    pose_report = replay_failure_rollout(pose_path, calibration)
    matrix_report = replay_failure_rollout(matrix_path, calibration)
    for key in ("at_23_93_s", "at_27_58_s", "final"):
        assert pose_report[key] == matrix_report[key]
    assert (pose_report["post_23_93_completed_segments"]
            == matrix_report["post_23_93_completed_segments"])


def test_matrix_pose_adapter_round_trip_matches_original_se3():
    poses, _ = _trajectory(cycles=1)
    matrices = np.stack([pose_xyzw_to_matrix(pose) for pose in poses[::17]])
    converted = _canonical_tcp_poses(matrices)
    reconstructed = np.stack([
        pose_xyzw_to_matrix(pose) for pose in converted])
    np.testing.assert_allclose(reconstructed, matrices, rtol=0.0, atol=1e-6)
    pose7 = _canonical_tcp_poses(poses[::17])
    np.testing.assert_allclose(
        np.stack([pose_xyzw_to_matrix(pose) for pose in pose7]),
        matrices, rtol=0.0, atol=1e-6)


def test_matrix_pose_adapter_rejects_malformed_and_nonfinite():
    malformed = np.eye(4, dtype=np.float64)[None]
    malformed[0, 3, 0] = 1.0
    with pytest.raises(ValueError, match="homogeneous"):
        _canonical_tcp_poses(malformed)
    malformed = np.eye(4, dtype=np.float64)[None]
    malformed[0, :3, :3] *= 2.0
    with pytest.raises(ValueError, match="proper SO\\(3\\)"):
        _canonical_tcp_poses(malformed)
    nonfinite = np.eye(4, dtype=np.float64)[None]
    nonfinite[0, 0, 0] = np.nan
    with pytest.raises(ValueError, match="finite"):
        _canonical_tcp_poses(nonfinite)


def test_current_completion_is_directional_monotonic_then_overshoot_qualified():
    poses, times = _trajectory(cycles=4)
    calibration = calibrate_qualified_cycle_memory([poses], [times])
    memory = QualifiedCycleMemory(calibration)
    memory.reset(poses[0], times[0])
    median = float(calibration["positive_rotation"]["median"])
    scale = float(calibration["positive_rotation"]["scale"])

    memory._tracker._direction = -1
    memory._tracker._segment_signed = -median
    assert memory.current_completion == 0.0

    memory._tracker._direction = 1
    memory._tracker._segment_signed = 0.20 * median
    early = memory.current_completion
    memory._tracker._segment_signed = 0.60 * median
    later = memory.current_completion
    assert 0.0 < early < later < 1.0

    memory._tracker._segment_signed = median
    assert memory.current_completion == pytest.approx(1.0)

    memory._tracker._segment_signed = median + 4.0 * scale
    overshoot = memory.current_completion
    assert 0.0 <= overshoot < 0.01
    assert np.isfinite(overshoot)
    assert QUALIFIED_CYCLE_MEMORY_VERSION == (
        "qualified_proprioceptive_cycle_memory_v2")


def test_completion_observation_does_not_change_completed_qualification():
    poses, times = _trajectory(cycles=5)
    calibration = calibrate_qualified_cycle_memory([poses], [times])
    observed = QualifiedCycleMemory(copy.deepcopy(calibration))
    baseline = QualifiedCycleMemory(copy.deepcopy(calibration))
    observed_rows = []
    baseline_rows = []
    for pose, timestamp in zip(poses, times):
        observed_rows.append(observed.update(pose, timestamp))
        _ = observed.current_completion
        baseline_rows.append(baseline.update(pose, timestamp))
    assert observed.events == baseline.events
    assert observed.effective_stroke_sum == baseline.effective_stroke_sum
    assert observed.qualified_progress == baseline.qualified_progress
    np.testing.assert_array_equal(
        np.asarray(observed_rows)[:, 5], np.asarray(baseline_rows)[:, 5])


def test_v1_calibration_cannot_be_silently_used_as_v2():
    poses, times = _trajectory(cycles=3)
    calibration = calibrate_qualified_cycle_memory([poses], [times])
    calibration["memory_version"] = "qualified_proprioceptive_cycle_memory_v1"
    with pytest.raises(ValueError, match="memory version mismatch"):
        QualifiedCycleMemory(calibration)
