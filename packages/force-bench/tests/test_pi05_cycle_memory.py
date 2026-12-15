"""R3-A2 cycle-aware proprioceptive memory unit contracts."""
import numpy as np
import pytest

from force_bench.pi05.cycle_memory import (
    CYCLE_MEMORY_DIM,
    CycleMemory,
    build_cycle_memory,
    calibrate_cycle_axis,
)
from force_bench.pi05.progress_memory import (
    MeasuredPathMemory,
    STATE_CONTRACT_CYCLE30,
    build_measured_path_memory,
    state_dim_for_contract,
)


def _pose_x(angle):
    return np.array([
        0.0, 0.0, 0.0,
        np.sin(angle / 2.0), 0.0, 0.0, np.cos(angle / 2.0),
    ], dtype=np.float64)


def _trajectory():
    angles = np.r_[
        np.linspace(0.0, 0.6, 31),
        np.linspace(0.58, -0.2, 40),
        np.linspace(-0.18, 0.5, 35),
    ]
    poses = np.stack([_pose_x(angle) for angle in angles])
    times = np.arange(len(poses), dtype=np.float64) / 60.0
    return poses, times


def test_cycle_state_contract_is_strictly_30d():
    assert state_dim_for_contract(STATE_CONTRACT_CYCLE30) == 30


def test_cycle_reset_is_zero_and_identity_independent():
    memory = CycleMemory(axis=[1.0, 0.0, 0.0])
    value = memory.reset(_pose_x(1.2), 0.0)
    assert value.shape == (CYCLE_MEMORY_DIM,)
    assert value.dtype == np.float32
    np.testing.assert_array_equal(value, np.zeros(6, np.float32))
    assert memory.reversal_count == 0


def test_positive_negative_positive_rotation_detects_two_reversals():
    poses, times = _trajectory()
    _, values, memory = build_cycle_memory(
        poses, times, axis=[1.0, 0.0, 0.0])
    assert memory.reversal_count == 2
    assert len(memory.reversal_timestamps) == 2
    assert memory.reversal_timestamps[0] < memory.reversal_timestamps[1]
    assert values[-1, 5] == pytest.approx(2.0 / 3.0)
    assert memory.segment_displacements[0] > 0
    assert memory.segment_displacements[1] < 0


def test_deadband_jitter_does_not_increment_reversal_count():
    angles = np.tile([0.0, 0.004, -0.004], 30)
    memory = CycleMemory(axis=[1.0, 0.0, 0.0])
    for index, angle in enumerate(angles):
        memory.update(_pose_x(angle), index / 60.0)
    assert memory.reversal_count == 0
    assert memory.reversal_timestamps == ()


def test_offline_and_online_cycle_memory_are_frame_exact():
    poses, times = _trajectory()
    _, offline, _ = build_cycle_memory(
        poses, times, axis=[1.0, 0.0, 0.0])
    online_memory = CycleMemory(axis=[1.0, 0.0, 0.0])
    online = np.stack([
        online_memory.update(pose, timestamp)
        for pose, timestamp in zip(poses, times)
    ])
    np.testing.assert_allclose(offline, online, rtol=0, atol=1e-7)


def test_privileged_q_phase_changes_cannot_change_cycle_state():
    poses, times = _trajectory()
    _, first, _ = build_cycle_memory(
        poses, times, axis=[1.0, 0.0, 0.0])
    # q and phase are deliberately unrelated arrays and are never accepted by
    # the builder API. Changing them cannot affect the measured-pose result.
    q = np.linspace(-10.0, 0.0, len(poses))
    phase = np.arange(len(poses)) % 7
    q[:] = q[::-1]
    phase[:] = 99
    _, second, _ = build_cycle_memory(
        poses, times, axis=[1.0, 0.0, 0.0])
    np.testing.assert_array_equal(first, second)


def test_train_axis_calibration_is_deterministic_and_sign_fixed():
    poses, _ = _trajectory()
    axis_a, report_a = calibrate_cycle_axis([poses, poses])
    axis_b, report_b = calibrate_cycle_axis([poses, poses])
    np.testing.assert_allclose(axis_a, [1.0, 0.0, 0.0], atol=1e-7)
    np.testing.assert_array_equal(axis_a, axis_b)
    assert report_a == report_b
    assert report_a["fit_split"] == "train"
    assert report_a["privileged_labels_used"] is False


def test_training_and_online_state30_memory_are_identical_per_frame():
    poses, times = _trajectory()
    widths = np.linspace(0.03, 0.032, len(poses))
    _, path_offline = build_measured_path_memory(
        poses, widths, times)
    _, cycle_offline, _ = build_cycle_memory(
        poses, times, axis=[1.0, 0.0, 0.0])
    state10 = np.tile(
        np.asarray([0, 0, 0, 1, 0, 0, 0, 1, 0, 0.03], np.float32),
        (len(poses), 1))
    offline_state30 = np.concatenate(
        (state10, path_offline, cycle_offline), axis=1)

    path_online = MeasuredPathMemory()
    cycle_online = CycleMemory(axis=[1.0, 0.0, 0.0])
    online_rows = []
    for pose, width, timestamp, base in zip(
            poses, widths, times, state10):
        online_rows.append(np.concatenate((
            base,
            path_online.update(pose, width, timestamp),
            cycle_online.update(pose, timestamp),
        )))
    online_state30 = np.asarray(online_rows, dtype=np.float32)
    assert offline_state30.shape == (len(poses), 30)
    np.testing.assert_allclose(
        offline_state30, online_state30, rtol=0, atol=1e-7)
