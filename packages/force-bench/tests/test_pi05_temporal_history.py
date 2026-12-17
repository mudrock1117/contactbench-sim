import numpy as np
import pytest

from force_bench.pi05.temporal_history import (
    TEMPORAL_HISTORY_DIM,
    TEMPORAL_HISTORY_LENGTH,
    TemporalHistoryBuffer,
    build_temporal_history,
    causal_history_at,
    measured_delta,
    normalize_history,
)


def _pose(x=0.0, angle=0.0):
    return np.array([x, 0, 0, 0, 0, np.sin(angle / 2), np.cos(angle / 2)])


def test_delta_translation_so3_and_gripper():
    delta = measured_delta(_pose(), 0.02, _pose(0.01, 0.2), 0.023)
    np.testing.assert_allclose(delta[:3], [0.01, 0, 0], atol=1e-7)
    np.testing.assert_allclose(delta[3:6], [0, 0, 0.2], atol=1e-6)
    np.testing.assert_allclose(delta[6], 0.003, atol=1e-7)


def test_zero_left_padding_truncation_and_reset():
    buffer = TemporalHistoryBuffer()
    first = buffer.update(_pose(), 0.02)
    assert first.shape == (48, 7)
    assert np.count_nonzero(first) == 0
    for index in range(1, 55):
        value = buffer.update(_pose(index / 1000), 0.02 + index / 10000)
    assert value.shape == (TEMPORAL_HISTORY_LENGTH, TEMPORAL_HISTORY_DIM)
    assert np.all(value[:, 0] > 0)
    buffer.reset()
    assert not np.any(buffer.snapshot())
    assert not np.any(buffer.update(_pose(10), 0.05))


def test_offline_online_are_elementwise_identical():
    poses = np.stack([_pose(index / 1000, index * 0.01) for index in range(70)])
    widths = 0.02 + np.arange(70) * 1e-5
    offline = build_temporal_history(poses, widths)
    online_buffer = TemporalHistoryBuffer()
    online = np.stack([
        online_buffer.update(pose, width)
        for pose, width in zip(poses, widths)
    ])
    np.testing.assert_allclose(offline, online, rtol=0, atol=0)


def test_causal_policy_rate_history_never_uses_future():
    times = np.arange(121, dtype=np.float64) / 60
    poses = np.stack([_pose(value) for value in times])
    widths = np.full(len(times), 0.02)
    history, indices = causal_history_at(poses, widths, times, 1.0)
    assert history.shape == (48, 7)
    assert np.all(times[indices] <= 1.0 + 1e-8)
    assert indices[-1] == 60


def test_history_normalization_shares_one_7d_statistic():
    history = np.ones((48, 7), np.float32)
    normalized = normalize_history(history, {
        "mean": np.arange(7, dtype=np.float32),
        "std": np.ones(7, np.float32),
    })
    np.testing.assert_allclose(normalized[0], normalized[-1])
    assert np.isfinite(normalized).all()


def test_malformed_or_nonfinite_input_fails_fast():
    with pytest.raises(ValueError):
        measured_delta(np.zeros(6), 0.0, _pose(), 0.0)
    with pytest.raises(ValueError):
        measured_delta(_pose(), 0.0, _pose(np.nan), 0.0)

