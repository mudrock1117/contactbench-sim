"""R3-A1 non-privileged measured path memory contracts."""
import numpy as np
import pytest

from force_bench.pi05.progress_memory import (
    MeasuredPathMemory,
    PROGRESS_MEMORY_DIM,
    STATE_CONTRACT_LEGACY,
    STATE_CONTRACT_PROGRESS24,
    build_measured_path_memory,
    causal_memory_at,
    state_dim_for_contract,
)


def _pose(x=0.0, y=0.0, z=0.0, angle=0.0, sign=1.0):
    return np.array([
        x, y, z, 0.0, 0.0,
        sign * np.sin(angle / 2.0),
        sign * np.cos(angle / 2.0),
    ])


def test_reset_is_identity_and_zero_accumulators():
    memory = MeasuredPathMemory()
    value = memory.reset(_pose(x=0.4), 0.03, 0.0)
    np.testing.assert_allclose(value[:3], 0.0)
    np.testing.assert_allclose(value[3:9], [1, 0, 0, 0, 1, 0])
    np.testing.assert_allclose(value[9:], 0.0)
    assert value.dtype == np.float32


def test_translation_and_signed_rotation_accumulate_separately():
    memory = MeasuredPathMemory()
    memory.reset(_pose(), 0.03, 0.0)
    translated = memory.update(_pose(x=0.01), 0.03, 1 / 60)
    assert translated[9] == pytest.approx(0.01)
    np.testing.assert_allclose(translated[10:13], 0.0, atol=1e-8)

    positive = memory.update(_pose(x=0.01, angle=0.2), 0.03, 2 / 60)
    assert positive[10] == pytest.approx(0.2)
    assert positive[11] == pytest.approx(0.2)
    assert positive[12] == pytest.approx(0.0)

    unwound = memory.update(_pose(x=0.01, angle=-0.1), 0.032, 3 / 60)
    assert unwound[10] == pytest.approx(0.5)
    assert unwound[11] == pytest.approx(0.2)
    assert unwound[12] == pytest.approx(0.3)
    assert unwound[13] == pytest.approx(0.002)


def test_quaternion_sign_flip_and_repeated_timestamp_are_idempotent():
    memory = MeasuredPathMemory()
    first = memory.reset(_pose(angle=0.4), 0.03, 0.0)
    flipped = memory.update(_pose(angle=0.4, sign=-1.0), 0.03, 1 / 60)
    np.testing.assert_allclose(flipped, first, atol=1e-7)
    repeated = memory.update(_pose(angle=0.4, sign=-1.0), 0.03, 1 / 60)
    np.testing.assert_array_equal(repeated, flipped)
    with pytest.raises(ValueError, match="repeated timestamp"):
        memory.update(_pose(x=0.01, angle=0.4, sign=-1.0), 0.03, 1 / 60)


def test_timestamp_regression_and_nonfinite_are_rejected():
    memory = MeasuredPathMemory()
    memory.reset(_pose(), 0.03, 1.0)
    with pytest.raises(ValueError, match="backwards"):
        memory.update(_pose(), 0.03, 0.9)
    invalid = _pose()
    invalid[0] = np.nan
    with pytest.raises(ValueError, match="finite"):
        memory.update(invalid, 0.03, 2.0)


def test_episode_reset_clears_memory_but_snapshot_does_not():
    memory = MeasuredPathMemory()
    memory.reset(_pose(), 0.03, 0.0)
    memory.update(_pose(x=0.02), 0.04, 1 / 60)
    before_replan = memory.snapshot()
    after_replan = memory.snapshot()
    np.testing.assert_array_equal(after_replan, before_replan)
    reset = memory.reset(_pose(x=1.0), 0.02, 0.0)
    np.testing.assert_allclose(reset[9:], 0.0)


def test_offline_builder_is_online_update_equivalent_and_causal():
    poses = np.stack([
        _pose(),
        _pose(x=0.01, angle=0.1),
        _pose(x=0.02, angle=-0.1),
    ])
    widths = np.array([0.03, 0.031, 0.029])
    times = np.array([0.0, 1 / 60, 2 / 60])
    offline_times, offline = build_measured_path_memory(
        poses, widths, times)
    online_memory = MeasuredPathMemory()
    online = np.stack([
        online_memory.update(pose, width, timestamp)
        for pose, width, timestamp in zip(poses, widths, times)
    ])
    np.testing.assert_allclose(offline, online, rtol=0, atol=1e-7)
    value, index = causal_memory_at(
        offline_times, offline, 1.5 / 60)
    assert index == 1
    np.testing.assert_array_equal(value, offline[1])
    with pytest.raises(IndexError, match="precedes"):
        causal_memory_at(offline_times, offline, -1e-6)


def test_state_contract_dimensions_are_explicit():
    assert state_dim_for_contract(STATE_CONTRACT_LEGACY) == 10
    assert state_dim_for_contract(STATE_CONTRACT_PROGRESS24) == 24
    with pytest.raises(ValueError, match="unsupported"):
        state_dim_for_contract("guess-from-shape")


def test_near_pi_rotation_is_finite():
    memory = MeasuredPathMemory()
    memory.reset(_pose(), 0.03, 0.0)
    result = memory.update(_pose(angle=np.pi - 1e-8), 0.03, 1 / 60)
    assert result.shape == (PROGRESS_MEMORY_DIM,)
    assert np.isfinite(result).all()
    assert result[10] == pytest.approx(np.pi, abs=1e-5)
