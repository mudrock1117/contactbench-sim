"""Pure geometry tests for the read-only R3-B2 audit."""
import numpy as np
import pytest

from force_bench.pi05.audit_cycle_recovery_geometry import (
    _resample,
    rotation_geometry,
    segment_geometry,
    translation_geometry,
)


def _pose(axis=(1.0, 0.0, 0.0), angle=0.0, xyz=(0.0, 0.0, 0.0)):
    axis = np.asarray(axis, np.float64)
    axis = axis / np.linalg.norm(axis)
    half = 0.5 * float(angle)
    quaternion = np.r_[axis * np.sin(half), np.cos(half)]
    return np.r_[np.asarray(xyz, np.float64), quaternion]


def _sequence(axis, angles, positions=None):
    if positions is None:
        positions = np.zeros((len(angles), 3))
    return np.stack([
        _pose(axis, angle, xyz)
        for angle, xyz in zip(angles, positions)
    ])


def test_pure_dominant_axis_rotation_is_efficient_and_on_axis():
    poses = _sequence((1, 0, 0), np.linspace(0.0, -1.2, 13))
    result = rotation_geometry(poses, np.array([1.0, 0.0, 0.0]))
    assert result["axis_efficiency"] == pytest.approx(1.0, abs=1e-10)
    assert result["off_axis_fraction"] == pytest.approx(0.0, abs=1e-10)
    assert result["dominant_cancellation_ratio"] == pytest.approx(0.0, abs=1e-10)
    assert result["alignment_weighted_mean"] == pytest.approx(1.0, abs=1e-10)


def test_pure_orthogonal_rotation_has_zero_axis_efficiency():
    poses = _sequence((0, 1, 0), np.linspace(0.0, 1.2, 13))
    result = rotation_geometry(poses, np.array([1.0, 0.0, 0.0]))
    assert result["axis_efficiency"] == pytest.approx(0.0, abs=1e-10)
    assert result["off_axis_fraction"] == pytest.approx(1.0, abs=1e-10)


def test_opposite_dominant_rotations_report_cancellation():
    angles = np.r_[np.linspace(0.0, 1.0, 11), np.linspace(0.9, 0.0, 10)]
    poses = _sequence((1, 0, 0), angles)
    result = rotation_geometry(poses, np.array([1.0, 0.0, 0.0]))
    assert result["dominant_abs_arc_rad"] > 1.9
    assert abs(result["signed_dominant_rotation_rad"]) < 1e-10
    assert result["dominant_cancellation_ratio"] == pytest.approx(1.0, abs=1e-10)


def test_translation_path_net_and_efficiency():
    positions = np.array([[0, 0, 0], [0.01, 0, 0], [0.01, 0.01, 0]])
    poses = _sequence((0, 0, 1), [0.0] * 3, positions)
    result = translation_geometry(poses)
    assert result["translation_path_m"] == pytest.approx(0.02)
    assert result["net_translation_m"] == pytest.approx(np.sqrt(2.0) * 0.01)
    assert result["path_efficiency"] == pytest.approx(np.sqrt(2.0) / 2.0)


def test_translation_is_expressed_in_segment_start_frame():
    # Start frame is +90 degrees around world Z: world +Y is local +X.
    positions = np.array([[0, 0, 0], [0, 0.02, 0]])
    poses = _sequence((0, 0, 1), [np.pi / 2, np.pi / 2], positions)
    result = translation_geometry(poses)
    np.testing.assert_allclose(
        result["endpoint_translation_start_frame_m"],
        [0.02, 0.0, 0.0], atol=1e-12)


def test_resampling_has_fixed_length_and_preserves_endpoints():
    values = np.array([[0.0, 2.0], [1.0, 4.0], [3.0, 8.0]])
    sampled = _resample(values, 64)
    assert sampled.shape == (64, 2)
    np.testing.assert_allclose(sampled[0], values[0])
    np.testing.assert_allclose(sampled[-1], values[-1])


def test_near_zero_motion_is_finite_and_has_no_nan():
    poses = _sequence((1, 0, 0), [0.0, 0.0])
    result = segment_geometry(
        poses, np.array([0.0, 1.0 / 60.0]), np.array([1.0, 0.0, 0.0]))
    scalars = [
        result["axis_efficiency"], result["off_axis_fraction"],
        result["dominant_cancellation_ratio"], result["path_efficiency"],
    ]
    assert np.isfinite(scalars).all()
    assert np.isfinite(np.asarray(result["trajectory_64"])).all()


def test_invalid_axis_fails_fast():
    poses = _sequence((1, 0, 0), [0.0, 0.1])
    with pytest.raises(ValueError, match="cycle axis"):
        rotation_geometry(poses, np.zeros(3))


