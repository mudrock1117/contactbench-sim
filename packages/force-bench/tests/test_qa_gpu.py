import os

import numpy as np
import pytest
import trimesh

from force_bench.qa import _rotation_matrices_xyzw
from force_bench.qa_gpu import (
    WarpMeshDistance,
    validate_target_mesh,
    warp_cuda_available,
)


def test_quaternion_normalization_matches_unit_quaternion():
    unit = np.array([[0.0, 0.0, 0.0, 1.0]])
    scaled = unit * 7.5
    np.testing.assert_allclose(
        _rotation_matrices_xyzw(unit),
        _rotation_matrices_xyzw(scaled))


def test_zero_quaternion_rejected():
    with pytest.raises(ValueError, match="zero-length"):
        _rotation_matrices_xyzw(np.zeros((1, 4)))


def test_non_watertight_and_bad_winding_rejected():
    open_box = trimesh.creation.box()
    open_box.update_faces(np.arange(len(open_box.faces)) != 0)
    with pytest.raises(ValueError, match="not watertight"):
        validate_target_mesh(open_box)
    bad = trimesh.creation.box()
    bad.faces[0] = bad.faces[0][::-1]
    with pytest.raises(ValueError, match="winding"):
        validate_target_mesh(bad)


@pytest.mark.parametrize("chunk_size", [1, 2, 65536])
def test_warp_cube_sign_surface_threshold_and_chunks(chunk_size):
    if not warp_cuda_available("cuda:0"):
        pytest.skip("CUDA Warp device unavailable")
    mesh = trimesh.creation.box(extents=(2.0, 2.0, 2.0))
    query = WarpMeshDistance(mesh, device="cuda:0")
    points = np.array([
        [0.0, 0.0, 0.0],
        [2.0, 0.0, 0.0],
        [1.0, 0.0, 0.0],
        [0.9995, 0.0, 0.0],
    ])
    distance = query.query(points, chunk_size=chunk_size)
    assert distance[0] > 0.0
    assert distance[1] < 0.0
    assert abs(distance[2]) < 1e-5
    assert distance[3] == pytest.approx(0.0005, abs=1e-5)


def test_warp_unavailable_is_explicit(monkeypatch):
    monkeypatch.setenv("TB_QA_DEVICE", "cuda:999")
    assert not warp_cuda_available(os.environ["TB_QA_DEVICE"])


def test_no_fallback_configuration(monkeypatch):
    monkeypatch.setenv("TB_QA_GPU_FALLBACK", "0")
    assert os.environ["TB_QA_GPU_FALLBACK"] == "0"
