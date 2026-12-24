"""Optional NVIDIA Warp CUDA signed-distance backend for rollout QA."""

from __future__ import annotations

import os
import time
from dataclasses import dataclass, field

import numpy as np


@dataclass
class WarpQAStats:
    bvh_build_s: float = 0.0
    transfer_s: float = 0.0
    compile_init_s: float = 0.0
    query_s: float = 0.0
    fallback_count: int = 0
    fallback_reasons: list[str] = field(default_factory=list)


def validate_target_mesh(mesh, pair_name="mesh"):
    if not bool(mesh.is_watertight):
        raise ValueError(f"{pair_name}: target mesh is not watertight")
    if not bool(mesh.is_winding_consistent):
        raise ValueError(f"{pair_name}: target mesh winding is inconsistent")
    if len(mesh.faces) == 0:
        raise ValueError(f"{pair_name}: target mesh has no triangles")


def warp_cuda_available(device="cuda:0"):
    try:
        import warp as wp
        wp.get_device(device)
        return bool(wp.is_cuda_available())
    except Exception:
        return False


_KERNEL = None


def _kernel():
    global _KERNEL
    if _KERNEL is not None:
        return _KERNEL
    import warp as wp

    @wp.kernel
    def signed_distance_kernel(
        mesh_id: wp.uint64,
        points: wp.array(dtype=wp.vec3),
        values: wp.array(dtype=wp.float32),
        valid: wp.array(dtype=wp.int32),
    ):
        i = wp.tid()
        p = points[i]
        query = wp.mesh_query_point_sign_winding_number(
            mesh_id, p, 1.0e6, 2.0, 0.5)
        if query.result:
            closest = wp.mesh_eval_position(
                mesh_id, query.face, query.u, query.v)
            # Warp: negative sign is inside. Trimesh: positive is inside.
            values[i] = -query.sign * wp.length(p - closest)
            valid[i] = 1
        else:
            values[i] = 0.0
            valid[i] = 0

    _KERNEL = signed_distance_kernel
    return _KERNEL


class WarpMeshDistance:
    """One target mesh/BVH reused across chunked point queries."""

    def __init__(self, mesh, device=None, stats=None):
        validate_target_mesh(mesh)
        import warp as wp
        self.wp = wp
        self.device = device or os.environ.get("TB_QA_DEVICE", "cuda:0")
        self.stats = stats or WarpQAStats()
        started = time.perf_counter()
        points = wp.array(
            np.asarray(mesh.vertices, dtype=np.float32),
            dtype=wp.vec3, device=self.device)
        indices = wp.array(
            np.asarray(mesh.faces, dtype=np.int32).reshape(-1),
            dtype=wp.int32, device=self.device)
        self.mesh = wp.Mesh(
            points=points, indices=indices,
            support_winding_number=True)
        wp.synchronize_device(self.device)
        self.stats.bvh_build_s += time.perf_counter() - started
        self._first_launch = True

    def query(self, points, chunk_size=None):
        wp = self.wp
        points = np.asarray(points, dtype=np.float32)
        chunk_size = int(chunk_size or os.environ.get(
            "TB_QA_GPU_CHUNK_SIZE", "65536"))
        if chunk_size <= 0:
            raise ValueError("TB_QA_GPU_CHUNK_SIZE must be positive")
        output = np.empty(len(points), dtype=np.float32)
        if not len(points):
            return output
        for begin in range(0, len(points), chunk_size):
            chunk = points[begin:begin + chunk_size]
            transfer = time.perf_counter()
            device_points = wp.array(
                chunk, dtype=wp.vec3, device=self.device)
            values = wp.empty(len(chunk), dtype=wp.float32, device=self.device)
            valid = wp.zeros(len(chunk), dtype=wp.int32, device=self.device)
            wp.synchronize_device(self.device)
            self.stats.transfer_s += time.perf_counter() - transfer
            query_start = time.perf_counter()
            wp.launch(
                _kernel(), dim=len(chunk),
                inputs=[self.mesh.id, device_points],
                outputs=[values, valid], device=self.device)
            wp.synchronize_device(self.device)
            elapsed = time.perf_counter() - query_start
            if self._first_launch:
                self.stats.compile_init_s += elapsed
                self._first_launch = False
            else:
                self.stats.query_s += elapsed
            transfer = time.perf_counter()
            host_values, host_valid = values.numpy(), valid.numpy()
            self.stats.transfer_s += time.perf_counter() - transfer
            if not np.all(host_valid):
                raise RuntimeError(
                    f"Warp mesh query failed for {int((host_valid == 0).sum())} points")
            output[begin:begin + len(chunk)] = host_values
        return output
