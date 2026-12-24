#!/usr/bin/env python3
"""Offline C3-Fast equivalence benchmark for an existing Allen-key rollout."""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

import numpy as np
import trimesh

from force_bench.appendix_tasks import _allen_key as AK
from force_bench.appendix_tasks import _hang_plate as HP
from force_bench.appendix_tasks._usb_kit import crop_box
from force_bench.qa import RolloutQA


def _geometry():
    key_raw = AK._load("allen_key/allen_key.stl")
    c_key = 0.5 * (key_raw.bounds[0] + key_raw.bounds[1])
    key_loc = AK.subdiv(key_raw, 0.0015)
    key_loc.apply_translation(-c_key)
    tip = AK.subdiv(crop_box(
        key_raw, (AK.KEY_TIP_CROP_X, None, None),
        (None, None, None)), 0.0006)
    tip.apply_translation(-c_key)

    screw = AK._load("screw_block/screw_6_5.stl")
    head = AK.subdiv(crop_box(
        screw, (None, None, AK.HEAD_CROP_Z),
        (None, None, None)), 0.0008)
    head.apply_transform(AK.step_to_world())
    screw_center = 0.5 * (head.bounds[0] + head.bounds[1])
    screw_loc = head.copy()
    screw_loc.apply_translation(-screw_center)
    vertices = screw_loc.vertices
    recess = vertices[
        (np.abs(vertices[:, 0]) < 0.0045)
        & (np.abs(vertices[:, 1]) < 0.0045)
        & (vertices[:, 2] >
           (AK.RECESS_FLOOR_Z - AK.HEAD_CROP_Z) - 0.0042 - 0.001)]
    pairs = [
        ("allen_key", tip, "screw", screw_loc),
        ("screw", trimesh.Trimesh(vertices=recess, process=False),
         "allen_key", key_loc),
    ]
    statics = []
    for stem in ("block_top", "block_bottom"):
        mesh = AK._load(f"screw_block/{stem}.stl")
        mesh.apply_transform(AK.step_to_world())
        center = 0.5 * (mesh.bounds[0] + mesh.bounds[1])
        statics.append((stem, mesh, center))
    box_c = np.array([
        0.5 * (AK.KEY_BOX_X0 + AK.KEY_TIP_CROP_X),
        0.0, AK.KEY_LEG_Z]) - c_key
    box_h = np.array([
        0.5 * (AK.KEY_TIP_CROP_X - AK.KEY_BOX_X0),
        AK.KEY_HALF, AK.KEY_HALF])
    return key_loc, pairs, statics, box_c, box_h


def _static_reference(qa, body_local, static_tm, center, name):
    local = static_tm.copy()
    center = np.asarray(center)
    local.apply_translation(-center)
    lo, hi = local.bounds[0] - 1e-6, local.bounds[1] + 1e-6
    query = trimesh.proximity.ProximityQuery(local)
    vertices = body_local.vertices
    if len(vertices) > 800:
        vertices = vertices[
            np.random.RandomState(0).choice(len(vertices), 800, replace=False)]
    vh = np.hstack([vertices, np.ones((len(vertices), 1))])
    frames = np.linspace(0, len(qa.t) - 1, 24).astype(int)
    worst, worst_t = 0.0, None
    for frame in frames:
        pose = qa.body_q[frame, qa._idx("allen_key")]
        transform = trimesh.transformations.quaternion_matrix(
            [pose[6], pose[3], pose[4], pose[5]])
        transform[:3, 3] = pose[:3] - center
        points = (transform @ vh.T).T[:, :3]
        points = points[((points > lo) & (points < hi)).all(axis=1)]
        distance = query.signed_distance(points) if len(points) else np.zeros(0)
        depth = float(distance.max()) if len(distance) else 0.0
        if depth > worst:
            worst, worst_t = depth, float(qa.t[frame])
    entry = {"max_depth_mm": round(worst * 1000, 3), "at_t": worst_t,
             "pass": bool(worst < 0.001)}
    pen = qa.report["checks"].setdefault(
        "penetration", {"pass": True, "tolerance_mm": 0.5, "pairs": {}})
    pen["pairs"][name] = entry
    pen["pass"] = bool(pen["pass"] and entry["pass"])


def _run(states, expert_log, backend):
    os.environ["TB_QA_BACKEND"] = backend
    optimized = backend != "reference"
    key_loc, pairs, statics, box_c, box_h = _geometry()
    qa = RolloutQA(states)
    qa.check_finite()
    qa.check_velocity()
    start = time.perf_counter()
    timings = {}
    stage = time.perf_counter()
    if optimized:
        qa.check_penetration(pairs, tol=0.0005, n_samples=240)
    else:
        qa.check_penetration_reference(pairs, tol=0.0005, n_samples=240)
    timings["mesh_penetration"] = time.perf_counter() - stage
    for stem, mesh, center in statics:
        stage = time.perf_counter()
        if optimized:
            HP.pen_static_fast(
                qa, "allen_key", key_loc, mesh, center,
                f"allen_key->{stem}", tol=0.001)
        else:
            _static_reference(
                qa, key_loc, mesh, center, f"allen_key->{stem}")
        timings[f"static_{stem}"] = time.perf_counter() - stage
    stage = time.perf_counter()
    if optimized:
        t_sat, overlap = AK.pad_key_overlap(states, box_c, box_h)
    else:
        t_sat, overlap = AK.pad_key_overlap_reference(
            states, box_c, box_h)
    timings["pad_key_overlap"] = time.perf_counter() - stage

    with np.load(expert_log, allow_pickle=True) as log:
        if "low_z" not in log:
            raise RuntimeError(
                "expert_log.npz lacks low_z; table-top penetration cannot "
                "be reconstructed without inventing geometry")
        zmin = float((np.asarray(log["low_z"]) - AK.Z0).min())
    pen = qa.report["checks"]["penetration"]
    pen["pairs"]["allen_key->table_top"] = {
        "min_vertex_z_above_top_mm": round(zmin / AK.MM, 3),
        "pass": bool(zmin > -0.001)}
    for side, name in enumerate((
            "fr3_leftfinger_pad->key_leg",
            "fr3_rightfinger_pad->key_leg")):
        index = int(np.argmax(overlap[:, side]))
        pen["pairs"][name] = {
            "max_depth_mm": round(
                float(max(overlap[index, side], 0.0)) / AK.MM, 3),
            "at_t": round(float(t_sat[index]), 2),
            "tolerance_mm": 0.75,
            "pass": bool(overlap[index, side] < 0.00075)}
    pen["pass"] = bool(all(
        entry.get("pass", True) for entry in pen["pairs"].values()))
    stage = time.perf_counter()
    qa.check_envelope(
        ["allen_key", "screw"],
        [-0.25, -0.25, AK.Z0 - 0.01],
        [0.35, 0.45, AK.Z0 + 0.40])
    timings["envelope"] = time.perf_counter() - stage
    qa.report["pass"] = all(
        check.get("pass", True)
        for check in qa.report["checks"].values())
    timings["total"] = time.perf_counter() - start
    return qa.report, overlap, timings


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("rollout_states", type=Path)
    parser.add_argument("--expert-log", type=Path)
    parser.add_argument(
        "--backends", default="reference,cpu_fast,warp_cuda")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--repeat", type=int, default=1)
    parser.add_argument("--warmup", type=int, default=0)
    parser.add_argument("--no-fallback", action="store_true")
    parser.add_argument("--reference-cache", type=Path)
    args = parser.parse_args()
    states = args.rollout_states
    expert_log = args.expert_log or states.with_name("expert_log.npz")
    for path in (states, expert_log):
        if not path.is_file():
            raise FileNotFoundError(path)
    os.environ["TB_QA_DEVICE"] = args.device
    os.environ["TB_QA_GPU_FALLBACK"] = "0" if args.no_fallback else "1"
    backends = [v.strip() for v in args.backends.split(",") if v.strip()]
    unknown = set(backends) - {"reference", "cpu_fast", "warp_cuda"}
    if unknown:
        raise ValueError(f"unknown backends: {sorted(unknown)}")

    runs = {}
    sat = {}
    reports = {}
    for backend in backends:
        print(f"[QA_BACKEND] benchmark starting backend={backend}", flush=True)
        for warmup in range(args.warmup):
            print(f"[QA_PROGRESS] backend={backend} warmup={warmup+1}/"
                  f"{args.warmup}", flush=True)
            _run(states, expert_log, backend)
        samples = []
        for repeat in range(args.repeat):
            print(f"[QA_PROGRESS] backend={backend} repeat={repeat+1}/"
                  f"{args.repeat}", flush=True)
            report, overlap, timing = _run(
                states, expert_log, backend)
            samples.append(timing)
            reports[backend], sat[backend] = report, overlap
        runs[backend] = samples

    result = {"runs": runs, "device": args.device}
    if "reference" in reports:
        reference = reports["reference"]
        result["reference_penetration_pairs"] = (
            reference["checks"]["penetration"]["pairs"])
        for backend in backends:
            if backend == "reference":
                continue
            delta = np.abs(sat["reference"] - sat[backend])
            result[backend] = {
                "sat_max_abs_error_m": float(delta.max(initial=0.0)),
                "sat_all_frames_equal": bool(np.allclose(
                    sat["reference"], sat[backend],
                    rtol=1e-12, atol=1e-12)),
                "penetration_pairs":
                    reports[backend]["checks"]["penetration"]["pairs"],
                "geometric_qa_matches_reference":
                    reports[backend]["pass"] == reference["pass"],
                "speedup_vs_reference": (
                    runs["reference"][-1]["total"]
                    / runs[backend][-1]["total"]),
            }
    result["full_appendix_qa_equivalence"] = None
    result["full_appendix_qa_note"] = (
        "Serialized rollout files lack the expert controller state dictionary; "
        "only geometric integrity QA is compared.")
    result["gpu_memory"] = "unavailable"
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
