"""Offline fixed-camera MP4 rendering from an exact rollout_states.npz."""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from force_bench.data.compare_wrist_mounts import load_full_states
from force_bench.teleop.camera import TeleopCamera
from force_bench.teleop.scenes import load_scene


def render_rollout_video(
        states_path, output, *,
        scene_name="tighten_screw_with_allen_key_from_table",
        width=960, height=720, fps=None):
    """Rebuild a task scene and render recorded states without stepping physics."""
    states_path, output = Path(states_path), Path(output)
    _, times, body_q, body_qd = load_full_states(
        states_path.parent, states_path)
    scene = load_scene(scene_name, args=())
    rig = scene.rig
    expected_q = (rig.model.body_count, 7)
    expected_qd = (rig.model.body_count, 6)
    if body_q.shape[1:] != expected_q or body_qd.shape[1:] != expected_qd:
        raise ValueError(
            "recorded body arrays do not match reconstructed scene topology")
    definition = (
        getattr(rig, "collection_fixed_camera", None)
        or getattr(rig, "collection_camera", None))
    if definition is None:
        raise ValueError("scene does not define a fixed diagnostic camera")
    width, height = int(width), int(height)
    if width < 1 or height < 1:
        raise ValueError("width and height must be positive")
    if fps is None:
        if len(times) < 2:
            raise ValueError("at least two states are required to infer fps")
        fps = int(round(1.0 / float(np.median(np.diff(times)))))
    fps = int(fps)
    if fps < 1:
        raise ValueError("fps must be positive")

    camera = TeleopCamera(
        rig.model, definition["position"], definition["target"],
        width=width, height=height,
        fov_deg=float(definition.get("fov_deg", 40.0)))
    output.parent.mkdir(parents=True, exist_ok=True)
    import imageio.v2 as imageio
    writer = imageio.get_writer(
        output, fps=fps, codec="libx264", macro_block_size=8,
        pixelformat="yuv420p",
        ffmpeg_params=["-crf", "16", "-preset", "medium"])
    try:
        for q, qd in zip(body_q, body_qd):
            rig.s0.body_q.assign(q)
            rig.s0.body_qd.assign(qd)
            writer.append_data(np.asarray(camera.render(rig.s0)).copy())
    finally:
        writer.close()
        runtime = getattr(scene, "task_physics", None)
        if runtime is not None:
            runtime.restore()
    return output


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("states", help="rollout_states.npz")
    parser.add_argument("output", help="output MP4 path")
    parser.add_argument(
        "--scene",
        default="tighten_screw_with_allen_key_from_table")
    parser.add_argument("--width", type=int, default=960)
    parser.add_argument("--height", type=int, default=720)
    parser.add_argument("--fps", type=int)
    args = parser.parse_args(argv)
    render_rollout_video(
        args.states, args.output, scene_name=args.scene,
        width=args.width, height=args.height, fps=args.fps)


if __name__ == "__main__":
    main()
