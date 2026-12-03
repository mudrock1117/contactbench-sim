"""Allen-key physical replay diagnostics; never writes recorded simulator state."""
from __future__ import annotations

import argparse
import json

import numpy as np

from force_bench.data.episode import load_episode
from force_bench.data.timebase import PolicyTimeConfig, causal_indices, policy_action_ticks
from force_bench.policy.env import ClosedLoopPolicyEnv, PolicyEnvConfig
from force_bench.robot.eef_action import (
    _matrix_to_rotvec, encode_relative_eef, pose_xyzw_to_matrix)


MODES = ("joint_60hz", "eef_target_60hz", "eef_relative_12hz")


def _eef_delta(adapter, target, width):
    current = adapter.actual_tcp_transform()
    translation = target[:3, 3] - current[:3, 3]
    rotation = _matrix_to_rotvec(current[:3, :3].T @ target[:3, :3])
    return np.r_[translation, rotation, float(width)]


def _print_step(index, info):
    diagnostics = info.get("action_diagnostics", {})
    serializable = {}
    for key, value in diagnostics.items():
        serializable[key] = (
            np.asarray(value).tolist() if isinstance(value, np.ndarray)
            else value)
    print(json.dumps({
        "index": int(index),
        "action_success": bool(info.get("action_success", False)),
        "action_clipped": bool(info.get("action_clipped", False)),
        "command_timestamp": float(info.get("command_timestamp", 0.0)),
        "effective_until": float(info.get("effective_until", 0.0)),
        "diagnostics": serializable,
    }, allow_nan=False))


def _required_eef(ep):
    fields = (
        "action_anchor_tcp_pose_world_xyzw",
        "action_tcp_target_world_xyzw",
        "action_gripper_width_m",
    )
    missing = [name for name in fields if name not in ep.arrays]
    if missing:
        raise ValueError(
            f"episode lacks exact EEF command fields {missing}; state deltas "
            "will not be substituted")


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="Replay recorded commands through real Allen-key physics")
    parser.add_argument("episode")
    parser.add_argument("--mode", choices=MODES, required=True)
    parser.add_argument("--max-actions", type=int)
    parser.add_argument("--strict-qa", action="store_true")
    parser.add_argument("--post-policy-probe", action="store_true")
    parser.add_argument("--geometry-qa", action="store_true")
    args = parser.parse_args(argv)

    ep = load_episode(args.episode)
    if ep.metadata.get("task") != "tighten_screw_with_allen_key_from_table":
        raise ValueError("replay requires an Allen-key tighten episode")
    if args.mode != "joint_60hz":
        _required_eef(ep)
    hz = 12.0 if args.mode == "eef_relative_12hz" else 60.0
    action_type = (
        "joint_position" if args.mode == "joint_60hz"
        else "eef_relative_10d" if args.mode == "eef_relative_12hz"
        else "eef_delta")
    time_config = PolicyTimeConfig(
        physics_hz=60.0, policy_hz=hz, observation_horizon=1,
        action_horizon=16)
    env = ClosedLoopPolicyEnv(
        "tighten_screw_with_allen_key_from_table",
        config=PolicyEnvConfig(
            control_hz=hz, action_type=action_type,
            max_steps=args.max_actions or 100000,
            time_config=time_config,
            enable_task_physics=True,
            enable_strict_qa=bool(args.strict_qa)),
        seed=int(ep.metadata.get("seed", 0)),
        scene_args=("--seed", str(ep.metadata.get("seed", 0))))
    env.reset()
    completed = 0
    try:
        if args.mode == "joint_60hz":
            actions = ep["actions"]
            limit = len(actions) if args.max_actions is None else min(
                len(actions), args.max_actions)
            for index in range(limit):
                _, _, terminated, truncated, info = env.step(actions[index])
                _print_step(index, info)
                completed += int(info.get("action_success", False))
                if terminated or truncated:
                    break
        elif args.mode == "eef_target_60hz":
            targets = ep["action_tcp_target_world_xyzw"]
            widths = ep["action_gripper_width_m"]
            limit = len(targets) if args.max_actions is None else min(
                len(targets), args.max_actions)
            for index in range(limit):
                target = pose_xyzw_to_matrix(targets[index])
                action = _eef_delta(env.tcp_adapter, target, widths[index])
                _, _, terminated, truncated, info = env.step(action)
                _print_step(index, info)
                completed += int(info.get("action_success", False))
                if terminated or truncated:
                    break
        else:
            ticks = policy_action_ticks(ep["timestamps"], time_config)
            transition_times = ep["timestamps"][:-1]
            targets = ep["action_tcp_target_world_xyzw"]
            widths = ep["action_gripper_width_m"]
            total = len(ticks) if args.max_actions is None else min(
                len(ticks), args.max_actions)
            index = 0
            while index < total:
                count = min(time_config.action_horizon, total - index)
                query = ticks[index:index + count]
                source = causal_indices(transition_times, query)
                anchor_source = int(source[0])
                anchor = pose_xyzw_to_matrix(
                    ep["action_anchor_tcp_pose_world_xyzw"][anchor_source])
                chunk = np.stack([
                    encode_relative_eef(
                        anchor, pose_xyzw_to_matrix(targets[row]), widths[row])
                    for row in source])
                env.replan(chunk)
                for _ in range(count):
                    _, _, terminated, truncated, info = env.step_next()
                    _print_step(index, info)
                    completed += int(info.get("action_success", False))
                    index += 1
                    if terminated or truncated:
                        break
                if env.done:
                    break
        report = env.evaluate(
            run_post_policy_probe=args.post_policy_probe,
            run_geometry_qa=args.geometry_qa)
        print(json.dumps({
            "mode": args.mode, "executed_actions": completed,
            "evaluation": report}, indent=2, allow_nan=False,
            default=lambda value: np.asarray(value).tolist()))
    finally:
        env.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
