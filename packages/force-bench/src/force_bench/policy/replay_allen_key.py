
"""Allen-key physical replay diagnostics; never writes recorded simulator state."""
from __future__ import annotations

import argparse
import json
import os

import numpy as np

from force_bench.appendix_tasks.registry import BY_NAME
from force_bench.data.episode import load_episode
from force_bench.data.timebase import PolicyTimeConfig, causal_indices, policy_action_ticks
from force_bench.policy.env import ClosedLoopPolicyEnv, PolicyEnvConfig
from force_bench.policy.replay_protocol import ReplayCounters, chunk_plan, replay_scene_plan
from force_bench.robot.eef_action import (
    _matrix_to_rotvec, encode_relative_eef, pose_xyzw_to_matrix)


TASK = "tighten_screw_with_allen_key_from_table"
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


def _initial_body_poses(rig):
    labels = getattr(getattr(rig, "model", None), "body_label", None)
    body_q = getattr(getattr(rig, "s0", None), "body_q", None)
    if labels is None or body_q is None or not callable(getattr(body_q, "numpy", None)):
        return None
    poses = np.asarray(body_q.numpy())
    if poses.ndim != 2 or poses.shape[0] != len(labels):
        return None
    wanted = ("allen", "key", "screw", "block", "fixture")
    return {str(label): poses[index].tolist()
            for index, label in enumerate(labels)
            if any(token in str(label).lower() for token in wanted)}


def _initialization_diagnostics(ep, env, observation, plan):
    actual_joint = np.asarray(observation["robot_joint_position"], float)
    recorded_joint = np.asarray(ep["observations"][0][:9], float)
    return {
        "event": "replay_initialization",
        "episode_seed": plan.episode_seed,
        "scene_seed": plan.scene_seed,
        "collection_start": plan.start,
        "task_module": BY_NAME[TASK].module,
        "scene_entry": "ClosedLoopPolicyEnv.reset -> load_task_scene -> cli._run_plan",
        "gelsight": bool(getattr(env.rig, "gel_sensors", {})),
        "start_in_hand": (os.environ.get("AK_START_IN_HAND")
                          or os.environ.get("TB_START_IN_HAND")),
        "initial_joint_q": actual_joint.tolist(),
        "initial_tcp_pose_world_xyzw": np.asarray(
            observation.get("tcp_pose_world_xyzw"), float).tolist(),
        "initial_gripper_width_m": float(actual_joint[7:9].sum()),
        "recorded_initial_joint_q": recorded_joint.tolist(),
        "initial_joint_difference": (actual_joint - recorded_joint).tolist(),
        "initial_object_poses": _initial_body_poses(env.rig),
    }


def _record_step(index, info, counters):
    counters.record(info)
    _print_step(index, info)


def _reset_or_close(env):
    """Release partial scene/sensor resources when initialization fails."""
    try:
        return env.reset()
    except BaseException:
        env.close()
        raise


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="Replay recorded commands through real Allen-key physics")
    parser.add_argument("episode")
    parser.add_argument("--mode", choices=MODES, required=True)
    parser.add_argument("--max-actions", type=int)
    parser.add_argument("--observation-horizon", type=int, default=1)
    parser.add_argument(
        "--execution-horizon", type=int, default=16,
        help="12 Hz actions executed before replanning; use 8 for Official DP")
    parser.add_argument("--strict-qa", action="store_true")
    parser.add_argument("--post-policy-probe", action="store_true")
    parser.add_argument("--geometry-qa", action="store_true")
    args = parser.parse_args(argv)
    if args.max_actions is not None and args.max_actions < 1:
        parser.error("--max-actions must be positive")
    if args.observation_horizon < 1:
        parser.error("--observation-horizon must be positive")
    if not 1 <= args.execution_horizon <= 16:
        parser.error("--execution-horizon must be in [1, 16]")

    ep = load_episode(args.episode)
    if ep.metadata.get("task") != TASK:
        raise ValueError("replay requires an Allen-key tighten episode")
    if args.mode != "joint_60hz":
        _required_eef(ep)
    plan = replay_scene_plan(ep.metadata, BY_NAME[TASK])
    hz = 12.0 if args.mode == "eef_relative_12hz" else 60.0
    action_type = (
        "joint_position" if args.mode == "joint_60hz"
        else "eef_relative_10d" if args.mode == "eef_relative_12hz"
        else "eef_delta")
    time_config = PolicyTimeConfig(
        physics_hz=60.0, policy_hz=hz,
        observation_horizon=args.observation_horizon, action_horizon=16)
    env = ClosedLoopPolicyEnv(
        TASK,
        config=PolicyEnvConfig(
            control_hz=hz, action_type=action_type,
            max_steps=args.max_actions or 100000,
            observation_horizon=args.observation_horizon,
            time_config=time_config,
            enable_task_physics=True,
            enable_strict_qa=bool(args.strict_qa)),
        seed=plan.episode_seed,
        scene_args=plan.scene_args)
    counters = ReplayCounters()
    terminated = truncated = False
    termination_reason = None
    try:
        observation = _reset_or_close(env)
    except BaseException:
        print(json.dumps({
            "event": "replay_initialization_failed",
            "episode_seed": plan.episode_seed,
            "scene_seed": plan.scene_seed,
        }))
        raise
    try:
        print(json.dumps(
            _initialization_diagnostics(ep, env, observation, plan),
            allow_nan=False))
        if args.mode == "joint_60hz":
            actions = ep["actions"]
            limit = len(actions) if args.max_actions is None else min(
                len(actions), args.max_actions)
            for index in range(limit):
                _, _, terminated, truncated, info = env.step(actions[index])
                _record_step(index, info, counters)
                termination_reason = info.get("termination_reason", info.get("reason"))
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
                _record_step(index, info, counters)
                termination_reason = info.get("termination_reason", info.get("reason"))
                if terminated or truncated:
                    break
        else:
            ticks = policy_action_ticks(ep["timestamps"], time_config)
            transition_times = ep["timestamps"][:-1]
            targets = ep["action_tcp_target_world_xyzw"]
            widths = ep["action_gripper_width_m"]
            total = len(ticks) if args.max_actions is None else min(
                len(ticks), args.max_actions)
            for index, predicted, execute in chunk_plan(
                    total, time_config.action_horizon,
                    args.execution_horizon):
                query = ticks[index:index + predicted]
                source = causal_indices(transition_times, query)
                anchor_source = int(source[0])
                anchor = pose_xyzw_to_matrix(
                    ep["action_anchor_tcp_pose_world_xyzw"][anchor_source])
                chunk = np.stack([
                    encode_relative_eef(
                        anchor, pose_xyzw_to_matrix(targets[row]), widths[row])
                    for row in source])
                env.replan(chunk)
                for offset in range(execute):
                    _, _, terminated, truncated, info = env.step_next()
                    _record_step(index + offset, info, counters)
                    termination_reason = info.get(
                        "termination_reason", info.get("reason"))
                    if terminated or truncated:
                        break
                if env.done:
                    break
        policy_duration = float(env.t)
        physics_steps = int(round(policy_duration * float(env.rig.fps)))
        report = env.evaluate(
            run_post_policy_probe=args.post_policy_probe,
            run_geometry_qa=args.geometry_qa)
        summary = {
            "mode": args.mode,
            **counters.as_dict(),
            "prediction_horizon": 16,
            "execution_horizon": (
                args.execution_horizon
                if args.mode == "eef_relative_12hz" else 1),
            "physics_steps": physics_steps,
            "simulated_duration_s": policy_duration,
            "terminated": bool(terminated),
            "truncated": bool(truncated),
            "termination_reason": termination_reason,
            "evaluation": report,
        }
        print(json.dumps(
            summary, indent=2, allow_nan=False,
            default=lambda value: np.asarray(value).tolist()))
    finally:
        env.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

