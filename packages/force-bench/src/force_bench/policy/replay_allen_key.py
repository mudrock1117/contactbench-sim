
"""Allen-key physical replay diagnostics; never writes recorded simulator state."""
from __future__ import annotations

import argparse
import json
import os

import numpy as np

from force_bench.appendix_tasks.registry import BY_NAME
from force_bench.data.episode import load_episode
from force_bench.data.timebase import (
    CAUSAL_PROTOCOL, CAUSAL_PROTOCOLS, PolicyTimeConfig)
from force_bench.policy.env import ClosedLoopPolicyEnv, PolicyEnvConfig
from force_bench.policy.replay_protocol import (
    EXPERT_12HZ_MODES, EXPERT_24HZ_MODES, EXPERT_POLICY_MODES,
    EXPERT_RELATIVE_12HZ, EXPERT_WORLD_TARGET_12HZ, EXPERT_WORLD_TARGET_24HZ,
    PI05_EXPERT_RELATIVE_12HZ, PI05_EXPERT_REFERENCE_ANCHOR_12HZ,
    PI05_EXPERT_RELATIVE_24HZ, PI05_EXPERT_REFERENCE_ANCHOR_24HZ,
    ReplayCounters, chunk_plan, expert_action_10d, expert_policy_samples,
    replay_scene_plan)
from force_bench.robot.eef_action import (
    _matrix_to_rotvec, pose_xyzw_to_matrix)
from force_bench.dp.diagnostics import (
    ClosedLoopDiagnosticWriter, physical_snapshot)


TASK = "tighten_screw_with_allen_key_from_table"
MODES = (
    "joint_60hz", "eef_target_60hz", "eef_relative_12hz",
    *EXPERT_POLICY_MODES)


def _pose_tracking(target,actual):
    if target is None:
        return {"position_tracking_error_m":None,
                "rotation_tracking_error_rad":None}
    target=np.asarray(target,float)
    actual=np.asarray(actual,float)
    return {
        "position_tracking_error_m":float(np.linalg.norm(
            target[:3,3]-actual[:3,3])),
        "rotation_tracking_error_rad":float(np.linalg.norm(
            _matrix_to_rotvec(actual[:3,:3].T@target[:3,:3])))}


def _runtime_interval_start(env):
    runtime=getattr(env,"task_physics",None)
    return None if runtime is None else len(runtime.history)


def _runtime_interval_peak(env,start):
    runtime=getattr(env,"task_physics",None)
    if runtime is None or start is None:
        return {"robot_screw_contact_interval_peak_N":None,
                "robot_screw_contact_interval_status":"unavailable"}
    rows=list(runtime.history)[start:]
    if not rows:
        return {"robot_screw_contact_interval_peak_N":None,
                "robot_screw_contact_interval_status":"not_measured"}
    return {"robot_screw_contact_interval_peak_N":float(max(
                row.robot_screw_force_N for row in rows)),
            "robot_screw_contact_interval_status":"measured"}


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
        "--execution-horizon", type=int,
        help="actions executed per fixed-anchor chunk; defaults to 8 for pi0.5 and 16 otherwise")
    parser.add_argument("--prediction-horizon", type=int,
                        help="predicted chunk length; defaults to 32 for pi0.5 and 16 otherwise")
    parser.add_argument("--sampling-protocol", choices=CAUSAL_PROTOCOLS,
                        default=CAUSAL_PROTOCOL)
    parser.add_argument("--strict-qa", action="store_true")
    parser.add_argument("--post-policy-probe", action="store_true")
    parser.add_argument("--geometry-qa", action="store_true")
    parser.add_argument(
        "--diagnostics-dir",
        help="optional strict JSON summary and per-action actions.jsonl")
    args = parser.parse_args(argv)
    if args.max_actions is not None and args.max_actions < 1:
        parser.error("--max-actions must be positive")
    if args.observation_horizon < 1:
        parser.error("--observation-horizon must be positive")
    pi05_mode = args.mode in (
        PI05_EXPERT_RELATIVE_12HZ, PI05_EXPERT_REFERENCE_ANCHOR_12HZ,
        PI05_EXPERT_RELATIVE_24HZ, PI05_EXPERT_REFERENCE_ANCHOR_24HZ)
    prediction_horizon = (32 if pi05_mode else 16) if args.prediction_horizon is None else args.prediction_horizon
    execution_horizon = (8 if pi05_mode else 16) if args.execution_horizon is None else args.execution_horizon
    if prediction_horizon < 1 or not 1 <= execution_horizon <= prediction_horizon:
        parser.error("horizons require 1 <= execution <= prediction")
    if args.mode in (
            EXPERT_RELATIVE_12HZ, EXPERT_WORLD_TARGET_12HZ,
            EXPERT_WORLD_TARGET_24HZ) and execution_horizon != 1:
        parser.error("legacy expert diagnostic modes require --execution-horizon 1")
    if pi05_mode and (prediction_horizon != 32 or args.observation_horizon != 1):
        parser.error("pi0.5 replay requires prediction horizon 32 and observation horizon 1")

    ep = load_episode(args.episode)
    if ep.metadata.get("task") != TASK:
        raise ValueError("replay requires an Allen-key tighten episode")
    if args.mode != "joint_60hz":
        _required_eef(ep)
    plan = replay_scene_plan(ep.metadata, BY_NAME[TASK])
    relative_mode = args.mode == "eef_relative_12hz" or args.mode in EXPERT_POLICY_MODES
    hz = (24.0 if args.mode in EXPERT_24HZ_MODES
          else 12.0 if relative_mode else 60.0)
    action_type = (
        "joint_position" if args.mode == "joint_60hz"
        else "eef_relative_10d" if relative_mode
        else "eef_delta")
    time_config = PolicyTimeConfig(
        physics_hz=60.0, policy_hz=hz,
        observation_horizon=args.observation_horizon,
        action_horizon=prediction_horizon,
        sampling_protocol=args.sampling_protocol)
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
    writer = (None if args.diagnostics_dir is None
              else ClosedLoopDiagnosticWriter(args.diagnostics_dir))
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
            ticks, source_grid = expert_policy_samples(
                ep["timestamps"], time_config, max_actions=args.max_actions)
            transition_times = ep["timestamps"][:-1]
            targets = ep["action_tcp_target_world_xyzw"]
            widths = ep["action_gripper_width_m"]
            replay_mode = (
                args.mode if args.mode in EXPERT_POLICY_MODES
                else EXPERT_RELATIVE_12HZ)
            total = len(ticks)
            for index, predicted, execute in chunk_plan(
                    total, time_config.action_horizon,
                    execution_horizon):
                source = source_grid[index:index + predicted]
                anchor_source = int(source[0])
                expert_anchor = pose_xyzw_to_matrix(
                    ep["action_anchor_tcp_pose_world_xyzw"][anchor_source])
                actual_anchor = env.tcp_adapter.actual_tcp_transform().copy()
                chunk = np.stack([
                    expert_action_10d(
                        replay_mode,actual_anchor=actual_anchor,
                        expert_anchor=expert_anchor,
                        expert_target=pose_xyzw_to_matrix(targets[row]),
                        gripper_width_m=widths[row])
                    for row in source])
                diagnostic_anchor = (
                    expert_anchor
                    if args.mode in (
                        PI05_EXPERT_REFERENCE_ANCHOR_12HZ,
                        PI05_EXPERT_REFERENCE_ANCHOR_24HZ)
                    else None)
                env.replan(chunk, diagnostic_anchor_world=diagnostic_anchor)
                for offset in range(execute):
                    action_index=index+offset
                    source_index=int(source[offset])
                    before=env.tcp_adapter.actual_tcp_transform().copy()
                    history_start=_runtime_interval_start(env)
                    observation, _, terminated, truncated, info = env.step_next()
                    after=env.tcp_adapter.actual_tcp_transform().copy()
                    _record_step(action_index, info, counters)
                    if writer is not None:
                        diagnostics=info.get("action_diagnostics",{})
                        decoded=diagnostics.get("decoded_target_tcp_world")
                        physical=physical_snapshot(env)
                        physical.update(_runtime_interval_peak(
                            env,history_start))
                        writer.action({
                            "action_index":action_index,
                            "mode":args.mode,
                            "command_timestamp":info.get("command_timestamp"),
                            "effective_until":info.get("effective_until"),
                            "action_physics_steps":int(round(
                                (float(info.get("effective_until",env.t))
                                 -float(info.get("command_timestamp",env.t)))
                                *float(env.rig.fps))),
                            "expert_source_index":source_index,
                            "expert_source_timestamp":float(
                                transition_times[source_index]),
                            "expert_query_timestamp":float(ticks[action_index]),
                            "timestamp_lag_s":float(
                                ticks[action_index]
                                -transition_times[source_index]),
                            "chunk_start_index":index,
                            "chunk_offset":offset,
                            "expert_anchor_tcp_world":expert_anchor,
                            "actual_chunk_anchor_tcp_world":actual_anchor,
                            "execution_chunk_anchor_tcp_world":(
                                expert_anchor if diagnostic_anchor is not None
                                else actual_anchor),
                            "execution_anchor_source":(
                                "expert_reference_oracle" if diagnostic_anchor is not None
                                else "actual_tcp"),
                            "expert_target_tcp_world":pose_xyzw_to_matrix(
                                targets[source_index]),
                            "raw_action_10d":chunk[offset],
                            "tcp_before_world":before,
                            "decoded_target_tcp_world":decoded,
                            "tcp_after_world":after,
                            "tracking":_pose_tracking(decoded,after),
                            "target_gripper_width_m":float(
                                widths[source_index]),
                            "actual_gripper_width_m":float(
                                observation["robot_joint_position"][7:9].sum()),
                            "action_success":bool(
                                info.get("action_success",False)),
                            "action_clipped":bool(
                                info.get("action_clipped",False)),
                            "ik_position_error_m":diagnostics.get(
                                "ik_position_error_m"),
                            "ik_rotation_error_rad":diagnostics.get(
                                "ik_rotation_error_rad"),
                            "physical":physical})
                    termination_reason = info.get(
                        "termination_reason", info.get("reason"))
                    if terminated or truncated:
                        break
                if env.done:
                    break
        policy_duration = float(env.t)
        physics_steps = int(round(policy_duration * float(env.rig.fps)))
        try:
            report = env.evaluate(
                run_post_policy_probe=args.post_policy_probe,
                run_geometry_qa=args.geometry_qa,
                evaluation_context=(
                    "partial" if args.max_actions is not None else "final"))
        except Exception as error:
            if writer is not None and env.task_physics is not None:
                env.task_physics.freeze_policy_end()
                env.task_physics._evaluation_report = {
                    "status": "evaluation_exception",
                    "exception_type": type(error).__name__,
                    "reason": str(error)}
                env.task_physics.export_timeseries(
                    writer.root / "allen_key_physics_60hz.npz")
                env.task_physics.export_evidence(
                    writer.root / "allen_key_policy_evidence.json")
                writer.summary({
                    "mode": args.mode,
                    **counters.as_dict(),
                    "physics_steps": physics_steps,
                    "simulated_duration_s": policy_duration,
                    "evaluation": env.task_physics._evaluation_report})
            raise
        if writer is not None and env.task_physics is not None:
            env.task_physics.export_timeseries(
                writer.root / "allen_key_physics_60hz.npz")
            env.task_physics.export_evidence(
                writer.root / "allen_key_policy_evidence.json")
        summary = {
            "mode": args.mode,
            **counters.as_dict(),
            "prediction_horizon": prediction_horizon,
            "execution_horizon": (
                execution_horizon if relative_mode else 1),
            "sampling_protocol": args.sampling_protocol,
            "policy_hz": hz,
            "physics_hz": float(env.rig.fps),
            "physics_steps": physics_steps,
            "simulated_duration_s": policy_duration,
            "terminated": bool(terminated),
            "truncated": bool(truncated),
            "termination_reason": termination_reason,
            "evaluation": report,
        }
        if writer is not None:
            writer.summary(summary)
        print(json.dumps(
            summary, indent=2, allow_nan=False,
            default=lambda value: np.asarray(value).tolist()))
    finally:
        env.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

