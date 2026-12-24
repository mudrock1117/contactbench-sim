from __future__ import annotations
import argparse
import json
import numpy as np

from force_bench.data.timebase import PolicyTimeConfig
from force_bench.policy.env import ClosedLoopPolicyEnv, PolicyEnvConfig
from force_bench.policy.evaluation import CardRetrievalPolicyEvaluator
from force_bench.robot.eef_action import (
    _matrix_to_rotvec, pose_xyzw_to_matrix)
from .diagnostics import (
    ClosedLoopDiagnosticWriter, physical_snapshot, timed_prediction)
from .transport import InferenceClient
from .official_contract import (
    ABSOLUTE_ACTION_REPRESENTATION, ACTION_REPRESENTATIONS,
    RELATIVE_ACTION_REPRESENTATION,
    OBSERVATION_REPRESENTATIONS,
    RELATIVE_OBSERVATION_REPRESENTATION,
    encode_eef_observation_history)


def _pose_error(target, actual):
    return {
        "position_tracking_error_m":float(np.linalg.norm(
            target[:3,3]-actual[:3,3])),
        "rotation_tracking_error_rad":float(np.linalg.norm(
            _matrix_to_rotvec(actual[:3,:3].T@target[:3,:3])))}


def validate_execution_horizon(value):
    value=int(value)
    if value not in (1,2,4,8):
        raise ValueError("execution horizon must be one of 1, 2, 4, 8")
    return value


def _validated_history(history, expected_steps, policy_hz):
    """Validate a causal per-policy-tick history without padding/truncating it."""
    expected_steps=int(expected_steps)
    if len(history)!=expected_steps:
        raise ValueError(
            f"online history has {len(history)} observations, expected "
            f"{expected_steps}")
    timestamps=np.asarray([row["timestamp"] for row in history],dtype=np.float64)
    if not np.isfinite(timestamps).all():
        raise ValueError("online history timestamps must be finite")
    delta=np.diff(timestamps)
    policy_dt=1.0/float(policy_hz)
    tolerance=max(1e-12,policy_dt*1e-8)
    if np.any(delta < -tolerance) or np.any(delta > policy_dt+tolerance):
        raise ValueError(
            "online history must be causal and updated once per policy tick")
    return history


def _diagnostic_writer(path):
    return None if path is None else ClosedLoopDiagnosticWriter(path)


def _close_resources(client, env):
    try:
        if client is not None:
            client.close()
    finally:
        env.close()


def main(argv=None):
    p=argparse.ArgumentParser(description="Official 10D DP closed loop")
    p.add_argument("--host",default="127.0.0.1"); p.add_argument("--port",type=int,default=8765)
    p.add_argument("--scene",default="retrieve_card_from_deck",
                   choices=("retrieve_card_from_deck",
                            "tighten_screw_with_allen_key_from_table"))
    p.add_argument("--enable-task-physics",action="store_true")
    p.add_argument("--strict-qa",action="store_true")
    p.add_argument("--post-policy-probe",action="store_true")
    p.add_argument("--geometry-qa",action="store_true")
    p.add_argument("--execution-horizon",type=int,default=8); p.add_argument("--max-steps",type=int,default=600)
    p.add_argument(
        "--action-representation",choices=ACTION_REPRESENTATIONS,
        default=RELATIVE_ACTION_REPRESENTATION)
    p.add_argument(
        "--observation-representation",choices=OBSERVATION_REPRESENTATIONS,
        default=RELATIVE_OBSERVATION_REPRESENTATION)
    p.add_argument("--policy-hz",type=float,choices=(12.0,),default=12.0,
                   help="must match official B1 training config")
    p.add_argument("--observation-horizon",type=int,choices=(2,4),default=2,
                   help="must match checkpoint n_obs_steps; no silent padding or truncation")
    p.add_argument("--diagnostics-dir",
                   help="optional read-only evidence output; disabled by default")
    p.add_argument("--inference-seed",type=int,
                   help="optional per-replan deterministic diagnostic seed")
    p.add_argument("--include-tactile",action="store_true",
                   help="require causal dual-pad 16x16 pressure observations")
    a=p.parse_args(argv)
    try:
        a.execution_horizon=validate_execution_horizon(a.execution_horizon)
    except ValueError as error:
        p.error(str(error))
    timing=PolicyTimeConfig(60,a.policy_hz,a.observation_horizon,16)
    evaluator=(CardRetrievalPolicyEvaluator()
               if a.scene=="retrieve_card_from_deck" else None)
    action_type=("eef_absolute_10d"
                 if a.action_representation==ABSOLUTE_ACTION_REPRESENTATION
                 else "eef_relative_10d")
    env=ClosedLoopPolicyEnv(a.scene,evaluator=evaluator,
        config=PolicyEnvConfig(control_hz=a.policy_hz,visual_mode="wrist",rgb_fps=a.policy_hz,
        rgb_width=320,rgb_height=240,observation_horizon=a.observation_horizon,
        include_tactile=a.include_tactile,tactile_hz=a.policy_hz,tactile_size=16,
        action_type=action_type,
        time_config=timing,max_steps=a.max_steps,
        enable_task_physics=(a.enable_task_physics or a.strict_qa),
        enable_strict_qa=a.strict_qa))
    writer=_diagnostic_writer(a.diagnostics_dir)
    client=None; steps=replans=0
    try:
        obs=env.reset()
        if a.include_tactile and not getattr(env.rig,"gel_sensors",None):
            raise RuntimeError(
                "C3-A checkpoint requires real GelSight sensors; "
                "set TB_GELSIGHT=1 and use a GelSight-capable scene")
        client=InferenceClient(a.host,a.port)
        while not env.done:
            history=_validated_history(
                obs["history"],a.observation_horizon,a.policy_hz)
            images=np.stack([x["rgb"] for x in history])
            anchor_before_request=env.tcp_adapter.actual_tcp_transform().copy()
            history_poses=np.stack([
                pose_xyzw_to_matrix(x["tcp_pose_world_xyzw"])
                for x in history])
            history_widths=np.asarray([
                x["robot_joint_position"][7:9].sum()
                for x in history],dtype=np.float64)
            agent=encode_eef_observation_history(
                a.observation_representation,history_poses,
                history_widths,anchor_before_request)
            if agent.shape!=(a.observation_horizon,10) or not np.isfinite(agent).all():
                raise ValueError(
                    f"invalid online agent_pos {agent.shape}")
            width_before=float(obs["robot_joint_position"][7:9].sum())
            seed=(None if a.inference_seed is None
                  else a.inference_seed+replans)
            tactile = valid = tactile_timestamp = tactile_age_s = None
            if a.include_tactile:
                tactile=np.stack([x["tactile"] for x in history]).astype(np.float32)
                valid=np.stack([x["tactile_valid"] for x in history]).astype(np.float32)
                tactile_timestamp=np.asarray(
                    [x["tactile_timestamp"] for x in history],dtype=np.float64)
                tactile_age_s=np.asarray(
                    [x["tactile_age_s"] for x in history],dtype=np.float64)
                if tactile.shape!=(a.observation_horizon,2,16,16):
                    raise ValueError(f"invalid online tactile {tactile.shape}")
                if np.any(tactile_timestamp >
                          np.asarray([x["timestamp"] for x in history])+1e-12):
                    raise ValueError("online tactile observation is from the future")
            chunk,request_elapsed=timed_prediction(
                client,agent,{"wrist":images},seed=seed,task_name=a.scene,
                action_representation=a.action_representation,
                observation_representation=a.observation_representation,
                expected_observation_horizon=a.observation_horizon,
                tactile=tactile,tactile_valid=valid,
                tactile_timestamp=tactile_timestamp,tactile_age_s=tactile_age_s,
                expected_tactile_enabled=a.include_tactile)
            if chunk.shape!=(8,10) or not np.isfinite(chunk).all():
                raise ValueError(f"official predict_action must return [8,10], got {chunk.shape}")
            if writer is not None:
                writer.replan(
                    replans,timestamp=env.t,rgb=images,agent_pos=agent,
                    anchor=anchor_before_request,gripper_width=width_before,
                    actions=chunk,request_elapsed_s=request_elapsed,
                    tactile=tactile,tactile_valid=valid,
                    tactile_timestamp=tactile_timestamp,
                    tactile_age_s=tactile_age_s)
            env.replan(chunk); replans+=1
            for chunk_index in range(a.execution_horizon):
                action=np.asarray(chunk[chunk_index],float)
                before=env.tcp_adapter.actual_tcp_transform().copy()
                obs,_,terminated,truncated,info=env.step_next(); steps+=1
                after=env.tcp_adapter.actual_tcp_transform().copy()
                if writer is not None:
                    diagnostics=info.get("action_diagnostics",{})
                    target=diagnostics.get("decoded_target_tcp_world")
                    tracking=(None if target is None else
                              _pose_error(np.asarray(target),after))
                    writer.action({
                        "step":steps,"replan":replans,
                        "execution_horizon":a.execution_horizon,
                        "chunk_index":chunk_index,
                        "command_timestamp":info.get("command_timestamp"),
                        "effective_until":info.get("effective_until"),
                        "action_representation":a.action_representation,
                        "raw_action_10d":action,
                        "raw_predicted_action_10d":action,
                        "predicted_target_tcp_world":diagnostics.get(
                            "predicted_target_tcp_world",target),
                        "tcp_before_world":before,
                        "decoded_target_tcp_world":target,
                        "applied_target_tcp_world":diagnostics.get(
                            "requested_tcp_world"),
                        "absolute_target_decode_error":diagnostics.get(
                            "absolute_target_decode_error"),
                        "tcp_after_world":after,
                        "tracking":tracking,
                        "target_gripper_width_m":float(action[9]),
                        "actual_gripper_width_m":float(
                            obs["robot_joint_position"][7:9].sum()),
                        "action_success":bool(info.get("action_success",False)),
                        "action_clipped":bool(info.get("action_clipped",False)),
                        "action_reason":info.get("reason"),
                        "ik_position_error_m":diagnostics.get("ik_position_error_m"),
                        "ik_rotation_error_rad":diagnostics.get("ik_rotation_error_rad"),
                        "physical":physical_snapshot(env)})
                print(json.dumps({"step":steps,"replan":replans,"timestamp":float(obs["timestamp"]),
                                  "action_success":info["action_success"]}),flush=True)
                if terminated or truncated: break
        evaluation=env.evaluate(
            run_post_policy_probe=a.post_policy_probe,
            run_geometry_qa=a.geometry_qa,
            evaluation_context="final")
        print(json.dumps({"steps":steps,"replans":replans,
                          "execution_horizon":a.execution_horizon,
                          "observation_horizon":a.observation_horizon,
                          "action_representation":a.action_representation,
                          "tactile_enabled":a.include_tactile,
                          "evaluation":evaluation}),flush=True)
    finally:
        _close_resources(client,env)
    return 0


if __name__=="__main__":
    raise SystemExit(main())
