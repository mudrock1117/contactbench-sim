"""Task-scoped ContactBench closed loop for the official pi0.5 socket policy."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import socket
import time
import numpy as np

from force_bench.data.full_state import FullStateRecorder
from force_bench.data.timebase import PolicyTimeConfig
from force_bench.dp.transport import receive_arrays, send_arrays
from force_bench.policy.env import ClosedLoopPolicyEnv, PolicyEnvConfig
from force_bench.policy.evaluation import CardRetrievalPolicyEvaluator, AllenKeyPolicyEvaluator
from force_bench.robot.eef_action import pose_xyzw_to_matrix, relative_eef_history
from .closed_loop_diagnostics import (
    Pi05ClosedLoopDiagnostics, decoded_targets)
from .temporal_history import TemporalHistoryBuffer
from .progress_memory import (
    MeasuredPathMemory, STATE_CONTRACT_LEGACY,
    STATE_CONTRACT_PROGRESS24, STATE_CONTRACT_CYCLE30,
    STATE_CONTRACT_QUALIFIED31, STATE_CONTRACT_RECOVERY32,
    STATE_CONTRACT_PERSISTENCE32, state_dim_for_contract,
)
from .cycle_memory import (
    CYCLE_MEMORY_VERSION, CYCLE_AXIS_CALIBRATION, CycleMemory,
)
from .qualified_cycle_recovery_memory import (
    QUALIFIED_CYCLE_RECOVERY_MEMORY_VERSION,
    NEGATIVE_RESET_CALIBRATION_VERSION,
    QualifiedCycleRecoveryMemory, validate_negative_reset_calibration,
)
from .qualified_cycle_memory import (
    QUALIFIED_CYCLE_MEMORY_VERSION, QUALIFICATION_CALIBRATION_VERSION,
    QualifiedCycleMemory, _validate_calibration,
)
from .directional_persistence_memory import (
    DIRECTIONAL_PERSISTENCE_MEMORY_VERSION, DirectionalPersistenceMemory,
)


def _policy_stream(observation):
    cameras = observation.get("cameras")
    if isinstance(cameras, dict):
        if "wrist" not in cameras:
            raise RuntimeError("pi0.5 diagnostics require the wrist camera")
        return cameras["wrist"]
    return observation


def _model_input(observation, *, state_contract=STATE_CONTRACT_LEGACY, memory=None, cycle_memory=None, qualified_cycle_memory=None, recovery_memory=None, persistence_memory=None):
    stream = _policy_stream(observation)
    rgb = np.asarray(stream["rgb"], np.uint8)
    if rgb.shape != (3, 240, 320) or not bool(stream["rgb_valid"]):
        raise RuntimeError("pi0.5 requires one valid causal wrist RGB frame")
    if float(stream["rgb_timestamp"]) > float(observation["timestamp"]) + 1e-12:
        raise RuntimeError("future wrist RGB is not allowed")
    pose = pose_xyzw_to_matrix(observation["tcp_pose_world_xyzw"])
    width = float(observation["robot_joint_position"][7:9].sum())
    state10 = relative_eef_history(
        pose[None], np.asarray([width]), pose)[0].astype(np.float32)
    if state_contract in (STATE_CONTRACT_PROGRESS24, STATE_CONTRACT_CYCLE30,
                           STATE_CONTRACT_QUALIFIED31, STATE_CONTRACT_RECOVERY32,
                           STATE_CONTRACT_PERSISTENCE32):
        if memory is None:
            raise RuntimeError("measured path state contract requires path memory")
        parts = [state10, memory.snapshot()]
        if state_contract == STATE_CONTRACT_CYCLE30:
            if cycle_memory is None:
                raise RuntimeError("R3-A2 state contract requires cycle memory")
            parts.append(cycle_memory.snapshot())
        elif state_contract == STATE_CONTRACT_QUALIFIED31:
            if qualified_cycle_memory is None:
                raise RuntimeError("R3-A3 state contract requires qualified cycle memory")
            parts.append(qualified_cycle_memory.snapshot())
        elif state_contract == STATE_CONTRACT_RECOVERY32:
            if recovery_memory is None:
                raise RuntimeError("R3-B1 state contract requires recovery memory")
            parts.append(recovery_memory.snapshot())
        elif state_contract == STATE_CONTRACT_PERSISTENCE32:
            if persistence_memory is None:
                raise RuntimeError("R3-C1 state contract requires persistence memory")
            parts.append(persistence_memory.snapshot())
        state = np.concatenate(parts).astype(np.float32)
    else:
        state = state10
    expected_dim = state_dim_for_contract(state_contract)
    if state.shape != (expected_dim,):
        raise RuntimeError(
            f"state contract {state_contract!r} produced {state.shape}, "
            f"expected ({expected_dim},)")
    return rgb, state, stream


def _request(conn, observation, policy_hz, *, state_contract=STATE_CONTRACT_LEGACY, memory=None, cycle_memory=None, qualified_cycle_memory=None, recovery_memory=None, persistence_memory=None, cycle_axis=None, temporal_history=None):
    rgb, state, stream = _model_input(
        observation, state_contract=state_contract, memory=memory,
        cycle_memory=cycle_memory,
        qualified_cycle_memory=qualified_cycle_memory,
        recovery_memory=recovery_memory,
        persistence_memory=persistence_memory)
    started = time.perf_counter()
    send_arrays(conn, {
        "rgb_wrist": rgb, "state": state,
        "policy_hz": np.asarray(policy_hz, np.int32),
        "state_contract": np.frombuffer(state_contract.encode(), dtype=np.uint8),
        "cycle_axis": (
            np.empty((0,), dtype=np.float32)
            if cycle_axis is None else np.asarray(cycle_axis, dtype=np.float32)),
        **({} if temporal_history is None else {"history": temporal_history.snapshot()}),
    })
    response = receive_arrays(conn)
    elapsed = time.perf_counter() - started
    if "error" in response:
        raise RuntimeError(bytes(np.asarray(response["error"], np.uint8)).decode())
    actions = np.asarray(response["actions"], np.float32)
    if actions.shape != (32, 10) or not np.isfinite(actions).all():
        raise RuntimeError(f"invalid pi0.5 actions {actions.shape}")
    return actions, state, rgb, stream, elapsed




def _load_runtime_cycle_axis(path, state_contract):
    if state_contract != STATE_CONTRACT_CYCLE30:
        if path is not None and state_contract not in (
                STATE_CONTRACT_QUALIFIED31, STATE_CONTRACT_RECOVERY32,
                STATE_CONTRACT_PERSISTENCE32):
            raise ValueError("--cycle-protocol is only valid for cycle-memory contracts")
        return None
    if path is None:
        raise ValueError("R3-A2 closed loop requires --cycle-protocol")
    protocol = json.loads(Path(path).read_text(encoding="utf-8"))
    expected = {
        "state_contract": STATE_CONTRACT_CYCLE30,
        "state_dim": 30,
        "cycle_memory_version": CYCLE_MEMORY_VERSION,
        "cycle_axis_calibration": CYCLE_AXIS_CALIBRATION,
        "cycle_axis_fit_split": "train",
        "cycle_axis_privileged_labels_used": False,
    }
    mismatched = {
        key: {"expected": value, "actual": protocol.get(key)}
        for key, value in expected.items()
        if protocol.get(key) != value
    }
    if mismatched:
        raise ValueError(f"R3-A2 runtime cycle protocol mismatch: {mismatched}")
    axis = np.asarray(protocol.get("cycle_axis"), dtype=np.float64)
    if (axis.shape != (3,) or not np.isfinite(axis).all()
            or abs(float(np.linalg.norm(axis)) - 1.0) > 1e-6):
        raise ValueError("R3-A2 runtime cycle_axis must be finite unit shape [3]")
    return axis


def _load_runtime_qualified_calibration(path, state_contract):
    if state_contract not in (
            STATE_CONTRACT_QUALIFIED31, STATE_CONTRACT_RECOVERY32,
            STATE_CONTRACT_PERSISTENCE32):
        return None
    if path is None:
        raise ValueError("R3-A3 closed loop requires --cycle-protocol")
    protocol = json.loads(Path(path).read_text(encoding="utf-8"))
    expected = {
        "state_contract": state_contract,
        "state_dim": state_dim_for_contract(state_contract),
        "qualified_cycle_memory_version": QUALIFIED_CYCLE_MEMORY_VERSION,
        "qualification_calibration_version": QUALIFICATION_CALIBRATION_VERSION,
        "fit_split": "train",
        "privileged_labels_used": False,
        "validation_refit": False,
        "seed35_read": False,
    }
    mismatched = {key: {"expected": value, "actual": protocol.get(key)}
                  for key, value in expected.items()
                  if protocol.get(key) != value}
    if mismatched:
        raise ValueError(f"R3-A3 runtime protocol mismatch: {mismatched}")
    calibration = protocol.get("qualification_calibration")
    _validate_calibration(calibration)
    if state_contract == STATE_CONTRACT_PERSISTENCE32:
        if protocol.get("directional_persistence_memory_version") != DIRECTIONAL_PERSISTENCE_MEMORY_VERSION:
            raise ValueError("R3-C1 runtime persistence protocol mismatch")
    if state_contract == STATE_CONTRACT_RECOVERY32:
        expected_recovery = {
            "qualified_cycle_recovery_memory_version":
                QUALIFIED_CYCLE_RECOVERY_MEMORY_VERSION,
            "negative_reset_calibration_version":
                NEGATIVE_RESET_CALIBRATION_VERSION,
        }
        recovery_mismatch = {
            key: {"expected": value, "actual": protocol.get(key)}
            for key, value in expected_recovery.items()
            if protocol.get(key) != value}
        if recovery_mismatch:
            raise ValueError(f"R3-B1 runtime protocol mismatch: {recovery_mismatch}")
        validate_negative_reset_calibration(
            protocol.get("negative_reset_calibration"))
        return {
            "positive": calibration,
            "negative": protocol["negative_reset_calibration"],
        }
    return calibration

def _diagnostic_writer(args, policy_hz):
    if not args.diagnostics:
        return None
    return Pi05ClosedLoopDiagnostics(
        args.output, execution_horizon=args.execution_horizon,
        save_wrist_rgb=args.save_wrist_rgb, save_video=args.save_video,
        policy_hz=policy_hz)


def _step_outcome(info, terminated, truncated):
    """Report why execution stopped without changing environment semantics."""
    if not bool(info.get("action_success", False)):
        return {
            "last_action_error": str(info.get("reason") or "unavailable"),
            "termination_source": "action_failure",
            "terminated": False,
            "truncated": False,
        }
    return {
        "last_action_error": None,
        "termination_source": (
            "task_termination" if terminated
            else "policy_horizon" if truncated else None),
        "terminated": bool(terminated),
        "truncated": bool(truncated),
    }


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--scene", choices=("retrieve_card_from_deck", "tighten_screw_with_allen_key_from_table"), default="retrieve_card_from_deck")
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8767)
    p.add_argument("--execution-horizon", type=int, default=8)
    p.add_argument("--policy-hz", type=int, choices=(12,24))
    p.add_argument("--state-contract", choices=(
        STATE_CONTRACT_LEGACY, STATE_CONTRACT_PROGRESS24,
        STATE_CONTRACT_CYCLE30, STATE_CONTRACT_QUALIFIED31,
        STATE_CONTRACT_RECOVERY32, STATE_CONTRACT_PERSISTENCE32),
        default=STATE_CONTRACT_LEGACY)
    p.add_argument("--cycle-protocol")
    p.add_argument("--temporal-history", action="store_true")
    p.add_argument("--max-fast-steps", type=int)
    p.add_argument("--time-limit-s", type=float, default=60.0)
    p.add_argument("--strict-qa", action="store_true")
    p.add_argument("--output")
    p.add_argument("--diagnostics", action="store_true")
    p.add_argument("--save-wrist-rgb", action="store_true")
    p.add_argument("--save-video", action="store_true")
    p.add_argument(
        "--record-full-state", action="store_true",
        help=("record exact per-physics-frame t/body_q/body_qd to "
              "rollout_states.npz for offline third-person rendering"))
    a = p.parse_args(argv)
    if (a.output is not None or a.save_wrist_rgb or a.save_video
            or a.record_full_state) and not a.diagnostics:
        p.error(
            "--output/--save-wrist-rgb/--save-video/--record-full-state "
            "require --diagnostics")
    if a.diagnostics and a.output is None:
        p.error("--diagnostics requires --output")
    if not 1 <= a.execution_horizon <= 32:
        raise ValueError("execution_horizon must be in [1,32]")
    if not np.isfinite(a.time_limit_s) or a.time_limit_s <= 0:
        raise ValueError("time_limit_s must be a positive finite value")
    policy_hz = 24 if a.policy_hz is None else int(a.policy_hz)
    cycle_axis = _load_runtime_cycle_axis(
        a.cycle_protocol, a.state_contract)
    qualified_calibration = _load_runtime_qualified_calibration(
        a.cycle_protocol, a.state_contract)
    if qualified_calibration is not None:
        positive_calibration = (qualified_calibration["positive"]
                                if a.state_contract == STATE_CONTRACT_RECOVERY32
                                else qualified_calibration)
        cycle_axis = np.asarray(positive_calibration["cycle_axis"], np.float64)
    else:
        positive_calibration = None
    if a.scene == "retrieve_card_from_deck" and policy_hz != 24:
        raise ValueError("Card pi0.5 remains fixed at 24 Hz")
    max_steps = a.max_fast_steps if a.max_fast_steps is not None else int(round(a.time_limit_s * policy_hz))
    timing = PolicyTimeConfig(
        physics_hz=60, policy_hz=policy_hz,
        observation_horizon=1, action_horizon=32)
    evaluator = (AllenKeyPolicyEvaluator() if a.scene.startswith("tighten_screw")
                 else CardRetrievalPolicyEvaluator())
    env = ClosedLoopPolicyEnv(
        a.scene, evaluator=evaluator,
        config=PolicyEnvConfig(
            control_hz=policy_hz,
            visual_mode=("both" if a.save_video else "wrist"), rgb_fps=24,
            rgb_width=320, rgb_height=240, observation_horizon=1,
            action_type="eef_relative_10d", include_tactile=False,
            time_config=timing, max_steps=max_steps,
            enable_task_physics=a.scene.startswith("tighten_screw"),
            enable_strict_qa=(a.strict_qa and a.scene.startswith("tighten_screw"))))
    executed = replans = 0
    writer = _diagnostic_writer(a, policy_hz)
    conn = socket.create_connection((a.host, a.port))
    final_summary = {
        "event": "incomplete", "fast_steps": 0, "replans": 0,
        "policy_hz": policy_hz, "physics_hz": 60,
        "time_limit_s": a.time_limit_s, "task": a.scene,
        "strict_qa_requested": bool(a.strict_qa),
        "state_contract": a.state_contract,
        "state_dim": state_dim_for_contract(a.state_contract),
        "temporal_history_enabled": bool(a.temporal_history),
    }
    failure = None
    full_state_recorder = None
    path_memory = None
    cycle_memory = None
    qualified_cycle_memory = None
    recovery_memory = None
    persistence_memory = None
    temporal_history = None
    full_state_path = (
        Path(a.output) / "rollout_states.npz"
        if a.record_full_state else None)
    last_outcome = {
        "last_action_error": None, "termination_source": None,
        "terminated": False, "truncated": False,
    }
    try:
        observation = env.reset()
        if a.temporal_history:
            if a.state_contract != STATE_CONTRACT_QUALIFIED31 or policy_hz != 24:
                raise ValueError("R4-A1 requires 24 Hz R3-A3 31D state")
            temporal_history = TemporalHistoryBuffer()
            temporal_history.reset()
            temporal_history.update(
                observation["tcp_pose_world_xyzw"],
                float(observation["robot_joint_position"][7:9].sum()))
        if a.state_contract in (STATE_CONTRACT_PROGRESS24, STATE_CONTRACT_CYCLE30,
                                 STATE_CONTRACT_QUALIFIED31, STATE_CONTRACT_RECOVERY32,
                                 STATE_CONTRACT_PERSISTENCE32):
            path_memory = MeasuredPathMemory()
            path_memory.reset(
                observation["tcp_pose_world_xyzw"],
                float(observation["robot_joint_position"][7:9].sum()),
                observation["timestamp"])

            def update_path_memory(_state, timestamp):
                path_memory.update(
                    env.tcp_adapter.actual_tcp_pose(),
                    float(np.asarray(env.rig.s0.joint_q.numpy())[7:9].sum()),
                    timestamp)

            env.add_physics_frame_observer(update_path_memory)
            if a.state_contract == STATE_CONTRACT_CYCLE30:
                cycle_memory = CycleMemory(axis=cycle_axis)
                cycle_memory.reset(
                    observation["tcp_pose_world_xyzw"],
                    observation["timestamp"])

                def update_cycle_memory(_state, timestamp):
                    cycle_memory.update(
                        env.tcp_adapter.actual_tcp_pose(), timestamp)

                env.add_physics_frame_observer(update_cycle_memory)
            elif a.state_contract == STATE_CONTRACT_QUALIFIED31:
                qualified_cycle_memory = QualifiedCycleMemory(
                    qualified_calibration)
                qualified_cycle_memory.reset(
                    observation["tcp_pose_world_xyzw"],
                    observation["timestamp"])

                def update_qualified_cycle_memory(_state, timestamp):
                    qualified_cycle_memory.update(
                        env.tcp_adapter.actual_tcp_pose(), timestamp)

                env.add_physics_frame_observer(update_qualified_cycle_memory)
            elif a.state_contract == STATE_CONTRACT_RECOVERY32:
                recovery_memory = QualifiedCycleRecoveryMemory(
                    qualified_calibration["positive"],
                    qualified_calibration["negative"])
                recovery_memory.reset(
                    observation["tcp_pose_world_xyzw"], observation["timestamp"])

                def update_recovery_memory(_state, timestamp):
                    recovery_memory.update(
                        env.tcp_adapter.actual_tcp_pose(), timestamp)

                env.add_physics_frame_observer(update_recovery_memory)
            elif a.state_contract == STATE_CONTRACT_PERSISTENCE32:
                persistence_memory = DirectionalPersistenceMemory(
                    qualified_calibration)
                persistence_memory.reset(
                    observation["tcp_pose_world_xyzw"], observation["timestamp"])

                def update_persistence_memory(_state, timestamp):
                    persistence_memory.update(
                        env.tcp_adapter.actual_tcp_pose(), timestamp)

                env.add_physics_frame_observer(update_persistence_memory)
        if full_state_path is not None:
            full_state_recorder = FullStateRecorder(
                env.rig.model, full_state_path)
            # Preserve the real initialized state even if the first action
            # fails before advancing physics.
            full_state_recorder.capture(env.rig.s0, env.t)
            env.add_physics_frame_observer(full_state_recorder.capture)
        while not env.done and executed < max_steps:
            anchor = env.tcp_adapter.actual_tcp_transform().copy()
            width = float(observation["robot_joint_position"][7:9].sum())
            actions, state, rgb, stream, request_elapsed = _request(
                conn, observation, policy_hz,
                state_contract=a.state_contract, memory=path_memory,
                cycle_memory=cycle_memory,
                qualified_cycle_memory=qualified_cycle_memory,
                recovery_memory=recovery_memory,
                persistence_memory=persistence_memory,
                cycle_axis=cycle_axis,
                temporal_history=temporal_history)
            targets = target_widths = None
            if writer is not None:
                targets, target_widths = decoded_targets(anchor, actions)
                writer.replan(
                    index=replans, timestamp=observation["timestamp"],
                    rgb_timestamp=stream["rgb_timestamp"],
                    rgb_age_s=stream["rgb_age_s"], state=state,
                    anchor=anchor, gripper_width=width, actions=actions,
                    request_elapsed_s=request_elapsed)
                writer.model_rgb(rgb.transpose(1, 2, 0))
            env.replan(actions)
            replan_index = replans
            replans += 1
            for chunk_index in range(
                    min(a.execution_horizon, max_steps - executed)):
                tcp_before = env.tcp_adapter.actual_tcp_transform().copy()
                width_before = float(
                    observation["robot_joint_position"][7:9].sum())
                observation, _, terminated, truncated, info = env.step_next()
                last_outcome = _step_outcome(info, terminated, truncated)
                tcp_after = env.tcp_adapter.actual_tcp_transform().copy()
                width_after = float(
                    observation["robot_joint_position"][7:9].sum())
                if writer is not None:
                    writer.action(
                        action_index=executed, replan_index=replan_index,
                        chunk_action_index=chunk_index,
                        raw_action=actions[chunk_index],
                        target_tcp=targets[chunk_index],
                        tcp_before=tcp_before, tcp_after=tcp_after,
                        target_gripper_width=target_widths[chunk_index],
                        actual_gripper_before=width_before,
                        actual_gripper_after=width_after,
                        info=info, observation=observation)
                    writer.fixed_rgb(observation)
                if temporal_history is not None:
                    temporal_history.update(
                        observation["tcp_pose_world_xyzw"],
                        float(observation["robot_joint_position"][7:9].sum()))
                executed += 1
                print(json.dumps({
                    "event": "fast_step", "step": executed,
                    "replan": replans,
                    "simulation_time_s": float(observation["timestamp"]),
                    "rgb_timestamp": float(
                        _policy_stream(observation)["rgb_timestamp"]),
                    "rgb_age_s": float(
                        _policy_stream(observation)["rgb_age_s"]),
                    "action_success": bool(info["action_success"]),
                    "terminated": bool(terminated),
                    "truncated": bool(truncated),
                }), flush=True)
                if (not bool(info.get("action_success", False))
                        or terminated or truncated):
                    break
        final_summary = {
            "event": "finished", "fast_steps": executed,
            "replans": replans, "policy_hz": policy_hz,
            "physics_hz": 60, "time_limit_s": a.time_limit_s,
            "task": a.scene, "strict_qa_requested": bool(a.strict_qa),
            "state_contract": a.state_contract,
            "state_dim": state_dim_for_contract(a.state_contract),
            "temporal_history_enabled": bool(a.temporal_history),
            "rollout_states": (
                str(full_state_path) if full_state_path is not None else None),
            **last_outcome,
            "evaluation": env.evaluate(),
        }
        print(json.dumps(final_summary), flush=True)
    except Exception as error:
        failure = f"{type(error).__name__}: {error}"
        final_summary.update(
            event="failed", fast_steps=executed, replans=replans,
            error=failure)
        raise
    finally:
        try:
            if writer is not None:
                writer.finalize(
                    runtime=getattr(env, "task_physics", None),
                    summary=final_summary, error=failure)
        finally:
            try:
                if full_state_recorder is not None:
                    full_state_recorder.save()
            finally:
                conn.close()
                env.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
