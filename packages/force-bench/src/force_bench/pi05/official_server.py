"""Process-isolated official OpenPI pi0.5 inference server."""
from __future__ import annotations

import argparse
import json
import socket
import numpy as np

from force_bench.dp.transport import receive_arrays, send_arrays
from .config import DEFAULT_DATA, DEFAULT_MODEL_ROOT, PROFILE_CHOICES
from .dataset import TASK_SPECS
from .inference import load_policy
from .progress_memory import (
    STATE_CONTRACT_LEGACY, STATE_CONTRACT_PROGRESS24,
    STATE_CONTRACT_CYCLE30, STATE_CONTRACT_QUALIFIED31,
    STATE_CONTRACT_RECOVERY32, STATE_CONTRACT_PERSISTENCE32,
    state_dim_for_contract,
)


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--profile", choices=PROFILE_CHOICES, default="smoke")
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--data", default=str(DEFAULT_DATA))
    p.add_argument("--model-root", default=str(DEFAULT_MODEL_ROOT))
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8767)
    p.add_argument("--device", default=None)
    p.add_argument("--task", choices=tuple(TASK_SPECS), default="retrieve_card_from_deck")
    p.add_argument("--split-manifest")
    p.add_argument("--policy-hz", type=int, choices=(12,24))
    p.add_argument("--state-contract", choices=(
        STATE_CONTRACT_LEGACY, STATE_CONTRACT_PROGRESS24,
        STATE_CONTRACT_CYCLE30, STATE_CONTRACT_QUALIFIED31,
        STATE_CONTRACT_RECOVERY32, STATE_CONTRACT_PERSISTENCE32),
        default=STATE_CONTRACT_LEGACY)
    p.add_argument("--temporal-history", action="store_true")
    a = p.parse_args(argv)
    configured_hz = int(TASK_SPECS[a.task]["policy_hz"] if a.policy_hz is None else a.policy_hz)
    config, policy = load_policy(
        a.profile, a.checkpoint, device=a.device,
        data_path=a.data, model_root=a.model_root,
        task=a.task, split_manifest=a.split_manifest, policy_hz=a.policy_hz,
        state_contract=a.state_contract, temporal_history=a.temporal_history)
    print(json.dumps({
        "event": "ready", "port": a.port,
        "implementation": "Physical-Intelligence/openpi@15a9616",
        "action_shape": [32, 10], "policy_hz": configured_hz,
        "task": a.task, "prompt": TASK_SPECS[a.task]["prompt"],
        "state_contract": a.state_contract,
        "state_dim": state_dim_for_contract(a.state_contract),
        "temporal_history_enabled": bool(a.temporal_history),
        "history_shape": [48, 7] if a.temporal_history else None,
    }), flush=True)
    with socket.socket() as listener:
        listener.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        listener.bind((a.host, a.port))
        listener.listen(1)
        while True:
            conn, _ = listener.accept()
            with conn:
                while True:
                    try:
                        request = receive_arrays(conn)
                    except ConnectionError:
                        break
                    try:
                        wrist = np.asarray(request["rgb_wrist"], np.uint8)
                        state = np.asarray(request["state"], np.float32)
                        request_hz = int(np.asarray(request["policy_hz"]).item())
                        request_contract = bytes(np.asarray(
                            request["state_contract"], np.uint8)).decode()
                        request_cycle_axis = np.asarray(
                            request.get("cycle_axis", np.empty((0,), np.float32)),
                            np.float64)
                        if request_hz != configured_hz:
                            raise ValueError(
                                f"policy_hz mismatch: server={configured_hz}, client={request_hz}")
                        if request_contract != a.state_contract:
                            raise ValueError(
                                "state contract mismatch: "
                                f"expected={a.state_contract!r}, actual={request_contract!r}, "
                                f"expected_state_dim={state_dim_for_contract(a.state_contract)}, "
                                f"actual_state_dim={state.shape[0] if state.ndim == 1 else state.shape}, "
                                f"asset_id={config.data.asset_id!r}")
                        expected_cycle_axis = config.data.cycle_axis
                        if (expected_cycle_axis is None
                                and config.data.qualified_cycle_calibration is not None):
                            expected_cycle_axis = config.data.qualified_cycle_calibration["cycle_axis"]
                        if expected_cycle_axis is None:
                            if request_cycle_axis.size:
                                raise ValueError(
                                    "cycle_axis supplied for a non-cycle state contract")
                        elif (request_cycle_axis.shape != (3,)
                              or not np.allclose(
                                  request_cycle_axis,
                                  np.asarray(expected_cycle_axis),
                                  rtol=0.0, atol=1e-6)):
                            raise ValueError(
                                "cycle_axis mismatch between client and checkpoint asset")
                        if wrist.shape != (3, 240, 320):
                            raise ValueError(f"rgb_wrist has shape {wrist.shape}")
                        expected_dim = state_dim_for_contract(a.state_contract)
                        if state.shape != (expected_dim,):
                            raise ValueError(
                                f"state dimension mismatch: expected={expected_dim}, "
                                f"actual={state.shape}, contract={a.state_contract!r}, "
                                f"asset_id={config.data.asset_id!r}")
                        policy_input = {
                            "wrist_rgb": wrist.transpose(1, 2, 0),
                            "state": state,
                            "prompt": TASK_SPECS[a.task]["prompt"],
                        }
                        if a.temporal_history:
                            history = np.asarray(request.get("history"), np.float32)
                            if history.shape != (48, 7) or not np.isfinite(history).all():
                                raise ValueError(f"history must be finite [48,7], got {history.shape}")
                            policy_input["history"] = history
                        result = policy.infer(policy_input)
                        actions = np.asarray(result["actions"], np.float32)
                        if actions.shape != (32, 10) or not np.isfinite(actions).all():
                            raise ValueError(f"invalid actions {actions.shape}")
                        send_arrays(conn, {"actions": actions})
                    except Exception as error:
                        send_arrays(conn, {"error": np.frombuffer(
                            f"{type(error).__name__}: {error}".encode(),
                            dtype=np.uint8)})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
