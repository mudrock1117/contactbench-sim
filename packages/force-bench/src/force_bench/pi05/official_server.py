"""Process-isolated official OpenPI pi0.5 inference server."""
from __future__ import annotations

import argparse
import json
import socket
import numpy as np

from force_bench.dp.transport import receive_arrays, send_arrays
from .config import DEFAULT_DATA, DEFAULT_MODEL_ROOT
from .dataset import TASK_SPECS
from .inference import load_policy


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--profile", choices=("smoke", "smoke_no_ema", "smoke_lora", "paper"), default="smoke")
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--data", default=str(DEFAULT_DATA))
    p.add_argument("--model-root", default=str(DEFAULT_MODEL_ROOT))
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8767)
    p.add_argument("--device", default=None)
    p.add_argument("--task", choices=tuple(TASK_SPECS), default="retrieve_card_from_deck")
    p.add_argument("--split-manifest")\n    p.add_argument("--policy-hz", type=int, choices=(12,24))
    a = p.parse_args(argv)
    configured_hz = int(TASK_SPECS[a.task]["policy_hz"] if a.policy_hz is None else a.policy_hz)\n    _, policy = load_policy(
        a.profile, a.checkpoint, device=a.device,
        data_path=a.data, model_root=a.model_root,
        task=a.task, split_manifest=a.split_manifest, policy_hz=a.policy_hz)
    print(json.dumps({
        "event": "ready", "port": a.port,
        "implementation": "Physical-Intelligence/openpi@15a9616",
        "action_shape": [32, 10], "policy_hz": configured_hz,
        "task": a.task, "prompt": TASK_SPECS[a.task]["prompt"],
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
                        state = np.asarray(request["state"], np.float32)\n                        request_hz = int(np.asarray(request["policy_hz"]).item())\n                        if request_hz != configured_hz:\n                            raise ValueError(\n                                f"policy_hz mismatch: server={configured_hz}, client={request_hz}")
                        if wrist.shape != (3, 240, 320):
                            raise ValueError(f"rgb_wrist has shape {wrist.shape}")
                        if state.shape != (10,):
                            raise ValueError(f"state has shape {state.shape}")
                        result = policy.infer({
                            "wrist_rgb": wrist.transpose(1, 2, 0),
                            "state": state,
                            "prompt": TASK_SPECS[a.task]["prompt"],
                        })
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
