"""Length-prefixed NPZ transport between simulation and PyTorch environments."""
from __future__ import annotations

from io import BytesIO
import socket
import struct

import numpy as np


def _receive_exact(sock, size):
    chunks = []
    while size:
        chunk = sock.recv(size)
        if not chunk:
            raise ConnectionError("inference connection closed")
        chunks.append(chunk); size -= len(chunk)
    return b"".join(chunks)


def send_arrays(sock, arrays):
    stream = BytesIO()
    np.savez_compressed(stream, **arrays)
    payload = stream.getvalue()
    sock.sendall(struct.pack("!Q", len(payload)) + payload)


def receive_arrays(sock):
    size = struct.unpack("!Q", _receive_exact(sock, 8))[0]
    if size > 512 * 1024 * 1024:
        raise ValueError("inference message exceeds 512 MiB")
    with np.load(BytesIO(_receive_exact(sock, size)), allow_pickle=False) as data:
        return {key: data[key] for key in data.files}


class InferenceClient:
    def __init__(self, host="127.0.0.1", port=8765, timeout=120.0):
        self.sock = socket.create_connection((host, int(port)), timeout=timeout)

    def predict(self, proprio, images, *, seed=None, return_details=False,
                task_name=None, action_representation=None,
                observation_representation=None,
                expected_observation_horizon=None, tactile=None,
                tactile_valid=None, tactile_timestamp=None,
                tactile_age_s=None, expected_tactile_enabled=False):
        payload = {"proprio": np.asarray(proprio, dtype=np.float32)}
        payload.update({f"rgb_{name}": np.asarray(value, dtype=np.uint8)
                        for name, value in images.items()})
        payload["expected_tactile_enabled"] = np.asarray(
            bool(expected_tactile_enabled))
        tactile_fields = (tactile, tactile_valid, tactile_timestamp, tactile_age_s)
        if any(value is not None for value in tactile_fields):
            if not all(value is not None for value in tactile_fields):
                raise ValueError("all tactile transport fields must be supplied together")
            payload["tactile"] = np.asarray(tactile, dtype=np.float32)
            payload["tactile_valid"] = np.asarray(tactile_valid, dtype=np.float32)
            payload["tactile_timestamp"] = np.asarray(
                tactile_timestamp, dtype=np.float64)
            payload["tactile_age_s"] = np.asarray(tactile_age_s, dtype=np.float64)
        if task_name is not None:
            payload["expected_task"] = np.frombuffer(
                str(task_name).encode(), dtype=np.uint8)
        if action_representation is not None:
            payload["expected_action_representation"] = np.frombuffer(
                str(action_representation).encode(), dtype=np.uint8)
        if observation_representation is not None:
            payload["expected_observation_representation"] = np.frombuffer(
                str(observation_representation).encode(), dtype=np.uint8)
        if expected_observation_horizon is not None:
            payload["expected_observation_horizon"] = np.asarray(
                int(expected_observation_horizon), dtype=np.int64)
        if seed is not None:
            payload["diagnostic_seed"] = np.asarray(int(seed), dtype=np.int64)
        if return_details:
            payload["return_details"] = np.asarray(True)
        send_arrays(self.sock, payload)
        response = receive_arrays(self.sock)
        if "error" in response:
            raise RuntimeError(bytes(response["error"]).decode())
        actions = np.asarray(response["actions"], dtype=np.float32)
        actual_representation = (
            bytes(response["action_representation"]).decode()
            if "action_representation" in response else None)
        if (action_representation is not None
                and actual_representation != str(action_representation)):
            raise RuntimeError(
                f"inference response action representation "
                f"{actual_representation!r} != expected "
                f"{str(action_representation)!r}")
        actual_observation = (
            bytes(response["observation_representation"]).decode()
            if "observation_representation" in response else None)
        if (observation_representation is not None
                and actual_observation != str(observation_representation)):
            raise RuntimeError(
                f"inference response observation representation "
                f"{actual_observation!r} != expected "
                f"{str(observation_representation)!r}")
        if expected_observation_horizon is not None:
            actual_horizon = (
                int(response["observation_horizon"].item())
                if "observation_horizon" in response else None)
            if actual_horizon != int(expected_observation_horizon):
                raise RuntimeError(
                    f"inference response observation horizon {actual_horizon!r} "
                    f"!= expected {int(expected_observation_horizon)}")
        actual_tactile = bool(
            response.get("tactile_enabled", np.asarray(False)).item())
        if actual_tactile != bool(expected_tactile_enabled):
            raise RuntimeError(
                f"inference response tactile_enabled={actual_tactile} "
                f"!= expected {bool(expected_tactile_enabled)}")
        if not return_details:
            return actions
        result = dict(response)
        result["actions"] = actions
        return result

    def close(self):
        self.sock.close()
