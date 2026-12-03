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
                task_name=None):
        payload = {"proprio": np.asarray(proprio, dtype=np.float32)}
        payload.update({f"rgb_{name}": np.asarray(value, dtype=np.uint8)
                        for name, value in images.items()})
        if task_name is not None:
            payload["expected_task"] = np.frombuffer(
                str(task_name).encode(), dtype=np.uint8)
        if seed is not None:
            payload["diagnostic_seed"] = np.asarray(int(seed), dtype=np.int64)
        if return_details:
            payload["return_details"] = np.asarray(True)
        send_arrays(self.sock, payload)
        response = receive_arrays(self.sock)
        if "error" in response:
            raise RuntimeError(bytes(response["error"]).decode())
        actions = np.asarray(response["actions"], dtype=np.float32)
        if not return_details:
            return actions
        result = dict(response)
        result["actions"] = actions
        return result

    def close(self):
        self.sock.close()
