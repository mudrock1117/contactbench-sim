"""Exact, diagnostic-only full-state recording for offline rendering."""
from __future__ import annotations

from pathlib import Path

import numpy as np


class FullStateRecorder:
    """Copy real simulator body state after each completed physics frame.

    The recorder intentionally performs no rendering and exposes no data to a
    policy. Its output is the numerical subset consumed by
    data.compare_wrist_mounts.load_full_states.
    """

    def __init__(self, model, output):
        self.output = Path(output)
        self.body_count = int(model.body_count)
        self.times = []
        self.body_q = []
        self.body_qd = []

    def capture(self, state, timestamp):
        timestamp = float(timestamp)
        if not np.isfinite(timestamp):
            raise ValueError("full-state timestamp must be finite")
        if self.times and timestamp <= self.times[-1]:
            raise ValueError("full-state timestamps must be strictly increasing")
        body_q = np.asarray(state.body_q.numpy()).copy()
        body_qd = np.asarray(state.body_qd.numpy()).copy()
        if body_q.shape != (self.body_count, 7):
            raise ValueError(
                f"body_q must be [{self.body_count},7], got {body_q.shape}")
        if body_qd.shape != (self.body_count, 6):
            raise ValueError(
                f"body_qd must be [{self.body_count},6], got {body_qd.shape}")
        if not np.isfinite(body_q).all() or not np.isfinite(body_qd).all():
            raise ValueError("full-state body arrays must be finite")
        self.times.append(timestamp)
        self.body_q.append(body_q)
        self.body_qd.append(body_qd)

    def arrays(self):
        if not self.times:
            raise RuntimeError("cannot save an empty full-state recording")
        return {
            "t": np.asarray(self.times, dtype=np.float64),
            "body_q": np.stack(self.body_q),
            "body_qd": np.stack(self.body_qd),
        }

    def save(self):
        arrays = self.arrays()
        self.output.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(self.output, **arrays)
        return self.output
