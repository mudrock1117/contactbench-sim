"""Pure NumPy action-window sampling shared by pi0.5 data, audit and replay."""
from __future__ import annotations
from dataclasses import dataclass
import numpy as np
from force_bench.data.timebase import (
    CAUSAL_PROTOCOL, causal_indices, causal_tolerance)

@dataclass(frozen=True)
class ActionWindow:
    anchor_timestamp: float
    query_timestamps: np.ndarray
    source_indices: np.ndarray
    source_timestamps: np.ndarray
    legacy_searchsorted_indices: np.ndarray
    anchor_index: int
    repeated_source_count: int

def sample_action_window(action_timestamps, anchor_timestamp, *,
                         policy_hz=12, horizon=32,
                         protocol=CAUSAL_PROTOCOL):
    """Return bounded causal source indices and legacy-index diagnostics."""
    source=np.asarray(action_timestamps,dtype=np.float64)
    anchor=float(anchor_timestamp)
    if source.ndim!=1 or len(source)==0 or not np.isfinite(source).all():
        raise ValueError("action timestamps must be a nonempty finite vector")
    if not np.isfinite(anchor) or policy_hz<=0 or int(horizon)<1:
        raise ValueError("anchor, policy_hz and horizon must be valid")
    query=anchor+np.arange(int(horizon),dtype=np.float64)/float(policy_hz)
    tolerance=causal_tolerance(source,query,protocol=protocol)
    if query[0] < source[0]-tolerance:
        raise IndexError("action window starts before the episode")
    if query[-1] > source[-1]+tolerance:
        raise IndexError("action window crosses the episode boundary")
    indices=causal_indices(source,query,protocol=protocol).astype(np.int64)
    legacy=(np.searchsorted(source,query,side="right")-1).astype(np.int64)
    if np.any(indices<0):
        raise IndexError("action window starts before the episode")
    if np.any(indices>=len(source)):
        raise IndexError("action window crosses the episode boundary")
    selected=source[indices]
    # causal_indices already checks this; keep an explicit window invariant.
    if np.any(selected>query+tolerance):
        raise RuntimeError("action window selected a true future command")
    return ActionWindow(
        anchor_timestamp=anchor,query_timestamps=query,
        source_indices=indices,source_timestamps=selected,
        legacy_searchsorted_indices=legacy,anchor_index=int(indices[0]),
        repeated_source_count=int(np.sum(np.diff(indices)==0)))
