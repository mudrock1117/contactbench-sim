"""Shared causal timebase rules for offline windows and online policies."""
from dataclasses import dataclass

import numpy as np


CAUSAL_PROTOCOL_LEGACY = "causal_v1_strict"
CAUSAL_PROTOCOL = "causal_v2_tolerant"
CAUSAL_PROTOCOLS = (CAUSAL_PROTOCOL_LEGACY, CAUSAL_PROTOCOL)


@dataclass(frozen=True)
class PolicyTimeConfig:
    physics_hz: float = 60.0
    policy_hz: float = 12.0
    observation_horizon: int = 2
    action_horizon: int = 16
    sampling_protocol: str = CAUSAL_PROTOCOL

    def __post_init__(self):
        if self.physics_hz <= 0 or self.policy_hz <= 0 or self.policy_hz > self.physics_hz:
            raise ValueError("frequencies must be positive and policy_hz <= physics_hz")
        if self.observation_horizon < 1 or self.action_horizon < 1:
            raise ValueError("horizons must be positive")
        if self.sampling_protocol not in CAUSAL_PROTOCOLS:
            raise ValueError(f"unknown sampling protocol {self.sampling_protocol!r}")

    @property
    def policy_dt(self):
        return 1.0 / self.policy_hz

    @property
    def physics_frames_per_action(self):
        ratio = self.physics_hz / self.policy_hz
        if not np.isclose(ratio, round(ratio)):
            raise ValueError("non-integer rate uses physics_frames_for_step()")
        return int(round(ratio))

    def physics_frames_for_step(self, step):
        """Causal integer frame span; 60/24 Hz alternates 2,3 frames."""
        if int(step) != step or step < 0:
            raise ValueError("step must be a nonnegative integer")
        ratio = self.physics_hz / self.policy_hz
        # Cumulative floor edges match timestamp intervals [k/f, (k+1)/f)
        # and avoid round-to-even. Integer ratios (including DP 60/12=5)
        # are unchanged.
        edge = lambda value: int(np.floor(value * ratio + 1.0e-12))
        return edge(step + 1) - edge(step)


class PolicyFrameScheduler:
    """Online counterpart of timestamp sampling, including rational rates."""
    def __init__(self, config):
        self.config, self.step = config, 0

    def pop(self):
        frames = self.config.physics_frames_for_step(self.step)
        self.step += 1
        return frames

    def reset(self):
        self.step = 0


def causal_tolerance(source_timestamps, query_timestamps, *,
                     protocol=CAUSAL_PROTOCOL):
    """Shared numerical boundary tolerance for causal timestamp operations."""
    source = np.asarray(source_timestamps, dtype=np.float64)
    query = np.asarray(query_timestamps, dtype=np.float64)
    if (source.ndim != 1 or query.ndim != 1 or len(source) == 0
            or not np.isfinite(source).all() or not np.isfinite(query).all()
            or (len(source) > 1 and not (np.diff(source) > 0).all())):
        raise ValueError("timestamps must be finite increasing vectors")
    if protocol == CAUSAL_PROTOCOL_LEGACY:
        return 0.0
    if protocol != CAUSAL_PROTOCOL:
        raise ValueError(f"unknown sampling protocol {protocol!r}")
    positive = np.diff(source)
    interval = float(positive.min()) if len(positive) else 0.0
    scale = max(1.0, float(np.max(np.abs(source))),
                float(np.max(np.abs(query), initial=0.0)))
    return max(32.0 * np.finfo(np.float64).eps * scale,
               interval * 1.0e-6)


def causal_indices(source_timestamps, query_timestamps, *,
                   protocol=CAUSAL_PROTOCOL):
    """Newest causally equivalent source sample for each query.

    v2 admits only floating-point boundary error: one millionth of the
    smallest positive source interval, still far below a physics frame.
    """
    source = np.asarray(source_timestamps, dtype=np.float64)
    query = np.asarray(query_timestamps, dtype=np.float64)
    tolerance = causal_tolerance(source, query, protocol=protocol)
    indices = np.searchsorted(source, query + tolerance, side="right") - 1
    valid = indices >= 0
    if np.any(source[indices[valid]] > query[valid] + tolerance):
        raise RuntimeError("causal sampling selected a true future sample")
    return indices


def policy_action_ticks(state_timestamps, config):
    """Policy starts whose full hold interval remains inside the episode."""
    timestamps = np.asarray(state_timestamps, dtype=np.float64)
    duration = timestamps[-1] - timestamps[0]
    count = int(np.floor(duration / config.policy_dt + 1e-10))
    ticks = timestamps[0] + np.arange(count, dtype=np.float64) * config.policy_dt
    return ticks[ticks + config.policy_dt <= timestamps[-1] + 1e-12]


def resample_joint_actions(actions, state_timestamps, query_timestamps, *,
                           protocol=CAUSAL_PROTOCOL):
    """Sample the 60 Hz action active at each policy start timestamp."""
    actions = np.asarray(actions)
    state_timestamps = np.asarray(state_timestamps, dtype=np.float64)
    query = np.asarray(query_timestamps, dtype=np.float64)
    indices = causal_indices(
        state_timestamps[:-1], query, protocol=protocol)
    if np.any(indices < 0) or np.any(indices >= len(actions)):
        raise ValueError("policy action query crosses the episode boundary")
    return actions[indices].copy(), indices.astype(np.int64)


class ActionChunkExecutor:
    """Consume a predicted chunk once; replacing it implements replanning."""
    def __init__(self):
        self._chunk = None
        self._next = 0

    def replan(self, actions):
        actions = np.asarray(actions)
        if actions.ndim != 2 or len(actions) == 0:
            raise ValueError("action chunk must be nonempty [N,A]")
        self._chunk, self._next = actions.copy(), 0

    def pop(self):
        if self._chunk is None or self._next >= len(self._chunk):
            raise RuntimeError("action chunk exhausted; replan is required")
        action = self._chunk[self._next].copy()
        self._next += 1
        return action

    @property
    def remaining(self):
        return 0 if self._chunk is None else len(self._chunk) - self._next
