"""Pure validation and accounting helpers for physical expert replay."""
from __future__ import annotations

from dataclasses import dataclass
from numbers import Integral


@dataclass(frozen=True)
class ReplayScenePlan:
    episode_seed: int
    scene_seed: int | None
    scene_args: tuple[str, ...]
    start: str


def _episode_seed(metadata) -> int:
    if "seed" not in metadata:
        raise ValueError("episode metadata has no seed; refusing seed-0 fallback")
    raw = metadata["seed"]
    if isinstance(raw, bool) or not isinstance(raw, Integral):
        raise ValueError("episode metadata seed must be an integer in [0, 2**32)")
    seed = int(raw)
    if not 0 <= seed < 2**32:
        raise ValueError("episode metadata seed must be an integer in [0, 2**32)")
    return seed


def replay_scene_plan(metadata, spec) -> ReplayScenePlan:
    """Recover the scene-start contract recorded by ``data.collect``.

    ``seed`` always identifies the episode.  It is a scene argument only when
    collection actually recorded a randomized ``--seed`` start.  This avoids
    inventing randomization for legacy/nominal Allen-key episodes.
    """
    from force_bench.appendix_tasks.variations import SEEDED

    seed = _episode_seed(metadata)
    collection = metadata.get("collection")
    if not isinstance(collection, dict):
        raise ValueError("episode metadata has no collection start contract")
    start = collection.get("start")
    recorded = collection.get("task_arguments")
    if not isinstance(recorded, list) or not all(isinstance(x, str) for x in recorded):
        raise ValueError("episode collection.task_arguments must be a string list")
    seed_positions = [i for i, value in enumerate(recorded) if value == "--seed"]

    if start == "nominal":
        if seed_positions:
            raise ValueError("nominal episode metadata unexpectedly contains --seed")
        return ReplayScenePlan(seed, None, (), start)
    if start != "random (--seed)":
        raise ValueError(f"unsupported episode collection.start {start!r}")
    if getattr(spec, "module", None) not in SEEDED:
        raise ValueError(
            f"episode claims a randomized start, but task module {spec.module!r} "
            "is not registered as seed-capable")
    if len(seed_positions) != 1:
        raise ValueError("randomized episode must record exactly one --seed argument")
    index = seed_positions[0]
    if index + 1 >= len(recorded) or recorded[index + 1] != str(seed):
        raise ValueError("recorded scene seed does not match episode metadata seed")
    return ReplayScenePlan(seed, seed, ("--seed", str(seed)), start)


def chunk_plan(total: int, prediction_horizon: int, execution_horizon: int):
    """Yield overlapping prediction chunks and the causal prefix to execute."""
    if total < 0 or prediction_horizon < 1 or execution_horizon < 1:
        raise ValueError("replay horizons must be positive and total non-negative")
    if execution_horizon > prediction_horizon:
        raise ValueError("execution horizon cannot exceed prediction horizon")
    start = 0
    while start < total:
        predicted = min(prediction_horizon, total - start)
        executed = min(execution_horizon, total - start)
        yield start, predicted, executed
        start += executed


@dataclass
class ReplayCounters:
    attempted_actions: int = 0
    successful_actions: int = 0
    failed_actions: int = 0
    clipped_actions: int = 0

    def record(self, info):
        self.attempted_actions += 1
        success = bool(info.get("action_success", False))
        self.successful_actions += int(success)
        self.failed_actions += int(not success)
        self.clipped_actions += int(bool(info.get("action_clipped", False)))

    def as_dict(self):
        return {
            "attempted_actions": self.attempted_actions,
            "successful_actions": self.successful_actions,
            "failed_actions": self.failed_actions,
            "clipped_actions": self.clipped_actions,
            "action_success_rate": (
                self.successful_actions / self.attempted_actions
                if self.attempted_actions else None),
            # Compatibility: this legacy field always counted successful actions.
            "executed_actions": self.successful_actions,
        }

