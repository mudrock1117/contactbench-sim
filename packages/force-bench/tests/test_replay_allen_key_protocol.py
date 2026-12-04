
from types import SimpleNamespace

import pytest

from force_bench.data.collect import task_arguments
from force_bench.policy.replay_protocol import (
    ReplayCounters, chunk_plan, replay_scene_plan)


def _metadata(seed=34, *, start="nominal", task_arguments_=None):
    return {
        "seed": seed,
        "collection": {
            "start": start,
            "task_arguments": ([] if task_arguments_ is None
                               else task_arguments_),
        },
    }


def test_nominal_allen_key_replay_matches_collection_arguments():
    spec = SimpleNamespace(
        module="tighten_screw_with_allen_key_from_table", argv=())
    collected = task_arguments(spec, 34, random_start=True)
    assert collected == []  # Allen Key currently has no randomized start.
    plan = replay_scene_plan(
        _metadata(task_arguments_=collected), spec)
    assert plan.episode_seed == 34
    assert plan.scene_seed is None
    assert plan.scene_args == ()


def test_seeded_replay_passes_scene_seed_exactly_once():
    from force_bench.appendix_tasks.variations import SEEDED

    module = next(iter(SEEDED))
    spec = SimpleNamespace(module=module, argv=("--variant", "x"))
    collected = task_arguments(spec, 34, random_start=True)
    assert collected.count("--seed") == 1
    plan = replay_scene_plan(_metadata(
        start="random (--seed)", task_arguments_=collected), spec)
    assert plan.scene_seed == 34
    # spec.argv is supplied by cli._run_plan; replay adds only the seed suffix.
    assert plan.scene_args == ("--seed", "34")


@pytest.mark.parametrize("metadata", [
    {"collection": {"start": "nominal", "task_arguments": []}},
    _metadata(seed=True),
    _metadata(seed=-1),
    _metadata(seed=2**32),
    _metadata(seed="34"),
])
def test_replay_rejects_missing_or_invalid_episode_seed(metadata):
    spec = SimpleNamespace(module="not_seeded", argv=())
    with pytest.raises(ValueError, match="seed"):
        replay_scene_plan(metadata, spec)


def test_unseeded_task_still_rejects_claimed_random_start():
    spec = SimpleNamespace(module="not_seeded", argv=())
    with pytest.raises(ValueError, match="not registered"):
        replay_scene_plan(_metadata(
            start="random (--seed)",
            task_arguments_=["--seed", "34"]), spec)


def test_prediction_16_execution_8_and_short_tail():
    assert list(chunk_plan(21, 16, 8)) == [
        (0, 16, 8),
        (8, 13, 8),
        (16, 5, 5),
    ]
    assert list(chunk_plan(21, 16, 16)) == [
        (0, 16, 16),
        (16, 5, 5),
    ]


def test_replay_action_statistics_keep_legacy_success_semantics():
    counters = ReplayCounters()
    counters.record({"action_success": True, "action_clipped": False})
    counters.record({"action_success": False, "action_clipped": True})
    counters.record({"action_success": True, "action_clipped": True})
    stats = counters.as_dict()
    assert stats == {
        "attempted_actions": 3,
        "successful_actions": 2,
        "failed_actions": 1,
        "clipped_actions": 2,
        "action_success_rate": pytest.approx(2 / 3),
        "executed_actions": 2,
    }


def test_initialization_failure_closes_partial_environment():
    from force_bench.policy.replay_allen_key import _reset_or_close

    class FailedEnvironment:
        closed = False

        def reset(self):
            raise RuntimeError("scene failed")

        def close(self):
            self.closed = True

    env = FailedEnvironment()
    with pytest.raises(RuntimeError, match="scene failed"):
        _reset_or_close(env)
    assert env.closed

