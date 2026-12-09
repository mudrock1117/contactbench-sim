"""CPU contracts for the R2-D8 Allen Key 24 Hz pi0.5 protocol."""
from types import SimpleNamespace

import numpy as np
from force_bench.data.timebase import PolicyFrameScheduler, PolicyTimeConfig
from force_bench.pi05.action_protocol import sample_action_window
from force_bench.pi05.batch_expert_replay import (
    _contract, _effective, _identity, _mode_hz, _upsert)
from force_bench.policy.replay_protocol import (
    EXPERT_WORLD_TARGET_24HZ,
    PI05_EXPERT_REFERENCE_ANCHOR_24HZ,
    PI05_EXPERT_RELATIVE_24HZ,
    chunk_plan,
    expert_action_10d,
)
from force_bench.robot.eef_action import decode_relative_eef


def _args():
    return SimpleNamespace(
        prediction_horizon=32,execution_horizon=8,observation_horizon=1,
        sampling_protocol="causal_v2_tolerant",strict_qa=True,
        post_policy_probe=True,geometry_qa=True)


def test_24hz_causal_window_uses_rational_timestamps_not_integer_stride():
    source=np.arange(0,400,dtype=np.float64)/60.0
    window=sample_action_window(source,0.0,policy_hz=24,horizon=32)
    expected=np.floor(np.arange(32)*60/24+1e-9).astype(np.int64)
    np.testing.assert_array_equal(window.source_indices,expected)
    assert np.all(source[window.source_indices]<=window.query_timestamps+1e-8)
    assert window.repeated_source_count==0


def test_60_24_scheduler_is_global_2_3_sequence_and_has_no_drift():
    timing=PolicyTimeConfig(
        physics_hz=60,policy_hz=24,observation_horizon=1,action_horizon=32)
    scheduler=PolicyFrameScheduler(timing)
    first=[scheduler.pop() for _ in range(24)]
    assert first==[2,3]*12
    assert sum(first)==60
    assert sum(scheduler.pop() for _ in range(1776))==4440
    assert scheduler.step==1800


def test_eight_and_thirty_two_actions_cover_exact_physics_intervals():
    timing=PolicyTimeConfig(60,24,1,32)
    scheduler=PolicyFrameScheduler(timing)
    assert sum(scheduler.pop() for _ in range(8))==20
    assert sum(scheduler.pop() for _ in range(24))==60
    assert scheduler.step==32


def test_odd_chunks_and_short_tail_do_not_reset_scheduler_phase():
    timing=PolicyTimeConfig(60,24,1,32)
    scheduler=PolicyFrameScheduler(timing)
    chunks=(3,5,7,1)
    spans=[sum(scheduler.pop() for _ in range(length)) for length in chunks]
    assert spans==[7,13,17,3]
    assert sum(spans)==40
    assert list(chunk_plan(13,32,8))==[(0,13,8),(8,5,5)]


def test_24hz_relative_and_reference_modes_share_action_encoding_only_anchor_differs():
    expert=np.eye(4)
    actual=np.eye(4);actual[0,3]=0.05
    target=np.eye(4);target[1,3]=0.02
    kwargs=dict(actual_anchor=actual,expert_anchor=expert,
                expert_target=target,gripper_width_m=0.03)
    actual_action=expert_action_10d(PI05_EXPERT_RELATIVE_24HZ,**kwargs)
    oracle_action=expert_action_10d(PI05_EXPERT_REFERENCE_ANCHOR_24HZ,**kwargs)
    np.testing.assert_array_equal(actual_action,oracle_action)
    oracle_target,_=decode_relative_eef(expert,oracle_action)
    actual_target,_=decode_relative_eef(actual,actual_action)
    np.testing.assert_allclose(oracle_target,target,atol=1e-7)
    assert not np.allclose(actual_target,target)


def test_batch_contract_separates_12_and_24hz_experiments():
    args=_args()
    assert _mode_hz(EXPERT_WORLD_TARGET_24HZ)==24
    assert _effective(EXPERT_WORLD_TARGET_24HZ,args)["execution_horizon"]==1
    a=_contract(28,"train","episode","ep28",
                PI05_EXPERT_RELATIVE_24HZ,args)
    b={**a,"policy_hz":12,"mode":"pi05_expert_relative_12hz"}
    assert _identity(a)!=_identity(b)


def test_manifest_upsert_preserves_other_seeds_and_protocols():
    args=_args()
    entries=[
        _contract(26,"train","seed26","ep26",
                  "pi05_expert_relative_12hz",args)]
    new={**_contract(28,"train","seed28","ep28",
                    PI05_EXPERT_RELATIVE_24HZ,args),
         "run_status":"strict_pass"}
    _upsert(entries,new)
    assert {(x["seed"],x["mode"]) for x in entries}=={
        (26,"pi05_expert_relative_12hz"),
        (28,PI05_EXPERT_RELATIVE_24HZ)}
    replaced={**new,"run_status":"complete_strict_fail"}
    _upsert(entries,replaced)
    assert len(entries)==2
    assert next(x for x in entries if x["seed"]==28)["run_status"]=="complete_strict_fail"


def test_dp_12hz_scheduler_remains_five_frames_per_action():
    timing=PolicyTimeConfig(60,12,2,16)
    assert [timing.physics_frames_for_step(i) for i in range(8)]==[5]*8
