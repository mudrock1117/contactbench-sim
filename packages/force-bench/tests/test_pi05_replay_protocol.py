"""CPU contracts for tolerant pi0.5 sampling and 32x8 expert replay."""
import numpy as np
import pytest
from force_bench.data.timebase import CAUSAL_PROTOCOL, causal_tolerance
from force_bench.pi05.action_protocol import sample_action_window
from force_bench.policy.replay_protocol import (
    EXPERT_RELATIVE_12HZ, PI05_EXPERT_RELATIVE_12HZ,
    chunk_plan, expert_action_10d)
from force_bench.robot.eef_action import decode_relative_eef

def test_tolerant_boundary_differs_from_zero_tolerance_searchsorted():
    source=np.arange(80,dtype=np.float64)/60.0
    query=5.0/60.0
    source[5]=query+1e-12
    window=sample_action_window(source,query,policy_hz=12,horizon=4,
                                protocol=CAUSAL_PROTOCOL)
    assert window.source_indices[0]==5
    assert window.legacy_searchsorted_indices[0]==4
    assert np.all(window.source_indices==np.array([5,10,15,20]))

def test_dataset_and_audit_share_source_metadata_without_model_fields():
    source=np.arange(200,dtype=np.float64)/60.0
    window=sample_action_window(source,0.0,policy_hz=12,horizon=32)
    assert window.anchor_index==0
    assert window.source_indices.shape==(32,)
    assert window.source_indices.tolist()==list(range(0,160,5))
    assert window.repeated_source_count==0

def test_pi05_32_prediction_8_execution_and_incomplete_tail():
    plans=list(chunk_plan(19,32,8))
    assert plans==[(0,19,8),(8,11,8),(16,3,3)]
    assert sum(executed for _,_,executed in plans)==19
    assert list(chunk_plan(16,16,8))==[(0,16,8),(8,8,8)]

def test_expert_and_actual_anchor_have_distinct_physical_semantics():
    expert_anchor=np.eye(4)
    actual_anchor=np.eye(4); actual_anchor[0,3]=0.1
    target=np.eye(4); target[1,3]=0.02
    action=expert_action_10d(
        PI05_EXPERT_RELATIVE_12HZ,actual_anchor=actual_anchor,
        expert_anchor=expert_anchor,expert_target=target,
        gripper_width_m=0.03)
    mathematical,_=decode_relative_eef(expert_anchor,action)
    physical,_=decode_relative_eef(actual_anchor,action)
    np.testing.assert_allclose(mathematical,target,atol=1e-7)
    assert physical[0,3]==pytest.approx(0.1)
    assert physical[1,3]==pytest.approx(0.02)

def test_legacy_relative_mode_keeps_same_local_encoding():
    anchor=np.eye(4); target=np.eye(4); target[2,3]=0.01
    legacy=expert_action_10d(
        EXPERT_RELATIVE_12HZ,actual_anchor=anchor,
        expert_anchor=anchor,expert_target=target,gripper_width_m=.02)
    pi05=expert_action_10d(
        PI05_EXPERT_RELATIVE_12HZ,actual_anchor=anchor,
        expert_anchor=anchor,expert_target=target,gripper_width_m=.02)
    np.testing.assert_array_equal(legacy,pi05)

def test_exact_and_tolerant_final_action_boundaries():
    source=np.arange(200,dtype=np.float64)/60.0
    exact=sample_action_window(source,source[-1],policy_hz=12,horizon=1)
    assert exact.source_indices.tolist()==[len(source)-1]
    tolerance=causal_tolerance(source,np.asarray([source[-1]]),protocol=CAUSAL_PROTOCOL)
    rounded=sample_action_window(
        source,source[-1]+tolerance/2,policy_hz=12,horizon=1)
    assert rounded.source_indices.tolist()==[len(source)-1]
    with pytest.raises(IndexError,match="boundary"):
        sample_action_window(
            source,source[-1]+2*tolerance,policy_hz=12,horizon=1)


def test_complete_32_step_window_keeps_last_action_once():
    source=np.arange(200,dtype=np.float64)/60.0
    anchor=source[-1]-31/12
    window=sample_action_window(source,anchor,policy_hz=12,horizon=32)
    assert window.source_indices[-1]==len(source)-1
    assert len(np.unique(window.source_indices))==32
    assert window.repeated_source_count==0
    tolerance=causal_tolerance(source,window.query_timestamps)
    with pytest.raises(IndexError,match="boundary"):
        sample_action_window(
            source,anchor+2*tolerance,policy_hz=12,horizon=32)


def test_card_24hz_boundary_sampling_remains_supported():
    source=np.arange(80,dtype=np.float64)/60.0
    window=sample_action_window(source,0.0,policy_hz=24,horizon=4)
    assert window.source_indices.tolist()==[0,2,5,7]


def test_window_rejects_negative_and_episode_overflow():
    source=np.arange(20,dtype=np.float64)/60.0
    with pytest.raises(IndexError,match="before"):
        sample_action_window(source,-1/60,policy_hz=12,horizon=1)
    with pytest.raises(IndexError,match="boundary"):
        sample_action_window(source,source[-1],policy_hz=12,horizon=2)
