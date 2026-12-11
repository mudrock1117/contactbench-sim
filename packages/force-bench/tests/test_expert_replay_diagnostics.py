import json

import numpy as np
import pytest

from force_bench.data.timebase import (
    CAUSAL_PROTOCOL, CAUSAL_PROTOCOL_LEGACY, PolicyFrameScheduler,
    PolicyTimeConfig)
from force_bench.dp.diagnostics import ClosedLoopDiagnosticWriter
from force_bench.policy.replay_protocol import (
    EXPERT_RELATIVE_12HZ, EXPERT_WORLD_TARGET_12HZ, chunk_plan,
    expert_action_10d, expert_policy_samples)
from force_bench.robot.eef_action import decode_relative_eef


def _pose(x=0.0,y=0.0,z=0.0):
    value=np.eye(4)
    value[:3,3]=[x,y,z]
    return value


def test_expert_modes_share_causal_v2_60_to_12_source_grid():
    timestamps=np.asarray([
        sum([1/60]*index) for index in range(601)],dtype=np.float64)
    timing=PolicyTimeConfig(
        60,12,2,16,sampling_protocol=CAUSAL_PROTOCOL)
    ticks,source=expert_policy_samples(
        timestamps,timing,max_actions=120)
    np.testing.assert_array_equal(source,np.arange(120)*5)
    np.testing.assert_allclose(ticks,np.arange(120)/12)
    # B and C consume this one source array; action representation changes
    # only after the source index has been selected.
    assert len(source)==120 and source[-1]==595


def test_initially_aligned_relative_and_world_modes_decode_identically():
    expert_anchor=_pose(0.1,-0.2,0.3)
    target=_pose(0.105,-0.19,0.29)
    relative=expert_action_10d(
        EXPERT_RELATIVE_12HZ,actual_anchor=expert_anchor,
        expert_anchor=expert_anchor,expert_target=target,
        gripper_width_m=0.04)
    world=expert_action_10d(
        EXPERT_WORLD_TARGET_12HZ,actual_anchor=expert_anchor,
        expert_anchor=expert_anchor,expert_target=target,
        gripper_width_m=0.04)
    assert relative.shape==world.shape==(10,)
    np.testing.assert_allclose(relative,world,atol=1e-12)
    decoded_relative,_=decode_relative_eef(expert_anchor,relative)
    decoded_world,_=decode_relative_eef(expert_anchor,world)
    np.testing.assert_allclose(decoded_relative,target,atol=1e-12)
    np.testing.assert_allclose(decoded_world,target,atol=1e-12)


def test_offset_actual_tcp_separates_local_delta_from_world_target():
    expert_anchor=_pose(0.1,0.2,0.3)
    actual_anchor=_pose(0.13,0.18,0.31)
    target=_pose(0.11,0.21,0.295)
    relative=expert_action_10d(
        EXPERT_RELATIVE_12HZ,actual_anchor=actual_anchor,
        expert_anchor=expert_anchor,expert_target=target,
        gripper_width_m=0.03)
    world=expert_action_10d(
        EXPERT_WORLD_TARGET_12HZ,actual_anchor=actual_anchor,
        expert_anchor=expert_anchor,expert_target=target,
        gripper_width_m=0.03)
    decoded_relative,_=decode_relative_eef(actual_anchor,relative)
    decoded_world,_=decode_relative_eef(actual_anchor,world)
    np.testing.assert_allclose(
        decoded_relative[:3,3]-actual_anchor[:3,3],
        target[:3,3]-expert_anchor[:3,3],atol=1e-12)
    np.testing.assert_allclose(decoded_world,target,atol=1e-12)
    assert not np.allclose(decoded_relative[:3,3],target[:3,3])


def test_execution_horizon_one_replans_every_action_and_uses_600_frames():
    plan=list(chunk_plan(120,16,1))
    assert [start for start,_,_ in plan]==list(range(120))
    assert all(execute==1 for _,_,execute in plan)
    scheduler=PolicyFrameScheduler(PolicyTimeConfig(60,12,2,16))
    assert sum(scheduler.pop() for _ in range(120))==600


def test_legacy_source_grid_remains_explicitly_available():
    timestamps=np.arange(0,10+1/60,1/60,dtype=np.float64)
    timing=PolicyTimeConfig(
        60,12,2,16,sampling_protocol=CAUSAL_PROTOCOL_LEGACY)
    ticks,source=expert_policy_samples(
        timestamps,timing,max_actions=10)
    assert len(ticks)==len(source)==10
    assert np.all(timestamps[source]<=ticks)


def test_replay_diagnostics_are_strict_json_with_unavailable_nulls(tmp_path):
    writer=ClosedLoopDiagnosticWriter(tmp_path)
    writer.action({
        "expert_source_index":0,
        "robot_screw_contact_interval_peak_N":None,
        "robot_screw_contact_interval_status":"unavailable",
        "raw_action_10d":np.zeros(10)})
    writer.summary({
        "mode":EXPERT_RELATIVE_12HZ,
        "attempted_actions":1,
        "evaluation":{"strict_success":None}})
    action=json.loads((tmp_path/"actions.jsonl").read_text())
    summary=json.loads((tmp_path/"summary.json").read_text())
    assert action["robot_screw_contact_interval_peak_N"] is None
    assert summary["evaluation"]["strict_success"] is None


@pytest.mark.parametrize("mode",["unknown","eef_relative_12hz"])
def test_expert_action_encoder_rejects_non_diagnostic_modes(mode):
    with pytest.raises(ValueError,match="unsupported expert"):
        expert_action_10d(
            mode,actual_anchor=np.eye(4),expert_anchor=np.eye(4),
            expert_target=np.eye(4),gripper_width_m=0.04)
