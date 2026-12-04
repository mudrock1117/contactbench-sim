"""E2-B5-F1 strict-QA event and safety regression tests."""
from types import SimpleNamespace

import numpy as np
import pytest

from force_bench.data.timebase import PolicyFrameScheduler, PolicyTimeConfig
from force_bench.policy.allen_key_events import detect_allen_key_events
from force_bench.policy.allen_key_runtime import AllenKeyPolicyRuntime
from force_bench.policy.env import ClosedLoopPolicyEnv, PolicyEnvConfig
from force_bench.policy.evaluation import (
    classify_required_evidence, validate_evaluation_report)


def _row(index, *, inserted=False, table=0.0, pads=(1.0, 1.0),
         fingers=(0.005, 0.005), key_screw=0.0, arm_speed=0.0,
         tool_speed=0.0):
    return SimpleNamespace(
        timestamp=(index + 1) / 60.0,
        inserted=inserted,
        screw_head_rise_m=0.0,
        key_table_force_N=table,
        pad_forces_N=pads,
        finger_dof_m=fingers,
        key_screw_force_N=key_screw,
        robot_max_link_speed_m_s=arm_speed,
        tool_linear_speed_m_s=tool_speed,
        key_end_world=np.array((0.0, 0.0, 0.1)))


def _events(rows, *, in_hand=True, release_finger_dof_m=0.039):
    return detect_allen_key_events(
        rows, in_hand=in_hand, contact_free_N=0.01,
        head_top_z_m=0.0, stop_speed_m_s=0.005, stop_duration_s=0.4, fps=60,
        release_finger_dof_m=release_finger_dof_m)


def test_return_to_table_does_not_pollute_initial_holding_window():
    rows=[_row(i) for i in range(20)]
    rows += [_row(i, fingers=(0.04, 0.04), pads=(0.0, 0.0), table=1.0)
             for i in range(20, 50)]
    result=_events(rows)
    held=result["masks"]["held"]
    assert held[:20].all()
    assert not held[20:].any()
    assert max(row.key_table_force_N for row,use in zip(rows,held) if use)==0.0


def test_release_frames_are_excluded_from_held_mask():
    rows=[_row(i) for i in range(8)]
    rows += [_row(i, fingers=(0.04, 0.04), pads=(0.0, 0.0))
             for i in range(8, 15)]
    result=_events(rows)
    release=result["events"]["tool_release"]["index"]
    assert release==8
    assert not result["masks"]["held"][release:].any()


def test_gelsight_mounted_release_uses_task_joint_coordinate():
    rows=[_row(i, fingers=(0.005, 0.005)) for i in range(8)]
    rows += [_row(i, fingers=(0.01558, 0.01558), pads=(0.0, 0.0))
             for i in range(8, 15)]
    result=_events(rows, release_finger_dof_m=0.01458)
    release=result["events"]["tool_release"]
    assert release["status"]=="measured"
    assert release["index"]==8
    assert release["evidence"]["gripper_width_threshold_m"]==pytest.approx(
        0.02916)


def test_tool_still_held_below_release_reference_is_not_released():
    rows=[_row(i, fingers=(0.005, 0.005)) for i in range(8)]
    rows += [_row(i, fingers=(0.014, 0.014)) for i in range(8, 40)]
    result=_events(rows, release_finger_dof_m=0.01458)
    assert result["events"]["tool_release"]["status"]=="not_measured"
    assert result["events"]["placed_and_still_start"]["status"]=="not_measured"
    assert result["windows"]["post_release_clear"] is None


def test_transient_insert_loss_is_not_final_extraction():
    rows=[_row(i, inserted=(3<=i<8), key_screw=1.0 if 3<=i<8 else 0.0)
          for i in range(12)]
    rows[6]=_row(6, inserted=False, key_screw=0.0)
    # A later valid insertion makes the transient loss non-final.
    result=_events(rows)
    assert result["events"]["last_valid_insertion"]["index"]==7
    assert result["events"]["final_extraction_candidate"]["index"]>=8


def test_final_extraction_requires_sustained_contact_free_tail():
    rows=[_row(i, inserted=(2<=i<6), key_screw=1.0 if 2<=i<6 else 0.0)
          for i in range(12)]
    result=_events(rows)
    event=result["events"]["final_extraction_candidate"]
    assert event["status"]=="measured"
    assert event["index"]==6


def test_policy_boundary_is_frozen_before_probe_history():
    runtime=AllenKeyPolicyRuntime.__new__(AllenKeyPolicyRuntime)
    runtime.history=[_row(i) for i in range(10)]
    runtime.events=[]
    runtime.policy_end_history_index=None
    runtime.policy_end_timestamp=None
    runtime.policy_end_state=None
    runtime.probe_start_history_index=None
    assert runtime.freeze_policy_end()==10
    runtime.history.extend(_row(i) for i in range(10,15))
    assert len(runtime.main_history())==10
    assert runtime.freeze_policy_end()==10


def test_absolute_direct_step_is_rejected_before_using_stale_anchor():
    env=ClosedLoopPolicyEnv.__new__(ClosedLoopPolicyEnv)
    env.config=PolicyEnvConfig(action_type="eef_absolute_10d")
    with pytest.raises(RuntimeError,match=r"replan\(\)/step_next\(\)"):
        env.step(np.zeros(10,dtype=np.float32))


def test_relative_direct_step_keeps_existing_dispatch_semantics():
    env=ClosedLoopPolicyEnv.__new__(ClosedLoopPolicyEnv)
    env.config=PolicyEnvConfig(action_type="eef_relative_10d")
    env.rig=None
    env.done=False
    with pytest.raises(RuntimeError,match="reset"):
        env.step(np.zeros(10,dtype=np.float32))


def test_877_policy_actions_still_schedule_4385_physics_frames():
    timing=PolicyTimeConfig(
        physics_hz=60,policy_hz=12,observation_horizon=2,action_horizon=16)
    scheduler=PolicyFrameScheduler(timing)
    assert sum(scheduler.pop() for _ in range(877))==4385


def test_missing_gelsight_gate_cannot_be_strict_success():
    required=["finite","gel_pads_loaded","gel_coulomb_bounded",
              "gel_probe_crosscheck"]
    strict,measured,failed,unsupported=classify_required_evidence(
        required,{},{"finite":{"pass":True},
                     "gel_pads_loaded":{"pass":True},
                     "gel_coulomb_bounded":{"pass":True}},[])
    assert strict is None
    assert failed==[]
    assert "gel_probe_crosscheck" not in measured
    assert any("gel_probe_crosscheck" in item for item in unsupported)


def test_missing_penetration_pair_is_unsupported_not_fabricated():
    strict,_,failed,unsupported=classify_required_evidence(
        ["finite","penetration_pair:allen_key->screw"],
        {},{"finite":{"pass":True}},
        ["penetration pair allen_key->screw: missing"])
    assert strict is None
    assert not failed
    assert unsupported


def test_measured_failure_wins_over_other_missing_evidence():
    strict,_,failed,unsupported=classify_required_evidence(
        ["screw_tightened","gel_probe_crosscheck"],
        {"screw_tightened":{"pass":False}}, {}, [])
    assert strict is False
    assert failed==["screw_tightened"]
    assert any("gel_probe_crosscheck" in item for item in unsupported)


def test_unknown_evidence_remains_json_null_not_false_or_zero():
    report={"strict_success":None,
            "checks":{"key_off_screw":{"pass":None,
                                      "height_mm":None}}}
    assert validate_evaluation_report(report) is report


def test_nonfinite_physical_evidence_is_still_rejected():
    with pytest.raises(ValueError,match="non-finite"):
        validate_evaluation_report({
            "strict_success":None,
            "checks":{"key_off_screw":{"height_mm":np.inf}}})


def test_high_release_event_is_measured_not_silently_accepted_as_placement():
    rows=[_row(i) for i in range(8)]
    rows += [_row(i,fingers=(0.04,0.04),pads=(0.0,0.0),
                 table=0.0) for i in range(8,40)]
    result=_events(rows)
    assert result["events"]["tool_release"]["status"]=="measured"
    # Height acceptance belongs to strict evaluation and is not invented by
    # the event detector from a later resting state.
    assert "set_down_height_mm" not in (
        result["events"]["tool_release"]["evidence"])


def test_incomplete_extraction_is_distinct_from_unmeasured_insertion():
    never_inserted=_events([_row(i) for i in range(8)])
    assert never_inserted["events"]["final_extraction_candidate"]["status"]=="not_measured"
    still_inserted=_events([
        _row(i,inserted=True,key_screw=1.0) for i in range(8)])
    assert still_inserted["events"]["final_extraction_candidate"]["status"]=="incomplete"


def test_contact_dropout_shorter_than_debounce_is_not_extraction():
    rows=[_row(i,inserted=True,key_screw=1.0) for i in range(6)]
    rows += [_row(i,inserted=False,key_screw=0.0) for i in range(6,8)]
    result=_events(rows)
    assert result["events"]["final_extraction_candidate"]["status"]=="incomplete"


def test_stable_placement_requires_full_original_stop_window():
    rows=[_row(i) for i in range(6)]
    rows += [_row(i,fingers=(0.04,0.04),pads=(0.0,0.0))
             for i in range(6,6+23)]
    result=_events(rows)
    assert result["events"]["placed_and_still_start"]["status"]=="not_measured"


def test_missing_bilateral_grasp_remains_unknown():
    rows=[_row(i,pads=(0.0,0.0)) for i in range(30)]
    result=_events(rows)
    assert result["events"]["stable_bilateral_grasp"]["status"]=="not_measured"
    assert result["windows"]["held"] is None


def test_all_required_measured_passes_are_strict_success():
    strict,measured,failed,unsupported=classify_required_evidence(
        ["task","finite"],{"task":{"pass":True}},
        {"finite":{"pass":True}},[])
    assert strict is True
    assert measured==["task","finite"]
    assert failed==[]
    assert unsupported==[]


def test_probe_frames_are_counted_separately_from_frozen_policy_frames():
    runtime=AllenKeyPolicyRuntime.__new__(AllenKeyPolicyRuntime)
    runtime.history=[_row(i) for i in range(12)]
    runtime.events=[]
    runtime.policy_end_history_index=None
    runtime.policy_end_timestamp=None
    runtime.policy_end_state=None
    runtime.probe_start_history_index=None
    runtime.freeze_policy_end()
    runtime.history.extend(_row(i) for i in range(12,18))
    assert len(runtime.main_history())==12
    assert len(runtime.history)-len(runtime.main_history())==6
