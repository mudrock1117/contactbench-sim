"""Pure-CPU contracts for R2-D multi-episode expert replay tooling."""
import json
from types import SimpleNamespace

import numpy as np
import pytest

from force_bench.pi05.analyze_expert_replay import (
    _penetration_summary, analyze_batch, analyze_run)
from force_bench.pi05.batch_expert_replay import (
    MODES, _complete, _contract, _effective, _load_manifest)
from force_bench.policy.replay_protocol import (
    PI05_EXPERT_REFERENCE_ANCHOR_12HZ,
    PI05_EXPERT_RELATIVE_12HZ,
    chunk_plan,
    expert_action_10d,
)
from force_bench.robot.eef_action import decode_relative_eef


def _args(**updates):
    values=dict(
        prediction_horizon=32, execution_horizon=8, observation_horizon=1,
        sampling_protocol="causal_v2_tolerant", strict_qa=True,
        post_policy_probe=True, geometry_qa=True)
    values.update(updates)
    return SimpleNamespace(**values)


def test_reference_anchor_oracle_recovers_recorded_target_without_changing_actual_mode():
    expert=np.eye(4)
    actual=np.eye(4); actual[:3,3]=[0.1,-0.02,0.03]
    target=np.eye(4); target[:3,3]=[0.01,0.02,0.04]
    target[:3,:3]=np.array([[0,-1,0],[1,0,0],[0,0,1]],float)
    relative=expert_action_10d(
        PI05_EXPERT_RELATIVE_12HZ, actual_anchor=actual,
        expert_anchor=expert, expert_target=target, gripper_width_m=0.031)
    oracle=expert_action_10d(
        PI05_EXPERT_REFERENCE_ANCHOR_12HZ, actual_anchor=actual,
        expert_anchor=expert, expert_target=target, gripper_width_m=0.031)
    np.testing.assert_array_equal(relative,oracle)
    decoded_oracle,width=decode_relative_eef(expert,oracle)
    decoded_actual,_=decode_relative_eef(actual,relative)
    np.testing.assert_allclose(decoded_oracle,target,atol=1e-7)
    assert width==pytest.approx(0.031)
    assert not np.allclose(decoded_actual,target)


def test_pi05_chunk_accounting_has_109_full_chunks_and_five_action_tail():
    plans=list(chunk_plan(877,32,8))
    assert len(plans)==110
    assert sum(execute for _,_,execute in plans)==877
    assert all(execute==8 for _,_,execute in plans[:-1])
    assert plans[-1]==(872,5,5)


def test_batch_effective_protocol_keeps_world_baseline_and_pi05_h32_e8():
    world=_effective("expert_world_target_12hz",_args())
    assert world==dict(prediction_horizon=16,execution_horizon=1,
                       observation_horizon=1)
    for mode in (value for value in MODES if "pi05_" in value):
        assert _effective(mode,_args())==dict(
            prediction_horizon=32,execution_horizon=8,observation_horizon=1)


def test_manifest_rejects_sealed_seed_before_episode_path_access(tmp_path):
    manifest=tmp_path/"split.json"
    manifest.write_text(json.dumps({"version":1,"splits":{
        "test":[{"seed":35,"path":"must-not-be-opened","episode_id":"sealed"}]}}))
    with pytest.raises(ValueError,match="sealed"):
        _load_manifest(tmp_path,manifest,[35])


def test_manifest_selects_only_declared_train_and_validation(tmp_path):
    manifest=tmp_path/"split.json"
    manifest.write_text(json.dumps({"version":1,"splits":{
        "train":[{"seed":26,"path":"seed26","episode_id":"ep26"}],
        "validation":[{"seed":34,"path":"seed34","episode_id":"ep34"}],
        "test":[{"seed":35,"path":"seed35","episode_id":"ep35"}]}}))
    selected=_load_manifest(tmp_path,manifest,[26,34])
    assert set(selected)=={26,34}
    assert selected[26][0]=="train"
    assert selected[34][0]=="validation"


def _complete_result(path,contract,strict):
    path.mkdir(parents=True)
    (path/"batch_run_config.json").write_text(json.dumps(contract))
    summary={"mode":contract["mode"],
             "prediction_horizon":contract["prediction_horizon"],
             "execution_horizon":contract["execution_horizon"],
             "attempted_actions":877,"successful_actions":877,"failed_actions":0,
             "executed_actions":877,"physics_steps":4385,
             "evaluation":{"strict_success":strict}}
    (path/"summary.json").write_text(json.dumps(summary))
    (path/"actions.jsonl").write_text("")
    np.savez(path/"allen_key_physics_60hz.npz",timestamp=np.array([]))
    (path/"allen_key_policy_evidence.json").write_text("{}")


def test_resume_accepts_complete_strict_failure_but_rejects_incompatible_config(tmp_path):
    contract=_contract(26,"train",tmp_path/"episode","ep26",
                       PI05_EXPERT_RELATIVE_12HZ,_args())
    run=tmp_path/"run"; _complete_result(run,contract,False)
    assert _complete(run,contract)==(True,"complete_strict_fail")
    incompatible={**contract,"execution_horizon":4}
    assert _complete(run,incompatible)==(False,"incompatible_config")


def test_incomplete_result_is_not_resumable(tmp_path):
    contract=_contract(26,"train",tmp_path/"episode","ep26",
                       PI05_EXPERT_RELATIVE_12HZ,_args())
    run=tmp_path/"run";run.mkdir()
    (run/"batch_run_config.json").write_text(json.dumps(contract))
    assert _complete(run,contract)==(False,"incomplete_output")


def test_analysis_preserves_missing_physics_as_null_and_writes_contract_files(tmp_path):
    run=tmp_path/"run";run.mkdir()
    summary={"attempted_actions":1,"successful_actions":1,"failed_actions":0,
             "executed_actions":1,"clipped_actions":0,"physics_steps":5,
             "simulated_duration_s":1/12,
             "evaluation":{"strict_success":None,"checks":{},
                           "failed_checks":[],"unsupported_checks":["probe"]}}
    (run/"summary.json").write_text(json.dumps(summary))
    (run/"actions.jsonl").write_text(json.dumps({
        "action_index":0,"chunk_start_index":0,
        "expert_anchor_tcp_world":np.eye(4).tolist(),
        "actual_chunk_anchor_tcp_world":np.eye(4).tolist()})+"\n")
    (run/"allen_key_policy_evidence.json").write_text("{}")
    np.savez(run/"allen_key_physics_60hz.npz",timestamp=np.array([0.0]))
    entry={"seed":26,"split":"train","mode":PI05_EXPERT_RELATIVE_12HZ,
           "prediction_horizon":32,"execution_horizon":8,
           "result_source":"executed","run_status":"complete_strict_fail",
           "result_path":str(run)}
    row=analyze_run(entry)
    assert row["executed_actions"]==1
    assert row["turned_deg"] is None
    assert row["peak_drive_torque_mNm"] is None
    assert {"screw_angle_rad","drive_torque_Nm","inserted"}<=set(row["missing_fields"])
    out=tmp_path/"batch"
    out.mkdir()
    analyze_batch(out,[entry])
    for name in ("batch_summary.json","batch_summary.csv",
                 "protocol_comparison.csv"):
        assert (out/name).exists()
    json.dumps(json.loads((out/"batch_summary.json").read_text()),
               allow_nan=False)


def test_penetration_summary_uses_strict_physics_checks_without_fake_step():
    evaluation = {
        "checks": {
            "no_mesh_penetration": {
                "pass": False,
                "max_penetration_mm": 999.0,
            }
        },
        "physics_checks": {
            "penetration": {
                "pass": True,
                "tolerance_mm": 0.5,
                "pairs": {
                    "allen_key->screw": {
                        "pass": True,
                        "max_depth_mm": 0.12,
                        "at_t": 3.5,
                    },
                    "screw->allen_key": {
                        "pass": True,
                        "max_depth_mm": 0.21,
                        "at_t": 4.0,
                    },
                },
            }
        },
    }
    result = _penetration_summary(evaluation)
    assert result == {
        "pass_": True,
        "max_mm": 0.21,
        "time_s": 4.0,
        "physics_step": None,
    }


def test_penetration_summary_preserves_missing_pair_metrics_as_null():
    result = _penetration_summary({
        "physics_checks": {"penetration": {"pass": False, "pairs": {}}}
    })
    assert result["pass_"] is False
    assert result["max_mm"] is None
    assert result["time_s"] is None
    assert result["physics_step"] is None
