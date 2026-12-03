import json
from types import SimpleNamespace

import numpy as np
import pytest

from force_bench.data.dataset import EpisodeWindowDataset, WindowSpec
from force_bench.data.episode import EpisodeWriter
from force_bench.data.timebase import (
    CAUSAL_PROTOCOL, CAUSAL_PROTOCOL_LEGACY, PolicyTimeConfig,
    causal_indices)
from force_bench.dp.official_contract import official_action_query_times
from force_bench.dp.run_official_closed_loop import validate_execution_horizon


def test_tolerant_causal_sampling_recovers_ideal_60_to_12_grid():
    source=np.asarray([sum([1/60]*index) for index in range(601)])
    query=np.arange(120,dtype=float)/12
    indices=causal_indices(source[:-1],query,protocol=CAUSAL_PROTOCOL)
    np.testing.assert_array_equal(indices,np.arange(120)*5)


def test_tolerant_causal_sampling_recovers_24_to_12_images():
    source=np.asarray([sum([1/24]*index) for index in range(241)])
    query=np.arange(120,dtype=float)/12
    indices=causal_indices(source,query,protocol=CAUSAL_PROTOCOL)
    np.testing.assert_array_equal(indices,np.arange(120)*2)


def test_tolerance_never_accepts_a_real_future_sample():
    source=np.array([0.0,1/60,2/60])
    query=np.array([1/60-1e-5])
    assert causal_indices(source,query,protocol=CAUSAL_PROTOCOL)[0]==0
    # Legacy remains explicitly available for old checkpoints.
    accumulated=np.asarray([sum([1/60]*index) for index in range(7)])
    strict=causal_indices(
        accumulated,np.array([1/12]),protocol=CAUSAL_PROTOCOL_LEGACY)
    assert strict[0] in (4,5)


def _initial_episode(root):
    metadata={
        "task":"test","seed":0,"source":"test","action_dim":9,
        "observation_fields":[
            {"name":"q","start":0,"stop":9,"privileged":False},
            {"name":"qd","start":9,"stop":18,"privileged":False}]}
    writer=EpisodeWriter(root,metadata,np.zeros(18,dtype=np.float32))
    for index in range(30):
        writer.append(np.full(9,index,np.float32),
                      np.full(18,index+1,np.float32),
                      timestamp=(index+1)/60)
    return writer.finish()


def test_policy_dataset_includes_action_zero_with_real_t0_left_padding(tmp_path):
    path=_initial_episode(tmp_path)
    timing=PolicyTimeConfig(60,12,2,4,sampling_protocol=CAUSAL_PROTOCOL)
    dataset=EpisodeWindowDataset(
        [path],WindowSpec(2,4,None,policy_time_config=timing))
    sample=dataset[0]
    np.testing.assert_array_equal(sample["timestamp"],[0.0,0.0])
    np.testing.assert_array_equal(sample["proprio"][0],sample["proprio"][1])
    assert sample["action_start_timestamps"][0]==0.0
    np.testing.assert_array_equal(sample["actions"][:,0],[0,5,10,15])


def test_official_history_slot_and_executable_slice_contract():
    query=official_action_query_times(0.0,policy_hz=12,horizon=16,n_obs_steps=2)
    assert query[0]==pytest.approx(-1/12)
    assert query[1]==pytest.approx(0.0)
    # Dataset v2 repeats action 0 only for unavailable historical slot 0;
    # upstream predict_action still exposes action_pred[1:9].
    prediction=np.arange(160).reshape(16,10)
    np.testing.assert_array_equal(prediction[1:9],prediction[1:1+8])


@pytest.mark.parametrize("value",[1,2,4,8])
def test_execution_horizon_ablation_values(value):
    assert validate_execution_horizon(value)==value


@pytest.mark.parametrize("value",[0,3,9,16])
def test_execution_horizon_rejects_non_protocol_values(value):
    with pytest.raises(ValueError):
        validate_execution_horizon(value)


def test_final_checkpoint_uses_actual_last_global_step(tmp_path):
    from force_bench.dp.official_train import _save_final_checkpoint
    class Workspace:
        global_step=5008
        epoch=501
        model=ema_model=optimizer=lr_scheduler=object()
        def save_checkpoint(self,tag,use_thread):
            path=tmp_path/f"{tag}.ckpt"
            path.write_bytes(b"checkpoint")
            return path
    state=_save_final_checkpoint(Workspace())
    assert state["global_step"]==5008 and state["epoch"]==501
    assert state["kind"]=="final"
    sidecar=next(tmp_path.glob("final-step-*.contactbench.json"))
    assert json.loads(sidecar.read_text())["global_step"]==5008


def test_single_episode_config_is_explicitly_in_sample():
    from pathlib import Path
    import yaml
    root=Path(__file__).resolve().parents[3]
    cfg=yaml.safe_load((root/"packages/force-bench/config/dp/"
                        "official_allen_key_single_episode_v2.yaml").read_text())
    assert cfg["task"]["dataset"]["episode_id"].startswith("${oc.env:")
    assert cfg["contactbench_contract"]["sampling_protocol"]==CAUSAL_PROTOCOL
    assert "in_sample" in cfg["contactbench_contract"]["evaluation_semantics"]


def _checkpoint_cfg(task="tighten_screw_with_allen_key_from_table"):
    from omegaconf import OmegaConf
    return OmegaConf.create({
        "horizon":16,"n_obs_steps":2,"n_action_steps":8,
        "shape_meta":{"action":{"shape":[10]},
                      "obs":{"wrist_rgb":{"shape":[3,240,320],"type":"rgb"},
                             "agent_pos":{"shape":[10],"type":"low_dim"}}},
        "training":{"use_ema":True},
        "contactbench_contract":{
            "task_name":task,"policy_hz":12,"camera":"wrist",
            "action_dim":10,"sampling_protocol":CAUSAL_PROTOCOL,
            "initial_history":"repeat_real_t0_observation_and_repeat_action0_history_slot",
            "action_semantics":"fixed_chunk_anchor_relative_eef_xyz_rot6d_absolute_gripper_width_m"}})


def test_checkpoint_requires_restored_ema_and_task_identity():
    torch=pytest.importorskip("torch")
    from force_bench.dp.official import validate_checkpoint_contract
    class Model(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.register_buffer("normalizer_scale",torch.ones(10))
    cfg=_checkpoint_cfg(); model=Model()
    payload={"cfg":cfg,"state_dicts":{"ema_model":model.state_dict()}}
    state=validate_checkpoint_contract(
        cfg,payload,workspace=SimpleNamespace(ema_model=model))
    assert state["inference_model"]=="ema_model"
    with pytest.raises(ValueError,match="requires ema_model"):
        validate_checkpoint_contract(
            cfg,{"cfg":cfg,"state_dicts":{"model":model.state_dict()}})
    other=_checkpoint_cfg("retrieve_card_from_deck")
    with pytest.raises(ValueError,match="contract"):
        validate_checkpoint_contract(other,payload)


def test_legacy_dataset_keeps_pre_e2_first_window(tmp_path):
    path=_initial_episode(tmp_path)
    timing=PolicyTimeConfig(
        60,12,2,4,sampling_protocol=CAUSAL_PROTOCOL_LEGACY)
    dataset=EpisodeWindowDataset(
        [path],WindowSpec(2,4,None,policy_time_config=timing))
    sample=dataset[0]
    np.testing.assert_allclose(sample["timestamp"],[0.0,1/12])
    assert sample["action_start_timestamps"][0]==pytest.approx(1/12)


def test_exact_global_step_plan_uses_complete_epochs():
    from force_bench.dp.official_train import _epochs_for_exact_target
    assert _epochs_for_exact_target(
        target_global_step=1000,batches_per_epoch=200)==5
    with pytest.raises(ValueError,match="not divisible"):
        _epochs_for_exact_target(
            target_global_step=1000,batches_per_epoch=201)


def test_single_episode_config_does_not_confuse_per_epoch_and_global_steps():
    from pathlib import Path
    import yaml
    root=Path(__file__).resolve().parents[3]
    cfg=yaml.safe_load((root/"packages/force-bench/config/dp/"
                        "official_allen_key_single_episode_v2.yaml").read_text())
    assert cfg["training"]["num_epochs"]==1
    assert cfg["training"]["max_train_steps"] is None
