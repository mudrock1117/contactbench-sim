import json
from types import SimpleNamespace

import numpy as np
import pytest
import torch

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


def _official_episode(root, episode_id, seed):
    import hashlib
    import imageio.v3 as iio
    from pathlib import Path

    rgb_dir=Path(root)/f".{episode_id}-rgb"
    images=rgb_dir/"images"
    images.mkdir(parents=True)
    iio.imwrite(images/"000000.png",np.zeros((240,320,3),dtype=np.uint8))
    np.save(rgb_dir/"timestamps.npy",np.asarray([0.0],dtype=np.float64))
    np.save(rgb_dir/"poses.npy",
            np.asarray([[0,0,0,0,0,0,1]],dtype=np.float64))
    camera={
        "name":"wrist","mount":"wrist_link","color_space":"RGB",
        "dtype":"uint8","width":320,"height":240,"fov_deg":72.0}
    (rgb_dir/"camera.json").write_text(json.dumps(camera))
    hashed=[
        rgb_dir/"timestamps.npy",rgb_dir/"poses.npy",rgb_dir/"camera.json",
        images/"000000.png"]
    manifest={"files_sha256":{
        str(path.relative_to(rgb_dir)).replace("\\\\","/"):
        hashlib.sha256(path.read_bytes()).hexdigest() for path in hashed}}
    (rgb_dir/"manifest.json").write_text(json.dumps(manifest))

    metadata={
        "task":"tighten_screw_with_allen_key_from_table","seed":seed,
        "source":"test","action_dim":9,
        "observation_fields":[
            {"name":"q","start":0,"stop":9,"privileged":False},
            {"name":"qd","start":9,"stop":18,"privileged":False}],
        "rgb":{"camera_names":["wrist"]}}
    writer=EpisodeWriter(
        root,metadata,np.zeros(18,dtype=np.float32),episode_id=episode_id)
    pose=np.asarray([0,0,0,0,0,0,1],dtype=np.float32)
    for index in range(100):
        target=pose.copy()
        target[0]=index*1e-5
        writer.append(
            np.zeros(9,dtype=np.float32),
            np.full(18,index+1,dtype=np.float32),
            timestamp=(index+1)/60,
            extra={
                "action_anchor_tcp_pose_world_xyzw":pose,
                "action_tcp_target_world_xyzw":target,
                "action_anchor_gripper_width_m":np.float32(0.04),
                "action_gripper_width_m":np.float32(0.04),
                "action_target_velocity":np.zeros(9,dtype=np.float32),
                "action_feedforward":np.zeros(9,dtype=np.float32)})
    return writer.finish(
        outcome={"status":"success","success":True,"source":"test"},
        attachments={"rgb/wrist":rgb_dir})


def _official_manifest(path, train_episode, validation_episode, *,
                       other_train=None, test_episode=None):
    def entry(episode):
        metadata=json.loads((episode/"metadata.json").read_text())
        return {"path":episode.name,
                "episode_id":metadata["episode_id"],
                "seed":metadata["seed"]}
    train=[entry(train_episode)]
    if other_train is not None:
        train.append(entry(other_train))
    manifest={
        "version":1,"task":"tighten_screw_with_allen_key_from_table",
        "splits":{
            "train":train,
            "validation":[entry(validation_episode)],
            "test":[] if test_episode is None else [entry(test_episode)]}}
    path.write_text(json.dumps(manifest))
    return path


def test_real_e2_yaml_hydra_dataset_integration(tmp_path,monkeypatch):
    hydra=pytest.importorskip("hydra")
    torch=pytest.importorskip("torch")
    from omegaconf import OmegaConf
    from torch.utils.data import DataLoader

    train=_official_episode(tmp_path,"seed26",26)
    other_train=_official_episode(tmp_path,"seed27",27)
    validation=_official_episode(tmp_path,"seed34",34)
    test_episode=_official_episode(tmp_path,"seed35",35)
    manifest=_official_manifest(
        tmp_path/"split.json",train,validation,
        other_train=other_train,test_episode=test_episode)
    monkeypatch.setenv("TB_DP_DATA",str(tmp_path))
    monkeypatch.setenv("TB_DP_SPLIT_MANIFEST",str(manifest))
    monkeypatch.setenv("TB_DP_EPISODE_ID","seed26")
    root=__import__("pathlib").Path(__file__).resolve().parents[3]
    config_dir=root/"packages/force-bench/config/dp"

    cfg=OmegaConf.load(config_dir/"official_allen_key_single_episode_v2.yaml")
    OmegaConf.resolve(cfg)
    dataset=hydra.utils.instantiate(cfg.task.dataset)
    assert dataset.timing.sampling_protocol==CAUSAL_PROTOCOL
    assert dataset.episode_id_filter=="seed26"
    assert [path.name for path in dataset.episode_paths]==["seed26"]
    assert len(dataset)>0

    sample=dataset[0]
    assert tuple(sample["obs"]["wrist_rgb"].shape)==(2,3,240,320)
    assert tuple(sample["obs"]["agent_pos"].shape)==(2,10)
    assert tuple(sample["action"].shape)==(16,10)
    torch.testing.assert_close(
        sample["obs"]["wrist_rgb"][0],sample["obs"]["wrist_rgb"][1])
    torch.testing.assert_close(
        sample["obs"]["agent_pos"][0],sample["obs"]["agent_pos"][1])
    torch.testing.assert_close(sample["action"][0],sample["action"][1])
    batch=next(iter(DataLoader(dataset,batch_size=1,shuffle=False)))
    assert tuple(batch["action"].shape)==(1,16,10)
    normalizer=dataset.get_normalizer()
    assert all(
        key in normalizer.params_dict
        for key in ("action","agent_pos","wrist_rgb"))
    state=normalizer.state_dict()
    assert len(state)>0
    for name,value in state.items():
        if torch.is_tensor(value):
            assert torch.isfinite(value).all(),name
    raw={
        "action":sample["action"],
        "agent_pos":sample["obs"]["agent_pos"],
        "wrist_rgb":sample["obs"]["wrist_rgb"]}
    normalized=normalizer.normalize(raw)
    restored=normalizer.unnormalize(normalized)
    for name in raw:
        assert torch.isfinite(normalized[name]).all(),name
        assert torch.isfinite(restored[name]).all(),name
        torch.testing.assert_close(restored[name],raw[name])

    val_dataset=dataset.get_validation_dataset()
    assert val_dataset.episode_id_filter is None
    assert val_dataset.timing.sampling_protocol==CAUSAL_PROTOCOL
    assert [path.name for path in val_dataset.episode_paths]==["seed34"]
    with pytest.raises(ValueError,match="train split"):
        val_dataset.get_normalizer()

    full_cfg=OmegaConf.load(config_dir/"official_allen_key_d3_v2.yaml")
    OmegaConf.resolve(full_cfg)
    full_dataset=hydra.utils.instantiate(full_cfg.task.dataset)
    assert {path.name for path in full_dataset.episode_paths}=={
        "seed26","seed27"}

    from force_bench.dp.evaluate_official_trajectory import _select_episode
    from force_bench.dp.official_dataset import (
        ContactBenchOfficialDPDataset,instantiate_evaluation_dataset)
    config_before=OmegaConf.to_container(
        cfg.task.dataset,resolve=True)
    train_eval=instantiate_evaluation_dataset(cfg.task.dataset,"train")
    assert [path.name for path in train_eval.episode_paths]==["seed26"]
    _,train_item=_select_episode(train_eval,"seed26")
    assert train_item["episode"].metadata["episode_id"]=="seed26"
    with pytest.raises(ValueError,match="matched 0 episodes"):
        _select_episode(train_eval,"seed27")

    validation_eval=instantiate_evaluation_dataset(
        cfg.task.dataset,"validation")
    _,validation_item=_select_episode(validation_eval,"seed34")
    assert validation_item["episode"].metadata["episode_id"]=="seed34"
    assert validation_eval.episode_id_filter is None
    test_eval=instantiate_evaluation_dataset(cfg.task.dataset,"test")
    _,test_item=_select_episode(test_eval,"seed35")
    assert test_item["episode"].metadata["episode_id"]=="seed35"
    assert test_eval.episode_id_filter is None
    assert train_eval.dataset_identity!=validation_eval.dataset_identity
    assert validation_eval.dataset_identity!=test_eval.dataset_identity
    with pytest.raises(ValueError,match="matched 0 episodes"):
        _select_episode(validation_eval,"missing")
    assert OmegaConf.to_container(
        cfg.task.dataset,resolve=True)==config_before

    legacy=ContactBenchOfficialDPDataset(
        tmp_path,success_only=True,split="train")
    assert legacy.timing.sampling_protocol==CAUSAL_PROTOCOL_LEGACY
    legacy_cfg=OmegaConf.load(config_dir/"official_smoke.yaml")
    OmegaConf.resolve(legacy_cfg)
    legacy_from_yaml=hydra.utils.instantiate(legacy_cfg.task.dataset)
    assert legacy_from_yaml.timing.sampling_protocol==CAUSAL_PROTOCOL_LEGACY
    legacy_eval=instantiate_evaluation_dataset(
        legacy_cfg.task.dataset,"train")
    assert legacy_eval.timing.sampling_protocol==CAUSAL_PROTOCOL_LEGACY
    from hydra.errors import InstantiationException
    with pytest.raises(
            InstantiationException,match="matched 0 episodes") as exc_info:
        hydra.utils.instantiate(cfg.task.dataset,episode_id="missing")
    assert isinstance(exc_info.value.__cause__,ValueError)
    assert "matched 0 episodes" in str(exc_info.value.__cause__)


def test_b6_absolute_observation_encoding_preserves_world_pose_history():
    from force_bench.dp.official_contract import (
        ABSOLUTE_OBSERVATION_REPRESENTATION,
        RELATIVE_OBSERVATION_REPRESENTATION,
        encode_eef_observation_history)
    first=np.eye(4); first[:3,3]=[0.1,-0.2,0.3]
    second=np.eye(4)
    second[:3,:3]=np.array([[0.,-1.,0.],[1.,0.,0.],[0.,0.,1.]])
    second[:3,3]=[0.4,0.5,0.6]
    widths=np.array([0.03,0.04])
    encoded=encode_eef_observation_history(
        ABSOLUTE_OBSERVATION_REPRESENTATION,[first,second],widths,second)
    assert encoded.shape==(2,10)
    np.testing.assert_allclose(encoded[:,0:3],[[0.1,-0.2,0.3],[0.4,0.5,0.6]])
    np.testing.assert_allclose(encoded[:,3:9],[
        [1,0,0,0,1,0],[0,1,0,-1,0,0]],atol=1e-7)
    np.testing.assert_allclose(encoded[:,-1],widths)
    relative=encode_eef_observation_history(
        RELATIVE_OBSERVATION_REPRESENTATION,[first,second],widths,second)
    np.testing.assert_allclose(relative[-1,0:3],0,atol=1e-7)
    np.testing.assert_allclose(relative[-1,3:9],[1,0,0,0,1,0],atol=1e-7)


def test_b6_observation_contract_defaults_legacy_and_rejects_semantic_mismatch():
    from force_bench.dp.official_contract import (
        ABSOLUTE_OBSERVATION_REPRESENTATION,
        RELATIVE_OBSERVATION_REPRESENTATION,
        observation_representation_from_contract)
    assert observation_representation_from_contract({})==RELATIVE_OBSERVATION_REPRESENTATION
    assert observation_representation_from_contract({
        "observation_representation":ABSOLUTE_OBSERVATION_REPRESENTATION
    })==ABSOLUTE_OBSERVATION_REPRESENTATION
    with pytest.raises(ValueError,match="unsupported observation representation"):
        observation_representation_from_contract({
            "observation_representation":"same_shape_but_wrong_semantics"})


def test_b6_dataset_evaluator_and_online_use_shared_observation_encoder():
    import inspect
    from force_bench.dp import (
        evaluate_official_trajectory, official_dataset, run_official_closed_loop)
    for module in (
            official_dataset,evaluate_official_trajectory,run_official_closed_loop):
        assert "encode_eef_observation_history" in inspect.getsource(module)
    signature=inspect.signature(
        official_dataset.ContactBenchOfficialDPDataset.__init__)
    assert signature.parameters["observation_representation"].default.endswith(
        "relative_eef_history_xyz_rot6d_absolute_gripper_width_m")


def test_b6_absolute_state_config_changes_only_observation_protocol():
    from pathlib import Path
    from omegaconf import OmegaConf
    config_dir=Path(__file__).parents[1]/"config"/"dp"
    old=OmegaConf.load(
        config_dir/"official_allen_key_single_episode_absolute_v2.yaml")
    new=OmegaConf.load(
        config_dir/"official_allen_key_single_episode_absolute_state_v2.yaml")
    old_dict=OmegaConf.to_container(old,resolve=False)
    new_dict=OmegaConf.to_container(new,resolve=False)
    assert old_dict["task"]["dataset"]["action_representation"]==new_dict["task"]["dataset"]["action_representation"]
    assert old_dict["contactbench_contract"]["action_representation"]==new_dict["contactbench_contract"]["action_representation"]
    assert old_dict["task"]["dataset"]["observation_representation"]!=new_dict["task"]["dataset"]["observation_representation"]
    assert new_dict["task"]["dataset"]["observation_representation"]==new_dict["contactbench_contract"]["observation_representation"]
    for key in ("horizon","n_obs_steps","n_action_steps","shape_meta","policy",
                "optimizer","dataloader","val_dataloader","training"):
        assert old_dict[key]==new_dict[key]
    assert old_dict["dataloader"]["batch_size"]==new_dict["dataloader"]["batch_size"]==4
    for key in ("data_path","policy_hz","observation_horizon","horizon",
                "camera","sampling_protocol","action_representation",
                "split_manifest","episode_id","success_only","seed","val_ratio"):
        assert old_dict["task"]["dataset"][key]==new_dict["task"]["dataset"][key]
    assert old_dict["multi_run"]["run_dir"]!=new_dict["multi_run"]["run_dir"]

    # After normalizing the explicitly allowed experiment identity, output
    # directory, logging tag and observation protocol differences, the complete
    # configurations must remain identical.
    normalized_new=dict(new_dict)
    normalized_new["name"]=old_dict["name"]
    normalized_new["exp_name"]=old_dict["exp_name"]
    normalized_new["logging"]=old_dict["logging"]
    normalized_new["multi_run"]=old_dict["multi_run"]
    normalized_new["task"]=dict(new_dict["task"])
    normalized_new["task"]["dataset"]=dict(new_dict["task"]["dataset"])
    normalized_new["task"]["dataset"]["observation_representation"]=(
        old_dict["task"]["dataset"]["observation_representation"])
    normalized_new["contactbench_contract"]=dict(
        new_dict["contactbench_contract"])
    normalized_new["contactbench_contract"]["observation_representation"]=(
        old_dict["contactbench_contract"]["observation_representation"])
    assert normalized_new==old_dict


def test_b7_wide_crop_preset_isolated_from_b6_protocol(monkeypatch):
    from copy import deepcopy
    from pathlib import Path

    from omegaconf import OmegaConf
    from force_bench.dp.official import _checkpoint_contract

    monkeypatch.setenv("TB_DP_EPISODE_ID","fixture_single_episode")
    config_dir=Path(__file__).parents[1]/"config"/"dp"
    b6=OmegaConf.load(
        config_dir/"official_allen_key_single_episode_absolute_state_v2.yaml")
    b7=OmegaConf.load(
        config_dir/"official_allen_key_single_episode_wide_crop_v2.yaml")
    b6_dict=OmegaConf.to_container(b6,resolve=False)
    b7_dict=OmegaConf.to_container(b7,resolve=False)

    assert b6_dict["policy"]["crop_shape"]==[76,76]
    assert b7_dict["policy"]["crop_shape"]==[216,288]
    assert b6_dict["shape_meta"]==b7_dict["shape_meta"]
    assert b7_dict["shape_meta"]["obs"]["wrist_rgb"]["shape"]==[3,240,320]
    assert b7_dict["shape_meta"]["obs"]["agent_pos"]["shape"]==[10]
    assert b7_dict["shape_meta"]["action"]["shape"]==[10]
    assert b7_dict["horizon"]==16
    assert b7_dict["n_obs_steps"]==2
    assert b7_dict["n_action_steps"]==8
    assert b7_dict["dataloader"]["batch_size"]==4
    assert b7_dict["optimizer"]["lr"]==pytest.approx(1e-4)
    assert b7_dict["policy"]["noise_scheduler"]["num_train_timesteps"]==100
    assert b7_dict["policy"]["num_inference_steps"]==100
    assert b7_dict["policy"]["eval_fixed_crop"] is True
    assert b7_dict["policy"]["obs_encoder_group_norm"] is True
    assert b6_dict["ema"]==b7_dict["ema"]
    assert b6_dict["optimizer"]==b7_dict["optimizer"]
    assert b6_dict["training"]==b7_dict["training"]
    assert b6_dict["task"]==b7_dict["task"]
    assert b6_dict["contactbench_contract"]["action_representation"]==(
        b7_dict["contactbench_contract"]["action_representation"])
    assert b6_dict["contactbench_contract"]["observation_representation"]==(
        b7_dict["contactbench_contract"]["observation_representation"])
    assert b6_dict["contactbench_contract"]["sampling_protocol"]==(
        b7_dict["contactbench_contract"]["sampling_protocol"])
    assert b7_dict["contactbench_contract"]["visual_crop_shape"]==[216,288]
    assert b6_dict["multi_run"]["run_dir"]!=b7_dict["multi_run"]["run_dir"]

    # Normalize only the explicitly permitted experiment identity, crop and
    # checkpoint-contract discriminator differences.
    normalized=deepcopy(b7_dict)
    normalized["name"]=b6_dict["name"]
    normalized["exp_name"]=b6_dict["exp_name"]
    normalized["logging"]=deepcopy(b6_dict["logging"])
    normalized["multi_run"]=deepcopy(b6_dict["multi_run"])
    normalized["policy"]["crop_shape"]=b6_dict["policy"]["crop_shape"]
    normalized["contactbench_contract"].pop("visual_crop_shape")
    assert normalized==b6_dict

    b6_contract,_=_checkpoint_contract(b6)
    b7_contract,_=_checkpoint_contract(b7)
    assert b6_contract["train_episode_id"]=="fixture_single_episode"
    assert b7_contract["train_episode_id"]=="fixture_single_episode"
    assert b6_contract!=b7_contract
    assert b7_contract["visual_crop_shape"]==[216,288]


def test_multi_episode_wide_crop_config_only_changes_scope_and_budget(
        monkeypatch):
    from copy import deepcopy
    from pathlib import Path

    from omegaconf import OmegaConf
    from force_bench.dp.official import _checkpoint_contract

    monkeypatch.setenv("TB_DP_EPISODE_ID","fixture_single_episode")
    config_dir=Path(__file__).parents[1]/"config"/"dp"
    single=OmegaConf.load(
        config_dir/"official_allen_key_single_episode_wide_crop_v2.yaml")
    multi=OmegaConf.load(
        config_dir/"official_allen_key_multi_episode_wide_crop_v2.yaml")
    one=OmegaConf.to_container(single,resolve=False)
    many=OmegaConf.to_container(multi,resolve=False)

    assert one["task"]["dataset"]["episode_id"]=="${oc.env:TB_DP_EPISODE_ID}"
    assert many["task"]["dataset"]["episode_id"] is None
    assert one["training"]["num_epochs"]==1
    assert many["training"]["num_epochs"]==24
    assert many["training"]["resume"] is False
    assert one["policy"]==many["policy"]
    assert one["shape_meta"]==many["shape_meta"]
    assert one["dataloader"]==many["dataloader"]
    assert one["optimizer"]==many["optimizer"]
    assert one["ema"]==many["ema"]
    assert many["policy"]["crop_shape"]==[216,288]
    assert many["dataloader"]["batch_size"]==4
    assert many["optimizer"]["lr"]==pytest.approx(1e-4)
    assert many["task"]["dataset"]["sampling_protocol"]==CAUSAL_PROTOCOL
    assert many["contactbench_contract"]["training_scope"]==(
        "manifest_train_split_all_episodes")
    assert many["contactbench_contract"]["expected_train_episode_count"]==8
    assert many["contactbench_contract"]["expected_validation_episode_count"]==1

    normalized=deepcopy(many)
    normalized["name"]=one["name"]
    normalized["exp_name"]=one["exp_name"]
    normalized["logging"]=deepcopy(one["logging"])
    normalized["multi_run"]=deepcopy(one["multi_run"])
    normalized["training"]["num_epochs"]=one["training"]["num_epochs"]
    normalized["task"]["dataset"]["episode_id"]=(
        one["task"]["dataset"]["episode_id"])
    normalized["contactbench_contract"]["train_episode_id"]=(
        one["contactbench_contract"]["train_episode_id"])
    for key in (
            "training_scope","expected_train_episode_count",
            "expected_validation_episode_count"):
        normalized["contactbench_contract"].pop(key)
    normalized["contactbench_contract"]["evaluation_semantics"]=(
        one["contactbench_contract"]["evaluation_semantics"])
    assert normalized==one

    single_contract,_=_checkpoint_contract(single)
    multi_contract_with_env,_=_checkpoint_contract(multi)
    assert single_contract["train_episode_id"]=="fixture_single_episode"
    assert multi_contract_with_env["train_episode_id"] is None
    monkeypatch.delenv("TB_DP_EPISODE_ID")
    multi_contract_without_env,_=_checkpoint_contract(multi)
    assert multi_contract_without_env==multi_contract_with_env
    assert single_contract!=multi_contract_with_env
    assert multi_contract_with_env["training_scope"]==(
        "manifest_train_split_all_episodes")


def test_multi_episode_preset_uses_manifest_train_split_despite_stale_filter(
        tmp_path,monkeypatch):
    hydra=pytest.importorskip("hydra")
    from omegaconf import OmegaConf
    from force_bench.dp.audit_official_dataset import (
        _summary,_training_budget)

    train=[
        _official_episode(tmp_path,f"seed{seed}",seed)
        for seed in range(26,34)]
    validation=_official_episode(tmp_path,"seed34",34)
    test_episode=_official_episode(tmp_path,"seed35",35)

    def entry(path):
        metadata=json.loads((path/"metadata.json").read_text())
        return {
            "path":path.name,
            "episode_id":metadata["episode_id"],
            "seed":metadata["seed"]}
    manifest=tmp_path/"multi_split.json"
    manifest.write_text(json.dumps({
        "version":1,
        "task":"tighten_screw_with_allen_key_from_table",
        "splits":{
            "train":[entry(path) for path in train],
            "validation":[entry(validation)],
            "test":[entry(test_episode)]}}))
    monkeypatch.setenv("TB_DP_DATA",str(tmp_path))
    monkeypatch.setenv("TB_DP_SPLIT_MANIFEST",str(manifest))
    monkeypatch.setenv("TB_DP_EPISODE_ID","stale_single_episode_filter")

    config_dir=__import__("pathlib").Path(__file__).parents[1]/"config"/"dp"
    cfg=OmegaConf.load(
        config_dir/"official_allen_key_multi_episode_wide_crop_v2.yaml")
    OmegaConf.resolve(cfg)
    train_dataset=hydra.utils.instantiate(cfg.task.dataset,split="train")
    validation_dataset=hydra.utils.instantiate(
        cfg.task.dataset,split="validation")
    test_dataset=hydra.utils.instantiate(cfg.task.dataset,split="test")

    assert train_dataset.episode_id_filter is None
    assert train_dataset.split=="train"
    assert validation_dataset.split=="validation"
    assert test_dataset.split=="test"
    assert [path.name for path in train_dataset.episode_paths]==[
        f"seed{seed}" for seed in range(26,34)]
    assert [path.name for path in validation_dataset.episode_paths]==["seed34"]
    assert [path.name for path in test_dataset.episode_paths]==["seed35"]
    assert len({
        *train_dataset.episode_paths,
        *validation_dataset.episode_paths,
        *test_dataset.episode_paths})==10

    summary=_summary(train_dataset)
    test_summary=_summary(test_dataset,include_numeric=False)
    assert test_summary["numeric_labels_inspected"] is False
    assert "action_min" not in test_summary
    assert summary["episode_count"]==8
    assert len(summary["windows_per_episode"])==8
    assert sum(
        row["window_count"]
        for row in summary["windows_per_episode"])==len(train_dataset)
    assert all(
        0<=episode_index<len(train_dataset.base.episodes)
        for episode_index,_anchor in train_dataset.base.samples)
    assert all(
        anchor+train_dataset.horizon<=len(
            train_dataset.base.episodes[episode_index]["policy_ticks"])
        for episode_index,anchor in train_dataset.base.samples)

    normalizer=train_dataset.get_normalizer()
    assert set(normalizer.params_dict)=={
        "action","agent_pos","wrist_rgb"}
    with pytest.raises(ValueError,match="train split"):
        validation_dataset.get_normalizer()
    with pytest.raises(ValueError,match="train split"):
        test_dataset.get_normalizer()

    budget=_training_budget(cfg,train_dataset)
    expected_batches=(
        len(train_dataset)+int(cfg.dataloader.batch_size)-1
    )//int(cfg.dataloader.batch_size)
    assert budget["dataloader_batches_per_epoch"]==expected_batches
    assert budget["optimizer_updates_per_complete_epoch"]==expected_batches
    assert budget["configured_complete_epochs"]==24
    assert budget["configured_target_global_step"]==expected_batches*24
    assert budget["target_global_step_24_complete_epochs"]==(
        expected_batches*24)



def test_c2_obs4_preset_only_changes_history_and_identity():
    from copy import deepcopy
    from pathlib import Path
    from omegaconf import OmegaConf
    from force_bench.dp.official import _checkpoint_contract

    root=Path(__file__).parents[1]/"config"/"dp"
    obs2=OmegaConf.to_container(OmegaConf.load(
        root/"official_allen_key_multi_episode_wide_crop_v2.yaml"),resolve=False)
    obs4=OmegaConf.to_container(OmegaConf.load(
        root/"official_allen_key_multi_episode_wide_crop_obs4_v2.yaml"),resolve=False)
    assert obs2["n_obs_steps"]==2
    assert obs4["n_obs_steps"]==4
    assert obs4["dataset_obs_steps"]==4
    assert obs4["task"]["dataset"]["observation_horizon"]==4
    assert obs4["horizon"]==16 and obs4["n_action_steps"]==8
    assert obs4["training"]["num_epochs"]==24
    assert obs4["training"]["gradient_accumulate_every"]==1
    assert obs4["training"]["resume"] is False
    assert obs4["task"]["dataset"]["episode_id"] is None
    assert obs2["policy"]["crop_shape"]==obs4["policy"]["crop_shape"]==[216,288]
    assert obs2["shape_meta"]==obs4["shape_meta"]
    assert obs2["optimizer"]==obs4["optimizer"]
    assert obs2["ema"]==obs4["ema"]
    assert obs2["multi_run"]["run_dir"]!=obs4["multi_run"]["run_dir"]
    normalized=deepcopy(obs4)
    for key in ("name","exp_name","logging","multi_run"):
        normalized[key]=deepcopy(obs2[key])
    normalized["n_obs_steps"]=2
    normalized["dataset_obs_steps"]=2
    normalized["task"]["dataset"]["observation_horizon"]=2
    normalized["contactbench_contract"].pop("n_obs_steps")
    normalized["contactbench_contract"].pop("observation_history_span_s")
    assert normalized==obs2
    c2,_=_checkpoint_contract(OmegaConf.create(obs2))
    c4,_=_checkpoint_contract(OmegaConf.create(obs4))
    assert c2!=c4
    assert c4["n_obs_steps"]==4


def test_c2_obs4_dataset_history_padding_alignment_and_budget(
        tmp_path,monkeypatch):
    hydra=pytest.importorskip("hydra")
    from omegaconf import OmegaConf
    from force_bench.dp.audit_official_dataset import _summary,_training_budget
    from force_bench.dp.evaluate_official_trajectory import _window

    train=[_official_episode(tmp_path,f"seed{seed}",seed)
           for seed in range(26,34)]
    validation=_official_episode(tmp_path,"seed34",34)
    test_episode=_official_episode(tmp_path,"seed35",35)
    def entry(path):
        metadata=json.loads((path/"metadata.json").read_text())
        return {"path":path.name,"episode_id":metadata["episode_id"],
                "seed":metadata["seed"]}
    manifest=tmp_path/"obs4_split.json"
    manifest.write_text(json.dumps({
        "version":1,"task":"tighten_screw_with_allen_key_from_table",
        "splits":{"train":[entry(path) for path in train],
                  "validation":[entry(validation)],
                  "test":[entry(test_episode)]}}))
    monkeypatch.setenv("TB_DP_DATA",str(tmp_path))
    monkeypatch.setenv("TB_DP_SPLIT_MANIFEST",str(manifest))
    monkeypatch.setenv("TB_DP_EPISODE_ID","must_not_leak")

    config_dir=__import__("pathlib").Path(__file__).parents[1]/"config"/"dp"
    cfg=OmegaConf.load(
        config_dir/"official_allen_key_multi_episode_wide_crop_obs4_v2.yaml")
    OmegaConf.resolve(cfg)
    dataset=hydra.utils.instantiate(cfg.task.dataset,split="train")
    sample=dataset[0]
    assert set(sample)=={"obs","action"}
    assert tuple(sample["obs"]["wrist_rgb"].shape)==(4,3,240,320)
    assert tuple(sample["obs"]["agent_pos"].shape)==(4,10)
    assert tuple(sample["action"].shape)==(16,10)

    # Audit metadata deliberately stays out of official model inputs.
    def numeric_at(episode_index,anchor):
        index=dataset.base.samples.index((episode_index,anchor))
        return index,dataset._numeric_sample(index),dataset.base[index]
    index0,numeric0,rgb0=numeric_at(0,0)
    np.testing.assert_allclose(
        numeric0["timestamp"],np.zeros(4),atol=1e-12)
    np.testing.assert_array_equal(
        numeric0["state_source_indices"],[0,0,0,0])
    np.testing.assert_allclose(
        rgb0["timestamp"],numeric0["timestamp"],atol=1e-12)
    assert rgb0["rgb_valid"].all()
    assert np.all(
        rgb0["rgb_timestamp"]<=rgb0["timestamp"]+1e-12)
    torch.testing.assert_close(
        sample["obs"]["agent_pos"],
        sample["obs"]["agent_pos"][0].expand_as(
            sample["obs"]["agent_pos"]))

    _,numeric1,rgb1=numeric_at(0,1)
    _,numeric2,rgb2=numeric_at(0,2)
    np.testing.assert_allclose(
        numeric1["timestamp"],[0,0,0,1/12],atol=1e-12)
    np.testing.assert_allclose(
        numeric2["timestamp"],[0,0,1/12,2/12],atol=1e-12)
    np.testing.assert_array_equal(
        numeric1["state_source_indices"],[0,0,0,5])
    np.testing.assert_array_equal(
        numeric2["state_source_indices"],[0,0,5,10])
    np.testing.assert_allclose(
        rgb1["timestamp"],numeric1["timestamp"],atol=1e-12)
    np.testing.assert_allclose(
        rgb2["timestamp"],numeric2["timestamp"],atol=1e-12)
    assert rgb1["rgb_valid"].all() and rgb2["rgb_valid"].all()
    assert np.all(
        rgb1["rgb_timestamp"]<=rgb1["timestamp"]+1e-12)
    assert np.all(
        rgb2["rgb_timestamp"]<=rgb2["timestamp"]+1e-12)

    offset=int(cfg.n_obs_steps)-1
    assert offset==3
    assert numeric0["action_query_timestamp"][offset]==pytest.approx(
        float(numeric0["timestamp"][-1]))
    assert np.all(
        numeric0["action_query_timestamp"][:offset]
        <=float(numeric0["timestamp"][-1])+1e-12)
    assert numeric0["action_source_indices"][offset]==0

    item=dataset.base.episodes[0]
    later=_window(dataset,item,4,n_action_steps=8)
    _,numeric4,rgb4=numeric_at(0,4)
    np.testing.assert_allclose(
        numeric4["timestamp"],[1/12,2/12,3/12,4/12],atol=1e-12)
    np.testing.assert_array_equal(
        numeric4["state_source_indices"],[5,10,15,20])
    np.testing.assert_allclose(
        rgb4["timestamp"],numeric4["timestamp"],atol=1e-12)
    assert rgb4["rgb_valid"].all()
    assert np.all(
        rgb4["rgb_timestamp"]<=rgb4["timestamp"]+1e-12)
    np.testing.assert_allclose(
        np.diff(later["state_times"]),np.full(3,1.0/12.0),atol=1e-12)
    assert np.all(later["rgb_times"]<=later["state_times"]+1e-12)
    assert later["expert"].shape==(8,10)
    assert np.isclose(later["query"][0],later["state_times"][-1])
    np.testing.assert_array_equal(
        numeric4["action_source_indices"][3:11],
        later["source_indices"])
    np.testing.assert_allclose(
        numeric4["action"][3:11],later["expert"],atol=1e-7)
    assert all(
        anchor+dataset.horizon<=len(
            dataset.base.episodes[episode_index]["policy_ticks"])
        for episode_index,anchor in dataset.base.samples)

    summary=_summary(dataset)
    assert summary["observation_horizon"]==4
    assert summary["history_span_s"]==pytest.approx(0.25)
    assert summary["first_history_source_indices"]==[0,0,0,0]
    assert summary["executable_action_offset"]==3
    assert summary["decision_time_s"]==pytest.approx(
        summary["executable_action_time_s"])
    budget=_training_budget(cfg,dataset)
    assert budget["configured_target_global_step"]==(
        budget["dataloader_batches_per_epoch"]*24)
    assert dataset.get_validation_dataset().episode_id_filter is None


def test_c2_online_history_updates_each_policy_tick_and_rejects_mismatch():
    from types import SimpleNamespace
    from force_bench.dp.run_official_closed_loop import _validated_history
    from force_bench.policy.env import ClosedLoopPolicyEnv

    env=object.__new__(ClosedLoopPolicyEnv)
    env.config=SimpleNamespace(
        observation_horizon=4,action_type="eef_absolute_10d")
    first={"timestamp":np.float64(0.0)}
    env._history=[first]
    padded=env._with_history(first)["history"]
    assert [float(row["timestamp"]) for row in padded]==[0.0]*4
    env._history=[
        {"timestamp":np.float64(value)}
        for value in (0.0,1/12,2/12,3/12)]
    history=env._with_history(env._history[-1])["history"]
    validated=_validated_history(history,4,12)
    assert np.diff([row["timestamp"] for row in validated]).tolist()==pytest.approx(
        [1/12]*3)
    assert validated[-1]["timestamp"]-validated[0]["timestamp"]==pytest.approx(0.25)
    with pytest.raises(ValueError,match="expected 4"):
        _validated_history(validated[-2:],4,12)
    with pytest.raises(ValueError,match="causal"):
        _validated_history([
            {"timestamp":0.0},{"timestamp":1/12},
            {"timestamp":0.01},{"timestamp":2/12}],4,12)


def test_c2_official_action_slice_uses_obs4_current_decision_offset():
    from force_bench.dp.diagnostics import official_executable_slice
    prediction=np.arange(16*10,dtype=np.float32).reshape(1,16,10)
    executable=official_executable_slice(
        prediction,n_obs_steps=4,n_action_steps=8)
    np.testing.assert_array_equal(executable,prediction[:,3:11])
