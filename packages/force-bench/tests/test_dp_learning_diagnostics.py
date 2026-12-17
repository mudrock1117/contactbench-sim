"""Regression coverage for the E2-B6 official DP learning diagnostic."""
from pathlib import Path
from types import SimpleNamespace

import json
import numpy as np
import pytest
import torch

from force_bench.dp.diagnose_official_learning import (
    _capture_forward_in, _crop_audit, _dataset_index, _episode_identity,
    _json_value, _normalizer_difference, _normalizer_report,
    _policy_prediction, _run_stage)
from force_bench.dp.official_contract import (
    ABSOLUTE_ACTION_REPRESENTATION,
    ABSOLUTE_OBSERVATION_REPRESENTATION,
    RELATIVE_OBSERVATION_REPRESENTATION)


def _identity_actions(batch=1, horizon=16, offset=0.0):
    value=torch.zeros((batch,horizon,10),dtype=torch.float32)
    value[...,0]=offset
    value[...,3]=1.0
    value[...,7]=1.0
    value[...,9]=0.04
    return value


class _CropPolicy(torch.nn.Module):
    def __init__(self, offset=0.0, use_standard_forward=False):
        super().__init__()
        from diffusion_policy.model.vision.crop_randomizer import CropRandomizer
        self.crop=CropRandomizer(
            input_shape=(3,240,320),crop_height=76,crop_width=76)
        self.register_parameter(
            "weight",torch.nn.Parameter(torch.tensor(float(offset))))
        self.normalizer=None
        self.use_standard_forward=bool(use_standard_forward)
        self.register_buffer("diagnostic_running",torch.zeros(1))

    def predict_action(self, observation):
        image=observation["wrist_rgb"]
        if self.training:
            self.diagnostic_running.add_(1)
        crop_input=image.flatten(0,1)
        if self.use_standard_forward:
            self.crop(crop_input)
        else:
            # Robomimic ObservationEncoder calls forward_in directly.
            self.crop.forward_in(crop_input)
        full=_identity_actions(
            batch=image.shape[0],offset=float(self.weight.detach()))
        return {"action_pred":full,"action":full[:,1:9]}


def test_policy_prediction_validates_full_prediction_and_executable_slice():
    observation={
        "wrist_rgb":torch.zeros((1,2,3,240,320)),
        "agent_pos":torch.zeros((1,2,10))}
    result=_policy_prediction(
        _CropPolicy(),observation,7,n_obs_steps=2,n_action_steps=8)
    assert result["action_pred"].shape==(16,10)
    assert result["action"].shape==(8,10)
    assert result["slice_max_abs"]==0.0


@pytest.mark.parametrize("use_standard_forward",(False,True))
def test_crop_audit_captures_real_path_once_and_restores_state(
        tmp_path,use_standard_forward):
    policy=_CropPolicy(use_standard_forward=use_standard_forward).eval()
    observation={
        "wrist_rgb":torch.zeros((1,2,3,240,320)),
        "agent_pos":torch.zeros((1,2,10))}
    original_bound=policy.crop.forward_in
    original_running=policy.diagnostic_running.clone()
    rows=_crop_audit(
        policy,observation,[0,1],tmp_path,
        n_obs_steps=2,n_action_steps=8)
    assert len(rows)==1
    row=rows[0]
    assert row["call_method"]=="forward_in"
    assert row["crop_shape"]==[76,76]
    assert row["eval"]["output"]["spatial_shape"]==[76,76]
    assert row["eval"]["call_count"]==1
    assert len(row["train"])==2
    assert all(item["call_count"]==1 for item in row["train"])
    assert all(item["crop_indices"] for item in row["train"])
    assert "forward_in" not in policy.crop.__dict__
    assert policy.crop.forward_in.__func__ is original_bound.__func__
    assert policy.training is False
    torch.testing.assert_close(
        policy.diagnostic_running,original_running)
    assert Path(row["artifact"]).is_file()


def test_forward_in_capture_restores_after_success_and_exception():
    policy=_CropPolicy().eval()
    crop=policy.crop
    value=torch.arange(
        2*3*240*320,dtype=torch.float32).reshape(2,3,240,320)
    expected=crop.forward_in(value)
    _,call,indices=_capture_forward_in(
        crop,lambda:crop.forward_in(value))
    torch.testing.assert_close(call["output"],expected)
    assert indices==[]
    assert "forward_in" not in crop.__dict__

    with pytest.raises(RuntimeError,match="intentional"):
        _capture_forward_in(
            crop,lambda:(_ for _ in ()).throw(
                RuntimeError("intentional")))
    assert "forward_in" not in crop.__dict__


def test_forward_in_capture_rejects_unexecuted_crop():
    crop=_CropPolicy().crop
    with pytest.raises(RuntimeError,match="executed 0 times"):
        _capture_forward_in(crop,lambda:None)
    assert "forward_in" not in crop.__dict__


def test_dataset_index_and_episode_identity_are_explicit():
    episode=SimpleNamespace(
        path=Path("/data/seed26/episode"),
        metadata={"episode_id":"seed26","task":"allen","seed":26})
    dataset=SimpleNamespace(
        base=SimpleNamespace(samples=[(0,0),(0,1),(1,0)]),
        dataset_identity="dataset-sha")
    assert _dataset_index(dataset,0,1)==1
    with pytest.raises(ValueError,match="matched 0"):
        _dataset_index(dataset,0,9)
    identity=_episode_identity(
        dataset,{"episode":episode},episode_index=0)
    assert identity=={
        "episode_id":"seed26",
        "episode_path":"/data/seed26/episode",
        "episode_index":0,
        "dataset_identity":"dataset-sha",
        "task":"allen","seed":26}
    episode.metadata["episode_id"]=None
    with pytest.raises(ValueError,match="episode_id"):
        _episode_identity(dataset,{"episode":episode},0)


def test_normalizer_report_device_round_trip_and_state_difference():
    from diffusion_policy.model.common.normalizer import LinearNormalizer
    data={
        "action":np.stack([
            np.linspace(-1,1,10),np.linspace(-0.5,1.5,10)]).astype(np.float32),
        "agent_pos":np.stack([
            np.linspace(0,1,10),np.linspace(1,2,10)]).astype(np.float32)}
    first=LinearNormalizer()
    first.fit(data,last_n_dims=1)
    second=LinearNormalizer()
    second.fit(data,last_n_dims=1)
    sample=torch.from_numpy(data["action"])
    report=_normalizer_report(first,sample,"action")
    assert report["round_trip_max_abs"]<1e-5
    assert len(report["scale"])==10
    assert set(report["input_stats"])=={"min","max","mean","std"}
    assert max(_normalizer_difference(first,second).values())==0.0


def test_json_report_rejects_nonfinite_and_serializes_numpy_torch_path(tmp_path):
    value=_json_value({
        "array":np.array([1.0,2.0]),
        "tensor":torch.tensor([3.0]),
        "path":tmp_path})
    json.dumps(value,allow_nan=False)
    assert value["path"]==str(tmp_path)
    with pytest.raises(ValueError,match="non-finite"):
        _json_value({"bad":np.array([np.nan])})




def test_failed_stage_preserves_completed_diagnostic_reports(tmp_path):
    assert _run_stage(tmp_path,"00_complete",lambda:{"value":1})=={"value":1}
    with pytest.raises(RuntimeError,match="later failure"):
        _run_stage(
            tmp_path,"01_failed",
            lambda:(_ for _ in ()).throw(RuntimeError("later failure")))
    complete=json.loads((tmp_path/"00_complete.json").read_text())
    failed=json.loads((tmp_path/"01_failed.json").read_text())
    assert complete["status"]=="complete"
    assert complete["result"]=={"value":1}
    assert failed["status"]=="failed"
    assert failed["error_type"]=="RuntimeError"

class _Episode:
    def __init__(self):
        self.path=Path("/synthetic/seed26")
        self.metadata={
            "episode_id":"seed26","task":"tighten","seed":26}
        count=61
        q=np.array([0.,0.,0.,1.])
        poses=np.tile(
            np.array([0.35,-0.02,0.18,*q],dtype=np.float64),
            (count,1))
        targets=poses.copy()
        targets[:,0]+=np.arange(count)*1e-4
        self.values={
            "timestamps":np.arange(count+1,dtype=np.float64)/60.0,
            "action_anchor_tcp_pose_world_xyzw":poses,
            "action_tcp_target_world_xyzw":targets,
            "action_anchor_gripper_width_m":np.full(count,0.04),
            "action_gripper_width_m":np.full(count,0.04)}

    def __getitem__(self,key):
        return self.values[key]


class _Base:
    def __init__(self,item):
        self.samples=[(0,0)]
        self.episodes=[item]

    @staticmethod
    def _causal_images(_camera,state_t):
        return {
            "frames":np.zeros((2,3,240,320),dtype=np.uint8),
            "timestamps":np.asarray(state_t),
            "valid":np.ones(2,dtype=bool)}


class _Dataset:
    def __init__(self,observation_representation):
        self.episode=_Episode()
        self.item={
            "episode":self.episode,
            "policy_ticks":np.arange(12,dtype=np.float64)/12.0,
            "cameras":{"wrist":object()}}
        self.base=_Base(self.item)
        self.dataset_identity="synthetic-dataset"
        self.camera="wrist"
        self.action_representation=ABSOLUTE_ACTION_REPRESENTATION
        self.observation_representation=observation_representation
        self.timing=SimpleNamespace(
            observation_horizon=2,
            sampling_protocol="causal_v2_tolerant")

    def __len__(self):
        return 1

    def __getitem__(self,index):
        assert index==0
        action=_identity_actions(batch=1)[0]
        agent=torch.zeros((2,10),dtype=torch.float32)
        agent[:,3]=1
        agent[:,7]=1
        agent[:,9]=0.04
        if self.observation_representation==ABSOLUTE_OBSERVATION_REPRESENTATION:
            agent[:,0:3]=torch.tensor([0.35,-0.02,0.18])
        return {
            "obs":{
                "wrist_rgb":torch.zeros((2,3,240,320)),
                "agent_pos":agent},
            "action":action}

    def get_normalizer(self):
        from diffusion_policy.model.common.normalizer import LinearNormalizer
        item=self[0]
        result=LinearNormalizer()
        result.fit({
            "action":item["action"].numpy(),
            "agent_pos":item["obs"]["agent_pos"].numpy()},
            last_n_dims=1)
        return result


@pytest.mark.parametrize(
    "observation_representation",
    (RELATIVE_OBSERVATION_REPRESENTATION,
     ABSOLUTE_OBSERVATION_REPRESENTATION))
def test_main_real_window_chain_and_report(
        monkeypatch,tmp_path,observation_representation):
    import force_bench.dp.diagnose_official_learning as module

    dataset=_Dataset(observation_representation)
    normalizer=dataset.get_normalizer()
    model=_CropPolicy(offset=0.0)
    ema=_CropPolicy(offset=0.01)
    model.normalizer=normalizer
    ema.normalizer=normalizer
    workspace=SimpleNamespace(
        model=model,ema_model=ema,
        cfg=SimpleNamespace(
            n_obs_steps=2,n_action_steps=8,
            task=SimpleNamespace(dataset={})),
        load_checkpoint=lambda **_kwargs:{})
    contract={
        "observation_representation":observation_representation}
    monkeypatch.setattr(
        module,"workspace_from_yaml",lambda _path:workspace)
    monkeypatch.setattr(
        module,"validate_checkpoint_contract",
        lambda *_args,**_kwargs:{
            "contract":contract,"inference_model":"ema"})
    monkeypatch.setattr(
        module,"instantiate_evaluation_dataset",
        lambda _cfg,_split:dataset)

    output=tmp_path/"diagnostic"
    result=module.main([
        "--config","synthetic.yaml",
        "--checkpoint","synthetic.ckpt",
        "--split","train",
        "--episode","seed26",
        "--ticks","0",
        "--seeds","0,1",
        "--device","cpu",
        "--output-dir",str(output)])
    assert result==0
    report=json.loads((output/"report.json").read_text())
    assert report["selected_episode"]["episode_id"]=="seed26"
    assert report["dataset_identity"]=="synthetic-dataset"
    assert report["observation_representation"]==observation_representation
    assert report["windows"][0]["policy_tick"]==0
    assert report["windows"][0]["dataset_index"]==0
    assert report["windows"][0]["model"]["prediction"]!=(
        report["windows"][0]["ema"]["prediction"])
    crop_artifact=np.load(report["crop_audit"][0]["artifact"])
    # main() must audit the actual inference policy (EMA), not workspace.model.
    np.testing.assert_allclose(
        crop_artifact["eval_action"][:,0],0.01,atol=1e-7)
    for name in (
            "00_identity.json","01_dataset_and_predictions.json",
            "02_normalizers.json","03_crop_audit.json"):
        stage=json.loads((output/name).read_text())
        assert stage["status"]=="complete"
