"""Read-only learning diagnostics for pinned official Diffusion Policy checkpoints."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from .diagnostics import action_error, predict_with_seed, tensor_summary
from .evaluate_official_trajectory import _select_episode, _window
from .official import validate_checkpoint_contract, workspace_from_yaml
from .official_contract import observation_representation_from_contract
from .official_dataset import instantiate_evaluation_dataset


def _parse_csv(text, cast):
    return [cast(x.strip()) for x in str(text).split(",") if x.strip()]


def _dataset_index(dataset, episode_index, anchor_index):
    for index, pair in enumerate(dataset.base.samples):
        if tuple(pair) == (int(episode_index), int(anchor_index)):
            return index
    raise ValueError(
        f"policy tick {anchor_index} is not a valid dataset window for episode {episode_index}")


def _summary_delta(lhs, rhs):
    a=np.asarray(lhs); b=np.asarray(rhs)
    if a.shape!=b.shape:
        return {"pass":False,"lhs_shape":list(a.shape),"rhs_shape":list(b.shape)}
    delta=np.abs(a.astype(np.float64)-b.astype(np.float64))
    return {"pass":bool(np.isfinite(delta).all() and np.max(delta,initial=0.0)==0.0),
            "shape":list(a.shape),"dtype_lhs":str(a.dtype),"dtype_rhs":str(b.dtype),
            "max_abs":float(np.max(delta,initial=0.0))}


def _normalizer_report(normalizer, sample, field):
    value=sample.detach().cpu()
    normalized=normalizer[field].normalize(value)
    restored=normalizer[field].unnormalize(normalized)
    state=normalizer[field].state_dict()
    report={"input":tensor_summary(value.numpy()),
            "normalized":tensor_summary(normalized.numpy()),
            "round_trip_max_abs":float(torch.max(torch.abs(restored-value)).item()),
            "state":{}}
    for name,tensor in state.items():
        array=tensor.detach().cpu().numpy()
        report["state"][name]=tensor_summary(array)
    flat=value.reshape(-1,value.shape[-1]).numpy()
    report["per_dimension"]={
        "min":np.min(flat,axis=0).tolist(),"max":np.max(flat,axis=0).tolist(),
        "mean":np.mean(flat,axis=0).tolist(),"std":np.std(flat,axis=0).tolist(),
        "near_constant":(np.std(flat,axis=0)<1e-8).tolist()}
    return report


def _action_error_report(predicted, expert):
    result=action_error(predicted,expert)
    return {
        "translation_mm":result["translation_mm"].tolist(),
        "rotation_deg":result["rotation_deg"].tolist(),
        "gripper_mm":result["gripper_mm"].tolist(),
        "summary":result["summary"]}


def _policy_prediction(policy, observation, seed):
    result=predict_with_seed(policy,observation,seed)
    return result["action"][0].detach().cpu().numpy()


def _crop_audit(policy, observation, seeds, output_dir):
    modules=[(name,module) for name,module in policy.named_modules()
             if "croprandomizer" in type(module).__name__.lower()]
    rows=[]
    for name,module in modules:
        captured={}
        def hook(_module, args, output):
            captured["input_device"]=args[0].detach()
            captured["input"]=args[0].detach().cpu()
            captured["output"]=output.detach().cpu()
        handle=module.register_forward_hook(hook)
        try:
            _policy_prediction(policy,observation,seeds[0])
        finally:
            handle.remove()
        row={"module":name,"class":type(module).__name__,
             "training":bool(module.training),
             "input":tensor_summary(captured["input"].float().numpy()),
             "eval_output":tensor_summary(captured["output"].float().numpy()),
             "eval_fixed_crop":getattr(module,"eval_fixed_crop",None)}
        np.savez_compressed(output_dir/f"crop_{len(rows):02d}.npz",
                           input=captured["input"].float().numpy(),
                           eval_output=captured["output"].float().numpy())
        train_outputs=[]
        was_training=module.training
        try:
            module.train(True)
            for seed in seeds[:3]:
                with torch.random.fork_rng():
                    torch.manual_seed(seed)
                    train_outputs.append(module(captured["input_device"]).detach().cpu().float().numpy())
        finally:
            module.train(was_training)
        np.savez_compressed(output_dir/f"crop_{len(rows):02d}_train_samples.npz",
                           **{f"seed_{seed}":value for seed,value in zip(seeds,train_outputs)})
        row["train_samples"]=[tensor_summary(x) for x in train_outputs]
        row["coordinates"]="owned by upstream CropRandomizer; actual input/output tensors exported"
        rows.append(row)
    return rows


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config",required=True)
    parser.add_argument("--checkpoint",required=True)
    parser.add_argument("--split",default="train",choices=("train","validation","test"))
    parser.add_argument("--episode",required=True)
    parser.add_argument("--ticks",default="0,48,88",
                        help="policy tick indices; dataset indices are resolved explicitly")
    parser.add_argument("--seeds",default="0,1,2,3,4")
    parser.add_argument("--device",default="cuda:0")
    parser.add_argument("--output-dir",required=True)
    args=parser.parse_args(argv)

    ticks=_parse_csv(args.ticks,int); seeds=_parse_csv(args.seeds,int)
    if not ticks or not seeds:
        parser.error("--ticks and --seeds must be non-empty")
    output_dir=Path(args.output_dir); output_dir.mkdir(parents=True,exist_ok=False)
    workspace=workspace_from_yaml(args.config)
    payload=workspace.load_checkpoint(path=args.checkpoint,map_location=args.device)
    checkpoint=validate_checkpoint_contract(workspace.cfg,payload,workspace=workspace)
    dataset=instantiate_evaluation_dataset(workspace.cfg.task.dataset,args.split)
    episode_index,item=_select_episode(dataset,args.episode)
    model=workspace.model.to(args.device).eval()
    ema=getattr(workspace,"ema_model",None)
    if ema is not None:
        ema=ema.to(args.device).eval()
    training_dataset=instantiate_evaluation_dataset(
        workspace.cfg.task.dataset,"train")
    normalizer=training_dataset.get_normalizer()
    checkpoint_normalizer=(ema or model).normalizer

    windows=[]
    first_observation=None
    for tick in ticks:
        dataset_index=_dataset_index(dataset,episode_index,tick)
        dataset_item=dataset[dataset_index]
        evaluated=_window(dataset,item,tick)
        rgb_model=dataset_item["obs"]["wrist_rgb"].numpy()
        rgb_eval=np.asarray(evaluated["rgb"],dtype=np.float32)/255.0
        expert=dataset_item["action"][1:9].numpy()
        if first_observation is None:
            first_observation={key:value.unsqueeze(0).to(args.device)
                               for key,value in dataset_item["obs"].items()}
        observation={key:value.unsqueeze(0).to(args.device)
                     for key,value in dataset_item["obs"].items()}
        model_action=_policy_prediction(model,observation,seeds[0])
        ema_action=None if ema is None else _policy_prediction(ema,observation,seeds[0])
        stochastic=[]
        for seed in seeds:
            prediction=_policy_prediction(ema or model,observation,seed)
            stochastic.append({"seed":seed,"prediction":prediction.tolist(),
                               "error":_action_error_report(prediction,expert)})
        stack=np.stack([np.asarray(row["prediction"]) for row in stochastic])
        windows.append({
            "policy_tick":tick,"dataset_index":dataset_index,
            "episode_id":evaluated["episode_id"],
            "query_timestamps":np.asarray(evaluated["query"]).tolist(),
            "rgb_timestamps":np.asarray(evaluated["rgb_times"]).tolist(),
            "action_indices":np.asarray(evaluated["source_indices"]).tolist(),
            "action_timestamps":np.asarray(evaluated["source_times"]).tolist(),
            "getitem_vs_evaluator":{
                "wrist_rgb":_summary_delta(rgb_model,rgb_eval),
                "agent_pos":_summary_delta(
                    dataset_item["obs"]["agent_pos"].numpy(),evaluated["agent"]),
                "executable_action":_summary_delta(expert,evaluated["expert"])},
            "model":_action_error_report(model_action,expert),
            "ema":None if ema_action is None else _action_error_report(ema_action,expert),
            "stochastic":stochastic,
            "prediction_variance":np.var(stack,axis=0).tolist()})
    sample=dataset[_dataset_index(dataset,episode_index,ticks[0])]
    normalizers={"checkpoint":{
        field:_normalizer_report(checkpoint_normalizer,sample["action"] if field=="action"
                                 else sample["obs"]["agent_pos"],field)
        for field in ("action","agent_pos")}}
    normalizers["refit_train_data"]={
            field:_normalizer_report(normalizer,sample["action"] if field=="action"
                                     else sample["obs"]["agent_pos"],field)
            for field in ("action","agent_pos")}
    ck=checkpoint_normalizer.state_dict(); rf=normalizer.state_dict()
    normalizers["state_difference"]={
        key:float(torch.max(torch.abs(ck[key].cpu()-rf[key].cpu())).item())
        for key in sorted(set(ck)&set(rf))}
    report={
        "checkpoint":checkpoint,"split":args.split,"episode":args.episode,
        "observation_representation":observation_representation_from_contract(
            checkpoint["contract"]),
        "dataset_identity":dataset.dataset_identity,
        "normalizers":normalizers,"windows":windows,
        "crop_audit":_crop_audit(ema or model,first_observation,seeds,output_dir)}
    (output_dir/"report.json").write_text(
        json.dumps(report,indent=2,allow_nan=False),encoding="utf-8")
    print(json.dumps({"output":str(output_dir),"windows":len(windows),
                      "observation_representation":report["observation_representation"]},
                     allow_nan=False))
    return 0


if __name__=="__main__":
    raise SystemExit(main())
