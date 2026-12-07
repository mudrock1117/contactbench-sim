"""Read-only learning diagnostics for pinned official Diffusion Policy checkpoints."""
from __future__ import annotations

import argparse
import importlib
import json
from pathlib import Path

import numpy as np
import torch

from .diagnostics import (
    action_error, official_executable_slice, official_prediction_sequence,
    predict_with_seed, require_finite, tensor_summary)
from .evaluate_official_trajectory import _select_episode, _window
from .official import validate_checkpoint_contract, workspace_from_yaml
from .official_contract import observation_representation_from_contract
from .official_dataset import instantiate_evaluation_dataset


def _parse_csv(text, cast):
    return [cast(x.strip()) for x in str(text).split(",") if x.strip()]


def _json_value(value, path="$"):
    if isinstance(value, Path):
        return str(value)
    if torch.is_tensor(value):
        return _json_value(value.detach().cpu().numpy(), path)
    if isinstance(value, np.ndarray):
        if not np.isfinite(value).all():
            raise ValueError(f"{path} contains a non-finite array value")
        return value.tolist()
    if isinstance(value, np.generic):
        value=value.item()
    if isinstance(value, float) and not np.isfinite(value):
        raise ValueError(f"{path} contains non-finite value {value!r}")
    if isinstance(value, dict):
        return {str(key):_json_value(item,f"{path}.{key}")
                for key,item in value.items()}
    if isinstance(value, (list,tuple)):
        return [_json_value(item,f"{path}[{index}]")
                for index,item in enumerate(value)]
    return value


def _write_json(path, value):
    path=Path(path)
    path.write_text(
        json.dumps(_json_value(value),indent=2,allow_nan=False),
        encoding="utf-8")


def _run_stage(output_dir, name, function):
    path=Path(output_dir)/f"{name}.json"
    try:
        value=function()
        _write_json(path,{"status":"complete","result":value})
        return value
    except Exception as error:
        _write_json(path,{
            "status":"failed",
            "error_type":type(error).__name__,
            "error":str(error)})
        raise


def _dataset_index(dataset, episode_index, anchor_index):
    matches=[
        index for index,pair in enumerate(dataset.base.samples)
        if tuple(pair)==(int(episode_index),int(anchor_index))]
    if len(matches)!=1:
        raise ValueError(
            f"episode {episode_index} policy tick {anchor_index} matched "
            f"{len(matches)} dataset samples")
    return matches[0]


def _summary_delta(lhs, rhs):
    first=np.asarray(lhs); second=np.asarray(rhs)
    if first.shape!=second.shape:
        return {
            "pass":False,"lhs_shape":list(first.shape),
            "rhs_shape":list(second.shape)}
    delta=np.abs(first.astype(np.float64)-second.astype(np.float64))
    require_finite("comparison_delta",delta)
    maximum=float(np.max(delta,initial=0.0))
    return {
        "pass":maximum==0.0,"shape":list(first.shape),
        "dtype_lhs":str(first.dtype),"dtype_rhs":str(second.dtype),
        "lhs_range":[float(np.min(first)),float(np.max(first))],
        "rhs_range":[float(np.min(second)),float(np.max(second))],
        "max_abs":maximum}


def _field_device(field_normalizer):
    for value in field_normalizer.state_dict().values():
        if torch.is_tensor(value):
            return value.device
    return torch.device("cpu")


def _normalizer_report(normalizer, sample, field):
    field_normalizer=normalizer[field]
    value=sample.detach().to(
        device=_field_device(field_normalizer),dtype=torch.float32)
    normalized=field_normalizer.normalize(value)
    restored=field_normalizer.unnormalize(normalized)
    params=field_normalizer.params_dict
    input_stats=params["input_stats"]
    result={
        "input":tensor_summary(value.detach().cpu().numpy()),
        "normalized":tensor_summary(normalized.detach().cpu().numpy()),
        "round_trip_max_abs":float(torch.max(
            torch.abs(restored-value)).detach().cpu().item()),
        "scale":params["scale"].detach().cpu().tolist(),
        "offset":params["offset"].detach().cpu().tolist(),
        "input_stats":{
            name:tensor.detach().cpu().tolist()
            for name,tensor in input_stats.items()},
    }
    std=np.asarray(result["input_stats"]["std"],dtype=np.float64)
    result["near_constant"]=list(std<1e-8)
    return result


def _normalizer_difference(checkpoint_normalizer, fitted_normalizer):
    first=checkpoint_normalizer.state_dict()
    second=fitted_normalizer.state_dict()
    if set(first)!=set(second):
        raise ValueError(
            "checkpoint and fitted normalizers have different state keys: "
            f"{sorted(set(first)^set(second))}")
    return {
        key:float(torch.max(torch.abs(
            first[key].detach().cpu()-second[key].detach().cpu())).item())
        for key in sorted(first)}


def _action_error_report(predicted, expert):
    result=action_error(predicted,expert)
    return {
        "translation_mm":result["translation_mm"].tolist(),
        "rotation_deg":result["rotation_deg"].tolist(),
        "gripper_mm":result["gripper_mm"].tolist(),
        "summary":result["summary"]}


def _policy_prediction(policy, observation, seed, *, n_obs_steps,
                       n_action_steps):
    result=predict_with_seed(policy,observation,seed)
    full=official_prediction_sequence(result)[0].detach().cpu().numpy()
    executable=official_executable_slice(
        full,n_obs_steps=n_obs_steps,
        n_action_steps=n_action_steps)
    returned=result["action"][0].detach().cpu().numpy()
    if executable.shape!=returned.shape:
        raise ValueError(
            f"action_pred executable slice {executable.shape} != "
            f"predict_action action {returned.shape}")
    delta=float(np.max(np.abs(executable-returned),initial=0.0))
    if delta>1e-6:
        raise ValueError(
            f"predict_action action differs from action_pred slice by {delta}")
    require_finite("action_pred",full)
    require_finite("action",returned)
    return {
        "action_pred":full,"action":returned,
        "action_pred_shape":list(full.shape),
        "action_shape":list(returned.shape),
        "slice_max_abs":delta}


def _snapshot_runtime_state(policy):
    return {
        "modes":[(module,bool(module.training))
                 for module in policy.modules()],
        "buffers":{
            name:value.detach().clone()
            for name,value in policy.named_buffers()}}


def _restore_runtime_state(policy, snapshot):
    current=dict(policy.named_buffers())
    if set(current)!=set(snapshot["buffers"]):
        raise RuntimeError("policy buffers changed during crop diagnostics")
    with torch.no_grad():
        for name,value in snapshot["buffers"].items():
            current[name].copy_(value)
    # Assign flags directly so restoring a parent cannot overwrite a child's
    # original mixed train/eval state.
    for module,training in snapshot["modes"]:
        module.training=training


def _capture_forward_in(module, callback, *, capture_random_indices=False):
    """Capture the actual forward_in invocation used by ObservationEncoder."""
    if not callable(getattr(module,"forward_in",None)):
        raise TypeError("crop module has no callable forward_in")
    original_bound=module.forward_in
    had_instance_override="forward_in" in module.__dict__
    original_override=module.__dict__.get("forward_in")
    calls=[]
    random_indices=[]
    upstream=importlib.import_module(type(module).__module__)
    sampler=getattr(upstream,"sample_random_image_crops",None)

    def wrapped(inputs):
        output=original_bound(inputs)
        calls.append({
            "input":inputs.detach().clone(),
            "output":output.detach().clone()})
        return output

    def recording_sampler(*args,**kwargs):
        crops,indices=sampler(*args,**kwargs)
        random_indices.append(indices.detach().clone())
        return crops,indices

    if capture_random_indices and not callable(sampler):
        raise RuntimeError(
            f"{type(module).__module__} has no callable "
            "sample_random_image_crops")
    module.forward_in=wrapped
    if capture_random_indices:
        upstream.sample_random_image_crops=recording_sampler
    try:
        result=callback()
    finally:
        if capture_random_indices:
            upstream.sample_random_image_crops=sampler
        if had_instance_override:
            module.forward_in=original_override
        else:
            del module.forward_in
    if len(calls)!=1:
        raise RuntimeError(
            f"CropRandomizer forward_in executed {len(calls)} times; expected 1")
    return result,calls[0],random_indices


def _capture_crop_prediction(policy, module, observation, seed, *,
                             training, n_obs_steps, n_action_steps):
    snapshot=_snapshot_runtime_state(policy)
    try:
        policy.train(bool(training))
        prediction,call,indices=_capture_forward_in(
            module,
            lambda:_policy_prediction(
                policy,observation,seed,
                n_obs_steps=n_obs_steps,n_action_steps=n_action_steps),
            capture_random_indices=bool(training))
    finally:
        _restore_runtime_state(policy,snapshot)
    call={
        name:value.detach().cpu().float()
        for name,value in call.items()}
    return prediction,call,[
        value.detach().cpu().numpy() for value in indices]


def _tensor_capture(tensor):
    array=tensor.detach().cpu().float().numpy()
    summary=tensor_summary(array)
    summary.update({
        "dtype":str(tensor.dtype),
        "device":str(tensor.device),
        "spatial_shape":list(tensor.shape[-2:])})
    return summary


def _save_rgb_preview(path, tensor):
    array=tensor.detach().cpu().float().numpy()
    while array.ndim>3:
        array=array[0]
    if array.ndim!=3 or array.shape[0]!=3:
        return {"status":"unavailable","reason":
                f"expected CHW RGB, got {array.shape}"}
    minimum=float(np.min(array)); maximum=float(np.max(array))
    if minimum<-1e-6 or maximum>1.0+1e-6:
        return {
            "status":"unavailable",
            "reason":"tensor range is not verified [0,1] RGB",
            "range":[minimum,maximum]}
    import imageio.v3 as iio
    image=np.rint(
        np.clip(array.transpose(1,2,0),0.0,1.0)*255.0).astype(np.uint8)
    iio.imwrite(path,image)
    return {
        "status":"saved","path":str(path),
        "shape":list(image.shape),"range":[minimum,maximum]}


def _crop_audit(policy, observation, seeds, output_dir, *,
                n_obs_steps, n_action_steps):
    modules=[
        (name,module) for name,module in policy.named_modules()
        if "croprandomizer" in type(module).__name__.lower()]
    if not modules:
        raise RuntimeError(
            "official policy contains no CropRandomizer module to audit")
    policy_modes_before=[
        (name,bool(module.training))
        for name,module in policy.named_modules()]
    rows=[]
    for module_index,(name,module) in enumerate(modules):
        eval_prediction,eval_call,eval_indices=_capture_crop_prediction(
            policy,module,observation,seeds[0],training=False,
            n_obs_steps=n_obs_steps,n_action_steps=n_action_steps)
        if eval_indices:
            raise RuntimeError(
                "eval CropRandomizer unexpectedly sampled random indices")
        train_rows=[]
        for seed in seeds[:3]:
            prediction,call,indices=_capture_crop_prediction(
                policy,module,observation,seed,training=True,
                n_obs_steps=n_obs_steps,n_action_steps=n_action_steps)
            if len(indices)!=1:
                raise RuntimeError(
                    "training forward_in did not expose exactly one actual "
                    "random-crop index tensor")
            train_rows.append({
                "seed":int(seed),"call":call,"indices":indices[0],
                "prediction":prediction})

        prefix=Path(output_dir)/f"crop_{module_index:02d}"
        np.savez_compressed(
            prefix.with_suffix(".npz"),
            input=eval_call["input"].numpy(),
            eval_output=eval_call["output"].numpy(),
            eval_action=eval_prediction["action"],
            **{
                f"train_output_seed_{row['seed']}":
                    row["call"]["output"].numpy()
                for row in train_rows},
            **{
                f"train_indices_seed_{row['seed']}":row["indices"]
                for row in train_rows},
            **{
                f"train_action_seed_{row['seed']}":
                    row["prediction"]["action"]
                for row in train_rows})
        input_preview=_save_rgb_preview(
            prefix.with_name(prefix.name+"_input.png"),
            eval_call["input"])
        eval_preview=_save_rgb_preview(
            prefix.with_name(prefix.name+"_eval.png"),
            eval_call["output"])
        train_previews=[
            _save_rgb_preview(
                prefix.with_name(
                    prefix.name+f"_train_seed_{row['seed']}.png"),
                row["call"]["output"])
            for row in train_rows]

        input_height,input_width=eval_call["input"].shape[-2:]
        output_height,output_width=eval_call["output"].shape[-2:]
        rows.append({
            "module":name,"class":type(module).__name__,
            "module_path":type(module).__module__,
            "call_method":"forward_in",
            "eval":{
                "seed":int(seeds[0]),"training":False,
                "call_count":1,
                "input":_tensor_capture(eval_call["input"]),
                "output":_tensor_capture(eval_call["output"]),
                "preview_input":input_preview,
                "preview_output":eval_preview},
            "train":[{
                "seed":row["seed"],"training":True,
                "call_count":1,
                "input":_tensor_capture(row["call"]["input"]),
                "output":_tensor_capture(row["call"]["output"]),
                "crop_indices":row["indices"].tolist(),
                "preview_output":preview}
                for row,preview in zip(train_rows,train_previews)],
            "input_shape":list(module.input_shape),
            "crop_shape":[int(module.crop_height),int(module.crop_width)],
            "num_crops":int(module.num_crops),
            "pos_enc":bool(module.pos_enc),
            "original_image_spatial_shape":[
                int(input_height),int(input_width)],
            "crop_output_spatial_shape":[
                int(output_height),int(output_width)],
            "spatial_size_changed":bool(
                (input_height,input_width)!=
                (output_height,output_width)),
            "area_coverage":float(
                output_height*output_width/(input_height*input_width)),
            "random_crop_coordinates_available":True,
            "artifact":str(prefix.with_suffix(".npz")),
            "method_restored":
                "forward_in" not in module.__dict__,
            "model_state_restored":True})
    policy_modes_after=[
        (name,bool(module.training))
        for name,module in policy.named_modules()]
    if policy_modes_after!=policy_modes_before:
        raise RuntimeError(
            "policy train/eval modes were not restored after crop audit")
    return rows


def _episode_identity(dataset, item, episode_index):
    episode=item["episode"]
    episode_id=episode.metadata.get("episode_id")
    if episode_id is None or str(episode_id)=="":
        raise ValueError("selected episode has no non-empty episode_id")
    path=str(episode.path)
    if not path:
        raise ValueError("selected episode has no path")
    return {
        "episode_id":str(episode_id),"episode_path":path,
        "episode_index":int(episode_index),
        "dataset_identity":str(dataset.dataset_identity),
        "task":episode.metadata.get("task"),
        "seed":episode.metadata.get("seed")}


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config",required=True)
    parser.add_argument("--checkpoint",required=True)
    parser.add_argument(
        "--split",default="train",choices=("train","validation","test"))
    parser.add_argument("--episode",required=True)
    parser.add_argument(
        "--ticks",default="0,48,88",
        help="policy tick indices; dataset indices are resolved explicitly")
    parser.add_argument("--seeds",default="0,1,2,3,4")
    parser.add_argument("--device",default="cuda:0")
    parser.add_argument("--output-dir",required=True)
    args=parser.parse_args(argv)

    ticks=_parse_csv(args.ticks,int)
    seeds=_parse_csv(args.seeds,int)
    if not ticks or any(tick<0 for tick in ticks):
        parser.error("--ticks must contain non-negative policy tick indices")
    if not seeds:
        parser.error("--seeds must be non-empty")
    output_dir=Path(args.output_dir)
    output_dir.mkdir(parents=True,exist_ok=False)

    workspace=workspace_from_yaml(args.config)
    payload=workspace.load_checkpoint(
        path=args.checkpoint,map_location=args.device)
    checkpoint=validate_checkpoint_contract(
        workspace.cfg,payload,workspace=workspace)
    dataset=instantiate_evaluation_dataset(
        workspace.cfg.task.dataset,args.split)
    episode_index,item=_select_episode(dataset,args.episode)
    identity=_run_stage(
        output_dir,"00_identity",
        lambda:_episode_identity(dataset,item,episode_index))

    model=workspace.model.to(args.device).eval()
    ema=getattr(workspace,"ema_model",None)
    if ema is not None:
        ema=ema.to(args.device).eval()
    training_dataset=instantiate_evaluation_dataset(
        workspace.cfg.task.dataset,"train")
    fitted_normalizer=training_dataset.get_normalizer()
    inference_policy=ema if ema is not None else model
    checkpoint_normalizer=inference_policy.normalizer
    n_obs_steps=int(workspace.cfg.n_obs_steps)
    n_action_steps=int(workspace.cfg.n_action_steps)

    observations={}
    def diagnose_windows():
        windows=[]
        for tick in ticks:
            dataset_index=_dataset_index(dataset,episode_index,tick)
            dataset_item=dataset[dataset_index]
            evaluated=_window(dataset,item,tick)
            rgb_model=dataset_item["obs"]["wrist_rgb"].numpy()
            rgb_evaluator=np.asarray(
                evaluated["rgb"],dtype=np.float32)/255.0
            expert=dataset_item["action"][
                n_obs_steps-1:n_obs_steps-1+n_action_steps].numpy()
            observation={
                key:value.unsqueeze(0).to(args.device)
                for key,value in dataset_item["obs"].items()}
            observations[tick]=observation
            model_result=_policy_prediction(
                model,observation,seeds[0],
                n_obs_steps=n_obs_steps,n_action_steps=n_action_steps)
            ema_result=None
            if ema is not None:
                ema_result=_policy_prediction(
                    ema,observation,seeds[0],
                    n_obs_steps=n_obs_steps,n_action_steps=n_action_steps)
            stochastic=[]
            for seed in seeds:
                prediction=_policy_prediction(
                    inference_policy,observation,seed,
                    n_obs_steps=n_obs_steps,n_action_steps=n_action_steps)
                stochastic.append({
                    "seed":seed,
                    "prediction":prediction["action"].tolist(),
                    "action_pred_shape":prediction["action_pred_shape"],
                    "slice_max_abs":prediction["slice_max_abs"],
                    "error":_action_error_report(
                        prediction["action"],expert)})
            stack=np.stack([
                np.asarray(row["prediction"],dtype=np.float64)
                for row in stochastic])
            windows.append({
                **identity,"policy_tick":int(tick),
                "dataset_index":int(dataset_index),
                "query_timestamps":np.asarray(
                    evaluated["query"]).tolist(),
                "rgb_timestamps":np.asarray(
                    evaluated["rgb_times"]).tolist(),
                "action_indices":np.asarray(
                    evaluated["source_indices"]).tolist(),
                "action_timestamps":np.asarray(
                    evaluated["source_times"]).tolist(),
                "getitem_vs_evaluator":{
                    "wrist_rgb":_summary_delta(
                        rgb_model,rgb_evaluator),
                    "agent_pos":_summary_delta(
                        dataset_item["obs"]["agent_pos"].numpy(),
                        evaluated["agent"]),
                    "executable_action":_summary_delta(
                        expert,evaluated["expert"])},
                "model":{
                    "prediction":model_result["action"].tolist(),
                    "action_pred_shape":model_result[
                        "action_pred_shape"],
                    "slice_max_abs":model_result["slice_max_abs"],
                    "error":_action_error_report(
                        model_result["action"],expert)},
                "ema":None if ema_result is None else {
                    "prediction":ema_result["action"].tolist(),
                    "action_pred_shape":ema_result[
                        "action_pred_shape"],
                    "slice_max_abs":ema_result["slice_max_abs"],
                    "error":_action_error_report(
                        ema_result["action"],expert)},
                "stochastic":stochastic,
                "prediction_variance":np.var(
                    stack,axis=0).tolist()})
        return windows

    windows=_run_stage(
        output_dir,"01_dataset_and_predictions",diagnose_windows)
    first_index=_dataset_index(dataset,episode_index,ticks[0])
    sample=dataset[first_index]

    def diagnose_normalizers():
        result={
            "checkpoint":{
                field:_normalizer_report(
                    checkpoint_normalizer,
                    sample["action"] if field=="action"
                    else sample["obs"]["agent_pos"],field)
                for field in ("action","agent_pos")},
            "refit_train_data":{
                field:_normalizer_report(
                    fitted_normalizer,
                    sample["action"] if field=="action"
                    else sample["obs"]["agent_pos"],field)
                for field in ("action","agent_pos")}}
        result["state_difference"]=_normalizer_difference(
            checkpoint_normalizer,fitted_normalizer)
        return result

    normalizers=_run_stage(
        output_dir,"02_normalizers",diagnose_normalizers)
    crop_audit=_run_stage(
        output_dir,"03_crop_audit",
        lambda:_crop_audit(
            inference_policy,observations[ticks[0]],seeds,output_dir,
            n_obs_steps=n_obs_steps,n_action_steps=n_action_steps))

    report={
        "checkpoint":checkpoint,"split":args.split,
        "selected_episode":identity,
        "observation_representation":
            observation_representation_from_contract(
                checkpoint["contract"]),
        "dataset_identity":dataset.dataset_identity,
        "normalizers":normalizers,"windows":windows,
        "crop_audit":crop_audit}
    _write_json(output_dir/"report.json",report)
    print(json.dumps({
        "output":str(output_dir),"windows":len(windows),
        "episode_id":identity["episode_id"],
        "dataset_identity":identity["dataset_identity"],
        "observation_representation":
            report["observation_representation"]},
        allow_nan=False))
    return 0


if __name__=="__main__":
    raise SystemExit(main())
