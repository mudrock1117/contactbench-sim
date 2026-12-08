"""Teacher-forced official DP evaluation over one recorded validation trajectory."""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np
import torch
from force_bench.data.timebase import causal_indices
from .official_contract import (
    encode_eef_action, encode_eef_observation_history)
from .diagnostics import (
    action_error, official_executable_slice, official_prediction_sequence,
    predict_with_seed, tensor_summary)
from .official import validate_checkpoint_contract, workspace_from_yaml
from .official_dataset import _pose_matrix, instantiate_evaluation_dataset


def _select_episode(dataset, selector):
    matches=[]
    for index,item in enumerate(dataset.base.episodes):
        episode=item["episode"]
        if (selector is None or selector==str(episode.metadata["episode_id"])
                or str(episode.path).endswith(selector)):
            matches.append((index,item))
    if len(matches)!=1:
        raise ValueError(f"episode selector matched {len(matches)} episodes")
    return matches[0]


def _window(dataset,item,anchor_index,n_action_steps=8):
    episode=item["episode"]; ticks=item["policy_ticks"]
    history_steps=int(dataset.timing.observation_horizon)
    n_action_steps=int(n_action_steps)
    if anchor_index<0 or anchor_index+n_action_steps>len(ticks):
        raise IndexError("diagnostic action window crosses episode boundary")
    history_indices=np.maximum(
        np.arange(anchor_index-history_steps+1,anchor_index+1),0)
    state_t=ticks[history_indices]
    source_t=episode["timestamps"][:-1]
    hidx=causal_indices(
        source_t,state_t,protocol=dataset.timing.sampling_protocol)
    current_idx=int(hidx[-1])
    anchor=_pose_matrix(
        episode["action_anchor_tcp_pose_world_xyzw"][current_idx])
    poses=np.stack([_pose_matrix(
        episode["action_anchor_tcp_pose_world_xyzw"][i]) for i in hidx])
    widths=np.asarray(episode["action_anchor_gripper_width_m"])[hidx]
    agent=encode_eef_observation_history(
        dataset.observation_representation,poses,widths,anchor)
    query=ticks[anchor_index:anchor_index+n_action_steps]
    aidx=causal_indices(
        source_t,query,protocol=dataset.timing.sampling_protocol)
    expert=np.stack([encode_eef_action(
        dataset.action_representation,
        anchor_world=anchor,
        target_world=_pose_matrix(episode["action_tcp_target_world_xyzw"][i]),
        gripper_width_m=episode["action_gripper_width_m"][i])
        for i in aidx]).astype(np.float32)
    camera=item["cameras"][dataset.camera]
    aligned=dataset.base._causal_images(camera,state_t)
    if not aligned["valid"].all():
        raise ValueError("diagnostic window has no causal wrist RGB history")
    rgb=np.asarray(aligned["frames"],np.uint8)
    result={"rgb":rgb,"agent":agent,"expert":expert,"query":query,
            "state_times":state_t,
            "source_indices":aidx,"source_times":source_t[aidx],
            "rgb_times":aligned["timestamps"],"anchor":anchor}
    if getattr(dataset,"include_tactile",False):
        pressure=np.asarray(episode["tactile"][hidx],dtype=np.float32)
        valid=np.asarray(episode["tactile_valid"][hidx],dtype=np.float32)
        if pressure.shape!=(history_steps,2,16,16):
            raise ValueError(f"diagnostic tactile shape {pressure.shape} is invalid")
        if (not np.isfinite(pressure).all() or np.any(pressure<0)
                or not np.all((valid==0)|(valid==1))):
            raise ValueError("diagnostic tactile pressure or validity is invalid")
        pressure=pressure.copy()
        pressure[valid==0]=0
        result.update(tactile=pressure,tactile_valid=valid,
                      tactile_timestamp=episode["timestamps"][hidx].copy(),
                      tactile_source_indices=hidx.copy())
    return result


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config",required=True)
    parser.add_argument("--checkpoint",required=True)
    parser.add_argument("--split",default="validation",
                        choices=("train","validation","test"))
    parser.add_argument("--episode")
    parser.add_argument("--start-time",type=float,default=0.0)
    parser.add_argument("--duration",type=float,default=10.0)
    parser.add_argument("--interval-actions",type=int,default=8)
    parser.add_argument("--seed",type=int,default=0)
    parser.add_argument("--device",default="cuda:0")
    parser.add_argument("--output-dir",required=True)
    args=parser.parse_args(argv)
    if (not np.isfinite(args.start_time) or args.start_time < 0
            or not np.isfinite(args.duration) or args.duration <= 0
            or args.interval_actions < 1):
        parser.error("start-time must be finite and nonnegative; duration and interval-actions must be positive")

    workspace=workspace_from_yaml(args.config)
    n_obs_steps=int(workspace.cfg.n_obs_steps)
    n_action_steps=int(workspace.cfg.n_action_steps)
    if n_obs_steps not in (2,4) or n_action_steps != 8:
        raise ValueError(
            "this evaluator supports explicit 2- or 4-observation histories "
            "with the pinned 8-executable-action protocol; got "
            f"n_obs_steps={n_obs_steps}, n_action_steps={n_action_steps}")
    payload=workspace.load_checkpoint(path=args.checkpoint,map_location=args.device)
    checkpoint_state=validate_checkpoint_contract(
        workspace.cfg,payload,workspace=workspace)
    inference_name=checkpoint_state["inference_model"]
    policy=getattr(workspace,inference_name,None)
    if policy is None:
        raise ValueError(
            f"checkpoint contract selects {inference_name}, but workspace has no such model")
    policy=policy.to(args.device).eval()
    dataset=instantiate_evaluation_dataset(
        workspace.cfg.task.dataset,args.split)
    _,item=_select_episode(dataset,args.episode)
    ticks=item["policy_ticks"]
    first=int(np.searchsorted(ticks,args.start_time,side="left"))
    last=float(args.start_time+args.duration)
    anchors=list(range(first,len(ticks),args.interval_actions))
    anchors=[index for index in anchors
             if ticks[index]<last and index+n_action_steps<=len(ticks)]
    if not anchors:
        raise ValueError(
            "evaluation selection contains no complete executable action windows; "
            f"split={args.split!r}, episode={item['episode'].metadata['episode_id']!r}, "
            f"start_time={args.start_time}, duration={args.duration}, "
            f"interval_actions={args.interval_actions}")

    rows=[]; windows=[]
    for window_number,anchor_index in enumerate(anchors):
        sample=_window(dataset,item,anchor_index,n_action_steps)
        observation={
            "wrist_rgb":torch.from_numpy(sample["rgb"]).float().unsqueeze(0).to(args.device)/255.0,
            "agent_pos":torch.from_numpy(sample["agent"]).unsqueeze(0).to(args.device)}
        if getattr(dataset,"include_tactile",False):
            observation["tactile"]=torch.from_numpy(
                sample["tactile"]).unsqueeze(0).to(args.device)
            observation["tactile_valid"]=torch.from_numpy(
                sample["tactile_valid"]).unsqueeze(0).to(args.device)
        prediction_result=predict_with_seed(
            policy,observation,args.seed+window_number)
        raw_prediction=official_prediction_sequence(prediction_result)
        expected_horizon=int(workspace.cfg.horizon)
        expected_action_dim=int(workspace.cfg.shape_meta.action.shape[0])
        if tuple(raw_prediction.shape) != (
                1,expected_horizon,expected_action_dim):
            raise ValueError(
                "official full-horizon action_pred must have shape "
                f"(1,{expected_horizon},{expected_action_dim}), "
                f"got {tuple(raw_prediction.shape)}")
        prediction=official_executable_slice(
            raw_prediction.detach().cpu().numpy(),
            n_obs_steps=n_obs_steps,
            n_action_steps=n_action_steps)[0]
        if prediction.shape != sample["expert"].shape:
            raise ValueError(
                f"executable prediction shape {prediction.shape} differs from "
                f"expert action shape {sample['expert'].shape}")
        errors=action_error(prediction,sample["expert"])
        per_action=[]
        for action_index in range(n_action_steps):
            row={
                "window":window_number,"policy_action":anchor_index+action_index,
                "action_position":action_index,
                "query_time_s":float(sample["query"][action_index]),
                "source_index":int(sample["source_indices"][action_index]),
                "source_time_s":float(sample["source_times"][action_index]),
                "timestamp_lag_s":float(sample["query"][action_index]
                                        -sample["source_times"][action_index]),
                "translation_mm":float(errors["translation_mm"][action_index]),
                "rotation_deg":float(errors["rotation_deg"][action_index]),
                "gripper_mm":float(errors["gripper_mm"][action_index])}
            rows.append(row); per_action.append(row)
        windows.append({
            "window":window_number,"anchor_policy_index":anchor_index,
            "current_time_s":float(ticks[anchor_index]),
            "seed":args.seed+window_number,
            "rgb":tensor_summary(sample["rgb"]),
            "agent_pos":tensor_summary(sample["agent"]),
            "expert_actions":tensor_summary(sample["expert"]),
            "history_timestamps":sample["state_times"].tolist(),
            "rgb_timestamps":sample["rgb_times"].tolist(),
            "summary":errors["summary"],"per_action":per_action})

    def aggregate(name):
        values=np.asarray([row[name] for row in rows],float)
        if not len(values):
            return None
        return {"mean":float(values.mean()),"max":float(values.max()),
                "p50":float(np.percentile(values,50)),
                "p90":float(np.percentile(values,90)),
                "p95":float(np.percentile(values,95))}

    output=Path(args.output_dir); output.mkdir(parents=True,exist_ok=True)
    report={"mode":"teacher_forced_recorded_expert_history",
            "closed_loop":False,
            "evaluation_protocol":"official_executable_slice",
            "n_obs_steps":n_obs_steps,"n_action_steps":n_action_steps,
            "executable_slice":[n_obs_steps-1,n_obs_steps-1+n_action_steps],
            "checkpoint_path":str(Path(args.checkpoint).resolve()),
            "device":str(args.device),"seed":int(args.seed),
            "start_time_s":float(args.start_time),
            "duration_s":float(args.duration),
            "interval_actions":int(args.interval_actions),
            "episode":str(item["episode"].metadata["episode_id"]),
            "episode_path":str(item["episode"].path),
            "split":args.split,"window_count":len(windows),
            "checkpoint_state":checkpoint_state,
            "training_episode_id":workspace.cfg.get(
                "contactbench_contract",{}).get("train_episode_id"),
            "evaluation_episode_id":str(
                item["episode"].metadata["episode_id"]),
            "evaluation_dataset_identity":dataset.dataset_identity,
            "sampling_protocol":dataset.timing.sampling_protocol,
            "action_representation":dataset.action_representation,
            "observation_representation":dataset.observation_representation,
            "aggregate":{"translation_mm":aggregate("translation_mm"),
                         "rotation_deg":aggregate("rotation_deg"),
                         "gripper_mm":aggregate("gripper_mm")},
            "windows":windows}
    (output/"report.json").write_text(json.dumps(report,indent=2,allow_nan=False))
    with (output/"per_action.csv").open("w",newline="") as stream:
        writer=csv.DictWriter(stream,fieldnames=list(rows[0]) if rows else [
            "window","policy_action","action_position","query_time_s",
            "source_index","source_time_s","timestamp_lag_s",
            "translation_mm","rotation_deg","gripper_mm"])
        writer.writeheader(); writer.writerows(rows)
    print(json.dumps({"output":str(output),"windows":len(windows)}))
    return 0


if __name__=="__main__":
    raise SystemExit(main())
