"""Read-only Allen Key OpenPI sample and reversible-action audit."""
from __future__ import annotations
import argparse,json
from pathlib import Path
import numpy as np
from force_bench.pi05.dataset import ContactBenchPi05Dataset,ACTION_HORIZON,ACTION_DIM
from force_bench.robot.eef_action import decode_relative_eef,pose_xyzw_to_matrix
def _angle(a,b):
    r=a[:3,:3].T@b[:3,:3]
    return float(np.degrees(np.arccos(np.clip((np.trace(r)-1)/2,-1,1))))
def _audit(dataset,limit):
    rows=[]
    count=len(dataset) if limit is None else min(len(dataset),limit)
    for i in range(count):
        x=dataset[i]; actions=np.asarray(x["actions"],float)
        base,ep,window=dataset.action_window_metadata(i)
        anchor_s=window.anchor_timestamp
        idx=window.source_indices
        anchor_i=window.anchor_index; anchor=pose_xyzw_to_matrix(
            ep["action_anchor_tcp_pose_world_xyzw"][anchor_i])
        pe=[]; re=[]; ge=[]
        replay=[]
        for action,j in zip(actions,idx):
            target,width=decode_relative_eef(anchor,action)
            recorded=pose_xyzw_to_matrix(ep["action_tcp_target_world_xyzw"][j])
            pe.append(np.linalg.norm(target[:3,3]-recorded[:3,3])*1000)
            re.append(_angle(target,recorded))
            ge.append(abs(width-float(ep["action_gripper_width_m"][j]))*1000)
            replay.append(action.astype(np.float32))
        rows.append(dict(index=i,episode_id=str(base["episode_id"]),
          timestamp=anchor_s,rgb_timestamp=float(x["rgb_timestamp"]),
          rgb_age_s=float(x["rgb_age_s"]),translation_max_mm=max(pe),
          rotation_max_deg=max(re),gripper_max_mm=max(ge),
          action_shape=list(actions.shape),state_shape=list(np.asarray(x["state"]).shape),
          image_shape=list(np.asarray(x["wrist_rgb"]).shape),
          prompt=x["prompt"],source_indices=idx.tolist(),
          source_timestamps=window.source_timestamps.tolist(),
          query_timestamps=window.query_timestamps.tolist(),
          anchor_index=window.anchor_index,
          repeated_source_count=window.repeated_source_count,
          legacy_searchsorted_indices=window.legacy_searchsorted_indices.tolist(),
          legacy_index_difference_count=int(np.sum(
              idx!=window.legacy_searchsorted_indices)),
          legacy_index_difference_positions=np.flatnonzero(
              idx!=window.legacy_searchsorted_indices).tolist()))
    return rows
def main(argv=None):
    p=argparse.ArgumentParser()
    p.add_argument("data");p.add_argument("--split-manifest",required=True)
    p.add_argument("--split",choices=("train","validation"),default="train")
    p.add_argument("--policy-hz", type=int, choices=(12, 24), default=24)
    p.add_argument("--limit", type=int)
    p.add_argument("--output", required=True)
    p.add_argument("--export-actions")
    a=p.parse_args(argv)
    ds=ContactBenchPi05Dataset(a.data,task="tighten_screw_with_allen_key_from_table",
        policy_hz=a.policy_hz,split_manifest=a.split_manifest,split=a.split)
    rows=_audit(ds,a.limit)
    report={"task":"tighten_screw_with_allen_key_from_table",
      "openpi_commit":"15a9616a00943ada6c20a0f158e3adb39df2ccac",
      "split":a.split,"episode_count":len(ds.episodes),"window_count":len(ds),
      "seed35_read":False,"policy_hz":a.policy_hz,"physics_hz":60,
      "action_horizon":ACTION_HORIZON,"physical_action_dim":ACTION_DIM,
      "action_representation":"fixed_chunk_anchor_relative_eef_xyz_rot6d_absolute_gripper_width_m",
      "translation_frame":"anchor local coordinates from inv(T_world_anchor) @ T_world_target",
      "rotation_frame":"anchor-relative; first two columns column-major",
      "gripper":"absolute total width in metres",
      "delta_actions_applied":False,
      "sampling_protocol":"causal_v2_tolerant",
      "mathematical_roundtrip_metrics":{
        "translation":"decoded target versus recorded target, millimetres",
        "rotation":"geodesic angle, degrees",
        "gripper":"absolute-width error, millimetres"},
      "sampling_index_metrics":{
        "source_indices":"actual training causal_indices",
        "legacy_searchsorted_indices":"old zero-tolerance audit only",
        "legacy_index_difference_count":"sampling mismatch, not transform error"},
      "samples":rows}
    Path(a.output).write_text(json.dumps(report,indent=2,allow_nan=False),encoding="utf-8")
    if a.export_actions:
        count=len(ds) if a.limit is None else min(len(ds),a.limit)
        arrays=[np.asarray(ds[i]["actions"],np.float32) for i in range(count)]
        np.savez_compressed(a.export_actions,actions=np.asarray(arrays),
            note=np.asarray("diagnostic expert commands only; replay through physics, never state injection"))
    return 0
if __name__=="__main__": raise SystemExit(main())
