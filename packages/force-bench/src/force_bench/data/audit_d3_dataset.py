"""Read-only D3 identity, diversity, visibility and closed-loop shift audit."""
from __future__ import annotations
import argparse, csv, json
from pathlib import Path
import numpy as np
from force_bench.data.episode import load_episode
from force_bench.dp.official_dataset import resolve_episode_splits
from force_bench.robot.eef_action import pose_xyzw_to_matrix

def _json(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False), encoding="utf-8")
def _csv(path, rows):
    rows=list(rows)
    fields=sorted({key for row in rows for key in row}) or ["status"]
    with path.open("w",newline="",encoding="utf-8") as stream:
        writer=csv.DictWriter(stream,fieldnames=fields); writer.writeheader(); writer.writerows(rows)
def _finite(value):
    a=np.asarray(value); return bool(np.isfinite(a).all())
def _rot_angle(a,b):
    r=a[:3,:3].T@b[:3,:3]
    return float(np.degrees(np.arccos(np.clip((np.trace(r)-1)/2,-1,1))))
def _episode_record(path):
    ep=load_episode(path); md=ep.metadata; seed=md.get("seed")
    if seed is None or not 26 <= int(seed) <= 34:
        raise ValueError(f"{path}: only D3 seeds 26..34 may be audited")
    arrays=ep.arrays
    required=("timestamps","action_anchor_tcp_pose_world_xyzw",
              "action_anchor_gripper_width_m","action_tcp_target_world_xyzw",
              "action_gripper_width_m")
    missing=[k for k in required if k not in arrays]
    if missing: raise ValueError(f"{path}: missing required fields {missing}")
    pose=np.asarray(arrays[required[1]],float)
    if pose.ndim!=2 or pose.shape[1]!=7 or not _finite(pose):
        raise ValueError(f"{path}: invalid measured TCP anchors")
    return ep,dict(
        path=str(path),episode_id=md.get("episode_id",Path(path).name),
        seed=int(seed),scene_seed=md.get("scene_seed"),
        collection_start=md.get("collection_start",md.get("start")),
        start_in_hand=md.get("start_in_hand",md.get("AK_START_IN_HAND")),
        duration_s=float(np.asarray(arrays["timestamps"])[-1]),
        transition_count=int(len(arrays["actions"])),
        tcp_initial_xyz_m=pose[0,:3].tolist(),
        tcp_initial_xyzw=pose[0,3:].tolist(),
        gripper_initial_width_m=float(np.asarray(arrays[required[2]])[0]))
def _named_initial(ep, missing):
    md=ep.metadata; result={}
    mapping=md.get("observation_fields") or md.get("observation_names")
    if not mapping:
        missing.append({"episode":md.get("episode_id"),"field":"tool/screw initial pose",
                        "reason":"metadata has no reliable observation field mapping"})
        return result
    # Never guess offsets in the privileged 39D observation.
    result["observation_field_mapping"]=mapping
    return result
def _pair_metrics(a,b):
    pa=np.asarray(a["action_anchor_tcp_pose_world_xyzw"],float)
    pb=np.asarray(b["action_anchor_tcp_pose_world_xyzw"],float)
    n=min(len(pa),len(pb)); ia=np.linspace(0,len(pa)-1,n).round().astype(int)
    ib=np.linspace(0,len(pb)-1,n).round().astype(int)
    dp=np.linalg.norm(pa[ia,:3]-pb[ib,:3],axis=1)
    dr=[_rot_angle(pose_xyzw_to_matrix(pa[x]),pose_xyzw_to_matrix(pb[y]))
        for x,y in zip(ia,ib)]
    ga=np.asarray(a["action_anchor_gripper_width_m"],float)[ia]
    gb=np.asarray(b["action_anchor_gripper_width_m"],float)[ib]
    return dict(position_rmse_mm=float(np.sqrt(np.mean(dp*dp))*1000),
                rotation_mean_deg=float(np.mean(dr)),
                gripper_rmse_mm=float(np.sqrt(np.mean((ga-gb)**2))*1000),
                aligned_sample_count=int(n))
def _phase(ep,path,missing):
    log=Path(path)/"expert_log.npz"
    if not log.exists():
        missing.append({"episode":ep.metadata.get("episode_id"),"field":"expert phase",
                        "reason":"expert_log.npz absent"})
        return {"mode":"time_sample","labels":[]}
    with np.load(log,allow_pickle=False) as z:
        for key in ("phase","ph","expert_phase"):
            if key in z:
                values=np.asarray(z[key]).astype(str)
                return {"mode":"recorded_phase","field":key,
                        "labels":sorted(set(values.tolist()))}
    return {"mode":"event_proxy","labels":[]}
def _sheet(episodes,camera,out,missing):
    try:
        from PIL import Image,ImageDraw
    except ImportError:
        missing.append({"field":f"{camera} contact sheet","reason":"Pillow unavailable"})
        return
    tiles=[]
    for path,ep in episodes:
        root=Path(path)/"rgb"/camera
        files=sorted(root.glob("*.png"))
        if not files: continue
        selections=[]; log=Path(path)/"expert_log.npz"; ts_file=root/"timestamps.npy"
        if log.exists() and ts_file.exists():
            with np.load(log,allow_pickle=False) as z:
                phase_key=next((k for k in ("phase","ph","expert_phase") if k in z),None)
                time_key=next((k for k in ("t","timestamp","timestamps") if k in z),None)
                if phase_key and time_key:
                    phases=np.asarray(z[phase_key]).astype(str)
                    event_t=np.asarray(z[time_key],float)
                    rgb_t=np.asarray(np.load(ts_file,allow_pickle=False),float)
                    for label in dict.fromkeys(phases.tolist()):
                        event=float(event_t[np.flatnonzero(phases==label)[0]])
                        index=int(np.searchsorted(rgb_t,event,side="right")-1)
                        if 0<=index<len(files): selections.append((index,f"recorded_phase={label}"))
        if not selections:
            selections=[(int(i),"time_sample") for i in
                        np.linspace(0,len(files)-1,min(4,len(files))).round()]
        for i,label in selections[:8]:
            im=Image.open(files[i]).convert("RGB").resize((320,240))
            ImageDraw.Draw(im).rectangle((0,0,320,18),fill="black")
            ImageDraw.Draw(im).text((4,3),f"seed={ep.metadata.get('seed')} {label} {i}",fill="white")
            tiles.append(im)
    if not tiles:
        missing.append({"field":f"{camera} contact sheet","reason":"no PNG attachments"}); return
    canvas=Image.new("RGB",(640,240*((len(tiles)+1)//2)),"white")
    for i,im in enumerate(tiles): canvas.paste(im,((i%2)*320,(i//2)*240))
    canvas.save(out)
def _closed_loop(paths, episodes):
    result=[]; contact=[]; gripper=[]
    expert_xyz=np.concatenate([np.asarray(ep["action_anchor_tcp_pose_world_xyzw"],float)[:,:3] for _,ep in episodes])
    for root in paths:
        root=Path(root); actions=root/"actions.jsonl"
        if not actions.exists():
            result.append({"path":str(root),"status":"missing actions.jsonl"}); continue
        rows=[json.loads(x) for x in actions.read_text().splitlines() if x.strip()]
        track=[r.get("tcp_tracking_position_error_m") for r in rows]
        inserted=[r.get("inserted") for r in rows]
        widths=[r.get("actual_gripper_width_m") for r in rows]
        nearest=[]
        for row in rows:
            pose=row.get("tcp_after_world") or row.get("tcp_after_pose_world_xyzw")
            if isinstance(pose,dict): pose=pose.get("pose_xyzw") or pose.get("value")
            if pose is None: nearest.append(None); continue
            xyz=np.asarray(pose,float).reshape(-1)[:3]
            nearest.append(float(np.linalg.norm(expert_xyz-xyz,axis=1).min()*1000))
        result.append({"path":str(root),"action_count":len(rows),
          "tracking_error_mm":[None if x is None else 1000*float(x) for x in track],
          "expert_tcp_nearest_position_mm":nearest,
          "note":"position, rotation and gripper distances remain separate; nearest distance is diagnostic, not causal"})
        for i in range(1,len(rows)):
            if inserted[i-1] is True and inserted[i] is False:
                contact.append({"path":str(root),"action_index":i,
                                "timestamp":rows[i].get("command_timestamp")})
            if widths[i] is not None and widths[i-1] is not None and widths[i]-widths[i-1]>0.005:
                gripper.append({"path":str(root),"action_index":i,
                                "delta_width_mm":1000*(widths[i]-widths[i-1])})
    return result,contact,gripper
def main(argv=None):
    p=argparse.ArgumentParser()
    p.add_argument("data"); p.add_argument("--split-manifest",required=True)
    p.add_argument("--closed-loop",action="append",default=[])
    p.add_argument("--output",required=True)
    a=p.parse_args(argv); out=Path(a.output); out.mkdir(parents=True,exist_ok=True)
    splits=resolve_episode_splits(a.data,a.split_manifest,val_ratio=0,seed=0,success_only=True)
    paths=list(splits["train"])+list(splits["validation"])
    records=[]; episodes=[]; missing=[]; phase={}
    for path in paths:
        ep,record=_episode_record(path)
        if record["seed"]==35: raise RuntimeError("sealed Seed35 was selected")
        records.append(record); episodes.append((path,ep))
        record.update(_named_initial(ep,missing))
        phase[record["episode_id"]]=_phase(ep,path,missing)
    if {r["seed"] for r in records}!={*range(26,35)}:
        missing.append({"field":"expected seeds","reason":"manifest does not select exactly 26..34"})
    with (out/"episode_identity.csv").open("w",newline="",encoding="utf-8") as f:
        fields=sorted({key for row in records for key in row})
        w=csv.DictWriter(f,fieldnames=fields); w.writeheader(); w.writerows(records)
    initial={"episodes":records}
    _json(out/"initial_state_statistics.json",initial)
    diversity=[]
    for i,(pa,ea) in enumerate(episodes):
        for pb,eb in episodes[i+1:]:
            row={"episode_a":ea.metadata["episode_id"],"episode_b":eb.metadata["episode_id"]}
            row.update(_pair_metrics(ea.arrays,eb.arrays)); diversity.append(row)
    with (out/"trajectory_diversity.csv").open("w",newline="",encoding="utf-8") as f:
        w=csv.DictWriter(f,fieldnames=list(diversity[0])); w.writeheader(); w.writerows(diversity)
    _json(out/"phase_coverage.json",phase)
    _sheet(episodes,"wrist",out/"wrist_contact_sheet.png",missing)
    _sheet(episodes,"fixed",out/"fixed_contact_sheet.png",missing)
    shift,contact,gripper=_closed_loop(a.closed_loop,episodes)
    _json(out/"expert_vs_closed_loop.json",shift)
    _csv(out/"contact_loss_events.csv",contact)
    _csv(out/"gripper_open_events.csv",gripper)
    _json(out/"missing_fields.json",missing)
    _json(out/"summary.json",{"train_count":len(splits["train"]),
        "validation_count":len(splits["validation"]),"test_read":False,
        "seed35_read":False,"closed_loop_count":len(a.closed_loop),
        "caveat":"nearest-neighbour distances are diagnostics, not causal explanations"})
    return 0
if __name__=="__main__": raise SystemExit(main())
