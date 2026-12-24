"""Read-only aggregation for Allen Key expert replay diagnostics."""
from __future__ import annotations
import argparse,csv,json
from pathlib import Path
import numpy as np
SEGMENTS=((0,5),(5,10),(10,15),(15,20),(20,40),(40,None))

def _load_json(path):
    return json.loads(path.read_text()) if path.exists() else None
def _matrix(value):
    if value is None:return None
    a=np.asarray(value,float)
    return a if a.shape==(4,4) and np.isfinite(a).all() else None
def _position_error(a,b):
    a,b=_matrix(a),_matrix(b)
    return None if a is None or b is None else float(np.linalg.norm(a[:3,3]-b[:3,3])*1000)
def _rotation_error(a,b):
    a,b=_matrix(a),_matrix(b)
    if a is None or b is None:return None
    r=a[:3,:3].T@b[:3,:3]
    return float(np.degrees(np.arccos(np.clip((np.trace(r)-1)/2,-1,1))))
def _stats(values):
    values=np.asarray([x for x in values if x is not None],float)
    if not len(values):return dict(mean=None,p95=None,max=None)
    return dict(mean=float(values.mean()),p95=float(np.percentile(values,95)),
                max=float(values.max()))
def _nested(root,*path):
    value=root
    for key in path:
        if not isinstance(value,dict) or key not in value:return None
        value=value[key]
    return value
def _penetration_summary(evaluation):
    """Extract current strict geometry QA without inventing frame indices."""
    penetration=_nested(evaluation,"physics_checks","penetration")
    if not isinstance(penetration,dict):
        return dict(pass_=None,max_mm=None,time_s=None,physics_step=None)
    pairs=penetration.get("pairs")
    candidates=[]
    if isinstance(pairs,dict):
        for value in pairs.values():
            if not isinstance(value,dict):
                continue
            depth=value.get("max_depth_mm")
            if isinstance(depth,(int,float)) and np.isfinite(depth):
                candidates.append((float(depth),value.get("at_t")))
    if candidates:
        max_mm,time_s=max(candidates,key=lambda item:item[0])
        time_s=(float(time_s)
                if isinstance(time_s,(int,float)) and np.isfinite(time_s)
                else None)
    else:
        max_mm=time_s=None
    pass_value=penetration.get("pass")
    return dict(
        pass_=pass_value if isinstance(pass_value,bool) else None,
        max_mm=max_mm,time_s=time_s,physics_step=None)


def _actions(path):
    file=path/"actions.jsonl"
    if not file.exists():return []
    return [json.loads(line) for line in file.read_text().splitlines() if line.strip()]
def _physics(path):
    file=path/"allen_key_physics_60hz.npz"
    if not file.exists():return {}
    with np.load(file,allow_pickle=False) as z:
        return {key:np.asarray(z[key]) for key in z.files}
def analyze_run(entry):
    path=Path(entry["result_path"]);summary=_load_json(path/"summary.json") or {}
    rows=_actions(path);physics=_physics(path)
    anchor_pos=[];anchor_rot=[];target_drift=[];tracking=[];gripper=[]
    boundaries=[];last_chunk=None
    for row in rows:
        anchor_pos.append(_position_error(
            row.get("expert_anchor_tcp_world"),row.get("actual_chunk_anchor_tcp_world")))
        anchor_rot.append(_rotation_error(
            row.get("expert_anchor_tcp_world"),row.get("actual_chunk_anchor_tcp_world")))
        target_drift.append(_position_error(
            row.get("expert_target_tcp_world"),row.get("decoded_target_tcp_world")))
        tracking.append(_position_error(
            row.get("decoded_target_tcp_world"),row.get("tcp_after_world")))
        target=row.get("target_gripper_width_m");actual=row.get("actual_gripper_width_m")
        gripper.append(None if target is None or actual is None
                       else abs(float(target)-float(actual))*1000)
        chunk=row.get("chunk_start_index")
        if chunk!=last_chunk:
            boundaries.append({"action_index":row.get("action_index"),
                               "chunk_start_index":chunk,
                               "anchor_position_error_mm":anchor_pos[-1],
                               "target_drift_mm":target_drift[-1]})
            last_chunk=chunk
    timestamps=physics.get("timestamp")
    inserted=physics.get("inserted")
    inserted_frames=None;last_insert=None;segments={}
    if timestamps is not None and inserted is not None:
        mask=np.asarray(inserted,bool);inserted_frames=int(mask.sum())
        if mask.any():last_insert=float(np.asarray(timestamps,float)[mask][-1])
        for lo,hi in SEGMENTS:
            m=np.asarray(timestamps)>=lo
            if hi is not None:m&=np.asarray(timestamps)<hi
            label=f"{lo:g}-{('end' if hi is None else f'{hi:g}')}s"
            segments[label]={"sample_count":int(m.sum()),
                             "inserted_frames":int((mask&m).sum())}
    evaluation=summary.get("evaluation") or {}
    checks=evaluation.get("checks") or {}
    penetration=_penetration_summary(evaluation)
    screw=checks.get("screw_tightened") or {}
    returned=checks.get("key_returned_to_table") or {}
    torque=physics.get("drive_torque_Nm")
    angle=physics.get("screw_angle_rad")
    peak=None if torque is None or not len(torque) else float(np.max(np.abs(torque))*1000)
    turned=None if angle is None or not len(angle) else float(np.degrees(angle[-1]-angle[0]))
    a=_stats(anchor_pos);ar=_stats(anchor_rot);d=_stats(target_drift);tr=_stats(tracking)
    short_tail=None
    if boundaries and rows:
        starts=[int(x["action_index"]) for x in boundaries]
        short_tail=len(rows)-starts[-1]
    return {**{k:entry.get(k) for k in ("seed","split","mode","prediction_horizon",
      "execution_horizon","result_source","run_status")},
      "attempted_actions":summary.get("attempted_actions"),
      "successful_actions":summary.get("successful_actions"),
      "failed_actions":summary.get("failed_actions"),
      "executed_actions":summary.get(
          "executed_actions",summary.get("successful_actions")),
      "clipped_actions":summary.get("clipped_actions"),
      "terminated":summary.get("terminated"),
      "truncated":summary.get("truncated"),
      "termination_reason":summary.get("termination_reason"),
      "physics_steps":summary.get("physics_steps"),
      "simulated_duration_s":summary.get("simulated_duration_s"),
      "chunk_count":len(boundaries),"tail_chunk_length":short_tail,
      "turned_deg":turned,
      "peak_drive_torque_mNm":peak,
      "seating_torque_mNm":screw.get("seating_drive_torque_mNm"),
      "inserted_frames":inserted_frames,"last_valid_insertion_s":last_insert,
      "anchor_position_mean_mm":a["mean"],"anchor_position_p95_mm":a["p95"],
      "anchor_position_max_mm":a["max"],"anchor_rotation_mean_deg":ar["mean"],
      "anchor_rotation_max_deg":ar["max"],"target_drift_mean_mm":d["mean"],
      "target_drift_max_mm":d["max"],"tcp_tracking_mean_mm":tr["mean"],
      "tcp_tracking_p95_mm":tr["p95"],
      "gripper_tracking_mean_mm":_stats(gripper)["mean"],
      "return_distance_mm":returned.get("distance_from_reference_mm",
                            returned.get("distance_from_start_mm")),
      "strict_success":evaluation.get("strict_success"),
      "probe_status":("complete" if checks.get("stationary_under_small_torque",{}).get("pass")
                      is not None else "unavailable"),
      "failed_checks":evaluation.get("failed_checks"),
      "unsupported_checks":evaluation.get("unsupported_checks"),
      "penetration_pass":penetration["pass_"],
      "penetration_max_mm":penetration["max_mm"],
      "penetration_time_s":penetration["time_s"],
      "penetration_physics_step":penetration["physics_step"],
      "segment_statistics":segments,"chunk_boundaries":boundaries,
      "missing_fields":[name for name,value in (
        ("screw_angle_rad",angle),("drive_torque_Nm",torque),
        ("inserted",inserted),("timestamp",timestamps)) if value is None]}

def analyze_batch(root,entries):
    root=Path(root);rows=[analyze_run(entry) for entry in entries]
    (root/"batch_summary.json").write_text(
        json.dumps(rows,indent=2,allow_nan=False)+"\n")
    flat=[{k:v for k,v in row.items()
           if not isinstance(v,(dict,list))} for row in rows]
    fields=sorted({k for row in flat for k in row})
    with (root/"batch_summary.csv").open("w",newline="",encoding="utf-8") as f:
        w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows(flat)
    comparison=[]
    for mode in sorted({row["mode"] for row in rows}):
        group=[row for row in rows if row["mode"]==mode and
               str(row.get("run_status","")).startswith(("complete","strict"))]
        strict=[row["strict_success"] for row in group if row["strict_success"] is not None]
        turned=[row["turned_deg"] for row in group if row["turned_deg"] is not None]
        comparison.append({"mode":mode,"valid_experiments":len(group),
          "strict_success_rate":(None if not strict else sum(strict)/len(strict)),
          "turned_deg_mean":(None if not turned else float(np.mean(turned)))})
    with (root/"protocol_comparison.csv").open("w",newline="",encoding="utf-8") as f:
        fields=("mode","valid_experiments","strict_success_rate","turned_deg_mean")
        w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows(comparison)
    return rows
def main(argv=None):
    p=argparse.ArgumentParser();p.add_argument("batch_root")
    a=p.parse_args(argv);root=Path(a.batch_root)
    manifest=_load_json(root/"batch_manifest.json")
    if not manifest or not isinstance(manifest.get("entries"),list):
        raise ValueError("batch_manifest.json with entries is required")
    analyze_batch(root,manifest["entries"]);return 0
if __name__=="__main__":raise SystemExit(main())
