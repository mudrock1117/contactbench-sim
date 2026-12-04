"""Post-hoc Allen-key policy event detection from measured 60 Hz evidence.

These events are evaluator-only.  They are never exposed to observations or
control and intentionally do not reuse expert phase names or timings.
"""
from __future__ import annotations

from dataclasses import dataclass
import numpy as np


@dataclass(frozen=True)
class PhysicalEvent:
    index: int | None
    timestamp: float | None
    status: str
    evidence: dict

    def as_dict(self):
        return {
            "index": self.index, "timestamp": self.timestamp,
            "status": self.status, "evidence": self.evidence}


def _event(rows, index, status, **evidence):
    if index is None:
        return PhysicalEvent(None, None, status, evidence)
    return PhysicalEvent(
        int(index), float(rows[int(index)].timestamp), status, evidence)


def _first_stable(mask, frames):
    mask=np.asarray(mask,bool)
    frames=max(1,int(frames))
    if len(mask)<frames:
        return None
    hit=np.convolve(mask.astype(np.int16),np.ones(frames,dtype=np.int16),
                    mode="valid")
    found=np.flatnonzero(hit==frames)
    return int(found[0]) if len(found) else None


def detect_allen_key_events(rows, *, in_hand, contact_free_N,
                            head_top_z_m, stop_speed_m_s,
                            stop_duration_s, fps,
                            release_finger_dof_m=0.039,
                            tool_stop_speed_m_s=0.002):
    """Identify evaluator windows using only measured physical history.

    Three consecutive frames debounce contact events (50 ms at 60 Hz).  This
    is an event-identification rule, not a relaxed task-success threshold.
    """
    rows=list(rows)
    if not rows:
        return {"events": {}, "windows": {}, "unsupported": ["empty history"]}
    pads=np.asarray([row.pad_forces_N for row in rows],float)
    table=np.asarray([row.key_table_force_N for row in rows],float)
    inserted=np.asarray([row.inserted for row in rows],bool)
    key_screw=np.asarray([row.key_screw_force_N for row in rows],float)
    clearance=np.asarray([
        row.key_end_world[2]-(float(head_top_z_m)+row.screw_head_rise_m)
        for row in rows],float)
    bilateral=(pads[:,0]>0.5)&(pads[:,1]>0.5)
    stable_frames=max(3,int(round(0.05*float(fps))))
    grasp=_first_stable(bilateral,stable_frames)
    release=None
    if grasp is not None:
        fingers=np.asarray([row.finger_dof_m for row in rows],float)
        candidates=np.flatnonzero(
            (np.arange(len(rows))>grasp)
            &(np.min(fingers,axis=1)>=float(release_finger_dof_m)))
        release=int(candidates[0]) if len(candidates) else None
    first_air=_first_stable(table<0.01,stable_frames)
    last_inserted=(int(np.flatnonzero(inserted)[-1])
                   if inserted.any() else None)
    extract_tail=(last_inserted+1 if last_inserted is not None
                  and last_inserted+1<len(rows) else None)
    final_extract=None
    if extract_tail is not None:
        # It is final only because no later inserted sample exists.  Height
        # and sustained no-contact are checked by the evaluator.
        complete=(
            (key_screw[extract_tail:]<float(contact_free_N))
            &(clearance[extract_tail:]>0.010))
        local=_first_stable(complete,stable_frames)
        if local is not None:
            final_extract=extract_tail+local
    still_frames=max(2,int(round(float(stop_duration_s)*float(fps))))
    stable=np.asarray([
        row.robot_max_link_speed_m_s<float(stop_speed_m_s)
        and row.tool_linear_speed_m_s<float(tool_stop_speed_m_s)
        for row in rows],bool)
    local=(None if release is None else
           _first_stable(stable[release:],still_frames))
    placed_still=(release+local
                  if release is not None and local is not None else None)
    held_stop=release if release is not None else len(rows)
    held=(np.arange(len(rows))>=(
        grasp if grasp is not None else len(rows)))&(np.arange(len(rows))<held_stop)
    air_held=held&(table<0.01)
    windows={
        "held":[int(np.flatnonzero(held)[0]),int(np.flatnonzero(held)[-1])+1]
               if held.any() else None,
        "air_held":[int(np.flatnonzero(air_held)[0]),
                    int(np.flatnonzero(air_held)[-1])+1]
                   if air_held.any() else None,
        "post_extract":[final_extract,len(rows)]
                       if final_extract is not None else None,
        "placed_and_still":[placed_still,len(rows)]
                           if placed_still is not None else None,
        "post_release_clear":[placed_still,len(rows)]
                             if placed_still is not None else None}
    events={
        "stable_bilateral_grasp":_event(
            rows,grasp,"measured" if grasp is not None else "not_measured",
            consecutive_frames=stable_frames),
        "tool_off_table":_event(
            rows,first_air,"measured" if first_air is not None else "not_measured",
            consecutive_frames=stable_frames),
        "last_valid_insertion":_event(
            rows,last_inserted,"measured" if last_inserted is not None else "not_measured"),
        "final_extraction_candidate":_event(
            rows,final_extract,"measured" if final_extract is not None else
            ("incomplete" if last_inserted is not None else "not_measured"),
            consecutive_contact_free_frames=stable_frames,
            minimum_clearance_mm=10.0,
            note="sustained contact-free clearance above the moving screw head"),
        "tool_release":_event(
            rows,release,"measured" if release is not None else "not_measured",
            finger_dof_threshold_m=float(release_finger_dof_m),
            gripper_width_threshold_m=2.0*float(release_finger_dof_m),
            coordinate="mounted task per-finger joint DOF"),
        "placed_and_still_start":_event(
            rows,placed_still,"measured" if placed_still is not None else
            "not_measured",consecutive_frames=still_frames)}
    unsupported=[]
    if grasp is None: unsupported.append("stable bilateral grasp event")
    if release is None: unsupported.append("tool release event")
    if final_extract is None: unsupported.append("final extraction event")
    if placed_still is None: unsupported.append("placed and still event")
    return {
        "events":{name:event.as_dict() for name,event in events.items()},
        "windows":windows,"unsupported":unsupported,
        "masks":{"held":held,"air_held":air_held},
        "diagnostics":{"clearance_world_z_m":clearance.tolist(),
                       "in_hand_start":bool(in_hand)}}
