"""Policy-rollout evaluation that is independent of expert phase state."""
from __future__ import annotations

from collections.abc import Mapping

import numpy as np

from force_bench.geometry import world_T
from .allen_key_events import detect_allen_key_events


MM = 1.0e-3


def nonfinite_report_metrics(value, path="$"):
    """Return paths for genuine non-finite numeric report values."""
    found = []
    if isinstance(value, Mapping):
        for key, item in value.items():
            found.extend(nonfinite_report_metrics(item, f"{path}.{key}"))
    elif isinstance(value, (list, tuple)):
        for index, item in enumerate(value):
            found.extend(nonfinite_report_metrics(item, f"{path}[{index}]"))
    elif isinstance(value, np.ndarray):
        if np.issubdtype(value.dtype, np.number):
            for index in np.argwhere(~np.isfinite(value)):
                suffix = "".join(f"[{int(part)}]" for part in index)
                found.append((f"{path}{suffix}", value[tuple(index)].item()))
    elif isinstance(value, (float, np.floating)) and not np.isfinite(value):
        found.append((path, float(value)))
    return found


def validate_evaluation_report(report):
    """Reject physical/calculation NaN/Inf with precise field paths."""
    invalid = nonfinite_report_metrics(report)
    if invalid:
        detail = ", ".join(f"{path}={value!r}" for path, value in invalid)
        raise ValueError(
            "evaluation report contains non-finite physical metrics: " + detail)
    return report



def classify_required_evidence(required, checks, integrity, unsupported=()):
    """Return strict tri-state without promoting missing evidence to failure/pass."""
    def entry(name):
        return checks[name] if name in checks else integrity.get(name)
    measured=[name for name in required
              if entry(name) is not None
              and isinstance(entry(name).get("pass"),bool)]
    failed=[name for name in measured if entry(name)["pass"] is False]
    missing=[name for name in required if name not in measured]
    reasons=list(unsupported)+[
        f"{name}: required check not measured" for name in missing]
    reasons=list(dict.fromkeys(reasons))
    strict=False if failed else None if reasons else True
    return strict,measured,failed,reasons

def _allen_runtime_report(runtime, timestamp, evaluation_context="partial"):
    """Conservative Appendix QA over frozen main-policy 60 Hz evidence.

    partial reports retain measured failures but never claim a complete strict
    verdict. final reports apply the strict True/False/None evidence contract.
    """
    evaluation_context=str(evaluation_context)
    if evaluation_context not in ("partial","final"):
        raise ValueError("evaluation_context must be partial or final")
    rows=runtime.main_history()
    if not rows:
        return {"status":"unvalidated","success":None,"strict_success":None,
                "physical_success":None,"source":"allen_key_policy_runtime",
                "evaluation_context":evaluation_context,
                "evaluation_finalized":evaluation_context=="final",
                "task_complete":False,
                "unsupported_checks":["no 60 Hz policy physics evidence"],
                "reason":"policy physics produced no frames"}
    th=runtime.thresholds
    t=np.asarray([row.timestamp for row in rows],float)
    q=np.degrees([row.screw_angle_rad for row in rows])
    z=np.asarray([row.screw_head_rise_m for row in rows],float)
    tau=np.abs([row.drive_torque_Nm for row in rows])
    pads=np.asarray([row.pad_forces_N for row in rows],float)
    inserted=np.asarray([row.inserted for row in rows],bool)
    seated=np.asarray([row.seated for row in rows],bool)
    table=np.asarray([row.key_table_force_N for row in rows],float)
    table_z=np.asarray([row.key_table_vertical_N for row in rows],float)
    block=np.asarray([row.key_block_force_N for row in rows],float)
    key_screw=np.asarray([row.key_screw_force_N for row in rows],float)
    robot_key=np.asarray([row.robot_key_force_N for row in rows],float)
    robot_screw=np.asarray([row.robot_screw_force_N for row in rows],float)
    com_z=np.asarray([row.tool_com_z_m for row in rows],float)
    events=detect_allen_key_events(
        rows,in_hand=runtime.in_hand,contact_free_N=th.contact_free_N,
        head_top_z_m=runtime.head_top_z_m,
        stop_speed_m_s=th.stop_speed_m_s,
        stop_duration_s=th.stop_duration_s,fps=runtime.rig.fps,
        release_finger_dof_m=th.release_finger_dof_m,
        tool_stop_speed_m_s=th.tool_stop_speed_m_s)
    checks={}
    unsupported=list(events["unsupported"])
    not_applicable=[]

    def window_mask(name):
        bounds=events["windows"].get(name)
        mask=np.zeros(len(rows),bool)
        if bounds is not None:
            mask[int(bounds[0]):int(bounds[1])]=True
        return mask

    held=events["masks"]["held"]
    air_held=events["masks"]["air_held"]
    if runtime.in_hand:
        both=(float(np.mean((pads[held,0]>0.5)&(pads[held,1]>0.5)))
              if held.any() else None)
        air_contact=(float(table[air_held].max()) if air_held.any() else None)
        checks["picked_up_from_table"]={
            "pass":bool(both is not None and air_contact is not None
                        and both>0.98 and air_contact<0.01),
            "start_mode":"free_tool_in_hand",
            "both_pads_loaded_fraction_while_held":both,
            "table_contact_in_air_max_N":air_contact}
        if both is None or air_contact is None:
            checks["picked_up_from_table"]["pass"]=None
            unsupported.append("picked_up_from_table: holding window unavailable")
    else:
        start=t<=t[0]+0.2
        both=(float(np.mean((pads[held,0]>0.5)&(pads[held,1]>0.5)))
              if held.any() else None)
        air_contact=(float(table[air_held].max()) if air_held.any() else None)
        rise=float((com_z.max()-com_z[0])/MM)
        checks["picked_up_from_table"]={
            "pass":bool(start.any() and both is not None
                        and air_contact is not None
                        and abs(float(table_z[start].mean())-runtime.key_weight_N)
                            <0.3*runtime.key_weight_N
                        and rise>50.0 and both>0.98 and air_contact<0.01),
            "table_support_at_start_N":(
                float(table_z[start].mean()) if start.any() else None),
            "key_weight_N":runtime.key_weight_N,"lift_mm":rise,
            "both_pads_loaded_fraction_while_held":both,
            "table_contact_in_air_max_N":air_contact}
        if both is None or air_contact is None:
            checks["picked_up_from_table"]["pass"]=None
            unsupported.append("picked_up_from_table: pickup/holding window unavailable")

    turned=float(q[-1]-q[0])
    seating=seated&inserted
    peak_seat=(float(tau[seating].max()) if seating.any() else None)
    checks["screw_tightened"]={
        "pass":bool(seated.any() and q[-1]>=-1.0 and turned>=th.turn_min_deg
                    and abs(z[-1])<th.head_rise_tolerance_m
                    and peak_seat is not None
                    and peak_seat>=th.drive_torque_min_Nm),
        "turned_deg":turned,"turned_min_deg":th.turn_min_deg,
        "final_angle_deg":float(q[-1]),"head_rise_mm":float(z[-1]/MM),
        "seating_drive_torque_mNm":(
            None if peak_seat is None else peak_seat*1000.0),
        "seating_drive_torque_status":(
            "measured" if peak_seat is not None else "not_measured"),
        "seating_sample_count":int(seating.sum()),
        "seating_torque_min_mNm":th.drive_torque_min_Nm*1000.0}
    if peak_seat is None:
        checks["screw_tightened"]["pass"]=None
        unsupported.append("screw_tightened: seating torque not measured")

    if runtime._probe_complete:
        moves={row["name"]:row["max_rotation_deg"]
               for row in runtime._probe_windows}
        probe_pass=all(0.0<=moves.get(name,-1.0)<th.probe_max_rotation_deg
                       for name in ("loosen_way","tighten_way"))
        checks["stationary_under_small_torque"]={
            "pass":bool(probe_pass),"max_rotation_deg":moves,
            "probe_torque_mNm":th.probe_torque_Nm*1000.0,
            "threshold_deg":th.probe_max_rotation_deg}
    else:
        unsupported.append(
            "stationary_under_small_torque: post-policy two-way probe not run")

    driving=inserted&(tau>=th.drive_contact_min_Nm)
    pads_on=(float(np.mean((pads[driving,0]>0.5)&(pads[driving,1]>0.5)))
             if driving.any() else None)
    head_top=np.asarray([
        runtime.head_top_z_m+row.screw_head_rise_m for row in rows])
    out=np.asarray([
        row.key_end_world[2] for row in rows])>head_top+0.5*MM
    rot_out=float(np.abs(np.diff(q))[out[1:]&out[:-1]].sum())
    checks["turned_by_the_tool_in_hand"]={
        "pass":bool(driving.any() and pads_on is not None and pads_on>0.98
                    and float(tau.max())>th.drive_contact_min_Nm
                    and float(robot_screw.max())<th.contact_free_N
                    and rot_out<2.0),
        "both_pads_loaded_fraction_while_driving":pads_on,
        "peak_drive_torque_mNm":float(tau.max()*1000.0),
        "robot_screw_contact_max_N":float(robot_screw.max()),
        "screw_rotation_with_key_out_deg":rot_out}

    checks["no_cam_out"]={
        "pass":bool(inserted.any()
                    and max(row.flats_error_deg for row in rows if row.inserted)
                        <th.flats_error_deg
                    and max(row.radial_error_m for row in rows if row.inserted)
                        <th.radial_error_m),
        "key_vs_recess_flats_max_deg":(
            max(row.flats_error_deg for row in rows if row.inserted)
            if inserted.any() else None),
        "key_end_off_axis_max_mm":(
            max(row.radial_error_m for row in rows if row.inserted)/MM
            if inserted.any() else None),
        "threshold_deg":th.flats_error_deg,
        "threshold_radial_mm":th.radial_error_m/MM}

    extract=events["events"]["final_extraction_candidate"]["index"]
    post_extract=window_mask("post_extract")
    clearance=(None if extract is None else float(
        (rows[extract].key_end_world[2]
         -(runtime.head_top_z_m+rows[extract].screw_head_rise_m))/MM))
    final_distance=float(np.linalg.norm(
        rows[-1].key_end_world[:2]-runtime.screw_xy)/MM)
    checks["key_off_screw"]={
        "pass":bool(extract is not None and post_extract.any()
                    and clearance is not None and clearance>10.0
                    and float(key_screw[post_extract].max())<th.contact_free_N
                    and final_distance>30.0),
        "key_screw_contact_after_extract_max_N":(
            float(key_screw[post_extract].max())
            if post_extract.any() else None),
        "key_end_above_head_after_extract_mm":clearance,
        "key_end_above_head_status":(
            "measured" if clearance is not None else "not_measured"),
        "post_extract_sample_count":int(post_extract.sum()),
        "key_end_distance_from_screw_axis_final_mm":final_distance}
    if extract is None:
        checks["key_off_screw"]["pass"]=None
        unsupported.append("key_off_screw: final extraction not measured")

    release=events["events"]["tool_release"]["index"]
    placed=window_mask("placed_and_still")
    release_height=(None if release is None else float(
        (rows[release].key_lowest_z_m-runtime.geometry.table_z_m)/MM))
    reference=runtime.return_reference_world
    final_position=rows[-1].tool_world[:3,3]
    displacement=(None if reference is None else float(
        np.linalg.norm(final_position[:2]-reference[:2])/MM))
    support=(float(table_z[placed].mean()) if placed.any() else None)
    max_tool_speed=(float(max(row.tool_linear_speed_m_s
                              for row,use in zip(rows,placed) if use))
                    if placed.any() else None)
    flat=(float(min(row.key_flat_cos for row,use in zip(rows,placed) if use))
          if placed.any() else None)
    lowest=(float(min(
        row.key_lowest_z_m-runtime.geometry.table_z_m
        for row,use in zip(rows,placed) if use)) if placed.any() else None)
    block_contact=(float(block[placed].max()) if placed.any() else None)
    screw_contact=(float(key_screw[placed].max()) if placed.any() else None)
    return_subconditions={
        "placement_window":{
            "pass":True if placed.any() else None,
            "status":"measured" if placed.any() else "not_measured"},
        "set_down_height":{
            "pass":None if release_height is None else release_height<=2.0,
            "status":"measured" if release_height is not None else "not_measured",
            "value_mm":release_height,"threshold_max_mm":2.0},
        "table_support":{
            "pass":None if support is None else
                abs(support-runtime.key_weight_N)<0.25*runtime.key_weight_N,
            "status":"measured" if support is not None else "not_measured",
            "value_N":support,"reference_N":runtime.key_weight_N,
            "tolerance_N":0.25*runtime.key_weight_N},
        "flat_on_table":{
            "pass":None if flat is None else flat>0.97,
            "status":"measured" if flat is not None else "not_measured",
            "value_cos":flat,"threshold_min_cos":0.97},
        "lowest_point_at_table":{
            "pass":None if lowest is None else abs(lowest)<0.001,
            "status":"measured" if lowest is not None else "not_measured",
            "value_mm":None if lowest is None else lowest/MM,
            "threshold_abs_max_mm":1.0},
        "return_distance":{
            "pass":None if displacement is None else displacement<30.0,
            "status":"measured" if displacement is not None else "not_measured",
            "value_mm":displacement,"threshold_max_mm":30.0},
        "tool_stopped":{
            "pass":None if max_tool_speed is None else max_tool_speed<0.002,
            "status":"measured" if max_tool_speed is not None else "not_measured",
            "value_mm_s":(
                None if max_tool_speed is None else max_tool_speed/MM),
            "threshold_max_mm_s":2.0},
        "block_contact_free":{
            "pass":None if block_contact is None else block_contact<0.01,
            "status":"measured" if block_contact is not None else "not_measured",
            "value_N":block_contact,"threshold_max_N":0.01},
        "screw_contact_free":{
            "pass":None if screw_contact is None else screw_contact<0.01,
            "status":"measured" if screw_contact is not None else "not_measured",
            "value_N":screw_contact,"threshold_max_N":0.01}}
    return_values=[
        item["pass"] for item in return_subconditions.values()]
    return_pass=(None if any(value is None for value in return_values)
                 else bool(all(return_values)))
    failed_return=[
        name for name,item in return_subconditions.items()
        if item["pass"] is False]
    checks["key_returned_to_table"]={
        "pass":return_pass,
        "set_down_height_mm":release_height,"set_down_max_mm":2.0,
        "table_support_final_N":support,"key_weight_N":runtime.key_weight_N,
        "distance_from_start_mm":displacement,
        "return_reference_world_m":(
            None if reference is None else np.asarray(reference,float).tolist()),
        "return_reference_source":runtime.return_reference_source,
        "final_tool_position_world_m":final_position.tolist(),
        "distance_from_reference_mm":displacement,
        "distance_threshold_mm":30.0,
        "key_speed_final_mm_s":(
            None if max_tool_speed is None else max_tool_speed/MM),
        "subconditions":return_subconditions,
        "failed_subconditions":failed_return}
    if return_pass is None:
        unsupported.append(
            "key_returned_to_table: return reference or stable placement evidence missing")

    clear=window_mask("post_release_clear")
    retreat=(None if runtime._release_tcp is None else float(np.linalg.norm(
        rows[-1].tcp_world[:3,3]-runtime._release_tcp)))
    contact_after=(float((robot_key+robot_screw)[clear].max())
                   if clear.any() else None)
    checks["released_and_clear"]={
        "pass":bool(release is not None and clear.any() and retreat is not None
                    and retreat>=th.retreat_min_m
                    and contact_after<th.contact_free_N),
        "tcp_moved_from_release_mm":(
            None if retreat is None else retreat/MM),
        "min_move_mm":th.retreat_min_m/MM,
        "robot_contact_clear_window_max_N":contact_after,
        "robot_contact_after_release_max_N":contact_after,
        "robot_contact_after_release_status":(
            "measured" if contact_after is not None else "not_measured"),
        "post_release_sample_count":int(clear.sum())}
    if not clear.any() or retreat is None:
        checks["released_and_clear"]["pass"]=None
        unsupported.append("released_and_clear: clear/still window unavailable")

    still_index=events["events"]["placed_and_still_start"]["index"]
    settle_frames=int(round(th.stop_duration_s*runtime.rig.fps))
    speed_start=(None if still_index is None else still_index+settle_frames)
    body=np.asarray(runtime.body_q_history[:len(rows)])
    arm=[i for i,label in enumerate(runtime.rig.model.body_label)
         if str(label).startswith("fr3/")]
    if (speed_start is not None and speed_start<len(rows)
            and len(arm) and len(rows)-speed_start>1):
        delta=np.diff(body[speed_start:,arm,:3],axis=0)
        max_speed=float(np.linalg.norm(delta,axis=-1).max()*runtime.rig.fps)
    else:
        max_speed=None
    checks["robot_stopped"]={
        "pass":bool(max_speed is not None and max_speed<th.stop_speed_m_s),
        "max_link_speed_final_window_m_s":max_speed,
        "threshold_m_s":th.stop_speed_m_s,
        "body_qd_continuous_still_s":(
            0.0 if runtime._still_since is None
            else rows[-1].timestamp-runtime._still_since)}
    if max_speed is None:
        checks["robot_stopped"]["pass"]=None
        unsupported.append("robot_stopped: finite-difference stable window unavailable")

    geometry=runtime._geometry_report
    required_geometry=("finite","velocity_spikes","penetration",
                       "workspace_envelope")
    required_pairs=(
        "allen_key->screw","screw->allen_key",
        "allen_key->block_top","allen_key->block_bottom",
        "allen_key->table_top","fr3_leftfinger_pad->key_leg",
        "fr3_rightfinger_pad->key_leg")
    if geometry is None:
        unsupported.extend([f"{name}: geometry report missing"
                            for name in required_geometry])
    else:
        for name in required_geometry:
            if name not in geometry:
                unsupported.append(f"{name}: geometry report missing")
        pairs=geometry.get("penetration",{}).get("pairs",{})
        for name in required_pairs:
            if name not in pairs:
                unsupported.append(f"penetration pair {name}: missing")

    if geometry is not None:
        gel_checks,gel_unsupported,gel_not_applicable=(
            runtime.gel_integrity_checks(held))
    elif getattr(runtime.rig,"gel_sensors",{}):
        gel_checks,gel_not_applicable={},[]
        gel_unsupported=[
            "GelSight integrity gates require explicit strict geometry evaluation"]
    else:
        gel_checks,gel_unsupported={},[]
        gel_not_applicable=[
            "gel_pads_loaded","gel_coulomb_bounded","gel_probe_crosscheck"]
    unsupported.extend(gel_unsupported)
    not_applicable.extend(gel_not_applicable)
    integrity=dict(geometry or {})
    integrity.update(gel_checks)
    required_task=(
        "picked_up_from_table","screw_tightened",
        "stationary_under_small_torque","turned_by_the_tool_in_hand",
        "no_cam_out","key_off_screw","key_returned_to_table",
        "released_and_clear","robot_stopped")
    required_integrity=list(required_geometry)
    if getattr(runtime.rig,"gel_sensors",{}):
        required_integrity.extend(
            ("gel_pads_loaded","gel_coulomb_bounded","gel_probe_crosscheck"))
    required=list(required_task)+required_integrity
    classified_strict,measured,failed,unsupported=classify_required_evidence(
        required,checks,integrity,unsupported)
    strict=(classified_strict if evaluation_context=="final" else None)
    physical_subset=(
        "screw_tightened","turned_by_the_tool_in_hand","no_cam_out",
        "key_off_screw","released_and_clear","robot_stopped")
    physical=bool(all(checks[name]["pass"] for name in physical_subset))
    policy_frames=len(rows)
    probe_frames=len(runtime.history)-policy_frames
    policy_duration=(0.0 if not rows else float(rows[-1].timestamp))
    probe_duration=(0.0 if probe_frames==0 else
                    float(runtime.history[-1].timestamp-rows[-1].timestamp))
    return {
        "evaluation_protocol_version":"allen_key_policy_qa_v2_event_windows",
        "evaluation_context":evaluation_context,
        "evaluation_finalized":bool(evaluation_context=="final"),
        "task_complete":bool(
            evaluation_context=="final"
            and all(checks[name]["pass"] is True for name in required_task)),
        "classified_final_strict_success":classified_strict,
        "strict_equivalence_status":"pending_runtime_comparison",
        "status":("partial" if evaluation_context=="partial" else
                  "strict_pass" if strict is True else
                  "strict_fail" if strict is False else
                  "physical_pass" if physical else "physical_fail"),
        "success":strict,"strict_success":strict,
        "physical_success":physical,
        "source":"allen_key_policy_runtime_60hz",
        "timestamp":float(timestamp),"checks":checks,
        "physics_checks":integrity,
        "detected_events":events["events"],
        "evaluation_windows":events["windows"],
        "required_checks":required,"measured_checks":measured,
        "failed_checks":failed,"unsupported_checks":unsupported,
        "not_applicable_checks":not_applicable,
        "policy_physics_steps":policy_frames,
        "policy_sim_duration_s":policy_duration,
        "probe_physics_steps":probe_frames,
        "probe_sim_duration_s":probe_duration,
        "policy_end_state":{
            "timestamp":runtime.policy_end_timestamp,
            "screw_angle_rad":(
                None if runtime.policy_end_state is None
                else runtime.policy_end_state.screw_angle_rad),
            "screw_head_rise_m":(
                None if runtime.policy_end_state is None
                else runtime.policy_end_state.screw_head_rise_m)},
        "probe_result":list(runtime._probe_windows),
        "probe_preconditions":runtime._probe_preconditions,
        "probe_end_state":(
            None if not runtime.history else {
                "timestamp":runtime.history[-1].timestamp,
                "screw_angle_rad":runtime.history[-1].screw_angle_rad,
                "screw_head_rise_m":runtime.history[-1].screw_head_rise_m}),
        "events_log":list(runtime.events),
        "reason":(
            "all measured required task and integrity checks passed"
            if strict is True else
            "one or more measured required checks failed"
            if strict is False else
            "required strict evidence is incomplete")}

class AllenKeyPolicyEvaluator:
    """Conservative physical evaluator; never promotes its subset to paper QA."""

    def __init__(self):
        self.reset()

    def reset(self, scene=None, rig=None, timestamp=0.0):
        self.previous_t = None
        self.previous_arm_positions = None
        self.still_since = None
        self.had_closed_grasp = False
        self.release_tcp = None

    @staticmethod
    def _tcp_world(rig, spec):
        pose = rig.s0.body_q.numpy()[int(spec["link7_body_index"])]
        return (world_T(pose) @ np.asarray(spec["T_link7_tcp"], float))[:3, 3]

    def __call__(self, scene, rig, timestamp):
        runtime = getattr(rig, "policy_physics", None)
        if runtime is not None and runtime.enabled:
            return _allen_runtime_report(
                runtime,timestamp,
                getattr(runtime,"evaluation_context","partial"))
        spec = getattr(rig, "policy_qa_spec", None)
        if not spec or spec.get("kind") != "allen_key":
            return {"status": "unvalidated", "success": None,
                    "strict_success": None, "physical_success": None,
                    "source": "unavailable", "unsupported_checks": [],
                    "reason": "scene has no Allen-key state QA definition"}

        state_q = rig.s0.joint_q.numpy()
        angle_deg = float(np.degrees(state_q[int(spec["screw_q_index"])]))
        rise_mm = float(state_q[int(spec["screw_z_index"])] / 0.001)
        mode, start_deg = spec["mode"], float(spec["start_deg"])
        checks = {}
        if mode == "tighten":
            turned = angle_deg - start_deg
            checks.update(
                angle_at_seat={"pass": angle_deg >= -1.0, "value_deg": angle_deg,
                               "threshold_deg": -1.0},
                head_seated={"pass": abs(rise_mm) < 0.2, "value_mm": rise_mm,
                             "max_abs_mm": 0.2},
                minimum_turn={"pass": turned >= spec["turn_min_deg"],
                              "value_deg": turned,
                              "threshold_deg": spec["turn_min_deg"]})
            unsupported = ["seating torque >= 0.8 * TAU_TIGHT",
                           "stationary under two post-retreat probe torques"]
        else:
            backed = start_deg - angle_deg
            expected = 0.8 * spec["lead_mm_per_rad"] * np.radians(backed)
            checks.update(
                minimum_backoff={"pass": backed >= spec["loosen_min_deg"],
                                 "value_deg": backed,
                                 "threshold_deg": spec["loosen_min_deg"]},
                thread_rise={"pass": rise_mm >= expected, "value_mm": rise_mm,
                             "minimum_expected_mm": expected})
            unsupported = ["preload release and peak drive torque > initial preload",
                           "free rotation under two post-retreat probe torques"]

        fingers = state_q[7:9]
        closed = bool(np.max(fingers) <= float(spec["closed_finger_dof_m"]) + 0.001)
        self.had_closed_grasp |= closed
        released = bool(self.had_closed_grasp and
                        np.min(fingers) >= float(spec["open_finger_dof_m"]) - 0.001)
        tcp = self._tcp_world(rig, spec)
        if released and self.release_tcp is None:
            self.release_tcp = tcp.copy()
        retreat = (0.0 if self.release_tcp is None
                   else float(np.linalg.norm(tcp - self.release_tcp)))
        checks["tool_released"] = {"pass": released, "finger_dof_m": fingers.tolist(),
                                    "open_target_m": spec["open_finger_dof_m"]}
        checks["robot_retreat"] = {"pass": retreat >= spec["retreat_min_m"],
                                    "value_m": retreat,
                                    "threshold_m": spec["retreat_min_m"]}

        labels = [str(label) for label in rig.model.body_label]
        arm_indices = [i for i, label in enumerate(labels) if label.startswith("fr3/")]
        arm_positions = rig.s0.body_q.numpy()[arm_indices, :3]
        speed = np.inf
        if self.previous_t is not None and timestamp > self.previous_t:
            speed = float(np.linalg.norm(arm_positions - self.previous_arm_positions,
                                         axis=1).max() / (timestamp - self.previous_t))
        if speed < spec["robot_stop_speed_m_s"]:
            self.still_since = timestamp if self.still_since is None else self.still_since
        else:
            self.still_since = None
        still_s = 0.0 if self.still_since is None else float(timestamp - self.still_since)
        checks["robot_stopped"] = {
            "pass": still_s >= spec["robot_stop_duration_s"],
            "max_link_speed_m_s": None if not np.isfinite(speed) else speed,
            "threshold_m_s": spec["robot_stop_speed_m_s"],
            "stationary_duration_s": still_s,
            "required_duration_s": spec["robot_stop_duration_s"]}
        self.previous_t = float(timestamp)
        self.previous_arm_positions = arm_positions.copy()

        unsupported += ["key/screw and robot contact histories after extraction",
                        "key returned to table with support, pose and rest checks",
                        "tool-in-hand, no-cam-out and direct-contact rollout histories"]
        physical = bool(all(value["pass"] for value in checks.values()))
        return {"status": "physical_pass" if physical else "physical_fail",
                "success": None, "strict_success": None,
                "physical_success": physical,
                "source": "independent_physical_state",
                "task_mode": mode, "timestamp": float(timestamp), "checks": checks,
                "unsupported_checks": unsupported,
                "reason": ("physical state subset passed; this is not appendix success"
                           if physical else "one or more independent physical checks failed")}


class CardRetrievalPolicyEvaluator:
    """Online-measurable subset of the original retrieve-card appendix QA.

    The original verdict also audits rollout contact histories.  Those checks
    are not inferred here, so ``strict_success`` and ``success`` deliberately
    remain ``None`` even when the physical state subset passes.
    """
    def reset(self, scene=None, rig=None, timestamp=0.0):
        self.initial = None
        self.release_link_position = None
        self.had_closed_grasp = False
        if rig is not None:
            labels = [str(value) for value in rig.model.body_label]
            required = ("card_picked", "card_a", "card_b", "card_c")
            if all(label in labels for label in required):
                body_q = rig.s0.body_q.numpy()
                self.initial = {label: body_q[labels.index(label)].copy()
                                for label in required}

    @staticmethod
    def _rotation(quaternion):
        x, y, z, w = quaternion
        return np.array([[1 - 2*(y*y + z*z), 2*(x*y - z*w), 2*(x*z + y*w)],
                         [2*(x*y + z*w), 1 - 2*(x*x + z*z), 2*(y*z - x*w)],
                         [2*(x*z - y*w), 2*(y*z + x*w), 1 - 2*(x*x + y*y)]])

    def __call__(self, scene, rig, timestamp):
        labels = [str(value) for value in rig.model.body_label]
        required = ("card_picked", "card_a", "card_b", "card_c")
        if self.initial is None or not all(label in labels for label in required):
            return {"status": "unvalidated", "success": None, "strict_success": None,
                    "physical_success": None, "source": "unavailable",
                    "unsupported_checks": ["card bodies unavailable"],
                    "reason": "scene does not expose card retrieval state"}
        from force_bench.tasks import card_pick
        body_q = rig.s0.body_q.numpy()
        picked = body_q[labels.index("card_picked")]
        normal = self._rotation(picked[3:7])[:, 0]
        card_ok = bool(abs(float(normal[2])) > 0.95 and picked[2] < 0.004 and picked[0] > 0.0)
        deck = {}
        deck_ok = True
        for label in ("card_a", "card_b", "card_c"):
            pose, initial = body_q[labels.index(label)], self.initial[label]
            displacement = float(np.linalg.norm(pose[:3] - initial[:3]))
            n0 = self._rotation(initial[3:7])[:, 0]
            n1 = self._rotation(pose[3:7])[:, 0]
            tilt = float(np.degrees(np.arccos(np.clip(abs(n0 @ n1), -1, 1))))
            in_slot = bool(card_pick.SLOT_X[0] - 0.01 < pose[0] < card_pick.SLOT_X[1] + 0.01)
            passed = displacement < 0.005 and tilt < 3.0 and in_slot
            deck[label] = {"pass": bool(passed), "displacement_m": displacement,
                           "tilt_deg": tilt, "in_slot": in_slot}
            deck_ok &= passed
        fingers = rig.s0.joint_q.numpy()[7:9]
        self.had_closed_grasp |= bool(np.max(fingers) <= 0.025)
        released = bool(self.had_closed_grasp and np.min(fingers) >= 0.039)
        # Original OPEN_W=0.04 m, with the same 1 mm release tolerance used
        # by the independent Allen-key evaluator.
        link = body_q[labels.index("fr3/fr3_link7"), :3]
        if released and self.release_link_position is None:
            self.release_link_position = link.copy()
        retreat = (0.0 if self.release_link_position is None else
                   float(np.linalg.norm(link - self.release_link_position)))
        checks = {
            "single_card_on_table": {"pass": card_ok,
                                     "card_position_m": picked[:3].tolist()},
            "deck_remains_neat": {"pass": bool(deck_ok), "cards": deck,
                                  "max_displacement_m": 0.005, "max_tilt_deg": 3.0},
            "released": {"pass": released, "finger_dof_m": fingers.tolist()},
            "robot_retreat": {"pass": retreat >= 0.05, "value_m": retreat,
                              "threshold_m": 0.05}}
        physical = bool(all(value["pass"] for value in checks.values()))
        return {"status": "physical_pass" if physical else "physical_fail",
                "success": None, "strict_success": None, "physical_success": physical,
                "source": "independent_physical_state", "timestamp": float(timestamp),
                "checks": checks,
                "unsupported_checks": [
                    "post-release robot/object contact history",
                    "complete rollout no-cam-out and direct-contact integrity histories"],
                "reason": ("physical state subset passed; not original appendix QA"
                           if physical else "one or more physical checks failed")}


_compat_evaluator = AllenKeyPolicyEvaluator()


def allen_key_state_evaluation(scene, rig, timestamp):
    """Backward-compatible function wrapper; new environments own an instance."""
    return _compat_evaluator(scene, rig, timestamp)
