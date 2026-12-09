"""Explicit Allen-key policy physics and evidence, independent of expert phases."""
from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path

import numpy as np

from force_bench.geometry import world_T


MM = 1.0e-3


@dataclass(frozen=True)
class AllenKeyPolicyThresholds:
    turn_min_deg: float
    seat_angle_tolerance_deg: float
    head_rise_tolerance_m: float
    drive_torque_min_Nm: float
    drive_contact_min_Nm: float
    contact_free_N: float
    insertion_depth_m: float
    radial_error_m: float
    flats_error_deg: float
    preload_fraction: float
    preload_min_Nm: float
    preload_max_Nm: float
    preload_release_deg: float
    probe_torque_Nm: float
    probe_window_s: float
    probe_max_rotation_deg: float
    retreat_min_m: float
    stop_speed_m_s: float
    stop_duration_s: float
    release_finger_dof_m: float = 0.039
    tool_stop_speed_m_s: float = 0.002
    velocity_max_m_s: float = 2.5


@dataclass
class AllenKeyPhysicalSnapshot:
    timestamp: float
    screw_angle_rad: float
    screw_head_rise_m: float
    screw_angular_velocity_rad_s: float
    tcp_world: np.ndarray
    tool_world: np.ndarray
    tool_linear_speed_m_s: float
    pad_forces_N: tuple[float, float]
    drive_torque_Nm: float
    key_screw_force_N: float
    key_table_force_N: float
    key_table_vertical_N: float
    key_block_force_N: float
    robot_key_force_N: float
    robot_screw_force_N: float
    thread_preload_Nm: float
    thread_axial_force_N: float
    finger_stiffness: tuple[float, float]
    inserted: bool
    seated: bool
    loading: bool
    insertion_depth_m: float
    radial_error_m: float
    flats_error_deg: float
    key_end_world: np.ndarray
    key_lowest_z_m: float
    tool_com_z_m: float
    key_flat_cos: float
    finger_dof_m: tuple[float, float]
    robot_max_link_speed_m_s: float


@dataclass
class AllenKeyGeometryContext:
    key_local_mesh: object
    tip_local_mesh: object
    screw_local_mesh: object
    screw_recess_points: np.ndarray
    block_meshes: dict
    key_box_center: np.ndarray
    key_box_half: np.ndarray
    table_z_m: float
    envelope_low: np.ndarray
    envelope_high: np.ndarray


class AllenKeyPolicyRuntime:
    """Own policy-only physical mechanisms and 60 Hz QA evidence.

    The object receives explicit model indices, transforms, probes and geometry.
    It never sees or invokes the expert control callback or expert state dict.
    """

    def __init__(
        self, *, rig, thread, drive_contacts, mode, q_screw_index,
        q_carriage_index, key_body_index, link7_body_index, T_body_key,
        T_link7_tcp, key_end_local, key_vertices_local, key_center_mass_local,
        screw_xy, head_top_z_m, block_yaw_rad, key_weight_N, in_hand,
        return_reference_world, return_reference_source,
        finger_ke_base, finger_ke_scale, notify_flag, thresholds,
        geometry: AllenKeyGeometryContext,
    ):
        self.rig = rig
        self.thread = thread
        self.drive_contacts = drive_contacts
        self.mode = str(mode)
        self.q_screw_index = int(q_screw_index)
        self.q_carriage_index = int(q_carriage_index)
        self.key_body_index = int(key_body_index)
        self.link7_body_index = int(link7_body_index)
        self.T_body_key = np.asarray(T_body_key, float)
        self.T_link7_tcp = np.asarray(T_link7_tcp, float)
        self.key_end_local = np.asarray(key_end_local, float)
        self.key_vertices_local = np.asarray(key_vertices_local, float)
        self.key_center_mass_local = np.asarray(key_center_mass_local, float)
        self.screw_xy = np.asarray(screw_xy, float)
        self.head_top_z_m = float(head_top_z_m)
        self.block_yaw_rad = float(block_yaw_rad)
        self.key_weight_N = float(key_weight_N)
        self.in_hand = bool(in_hand)
        self.return_reference_world = (
            None if return_reference_world is None
            else np.asarray(return_reference_world, float).copy())
        if (self.return_reference_world is not None
                and self.return_reference_world.shape != (3,)):
            raise ValueError("return_reference_world must be a world xyz vector")
        self.return_reference_source = str(return_reference_source)
        self.finger_ke_base = np.asarray(finger_ke_base, float).copy()
        self.finger_ke_scale_target = float(finger_ke_scale)
        self.notify_flag = notify_flag
        self.thresholds = thresholds
        self.geometry = geometry
        self.enabled = False
        self.reset()

    def reset(self):
        self.history = []
        self.body_q_history = []
        self.body_qd_history = []
        self.events = []
        self.latest = None
        self._last_tool_position = None
        self._last_timestamp = None
        self._stiffness_scale = 1.0
        self._stiffness_dirty = False
        self._preload_peak_torque = 0.0
        self._preload_anchor_angle = None
        self._initial_screw_angle = None
        self._initial_tool_xy = None
        self._initial_tool_com_z = None
        self._had_bilateral_grasp = False
        self._release_timestamp = None
        self._release_tcp = None
        self._still_since = None
        self._probe_windows = []
        self._probe_active = None
        self._probe_start_angle = None
        self._probe_max_move_deg = 0.0
        self._probe_complete = False
        self._probe_preconditions = None
        self._geometry_report = None
        self._evaluation_report = None
        self._probe_geometry_report = None
        self.evaluation_context = "partial"
        self.policy_end_history_index = None
        self.policy_end_timestamp = None
        self.policy_end_state = None
        self.probe_start_history_index = None
        self.gel_solver_force_history = []

    def enable(self):
        self.enabled = True
        if self.finger_ke_scale_target > 1.0:
            if self.notify_flag is None:
                raise RuntimeError("finger stiffness scale requires a validated Newton notify flag")
            notify = getattr(self.rig.solver, "notify_model_changed", None)
            if not callable(notify):
                raise RuntimeError("active solver cannot notify joint DOF property changes")
            notify(self.notify_flag)
        self.events.append({"event": "runtime_enabled", "scale": self.finger_ke_scale_target})

    def _probe_value(self, name):
        probe = self.rig.probes[name]
        row = probe.history[-1] if probe.history else {}
        return float(row.get("force", 0.0)), np.asarray(row.get("vec", np.zeros(3)), float)

    @staticmethod
    def _wrap90(value):
        return float((float(value) + 45.0) % 90.0 - 45.0)

    def _set_stiffness_scale(self, value, reason, timestamp):
        value = float(value)
        if value == self._stiffness_scale:
            return
        gains = self.rig.model.joint_target_ke.numpy()
        gains[7:9] = self.finger_ke_base * value
        self._stiffness_dirty = True
        self.rig.model.joint_target_ke.assign(gains)
        self.rig.solver.notify_model_changed(self.notify_flag)
        old = self._stiffness_scale
        self._stiffness_scale = value
        if value == 1.0:
            self._stiffness_dirty = False
        self.events.append({
            "event": "finger_stiffness", "timestamp": float(timestamp),
            "from_scale": old, "to_scale": value, "reason": reason})

    def restore(self):
        if self._stiffness_dirty or self._stiffness_scale != 1.0:
            gains = self.rig.model.joint_target_ke.numpy()
            gains[7:9] = self.finger_ke_base
            self._stiffness_dirty = True
            self.rig.model.joint_target_ke.assign(gains)
            self.rig.solver.notify_model_changed(self.notify_flag)
            self._stiffness_scale = 1.0
            self._stiffness_dirty = False
            self.events.append({"event": "finger_stiffness_restore"})
        self.thread.probe = 0.0

    def _update_stiffness(self, snapshot):
        if self.finger_ke_scale_target == 1.0:
            return
        active = bool(
            self.mode == "tighten" and snapshot.seated and snapshot.inserted
            and snapshot.loading)
        target = self.finger_ke_scale_target if active else 1.0
        frames = max(1, int(round(0.2 * float(self.rig.fps))))
        max_step = (self.finger_ke_scale_target - 1.0) / frames
        new = self._stiffness_scale + float(np.clip(
            target - self._stiffness_scale, -max_step, max_step))
        reason = (
            "seated+inserted+measured_drive_torque"
            if active else "physical_seating_or_loading_evidence_absent")
        self._set_stiffness_scale(new, reason, snapshot.timestamp)

    def _update_preload(self, snapshot):
        if self.mode != "tighten":
            return
        th = self.thresholds
        if snapshot.seated and snapshot.inserted and snapshot.loading:
            self._preload_peak_torque = max(
                self._preload_peak_torque, abs(snapshot.drive_torque_Nm))
            requested = float(np.clip(
                th.preload_fraction * self._preload_peak_torque,
                th.preload_min_Nm, th.preload_max_Nm))
            if requested > float(self.thread.preload) + 1.0e-12:
                before = float(self.thread.preload)
                self.thread.set_preload(requested, snapshot.screw_angle_rad)
                self._preload_anchor_angle = snapshot.screw_angle_rad
                self.events.append({
                    "event": "preload_update", "timestamp": snapshot.timestamp,
                    "before_Nm": before, "after_Nm": requested,
                    "drive_torque_Nm": snapshot.drive_torque_Nm,
                    "screw_angle_rad": snapshot.screw_angle_rad,
                    "seated": snapshot.seated,
                    "reason": "measured seated tool-drive load"})
        if (self._preload_anchor_angle is not None and self.thread.preload > 0.0
                and snapshot.screw_angle_rad <= self._preload_anchor_angle
                - np.radians(th.preload_release_deg)):
            before = float(self.thread.preload)
            self.thread.set_preload(0.0, snapshot.screw_angle_rad)
            self.events.append({
                "event": "preload_release", "timestamp": snapshot.timestamp,
                "before_Nm": before, "after_Nm": 0.0,
                "drive_torque_Nm": snapshot.drive_torque_Nm,
                "screw_angle_rad": snapshot.screw_angle_rad,
                "seated": snapshot.seated,
                "reason": "measured reverse rotation exceeded release angle"})
            self._preload_anchor_angle = None
            self._preload_peak_torque = 0.0

    def after_physics_frame(self, timestamp):
        if not self.enabled:
            return None
        state = self.rig.s0
        for probe in self.rig.probes.values():
            probe.sample(self.rig.contacts, state, timestamp)
        self.thread.refresh()
        drive = self.drive_contacts.sample(
            self.rig.contacts, state, self.screw_xy, timestamp)
        padL, _ = self._probe_value("padL")
        padR, _ = self._probe_value("padR")
        key_table, key_table_vec = self._probe_value("key_table")
        key_block, _ = self._probe_value("key_block")
        key_screw, _ = self._probe_value("key_screw")
        robot_key, _ = self._probe_value("robot_key")
        robot_screw, _ = self._probe_value("robot_screw")

        body_q = state.body_q.numpy()
        body_qd = state.body_qd.numpy()
        joint_q = state.joint_q.numpy()
        joint_qd = state.joint_qd.numpy()
        tool = world_T(body_q[self.key_body_index]) @ self.T_body_key
        tcp = world_T(body_q[self.link7_body_index]) @ self.T_link7_tcp
        end = tool[:3, :3] @ self.key_end_local + tool[:3, 3]
        vertices = (tool[:3, :3] @ self.key_vertices_local.T).T + tool[:3, 3]
        lowest = float(vertices[:, 2].min())
        q = float(joint_q[self.q_screw_index])
        z = float(joint_q[self.q_carriage_index])
        end_depth = float(self.head_top_z_m + z - end[2])
        radial = float(np.linalg.norm(end[:2] - self.screw_xy))
        key_y = tool[:3, :3] @ np.array([0.0, 1.0, 0.0])
        psi_key_deg = float(np.degrees(np.arctan2(key_y[1], key_y[0])))
        flats_deg = float(np.degrees(self.block_yaw_rad) - np.degrees(q))
        flats_error = abs(self._wrap90(psi_key_deg - flats_deg))
        th = self.thresholds
        seated = bool(abs(z) < th.head_rise_tolerance_m
                      and np.degrees(q) >= -th.seat_angle_tolerance_deg)
        inserted = bool(
            key_screw > th.contact_free_N
            and end_depth > th.insertion_depth_m
            and radial < th.radial_error_m
            and flats_error < th.flats_error_deg)
        torque = abs(float(drive["tau"]))
        loading = bool(torque >= th.drive_contact_min_Nm)
        tool_speed = 0.0
        if self._last_timestamp is not None and timestamp > self._last_timestamp:
            tool_speed = float(np.linalg.norm(
                tool[:3, 3] - self._last_tool_position)
                / (timestamp - self._last_timestamp))
        arm_labels = [str(v) for v in self.rig.model.body_label]
        arm = [i for i, label in enumerate(arm_labels)
               if label.startswith("fr3/")]
        max_arm_speed = float(np.linalg.norm(body_qd[arm, :3], axis=1).max())
        snapshot = AllenKeyPhysicalSnapshot(
            timestamp=float(timestamp), screw_angle_rad=q,
            screw_head_rise_m=z,
            screw_angular_velocity_rad_s=float(joint_qd[self.thread.dq]),
            tcp_world=tcp.copy(), tool_world=tool.copy(),
            tool_linear_speed_m_s=tool_speed,
            pad_forces_N=(padL, padR), drive_torque_Nm=float(drive["tau"]),
            key_screw_force_N=key_screw, key_table_force_N=key_table,
            key_table_vertical_N=float(key_table_vec[2]),
            key_block_force_N=key_block, robot_key_force_N=robot_key,
            robot_screw_force_N=robot_screw,
            thread_preload_Nm=float(self.thread.preload),
            thread_axial_force_N=float(self.thread.F_ax),
            finger_stiffness=tuple(
                np.asarray(self.rig.model.joint_target_ke.numpy()[7:9], float)),
            inserted=inserted, seated=seated, loading=loading,
            insertion_depth_m=end_depth, radial_error_m=radial,
            flats_error_deg=flats_error, key_end_world=end.copy(),
            key_lowest_z_m=lowest,
            tool_com_z_m=float(
                (tool[:3, :3] @ self.key_center_mass_local
                 + tool[:3, 3])[2]),
            key_flat_cos=float(key_y[2]),
            finger_dof_m=tuple(np.asarray(joint_q[7:9], float)),
            robot_max_link_speed_m_s=max_arm_speed)
        if self._initial_screw_angle is None:
            self._initial_screw_angle = q
            self._initial_tool_xy = tool[:2, 3].copy()
            if self.return_reference_world is None:
                self.return_reference_world = tool[:3, 3].copy()
                self.return_reference_source = "first_measured_tool_pose"
            self._initial_tool_com_z = float(
                (tool[:3, :3] @ self.key_center_mass_local + tool[:3, 3])[2])
        self._had_bilateral_grasp |= padL > 0.5 and padR > 0.5
        fingers = joint_q[7:9]
        released = bool(
            self._had_bilateral_grasp
            and np.min(fingers) >= th.release_finger_dof_m)
        if released and self._release_timestamp is None:
            self._release_timestamp = float(timestamp)
            self._release_tcp = tcp[:3, 3].copy()
            self._still_since = None
            self.events.append({
                "event": "tool_release",
                "timestamp": float(timestamp),
                "finger_dof_m": np.asarray(fingers, float).tolist(),
                "gripper_width_m": float(np.sum(fingers)),
                "release_finger_dof_m": th.release_finger_dof_m})
        if self._release_timestamp is None:
            self._still_since = None
        else:
            stopped = (
                max_arm_speed < th.stop_speed_m_s
                and tool_speed < th.tool_stop_speed_m_s)
            self._still_since = (
                float(timestamp) if stopped and self._still_since is None else
                self._still_since if stopped else None)
        if self._probe_active is not None:
            move = abs(np.degrees(q - self._probe_start_angle))
            self._probe_max_move_deg = max(self._probe_max_move_deg, move)
        self.latest = snapshot
        self.history.append(snapshot)
        self.body_q_history.append(body_q.copy())
        if getattr(self.rig, "gel_sensors", {}):
            solver_forces=getattr(
                self.rig,"_policy_gel_solver_forces",{})
            self.gel_solver_force_history.append({
                "gel_left":float(solver_forces.get("gel_left",np.nan)),
                "gel_right":float(solver_forces.get("gel_right",np.nan))})
        else:
            self.gel_solver_force_history.append(None)
        self.body_qd_history.append(body_qd.copy())
        self._last_tool_position = tool[:3, 3].copy()
        self._last_timestamp = float(timestamp)
        self._update_stiffness(snapshot)
        self._update_preload(snapshot)
        return snapshot

    def freeze_policy_end(self):
        """Freeze the main rollout boundary before any evaluator probe frames."""
        if self.policy_end_history_index is not None:
            return self.policy_end_history_index
        self.policy_end_history_index=len(self.history)
        self.probe_start_history_index=len(self.history)
        self.policy_end_timestamp=(
            None if not self.history else float(self.history[-1].timestamp))
        self.policy_end_state=(
            None if not self.history else self.history[-1])
        self.events.append({
            "event":"policy_end","history_index":self.policy_end_history_index,
            "timestamp":self.policy_end_timestamp})
        return self.policy_end_history_index

    def main_history(self):
        end=(len(self.history) if self.policy_end_history_index is None
             else self.policy_end_history_index)
        return list(self.history[:end])

    def gel_integrity_checks(self, held_mask):
        """Original GelSight gates, evaluated without file/render side effects."""
        if not getattr(self.rig, "gel_sensors", {}):
            return {}, [], [
                "gel_pads_loaded","gel_coulomb_bounded","gel_probe_crosscheck"]
        names=("gel_left","gel_right")
        frames=getattr(self.rig,"tactile_frames",{})
        end=len(self.main_history())
        if any(name not in frames or len(frames[name])<end for name in names):
            return {}, [
                "gel_pads_loaded","gel_coulomb_bounded","gel_probe_crosscheck"], []
        held=np.asarray(held_mask,bool)
        if held.shape!=(end,) or not held.any():
            return {}, [
                "gel_pads_loaded: holding window unavailable",
                "gel_probe_crosscheck: holding window unavailable"], []
        cfg=self.rig.gel_config
        checks={}
        loaded_ok=True
        coulomb_ok=True
        ratios={}
        details={}
        solver=self.gel_solver_force_history[:end]
        solver_complete=(len(solver)==end and all(
            row is not None and all(np.isfinite(row.get(name,np.nan))
                                    for name in names) for row in solver))
        for name in names:
            selected=frames[name][:end]
            force=np.asarray([fr.total_normal_force_n for fr in selected],float)
            fw=force[held]
            loaded_ok &= bool(fw.mean()>0.5 and (fw>0.1).mean()>=0.85)
            for fr in selected:
                shear=np.linalg.norm(fr.shear_traction_pa,axis=0)
                bound=cfg.friction_coefficient*fr.pressure_pa+1.0
                if (shear>bound*1.05+50.0).any():
                    coulomb_ok=False
            detail={"mean_N":float(fw.mean()),
                    "contact_fraction":float((fw>0.1).mean())}
            if solver_complete:
                probe=np.asarray([row[name] for row in solver],float)
                valid=held&(force>0.1)&(probe>0.1)
                if valid.any():
                    ratios[name]=float((probe[valid]/force[valid]).mean())
                    detail["probe_over_sensor"]=ratios[name]
            details[name]=detail
        checks["gel_pads_loaded"]={
            "pass":bool(loaded_ok),"min_mean_force_N":0.5,
            "minimum_contact_fraction":0.85,**details}
        checks["gel_coulomb_bounded"]={
            "pass":bool(coulomb_ok),"mu":float(cfg.friction_coefficient),
            "formula":"|shear| <= (mu*pressure+1)*1.05+50 Pa"}
        unsupported=[]
        if solver_complete and len(ratios)==2:
            checks["gel_probe_crosscheck"]={
                "pass":bool(all(0.5<=value<=2.0 for value in ratios.values())),
                "bracket":[0.5,2.0],"ratios":ratios}
        else:
            unsupported.append(
                "gel_probe_crosscheck: same-frame finite solver-force evidence unavailable")
        return checks,unsupported,[]

    def probe_preconditions_report(self):
        """Return the exact measured gates used by :meth:`can_probe`."""
        th = self.thresholds
        latest = self.latest
        latest_available = latest is not None
        release_available = self._release_tcp is not None
        retreat = (None if not (latest_available and release_available) else
                   float(np.linalg.norm(
                       latest.tcp_world[:3, 3] - self._release_tcp)))
        still = (None if latest is None or self._still_since is None else
                 float(latest.timestamp - self._still_since))
        fingers = (None if latest is None else
                   np.asarray(latest.finger_dof_m, float))
        checks = {
            "latest_available": latest_available,
            "release_event_available": release_available,
            "key_screw_contact_free": bool(
                latest_available
                and latest.key_screw_force_N < th.contact_free_N),
            "robot_key_contact_free": bool(
                latest_available
                and latest.robot_key_force_N < th.contact_free_N),
            "robot_screw_contact_free": bool(
                latest_available
                and latest.robot_screw_force_N < th.contact_free_N),
            "retreat_complete": bool(
                retreat is not None and retreat >= th.retreat_min_m),
            "robot_still": bool(
                still is not None and still >= th.stop_duration_s),
            "tool_still": bool(
                latest_available
                and latest.tool_linear_speed_m_s < th.tool_stop_speed_m_s),
        }
        failed = [name for name, passed in checks.items() if not passed]
        detail = {
            "latest_available": {
                "pass": checks["latest_available"],
                "status": "measured" if latest_available else "not_measured"},
            "release_event_available": {
                "pass": checks["release_event_available"],
                "status": "measured" if release_available else "not_measured"},
            "key_screw_contact_free": {
                "pass": checks["key_screw_contact_free"],
                "value": None if latest is None else latest.key_screw_force_N,
                "threshold": th.contact_free_N, "unit": "N"},
            "robot_key_contact_free": {
                "pass": checks["robot_key_contact_free"],
                "value": None if latest is None else latest.robot_key_force_N,
                "threshold": th.contact_free_N, "unit": "N"},
            "robot_screw_contact_free": {
                "pass": checks["robot_screw_contact_free"],
                "value": None if latest is None else latest.robot_screw_force_N,
                "threshold": th.contact_free_N, "unit": "N"},
            "retreat_complete": {
                "pass": checks["retreat_complete"], "value": retreat,
                "threshold": th.retreat_min_m, "unit": "m"},
            "robot_still": {
                "pass": checks["robot_still"], "value": still,
                "threshold": th.stop_duration_s, "unit": "s"},
            "tool_still": {
                "pass": checks["tool_still"],
                "value": (None if latest is None
                          else latest.tool_linear_speed_m_s),
                "threshold": th.tool_stop_speed_m_s, "unit": "m/s"},
        }
        for item in detail.values():
            item.setdefault(
                "status", "measured" if item.get("value") is not None
                or "value" not in item else "not_measured")
        report = {
            **checks,
            "precondition_checks": detail,
            "release_timestamp": self._release_timestamp,
            "release_tcp_world": (
                None if self._release_tcp is None
                else np.asarray(self._release_tcp, float).tolist()),
            "current_tcp_world": (
                None if latest is None
                else latest.tcp_world[:3, 3].tolist()),
            "actual_finger_dof_m": (
                None if fingers is None else fingers.tolist()),
            "actual_gripper_width_m": (
                None if fingers is None else float(fingers.sum())),
            "release_width_reference": (
                "per-finger joint DOF in the mounted task coordinate; "
                "Allen-key F_OPEN_DOF minus the original 1 mm tolerance"),
            "release_finger_dof_threshold_m": th.release_finger_dof_m,
            "release_gripper_width_threshold_m":
                2.0 * th.release_finger_dof_m,
            "key_screw_force_N": (
                None if latest is None else latest.key_screw_force_N),
            "robot_key_force_N": (
                None if latest is None else latest.robot_key_force_N),
            "robot_screw_force_N": (
                None if latest is None else latest.robot_screw_force_N),
            "contact_free_threshold_N": th.contact_free_N,
            "retreat_distance_m": retreat,
            "retreat_min_m": th.retreat_min_m,
            "robot_max_link_speed_m_s": (
                None if latest is None
                else latest.robot_max_link_speed_m_s),
            "tool_linear_speed_m_s": (
                None if latest is None else latest.tool_linear_speed_m_s),
            "tool_stop_speed_m_s": th.tool_stop_speed_m_s,
            "still_since": self._still_since,
            "still_duration_s": still,
            "stop_duration_s": th.stop_duration_s,
            "failed_preconditions": failed,
            "unsupported_preconditions": [],
            "can_probe": not failed,
        }
        self._probe_preconditions = report
        return report

    def can_probe(self):
        return bool(self.probe_preconditions_report()["can_probe"])

    def start_probe_window(self, name, torque):
        if not self.can_probe():
            raise RuntimeError("post-policy torque probe preconditions are not met")
        self._probe_active = str(name)
        self._probe_start_angle = self.latest.screw_angle_rad
        self._probe_max_move_deg = 0.0
        self.thread.probe = float(torque)

    def finish_probe_window(self):
        if self._probe_active is None:
            raise RuntimeError("no active torque probe window")
        self._probe_windows.append({
            "name": self._probe_active,
            "max_rotation_deg": float(self._probe_max_move_deg),
            "torque_Nm": float(self.thread.probe)})
        self.thread.probe = 0.0
        self._probe_active = None
        if len(self._probe_windows) == 2:
            self._probe_complete = True

    def geometry_checks(self):
        """Run the original four integrity checks from recorded 60 Hz states."""
        if not self.history:
            raise RuntimeError("no policy physics history")
        from force_bench.qa import RolloutQA
        from force_bench.appendix_tasks import _allen_key as AK
        qa = RolloutQA.__new__(RolloutQA)
        end=(len(self.history) if self.policy_end_history_index is None
             else self.policy_end_history_index)
        qa.t = np.asarray([row.timestamp for row in self.history[:end]], float)
        qa.body_q = np.asarray(self.body_q_history[:end])
        qa.body_qd = np.asarray(self.body_qd_history[:end])
        qa.labels = list(self.rig.model.body_label)
        qa.report = {"checks": {}, "pass": True}
        qa.qa_backend = "cpu_fast"
        qa.qa_device = "cuda:0"
        qa.qa_gpu_fallback = True
        qa.qa_gpu_stats = None
        qa.check_finite()
        qa.check_velocity(vmax=self.thresholds.velocity_max_m_s)
        g = self.geometry
        screw_recess = AK.trimesh.Trimesh(
            vertices=np.asarray(g.screw_recess_points), process=False)
        qa.check_penetration([
            ("allen_key", g.tip_local_mesh, "screw", g.screw_local_mesh),
            ("screw", screw_recess, "allen_key", g.key_local_mesh),
        ], tol=0.0005, n_samples=240)
        for stem, (mesh, center) in g.block_meshes.items():
            AK.HP.pen_static_fast(
                qa, "allen_key", g.key_local_mesh, mesh, center,
                f"allen_key->{stem}", tol=0.0010)
        penetration = qa.report["checks"]["penetration"]
        zmin = min(row.key_lowest_z_m - g.table_z_m
                   for row in self.history[:end])
        penetration["pairs"]["allen_key->table_top"] = {
            "min_vertex_z_above_top_mm": round(zmin / MM, 3),
            "pass": bool(zmin > -0.0010)}
        times, overlap = AK.pad_key_overlap(
            Path("."), g.key_box_center, g.key_box_half,
            states=(qa.t, qa.labels, qa.body_q))
        for side, name in enumerate((
                "fr3_leftfinger_pad->key_leg",
                "fr3_rightfinger_pad->key_leg")):
            index = int(np.argmax(overlap[:, side]))
            penetration["pairs"][name] = {
                "max_depth_mm": round(
                    float(max(overlap[index, side], 0.0)) / MM, 3),
                "at_t": round(float(times[index]), 2),
                "tolerance_mm": 0.75,
                "pass": bool(overlap[index, side] < 0.00075)}
        penetration["pass"] = bool(all(
            value.get("pass", True)
            for value in penetration["pairs"].values()))
        qa.check_envelope(
            ["allen_key", "screw"], g.envelope_low, g.envelope_high)
        self._geometry_report = qa.report["checks"]
        self._geometry_report["coverage"]={
            "history":"main_policy_only","frames":int(end),
            "probe_frames_excluded":int(len(self.history)-end)}
        return self._geometry_report

    def export_timeseries(self, path):
        """Save compact 60 Hz physical evidence with a frozen probe boundary."""
        rows = list(self.history)
        path = Path(path)
        if not rows:
            raise RuntimeError("no physical history to export")
        np.savez_compressed(
            path,
            timestamp=np.asarray([r.timestamp for r in rows], np.float64),
            screw_angle_rad=np.asarray(
                [r.screw_angle_rad for r in rows], np.float64),
            screw_head_rise_m=np.asarray(
                [r.screw_head_rise_m for r in rows], np.float64),
            seated=np.asarray([r.seated for r in rows], bool),
            inserted=np.asarray([r.inserted for r in rows], bool),
            drive_torque_Nm=np.asarray(
                [r.drive_torque_Nm for r in rows], np.float64),
            pad_forces_N=np.asarray(
                [r.pad_forces_N for r in rows], np.float64),
            key_screw_force_N=np.asarray(
                [r.key_screw_force_N for r in rows], np.float64),
            robot_screw_force_N=np.asarray(
                [r.robot_screw_force_N for r in rows], np.float64),
            robot_key_force_N=np.asarray(
                [r.robot_key_force_N for r in rows], np.float64),
            key_table_force_N=np.asarray(
                [r.key_table_force_N for r in rows], np.float64),
            key_table_vertical_N=np.asarray(
                [r.key_table_vertical_N for r in rows], np.float64),
            key_block_force_N=np.asarray(
                [r.key_block_force_N for r in rows], np.float64),
            key_end_world=np.asarray(
                [r.key_end_world for r in rows], np.float64),
            tool_com_z_m=np.asarray(
                [r.tool_com_z_m for r in rows], np.float64),
            tool_linear_speed_m_s=np.asarray(
                [r.tool_linear_speed_m_s for r in rows], np.float64),
            robot_max_link_speed_m_s=np.asarray(
                [r.robot_max_link_speed_m_s for r in rows], np.float64),
            finger_dof_m=np.asarray(
                [r.finger_dof_m for r in rows], np.float64),
            tcp_world=np.asarray([r.tcp_world for r in rows], np.float64),
            tool_world=np.asarray([r.tool_world for r in rows], np.float64),
            return_reference_world_m=np.asarray(
                self.return_reference_world, np.float64),
            policy_end_history_index=np.int64(
                len(rows) if self.policy_end_history_index is None
                else self.policy_end_history_index),
            policy_end_timestamp=np.float64(
                np.nan if self.policy_end_timestamp is None
                else self.policy_end_timestamp))

    def export_evidence(self, path):
        main = self.main_history()
        seated = np.asarray(
            [row.seated and row.inserted for row in main], bool)
        torque = np.asarray(
            [row.drive_torque_Nm for row in main], np.float64)
        if seated.any():
            indices = np.flatnonzero(seated)
            local = int(np.argmax(np.abs(torque[seated])))
            peak_index = int(indices[local])
            peak_signed = float(torque[peak_index])
            peak_abs = abs(peak_signed)
            peak_time = float(main[peak_index].timestamp)
        else:
            peak_signed = peak_abs = peak_time = None
        payload = {
            "events": self.events,
            "probe_windows": self._probe_windows,
            "probe_preconditions": self._probe_preconditions,
            "frames": len(self.history),
            "policy_frames": (len(self.history)
                if self.policy_end_history_index is None
                else self.policy_end_history_index),
            "probe_frames": (0 if self.policy_end_history_index is None
                else len(self.history)-self.policy_end_history_index),
            "policy_end_timestamp": self.policy_end_timestamp,
            "geometry_checks": self._geometry_report,
            "seating_torque": {
                "window": "main policy frames where seated and inserted",
                "sample_count": int(seated.sum()),
                "mask_indices": np.flatnonzero(seated).tolist(),
                "peak_signed_Nm": peak_signed,
                "peak_abs_Nm": peak_abs,
                "peak_timestamp": peak_time,
                "threshold_Nm": self.thresholds.drive_torque_min_Nm,
            },
            "evaluation_report": self._evaluation_report,
        }
        Path(path).write_text(
            json.dumps(payload, indent=2, allow_nan=False),
            encoding="utf-8")
