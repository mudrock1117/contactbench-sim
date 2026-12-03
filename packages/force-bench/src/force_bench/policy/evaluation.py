"""Policy-rollout evaluation that is independent of expert phase state."""
from __future__ import annotations

from collections.abc import Mapping

import numpy as np

from force_bench.geometry import world_T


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


def _allen_runtime_report(runtime, timestamp):
    """Evaluate original task evidence collected at the 60 Hz physics cadence."""
    rows = list(runtime.history)
    if not rows:
        return {"status": "unvalidated", "success": None,
                "strict_success": None, "physical_success": None,
                "source": "allen_key_policy_runtime",
                "unsupported_checks": ["no 60 Hz policy physics evidence"],
                "reason": "policy physics produced no frames"}
    th = runtime.thresholds
    t = np.asarray([row.timestamp for row in rows])
    q = np.degrees([row.screw_angle_rad for row in rows])
    z = np.asarray([row.screw_head_rise_m for row in rows])
    tau = np.abs([row.drive_torque_Nm for row in rows])
    pads = np.asarray([row.pad_forces_N for row in rows])
    inserted = np.asarray([row.inserted for row in rows], bool)
    seated = np.asarray([row.seated for row in rows], bool)
    table = np.asarray([row.key_table_force_N for row in rows])
    table_z = np.asarray([row.key_table_vertical_N for row in rows])
    block = np.asarray([row.key_block_force_N for row in rows])
    key_screw = np.asarray([row.key_screw_force_N for row in rows])
    robot_key = np.asarray([row.robot_key_force_N for row in rows])
    robot_screw = np.asarray([row.robot_screw_force_N for row in rows])
    com_z = np.asarray([row.tool_com_z_m for row in rows])
    checks = {}
    unsupported = []

    if runtime.in_hand:
        held = table < 0.01
        both = (float(np.mean(
            (pads[held, 0] > 0.5) & (pads[held, 1] > 0.5)))
                if held.any() else None)
        checks["picked_up_from_table"] = {
            "pass": bool(both is not None and both > 0.98
                         and float(table.max()) < 0.01),
            "start_mode": "free_tool_in_hand",
            "both_pads_loaded_fraction": both,
            "table_contact_max_N": float(table.max())}
    else:
        start = t <= t[0] + 0.2
        carried = (com_z > com_z[0] + 0.010) & (table < 0.01)
        both = (float(np.mean(
            (pads[carried, 0] > 0.5) & (pads[carried, 1] > 0.5)
        )) if carried.any() else None)
        rise = float((com_z.max() - com_z[0]) / MM)
        checks["picked_up_from_table"] = {
            "pass": bool(start.any()
                         and abs(float(table_z[start].mean())
                                 - runtime.key_weight_N)
                         < 0.3 * runtime.key_weight_N
                         and rise > 50.0
                         and both is not None and both > 0.98),
            "table_support_at_start_N": float(table_z[start].mean()),
            "key_weight_N": runtime.key_weight_N,
            "lift_mm": rise,
            "both_pads_loaded_fraction_while_carried": both}

    turned = float(q[-1] - q[0])
    seating_samples = seated & inserted
    peak_seat_tau = (float(tau[seating_samples].max())
                     if seating_samples.any() else None)
    checks["screw_tightened"] = {
        "pass": bool(seated.any() and q[-1] >= -1.0
                     and turned >= th.turn_min_deg
                     and abs(z[-1]) < th.head_rise_tolerance_m
                     and peak_seat_tau is not None
                     and peak_seat_tau >= th.drive_torque_min_Nm),
        "turned_deg": turned, "turned_min_deg": th.turn_min_deg,
        "final_angle_deg": float(q[-1]),
        "head_rise_mm": float(z[-1] / MM),
        "seating_drive_torque_mNm": (
            peak_seat_tau * 1000.0 if peak_seat_tau is not None else None),
        "seating_drive_torque_status": (
            "measured" if peak_seat_tau is not None else "not_measured"),
        "seating_sample_count": int(seating_samples.sum()),
        "seating_torque_min_mNm": th.drive_torque_min_Nm * 1000.0}

    if runtime._probe_complete:
        moves = {row["name"]: row["max_rotation_deg"]
                 for row in runtime._probe_windows}
        probe_pass = all(
            0.0 <= moves.get(name, -1.0) < th.probe_max_rotation_deg
            for name in ("loosen_way", "tighten_way"))
        checks["stationary_under_small_torque"] = {
            "pass": bool(probe_pass), "max_rotation_deg": moves,
            "probe_torque_mNm": th.probe_torque_Nm * 1000.0,
            "threshold_deg": th.probe_max_rotation_deg}
    else:
        unsupported.append("stationary_under_small_torque: post-policy two-way probe not run")

    driving = inserted & (tau >= th.drive_contact_min_Nm)
    pads_on = (float(np.mean(
        (pads[driving, 0] > 0.5) & (pads[driving, 1] > 0.5)
    )) if driving.any() else None)
    out = ~inserted
    rot_out = float(np.abs(np.diff(q))[out[1:] & out[:-1]].sum())
    checks["turned_by_the_tool_in_hand"] = {
        "pass": bool(driving.any() and pads_on is not None
                      and pads_on > 0.98
                      and float(tau.max()) > th.drive_contact_min_Nm
                     and float(robot_screw.max()) < th.contact_free_N
                     and rot_out < 2.0),
        "both_pads_loaded_fraction_while_driving": pads_on,
        "peak_drive_torque_mNm": float(tau.max() * 1000.0),
        "robot_screw_contact_max_N": float(robot_screw.max()),
        "screw_rotation_with_key_out_deg": rot_out}

    engaged = inserted
    checks["no_cam_out"] = {
        "pass": bool(engaged.any()
                     and max(row.flats_error_deg for row in rows
                             if row.inserted) < th.flats_error_deg
                     and max(row.radial_error_m for row in rows
                             if row.inserted) < th.radial_error_m),
        "key_vs_recess_flats_max_deg": (
            max(row.flats_error_deg for row in rows if row.inserted)
            if engaged.any() else None),
        "key_end_off_axis_max_mm": (
            max(row.radial_error_m for row in rows if row.inserted) / MM
            if engaged.any() else None),
        "threshold_deg": th.flats_error_deg,
        "threshold_radial_mm": th.radial_error_m / MM}

    last_engaged = int(np.flatnonzero(engaged)[-1]) if engaged.any() else None
    after = (np.arange(len(rows)) > last_engaged
             if last_engaged is not None else np.zeros(len(rows), bool))
    rise_after = (
        float((rows[last_engaged + 1].key_end_world[2]
               - (runtime.head_top_z_m
                  + rows[last_engaged + 1].screw_head_rise_m)) / MM)
        if last_engaged is not None and last_engaged + 1 < len(rows) else None)
    final_distance = float(
        np.linalg.norm(rows[-1].key_end_world[:2] - runtime.screw_xy) / MM)
    checks["key_off_screw"] = {
        "pass": bool(after.any() and rise_after is not None
                      and float(key_screw[after].max()) < th.contact_free_N
                     and rise_after > 10.0 and final_distance > 30.0),
        "key_screw_contact_after_extract_max_N": (
            float(key_screw[after].max()) if after.any() else None),
        "key_end_above_head_after_extract_mm": rise_after,
        "key_end_above_head_status": (
            "measured" if rise_after is not None else "not_measured"),
        "post_extract_sample_count": int(after.sum()),
        "key_end_distance_from_screw_axis_final_mm": final_distance}

    final_window = t >= t[-1] - max(th.stop_duration_s, 0.4)
    support = float(table_z[final_window].mean())
    initial_xy = runtime._initial_tool_xy
    final_xy = rows[-1].tool_world[:2, 3]
    displacement = float(np.linalg.norm(final_xy - initial_xy) / MM)
    max_tool_speed = float(max(
        row.tool_linear_speed_m_s for row, use in zip(rows, final_window) if use))
    checks["key_returned_to_table"] = {
        "pass": bool(abs(support - runtime.key_weight_N)
                     < 0.25 * runtime.key_weight_N
                     and min(row.key_flat_cos for row, use in zip(rows, final_window)
                             if use) > 0.97
                     and abs(min(row.key_lowest_z_m
                                 - runtime.geometry.table_z_m
                                 for row, use in zip(rows, final_window)
                                 if use)) < 0.001
                     and displacement < 30.0
                     and max_tool_speed < 0.002
                     and float(block[final_window].max()) < 0.01
                     and float(key_screw[final_window].max()) < 0.01),
        "table_support_final_N": support,
        "key_weight_N": runtime.key_weight_N,
        "distance_from_start_mm": displacement,
        "key_speed_final_mm_s": max_tool_speed / MM}

    released = runtime._release_tcp is not None
    retreat = (0.0 if not released else float(np.linalg.norm(
        rows[-1].tcp_world[:3, 3] - runtime._release_tcp)))
    release_mask = (
        t >= runtime._release_timestamp if released
        else np.zeros(len(rows), bool))
    contact_after = (
        float((robot_key + robot_screw)[release_mask].max())
        if release_mask.any() else None)
    checks["released_and_clear"] = {
        "pass": bool(released and retreat >= th.retreat_min_m
                     and contact_after is not None
                      and contact_after < th.contact_free_N),
        "tcp_moved_from_release_mm": retreat / MM,
        "min_move_mm": th.retreat_min_m / MM,
        "robot_contact_after_release_max_N": contact_after,
        "robot_contact_after_release_status": (
            "measured" if contact_after is not None else "not_measured"),
        "post_release_sample_count": int(release_mask.sum())}
    still = (0.0 if runtime._still_since is None
             else rows[-1].timestamp - runtime._still_since)
    checks["robot_stopped"] = {
        "pass": bool(still >= th.stop_duration_s),
        "stationary_duration_s": still,
        "required_duration_s": th.stop_duration_s,
        "max_link_speed_last_frame_m_s":
            rows[-1].robot_max_link_speed_m_s}

    geometry = runtime._geometry_report
    if geometry is None:
        unsupported.extend([
            "finite: strict 60 Hz body history check not run",
            "velocity_spikes: strict displacement-speed check not run",
            "penetration: original mesh/SAT check not run",
            "workspace_envelope: original body-history check not run"])
    else:
        for name in ("finite", "velocity_spikes", "penetration",
                     "workspace_envelope"):
            if name not in geometry:
                unsupported.append(f"{name}: geometry report missing")
    task_complete = len(checks) == 9 and runtime._probe_complete
    task_pass = task_complete and all(
        bool(value["pass"]) for value in checks.values())
    physics_complete = geometry is not None and all(
        name in geometry for name in (
            "finite", "velocity_spikes", "penetration", "workspace_envelope"))
    physics_pass = physics_complete and all(
        bool(geometry[name]["pass"]) for name in (
            "finite", "velocity_spikes", "penetration", "workspace_envelope"))
    strict = (bool(task_pass and physics_pass)
              if task_complete and physics_complete else None)
    physical_subset_names = (
        "screw_tightened", "turned_by_the_tool_in_hand",
        "no_cam_out", "key_off_screw", "released_and_clear", "robot_stopped")
    physical = bool(all(checks[name]["pass"]
                        for name in physical_subset_names))
    return {
        "status": ("strict_pass" if strict is True else
                   "strict_fail" if strict is False else
                   "physical_pass" if physical else "physical_fail"),
        "success": strict, "strict_success": strict,
        "physical_success": physical,
        "source": "allen_key_policy_runtime_60hz",
        "timestamp": float(timestamp), "checks": checks,
        "physics_checks": geometry or {},
        "unsupported_checks": unsupported,
        "events": list(runtime.events),
        "reason": (
            "all original task and physics checks passed"
            if strict is True else
            "complete evidence exists and at least one strict check failed"
            if strict is False else
            "strict QA requires explicit post-policy probe and geometry evaluation")}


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
            return _allen_runtime_report(runtime, timestamp)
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
