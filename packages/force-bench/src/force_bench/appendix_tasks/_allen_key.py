"""Allen-key screw tasks (appendix Table I #13 "Tighten screw with Allen key",
#14 "Loosen screw with Allen key"), bare FR3 gripper.  The key starts LYING
FLAT ON THE TABLE, is picked up, drives the screw, and is put back where it
was (user request); the appendix itself starts with the key in hand.

    tighten: "A screw is placed into the screw slot of an assembly block in
    the workspace, but the threads are unengaged.  Use the Allen key grasped
    in hand to tighten the screw."  Success: "The screw is tightened and
    remains stationary when a small force is applied in an attempt to rotate
    the screw.  The robot movement stops after terminating the tightening
    motion, moving away from, and breaking contact with the screw."
    loosen: "... is fully tightened.  Use the Allen key grasped in hand to
    loosen the screw."  Success: "The screw is loosened and can rotate
    freely when a small force is applied ..." (same ending).

ASSETS (finalized STEP kit, metres, STEP frame; see their provenance.json)
  assets/bodies_kit/allen_key/allen_key.stl  L-key, 5.0 x 5.0 mm SQUARE
      section (0.5 mm edge fillets: corner 3.33 mm from the axis), long leg
      along +x (x -2.5..65, axis z = 30.5, 0.5 mm end chamfer), short leg
      along z (tip z = 3, axis x = 0).  PLA, 2.73 g.
  assets/bodies_kit/screw_block/  screw_6_5 (15 mm round head z 20..27, flat
      top r 4..6.5 mm, a 5.50 x 5.50 mm square recess 4.0 mm deep with an
      entry chamfer; thread crests every 2.34 mm, right-handed; 2.51 g),
      block_top / block_bottom (80 x 30 x 20 mm, screw at STEP x = +25).
      The key's 5.0 mm end fits the 5.5 mm recess with 0.25 mm per side:
      +-7.7 deg of backlash for the filleted section (support function of
      the mesh section; a sharp square would give +-5.9 deg), and the key
      would have to push its corners 0.575 mm into the recess walls to cam
      out (at 45 deg).

WHY THE LONG LEG GOES IN THE SCREW, AND WHY THE HAND IS HORIZONTAL
------------------------------------------------------------------
Lying flat, BOTH legs are horizontal, and whichever leg drives the screw has
to end up vertical: every route from the table to the screw contains a 90 deg
turn about a horizontal axis.  A top-down parallel gripper cannot supply it
by itself, and the options were measured / worked through offline:
  * pivoting the key in a light pinch under gravity: the pads are flat on a
    flat 5 mm face, so the contact patch's friction torque (~1.4 x F x 3 mm)
    beats the key's 0.63 mN.m gravity torque unless F < ~0.05 N/pad --
    below what a position-driven finger can regulate; and both pivot axes
    available on the flat key either swing the short leg INTO a finger
    (pinch across the long leg) or leave the tip pointing UP (pinch across
    the short leg).  Rejected.
  * short leg in the screw (the human's high-torque "lever" mode) needs the
    pads on the 25 mm of short leg between the screw head and the long leg:
    a 17.5 mm pad plus clearances does not fit with a horizontal hand.
  * a key stand would avoid the reorientation, but the key would no longer
    start on the table.  Not needed.
  * CHOSEN: a top-down pinch across the LONG leg's 5 mm width while it lies
    flat (pads on the leg's inner/outer faces, 22 mm from the bend -- next
    to the 23.7 mm centre of mass, so gravity puts almost no moment on the
    pinch), then, rigidly held, a 90 deg tilt of the hand about its closing
    axis in free air: the long leg hangs vertical, end down, the short leg
    horizontal on top -- exactly how the person in the reference video
    holds the key for the fast spin-down -- and the hand is horizontal.
    The long leg's end goes into the recess and the hand ORBITS the screw
    axis to turn it.  FrankaIK scan (offline, elbow-up seed, base 0.45 m
    from the screw): the orbit is continuous from hand angle +81 deg down to
    -258 deg (>= 0.17 rad joint margin, tightest on joint 6 near -90 deg);
    the tighten strokes use [-87, +30] deg, the loosen strokes [-45, +58]
    deg (draft runs), and a kinematic dry run of the whole pick -> tilt
    (TCP 0.13 m) -> 7 strokes -> orbit to PSI_UNTILT -> untilt -> place
    path keeps >= 0.16 rad on every joint (untilting at the last stroke's
    -88 deg instead left 0.07 rad on joint 6 with the tilt at 0.17 m).
The paper's "lift Allen key -> align with screw -> turn Allen key" cycle is
the stroke loop: turn ~96 deg, dwell 0.3 s (the arm lags the orbit command
by ~8 deg), UNWIND the wind-up (orbit back until the drive torque measured
at the recess is gone), lift the end 3 mm clear of the head, orbit back to
the angle where the key's flats are congruent with the recess again (read
from the screw's measured angle), re-measure the in-hand pose, hold still
while the end loop re-centres the key over the recess and learns the arm's
vertical droop, re-insert, turn again.

THE SCREW MECHANISM (reduced model, all of it in ThreadModel; same model as
the screwdriver-from-table tasks on the same kit screw, _screwdriver_table)
---------------------------------------------------------------------------
world -prismatic z-> carrier -revolute (about -z)-> screw.  Both dofs are
free joints in the solver; the THREAD between them is a per-substep
generalised force pair written to Control.joint_f by one Warp kernel:
  * helix: E = 1/2 k (z + L q)^2, L = pitch / 2 pi = 0.372 mm/rad: the head
    sinks 2.34 mm per clockwise turn (q > 0 = clockwise from above =
    tightening for this right-hand thread);
  * thread friction: elasto-plastic stiction on q (bristle 2 N.m/rad)
    capped at TAU_RUN0 + MU_RUN x |axial thread load|: load-dependent
    running friction, MU_RUN (1.5 mN.m/N) >> L (0.37 mN.m/N) so a press can
    not back-drive the thread; plus SCREW_KD of viscous drag;
  * seat: q = 0 is the HARD upper stop of the revolute (Rig.hard_joint_
    limits; a soft MuJoCo limit overshoots 9-18 deg) and z = 0 the hard
    lower stop of the carrier (head on the block top);
  * seat preload: once seated, the stiction cap is raised by PRELOAD_FRAC x
    the drive torque MEASURED at the recess while seating (DriveContacts),
    no floor (an untorqued seat gets no preload); released once the screw
    is backed off LOOSE_FREE_DEG.  A loosen run starts seated with
    LOOSE_PRELOAD0 of breakaway;
  * probe: PROBE_TAU on q once the robot has gone, loosen-way then
    tighten-way.
"THREADS UNENGAGED": the kit's captive nut spans z 0.5..7.5 mm and the
seated shank tip is at z 3.5, so a screw resting on the nut stands 4.0 mm
higher = 1.71 turns (615 deg) short of the seat; the tighten run starts
there, head 4.0 mm proud of the block.  The helix engages from the first
degree (no free spin before the thread catches) -- a stated simplification.
The screw's rotary dof carries 2e-7 kg.m^2 of conditioning armature (the
2.5 g screw's own 5.2e-8 kg.m^2 would make the explicit bristle unstable).

EXPERT (one continuous rollout; privileged state for closed-loop control only)
  pick    settle -> descend (top-down, yaw 45 deg) -> close (target 1.5 mm
          inside the leg, 8 kN/m, 15 N clamp, ~9.5 N/pad; a slow admittance
          trim keeps the mean pad force in GRIP_BAND) -> lift 80 mm; the
          in-hand pose (TCP in the key frame) is MEASURED while it hangs
  carry   to above the screw (TCP 0.13 m), then TILT the hand 90 deg about
          its closing axis in free air (3 s): long leg vertical, end down
  insert  hover 10 mm over the MEASURED head (it stands 4 mm proud at the
          start), xy loop on the measured key end, align (static: xy loop +
          the arm's vertical droop learned on the end), descend 10 / 3
          (entry chamfer) / 6 / 2 mm/s to 0.1 mm above the floor
  strokes orbit the hand about the screw axis (60 deg/s, ramped) with a
          gentle press servo on the measured key->screw force (0.5 N; command
          bounded 0.4 mm below the measured floor, which follows the head
          down the thread) and an xy loop keeping the pinch point on the
          axis; dwell; unwind (<= 4 deg, until the drive torque at the
          recess is relieved, stopping if it reverses or the screw moves
          back); between strokes lift out / orbit back / re-measure the
          in-hand pose / align / re-insert.
          tighten: once the MEASURED screw angle is at the seat, creep on at
          12 deg/s until the drive torque measured at the recess reaches
          30 mN.m (or 25 deg), hold 0.5 s -> seat preload = 0.7 x that ->
          unwind (<= 20 deg: the in-hand twist and the recess give come out
          first).  loosen: until the screw is 250 deg out -> unwind.
  return  extract 15 mm, orbit the free key to PSI_UNTILT while rising,
          UNTILT in free air, carry back over the start pose, lower on the
          MEASURED key height to 0.3 mm above the table, open, retreat
          80 mm, stand still; then the screw probe.

THE PINCH, AND WHY THE GRIPPED STRETCH OF THE KEY IS A BOX
  The pads close across the long leg's 5 mm width while it lies flat, so
  they cover 3.5 of the leg's 5 mm side faces (fingertips 1.5 mm above the
  table) and the pad box's bottom EDGE rests on the face.  With the key's
  mesh there, newton's per-triangle GJK/MPR mesh-vs-box contacts came back
  with ~45 deg normals next to that edge (per-contact dump: force-weighted
  |n_z| 0.43-0.48 of 14-16 N of pad force) -- the squeeze pushed the key
  4-6 N into the table and, lifted, it crept out of the pinch at ~0.9 mm/s
  and fell out during the tilt, with the tips 1.7, 0.5 and 0.2 mm above the
  table alike.  The straight stretch of the long leg (x 9..52 mm) is
  therefore an ANALYTIC BOX collider (box-box: MPR + clipped face manifold
  -> 4 corner contacts per pad, face normals, no slip through the lift, the
  tilt and the strokes); only that stretch's 0.5 mm edge fillets are lost.
  The bend / short leg and the 13 mm drive end stay SDF meshes (the drive
  end at ~0.04 mm cells against the 0.25 mm fit) and the CAD mesh is drawn.
  IN-HAND TWIST AND SLIP: the drive torque rolls the square section between
  the two flat pads (the corners dig into the soft MuJoCo contacts and push
  the fingers apart) -- the simulated counterpart of the paper's "Allen key
  tilts in-hand" signal.  A square pinched across flats resists that roll
  with a normal-force couple of at most F x 5 mm, so the squeeze sets the
  torque the key can deliver: at ~6 N/pad (first draft of this round) the
  seat torque-up flattened at 15.8 mN.m after 15 deg of over-travel, at
  ~9.5 N/pad it reaches 30 mN.m after 2.6 deg (twist <= 5.6 deg).  While the
  pinch slips in roll, the light press creeps the key ~0.7 mm per stroke
  along its leg through the pads (~4 mm over the seven strokes, ~6 mm at
  6 N/pad); the expert re-measures the in-hand pose between strokes and the
  put-back uses the measured grasp, so the key still lands where it was
  picked up.  The box-box pinch also chatters: tens of single-frame pad
  force jumps > 1 N per rollout (reported in expert_info).  The pad<->key
  overlap is part of the penetration check (SAT depth of the pad box vs
  the leg box, every frame).

GELSIGHT: finger targets are the named constants F_TOUCH_DOF /
F_CLOSE_DOF / F_OPEN_DOF / TIP_CLEAR / KEY_XP (add finger_offset() to the
dof ones); the grip carries a force band (GRIP_BAND, admittance trim on the
actual Gel normal force). The flat key occupies the last 3.5 mm of the
fingertip, so the Allen-specific case mount extends by GS_TIP_EXTEND. The
TCP is raised only enough to retain a finite 0.5 mm case/table clearance,
putting the key deeper into the active Gel instead of leaving it on the
relaxing edge. AK_GS_CASE_TIP_EXTEND_MM and
AK_GS_CASE_TABLE_CLEAR_MM are diagnostic overrides; bare Gel mounts need
no extension.

MEASURED (draft runs of this module, TB_RENDER_FAST=1 -- identical physics;
the publication runs' numbers are in outputs/appendix_tasks/<name>/
appendix_qa.json)
  tighten  head 4.00 mm proud, 615 deg to go; 7 strokes of ~93.5 deg, the
           head sinks 0.62 mm per stroke; seated, torqued to 30.0 mN.m at
           the recess -> 21.0 mN.m preload; unwound 11.3 deg before the
           extraction (0.9 mN.m left, screw moved 0.05 deg); probe +-5 mN.m
           with the robot gone: max 0.09 / 0.19 deg; key vs recess flats
           <= 11.9 deg; pads 9.5 N mean; key put back 0.5 mm from its start.
  loosen   seated with 20 mN.m breakaway; broken at 25.9 mN.m; 3 strokes
           back it out 257 deg (head up 1.67 mm, 1.67 mm expected from the
           helix); probe: 46 deg each way in 1 s; key put back 0.2 mm from
           its start.

Run:  python -m force_bench.appendix_tasks.tighten_screw_with_allen_key_from_table
      python -m force_bench.appendix_tasks.loosen_screw_with_allen_key_from_table
      (TB_OUT_ROOT=<dir> TB_RENDER_FAST=1 TB_MULTIVIEW=0 for iterations;
       AK_STOP=<phase> ends the rollout when that phase starts, QA skipped)
"""

from __future__ import annotations

import json
import os
import time

import numpy as np
import trimesh
import warp as wp

import newton

from force_bench.assets import make_newton_mesh, set_body_mass
from force_bench.geometry import subdiv_processed as subdiv, world_T
from force_bench.paths import ASSETS_ROOT
from force_bench.recorder import RolloutRecorder
from force_bench.data.rgb import wrist_mount_from_tcp
import force_bench.tactile.task as GS
from force_bench.rig import make_solver, set_finger_effort_limit
from force_bench.robot.franka import down_grasp_quat
from force_bench.tasks.screwdriver import DriveContacts
from force_bench.appendix_tasks.common import (
    appendix_rig, RobotContactProbe, check_released_and_clear, save_appendix_verdict,
    StopRun, CONTACT_FREE_N)
from force_bench.appendix_tasks import _hang_plate as HP
from force_bench.appendix_tasks._usb_kit import crop_box

MM = 1e-3
KIT = ASSETS_ROOT / "bodies_kit"
R_DOWN = HP.R_of_q(down_grasp_quat(0.0))


def _env(name, default):
    v = os.environ.get(name, "")
    return type(default)(v) if v != "" else default


# ── geometry (STEP frames, metres; measured off the meshes) ─────────────
KEY_HALF = 2.5 * MM            # half of the 5.0 mm square section
KEY_LEG_Z = 30.5 * MM          # long-leg axis height in the key frame K
KEY_END_X = 65.0 * MM          # long-leg end face
KEY_TIP_CROP_X = 52.0 * MM     # fine-SDF drive-end shape: x >= this
KEY_BOX_X0 = 9.0 * MM          # analytic leg box: x 9..52 (leg straight from 7.5)
KEY_DENSITY = 1240.0           # PLA -> 2.73 g
KEY_MU = 0.35
BACKLASH_DEG = 7.7             # key end in the recess, filleted section (header)
CAMOUT_MM = 0.575              # corner interference needed to cam out (45 deg)

SCREW_AXIS_STEP = np.array([24.9885, 0.0455]) * MM   # recess centre (section fit)
HEAD_TOP_Z = 27.0 * MM         # seated
RECESS_FLOOR_Z = 23.0 * MM     # seated
RECESS_HALF = 2.75 * MM
HEAD_R = 7.5 * MM
HEAD_CROP_Z = 19.0 * MM
SCREW_MU = 0.35

# ── cell (world, metres) ───────────────────────────────────────────────
Z0 = 0.0                       # table top
SCREW_XY = np.array([0.0, 0.0])
BLOCK_YAW = np.radians(45.0)   # seated recess flats at 45 deg
ROBOT_BASE = np.array([0.0, 0.45, Z0])
ROBOT_YAW = -np.pi / 2         # facing the screw
KEY_PINCH_XY = np.array([0.12, 0.12])   # where the long leg is pinched
KEY_YAW0 = np.radians(45.0)    # long leg (bend -> end) direction on the table
REST_CLEAR = 0.05 * MM
ARM_SEED = np.array([0.0, 0.3, 0.0, -2.2, 0.0, 2.4, 0.785])   # elbow-up IK branch

# ── fingers / grasp (GelSight phase: every *_DOF target += finger_offset())
FINGER_KE, FINGER_KD = HP.FINGER_KE, HP.FINGER_KD   # 8 kN/m, 60
FINGER_F_MAX = 15.0            # N per pad, actuator force range
PAD_FACE_OFF = HP.PAD_FACE_OFF
TIP_BELOW_TCP = HP.TIP_BELOW_TCP   # 9.5 mm
KEY_XP = 22.0 * MM             # pinch point along the long leg from the bend
TIP_CLEAR = _env("AK_TIP_CLEAR", 1.5 * MM)
GS_TIP_EXTEND = _env(
    "AK_GS_CASE_TIP_EXTEND_MM", GS.case_tip_align_extension() / MM) * MM
# The extended case must not keep the original 1.5 mm clearance: doing so
# leaves the key at the shallow Gel edge where it is squeezed out as the gel
# relaxes. Keep a finite 0.5 mm case/table gap and spend the remaining 1 mm on
# deeper pad overlap. Bare pads have no case extension and keep the old pose.
GS_CASE_TABLE_CLEAR = _env("AK_GS_CASE_TABLE_CLEAR_MM", 0.5) * MM if GS.GS_ON else TIP_CLEAR
GS_TCP_PICK_RAISE = max(0.0, GS_TIP_EXTEND - (TIP_CLEAR - GS_CASE_TABLE_CLEAR))
# fingertips above the table at the pick (the suite's 1.5 mm).  The pads then
# cover 3.5 of the leg's 5 mm side faces; the gripped stretch is an analytic
# box (see build_scene for why a mesh there pushed the key out of the pinch).
TCP_H = TIP_BELOW_TCP + TIP_CLEAR - KEY_HALF + GS_TCP_PICK_RAISE
SQUEEZE = _env("AK_SQUEEZE", 1.5 * MM)          # ~9-10 N/pad realised at 8 kN/m
# (1.0 mm / ~6 N in the first draft: over seven strokes the drive torque kept
# the pinch slipping in roll and the 1-3 N press crept the key 6.3 mm up
# through the pads, the pad overlap shrank and the pinch softened to 5.3 N; a
# square pinched across flats resists a roll torque with a normal-force couple
# of at most F x 5 mm, so 30 mN.m needs > 6 N/pad)
OPEN_EXTRA = 8.0 * MM
F_TOUCH_DOF = KEY_HALF + PAD_FACE_OFF + GS.finger_offset()
F_CLOSE_DOF = F_TOUCH_DOF - SQUEEZE
F_OPEN_DOF = F_TOUCH_DOF + OPEN_EXTRA
GRIP_BAND = (7.0, 14.0)        # N, mean pad force: the admittance trim only acts
GRIP_TRIM_STEP = 0.005 * MM    # outside it (m per frame) ...
GRIP_TRIM_MAX = 1.0 * MM       # ... within +-1 mm of F_CLOSE_DOF
GS_PICK_GRIP_BAND = (0.8, 2.5) # soft-gel pick/hold/lift; later phases use GRIP_BAND
GS_HOLD_STABLE_S = 0.20
GS_HOLD_MAX_S = _env("AK_GS_HOLD_MAX_S", 3.0)
GS_LIFT_LOST_FORCE_N = 0.5
GS_LIFT_GRIP_BAND = (
    _env("AK_GS_LIFT_FORCE_MIN_N", 1.2),
    _env("AK_GS_LIFT_FORCE_MAX_N", 4.0),
)
GS_LIFT_PRELOAD_S = _env("AK_GS_LIFT_PRELOAD_S", 0.15)
GS_GRIP_TRIM_STEP = _env("AK_GS_TRIM_STEP_MM", 0.02) * MM
GS_GRIP_TRIM_MAX = _env("AK_GS_TRIM_MAX_MM", 1.5) * MM
GS_FREE_GRIP_BAND = (3.0, 4.5)
GS_WORK_GRIP_BAND = (5.0, 6.5)
GS_MIN_FACE_GAP = 1.0 * MM
IMPRATIO = 10.0                # small-part pinch (plug_in_usb / hang_* lesson)
# pad fingertip collision box in the finger frame (FR3 URDF shape 47 / 53)
PAD_BOX_C = np.array([0.0, 7.58, 45.25]) * MM
PAD_BOX_H = np.array([8.75, 7.6, 9.25]) * MM

# ── screw mechanism (ThreadModel) ──────────────────────────────────────
PITCH = 2.34 * MM              # m/turn (measured crest spacing, right hand)
LEAD = PITCH / (2 * np.pi)     # m/rad
UNENGAGED_RISE = _env("AK_RISE_MM", 4.0) * MM   # head above the seat, threads unengaged
K_HELIX, C_HELIX = 3.0e4, 15.0  # N/m, N.s/m (explicit: k dt^2/m 0.65, c dt/m 0.63)
TAU_RUN0 = 0.0015              # N.m running thread drag, unloaded
MU_RUN = 0.0015                # N.m per N of axial thread load
SCREW_KD = 0.004               # N.m.s/rad viscous part of the thread
SCREW_ARMATURE = 2.0e-7        # kg.m^2 conditioning inertia for the explicit bristle
CARRIER_MASS = 0.010
STICTION_K = 2.0               # N.m/rad bristle: 5 mN.m -> 0.14 deg
PRELOAD_FRAC, PRELOAD_MIN, PRELOAD_MAX = 0.7, 0.0, 0.040
LOOSE_PRELOAD0 = 0.020
LOOSE_FREE_DEG = 10.0
PROBE_TAU = 0.005
LOOSEN_Q0_DEG = -0.3           # seated (just off the stop, pitfall 4.7)
SEAT_TOL_DEG = 0.6
LOOSEN_TARGET_DEG = 250.0      # back it off this far (>= 180 counts as loosened)
LOOSENED_MIN_DEG = 180.0       # the screwdriver-from-table tasks' threshold
TIGHT_TURN_MIN_DEG = 600.0     # of the 615 deg from the unengaged start

# ── expert ──────────────────────────────────────────────────────────────
STROKE_DEG = 96.0              # hand travel per stroke (90 + the ~3-4 deg of play)
STROKE_RATE = np.radians(60.0) # rad/s of hand orbit while turning
PRESS_LIM = (-0.2 * MM, 0.4 * MM)   # commanded end depth below the floor (servo)
T_RAMP = 0.25                  # s to ramp the orbit up to STROKE_RATE
TAU_TIGHT = 0.030              # N.m: once seated, creep the hand on until the drive
                               # torque MEASURED at the recess reaches this ...
OT_MAX_DEG = 25.0              # ... or this much hand over-travel (in-hand twist +
                               # recess give + the arm's ~8 deg orbit lag)
OT_RATE = np.radians(12.0)     # rad/s of hand orbit while torquing up
T_DWELL = 0.3                  # s at the end of a stroke: the arm lags the orbit
                               # command by ~8 deg at 60 deg/s and catches up here
UNWIND_RATE = np.radians(10.0) # rad/s of hand orbit back after a stroke, until the
TAU_UNWOUND = 0.0010           # recess carries less than this in the stroke's sense
UNWIND_MAX_DEG = {"stroke": 4.0, "seat": 20.0}
# a run-down stroke unwinds at most 4 deg (inside the +-7.7 deg play) and stops
# as soon as the drive torque reverses or the screw moves back: rotating the key
# back against the wall it leans on drags the free screw back with it (first
# draft: 20 deg of unwind turned the screw back 8 deg -- wall friction ~1.9 mN.m
# vs 1.7 mN.m of thread friction); after the seat, the 0.7 x seating-torque
# preload holds the screw and the in-hand twist + recess give (~20 deg at
# 30 mN.m) must come out before the extraction
PRESS_UNWIND_N = 0.3           # press while unwinding
PSI_START = {"tighten": np.radians(30.0), "loosen": np.radians(-60.0)}
                               # stroke start = the congruent hand angle nearest
                               # this (tighten turns clockwise, loosen counter-cw)
PSI_UNTILT = {"tighten": np.radians(-30.0), "loosen": np.radians(0.0)}
                               # the free key is orbited here before the untilt
                               # (joint margin 0.43-0.48 rad there vs 0.14 at -90)
MAX_STROKES = 10
HOVER_DZ = 10.0 * MM           # key end above the head top at the hover
LIFTOUT_DZ = 3.0 * MM          # key end above the head top between strokes
EXTRACT_DZ = 15.0 * MM
TILT_Z = 0.13                  # TCP height for the tilt / untilt
PRESS_N = 0.5                  # key -> screw vertical force while turning (light: an
                               # axial load on a pinch that slips in roll creeps it)
V_INSERT_FAST, V_INSERT_SLOW, V_INSERT_IN, V_INSERT_END = 10e-3, 3e-3, 6e-3, 2e-3
# the last 1.5 mm at 2 mm/s and the press servo only from 3.5 mm deep: at
# 6 mm/s onto the floor the key hit 17.7 N, above the pinch's ~17 N axial
# friction, and slid 2 mm up in the hand
T = dict(settle=0.5, descend=1.0, pre=0.3, close=0.6, hold=0.3, lift=0.9, lifthold=0.3,
         carry=1.4, tilt=3.0, hover=1.2, align=0.5, liftout=0.4, back=1.6, unwind=2.5,
         seat_hold=0.5, extract=0.6, up=1.2, untilt=3.0, carryback=1.6, lower=1.4,
         open=0.5, retreat=1.0, still=1.0, probe=1.0)
if GS.GS_ON:
    # The soft pads need a lower acceleration than the rigid fingertips. The
    # 80 mm move is unchanged; only its duration is GelSight-specific.
    T["lift"] = _env("AK_GS_LIFT_S", 1.8)
    T["tilt"] = _env("AK_GS_TILT_S", 5.0)
T_STILL_SETTLE = 0.4           # the arm tracker finishes the retreat in here
PLACE_ABOVE = 0.025            # carry back to this far above the place pose
T_INSERT_MAX = 3.0
T_BUDGET = 140.0
# cameras.  Primary: the whole cell from the -x side (the hand orbits on the
# +x side of the screw, so it is always BEHIND the key); second view: a
# close-up of the head from (-x, -y), low, so the key end in the recess, the
# and the head's height are readable.  Both share one fov.
CAM_TGT = np.array([_env("AK_CAM_TX", 0.050), _env("AK_CAM_TY", 0.050), Z0 + _env("AK_CAM_TZ", 0.075)])
CAM_OFF = np.array([_env("AK_CAM_OX", -0.52), _env("AK_CAM_OY", -0.20), _env("AK_CAM_OZ", 0.30)])
CAM2_TGT = np.array([_env("AK_CAM2_TX", 0.0), _env("AK_CAM2_TY", 0.0), Z0 + _env("AK_CAM2_TZ", 0.036)])
CAM2_OFF = np.array([_env("AK_CAM2_OX", -0.085), _env("AK_CAM2_OY", -0.060), _env("AK_CAM2_OZ", 0.063)])
CAM_FOV = _env("AK_CAM_FOV", 40.0)
KIT_COLORS = {"block_top": (0.93, 0.80, 0.10), "block_bottom": (0.93, 0.80, 0.10),
              "screw_visual": (0.46, 0.47, 0.50),
              "key_visual": (0.12, 0.12, 0.13)}
ORDER = ["settle", "descend", "pre", "close", "hold", "lift", "lifthold", "carry", "tilt",
         "hover", "align", "insert", "turn", "unwind", "liftout", "back", "reinsert",
         "seat_hold", "extract", "up", "untilt", "carryback", "lower", "open", "retreat",
         "still", "probe"]
HELD = ("hold", "lift", "lifthold", "carry", "tilt", "hover", "align", "insert", "turn",
        "unwind", "liftout", "back", "reinsert", "seat_hold", "extract", "up", "untilt",
        "carryback", "lower")
T_PLACE_MAX = 4.0


class _GraspFailure(RuntimeError):
    """Diagnostic terminal: no stable physical grasp was established."""


# ── small rotation helpers ──────────────────────────────────────────────
def Rz(a):
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


def Ry(a):
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]])


def Rx(a):
    c, s = np.cos(a), np.sin(a)
    return np.array([[1.0, 0.0, 0.0], [0.0, c, -s], [0.0, s, c]])


def Tm(R, p):
    M = np.eye(4)
    M[:3, :3] = R
    M[:3, 3] = p
    return M


def slerpR(Ra, Rb, u):
    qa, qb = HP.quat_of_R(Ra), HP.quat_of_R(Rb)
    if np.dot(qa, qb) < 0:
        qb = -qb
    r = wp.quat_slerp(wp.quat(*qa.tolist()), wp.quat(*qb.tolist()), float(u))
    return HP.R_of_q(np.array([r[0], r[1], r[2], r[3]]))


def wrap180(a):
    return (a + 180.0) % 360.0 - 180.0


def wrap90(a):
    return (np.asarray(a, float) + 45.0) % 90.0 - 45.0


# The F1 grasp: TCP pose in the key frame K.  Approach (TCP z) = -K_y (down
# onto the flat key), closing (TCP y) = K_z (across the long leg's inner /
# outer faces), pad width (TCP x) = K_x (along the leg, toward its end).
G_NOM = Tm(np.column_stack([[1.0, 0.0, 0.0], [0.0, 0.0, 1.0], [0.0, -1.0, 0.0]]),
           np.array([KEY_XP, TCP_H, KEY_LEG_Z]))


def R_key_flat(phi):
    """Key lying flat (K_y up), long leg pointing along yaw phi."""
    return Rz(phi) @ Rx(np.pi / 2)


def R_key_drive(psi):
    """Long leg vertical, end down; the key's flats (and the hand) at psi:
    K_y -> (cos psi, sin psi, 0), the hand points along -K_y."""
    return Rz(psi) @ Ry(np.pi / 2) @ Rx(np.pi / 2)


def key_flat_pose(phi, pinch_xy):
    R = R_key_flat(phi)
    p = np.array([pinch_xy[0], pinch_xy[1], Z0 + KEY_HALF + REST_CLEAR]) \
        - R @ np.array([KEY_XP, 0.0, KEY_LEG_Z])
    return Tm(R, p)


def key_drive_pose(psi, end_z):
    R = R_key_drive(psi)
    p = np.array([SCREW_XY[0], SCREW_XY[1], end_z]) - R @ np.array([KEY_END_X, 0.0, KEY_LEG_Z])
    return Tm(R, p)


def flats_psi_deg(q_screw_rad):
    """World angle of the recess flats (mod 90) for screw angle q."""
    return np.degrees(BLOCK_YAW) - np.degrees(q_screw_rad)


def congruent_psi(q_screw_rad, near_deg):
    f = flats_psi_deg(q_screw_rad)
    return float(f + 90.0 * np.round((near_deg - f) / 90.0))


def q_unengaged():
    """Screw angle (rad, < 0) with the head UNENGAGED_RISE above the seat."""
    return -UNENGAGED_RISE / LEAD


# ── the screw's thread / seat / probe model ─────────────────────────────
@wp.kernel
def _ak_thread_kernel(joint_q: wp.array(dtype=wp.float32), joint_qd: wp.array(dtype=wp.float32),
                      joint_f: wp.array(dtype=wp.float32), st: wp.array(dtype=wp.float32),
                      cz: int, cq: int, dz: int, dq: int, k_h: float, c_h: float, lead: float,
                      tau0: float, mu_r: float, k_b: float):
    # st = [anchor, preload, probe, F_axial, tau_friction, |tau_friction| peak]
    z = joint_q[cz]
    q = joint_q[cq]
    e = z - lead * q
    ed = joint_qd[dz] - lead * joint_qd[dq]
    fs = k_h * e + c_h * ed
    cap = tau0 + mu_r * wp.abs(fs) + st[1]
    anchor = st[0]
    d = q - anchor
    if wp.abs(k_b * d) > cap:
        anchor = q - wp.sign(d) * cap / k_b
    tau_f = -k_b * (q - anchor)
    st[0] = anchor
    st[3] = fs
    st[4] = tau_f
    st[5] = wp.max(st[5], wp.abs(tau_f))
    joint_f[dz] = -fs
    joint_f[dq] = fs * lead + tau_f + st[2]


class ThreadModel:
    """Per-substep generalised forces on the screw's two dofs: helix spring
    z = -LEAD q (this module's q is about -z, so clockwise = +q = down the
    thread), load-dependent elasto-plastic thread friction, seat preload,
    external probe torque.  One Warp kernel per substep (no host round
    trip); the host reads the state once per frame.  Copied from
    _screwdriver_table.ThreadModel (same kit screw) with this module's sign
    convention and constants."""

    def __init__(self, solver, model, j_z, j_q, q0, preload0):
        self._solver = solver
        qs = model.joint_q_start.numpy()
        ds = model.joint_qd_start.numpy()
        self.cz, self.cq = int(qs[j_z]), int(qs[j_q])
        self.dz, self.dq = int(ds[j_z]), int(ds[j_q])
        self.st = wp.array(np.array([q0, preload0, 0.0, 0.0, 0.0, 0.0], np.float32),
                           dtype=wp.float32, device=model.device)
        self._probe = 0.0
        self.refresh()

    def refresh(self):
        a = self.st.numpy()
        self.preload, self.F_ax, self.tau_f, self.peak_fric = (float(a[1]), float(a[3]),
                                                               float(a[4]), float(a[5]))

    def _set(self, idx_vals):
        a = self.st.numpy()
        for i, v in idx_vals:
            a[i] = v
        self.st.assign(a)

    def set_preload(self, tau, q_now):
        self._set([(1, float(tau)), (0, float(q_now))])
        self.preload = float(tau)

    @property
    def probe(self):
        return self._probe

    @probe.setter
    def probe(self, v):
        if float(v) != self._probe:
            self._probe = float(v)
            self._set([(2, self._probe)])

    def step(self, state_in, state_out, control, contacts, dt):
        wp.launch(_ak_thread_kernel, dim=1,
                  inputs=[state_in.joint_q, state_in.joint_qd, control.joint_f, self.st,
                          self.cz, self.cq, self.dz, self.dq, K_HELIX, C_HELIX, -LEAD,
                          TAU_RUN0, MU_RUN, STICTION_K])
        return self._solver.step(state_in, state_out, control, contacts, dt)

    def __getattr__(self, name):
        return getattr(self._solver, name)


# ── scene ───────────────────────────────────────────────────────────────
def _load(rel):
    return trimesh.load(KIT / rel, force="mesh")


def step_to_world() -> np.ndarray:
    """The toy-block STEP assembly frame -> world: screw axis on SCREW_XY,
    block yawed by BLOCK_YAW, block bottom on the table."""
    a = np.array([SCREW_AXIS_STEP[0], SCREW_AXIS_STEP[1], 0.0])
    return Tm(Rz(BLOCK_YAW), np.array([SCREW_XY[0], SCREW_XY[1], Z0])) @ Tm(np.eye(3), -a)


def build_scene(rig, mode: str) -> dict:
    b = rig.builder
    rig.add_robot(wp.transform(wp.vec3(*ROBOT_BASE.tolist()),
                               wp.quat_from_axis_angle(wp.vec3(0.0, 0.0, 1.0), ROBOT_YAW)))
    for dof in range(7):
        b.joint_target_kd[dof] = HP.ARM_KD_TASK
    for dof in (7, 8):
        b.joint_target_ke[dof] = FINGER_KE
        b.joint_target_kd[dof] = FINGER_KD
    set_finger_effort_limit(b, FINGER_F_MAX)
    for bl in ("fr3/fr3_leftfinger", "fr3/fr3_rightfinger"):
        bi = b.body_label.index(bl)
        set_body_mass(b, bi, HP.FINGER_MASS)
        for sid in b.body_shapes.get(bi, []):
            b.shape_material_mu[sid] = HP.PAD_MU

    rig.table(center_xy=(0.03, 0.10), half=0.32)

    # ── block (static scenery) ──────────────────────────────────────────
    T_sw = step_to_world()
    for stem in ("block_top", "block_bottom"):
        tm = _load(f"screw_block/{stem}.stl")
        tm.apply_transform(T_sw)
        mesh, c = make_newton_mesh(tm, sdf=True, sdf_resolution=256, narrow_band=0.0015,
                                   margin=0.0008)
        sid = b.add_shape_mesh(-1, mesh=mesh, xform=wp.transform(wp.vec3(*np.asarray(c, float)),
                                                                 wp.quat_identity()),
                               cfg=rig.cfg(mu=0.5, gap=0.0005, mu_torsional=HP.MU_TORSION),
                               label=stem)
        rig.shapes[stem] = [sid]
        rig.meshes[stem] = (tm, np.asarray(c, float))

    # ── screw: world -prismatic z-> carrier -revolute (-z)-> screw ──────
    # the THREAD between the two dofs is ThreadModel (helix + friction);
    # q = 0 / z = 0 is the seat (both hard stops)
    scr_full = _load("screw_block/screw_6_5.stl")
    head = subdiv(crop_box(scr_full, (None, None, HEAD_CROP_Z), (None, None, None)), 0.0008)
    head_w = head.copy()
    head_w.apply_transform(T_sw)
    scr_mesh, scr_c = make_newton_mesh(head_w, sdf=True, sdf_resolution=384,
                                       narrow_band=0.0015, margin=0.0002)
    scr_c = np.asarray(scr_c, float)
    car = b.add_link(xform=wp.transform(wp.vec3(*scr_c), wp.quat_identity()),
                     label="screw_carrier")
    b.add_shape_box(car, hx=0.002, hy=0.002, hz=0.002,
                    cfg=rig.cfg(density=1000.0, has_shape_collision=False, is_visible=False),
                    label="screw_carrier_shape")
    set_body_mass(b, car, CARRIER_MASS)
    j_z = b.add_joint_prismatic(
        parent=-1, child=car, axis=(0, 0, 1),
        parent_xform=wp.transform(wp.vec3(*scr_c), wp.quat_identity()),
        target_ke=0.0, target_kd=0.0, limit_lower=-0.00005,
        limit_upper=UNENGAGED_RISE + 0.0006)
    # the mesh vertices were baked in WORLD orientation (T_sw applied), so the
    # screw body starts at identity rotation; the joint rotates it about -z
    scr_body = b.add_link(xform=wp.transform(wp.vec3(*scr_c), wp.quat_identity()),
                          label="screw")
    s_scr = b.add_shape_mesh(scr_body, mesh=scr_mesh,
                             cfg=rig.cfg(mu=SCREW_MU, gap=0.0005, density=KEY_DENSITY,
                                         mu_torsional=HP.MU_TORSION, is_visible=False),
                             label="screw_shape")
    rig.shapes["screw"] = [s_scr]
    rig.meshes["screw"] = (head_w, scr_c)
    # visual: the whole screw (the shank shows between head and block while
    # the threads are unengaged)
    scr_vis = scr_full.copy()
    scr_vis.apply_transform(T_sw)
    vis_m, vis_c = make_newton_mesh(scr_vis, sdf=False)
    b.add_shape_mesh(scr_body, mesh=vis_m,
                     xform=wp.transform(wp.vec3(*(np.asarray(vis_c, float) - scr_c)),
                                        wp.quat_identity()),
                     cfg=rig.cfg(density=0.0, has_shape_collision=False), label="screw_visual")
    j_scr = b.add_joint_revolute(
        parent=car, child=scr_body, axis=(0.0, 0.0, -1.0),
        parent_xform=wp.transform_identity(), child_xform=wp.transform_identity(),
        target_ke=0.0, target_kd=SCREW_KD, armature=SCREW_ARMATURE,
        limit_lower=-12 * np.pi, limit_upper=0.0)
    b.add_articulation([j_z, j_scr])
    set_body_mass(b, scr_body, float(scr_full.volume * KEY_DENSITY))
    rig._joint_of["screw_z"] = j_z
    rig._joint_of["screw_joint"] = j_scr
    for scen in ("block_top", "block_bottom", "table"):
        rig.filter_labels("screw", scen)

    # ── the Allen key: a free body; colliders = bend mesh + leg BOX + tip mesh ─
    # The gripped stretch of the long leg (x 9..52 mm, a straight 5 x 5 mm
    # prism with 0.5 mm edge fillets) is an ANALYTIC BOX: newton collides
    # mesh-vs-box per TRIANGLE with GJK/MPR, and the fillet triangles beside
    # the pad's bottom edge came back with ~45 deg normals (per-contact dump:
    # force-weighted |n_z| 0.43-0.48, the key pushed 4-6 N into the table and
    # creeping out of the lifted pinch at ~0.9 mm/s, dropped in the tilt --
    # with the fingertips 1.7, 0.5 and 0.2 mm above the table alike).  Box-box
    # goes through MPR + a clipped face manifold: face normals.  The bend /
    # short leg (x <= 9) and the drive end (x >= 52, fine SDF) stay meshes,
    # and the full CAD mesh is the visual.  Only the fillets of that stretch
    # are dropped (0.21 mm^2 of a 25 mm^2 section).
    key_raw = _load("allen_key/allen_key.stl")
    c_K = 0.5 * (key_raw.bounds[0] + key_raw.bounds[1])        # body origin in K
    tip = subdiv(crop_box(key_raw, (KEY_TIP_CROP_X, None, None), (None, None, None)), 0.0006)
    bend = subdiv(crop_box(key_raw, (None, None, None), (KEY_BOX_X0, None, None)), 0.0012)
    T_K0 = key_flat_pose(KEY_YAW0, KEY_PINCH_XY)
    in_hand = os.environ.get("AK_START_IN_HAND", "0") == "1"
    G_start = G_NOM.copy()
    T_initial = T_K0.copy()
    if in_hand:
        G_start[1, 3] -= 6.0 * MM
        q_init = q_unengaged() if mode == "tighten" else np.radians(LOOSEN_Q0_DEG)
        psi_init = np.radians(congruent_psi(q_init, np.degrees(PSI_START[mode])))
        T_initial = key_drive_pose(psi_init, Z0 + HEAD_TOP_Z - LEAD * q_init + HOVER_DZ + 20 * MM)
    T_B0 = T_initial @ Tm(np.eye(3), c_K)
    key_body = b.add_body(xform=wp.transform(wp.vec3(*T_B0[:3, 3]),
                                             wp.quat(*HP.quat_of_R(T_B0[:3, :3]).tolist())),
                          label="allen_key")
    col = dict(mu=KEY_MU, gap=0.0005, density=KEY_DENSITY, mu_torsional=HP.MU_TORSION,
               is_visible=False)
    shapes = []
    for part, (tm, res, nb, mg) in {"key_tip": (tip, 256, 0.0012, 0.0002),
                                    "key_bend": (bend, 384, 0.0015, 0.0005)}.items():
        mesh, c = make_newton_mesh(tm, sdf=True, sdf_resolution=res, narrow_band=nb, margin=mg)
        off = np.asarray(c, float) - c_K
        shapes.append(b.add_shape_mesh(
            key_body, mesh=mesh, xform=wp.transform(wp.vec3(*off), wp.quat_identity()),
            cfg=rig.cfg(**col), label=part))
    box_c = np.array([0.5 * (KEY_BOX_X0 + KEY_TIP_CROP_X), 0.0, KEY_LEG_Z]) - c_K
    box_h = np.array([0.5 * (KEY_TIP_CROP_X - KEY_BOX_X0), KEY_HALF, KEY_HALF])
    shapes.append(b.add_shape_box(
        key_body, xform=wp.transform(wp.vec3(*box_c), wp.quat_identity()),
        hx=float(box_h[0]), hy=float(box_h[1]), hz=float(box_h[2]),
        cfg=rig.cfg(**col), label="key_leg"))
    vis_mesh, vis_c = make_newton_mesh(key_raw, sdf=False)
    b.add_shape_mesh(key_body, mesh=vis_mesh,
                     xform=wp.transform(wp.vec3(*(np.asarray(vis_c, float) - c_K)),
                                        wp.quat_identity()),
                     cfg=rig.cfg(density=0.0, has_shape_collision=False), label="key_visual")
    rig.shapes["allen_key"] = shapes
    set_body_mass(b, key_body, float(key_raw.volume * KEY_DENSITY))
    key_full = subdiv(key_raw, 0.0015)
    rig.meshes["allen_key"] = (key_full, c_K)
    HP.filter_arm_links(rig, "allen_key")
    HP.filter_statics_and_ground(rig)

    return {"in_hand": in_hand, "G_start": G_start, "T_initial": T_initial,
            "T_sw": T_sw, "c_K": c_K, "T_K0": T_K0, "key_raw": key_raw, "tip": tip,
            "head_w": head_w, "scr_c": scr_c, "j_scr": j_scr, "j_z": j_z,
            "box_c": box_c, "box_h": box_h}


# ── analysis helpers ────────────────────────────────────────────────────
def _R_of_q(q):
    x, y, z, w = q
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def _R_of_q_batch(q):
    """Vectorized counterpart of _R_of_q for xyzw quaternions."""
    q = np.asarray(q, dtype=float)
    x, y, z, w = np.moveaxis(q, -1, 0)
    R = np.empty(q.shape[:-1] + (3, 3), dtype=float)
    R[..., 0, 0] = 1 - 2 * (y*y + z*z)
    R[..., 0, 1] = 2 * (x*y - z*w)
    R[..., 0, 2] = 2 * (x*z + y*w)
    R[..., 1, 0] = 2 * (x*y + z*w)
    R[..., 1, 1] = 1 - 2 * (x*x + z*z)
    R[..., 1, 2] = 2 * (y*z - x*w)
    R[..., 2, 0] = 2 * (x*z - y*w)
    R[..., 2, 1] = 2 * (y*z + x*w)
    R[..., 2, 2] = 1 - 2 * (x*x + y*y)
    return R


def sat_overlap_batch(Ra, ca, ha, Rb, cb, hb):
    """Vectorized SAT with the scalar function's axis order and early exit."""
    Ra, ca, Rb, cb = map(np.asarray, (Ra, ca, Rb, cb))
    ha, hb = np.asarray(ha), np.asarray(hb)
    axes = [Ra[..., :, i] for i in range(3)]
    axes.extend(Rb[..., :, i] for i in range(3))
    valid = [np.ones(len(Ra), dtype=bool) for _ in range(6)]
    for i in range(3):
        for j in range(3):
            cross = np.cross(Ra[..., :, i], Rb[..., :, j])
            norm = np.linalg.norm(cross, axis=-1)
            ok = norm > 1e-6
            axis = np.zeros_like(cross)
            axis[ok] = cross[ok] / norm[ok, None]
            axes.append(axis)
            valid.append(ok)
    L = np.stack(axes, axis=1)
    valid = np.stack(valid, axis=1)
    d = cb - ca
    ra = np.einsum("fki,fij->fkj", L, Ra)
    rb = np.einsum("fki,fij->fkj", L, Rb)
    overlap = (np.einsum("fki,i->fk", np.abs(ra), ha)
               + np.einsum("fki,i->fk", np.abs(rb), hb)
               - np.abs(np.einsum("fki,fi->fk", L, d)))
    overlap[~valid] = np.inf
    separated = overlap < 0.0
    first = np.argmax(separated, axis=1)
    any_separated = separated.any(axis=1)
    return np.where(any_separated, overlap[np.arange(len(overlap)), first],
                    overlap.min(axis=1))

def sat_overlap(Ra, ca, ha, Rb, cb, hb) -> float:
    """Penetration depth of two oriented boxes (separating-axis test over the
    15 axes; < 0 = separated by that much)."""
    axes = [Ra[:, i] for i in range(3)] + [Rb[:, i] for i in range(3)]
    for i in range(3):
        for j in range(3):
            c = np.cross(Ra[:, i], Rb[:, j])
            n = np.linalg.norm(c)
            if n > 1e-6:
                axes.append(c / n)
    d = cb - ca
    best = 1e9
    for L in axes:
        ov = float(np.sum(ha * np.abs(Ra.T @ L)) + np.sum(hb * np.abs(Rb.T @ L)) - abs(d @ L))
        if ov < 0.0:
            return ov
        best = min(best, ov)
    return best



def pad_key_overlap_reference(states_npz, box_c, box_h):
    """Historical per-frame implementation retained for benchmark parity."""
    d = np.load(states_npz, allow_pickle=True)
    lab = [str(x) for x in d["body_labels"]]
    bq = d["body_q"]
    ik = lab.index("allen_key")
    fl = [lab.index("fr3/fr3_leftfinger"), lab.index("fr3/fr3_rightfinger")]
    out = np.zeros((len(d["t"]), 2))
    for f in range(len(d["t"])):
        Rk = _R_of_q(bq[f, ik, 3:])
        ck = bq[f, ik, :3] + Rk @ box_c
        for s, fi in enumerate(fl):
            Rf = _R_of_q(bq[f, fi, 3:])
            out[f, s] = sat_overlap(
                Rf, bq[f, fi, :3] + Rf @ PAD_BOX_C, PAD_BOX_H,
                Rk, ck, box_h)
    return np.asarray(d["t"], float), out


def pad_key_overlap(states_npz, box_c, box_h, *, states=None):
    """Vectorized all-frame fingertip-pad versus key-leg SAT.

    states may be (t, body_labels, body_q) from an existing RolloutQA
    to avoid reopening and decompressing rollout_states.npz.
    """
    if states is None:
        with np.load(states_npz, allow_pickle=True) as d:
            t = np.asarray(d["t"], float)
            labels = [str(x) for x in d["body_labels"]]
            bq = np.asarray(d["body_q"])
    else:
        t, labels, bq = states
        t = np.asarray(t, float)
        labels = [str(x) for x in labels]
        bq = np.asarray(bq)
    ik = labels.index("allen_key")
    finger_indices = [
        labels.index("fr3/fr3_leftfinger"),
        labels.index("fr3/fr3_rightfinger"),
    ]
    key_pose = bq[:, ik]
    Rk = _R_of_q_batch(key_pose[:, 3:])
    ck = key_pose[:, :3] + np.einsum("fij,j->fi", Rk, box_c)
    out = np.empty((len(t), 2), dtype=float)
    for side, fi in enumerate(finger_indices):
        finger_pose = bq[:, fi]
        Rf = _R_of_q_batch(finger_pose[:, 3:])
        cf = (finger_pose[:, :3]
              + np.einsum("fij,j->fi", Rf, PAD_BOX_C))
        out[:, side] = sat_overlap_batch(
            Rf, cf, PAD_BOX_H, Rk, ck, box_h)
    return t, out


# ── the rollout ─────────────────────────────────────────────────────────
def run(mode: str):
    assert mode in ("tighten", "loosen")
    name = f"{mode}_screw_with_allen_key_from_table"
    stop_at = os.environ.get("AK_STOP", "")
    grasp_check = os.environ.get("AK_GRASP_CHECK", "0") == "1"
    if grasp_check and os.environ.get("TB_COLLECT_DIR"):
        raise RuntimeError("AK_GRASP_CHECK is diagnostic only and cannot publish a dataset episode")
    rig = (appendix_rig(name, rig_cls=GS.GelSightRig, gel_config=GS.GEL_CFG)
           if GS.GS_ON else appendix_rig(name))
    if GS.GS_ON:
        # Allen-key contact is made at the tip zone. The case gel is 25.25 x
        # 20.75 mm while the optical crop is only 18.6 x 14.3 mm; the old
        # centred crop therefore reported a zero raster for genuine contacts
        # on the un-imaged elastomer margin. Expert data records a mechanics
        # pressure grid, not tactile RGB, so cover the complete physical gel
        # surface and retain the same grid resolution. This changes only the
        # calibrated footprint: mounting geometry and contact physics do not
        # move. The switch permits exact legacy A/B runs.
        if os.environ.get("AK_GS_PRESSURE_FULL_PAD", "1") != "0":
            from dataclasses import replace
            from force_bench.tactile.rig import GEL_PAD_H, GEL_PAD_W
            rig.gel_config = replace(rig.gel_config,
                                     width_m=GEL_PAD_W, height_m=GEL_PAD_H)
    rig.hard_joint_limits = True              # the seat is a HARD stop
    rig.solver_options["impratio"] = IMPRATIO
    h = build_scene(rig, mode)
    if GS.GS_ON:
        GS.hydroelastic(rig, "allen_key")
        GS.mount(rig, case_tip_extend_m=GS_TIP_EXTEND)
    b = rig.builder
    c_K = h["c_K"]
    T_K0 = h["T_K0"]

    # ── arm start: parked above the pick, elbow-up branch ───────────────
    in_hand = h["in_hand"]
    if in_hand and not GS.GS_ON:
        raise ValueError("AK_START_IN_HAND requires GelSight")
    T_tcp_pick = h["T_initial"] @ h["G_start"]
    p_pick, R_pick = T_tcp_pick[:3, 3], T_tcp_pick[:3, :3]
    p_park = p_pick.copy() if in_hand else p_pick + np.array([0.0, 0.0, 0.060])
    jq = rig.ik.joint_q.numpy()
    jq[0, :7] = ARM_SEED
    rig.ik.joint_q.assign(jq)
    q_start = rig.solve_arm_start(p_park, HP.quat_of_R(R_pick))
    f_start = F_TOUCH_DOF - 0.3 * MM if in_hand else F_OPEN_DOF
    b.joint_q[7:9] = [f_start, f_start]
    b.joint_target_q[7:9] = [f_start, f_start]
    T_off = HP.tcp_offset_from_link7(rig)
    print(f"[{name}] arm start q {np.round(q_start[:7], 3)}, TCP err "
          f"{np.linalg.norm(rig.ik.tcp_pose()[:3] - p_park) / MM:.2f} mm")

    # screw start: tighten = threads unengaged (head UNENGAGED_RISE up),
    # loosen = seated
    j_scr, j_z = h["j_scr"], h["j_z"]
    q0 = q_unengaged() if mode == "tighten" else np.radians(LOOSEN_Q0_DEG)
    z0 = -LEAD * q0
    b.joint_q[int(b.joint_q_start[j_scr])] = float(q0)
    b.joint_q[int(b.joint_q_start[j_z])] = float(z0)
    print(f"[{name}] screw start {np.degrees(q0):.1f} deg, head {z0 / MM:.2f} mm above the seat")

    cam_t, cam2_t = CAM_TGT.copy(), CAM2_TGT.copy()
    cam_p, cam2_p = cam_t + CAM_OFF, cam2_t + CAM2_OFF
    # Dataset RGB uses the same task-authored external view as the rollout
    # recorder.  It is a fixed world camera, never a wrist-mounted camera.
    rig.collection_camera = {"position": cam_p.copy(), "target": cam_t.copy(),
                             "fov_deg": float(CAM_FOV)}
    rig.collection_fixed_camera = rig.collection_camera
    # Rigid side mount expressed through the TCP frame.  FR3 TCP +z is the
    # tool/finger approach direction; SensorTiledCamera looks along camera -z.
    # Positioning the camera 55 mm to TCP +x keeps it outside the wrist/finger
    # silhouette, while the fixed target 110 mm along +z frames the key tip,
    # screw and block.  This look-at is evaluated ONCE to define
    # T_link7_camera; runtime capture never looks at privileged task state.
    wrist_position_tcp = np.array([
        _env("AK_WRIST_CAM_PX", 0.055), _env("AK_WRIST_CAM_PY", 0.0),
        _env("AK_WRIST_CAM_PZ", -0.035)])
    wrist_target_tcp = np.array([
        _env("AK_WRIST_CAM_TX", 0.0), _env("AK_WRIST_CAM_TY", 0.0),
        _env("AK_WRIST_CAM_TZ", 0.110)])
    wrist_up_tcp = np.array([0.0, 1.0, 0.0])
    T_link_camera = wrist_mount_from_tcp(
        T_off, wrist_position_tcp, wrist_target_tcp, up_tcp=wrist_up_tcp)
    rig.collection_wrist_camera = {
        "link_label": "fr3/fr3_link7",
        "T_link_camera": T_link_camera,
        "mount_frame": "fr3/fr3_hand_tcp",
        "position_tcp": wrist_position_tcp,
        "target_tcp": wrist_target_tcp,
        "up_tcp": wrist_up_tcp,
        "optical_axis": "camera -Z points from position_tcp to target_tcp",
        "fov_deg": _env("AK_WRIST_CAM_FOV", 72.0),
    }
    if os.environ.get("AK_PREVIEW"):
        # camera contact sheet from saved states, no physics (HP.preview_cameras)
        rig.finalize(probes=[], cam_pos=cam_p, cam_target=cam_t, record=False)
        HP.preview_cameras(
            rig, os.environ["AK_PREVIEW"],
            [float(v) for v in os.environ.get("AK_PREVIEW_T", "2.6,8.6,12,16,20").split(",")],
            HP.parse_cams(os.environ.get(
                "AK_PREVIEW_CAMS",
                f"{','.join(map(str, cam_t))}:{','.join(map(str, cam_p - cam_t))},{CAM_FOV};"
                f"{','.join(map(str, cam2_t))}:{','.join(map(str, cam2_p - cam2_t))},{CAM_FOV}")),
            os.environ.get("AK_PREVIEW_OUT", str(rig.out_dir / "camera_preview.png")),
            fov_deg=CAM_FOV)
        return None
    rig.finalize(probes=["allen_key"], cam_pos=cam_p, cam_target=cam_t, record=False)
    if not grasp_check:
        rig.rec = RolloutRecorder(rig.model, rig.out_dir, cam_pos=cam_p, cam_target=cam_t,
                                  fps=rig.fps, fov_deg=float(CAM_FOV),
                                  cam2_pos=cam2_p, cam2_target=cam2_t)
    model = rig.model
    seat_finger_ke_scale = float(os.environ.get(
        "AK_GS_SEAT_FINGER_KE_SCALE", "1.0"))
    if not 1.0 <= seat_finger_ke_scale <= 1.25:
        raise ValueError("AK_GS_SEAT_FINGER_KE_SCALE must be in [1.0, 1.25]")
    seat_press_deadband = float(os.environ.get(
        "AK_GS_SEAT_PRESS_DEADBAND_N", "0.3"))
    if (not np.isfinite(seat_press_deadband)
            or not 0.1 <= seat_press_deadband <= 0.3):
        raise ValueError(
            "AK_GS_SEAT_PRESS_DEADBAND_N must be finite and in [0.1, 0.3]")
    seat_grip_min = float(os.environ.get("AK_GS_SEAT_GRIP_MIN_N", "10.0"))
    seat_grip_max = float(os.environ.get("AK_GS_SEAT_GRIP_MAX_N", "12.0"))
    if (not np.isfinite(seat_grip_min) or not np.isfinite(seat_grip_max)
            or not 10.0 <= seat_grip_min < seat_grip_max <= 14.0):
        raise ValueError(
            "AK_GS_SEAT_GRIP_MIN_N/AK_GS_SEAT_GRIP_MAX_N must be finite "
            "and satisfy 10.0 <= min < max <= 14.0")
    seat_grip_target = (seat_grip_min, seat_grip_max)
    seat_grip_is_default = seat_grip_target == (10.0, 12.0)
    # The FR3 is authored first, so its finger drives are dofs 7 and 8.
    # Read the finalized model -- not the builder -- because GS_FINGER_KE may
    # have overridden the authored gains in GelSightRig.finalize().
    finger_ke_base = np.asarray(model.joint_target_ke.numpy()[7:9],
                                dtype=float).copy()
    if not np.all(np.isfinite(finger_ke_base)) or np.any(finger_ke_base <= 0.0):
        raise RuntimeError("initialized finger stiffness must be finite and positive")
    # kit colours (after the recorder's studio palette): yellow block, grey
    # screw, black key
    sc = model.shape_color.numpy()
    labels = list(model.shape_label)
    for lbl, colr in KIT_COLORS.items():
        sc[labels.index(lbl)] = colr
    model.shape_color.assign(sc)
    rig.collide_every_substep = True          # per-substep collide throughout
    rig.solver = make_solver(rig.model, iterations=20, **rig.solver_options)
    q_scr = int(model.joint_q_start.numpy()[j_scr])
    q_car = int(model.joint_q_start.numpy()[j_z])
    for state in (rig.s0, rig.s1):
        jqs = state.joint_q.numpy()
        jqs[q_scr] = float(q0)
        jqs[q_car] = float(z0)
        state.joint_q.assign(jqs)
        newton.eval_fk(model, state.joint_q, state.joint_qd, state)
    thread = ThreadModel(rig.solver, model, j_z, j_scr, float(q0),
                         LOOSE_PRELOAD0 if mode == "loosen" else 0.0)
    rig.solver = thread
    seat_notify_flag = None
    if seat_finger_ke_scale > 1.0:
        from newton import ModelFlags
        if not hasattr(ModelFlags, "JOINT_DOF_PROPERTIES"):
            raise RuntimeError(
                "Newton ModelFlags.JOINT_DOF_PROPERTIES is required for "
                "runtime finger stiffness updates")
        notify_model_changed = getattr(
            rig.solver, "notify_model_changed", None)
        if not callable(notify_model_changed):
            raise RuntimeError(
                "active solver does not provide callable notify_model_changed")
        seat_notify_flag = ModelFlags.JOINT_DOF_PROPERTIES
        # Validate the installed Newton/solver interface before the 52 s
        # rollout. No model write is needed: notify the initialized gains.
        notify_model_changed(seat_notify_flag)
        print(
            f"[AK_SEAT_GRIP_INIT] newton={getattr(newton, '__version__', 'unknown')} "
            f"base_ke={finger_ke_base.tolist()} "
            f"target_scale={seat_finger_ke_scale:.3f} "
            "notify=ModelFlags.JOINT_DOF_PROPERTIES status=ok", flush=True)
    # State-only policy QA definition.  Thresholds are references to the
    # existing constants; full success remains with verdict(), whose probe and
    # torque evidence cannot be inferred from a final policy state.
    rig.policy_qa_spec = {
        "kind": "allen_key", "mode": mode,
        "screw_q_index": q_scr, "screw_z_index": q_car,
        "start_deg": float(np.degrees(q0)),
        "turn_min_deg": float(TIGHT_TURN_MIN_DEG),
        "loosen_min_deg": float(LOOSENED_MIN_DEG),
        "lead_mm_per_rad": float(LEAD / MM),
        "open_finger_dof_m": float(F_OPEN_DOF),
        "closed_finger_dof_m": float(F_CLOSE_DOF),
        "link7_body_index": int(rig.body_index("fr3/fr3_link7")),
        "T_link7_tcp": np.asarray(T_off, float).tolist(),
        "retreat_min_m": 0.050,
        "robot_stop_speed_m_s": 0.005,
        "robot_stop_duration_s": float(T_STILL_SETTLE),
    }

    key_lbls = ["key_tip", "key_leg", "key_bend"]
    rig.probes["padL"] = HP.PairProbe(model, "fr3/fr3_leftfinger", key_lbls)
    rig.probes["padR"] = HP.PairProbe(model, "fr3/fr3_rightfinger", key_lbls)
    rig.probes["key_table"] = HP.PairProbe(model, "allen_key", ["table"])
    rig.probes["key_block"] = HP.PairProbe(model, "allen_key", ["block_top", "block_bottom"])
    rig.probes["key_screw"] = HP.PairProbe(model, "allen_key", ["screw_shape"])
    rig.probes["robot_key"] = RobotContactProbe(model, ["allen_key"])
    rig.probes["robot_screw"] = RobotContactProbe(model, ["screw"],
                                                  static_shapes=["block_top", "block_bottom"])
    drive = DriveContacts(model, rig.shapes["allen_key"], rig.shapes["screw"])

    ki = rig.body_index("allen_key")
    i7 = rig.body_index("fr3/fr3_link7")
    T_bK = Tm(np.eye(3), -c_K)                # key body frame -> K
    weight = float(h["key_raw"].volume * KEY_DENSITY * 9.81)
    v_low = np.asarray(h["key_raw"].vertices[::5], float)
    trk = HP.JointTracker(rig, q_start)
    droop = HP.DroopComp()

    def last(nm, key="force"):
        # PairProbe filters contacts to key shapes, unlike total gel load.
        hh = rig.probes[nm].history
        return hh[-1][key] if hh else 0.0

    def last_vec(nm):
        hh = rig.probes[nm].history
        return np.asarray(hh[-1]["vec"], float) if hh else np.zeros(3)

    def key_T(bq):
        return world_T(bq[ki]) @ T_bK

    def tcp_T(bq):
        return world_T(bq[i7]) @ T_off

    def screw_qz():
        jq_ = rig.s0.joint_q.numpy()
        return float(jq_[q_scr]), float(jq_[q_car])

    def drive_tau():
        return abs(float(drive.history[-1]["tau"])) if drive.history else 0.0

    def drive_tau_dir():
        """Drive torque at the recess in the stroke's sense (> 0 = the key
        still turns the screw the way the stroke did).  DriveContacts' tau is
        about +z; clockwise (+q here) is -z."""
        return -sign * float(drive.history[-1]["tau"]) if drive.history else 0.0

    # Explicit policy-only physics interface.  Scene capture returns this
    # object with the finalized model, mechanism wrapper, probes and geometry;
    # it never exposes or calls the expert control callback/state machine.
    from force_bench.policy.allen_key_runtime import (
        AllenKeyGeometryContext, AllenKeyPolicyRuntime,
        AllenKeyPolicyThresholds)
    key_loc_policy = rig.meshes["allen_key"][0].copy()
    key_loc_policy.apply_translation(-c_K)
    tip_loc_policy = h["tip"].copy()
    tip_loc_policy.apply_translation(-c_K)
    screw_loc_policy = h["head_w"].copy()
    screw_loc_policy.apply_translation(-h["scr_c"])
    recess_vertices_policy = screw_loc_policy.vertices
    recess_vertices_policy = recess_vertices_policy[
        (np.abs(recess_vertices_policy[:, 0]) < 0.0045)
        & (np.abs(recess_vertices_policy[:, 1]) < 0.0045)
        & (recess_vertices_policy[:, 2]
           > (RECESS_FLOOR_Z - HEAD_CROP_Z) - 0.0042 - 0.001)]
    policy_geometry = AllenKeyGeometryContext(
        key_local_mesh=key_loc_policy,
        tip_local_mesh=tip_loc_policy,
        screw_local_mesh=screw_loc_policy,
        screw_recess_points=np.asarray(recess_vertices_policy, float),
        block_meshes={stem: rig.meshes[stem]
                      for stem in ("block_top", "block_bottom")},
        key_box_center=np.asarray(h["box_c"], float),
        key_box_half=np.asarray(h["box_h"], float),
        table_z_m=float(Z0),
        envelope_low=np.array([-0.25, -0.25, Z0 - 0.01]),
        envelope_high=np.array([0.35, 0.45, Z0 + 0.40]))
    rig.policy_physics = AllenKeyPolicyRuntime(
        rig=rig, thread=thread, drive_contacts=drive, mode=mode,
        q_screw_index=q_scr, q_carriage_index=q_car,
        key_body_index=ki, link7_body_index=i7,
        T_body_key=T_bK, T_link7_tcp=T_off,
        key_end_local=np.array([KEY_END_X, 0.0, KEY_LEG_Z]),
        key_vertices_local=np.asarray(h["key_raw"].vertices[::5], float),
        key_center_mass_local=np.asarray(h["key_raw"].center_mass, float),
        screw_xy=SCREW_XY, head_top_z_m=Z0 + HEAD_TOP_Z,
        block_yaw_rad=BLOCK_YAW, key_weight_N=weight, in_hand=in_hand,
        return_reference_world=(
            np.asarray(h["T_K0"][:3, 3], float) if in_hand else None),
        return_reference_source=(
            "nominal_table_pose_T_K0" if in_hand
            else "first_measured_tool_pose"),
        finger_ke_base=finger_ke_base,
        finger_ke_scale=seat_finger_ke_scale,
        notify_flag=seat_notify_flag,
        thresholds=AllenKeyPolicyThresholds(
            turn_min_deg=TIGHT_TURN_MIN_DEG,
            seat_angle_tolerance_deg=SEAT_TOL_DEG,
            head_rise_tolerance_m=0.2 * MM,
            drive_torque_min_Nm=0.8 * TAU_TIGHT,
            drive_contact_min_Nm=0.003,
            contact_free_N=CONTACT_FREE_N,
            insertion_depth_m=2.0 * MM,
            radial_error_m=1.0 * MM,
            flats_error_deg=15.0,
            preload_fraction=PRELOAD_FRAC,
            preload_min_Nm=PRELOAD_MIN,
            preload_max_Nm=PRELOAD_MAX,
            preload_release_deg=LOOSE_FREE_DEG,
            probe_torque_Nm=PROBE_TAU,
            probe_window_s=T["probe"],
            probe_max_rotation_deg=1.0,
            retreat_min_m=0.050,
            stop_speed_m_s=0.005,
            stop_duration_s=T_STILL_SETTLE,
            # Expert release uses the mounted task joint coordinate.  With
            # GelSight, each DOF includes finger_offset(); the original 1 mm
            # release tolerance remains unchanged.
            release_finger_dof_m=max(0.0, F_OPEN_DOF - 1.0 * MM),
            tool_stop_speed_m_s=0.002),
        geometry=policy_geometry)

    # ── expert state ────────────────────────────────────────────────────
    sign = 1.0 if mode == "tighten" else -1.0        # screw q direction
    dpsi = -sign                                      # hand orbit direction
    near0 = np.degrees(PSI_START[mode])
    psi0 = np.radians(congruent_psi(q0, near0))
    st = dict(ph="settle", t0=0.0, t_start={"settle": 0.0}, G=G_NOM.copy(), G_n=0,
              corr=np.zeros(3), ef=np.zeros(3), p=p_park.copy(), R=R_pick.copy(),
              f=F_OPEN_DOF, psi=float(psi0), psi_start=float(psi0), stroke=0,
              z_end=0.0, press=0.0, seated=False, t_seat=None, tau_seat=0.0,
              preload=LOOSE_PRELOAD0 if mode == "loosen" else 0.0, trim=0.0,
              released=(mode == "tighten"), done_turning=False, final=False,
              probe=0.0, from_p=None, from_R=None, psi_end=None, place_z=None,
              ins_depth=[], G_log=[], strokes=[], unwinds=[], turn_sub="run", t_sub=0.0,
              psi_seat=None, tau_pk=0.0, unw_ok=0,
              grip_stable_frames=0, grip_lost_frames=0, grasp_ref=None,
              lift_preload=False, seat_finger_ke_scale=1.0,
              seat_finger_ke_dirty=False,
              seat_trim_requested=0.0, seat_trim_actual=0.0,
              seat_trim_floor_saturated=False,
              seat_grip_ramp=0.0,
              seat_grip_effective_min=10.0,
              seat_grip_effective_max=12.0,
              seat_grip_trim_saturated=False)
    if in_hand:
        st.update(ph="hold", t_start={"hold": 0.0}, G=h["G_start"].copy(),
                  f=f_start, trim=f_start-F_CLOSE_DOF, t_starts=[("hold", 0.0)])
        print("[AK_IN_HAND] free tool initialized in operating pose", flush=True)
    key_com_z0 = float((key_T(rig.s0.body_q.numpy())[:3, :3] @
                        h["key_raw"].center_mass + key_T(rig.s0.body_q.numpy())[:3, 3])[2])
    order = ORDER
    log = []

    def grasp_check_report():
        state = rig.s0
        bq = state.body_q.numpy()
        TK, Tt = key_T(bq), tcp_T(bq)
        jq = state.joint_q.numpy()
        fingers = np.asarray(jq[7:9], float)
        proud = GS.finger_offset()
        face_gap = 2.0 * (float(fingers.mean()) - PAD_FACE_OFF - proud)
        pressures, valid = {}, []
        for pad in ("gel_left", "gel_right"):
            frames = getattr(rig, "tactile_frames", {}).get(pad, ())
            if frames:
                frame = frames[-1]
                pressure = np.asarray(frame.pressure_pa)
                raster_valid = not (frame.total_normal_force_n > 1.0e-6 and
                                    not np.any(pressure > 0.0))
                pressures[pad] = {"max_pa": float(pressure.max()),
                                  "nonzero": int(np.count_nonzero(pressure)),
                                  "raster_valid": bool(raster_valid)}
                valid.append(bool(raster_valid))
            else:
                pressures[pad] = {"max_pa": 0.0, "nonzero": 0}
                valid.append(False)
        key_com_z = float((TK[:3, :3] @ h["key_raw"].center_mass + TK[:3, 3])[2])
        lift = key_com_z - key_com_z0
        forces = [last("padL"), last("padR")]
        body_qd = state.body_qd.numpy()[ki]
        # Newton spatial vectors are [linear_xyz, angular_xyz].
        linear_speed = float(np.linalg.norm(body_qd[:3]))
        return {"mode": "grasp_check", "complete_task_qa": False,
                "gelsight": bool(GS.GS_ON),
                "case_tip_extend_m": float(GS_TIP_EXTEND),
                "tcp_pick_raise_m": float(GS_TCP_PICK_RAISE),
                "case_table_clearance_m": float(GS_CASE_TABLE_CLEAR),
                "T_world_tcp": Tt.tolist(),
                "T_world_tool": TK.tolist(),
                "T_tcp_tool": (np.linalg.inv(Tt) @ TK).tolist(),
                "finger_target_dof_m": float(st["f"]),
                "finger_actual_dof_m": fingers.tolist(),
                "effective_face_gap_m": face_gap,
                "pad_normal_force_n": forces,
                "tactile_valid": valid, "pressure": pressures,
                "tool_lift_m": lift, "tool_linear_speed_m_s": linear_speed,
                "stable_hold": bool(lift > 0.050 and min(forces) > 0.5
                                    and linear_speed < 0.02)}

    def grasp_phase_diagnostic(t, target):
        state = rig.s0
        bq = state.body_q.numpy()
        TK, Tt = key_T(bq), tcp_T(bq)
        relative = np.linalg.inv(Tt) @ TK
        if st["grasp_ref"] is None:
            st["grasp_ref"] = relative.copy()
        delta = relative[:3, 3] - st["grasp_ref"][:3, 3]
        rotation_delta = st["grasp_ref"][:3, :3].T @ relative[:3, :3]
        rotation_angle = float(np.arccos(np.clip(
            0.5 * (np.trace(rotation_delta) - 1.0), -1.0, 1.0)))
        jq = state.joint_q.numpy()
        fingers = np.asarray(jq[7:9], float)
        face_gap = 2.0 * (float(fingers.mean()) - PAD_FACE_OFF - GS.finger_offset())
        pressures = {}
        for pad in ("gel_left", "gel_right"):
            frames = getattr(rig, "tactile_frames", {}).get(pad, ())
            frame = frames[-1] if frames else None
            pressure = (np.asarray(frame.pressure_pa) if frame is not None
                        else np.zeros((0,), dtype=np.float32))
            raster_valid = bool(frame is not None and
                                not (frame.total_normal_force_n > 1.0e-6 and
                                     not np.any(pressure > 0.0)))
            pressures[pad] = {"max_pa": float(pressure.max()) if pressure.size else 0.0,
                              "nonzero": int(np.count_nonzero(pressure)),
                              "raster_valid": raster_valid}
        TK0 = key_T(rig.s0.body_q.numpy())
        key_com_z = float((TK0[:3, :3] @ h["key_raw"].center_mass + TK0[:3, 3])[2])
        payload = {"event": "grasp_phase", "t": float(t), "phase": st["ph"],
                   "finger_target_dof_m": float(target),
                   "finger_actual_dof_m": fingers.tolist(),
                   "effective_face_gap_m": face_gap,
                   "gel_force_n": [last("padL"), last("padR")],
                   "pressure": pressures,
                   "tcp_tool_translation_delta_m": delta.tolist(),
                   "tcp_tool_rotation_delta_rad": rotation_angle,
                   "tool_lift_m": key_com_z - key_com_z0,
                   "trim_m": float(st["trim"]),
                   "trim_at_limit": bool(abs(st["trim"]) >=
                                         (GS_GRIP_TRIM_MAX if GS.GS_ON else
                                          GRIP_TRIM_MAX) - 1e-12)}
        print("GRASP_DIAG " + json.dumps(payload), flush=True)

    def go(ph, t):
        q_, z_ = screw_qz()
        print(f"t={t:6.2f}s -> {ph}   screw {np.degrees(q_):8.2f} deg (head +{z_ / MM:5.2f} mm)  "
              f"pads {last('padL'):5.2f}/{last('padR'):5.2f} N  key-screw {last('key_screw'):5.2f} N"
              f"  tau {drive_tau() * 1000:5.1f} mN.m")
        st["ph"], st["t0"] = ph, t
        st["t_start"].setdefault(ph, t)
        st.setdefault("t_starts", []).append((ph, t))
        st["from_p"], st["from_R"] = st["p"].copy(), st["R"].copy()
        if stop_at and ph == stop_at:
            raise StopRun

    def frac(t, ph=None):
        return min(1.0, (t - st["t0"]) / T[ph or st["ph"]])

    def end_loop(err, gain=0.06, step=0.25 * MM, db=0.08 * MM, alpha=0.25):
        """Rate-limited integral on a measured position error (xy)."""
        e = np.array([err[0], err[1], 0.0])
        st["ef"] = st["ef"] + alpha * (e - st["ef"])
        ee = np.sign(st["ef"]) * np.maximum(np.abs(st["ef"]) - db, 0.0)
        st["corr"] = np.clip(st["corr"] + np.clip(gain * ee, -step, step), -6 * MM, 6 * MM)

    def tcp_for_key(T_K_des):
        T_ = T_K_des @ st["G"]
        return T_[:3, 3] + st["corr"], T_[:3, :3]

    def regrasp_measure(TK, Tt):
        """Accumulate the in-hand pose (TCP in K) while the key hangs free."""
        st.setdefault("G_acc", []).append(np.linalg.inv(TK) @ Tt)

    def regrasp_commit():
        acc = st.pop("G_acc", [])
        if not acc:
            return
        Gn = acc[-1].copy()
        Gn[:3, 3] = np.mean([g[:3, 3] for g in acc], axis=0)
        d = (Gn[:3, 3] - st["G"][:3, 3]) / MM
        # a slip of the key in the pinch is now in G itself, so the vertical
        # correction learned against the old G is dropped (re-learned in the
        # next insertion); the xy correction is re-learned by the end loop
        if in_hand and GS.GS_ON:
            spread = max(float(np.linalg.norm(g[:3, 3] - Gn[:3, 3])) for g in acc)
            if min(last("padL"), last("padR")) < 2.5 or last("key_screw") > 0.1 or spread > 1.0 * MM:
                raise _GraspFailure("unstable free-tool pose during regrasp measurement")
            st["grasp_ref"] = np.linalg.inv(Gn)
            print(f"[AK_REGRASP] stable reference updated; spread_mm={spread/MM:.3f}", flush=True)
        st["G"] = Gn
        st["corr"][2] = 0.0
        st["G_log"].append(np.round(Gn[:3, 3] / MM, 2).tolist())
        print(f"   in-hand pose re-measured: TCP in K moved {np.round(d, 2)} mm")

    def press_servo(fz, target=PRESS_N, rate=0.5e-5, limits=PRESS_LIM,
                    deadband=0.3):
        err = target - fz
        if abs(err) > deadband:
            st["press"] = float(np.clip(
                st["press"] + rate * np.sign(err), *limits))

    def set_preload(tau):
        st["preload"] = float(tau)
        thread.set_preload(tau, screw_qz()[0])

    def update_seat_finger_stiffness(t):
        """Ramp finalized finger-drive gains and log seating grip diagnostics."""
        active = (in_hand and GS.GS_ON and mode == "tighten"
                  and st["seated"] and st["ph"] in ("turn", "seat_hold"))
        if seat_finger_ke_scale != 1.0:
            target = seat_finger_ke_scale if active else 1.0
            current = float(st["seat_finger_ke_scale"])
            # A full 1.0 -> configured-scale transition takes about 0.2 s.
            max_step = (seat_finger_ke_scale - 1.0) / max(
                1, int(round(0.2 * rig.fps)))
            effective = current + float(np.clip(
                target - current, -max_step, max_step))
            if effective != current:
                gains = model.joint_target_ke.numpy()
                gains[7:9] = finger_ke_base * effective
                # Mark before either operation: if assign or notify raises, the
                # outer finally must still attempt an exact baseline restore.
                st["seat_finger_ke_dirty"] = True
                model.joint_target_ke.assign(gains)
                # Newton 1.5 synchronizes MuJoCo Warp actuator gain/bias from
                # the finalized Newton model through ModelFlags notification.
                rig.solver.notify_model_changed(seat_notify_flag)
                st["seat_finger_ke_scale"] = effective
                if effective == 1.0:
                    st["seat_finger_ke_dirty"] = False
        if active and int(round(t * rig.fps)) % max(
                1, int(round(rig.fps / 5))) == 0:
            effective_ke = finger_ke_base * float(st["seat_finger_ke_scale"])
            print(
                f"[AK_SEAT_GRIP] phase={st['ph']} "
                f"base_ke={finger_ke_base.tolist()} "
                f"effective_ke={effective_ke.tolist()} "
                f"target_grip_min_N={seat_grip_min:.3f} "
                f"target_grip_max_N={seat_grip_max:.3f} "
                f"effective_grip_min_N={st['seat_grip_effective_min']:.3f} "
                f"effective_grip_max_N={st['seat_grip_effective_max']:.3f} "
                f"padL_N={last('padL'):.3f} padR_N={last('padR'):.3f} "
                f"trim_mm={st['seat_trim_actual']/MM:+.3f} "
                f"trim_saturated={st['seat_grip_trim_saturated']} "
                f"drive_torque_mNm={drive_tau()*1000:.2f} "
                f"ramp_progress={st['seat_grip_ramp']:.3f}", flush=True)

    def restore_seat_finger_stiffness():
        """Restore exact finalized gains on every abnormal/early exit."""
        if seat_finger_ke_scale == 1.0 or not st["seat_finger_ke_dirty"]:
            return
        gains = model.joint_target_ke.numpy()
        gains[7:9] = finger_ke_base
        model.joint_target_ke.assign(gains)
        rig.solver.notify_model_changed(seat_notify_flag)
        st["seat_finger_ke_scale"] = 1.0
        # Clear only after both the model write and live-solver notification
        # have completed successfully.
        st["seat_finger_ke_dirty"] = False

    def grip_cmd():
        """Finger target with one bounded admittance controller for all phases."""
        left, right = last("padL"), last("padR")
        F = 0.5 * (left + right)
        lift_grip = GS.GS_ON and (st["ph"] in ("lift", "lifthold") or
                                  (st["ph"] == "hold" and st["lift_preload"]))
        band = (GS_LIFT_GRIP_BAND if lift_grip else
                (GS_PICK_GRIP_BAND if GS.GS_ON and st["ph"] == "hold"
                 else (GS_WORK_GRIP_BAND if st["ph"] in
                       ("insert", "reinsert", "turn", "seat_hold", "extract")
                       else GS_FREE_GRIP_BAND) if GS.GS_ON else GRIP_BAND))
        # Preserve the original 10--12 N pre-seat/reinsert behavior.  The
        # configurable enhancement is stricter and only applies after seating
        # in turn/seat_hold; no second force controller is introduced.
        legacy_seat_band = (
            in_hand and GS.GS_ON and mode == "tighten"
            and st["ph"] in ("reinsert", "turn", "seat_hold")
            and (st["seated"] or np.degrees(screw_qz()[0]) >= -10.0))
        seat_grip_active = (
            in_hand and GS.GS_ON and mode == "tighten"
            and st["seated"] and st["ph"] in ("turn", "seat_hold"))
        if legacy_seat_band:
            band = (10.0, 12.0)
        if seat_grip_is_default:
            # Exact V23 control path: the default never interpolates its band.
            st["seat_grip_ramp"] = 1.0 if seat_grip_active else 0.0
        elif seat_grip_active:
            st["seat_grip_ramp"] = min(
                1.0, st["seat_grip_ramp"]
                + 1.0 / max(1, int(round(0.2 * rig.fps))))
            alpha = st["seat_grip_ramp"]
            band = (
                10.0 + alpha * (seat_grip_min - 10.0),
                12.0 + alpha * (seat_grip_max - 12.0),
            )
        else:
            # unwind/extract and every non-seating phase immediately resume
            # their original bands; the next seating entry starts a fresh ramp.
            st["seat_grip_ramp"] = 0.0
        st["seat_grip_effective_min"] = float(band[0])
        st["seat_grip_effective_max"] = float(band[1])

        trim_step = (GS_GRIP_TRIM_STEP if GS.GS_ON
                     and st["ph"] in ("hold", "lift", "lifthold")
                     else GRIP_TRIM_STEP)
        trim_max = GS_GRIP_TRIM_MAX if GS.GS_ON else GRIP_TRIM_MAX
        bilateral_control = GS.GS_ON and st["ph"] in HELD
        low = min(left, right) if bilateral_control else F
        high = max(left, right) if bilateral_control else F
        if high > band[1]:
            st["trim"] = min(trim_max, st["trim"] + trim_step)
        elif low < band[0]:
            st["trim"] = max(-trim_max, st["trim"] - trim_step)
        if bilateral_control:
            conflict = low < band[0] and high > band[1]
            count = st.get("grip_diag_count", 0)
            st["grip_diag_count"] = count + 1
            if (count % max(1, int(rig.fps / 5)) == 0
                    or (conflict and not st.get("grip_diag_conflict", False))):
                print(
                    f"[AK_GRIP] phase={st['ph']} L={left:.3f} R={right:.3f} "
                    f"min={low:.3f} max={high:.3f} mean={F:.3f} band={band} "
                    f"trim_mm={st['trim']/MM:.3f} "
                    f"stable_frames={st['grip_stable_frames']} "
                    f"lift_preload={st['lift_preload']} conflict={conflict}",
                    flush=True)
            st["grip_diag_conflict"] = conflict
        st["seat_trim_requested"] = float(st["trim"])
        st["seat_trim_floor_saturated"] = False
        if GS.GS_ON:
            gap = 0.2 * MM if in_hand and mode == "tighten" \
                and legacy_seat_band else GS_MIN_FACE_GAP
            if in_hand and mode == "tighten" and legacy_seat_band:
                seat_gap = float(os.environ.get("AK_GS_SEAT_GAP_MM", "0.2"))
                if not 0.0 <= seat_gap <= 0.2:
                    raise ValueError(
                        "AK_GS_SEAT_GAP_MM must be in [0.0, 0.2]")
                gap = seat_gap * MM
            floor = PAD_FACE_OFF + GS.finger_offset() + 0.5 * gap
            floor_trim = floor - F_CLOSE_DOF
            st["trim"] = max(st["trim"], floor_trim)
            st["seat_trim_floor_saturated"] = bool(
                st["seat_trim_requested"] < floor_trim - 1.0e-12)
        st["seat_trim_actual"] = float(st["trim"])
        st["seat_grip_trim_saturated"] = bool(
            st["seat_trim_floor_saturated"]
            or abs(st["trim"]) >= trim_max - 1.0e-12)
        return F_CLOSE_DOF + st["trim"]

    def end_stroke(t, q):
        """Bookkeeping at the end of a stroke's dwell / torque-up."""
        st["stroke"] += 1
        k0 = st["stroke_q0"]
        st["strokes"].append({"stroke": st["stroke"],
                              "hand_from_deg": round(float(np.degrees(st["psi_turn0"])), 1),
                              "hand_to_deg": round(float(np.degrees(st["psi"])), 1),
                              "screw_from_deg": round(float(np.degrees(k0)), 1),
                              "screw_to_deg": round(float(np.degrees(q)), 1),
                              "peak_drive_torque_mNm": round(st["tau_pk"] * 1000, 2)})

    def control(t):
        bq = rig.s0.body_q.numpy()
        TK = key_T(bq)
        Tt = tcp_T(bq)
        E = TK[:3, :3] @ np.array([KEY_END_X, 0.0, KEY_LEG_Z]) + TK[:3, 3]
        P = TK[:3, :3] @ np.array([KEY_XP, 0.0, KEY_LEG_Z]) + TK[:3, 3]
        q, zsc = screw_qz()
        head = Z0 + HEAD_TOP_Z + zsc            # MEASURED head top / recess floor
        floor = Z0 + RECESS_FLOOR_Z + zsc
        ph = st["ph"]
        if GS.GS_ON and ph in HELD and ph != "hold":
            lift = float((TK[:3, :3] @ h["key_raw"].center_mass + TK[:3, 3])[2]) - key_com_z0
            relative = np.linalg.inv(Tt) @ TK
            ref = st["grasp_ref"]
            slip = float(np.linalg.norm(relative[:3, 3] - ref[:3, 3])) if ref is not None else 0.0
            if in_hand:
                G_now = np.linalg.inv(TK) @ Tt
                # TCP projection along the straight leg must remain on its
                # analytic collision segment; never reset the geometric guard.
                # Measure translation at the TCP in tool coordinates, not
                # at the remote tool origin rotating around the pinch.
                G_ref = np.linalg.inv(ref)
                slip = float(np.linalg.norm(G_now[:3, 3] - G_ref[:3, 3]))
                pinch_x = float(G_now[0, 3])
                if not KEY_BOX_X0 <= pinch_x <= KEY_TIP_CROP_X:
                    raise _GraspFailure(f"tool outside straight-leg grasp range: {pinch_x/MM:.2f} mm")
                cumulative = float(np.linalg.norm(G_now[:3, 3] - np.linalg.inv(st["initial_grasp_ref"])[:3, 3]))
                st["max_cumulative_slip_mm"] = max(st.get("max_cumulative_slip_mm", 0.0), cumulative/MM)
            if slip > 0.010:
                raise _GraspFailure(f"tool slipped relative to TCP in {ph}: {slip/MM:.2f} mm")
            if ph == "lifthold" and lift < 0.050:
                raise _GraspFailure(f"actual tool lift insufficient: {lift/MM:.2f} mm")
            if ph not in ("lift", "lower"):
                lost = min(last("padL"), last("padR")) < GS_LIFT_LOST_FORCE_N
                st["grip_lost_frames"] = st["grip_lost_frames"] + 1 if lost else 0
                if st["grip_lost_frames"] >= max(1, int(round(0.1 * rig.fps))):
                    raise _GraspFailure(f"key-specific bilateral contact lost in {ph}")
        s5 = HP.smooth5
        f_cmd = st["f"]
        p, R = st["p"], st["R"]

        if ph == "settle":
            f_cmd = F_OPEN_DOF
            if t - st["t0"] >= T["settle"]:
                go("descend", t)
        elif ph == "descend":
            p = st["from_p"] + (p_pick - st["from_p"]) * s5(frac(t))
            if t - st["t0"] >= T["descend"]:
                go("pre", t)
        elif ph == "pre":
            p = p_pick
            if t - st["t0"] >= T["pre"]:
                go("close", t)
        elif ph == "close":
            p = p_pick
            f_cmd = F_OPEN_DOF + (F_CLOSE_DOF - F_OPEN_DOF) * s5(frac(t))
            if t - st["t0"] >= T["close"]:
                go("hold", t)
        elif ph == "hold":
            p = p_pick
            if GS.GS_ON:
                threshold = (GS_LIFT_GRIP_BAND[0] if st["lift_preload"]
                             else GS_PICK_GRIP_BAND[0])
                bilateral = min(last("padL"), last("padR")) >= threshold
                st["grip_stable_frames"] = (st["grip_stable_frames"] + 1
                                             if bilateral else 0)
                stable_s = st["grip_stable_frames"] / rig.fps
                if (not st["lift_preload"] and t - st["t0"] >= T["hold"]
                        and stable_s >= GS_HOLD_STABLE_S):
                    # Establish the stronger lift band while stationary. Do
                    # not accelerate and ask the trim servo to catch up at
                    # the same instant.
                    st["lift_preload"] = True
                    st["grip_stable_frames"] = 0
                elif st["lift_preload"] and stable_s >= GS_LIFT_PRELOAD_S:
                    st["grasp_ref"] = np.linalg.inv(Tt) @ TK
                    if in_hand:
                        st["initial_grasp_ref"] = st["grasp_ref"].copy()
                        st["G"] = np.linalg.inv(TK) @ Tt
                        go("hover", t)
                    else:
                        go("lift", t)
                elif t - st["t0"] >= GS_HOLD_MAX_S:
                    raise _GraspFailure(
                        f"bilateral GelSight grip did not remain above "
                        f"{threshold:.2f} N for the required stationary window")
            elif t - st["t0"] >= T["hold"]:
                go("lift", t)
        elif ph == "lift":
            p = p_pick + np.array([0.0, 0.0, 0.08]) * s5(frac(t))
            if GS.GS_ON:
                lost = min(last("padL"), last("padR")) < GS_LIFT_LOST_FORCE_N
                st["grip_lost_frames"] = st["grip_lost_frames"] + 1 if lost else 0
                if st["grip_lost_frames"] >= max(1, int(round(0.1 * rig.fps))):
                    raise _GraspFailure("bilateral GelSight contact was lost during lift")
            if t - st["t0"] >= T["lift"]:
                go("lifthold", t)
        elif ph == "lifthold":
            # measure the real in-hand pose (static): G = TK^-1 * T_tcp
            Gm = np.linalg.inv(TK) @ Tt
            if t - st["t0"] > 0.1:
                n = st["G_n"]
                Gp = Gm.copy()
                if n:
                    Gp[:3, 3] = (st["G"][:3, 3] * n + Gm[:3, 3]) / (n + 1)
                st["G"], st["G_n"] = Gp, n + 1
            if t - st["t0"] >= T["lifthold"]:
                if grasp_check:
                    raise StopRun
                g = st["G"]
                print(f"   in-hand grasp: TCP in K {np.round(g[:3, 3] / MM, 2)} mm "
                      f"(nominal {np.round(G_NOM[:3, 3] / MM, 2)})")
                go("carry", t)
        elif ph == "carry":
            T_h = key_drive_pose(st["psi_start"], head + HOVER_DZ)
            p_h, _ = tcp_for_key(T_h)
            p_t = np.array([p_h[0], p_h[1], Z0 + TILT_Z])
            R_t = Rz(st["psi_start"]) @ R_DOWN
            u = s5(frac(t))
            p = st["from_p"] + (p_t - st["from_p"]) * u
            R = slerpR(st["from_R"], R_t, u)
            if t - st["t0"] >= T["carry"]:
                if not GS.GS_ON:
                    go("tilt", t)
                else:
                    ready = min(last("padL"), last("padR")) >= GS_FREE_GRIP_BAND[0] and max(last("padL"), last("padR")) <= GS_FREE_GRIP_BAND[1]
                    st["carry_ready_frames"] = st.get("carry_ready_frames", 0) + 1 if ready else 0
                    if st["carry_ready_frames"] >= max(1, int(round(0.3 * rig.fps))):
                        go("tilt", t)
                    elif t - st["t0"] >= T["carry"] + 5.0:
                        raise _GraspFailure("working grip not established before tilt")
        elif ph == "tilt":
            T_h = key_drive_pose(st["psi_start"], head + HOVER_DZ)
            _, R_h = tcp_for_key(T_h)
            R = slerpR(st["from_R"], R_h, s5(frac(t)))
            p = st["from_p"]
            if t - st["t0"] >= T["tilt"]:
                go("hover", t)
        elif ph in ("hover", "align"):
            z_h = st["z_end"] if st["stroke"] > 0 else head + HOVER_DZ
            T_h = key_drive_pose(st["psi"], z_h)
            p_h, R_h = tcp_for_key(T_h)
            if ph == "hover":
                u = s5(frac(t))
                p = st["from_p"] + (p_h - st["from_p"]) * u
                R = slerpR(st["from_R"], R_h, u)
                if u > 0.6:
                    end_loop(SCREW_XY - E[:2])
            else:
                # static: the xy loop on the measured key end, and the arm's
                # vertical droop learned on the same end (stationary command)
                p, R = p_h, R_h
                end_loop(SCREW_XY - E[:2])
                st["corr"][2] = float(np.clip(
                    st["corr"][2] + np.clip(0.15 * (z_h - E[2]), -0.05 * MM, 0.05 * MM),
                    -4 * MM, 4 * MM))
            if t - st["t0"] >= T[ph]:
                st["z_end"] = z_h
                go("align" if ph == "hover" else ("insert" if st["stroke"] == 0 else "reinsert"), t)
        elif ph in ("insert", "reinsert"):
            # fast to 1.5 mm above the MEASURED head, slow through the entry
            # chamfer, then down to the floor; the xy loop on the measured key
            # end runs until the end is at the mouth, then the recess guides
            # it.  The vertical droop was learned while hovering still
            # ("align"), so the end is driven open-loop down to 0.1 mm above
            # the floor (an integrator here wound up against the arm's lag and
            # dumped 1 mm onto the floor at the turn start: 16.9 N, the key
            # slid 2 mm in the pinch -- pitfall 8.4)
            dz_mouth = E[2] - head
            depth = -dz_mouth
            v = (V_INSERT_FAST if dz_mouth > 1.5 * MM else
                 V_INSERT_SLOW if dz_mouth > -1.0 * MM else
                 V_INSERT_IN if depth < 2.5 * MM else V_INSERT_END)
            st["z_end"] = max(floor + 0.1 * MM, st["z_end"] - v / rig.fps)
            fz = last_vec("key_screw")[2]
            if dz_mouth > 0.8 * MM:
                end_loop(SCREW_XY - E[:2])
            st["press"] = 0.0
            T_d = key_drive_pose(st["psi"], st["z_end"])
            p, R = tcp_for_key(T_d)
            if depth > 3.5 * MM or fz > 0.3 or t - st["t0"] > T_INSERT_MAX:
                st["press"] = -0.1 * MM
                st["ins_depth"].append(round(float(depth / MM), 2))
                st["psi_turn0"] = st["psi"]
                st["stroke_q0"] = q
                st["tau_pk"] = 0.0
                st["turn_sub"] = "run"
                go("turn", t)
        elif ph == "turn":
            # vertical press servo on the measured key -> screw force; the
            # floor it is bounded against follows the head down its thread
            fz = last_vec("key_screw")[2]
            seat_press = PRESS_N
            press_limits = PRESS_LIM
            press_deadband = 0.3
            if in_hand and GS.GS_ON and mode == "tighten" and st["seated"]:
                seat_press = float(os.environ.get("AK_GS_SEAT_PRESS_N", "0.5"))
                if not 0.5 <= seat_press <= 1.5:
                    raise ValueError("AK_GS_SEAT_PRESS_N must be in [0.5, 1.5]")
                seat_press_max_mm = float(os.environ.get("AK_GS_SEAT_PRESS_MAX_MM", "0.4"))
                if not 0.4 <= seat_press_max_mm <= 0.8:
                    raise ValueError("AK_GS_SEAT_PRESS_MAX_MM must be in [0.4, 0.8]")
                press_limits = (PRESS_LIM[0], seat_press_max_mm * MM)
                press_deadband = seat_press_deadband
            press_error = seat_press - fz
            servo_active = abs(press_error) > press_deadband
            press_servo(
                fz, seat_press, limits=press_limits,
                deadband=press_deadband)
            if in_hand and GS.GS_ON and mode == "tighten" and st["seated"] and int(round(t * rig.fps)) % 20 == 0:
                saturated = any(abs(st["press"] - lim) < 1e-9 for lim in press_limits)
                print(f"[AK_SEAT_PRESS] target={seat_press:.2f}N actual={fz:.2f}N pads={last('padL'):.2f}/{last('padR'):.2f}N torque={drive_tau()*1000:.2f}mNm press_mm={st['press']/MM:.3f} press_max_mm={press_limits[1]/MM:.3f} saturated={saturated} deadband_N={press_deadband:.3f} error_N={press_error:.3f} servo_active={servo_active}", flush=True)
            sub = st["turn_sub"]
            tau_now = drive_tau()
            st["tau_pk"] = max(st["tau_pk"], tau_now)
            if sub == "run":
                ramp = min(1.0, (t - st["t0"]) / T_RAMP)
                st["psi"] = st["psi"] + dpsi * STROKE_RATE * ramp / rig.fps
                if abs(np.degrees(st["psi"] - st["psi_turn0"])) >= STROKE_DEG or \
                        (mode == "loosen" and np.degrees(q0 - q) >= LOOSEN_TARGET_DEG):
                    st["turn_sub"], st["t_sub"] = "dwell", t
            elif sub == "ot":
                # torque up: creep on until the recess carries TAU_TIGHT
                rate = OT_RATE * 0.5 if in_hand and GS.GS_ON else OT_RATE
                elapsed = t - st["t_seat"]
                if not (in_hand and GS.GS_ON) or min(last("padL"), last("padR")) >= 6.0:
                    st["psi"] = st["psi"] + dpsi * rate / rig.fps
                timed_out = in_hand and GS.GS_ON and elapsed >= 10.0
                if timed_out:
                    print(f"[AK_SEAT_TIMEOUT] torque={tau_now*1000:.2f} mNm; ending torque attempt", flush=True)
                ot_limit = 35.0 if in_hand and GS.GS_ON else OT_MAX_DEG
                if timed_out or tau_now >= TAU_TIGHT or abs(np.degrees(st["psi"] - st["psi_seat"])) >= ot_limit:
                    print(f"   torqued up: {tau_now * 1000:.1f} mN.m after "
                          f"{abs(np.degrees(st['psi'] - st['psi_seat'])):.1f} deg of over-travel")
                    st["ot_deg"] = round(abs(float(np.degrees(st["psi"] - st["psi_seat"]))), 1)
                    end_stroke(t, q)
                    go("seat_hold", t)
            T_d = key_drive_pose(st["psi"], floor - st["press"])
            p, R = tcp_for_key(T_d)
            end_loop(SCREW_XY - P[:2], gain=0.03)
            if mode == "tighten" and not st["seated"] and np.degrees(q) >= -SEAT_TOL_DEG \
                    and st["ph"] == "turn":
                st["seated"], st["t_seat"] = True, t
                st["psi_seat"] = st["psi"]
                st["turn_sub"] = "ot"
                print(f"   seated at t={t:.2f}s, hand command {np.degrees(st['psi']):.1f} deg")
            if st["ph"] == "turn" and st["turn_sub"] == "dwell" and t - st["t_sub"] >= T_DWELL:
                end_stroke(t, q)
                st["final"] = (mode == "loosen" and np.degrees(q0 - q) >= LOOSEN_TARGET_DEG) \
                    or st["stroke"] >= MAX_STROKES
                st["psi_unw0"], st["q_unw0"] = st["psi"], q
                st["unw_ok"] = 0
                go("unwind", t)
        elif ph == "unwind":
            # relieve the stroke's wind-up before the key leaves the recess:
            # orbit back until the recess carries (almost) no torque in the
            # stroke's sense -- lifting a wound-up key drags on the recess
            # walls and slips it in the pinch (reviewer, round 1: 28.6 mN.m
            # at the start of the extraction, 6.7 N on the walls)
            # Seating may use a larger axial compensation bound.  Return to
            # the original bound before unwinding so extraction never inherits it.
            st["press"] = float(np.clip(st["press"], *PRESS_LIM))
            fz = last_vec("key_screw")[2]
            press_servo(fz, PRESS_UNWIND_N)
            tau_dir = drive_tau_dir()
            done_deg = abs(np.degrees(st["psi"] - st["psi_unw0"]))
            lim = UNWIND_MAX_DEG["seat" if st["final"] and st["seated"] else "stroke"]
            back_deg = -sign * np.degrees(q - st["q_unw0"])     # screw dragged back
            stop = ""
            if tau_dir < TAU_UNWOUND:
                st["unw_ok"] += 1
            else:
                st["unw_ok"] = 0
            if st["unw_ok"] >= 2:
                stop = "relieved"
            elif tau_dir < -0.5 * TAU_UNWOUND or back_deg > 0.3:
                stop = "reversed"
            elif done_deg >= lim:
                stop = "limit"
            elif t - st["t0"] >= T["unwind"]:
                stop = "timeout"
            if not stop:
                st["psi"] = st["psi"] - dpsi * UNWIND_RATE / rig.fps
            T_d = key_drive_pose(st["psi"], floor - st["press"])
            p, R = tcp_for_key(T_d)
            end_loop(SCREW_XY - P[:2], gain=0.03)
            if stop:
                st["unwinds"].append({"stroke": st["stroke"], "unwound_deg": round(done_deg, 1),
                                      "stop": stop,
                                      "drive_torque_left_mNm": round(tau_dir * 1000, 2),
                                      "screw_dragged_back_deg": round(float(back_deg), 2)})
                print(f"   unwound {done_deg:.1f} deg ({stop}), {tau_dir * 1000:.2f} mN.m left, "
                      f"screw back {back_deg:.2f} deg")
                if st["final"]:
                    st["done_turning"] = True
                    go("extract", t)
                else:
                    go("liftout", t)
        elif ph == "liftout":
            if "lo_z0" not in st or st.get("lo_t0") != st["t0"]:
                st["lo_z0"], st["lo_t0"] = floor - st["press"], st["t0"]
            z1_ = head + LIFTOUT_DZ
            st["z_end"] = st["lo_z0"] + (z1_ - st["lo_z0"]) * s5(frac(t))
            T_d = key_drive_pose(st["psi"], st["z_end"])
            p, R = tcp_for_key(T_d)
            if t - st["t0"] >= T["liftout"]:
                st["psi_from"] = st["psi"]
                st["psi_to"] = np.radians(congruent_psi(q, np.degrees(st["psi_start"])))
                print(f"   back: screw {np.degrees(q):.1f} deg -> re-insert at hand "
                      f"{np.degrees(st['psi_to']):.1f} deg")
                go("back", t)
        elif ph == "back":
            # orbit back with the end out of the recess (no xy loop: what it
            # sees here is the arm's transient lag, not an offset)
            st["psi"] = st["psi_from"] + (st["psi_to"] - st["psi_from"]) * s5(frac(t))
            T_d = key_drive_pose(st["psi"], st["z_end"])
            p, R = tcp_for_key(T_d)
            if frac(t) > 0.8:
                regrasp_measure(TK, Tt)
            if t - st["t0"] >= T["back"]:
                regrasp_commit()
                st["press"] = 0.0
                go("align", t)
        elif ph == "seat_hold":
            T_d = key_drive_pose(st["psi"], floor - st["press"])
            p, R = tcp_for_key(T_d)
            if t - st["t0"] >= T["seat_hold"]:
                st["preload"] = float(np.clip(PRELOAD_FRAC * st["tau_seat"],
                                              PRELOAD_MIN, PRELOAD_MAX))
                set_preload(st["preload"])
                print(f"   seat torque {st['tau_seat'] * 1000:.1f} mN.m -> preload "
                      f"{st['preload'] * 1000:.1f} mN.m")
                st["final"] = True
                st["psi_unw0"], st["q_unw0"] = st["psi"], q
                st["unw_ok"] = 0
                go("unwind", t)
        elif ph == "extract":
            if "ex_z0" not in st:
                st["ex_z0"] = floor - st["press"]
            st["z_end"] = st["ex_z0"] + (head + EXTRACT_DZ - st["ex_z0"]) * s5(frac(t))
            T_d = key_drive_pose(st["psi"], st["z_end"])
            p, R = tcp_for_key(T_d)
            if t - st["t0"] >= T["extract"]:
                st["psi_end"] = st["psi"]
                st["up_tcpz0"] = float(p[2])
                go("up", t)
        elif ph == "up":
            # rise to the untilt height while orbiting the free key to
            # PSI_UNTILT (more joint margin there for the untilt)
            u = s5(frac(t))
            psi_u = st["psi_end"] + (PSI_UNTILT[mode] - st["psi_end"]) * u
            p, R = tcp_for_key(key_drive_pose(psi_u, st["z_end"]))
            p = np.array([p[0], p[1], st["up_tcpz0"] + (Z0 + TILT_Z - st["up_tcpz0"]) * u])
            if t - st["t0"] >= T["up"]:
                go("untilt", t)
        elif ph == "untilt":
            R_t = Rz(PSI_UNTILT[mode]) @ R_DOWN
            R = slerpR(st["from_R"], R_t, s5(frac(t)))
            p = st["from_p"]
            if t - st["t0"] >= T["untilt"]:
                if in_hand and GS.GS_ON:
                    st["G_acc"] = [np.linalg.inv(TK) @ Tt]
                    regrasp_commit()
                    st["corr"] = np.zeros(3)
                go("carryback", t)
        elif ph == "carryback":
            T_pl = T_K0 @ st["G"]
            p_t = T_pl[:3, 3] + np.array([0.0, 0.0, PLACE_ABOVE])
            u = s5(frac(t))
            p = st["from_p"] + (p_t - st["from_p"]) * u
            R = slerpR(st["from_R"], T_pl[:3, :3], u)
            if t - st["t0"] >= T["carryback"]:
                st["corr"] = np.zeros(3)
                go("lower", t)
        elif ph == "lower":
            # lower on the MEASURED key: fast until its lowest point is 3 mm
            # above the table, then slow, until it is 0.3 mm up or the table
            # carries half its weight; then open
            low = float((TK[:3, :3] @ v_low.T).T[:, 2].min() + TK[2, 3]) - Z0
            v = 0.015 if low > 3.0 * MM else 0.003
            p = st["p"] - np.array([0.0, 0.0, v / rig.fps])
            R = (T_K0 @ st["G"])[:3, :3]
            if in_hand and GS.GS_ON and low > 3.0 * MM:
                err_xy = T_K0[:2, 3] - TK[:2, 3]
                p[:2] += np.clip(0.15 * err_xy, -0.0005, 0.0005)
            if low <= 0.3 * MM or last_vec("key_table")[2] > 0.5 * weight \
                    or t - st["t0"] > T_PLACE_MAX:
                st["place_low_mm"] = round(low / MM, 3)
                st["f_open0"] = st["f"]
                go("open", t)
        elif ph == "open":
            f_cmd = st["f_open0"] + (F_OPEN_DOF - st["f_open0"]) * s5(frac(t))
            if t - st["t0"] >= T["open"]:
                go("retreat", t)
        elif ph == "retreat":
            p = st["from_p"] + np.array([0.0, 0.0, 0.08]) * s5(frac(t))
            if t - st["t0"] >= T["retreat"]:
                go("still", t)
        elif ph == "still":
            if t - st["t0"] >= T["still"]:
                go("probe", t)
        elif ph == "probe":
            # loosen-way, then tighten-way (+q = tighten-way)
            k = (t - st["t0"]) / T["probe"]
            st["probe"] = (-PROBE_TAU if k < 1.0 else (PROBE_TAU if k < 2.0 else 0.0))
            if k >= 2.3:
                raise StopRun

        # fingers: closed (admittance-trimmed) through the whole carry/turn
        if st["ph"] in HELD:
            f_cmd = grip_cmd()
        if st["ph"] in ("retreat", "still", "probe"):
            f_cmd = F_OPEN_DOF
        update_seat_finger_stiffness(t)

        # seat bookkeeping and the preload model
        if mode == "tighten" and st["seated"] and st["ph"] in ("turn", "seat_hold"):
            st["tau_seat"] = max(st["tau_seat"], drive_tau())
        if (not st["released"]) and np.degrees(q) <= np.degrees(q0) - LOOSE_FREE_DEG:
            st["released"] = True
            set_preload(0.0)
            print(f"   preload released at t={t:.2f}s (screw {np.degrees(q):.1f} deg)")
        thread.probe = st["probe"]

        st["p"], st["R"], st["f"] = np.asarray(p, float), np.asarray(R, float), f_cmd
        pick_ph = st["ph"] in ("settle", "descend", "pre", "close", "hold")
        if pick_ph:
            droop.update(st["ph"] in ("settle", "pre"), p, Tt[:3, 3], st.get("p_last"))
        st["p_last"] = np.asarray(p, float)
        p_out = st["p"] + droop.v
        if grasp_check and st["ph"] in ("close", "hold", "lift", "lifthold") \
                and int(round(t * rig.fps)) % max(1, int(round(0.1 * rig.fps))) == 0:
            grasp_phase_diagnostic(t, f_cmd)
        trk.step(p_out, HP.quat_of_R(st["R"]), f_cmd)

    def extra(state, t):
        thread.refresh()
        bq = state.body_q.numpy()
        TK = key_T(bq)
        E = TK[:3, :3] @ np.array([KEY_END_X, 0.0, KEY_LEG_Z]) + TK[:3, 3]
        P = TK[:3, :3] @ np.array([KEY_XP, 0.0, KEY_LEG_Z]) + TK[:3, 3]
        ky = TK[:3, :3] @ np.array([0.0, 1.0, 0.0])
        kx = TK[:3, :3] @ np.array([1.0, 0.0, 0.0])
        jq_ = state.joint_q.numpy()
        q, zsc = float(jq_[q_scr]), float(jq_[q_car])
        c = drive.sample(rig.contacts, state, SCREW_XY, t)
        Tt = tcp_T(bq)
        lowz = float(((TK[:3, :3] @ h["key_raw"].vertices[::5].T).T + TK[:3, 3])[:, 2].min())
        psi_key = float(np.arctan2(ky[1], ky[0]))
        R7 = world_T(bq[i7])[:3, :3]
        row = dict(t=t, q=q, z=zsc, Ex=E[0], Ey=E[1], Ez=E[2], Px=P[0], Py=P[1], Pz=P[2],
                   kx_z=kx[2], ky_z=ky[2], key_x=TK[0, 3], key_y=TK[1, 3], key_z=TK[2, 3],
                   com_z=float((TK[:3, :3] @ h["key_raw"].center_mass + TK[:3, 3])[2]),
                   low_z=lowz, padL=last("padL"), padR=last("padR"),
                   table=last("key_table"), table_fz=last_vec("key_table")[2],
                   block=last("key_block"), kscrew=last("key_screw"),
                   kscrew_fz=last_vec("key_screw")[2], tau=c["tau"], F=c["F"],
                   robot_key=last("robot_key"), robot_screw=last("robot_screw"),
                   tcp_x=Tt[0, 3], tcp_y=Tt[1, 3], tcp_z=Tt[2, 3], probe=st["probe"],
                   preload=thread.preload, F_ax=thread.F_ax, tau_f=thread.tau_f,
                   psi=st["psi"], psi_key=psi_key,
                   # key K_y seen from link7 (in-hand twist about the leg)
                   ky7x=float((R7.T @ ky)[0]), ky7y=float((R7.T @ ky)[1]),
                   ky7z=float((R7.T @ ky)[2]),
                   f_cmd=st["f"], ph=order.index(st["ph"]))
        log.append(row)
        if int(round(t * rig.fps)) % 20 == 0:
            print(f"  [{t:6.2f} {st['ph']:9s}] q {np.degrees(q):8.2f} z {zsc / MM:5.2f}  pads "
                  f"{row['padL']:5.2f}/{row['padR']:5.2f}  table {row['table']:5.3f}  kscrew "
                  f"{row['kscrew']:5.2f} (fz {row['kscrew_fz']:5.2f}) tau {c['tau'] * 1000:6.2f} mNm"
                  f"  fric {thread.tau_f * 1000:5.2f} Fax {thread.F_ax:5.2f}  end "
                  f"{np.round((E - np.r_[SCREW_XY, Z0 + RECESS_FLOOR_Z + zsc]) / MM, 2)} mm  "
                  f"kx_z {kx[2]:+.3f}  corr {np.round(st['corr'] / MM, 2)} trim {st['trim'] / MM:+.3f}")
        return {"padL_N": round(row["padL"], 3), "padR_N": round(row["padR"], 3),
                "key_screw_N": round(row["kscrew"], 3), "key_table_N": round(row["table"], 4),
                "drive_torque_mNm": round(c["tau"] * 1000, 2),
                "screw_deg": round(np.degrees(q), 3),
                "screw_rise_mm": round(zsc / MM, 4),
                "thread_friction_mNm": round(thread.tau_f * 1000, 3),
                "robot_key_N": round(row["robot_key"], 4),
                "robot_screw_N": round(row["robot_screw"], 4),
                "probe_torque_mNm": round(st["probe"] * 1000, 2),
                "seat_preload_mNm": round(thread.preload * 1000, 2)}

    try:
        try:
            rec = rig.run(T_BUDGET, control, extra)
        except _GraspFailure as error:
            report = grasp_check_report()
            report.update(status="failed", reason=str(error), stable_hold=False)
            print("GRASP_CHECK " + json.dumps(report), flush=True)
            return report
        except StopRun:
            if grasp_check:
                report = grasp_check_report()
                print("GRASP_CHECK " + json.dumps(report), flush=True)
                return report
            rec = rig.rec
            print(f"[{name}] rollout ended at t={len(rec.times) / rig.fps:.2f}s (phase {st['ph']})")
    finally:
        restore_seat_finger_stiffness()
    paths = rec.save("rollout", force_keys=["padL_N", "padR_N", "key_screw_N",
                                            "drive_torque_mNm", "probe_torque_mNm"])
    print("saved:", paths)
    np.savez_compressed(rig.out_dir / "expert_log.npz",
                        **{k: np.array([r[k] for r in log]) for k in log[0]},
                        phases=np.array(order, dtype=object),
                        t_starts=np.array([(p_, t_) for p_, t_ in st.get("t_starts", [])],
                                          dtype=object))
    print("strokes:", st["strokes"])
    print("unwinds:", st["unwinds"])
    if stop_at:
        print("AK_STOP set: QA skipped")
        return None
    return verdict(rig, mode, name, paths, log, st, h, weight, q0)


SPEC = {
    "tighten": ("The screw is tightened and remains stationary when a small force is "
                "applied in an attempt to rotate the screw. The robot movement stops after "
                "terminating the tightening motion, moving away from, and breaking contact "
                "with the screw."),
    "loosen": ("The screw is loosened and can rotate freely when a small force is applied "
               "in an attempt to rotate the screw. The robot movement stops after "
               "terminating the loosening motion, moving away from, and breaking contact "
               "with the screw."),
}
TITLE = {"tighten": "Tighten screw with Allen key", "loosen": "Loosen screw with Allen key"}


def verdict(rig, mode, name, paths, log, st, h, weight, q0):
    """appendix_qa.json: the appendix criterion item by item, plus the user's
    additions (picked up from the table, put back on the table)."""
    qa_total_start = time.perf_counter()
    stage_start = time.perf_counter()
    qa = rig.qa(paths)
    print(f"[QA_TIMING] stage=qa_init elapsed_s={time.perf_counter()-stage_start:.3f}",
          flush=True)
    L = {k: np.array([r[k] for r in log]) for k in log[0]}
    t = L["t"]
    ts = st["t_start"]
    q_deg = np.degrees(L["q"])
    z_mm = L["z"] / MM
    t_end = float(t[-1])
    ph_names = np.array([ORDER[int(i)] for i in L["ph"]])

    def win(a, b_):
        return (t >= a) & (t <= b_)

    crit = {}
    required = {"hover", "open", "lower", "up", "still", "probe"}
    if not h["in_hand"]:
        required.update(("descend", "lift", "tilt"))
    missing = sorted(required - set(ts))
    if missing or t_end < ts.get("probe", t_end) + 2 * T["probe"] - 2 / rig.fps:
        crit["complete_trajectory"] = {
            "pass": False, "missing_phases": missing, "last_phase": st["ph"],
            "duration_s": t_end, "final_screw_deg": float(q_deg[-1]),
            "final_screw_rise_mm": float(z_mm[-1]),
            "peak_drive_torque_mNm": float(np.abs(L["tau"]).max() * 1000),
            "reason": "incomplete phase sequence or probe duration"}
        qa.report["checks"].update(crit)
        qa.report["pass"] = False
        report = rig.finish(qa)
        return save_appendix_verdict(rig, task=TITLE[mode],
                                     source="Allen key incomplete trajectory",
                                     spec=SPEC[mode], criteria=crit, physics_qa=report,
                                     changes=["Incomplete rollout; not a successful demonstration"])
    # ── picked up from the table by a fingertip pinch ───────────────────
    if h["in_hand"]:
        held = win(ts["hover"], ts["open"])
        both = float(((L["padL"][held] > 0.5) & (L["padR"][held] > 0.5)).mean())
        tab_air = float(L["table"][win(ts["hover"], ts["lower"])].max())
        crit["initially_held_tool"] = {
            "pass": bool(both > 0.98 and tab_air < 0.01),
            "both_pads_loaded_fraction_while_held": both,
            "table_contact_in_air_max_N": tab_air,
            "note": "free rigid tool initialized between pads; no attachment"}
    else:
        rest0 = win(0.2, ts["descend"])
        lift_w = win(ts["lift"], ts["tilt"])
        held = win(ts["lift"] + 0.3, ts["open"])
        both = float(((L["padL"][held] > 0.5) & (L["padR"][held] > 0.5)).mean())
        rise = float((L["com_z"][lift_w].max() - L["com_z"][0]) / MM)
        tab_air = float(L["table"][win(ts["lift"] + 0.5, ts["lower"])].max())
        crit["picked_up_from_table"] = {
            "pass": bool(abs(L["table_fz"][rest0].mean() - weight) < 0.3 * weight and rise > 50.0
                         and both > 0.98 and tab_air < 0.01),
            "table_support_at_start_N": round(float(L["table_fz"][rest0].mean()), 4),
            "key_weight_N": round(weight, 4),
            "lift_mm": round(rise, 1),
            "both_pads_loaded_fraction_while_held": round(both, 3),
            "pad_force_mean_while_held_N": [round(float(L["padL"][held].mean()), 2),
                                            round(float(L["padR"][held].mean()), 2)],
            "pad_force_min_while_held_N": [round(float(L["padL"][held].min()), 2),
                                           round(float(L["padR"][held].min()), 2)],
            "table_contact_in_air_max_N": round(tab_air, 4),
            "note": "lying flat on the table at t=0; a top-down pinch across the long leg's "
                    "5 mm width; no joint, weld or kinematic attachment exists between the "
                    "robot and the key"}

    # ── the screw ───────────────────────────────────────────────────────
    t_probe = ts.get("probe", t_end)
    gone = win(ts.get("still", t_end), t_probe - 1e-6)   # tool off, hand away, no probe
    ang_end = float(q_deg[gone].mean()) if gone.any() else float(q_deg[-1])
    z_end = float(z_mm[gone].mean()) if gone.any() else float(z_mm[-1])
    turn_m = ph_names == "turn"
    tau = L["tau"]
    tau_pk = float(np.abs(tau[turn_m]).max()) if turn_m.any() else 0.0

    def probe_moves(kind):
        out = {}
        for k, nm in ((0, "loosen_way"), (1, "tighten_way")):
            a_, b2 = t_probe + k * T["probe"], t_probe + (k + 1) * T["probe"]
            w = (t > a_ + 1e-6) & (t <= b2 + 1e-6)
            i_pre = int(np.searchsorted(t, a_ + 1e-6)) - 1
            if not w.any() or i_pre < 0:
                out[nm] = -1.0
                continue
            ref = q_deg[i_pre]
            out[nm] = round(float(np.abs(q_deg[w] - ref).max()) if kind == "max"
                            else float(abs(q_deg[w][-1] - ref)), 4)
        return out

    if mode == "tighten":
        turned = float(ang_end - q_deg[0])
        crit["screw_tightened"] = {
            "pass": bool(st["seated"] and ang_end >= -1.0 and turned >= TIGHT_TURN_MIN_DEG
                         and abs(z_end) < 0.2 and st["tau_seat"] >= 0.8 * TAU_TIGHT),
            "start_deg_from_seat": round(float(q_deg[0]), 1),
            "start_head_rise_mm": round(float(z_mm[0]), 3),
            "turned_deg": round(turned, 1), "turned_min_deg": TIGHT_TURN_MIN_DEG,
            "angle_from_seat_after_tool_left_deg": round(ang_end, 3), "max_from_seat_deg": 1.0,
            "head_rise_after_tool_left_mm": round(z_end, 4), "max_head_rise_mm": 0.2,
            "strokes": int(st["stroke"]),
            "insertion_depth_per_stroke_mm": st["ins_depth"],
            "seating_drive_torque_mNm": round(st["tau_seat"] * 1000, 2),
            "seating_torque_min_mNm": round(0.8 * TAU_TIGHT * 1000, 1),
            "over_travel_to_torque_deg": st.get("ot_deg"),
            "breakaway_preload_mNm": round(st["preload"] * 1000, 2),
            "note": "starts with the threads unengaged: head 4.0 mm above the seat = 615 deg "
                    "of the 2.34 mm right-hand thread; seat = hard stop q = 0 / z = 0; angle "
                    "and head height measured with the key out of the recess and the hand "
                    "away ('still' phase); the seating torque is measured at the recess"}
        moves = probe_moves("max")
        crit["stationary_under_small_torque"] = {
            "pass": bool(all(0.0 <= v < 1.0 for v in moves.values())),
            "probe_torque_mNm": PROBE_TAU * 1000, "max_rotation_deg": moves,
            "threshold_deg": 1.0, "window_s": T["probe"],
            "note": "max |q - q(just before the probe)| over each 1 s window, applied on the "
                    "screw dof after the robot left; loosen-way held by the seat-preload "
                    "model (0.7 x the measured seating torque, no floor), tighten-way by "
                    "the seat stop"}
    else:
        backed = float(q_deg[0] - ang_end)
        crit["screw_loosened"] = {
            "pass": bool(backed >= LOOSENED_MIN_DEG and st["released"]
                         and tau_pk > LOOSE_PRELOAD0
                         and z_end >= 0.8 * LEAD / MM * np.radians(backed)),
            "start_deg": round(float(q_deg[0]), 2),
            "angle_after_tool_left_deg": round(ang_end, 2),
            "backed_off_deg": round(backed, 1), "threshold_deg": LOOSENED_MIN_DEG,
            "head_rise_after_tool_left_mm": round(z_end, 3),
            "head_rise_expected_mm": round(LEAD / MM * np.radians(backed), 3),
            "strokes": int(st["stroke"]),
            "insertion_depth_per_stroke_mm": st["ins_depth"],
            "breakaway_preload_mNm": LOOSE_PRELOAD0 * 1000,
            "peak_drive_torque_mNm": round(tau_pk * 1000, 2),
            "preload_released": bool(st["released"]),
            "note": "starts seated with 20 mN.m of breakaway preload (stiction model), which "
                    "the first stroke must break (peak drive torque at the recess > preload); "
                    "the head rises up its thread as it backs out"}
        moves = probe_moves("end")
        crit["rotates_freely_under_small_torque"] = {
            "pass": bool(min(moves.values()) > 5.0), "probe_torque_mNm": PROBE_TAU * 1000,
            "rotation_deg_in_1s": moves, "threshold_deg": 5.0,
            "note": "applied on the screw dof after the robot left, loosen-way then "
                    "tighten-way (as the screwdriver-from-table tasks)"}

    # ── the tool in hand did the turning ────────────────────────────────
    pads_on = float(((L["padL"][turn_m] > 0.5) & (L["padR"][turn_m] > 0.5)).mean()) \
        if turn_m.any() else 0.0
    head_top = Z0 + HEAD_TOP_Z + L["z"]
    out_m = (L["Ez"] > head_top + 0.5 * MM) & (t < t_probe)
    dq_out = np.abs(np.diff(q_deg))[out_m[1:] & out_m[:-1]]
    rot_out = float(dq_out.sum()) if dq_out.size else 0.0
    rs_max = float(L["robot_screw"].max())
    crit["turned_by_the_tool_in_hand"] = {
        "pass": bool(pads_on > 0.98 and tau_pk > 0.003 and rs_max < CONTACT_FREE_N
                     and rot_out < 2.0),
        "both_pads_loaded_fraction_while_turning": round(pads_on, 3),
        "pad_force_min_while_turning_N": [round(float(L["padL"][turn_m].min()), 2),
                                          round(float(L["padR"][turn_m].min()), 2)]
        if turn_m.any() else None,
        "peak_drive_torque_at_recess_mNm": round(tau_pk * 1000, 2),
        "robot_screw_contact_max_whole_rollout_N": round(rs_max, 4),
        "screw_rotation_with_key_out_of_recess_deg": round(rot_out, 3),
        "strokes": st["strokes"], "unwinds": st["unwinds"],
        "note": "the screw only turns through the key end in the recess (the robot never "
                "touches the screw; the screw does not move while the key is out); the key "
                "only moves through the fingertip pads"}

    # ── the key stayed engaged (no cam-out) ─────────────────────────────
    eng = np.isin(ph_names, ["turn", "unwind", "seat_hold"]) & (head_top - L["Ez"] > 2.0 * MM)
    rel = wrap90(np.degrees(L["psi_key"]) - flats_psi_deg(L["q"]))
    radial = np.hypot(L["Ex"] - SCREW_XY[0], L["Ey"] - SCREW_XY[1]) / MM
    lim_deg = 15.0
    crit["no_cam_out"] = {
        "pass": bool(eng.any() and float(np.abs(rel[eng]).max()) < lim_deg
                     and float(radial[eng].max()) < 1.0),
        "key_vs_recess_flats_max_deg": round(float(np.abs(rel[eng]).max()), 2) if eng.any() else None,
        "threshold_deg": lim_deg, "geometric_backlash_deg": BACKLASH_DEG,
        "key_end_off_axis_max_mm": round(float(radial[eng].max()), 3) if eng.any() else None,
        "insertion_depth_min_while_engaged_mm":
            round(float((head_top - L["Ez"])[eng].min() / MM), 2) if eng.any() else None,
        "note": f"while the key end is > 2 mm into the recess and turning / unwinding / "
                f"holding: the key's flats stay within {lim_deg:.0f} deg of the recess flats "
                f"(+-{BACKLASH_DEG} deg of geometric play; 15 deg = 0.20 mm of corner "
                f"interference vs the {CAMOUT_MM} mm a cam-out needs) and its end within 1 mm "
                f"of the screw axis"}

    # ── the key left the screw ───────────────────────────────────────────
    off = t >= ts["up"]
    i_up = int(np.searchsorted(t, ts["up"]))
    rise_k = float((L["Ez"][i_up] - head_top[i_up]) / MM)
    fin_w = t >= ts.get("still", t_end)
    away = float(np.hypot(L["Ex"][fin_w] - SCREW_XY[0], L["Ey"][fin_w] - SCREW_XY[1]).min() / MM)
    crit["key_off_screw"] = {
        "pass": bool(L["kscrew"][off].max() < CONTACT_FREE_N and rise_k > 10.0 and away > 30.0),
        "key_screw_contact_after_extract_max_N": round(float(L["kscrew"][off].max()), 4),
        "key_end_above_head_after_extract_mm": round(rise_k, 1),
        "key_end_distance_from_screw_axis_final_mm": round(away, 1),
        "note": "from the end of the extraction on the key never touches the screw; at "
                "the end it lies on the table away from the screw"}

    # ── put back on the table ───────────────────────────────────────────
    fin = win(ts.get("still", t_end), t_end)
    p0 = h["T_K0"][:2, 3] if h["in_hand"] else np.array([L["key_x"][0], L["key_y"][0]])
    pf = np.array([L["key_x"][fin][-1], L["key_y"][fin][-1]])
    disp = float(np.linalg.norm(pf - p0) / MM)
    comv = float(np.abs(np.diff(L["com_z"][fin])).max() * rig.fps / MM) if fin.sum() > 1 else 0.0
    xyv = float(np.linalg.norm(np.diff(np.c_[L["key_x"][fin], L["key_y"][fin]], axis=0),
                               axis=1).max() * rig.fps / MM) if fin.sum() > 1 else 0.0
    flat = float(L["ky_z"][fin].min())
    lowf = float((L["low_z"][fin] - Z0).min() / MM)
    sup = float(L["table_fz"][fin].mean())
    crit["key_returned_to_table"] = {
        "pass": bool(abs(sup - weight) < 0.25 * weight and flat > 0.97 and abs(lowf) < 1.0
                     and disp < 30.0 and max(comv, xyv) < 2.0
                     and L["block"][fin].max() < 0.01 and L["kscrew"][fin].max() < 0.01
                     and st.get("place_low_mm") is not None and st["place_low_mm"] <= 2.0),
        "set_down_max_mm": 2.0,
        "table_support_final_N": round(sup, 4), "key_weight_N": round(weight, 4),
        "flat_cos_final": round(flat, 4),
        "lowest_point_above_table_mm": round(lowf, 3),
        "distance_from_start_position_mm": round(disp, 1),
        "key_speed_final_mm_s": round(max(comv, xyv), 3),
        "set_down_height_mm": st.get("place_low_mm"),
        "note": "PLACED, not dropped: the pads open with the key's lowest point <= 2 mm "
                "above the table; final window ('still' + probe phases): the table carries "
                "the key's weight, it lies flat (the L's normal within 14 deg of vertical), "
                "within 30 mm of where it was picked up, at rest, touching neither block "
                "nor screw"}

    # ── released and clear; robot stopped ───────────────────────────────
    robot_c = L["robot_key"] + L["robot_screw"]
    i_rel = int(np.searchsorted(t, ts["open"]))
    tcp = np.c_[L["tcp_x"], L["tcp_y"], L["tcp_z"]]
    moved = float(np.linalg.norm(tcp[-1] - tcp[i_rel]))
    check_released_and_clear(qa, t, robot_c, ts.get("still", t_end), extra={
        "tcp_moved_from_release_mm": round(moved / MM, 1), "min_move_mm": 50.0,
        "contact_counts": "robot links incl. fingertips vs key, screw and both block halves"})
    rel_c = qa.report["checks"]["released_and_clear"]
    rel_c["pass"] = bool(rel_c["pass"] and moved >= 0.050)
    crit["released_and_clear"] = rel_c
    labels = qa.labels
    arm_ix = [i for i, l in enumerate(labels) if str(l).startswith("fr3/")]
    m = qa.t >= ts.get("still", t_end) + T_STILL_SETTLE
    v_arm = float(np.linalg.norm(np.diff(qa.body_q[m][:, arm_ix, :3], axis=0),
                                 axis=-1).max()) * rig.fps if m.sum() > 1 else 0.0
    crit["robot_stopped"] = {"pass": bool(v_arm < 0.005),
                             "max_link_speed_final_window_mm_s": round(v_arm / MM, 3),
                             "threshold_mm_s": 5.0,
                             "window_s": [round(float(ts.get("still", t_end) + T_STILL_SETTLE), 2),
                                          round(t_end, 2)]}

    # ── info: strokes, torque, in-hand grasp ────────────────────────────
    # in-hand twist of the key about its own leg: K_y seen from link7,
    # relative to the pose measured at lifthold
    k7 = np.c_[L["ky7x"], L["ky7y"], L["ky7z"]]
    i_ref = int(np.searchsorted(t, ts.get("carry", ts.get("hover", 0.0))))
    ref = k7[i_ref] / np.linalg.norm(k7[i_ref])
    tw = np.degrees(np.arccos(np.clip(k7 @ ref / np.linalg.norm(k7, axis=1), -1.0, 1.0)))
    held_m = np.isin(ph_names, list(HELD)) & (t >= ts.get("carry", ts.get("hover", 0.0)))
    spikes = {}
    for k in ("padL", "padR"):
        dev = L[k][1:-1] - 0.5 * (L[k][:-2] + L[k][2:])
        mm_ = held_m[1:-1]
        spikes[k] = {"count": int((np.abs(dev[mm_]) > 1.0).sum()),
                     "max_N": round(float(np.abs(dev[mm_]).max()), 2) if mm_.any() else 0.0}
    qa.report["checks"]["expert_info"] = {
        "pass": True, "info_only": True,
        "strokes": st["strokes"], "unwinds": st["unwinds"],
        "stroke_starts_s": [round(float(r[1]), 2) for r in st.get("t_starts", [])
                            if r[0] == "turn"],
        "key_screw_force_while_turning_mean_N": round(float(L["kscrew"][turn_m].mean()), 2)
        if turn_m.any() else 0.0,
        "thread_axial_load_while_turning_mean_N": round(float(np.abs(L["F_ax"][turn_m]).mean()), 3)
        if turn_m.any() else 0.0,
        "in_hand_twist_max_deg": round(float(tw[held_m].max()), 2) if held_m.any() else None,
        "in_hand_twist_at_release_deg": round(float(tw[min(i_rel, len(tw) - 1)]), 2),
        "in_hand_tcp_in_key_frame_mm": np.round(st["G"][:3, 3] / MM, 2).tolist(),
        "in_hand_pose_log_mm": st["G_log"],
        "grip_trim_final_mm": round(st["trim"] / MM, 3),
        "max_cumulative_slip_mm": st.get("max_cumulative_slip_mm"),
        "pad_force_single_frame_jumps_over_1N": spikes,
        "phase_start_s": {k: round(float(v), 2) for k, v in ts.items()}}

    # ── physics integrity ───────────────────────────────────────────────
    c_K = h["c_K"]
    key_loc = rig.meshes["allen_key"][0].copy()
    key_loc.apply_translation(-c_K)
    tip_loc = h["tip"].copy()
    tip_loc.apply_translation(-c_K)
    scr_loc = h["head_w"].copy()
    scr_loc.apply_translation(-h["scr_c"])
    rv = scr_loc.vertices
    rec_pts = rv[(np.abs(rv[:, 0]) < 0.0045) & (np.abs(rv[:, 1]) < 0.0045)
                 & (rv[:, 2] > (RECESS_FLOOR_Z - HEAD_CROP_Z) - 0.0042 - 0.001)]
    # the key end vs the recess, both ways, below the cam-out interference
    stage_start = time.perf_counter()
    qa.check_penetration(
        [("allen_key", tip_loc, "screw", scr_loc),
         ("screw", trimesh.Trimesh(vertices=rec_pts, process=False), "allen_key", key_loc)],
        tol=0.0005, n_samples=240)
    print(f"[QA_TIMING] stage=mesh_penetration elapsed_s="
          f"{time.perf_counter()-stage_start:.3f}", flush=True)
    for stem in ("block_top", "block_bottom"):
        stage_start = time.perf_counter()
        tm, c = rig.meshes[stem]
        HP.pen_static_fast(
            qa, "allen_key", key_loc, tm, c,
            f"allen_key->{stem}", tol=0.0010)
        print(f"[QA_TIMING] stage=static_{stem} elapsed_s="
              f"{time.perf_counter()-stage_start:.3f}", flush=True)
    pen = qa.report["checks"]["penetration"]
    zmin = float((L["low_z"] - Z0).min())
    pen["pairs"]["allen_key->table_top"] = {"min_vertex_z_above_top_mm": round(zmin / MM, 3),
                                           "pass": bool(zmin > -0.0010)}
    # the pinch: fingertip pad boxes vs the key's leg box, every frame
    stage_start = time.perf_counter()
    t_s, ov = pad_key_overlap(
        rig.out_dir / "rollout_states.npz", h["box_c"], h["box_h"],
        states=(qa.t, qa.labels, qa.body_q))
    print(f"[QA_TIMING] stage=pad_key_overlap elapsed_s="
          f"{time.perf_counter()-stage_start:.3f}", flush=True)
    pad_tol = 0.00075
    for s, nm in enumerate(("fr3_leftfinger_pad->key_leg", "fr3_rightfinger_pad->key_leg")):
        j = int(np.argmax(ov[:, s]))
        pen["pairs"][nm] = {"max_depth_mm": round(float(max(ov[j, s], 0.0)) / MM, 3),
                            "at_t": round(float(t_s[j]), 2),
                            "tolerance_mm": pad_tol / MM,
                            "pass": bool(ov[j, s] < pad_tol)}
    pen["note"] = ("key end <-> recess both ways at 0.5 mm (below the 0.575 mm a cam-out "
                   "needs), key <-> block halves and table top at 1.0 mm, fingertip pads <-> "
                   "the key's leg box at 0.75 mm (SAT depth, every frame)")
    pen["pass"] = bool(all(v.get("pass", True) for v in pen["pairs"].values()))
    stage_start = time.perf_counter()
    qa.check_envelope(
        ["allen_key", "screw"],
        [-0.25, -0.25, Z0 - 0.01],
        [0.35, 0.45, Z0 + 0.40])
    print(f"[QA_TIMING] stage=envelope elapsed_s="
          f"{time.perf_counter()-stage_start:.3f}", flush=True)
    for k_, c_ in crit.items():
        qa.report["checks"][k_] = c_
    qa.report["pass"] = all(c.get("pass", True) for c in qa.report["checks"].values())
    report_start = time.perf_counter()
    report = rig.finish(qa)
    changes = [
        ("starts with a free Allen key between the pads in operating pose; returns to table" if h["in_hand"] else
         "starts with the Allen key lying flat on the table; picked up by a top-down pinch and returned"),
        "kit parts (assets/bodies_kit/allen_key, screw_block); no sim Allen-key task existed",
        "the long leg drives the screw: the key is tilted 90 deg in free air by the hand "
        "(horizontal hand), and the hand ORBITS the screw axis to turn it; strokes of "
        f"~{STROKE_DEG:.0f} deg, each ended by an unwind of the wind-up, with lift -> "
        "align -> re-insert between them",
        ("start: threads unengaged -- head 4.0 mm above the seat, 615 deg of the 2.34 mm "
         "right-hand thread to go" if mode == "tighten" else
         "start: SEATED with 20 mN.m of breakaway preload (stiction model)"),
        "thread model (as the screwdriver-from-table tasks on the same kit screw): helix "
        "spring between the screw's axial and rotary dofs, load-dependent elasto-plastic "
        "thread friction, hard seat stops, seat preload 0.7 x the drive torque measured at "
        "the recess while seating (no floor, capped 40 mN.m), released once backed off "
        "10 deg; the helix engages from the first degree",
        f"probe: {PROBE_TAU * 1000:.0f} mN.m on the screw after the robot left, loosen-way "
        "then tighten-way",
        "collider: the gripped straight stretch of the long leg (x 9..52 mm) is an analytic "
        "5 x 5 mm box (its 0.5 mm edge fillets dropped) -- mesh-vs-box pad contacts there "
        "produced ~45 deg edge normals that pushed the key out of the pinch; the bend and "
        "the drive end stay meshes, the CAD mesh is the visual",
        "visual only: the whole screw is drawn (the collider is its head); kit colours "
        "(yellow block, grey screw, black key)",
    ]
    result = save_appendix_verdict(
        rig, task=TITLE[mode],
        source="new task (no suite counterpart); thread model after "
               "appendix_tasks/_screwdriver_table.py",
        spec=SPEC[mode], criteria=crit, physics_qa=report,
        changes=changes)
    print(f"[QA_TIMING] stage=report_write elapsed_s="
          f"{time.perf_counter()-report_start:.3f}", flush=True)
    print(f"[QA_TIMING] stage=total elapsed_s="
          f"{time.perf_counter()-qa_total_start:.3f}", flush=True)
    return result
