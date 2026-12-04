# Allen Key unified policy physics and QA

This interface reuses the task scene captured by `load_task_scene()`, the
existing `RelativeEEF10DActionAdapter`, the finalized `ThreadModel`,
`DriveContacts`, `PairProbe`, `RobotContactProbe`, and the original
geometric QA functions. It never calls the captured expert `control_cb` or
`extra_cb`.

## Enablement and cadence

The feature is disabled by default. Set
`PolicyEnvConfig(enable_task_physics=True)` to sample the structured physics
interface after every completed 60 Hz physics frame. This evidence remains
privileged evaluator state and is never returned from `observe()`.

`enable_strict_qa=True` additionally runs the post-policy two-way torque
probe and original geometry checks when `evaluate()` is called. These
operations happen only after policy execution. Probe frames do not count as
policy actions and never feed a model observation.

## Structured state

`AllenKeyPhysicalSnapshot` exposes screw angle/head rise, measured TCP and
tool poses, tool velocity, bilateral pad forces, key/screw drive torque,
key/table/block and robot/object contacts, ThreadModel preload/axial load,
actual finger stiffness, insertion and seating geometry, and event reasons.
`AllenKeyPolicyRuntime.events` records every stiffness/preload transition.

## Event-driven mechanisms

Finger stiffness uses the finalized model's two finger gains. It ramps over
approximately 0.2 s toward the configured scale only when all physical
evidence is present:

- tighten mode;
- screw at the original seat angle and head-height tolerance;
- key end more than 2 mm into the recess, within 1 mm radially and 15 degrees
  of the recess flats, with measured key/screw contact;
- measured recess drive torque at least 3 mNm.

The original expert condition uses its private `seated` and phase values
(`turn` or `seat_hold`). The policy condition is intentionally more
conservative and is not claimed to be event-for-event equivalent. It can
deactivate during an unloaded hold where the expert phase remains
`seat_hold`.

Preload uses the original `PRELOAD_FRAC`, `PRELOAD_MIN`, `PRELOAD_MAX`
and `ThreadModel.set_preload()`. It tracks the peak measured drive torque
only while physically seated, inserted and loaded. Reverse rotation by the
original release angle clears preload. No predicted action or final QA result
can create preload.

Reset, close and exception paths restore the original finger gains and clear
probe torque. The dirty flag remains set until both the model write and Newton
`ModelFlags.JOINT_DOF_PROPERTIES` notification succeed.

## QA correspondence

The evaluator records the original nine task checks at 60 Hz:

1. `picked_up_from_table`: initial support, lift and bilateral grasp history.
2. `screw_tightened`: seat angle, head rise, 600 degree turn and measured
   24 mNm seating torque.
3. `stationary_under_small_torque`: independent loosen/tighten probe windows.
4. `turned_by_the_tool_in_hand`: bilateral pads, recess torque, no direct
   robot/screw drive and no screw motion while disengaged.
5. `no_cam_out`: insertion depth, flats angle and radial error history.
6. `key_off_screw`: post-extraction contact, vertical and radial clearance.
7. `key_returned_to_table`: support, flatness, pose, speed and contact history.
8. `released_and_clear`: finger release, contact history and 50 mm TCP retreat.
9. `robot_stopped`: continuous 0.4 s link-speed window below 5 mm/s.

The original four physical checks are `finite`, `velocity_spikes`,
`penetration` and `workspace_envelope`. The penetration check reuses the
original 240-frame recess mesh queries, block checks, table threshold and
per-frame fingertip/key SAT calculation.

`strict_success=True` requires all nine task checks and all four physical
checks with complete evidence. Missing probe or geometry evidence yields
`strict_success=None` and named `unsupported_checks`. A completed failing
check yields `strict_success=False`. `physical_success` remains a
diagnostic subset and is never promoted to strict success.

## Replay commands

Simulation environment:

```bash
# A. Original 60 Hz 9D joint-position targets
python -m force_bench.policy.replay_allen_key EPISODE_DIR \
  --mode joint_60hz --max-actions 600

# B. Original 60 Hz recorded EEF targets
python -m force_bench.policy.replay_allen_key EPISODE_DIR \
  --mode eef_target_60hz --max-actions 600

# C. 12 Hz fixed-chunk-anchor relative 10D EEF targets
python -m force_bench.policy.replay_allen_key EPISODE_DIR \
  --mode eef_relative_12hz --max-actions 120

# Add the independent final probe and exact geometry QA.
python -m force_bench.policy.replay_allen_key EPISODE_DIR \
  --mode eef_relative_12hz --strict-qa
```

Official DP model environment:

```bash
python -m force_bench.dp.official_server \
  --config packages/force-bench/config/dp/allen_key_smoke.yaml \
  --checkpoint outputs/dp/official_allen_key_smoke/checkpoints/latest.ckpt \
  --host 127.0.0.1 --port 8765
```

Separate simulation environment:

```bash
python -m force_bench.dp.run_official_closed_loop \
  --scene tighten_screw_with_allen_key_from_table \
  --host 127.0.0.1 --port 8765 --max-steps 600 \
  --enable-task-physics

# Strict QA is explicit and runs only after policy actions finish.
python -m force_bench.dp.run_official_closed_loop \
  --scene tighten_screw_with_allen_key_from_table \
  --host 127.0.0.1 --port 8765 --max-steps 600 \
  --strict-qa
```

Suggested regression commands (not run by this change):

```bash
# Simulation environment
pytest -q packages/force-bench/tests/test_allen_key_policy_runtime.py \
  packages/force-bench/tests/test_policy_interfaces.py \
  packages/force-bench/tests/test_multimodal_policy.py

# Model environment
pytest -q packages/force-bench/tests/test_a4_official_dp.py \
  packages/force-bench/tests/test_dp_allen_key_protocol.py
```
