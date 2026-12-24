# E2 Official Diffusion Policy protocol

New training runs use `causal_v2_tolerant`. The tolerance is one millionth
of the smallest source interval (plus a machine-epsilon floor); it corrects
numerically equivalent clock boundaries but cannot admit a genuinely future
sample. Existing configs/checkpoints without an explicit contract remain
`causal_v1_strict`.

For v2, the first training decision is policy action 0. Its two observation
slots both contain the real causal t=0 observation. Official trajectory slot 0
(the historical slot for obs horizon 2) repeats expert action 0 because no
pre-episode command exists. The upstream executable slice remains slots 1:9.

New checkpoints carry task, sampling, initial-history and split identity in
`contactbench_contract`. Inference requires the configured EMA/model and
normalizer tensors to exist and match the checkpoint exactly. The simulator
also sends its expected task name to the inference server.

`official_train` calls the pinned upstream workspace unchanged, then uses its
BaseWorkspace serializer to write both a unique
`final-step-NNNNNNNN.ckpt` and the resume `latest.ckpt`, plus a sidecar with
the actual global step, epoch, and requested step plan. Periodic checkpoints
remain controlled by the upstream workspace.

In upstream commit 5ba07ac, `training.max_train_steps` limits batches **per
epoch**; it is not a total/global limit. The adapter therefore exposes it as
`--max-steps-per-epoch`. `--target-global-step N` is a fresh-run exact mode:
it measures the complete training dataloader, requires
`gradient_accumulate_every=1`, and only accepts N divisible by full
batches-per-epoch. This keeps optimizer updates, cosine scheduler duration,
epoch shuffling, and recorded global_step consistent. Non-divisible targets
fail with the adjacent valid values instead of silently approximating. The
single-episode YAML intentionally defaults to one complete epoch and no
per-epoch truncation; duration must be selected explicitly.

The single-episode configuration filters only the declared training split.
Validation remains the manifest's validation split. Evaluation of the selected
training episode must use `--split train` and is explicitly in-sample.

Online execution accepts 1, 2, 4 or 8 actions from the unchanged official
8-action output. Every replan establishes a new measured TCP anchor. The
default remains 8.


## E2-B5-A absolute world-EEF ablation

The opt-in action representation
`world_absolute_eef_xyz_rot6d_absolute_gripper_width_m` changes only the
training target and online action decoder.  The observation remains the same
10D current-anchor-relative EEF history.  Each action is a world-frame TCP
position, world rotation in the existing 6D column convention, and absolute
gripper width in metres.  Labels come directly from
`action_tcp_target_world_xyzw` and `action_gripper_width_m`; they are not
computed from measured state deltas.

At every replan the online environment decodes all eight predictions as fixed
world targets.  It then converts the chunk once against the current measured
TCP anchor and reuses the existing relative-EEF IK/control path.  Consequently
execution horizons 1, 2, 4, and 8 do not reinterpret later targets relative to
intermediate measured poses.  The server handshake and checkpoint contract
reject relative/absolute mismatches before actions are applied.

The absolute experiment uses
`config/dp/official_allen_key_single_episode_absolute_v2.yaml`.  It requires a
fresh normalizer and fresh training run; relative checkpoints remain valid only
with relative configs.  The final sub-policy interval is included only when a
complete causal action target exists inside the episode.  No partial interval
or cross-episode padding is fabricated.

Example commands:

```bash
export TB_DP_DATA=/home/zdh/contactbench_models/allen_key/datasets/allen_key_multimodal_d3
export TB_DP_SPLIT_MANIFEST=/home/zdh/contactbench_models/allen_key/datasets/allen_key_multimodal_d3/split_manifest.json
export TB_DP_EPISODE_ID=tighten_screw_with_allen_key_from_table_20261202T035434927009Z_048fcc7d
CFG=packages/force-bench/config/dp/official_allen_key_single_episode_absolute_v2.yaml

python -m force_bench.dp.official_train --config "$CFG" --max-steps 5184
python -m force_bench.dp.official_predict --config "$CFG" --checkpoint /path/to/latest.ckpt --split train
python -m force_bench.dp.evaluate_official_trajectory --config "$CFG" --checkpoint /path/to/latest.ckpt --split train --episode "$TB_DP_EPISODE_ID" --output-dir /tmp/dp_absolute_teacher_forced

python -m force_bench.dp.official_server --config "$CFG" --checkpoint /path/to/latest.ckpt --host 127.0.0.1 --port 8765
python -m force_bench.dp.run_official_closed_loop --scene tighten_screw_with_allen_key_from_table --enable-task-physics --strict-qa --post-policy-probe --geometry-qa --action-representation world_absolute_eef_xyz_rot6d_absolute_gripper_width_m --execution-horizon 1 --max-steps 120 --diagnostics-dir /tmp/dp_absolute_h1
```

Repeat the last command with `--execution-horizon 2`, `4`, and `8`.
These are controlled execution ablations; static implementation does not
constitute a successful closed-loop experiment.
