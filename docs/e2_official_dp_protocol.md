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
