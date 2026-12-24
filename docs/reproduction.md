# ContactBench reproduction lock and official B1

## Versions

The existing force_bench.dp.model implementation remains the legacy engineering baseline.
Official B1 directly imports the encoder, ConditionalUnet1D, DDPM scheduler,
LinearNormalizer, action slicing, EMA and workspace from
real-stanford/diffusion_policy at 5ba07ac.

Locked future routes are reactive_diffusion_policy at 8ed82a3, openpi at 15a9616,
and ftp1-policy at 89fa681. upstreams.lock.yaml is authoritative; third_party is ignored.

## A4 action and timing contract

The paper-facing action is 10D: translation in the fixed chunk-anchor TCP frame
(m), the first two columns of R_anchor_tcp_target (6D), and absolute gripper
width (m). A replan captures one measured TCP anchor. Every target in that chunk
uses the same anchor and is executed through existing FK/IK, limits and failure handling.

New episodes record measured command-start TCP pose, FK of the exact recorded 9D
expert target, measured width and commanded width. Old episodes missing these
fields are rejected for 10D; state differences are never substituted for commands.
Recorded action_target_velocity and action_feedforward remain part of the equivalence audit.

At 12 Hz an action spans five 60 Hz frames. At 24 Hz the causal online schedule uses cumulative floor edges and
alternates 2 and 3 frames. Offline selection uses timestamps. Official horizon is
16, observation history 2 and execution horizon 8. Upstream predict_action starts
at n_obs_steps-1 (index 1), so the dataset places the causal previous command at
index 0 and current command at index 1. Images are causal only.

## Install

    python scripts/fetch_upstreams.py --verify-only
    conda create -n contactbench-dp python=3.10 -y
    conda activate contactbench-dp
    python -m pip install --upgrade pip
    python -m pip install torch==2.2.2 torchvision==0.17.2 --index-url https://download.pytorch.org/whl/cu121
    python -m pip install -e third_party/diffusion_policy
    python -m pip install -e packages/force-bench --no-deps

Torch/CUDA are deployment pins for RTX 4090, not paper-reported hyperparameters.
Undisclosed network, EMA and scheduler values are inherited from the pinned upstream.

## Data and training

outputs/datasets/card_multimodal remains usable by legacy 9D. Official 10D can
reuse it only if it contains the four A4 FK/anchor arrays. Otherwise collect into
a new directory (never overwrite old data):

    conda activate contactbench
    TB_COLLECT_DIR=outputs/datasets/card_multimodal_a4 TB_COLLECT_TASK=retrieve_card_from_deck TB_COLLECT_RGB=1 TB_COLLECT_RGB_CAMERAS=wrist TB_COLLECT_RGB_FPS=12 python -m force_bench.appendix_tasks.retrieve_card_from_deck

Smoke and paper runs:

    conda activate contactbench-dp
    TB_DP_DATA=outputs/datasets/card_multimodal_a4 python -m force_bench.dp.official_train --config packages/force-bench/config/dp/official_smoke.yaml
    TB_DP_DATA=outputs/datasets/card_multimodal_a4 python -m force_bench.dp.official_train --config packages/force-bench/config/dp/official_paper.yaml

Paper config is wrist RGB 3x240x320, 12 Hz, obs 2, horizon 16, action 10D,
batch 64, LR 1e-4, cosine, warmup 500 and 501 epochs from scratch.
Single-episode overfit uses every window; its validation is diagnostic, not an
independent test split. The upstream-compatible offline runner deliberately returns
metrics only and never starts Newton from the training workspace. Images are divided
by 255 and receive an explicit identity normalizer; action and agent_pos use the
official LinearNormalizer.

Prediction:

    TB_DP_DATA=outputs/datasets/card_multimodal_a4 python -m force_bench.dp.official_predict --config packages/force-bench/config/dp/official_smoke.yaml --checkpoint outputs/dp/official_card_smoke/checkpoints/latest.ckpt

Training-side inference server:

    conda activate contactbench-dp
    python -m force_bench.dp.official_server --config packages/force-bench/config/dp/official_smoke.yaml --checkpoint outputs/dp/official_card_smoke/checkpoints/latest.ckpt --device cuda:0

Simulation-side closed loop:

    conda activate contactbench
    python -m force_bench.dp.run_official_closed_loop --policy-hz 12 --execution-horizon 8 --max-steps 600

The existing Card evaluator and TCP/NPZ transport are reused. No expert controller
or expert auxiliary command is injected. Upstream predicts a 16-step action_pred,
then returns exactly action_pred[1:9], so each closed-loop replan executes exactly
eight 10D actions. Dataset index 1 is the command at the current observation and
every target in the sequence is expressed against that current fixed TCP anchor.
Episodes with missing/non-finite fields or nonzero recorded velocity/feedforward
controls are rejected rather than silently converted.

## Checks

    python -m compileall -q packages/force-bench/src/force_bench scripts
    pytest -q packages/force-bench/tests/test_a4_official_dp.py
    pytest -q packages/force-bench/tests/test_diffusion_policy.py
    pytest -q packages/force-bench/tests/test_policy_interfaces.py

## Limits and next routes

Old Card data usually needs recollection for exact 10D but remains valid legacy 9D.
The 10D representation does not prove position-only control is equivalent when
recorded auxiliary commands are nonzero. Formal results need whole episode/seed
splits and multiple episodes. RDP, pi0.5 and FTP-1 are version-locked only and
still need model-specific adapters. GelSight pressure is physical pressure, not
tactile RGB, and no conversion is implied.


## Offline dependency boundary

Episode discovery, RGB checksum/timestamp validation, window construction, pure
10D EEF conversion, official training, offline prediction and the PyTorch inference
server do not import Warp, Newton, MuJoCo or TeleopCamera. Simulation dependencies
are loaded only when a capture/live camera or online EEF controller is constructed.
This same boundary is intended for the later RDP, pi0.5 and FTP-1 dataset adapters.

    python -c "from force_bench.data.dataset import EpisodeWindowDataset; from force_bench.robot.eef_action import encode_relative_eef; print('offline imports ok')"
    pytest -q packages/force-bench/tests/test_offline_dependency_isolation.py


## B2 — official Reactive Diffusion Policy

B2 is locked to `xiaoxiaoxh/reactive_diffusion_policy@8ed82a3`.  The
`force_bench.rdp` package is adapter code only: AT is the upstream
`VAE`, LDP is the upstream `LatentDiffusionUnetImagePolicy`, and training
uses the two upstream workspaces.  Third-party sources are never patched.

### Time and tensor contract

- physics: 60 Hz;
- fast action/tactile axis: 24 Hz (physics frames alternate 2 and 3);
- slow visual/latent planning: 12 Hz;
- two causal slow observations are selected from four 24 Hz slots with the
  upstream `[::-2][::-1]` rule, ending at the current anchor;
- AT horizon: 32 fast samples; the official action slice starts at index
  `2 * 2 - 1 = 3`;
- 10-D action: fixed-chunk-anchor relative EEF translation (m), rotation 6D,
  and absolute gripper width (m);
- observation: wrist RGB `[2,3,240,320]`, relative EEF state `[2,10]`,
  and two independent 15-D GelSight PCA embeddings `[2,30]`;
- AT's RNN decoder receives causal 24 Hz marker embeddings.  Online inference
  plans one latent at 12 Hz, then decodes one action at each of two 24 Hz
  ticks using only marker samples available at that tick.

### Marker/PCA compatibility gate

Hydrogel exposes physical normal and shear displacement, from which collection
can record the two 9x7 marker grids as
`tactile_marker_displacement_px [action,2,63,2]`. Components are image
`(x right, y down)`, in pixels; rows are ordered by the simulator's fixed
9x7 row-major identities. Set `TB_COLLECT_TACTILE_MARKERS=1` to enable it.

The official PCA files are present and have the expected affine contract:
normalized `[63*2]` offsets, `(x/width,y/height)`, then
`(x - mean) @ W -> 15D`. At 8ed82a3 the real detector declares a 7-row by
9-column grid and flattens its tracker output row-major. ContactBench renders a
9-row by 7-column grid because its tactile image axes are rotated. The public
code contains no calibration establishing rotation direction and marker-ID
correspondence between those two grids. A transpose inferred only from the
shared count of 63 is therefore not accepted as certification.

Two modes are supported:

- `official`: the original upstream mean/basis and strict
  `official_pca_compatible=true` gate; unchanged.
- `simulation_fitted`: independently fits centered 15-D PCA per physical pad
  from normalized ContactBench marker displacement in training episodes.
  The immutable artifact records episode IDs, source array hashes, split,
  fit scope, marker contract, normalization, NumPy version, code revision,
  reconstruction metrics and checksums of both means/bases.

A one-episode artifact must be explicitly marked
`engineering_smoke_single_episode`. Formal artifacts accept training episodes
only and must be fitted after the episode/seed split. Test episodes are never an
input. Pressure is never accepted as marker motion and no random feature is
generated. Training checkpoints store the PCA fingerprint; prediction and the
inference server reject a changed artifact, and the simulator client sends the
same fingerprint at every replan.

### Isolated environment

```bash
conda env create -f environments/contactbench-rdp.yaml
conda activate contactbench-rdp
pip install torch==1.13.1+cu117 torchvision==0.14.1+cu117 \
  torchaudio==0.13.1 --extra-index-url https://download.pytorch.org/whl/cu117
pip install -e packages/force-bench --no-deps
python scripts/fetch_upstreams.py --name reactive_diffusion_policy
```

The simulator remains in the separate `contactbench` environment.  The
socket server is the boundary between PyTorch/cu117 and Warp/Newton.

### Commands (run only after the marker contract is certified)

```bash
export TB_RDP_DATASET=outputs/datasets/card_multimodal_rdp
export TB_RDP_UPSTREAM=third_party/reactive_diffusion_policy
export TB_RDP_PCA_MODE=simulation_fitted
export TB_RDP_PCA_ARTIFACT=outputs/rdp/pca/card_sim15

# Current single successful trajectory: engineering smoke only.
python -m force_bench.rdp.fit_pca "$TB_RDP_DATASET" \
  --output "$TB_RDP_PCA_ARTIFACT" --split-name train \
  --smoke-single-episode

python -m force_bench.rdp.audit_data "$TB_RDP_DATASET" \
  --pca-mode simulation_fitted --pca-artifact "$TB_RDP_PCA_ARTIFACT"

# Formal runs require an explicit newline-delimited train episode list.
# python -m force_bench.rdp.fit_pca outputs/datasets/card_rdp_all \
#   --output outputs/rdp/pca/card_train_sim15 --split-name train \
#   --train-episode-list configs/card_rdp_train_episode_ids.txt

# AT smoke, then paper-oriented training
python -m force_bench.rdp.official_train --stage at \
  --config packages/force-bench/config/rdp/at_smoke.yaml
python -m force_bench.rdp.official_train --stage at \
  --config packages/force-bench/config/rdp/at_paper.yaml

export TB_RDP_AT_CHECKPOINT=outputs/rdp/at_smoke/checkpoints/latest.ckpt
python -m force_bench.rdp.official_train --stage ldp \
  --config packages/force-bench/config/rdp/ldp_smoke.yaml
python -m force_bench.rdp.official_train --stage ldp \
  --config packages/force-bench/config/rdp/ldp_paper.yaml

python -m force_bench.rdp.official_predict \
  --config packages/force-bench/config/rdp/ldp_smoke.yaml \
  --checkpoint outputs/rdp/ldp_smoke/checkpoints/latest.ckpt

python -m force_bench.rdp.official_server \
  --config packages/force-bench/config/rdp/ldp_smoke.yaml \
  --checkpoint outputs/rdp/ldp_smoke/checkpoints/latest.ckpt --port 8766
```

In the simulation environment:

```bash
TB_GELSIGHT=1 python -m force_bench.rdp.run_closed_loop \
  --scene retrieve_card_from_deck --port 8766 \
  --pca-mode simulation_fitted \
  --pca-artifact outputs/rdp/pca/card_sim15
```

Collection for a new marker-bearing multimodal episode uses the normal task
command plus `TB_COLLECT_TACTILE_MARKERS=1`; it does not alter expert
control, cameras, physics, or QA.  The already validated DP data and B1
commands remain unchanged.

Static/regression checks recommended:

```bash
python -m compileall -q packages/force-bench/src/force_bench/rdp
pytest -q packages/force-bench/tests/test_rdp_official.py
pytest -q packages/force-bench/tests/test_a4_official_dp.py \
  packages/force-bench/tests/test_policy_interfaces.py
```


## B3 — official OpenPI pi0.5

B3 is pinned to Physical-Intelligence/openpi at
`15a9616a00943ada6c20a0f158e3adb39df2ccac`. That revision contains both
the primary Flax/JAX trainer (`scripts/train.py`) and an official PyTorch
trainer. ContactBench uses the JAX path because the published
`pi05_base/params` checkpoint is an Orbax/JAX parameter tree. The upstream
model, flow-matching loss, tokenizer, transforms, optimizer, EMA and checkpoint
implementation are not copied or modified.

The model remains the official 32-dimensional pi0.5 architecture. ContactBench
provides a physical 10D state/action, applies the upstream
`PadStatesAndActions(32)`, and removes padding with an output transform.
No `DeltaActions` transform is applied: each 32-step target chunk is already
encoded relative to the single measured TCP anchor at its planning timestamp.
The 10D order is translation in metres, rotation 6D (first two rotation-matrix
columns), and absolute total gripper width in metres.

Only the wrist camera is real. It is provided as `left_wrist_0_rgb`; the base
and right-wrist placeholders are zero images with masks set false. Original
320x240 RGB is resized with aspect-ratio-preserving zero padding by the official
`ResizeImages(224,224)` transform. State is the current TCP relative to itself
(identity rotation and zero translation) plus measured gripper width. The prompt
is `pick up the thin object on the table`. Images are selected causally at
12 Hz and may repeat for two 24 Hz actions; timestamp and age remain auditable.

### Locked environment and storage

```bash
cd /path/to/contactbench-sim
git pull --ff-only
git -C third_party/openpi rev-parse HEAD
# Must print 15a9616a00943ada6c20a0f158e3adb39df2ccac

cd third_party/openpi
uv sync --locked
cd ../..
uv pip install --python third_party/openpi/.venv/bin/python \
  -e packages/force-bench --no-deps

mkdir -p /home/zdh/contactbench_models/pi05/{pretrained,checkpoints,assets,logs,cache}
```

The locked environment is Python 3.11, JAX 0.5.3 with CUDA 12, Flax 0.10.2,
Orbax 0.11.13, and PyTorch 2.7.1. It is independent of the Python 3.12
simulation environment.

### Pretrained checkpoint

```bash
gcloud storage cp --recursive \
  gs://openpi-assets/checkpoints/pi05_base \
  /home/zdh/contactbench_models/pi05/pretrained/
test -d /home/zdh/contactbench_models/pi05/pretrained/pi05_base/params
```

This is the upstream checkpoint URI used by the locked config itself. Do not
start fine-tuning if `params` is absent; random initialization is not an
accepted fallback.

### Data audit and train-only normalization

```bash
OPENPI_PY=third_party/openpi/.venv/bin/python
$OPENPI_PY -m force_bench.pi05.audit_data \
  --data outputs/datasets/card_multimodal_a4

$OPENPI_PY -m force_bench.pi05.compute_norm_stats \
  --data outputs/datasets/card_multimodal_a4 \
  --output /home/zdh/contactbench_models/pi05/assets
```

The current single episode is an engineering smoke set only. Formal statistics
must be recomputed after an episode/seed split using training episodes only.

### Training

Smoke (batch 1, ten updates, BF16, full fine-tuning):

```bash
XLA_PYTHON_CLIENT_MEM_FRACTION=0.90 \
JAX_COMPILATION_CACHE_DIR=/home/zdh/contactbench_models/pi05/cache/jax \
WANDB_DIR=/home/zdh/contactbench_models/pi05/logs \
third_party/openpi/.venv/bin/python -m force_bench.pi05.official_train \
  --profile smoke --exp-name card_smoke \
  --data outputs/datasets/card_multimodal_a4 \
  --model-root /home/zdh/contactbench_models/pi05 \
  --overwrite
```

Formal profile uses full fine-tuning, batch 64, 20,000 updates, LR 5e-5,
500-step warmup and cosine decay to 5e-6:

```bash
third_party/openpi/.venv/bin/python -m force_bench.pi05.official_train \
  --profile paper --exp-name card_full \
  --data outputs/datasets/card_multimodal_a4 \
  --model-root /home/zdh/contactbench_models/pi05
```

A 48GB 4090 is not guaranteed to fit official full fine-tuning. The locked JAX
trainer has no gradient-accumulation option and single-device FSDP cannot reduce
memory. If batch 1 OOMs, the honest alternatives are multi-GPU full fine-tuning
or a separately labelled LoRA/frozen-parameter protocol; neither is equivalent
to the requested full fine-tuning result. The locked PyTorch trainer enables
gradient checkpointing, but using it requires an officially converted
safetensors base checkpoint and is a distinct backend protocol.

### Prediction and closed loop

The smoke final checkpoint is normally step 9:

```bash
PI05_CKPT=/home/zdh/contactbench_models/pi05/checkpoints/contactbench_pi05_smoke/card_smoke/9

third_party/openpi/.venv/bin/python -m force_bench.pi05.official_predict \
  --profile smoke --checkpoint "$PI05_CKPT" \
  --data outputs/datasets/card_multimodal_a4 \
  --model-root /home/zdh/contactbench_models/pi05

third_party/openpi/.venv/bin/python -m force_bench.pi05.official_server \
  --profile smoke --checkpoint "$PI05_CKPT" \
  --data outputs/datasets/card_multimodal_a4 \
  --model-root /home/zdh/contactbench_models/pi05 \
  --host 127.0.0.1 --port 8767
```

In the separate simulation environment:

```bash
conda activate contactbench
python -m force_bench.pi05.run_closed_loop \
  --scene retrieve_card_from_deck --host 127.0.0.1 --port 8767 \
  --execution-horizon 8 --max-fast-steps 24
```

The socket carries only wrist RGB and the 10D state. GelSight may remain part of
scene physics but is not a model input. Each replan installs one measured TCP
anchor and executes a configurable prefix of the returned 32x10 chunk.

Static checks:

```bash
python -m compileall -q packages/force-bench/src/force_bench/pi05
pytest -q packages/force-bench/tests/test_pi05_official.py
```


### RTX 4090 smoke memory profiles

The original `smoke` and `paper` profiles are unchanged. Two explicitly
labelled alternatives are available for the 49.97 GiB JAX initialization OOM:

- `smoke_no_ema` is still full-parameter fine-tuning. It is identical to
  `smoke` except that `ema_decay=None`, so the train state does not retain a
  second complete EMA parameter tree. The locked checkpoint code saves ordinary
  parameters when EMA is absent, and the standard policy loader restores the
  same `params` item for inference.
- `smoke_lora` is an engineering fallback, not the paper full-fine-tuning
  protocol. It uses the locked OpenPI variants `gemma_2b_lora` and
  `gemma_300m_lora`, the matching
  `Pi0Config.get_freeze_filter()`, the official
  `CheckpointWeightLoader` (which initializes only missing `.*lora.*`
  parameters), and `ema_decay=None`. Data, normalization, prompt, 24 Hz
  timing, 32-step horizon, internal 32D padding and physical 10D output remain
  identical.

Full-parameter smoke without EMA:

```bash
third_party/openpi/.venv/bin/python -m force_bench.pi05.official_train \
  --profile smoke_no_ema --exp-name card_no_ema \
  --data outputs/datasets/card_multimodal_a4 \
  --model-root /home/zdh/contactbench_models/pi05 --overwrite

PI05_CKPT=/home/zdh/contactbench_models/pi05/checkpoints/contactbench_pi05_smoke_no_ema/card_no_ema/9
third_party/openpi/.venv/bin/python -m force_bench.pi05.official_predict \
  --profile smoke_no_ema --checkpoint "$PI05_CKPT" \
  --data outputs/datasets/card_multimodal_a4 \
  --model-root /home/zdh/contactbench_models/pi05
third_party/openpi/.venv/bin/python -m force_bench.pi05.official_server \
  --profile smoke_no_ema --checkpoint "$PI05_CKPT" \
  --data outputs/datasets/card_multimodal_a4 \
  --model-root /home/zdh/contactbench_models/pi05 \
  --host 127.0.0.1 --port 8767
```

Official OpenPI LoRA smoke fallback:

```bash
third_party/openpi/.venv/bin/python -m force_bench.pi05.official_train \
  --profile smoke_lora --exp-name card_lora \
  --data outputs/datasets/card_multimodal_a4 \
  --model-root /home/zdh/contactbench_models/pi05 --overwrite

PI05_CKPT=/home/zdh/contactbench_models/pi05/checkpoints/contactbench_pi05_smoke_lora/card_lora/9
third_party/openpi/.venv/bin/python -m force_bench.pi05.official_predict \
  --profile smoke_lora --checkpoint "$PI05_CKPT" \
  --data outputs/datasets/card_multimodal_a4 \
  --model-root /home/zdh/contactbench_models/pi05
third_party/openpi/.venv/bin/python -m force_bench.pi05.official_server \
  --profile smoke_lora --checkpoint "$PI05_CKPT" \
  --data outputs/datasets/card_multimodal_a4 \
  --model-root /home/zdh/contactbench_models/pi05 \
  --host 127.0.0.1 --port 8767
```

For either server, closed-loop execution remains:

```bash
conda activate contactbench
python -m force_bench.pi05.run_closed_loop \
  --scene retrieve_card_from_deck --host 127.0.0.1 --port 8767 \
  --execution-horizon 8 --max-fast-steps 24
```


## B4.2 — FTP-1 simulation tactile adapter

FTP-1 remains pinned at `89fa681d6c014cce28300946b7526db808e0b1c1`.
Collection is opt-in and independent of the DP/RDP/pi0.5 RGB/marker controls:

```bash
TB_COLLECT_DIR=outputs/datasets/card_ftp1_raw \
TB_COLLECT_TASK=retrieve_card_from_deck \
TB_COLLECT_RGB=1 TB_COLLECT_RGB_CAMERAS=wrist TB_COLLECT_RGB_FPS=12 \
TB_GELSIGHT=1 \
TB_COLLECT_TACTILE_RGB=1 TB_COLLECT_TACTILE_RGB_FPS=24 \
python -m force_bench.appendix_tasks.retrieve_card_from_deck
```

Physics remains 60 Hz and the expert/task configuration is unchanged. Existing `Rig.run`
calls `RigCollector.after_step` after each completed physics frame. The new capture
samples both current Hydrogel pads at post-step timestamps on a 24 Hz due schedule.
No initial image is fabricated: first policy row starts at the first real tactile frame. Collection requires `TB_GELSIGHT=1` so both Hydrogel sensors exist.
Wrist RGB remains the existing wrist camera stream at 12 Hz. Conversion selects only
latest images/state timestamps `<=` each 24 Hz policy timestamp; timestamps and ages
are audit data, so repeated wrist frames are expected and future observation leakage is
rejected.

The optical path is the actual CPU renderer:
`HydroelasticGelSight.sample(...).normal_displacement_m` →
`hydrogel.render.raster_to_image` → `TaximRenderer.render`. `TaximRenderer` loads the
vendored GelSight Mini `polycalib.npz` and `bg.png`, returning native uint8 RGB
`(320,240,3)`. No pressure visualization, marker overlay, or placeholder image is
used. It opens no window and is intended to work headlessly; runtime/headless behavior
has **not** been executed in this code-only change. FTP-1's pinned Zarr loader resizes
image tactile data with OpenCV `cv2.resize(...,(224,224))`; wrapper inference uses the
pinned OpenPI `resize_with_pad(...,224,224)` for wrist RGB and the wrapper's domain,
then shared, state/tactile normalization. Sensor input metadata is
`right_tactile_gripper`, `GelSightMini`, function areas `[0,1]`, ordered
`gel_left, gel_right`.

### Official Zarr mapping and A4 action boundary

| FTP-1 Zarr key | ContactBench source / semantics |
| --- | --- |
| `timestamps` | causal 24 Hz policy grid in simulation seconds |
| `right_wrist_camera_rgb` | existing wrist RGB stream; causal hold-last |
| `right_wrist_pose` | measured command-start TCP world pose, xyz + rotvec; official pose supervision is trajectory-derived, not exact A4 command targets |
| `right_hand_joints` / `right_hand_joints_idx` | measured absolute width (m), index 28 |
| `right_tactile_data_gripper` | Taxim uint8 RGB, [time, gel_left/gel_right, 320,240,3] |
| `right_tactile_area_gripper` | repeated [0,1] |
| `right_tactile_sensor_gripper` | `GelSightMini` |
| `right_tactile_type_gripper` | `image` |
| `sub_task_instruction` | exact `pick up the thin object on the table.` |

The official loader builds the default 120D UAS. Its pinned layout API
`get_ftp1_action_group_slices(48, 7, 15)` defines right wrist pose at [0:9],
right arm joints at [9:16], right canonical hand block [16:48], left arm thereafter,
head/reserved fields last. Gripper hand slot 28 is therefore flat action index 44.
The adapter queries these official group slices and the official gripper-slot
constant rather than assuming the first nine and a magic gripper index.
It derives pose targets from the world-frame `right_wrist_pose` trajectory and applies
`action_pose_rep=relative` once against the current anchor. ContactBench records
measured command-start TCP states in that standard field; exact A4 FK command targets
are retained only in extra provenance arrays. Therefore the official pose labels are
trajectory/state-derived and are not claimed to be equivalent to exact commanded
targets. Configure
`action_joint_rep=mix` so hand slot 28 remains absolute. `decode_action_chunk` extracts
the first 9 pose values and flat index 44; do not convert pose to relative twice.
The pinned loader has no dedicated A4 command-target Zarr key: exact recorded command
targets are retained in `contactbench_a4_action_*` provenance arrays and are not
silently substituted for observations or consumed by the official loader. This means
official pose supervision follows future recorded TCP states; command-target vs
subsequent measured-state equivalence remains an explicit audit item.

### Convert, audit, preview, normalize, and test

Run in the already prepared FTP-1 environment after setting the locked upstream path:

```bash
export PYTHONPATH="$PWD/packages/force-bench/src:$PWD/third_party/ftp1-policy/src"
python -m force_bench.ftp1.convert --data outputs/datasets/card_ftp1_raw \
  --output outputs/datasets/ftp1/contactbench_retrieve_card.zarr
python -m force_bench.ftp1.audit_data --data outputs/datasets/ftp1/contactbench_retrieve_card.zarr
python -m force_bench.ftp1.preview_tactile \
  --episode "$(find outputs/datasets/card_ftp1_raw -name metadata.json -print -quit | xargs dirname)" \
  --index 0 --output outputs/datasets/ftp1/tactile_preview.png

# Official FTP-1 normalization entry point with ContactBench config and cache paths.
CONTACTBENCH_FTP1_CACHE=/home/$USER/contactbench_models/ftp1 \
  bash scripts/compute_norm_stats_ftp1.sh

# User-authorized later, not executed during this change:
python -m pytest packages/force-bench/tests/test_ftp1_adapter.py
```

The current collection has only engineering-smoke status until complete successful
episodes exist. The script above is a recipe, not a claim that collection, conversion,
auditing, normalization, pytest, inference, or optical rendering has been run. For
formal statistics split whole episodes/seeds first and fit normalization on training
episodes only.

### Offline and online preprocessing

`force_bench.ftp1.preprocess.prepare_observation` resizes wrist RGB with official
OpenPI `resize_with_pad`, tactile RGB using the same OpenCV 224x224 resize as the
pinned Zarr loader, packs the current-anchor identity pose and absolute gripper width
into the official 120D state, and passes raw tactile plus the fixed sensor/area IDs
to `FTP1InferenceWrapper`; the wrapper applies its official image/state/tactile
normalization and GelSightMini tokenizer. These pure adapter tests are added but were
not run. No model architecture, expert controller, task success logic, or physics
parameters were changed.


## E1-DP1 — official DP Allen Key protocol

Allen Key training uses the pinned official Diffusion Policy workspace and its
encoder, U-Net, scheduler, normalizer, EMA, optimizer, checkpointing, and action
slice unchanged. ContactBench supplies wrist RGB, 10D relative EEF state/action,
and episode-disjoint splits. The 10D action is relative translation in metres,
rotation 6D, and absolute gripper width in metres; all 16 targets share the TCP
anchor measured at the current planning observation. The upstream current-action
offset remains index `n_obs_steps - 1 = 1`, and only 8 predicted actions are
executed before replanning.

Formal runs require a JSON split manifest. Paths are relative to `TB_DP_DATA`;
each entry repeats the recorded episode ID and seed so stale or mislabelled
manifests fail before window construction. Failed/unvalidated QA episodes,
duplicate IDs, cross-split paths, task mismatches, and seed mismatches are
rejected.

```json
{
  "version": 1,
  "task": "tighten_screw_with_allen_key_from_table",
  "splits": {
    "train": [{"path": "episode_train", "episode_id": "episode_train", "seed": 0}],
    "validation": [{"path": "episode_val", "episode_id": "episode_val", "seed": 1}],
    "test": [{"path": "episode_test", "episode_id": "episode_test", "seed": 2}]
  }
}
```

Legacy datasets without a manifest retain deterministic whole-episode
`val_ratio` splitting. With `val_ratio=0`, validation is deliberately empty:
training windows are never relabelled as independent validation. Normalization
is fitted only by the train dataset and uses the numeric EEF path, so no PNG is
decoded by `get_normalizer()` or `get_all_actions()`.

```bash
export TB_DP_DATA=outputs/datasets/allen_key_multimodal
export TB_DP_SPLIT_MANIFEST=configs/allen_key_dp_splits.json

python -m force_bench.dp.audit_official_dataset \
  --config packages/force-bench/config/dp/allen_key_smoke.yaml

python -m force_bench.dp.official_train \
  --config packages/force-bench/config/dp/allen_key_smoke.yaml
python -m force_bench.dp.official_train \
  --config packages/force-bench/config/dp/allen_key_paper.yaml

python -m force_bench.dp.official_predict \
  --config packages/force-bench/config/dp/allen_key_smoke.yaml \
  --checkpoint outputs/dp/official_allen_key_smoke/checkpoints/latest.ckpt \
  --split validation

pytest -q packages/force-bench/tests/test_dp_allen_key_protocol.py \
  packages/force-bench/tests/test_a4_official_dp.py
```

The smoke profile is one epoch with at most 100 optimizer updates, batch size 4,
W&B disabled, and last-checkpoint saving. The paper-oriented profile keeps batch
64, LR 1e-4, cosine schedule, 500 warmup steps, 501 epochs, EMA, validation, and
periodic checkpoints. Neither profile claims undisclosed ContactBench paper
hyperparameters: remaining architecture and optimizer values are the locked
official workspace defaults already used by B1.

New checkpoints save an explicit ContactBench contract (12 Hz, wrist camera,
10D fixed-anchor EEF semantics). Older verified 10D checkpoints remain loadable
through a warning-producing legacy contract derivation; any timing, camera,
shape, or action-semantics mismatch is rejected. Offline prediction defaults to
the validation split and requires `--split train` explicitly for engineering
single-episode smoke datasets.
