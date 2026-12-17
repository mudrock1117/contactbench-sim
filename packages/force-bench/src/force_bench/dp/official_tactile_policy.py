"""Official DP observation extension for ContactBench pressure fusion.

Only observation construction changes. Sampling, loss, scheduler, action
normalization, action slicing and EMA remain the pinned upstream implementation.
"""
from __future__ import annotations

import torch.nn as nn

from force_bench.dp.official import activate_upstream
from force_bench.dp.tactile_encoder import TactileFusionObservationEncoder

activate_upstream()
from diffusion_policy.policy.base_image_policy import BaseImagePolicy
from diffusion_policy.policy.diffusion_unet_hybrid_image_policy import (
    DiffusionUnetHybridImagePolicy)
from diffusion_policy.model.diffusion.conditional_unet1d import ConditionalUnet1D
from diffusion_policy.model.diffusion.mask_generator import LowdimMaskGenerator
from diffusion_policy.model.common.normalizer import LinearNormalizer
from diffusion_policy.common.robomimic_config_util import get_robomimic_config
from diffusion_policy.common.pytorch_util import replace_submodules
from diffusion_policy.model.vision.crop_randomizer import CropRandomizer
from robomimic.algo import algo_factory
import robomimic.models.base_nets as rmbn
import robomimic.utils.obs_utils as ObsUtils


class ContactBenchTactileDiffusionPolicy(DiffusionUnetHybridImagePolicy):
    """Pinned hybrid-image DP with a 34D per-frame pressure feature."""

    def __init__(
            self, shape_meta, noise_scheduler, horizon, n_action_steps,
            n_obs_steps, num_inference_steps=None, obs_as_global_cond=True,
            crop_shape=(76, 76), diffusion_step_embed_dim=256,
            down_dims=(256, 512, 1024), kernel_size=5, n_groups=8,
            cond_predict_scale=True, obs_encoder_group_norm=False,
            eval_fixed_crop=False, tactile_pressure_scale_pa=10000.0,
            **kwargs):
        # Do not call the upstream policy constructor: it would create a UNet
        # before tactile feature size is known. Build the official encoder once
        # and the correctly-sized official ConditionalUnet1D once.
        BaseImagePolicy.__init__(self)
        action_dim = int(shape_meta["action"]["shape"][0])
        obs_meta = shape_meta["obs"]
        required = {"wrist_rgb", "agent_pos", "tactile", "tactile_valid"}
        if required - set(obs_meta):
            raise ValueError(f"tactile shape_meta misses {sorted(required-set(obs_meta))}")
        base_meta = {key: value for key, value in obs_meta.items()
                     if key not in ("tactile", "tactile_valid")}
        obs_config = {"low_dim": [], "rgb": [], "depth": [], "scan": []}
        obs_key_shapes = {}
        for key, attr in base_meta.items():
            obs_key_shapes[key] = list(attr["shape"])
            kind = attr.get("type", "low_dim")
            if kind not in ("rgb", "low_dim"):
                raise RuntimeError(f"Unsupported obs type: {kind}")
            obs_config[kind].append(key)

        config = get_robomimic_config(
            algo_name="bc_rnn", hdf5_type="image",
            task_name="square", dataset_type="ph")
        with config.unlocked():
            config.observation.modalities.obs = obs_config
            if crop_shape is None:
                for modality in config.observation.encoder.values():
                    if modality.obs_randomizer_class == "CropRandomizer":
                        modality["obs_randomizer_class"] = None
            else:
                ch, cw = crop_shape
                for modality in config.observation.encoder.values():
                    if modality.obs_randomizer_class == "CropRandomizer":
                        modality.obs_randomizer_kwargs.crop_height = ch
                        modality.obs_randomizer_kwargs.crop_width = cw
        ObsUtils.initialize_obs_utils_with_config(config)
        algorithm = algo_factory(
            algo_name=config.algo_name, config=config,
            obs_key_shapes=obs_key_shapes, ac_dim=action_dim, device="cpu")
        official_encoder = algorithm.nets["policy"].nets["encoder"].nets["obs"]
        if obs_encoder_group_norm:
            replace_submodules(
                official_encoder, lambda module: isinstance(module, nn.BatchNorm2d),
                lambda module: nn.GroupNorm(
                    module.num_features // 16, module.num_features))
        if eval_fixed_crop:
            replace_submodules(
                official_encoder, lambda module: isinstance(module, rmbn.CropRandomizer),
                lambda module: CropRandomizer(
                    input_shape=module.input_shape,
                    crop_height=module.crop_height,
                    crop_width=module.crop_width,
                    num_crops=module.num_crops, pos_enc=module.pos_enc))

        self.obs_encoder = TactileFusionObservationEncoder(
            official_encoder, tactile_pressure_scale_pa)
        self.obs_feature_dim = int(self.obs_encoder.output_shape()[0])
        if not obs_as_global_cond:
            raise ValueError("C3-A tactile policy requires global observation conditioning")
        self.model = ConditionalUnet1D(
            input_dim=action_dim, local_cond_dim=None,
            global_cond_dim=self.obs_feature_dim * int(n_obs_steps),
            diffusion_step_embed_dim=diffusion_step_embed_dim,
            down_dims=down_dims, kernel_size=kernel_size, n_groups=n_groups,
            cond_predict_scale=cond_predict_scale)
        self.noise_scheduler = noise_scheduler
        self.mask_generator = LowdimMaskGenerator(
            action_dim=action_dim, obs_dim=0,
            max_n_obs_steps=n_obs_steps, fix_obs_steps=True,
            action_visible=False)
        self.normalizer = LinearNormalizer()
        self.horizon = int(horizon)
        self.action_dim = action_dim
        self.n_action_steps = int(n_action_steps)
        self.n_obs_steps = int(n_obs_steps)
        self.obs_as_global_cond = True
        self.kwargs = kwargs
        self.num_inference_steps = (
            noise_scheduler.config.num_train_timesteps
            if num_inference_steps is None else int(num_inference_steps))
