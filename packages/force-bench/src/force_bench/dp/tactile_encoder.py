"""Shared physical-pressure preprocessing and lightweight tactile encoder."""
from __future__ import annotations

import torch
from torch import nn


def preprocess_tactile_pressure(pressure_pa, valid, pressure_scale_pa=10000.0):
    """Validate Pa pressure and apply log1p(P/scale) exactly once."""
    if pressure_pa.shape[-3:] != (2, 16, 16):
        raise ValueError(f"tactile pressure must end in [2,16,16], got {pressure_pa.shape}")
    if valid.shape != pressure_pa.shape[:-2]:
        raise ValueError("tactile_valid must match pressure leading dimensions and pads")
    if not torch.isfinite(pressure_pa).all() or torch.any(pressure_pa < 0):
        raise ValueError("tactile pressure must be finite and nonnegative")
    if not torch.isfinite(valid).all() or not torch.all((valid == 0) | (valid == 1)):
        raise ValueError("tactile_valid must contain only 0 or 1")
    scale = float(pressure_scale_pa)
    if not scale > 0:
        raise ValueError("pressure_scale_pa must be positive")
    transformed = torch.log1p(pressure_pa / scale)
    return transformed * valid[..., :, None, None]


class SharedTactilePressureEncoder(nn.Module):
    """Encode left/right pressure with one shared CNN and explicit validity."""
    feature_dim = 34

    def __init__(self, pressure_scale_pa=10000.0):
        super().__init__()
        self.pressure_scale_pa = float(pressure_scale_pa)
        self.pad_encoder = nn.Sequential(
            nn.Conv2d(1, 16, kernel_size=3, stride=2, padding=1),
            nn.GroupNorm(4, 16),
            nn.SiLU(),
            nn.Conv2d(16, 32, kernel_size=3, stride=2, padding=1),
            nn.GroupNorm(8, 32),
            nn.SiLU(),
            nn.Flatten(),
            nn.Linear(512, 16),
        )

    def forward(self, pressure_pa, valid):
        pressure = preprocess_tactile_pressure(
            pressure_pa, valid, self.pressure_scale_pa)
        leading = pressure.shape[:-3]
        pads = pressure.reshape(-1, 1, 16, 16)
        features = self.pad_encoder(pads).reshape(*leading, 2, 16)
        valid_f = valid.to(dtype=features.dtype)
        features = features * valid_f[..., :, None]
        return torch.cat(
            (features[..., 0, :], features[..., 1, :], valid_f), dim=-1)


class TactileFusionObservationEncoder(nn.Module):
    """Fuse the untouched official RGB/state encoder with pressure features."""
    def __init__(self, official_encoder, pressure_scale_pa=10000.0):
        super().__init__()
        self.official_encoder = official_encoder
        self.tactile_encoder = SharedTactilePressureEncoder(pressure_scale_pa)

    def output_shape(self):
        return [int(self.official_encoder.output_shape()[0])
                + self.tactile_encoder.feature_dim]

    def forward(self, observations):
        missing = {"tactile", "tactile_valid"} - set(observations)
        if missing:
            raise KeyError(f"tactile policy observation misses {sorted(missing)}")
        base = {key: value for key, value in observations.items()
                if key not in ("tactile", "tactile_valid")}
        official = self.official_encoder(base)
        tactile = self.tactile_encoder(
            observations["tactile"], observations["tactile_valid"])
        if official.shape[:-1] != tactile.shape[:-1]:
            raise ValueError("official and tactile feature batches differ")
        return torch.cat((official, tactile), dim=-1)
