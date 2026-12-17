"""ContactBench-only PI0.5 wrapper with a causal proprioceptive history token."""
from __future__ import annotations

import dataclasses
import einops
import flax.nnx as nnx
import jax
import jax.numpy as jnp
import numpy as np

from openpi import transforms
from openpi.models import gemma as _gemma
from openpi.models import model as _model
from openpi.models import pi0 as _pi0
from openpi.models import pi0_config

from .temporal_history import (
    TEMPORAL_ENCODER_VERSION, TEMPORAL_HISTORY_DIM,
    TEMPORAL_HISTORY_LENGTH,
)

TEMPORAL_HIDDEN_DIM = 64


@dataclasses.dataclass(frozen=True)
class PrepareTemporalHistoryInput(transforms.DataTransformFn):
    """Run after TokenizePrompt: history becomes model state, actions alone pad."""

    model_action_dim: int

    def __call__(self, data):
        history = np.asarray(data.pop("history"), dtype=np.float32)
        if history.shape[-2:] != (TEMPORAL_HISTORY_LENGTH, TEMPORAL_HISTORY_DIM):
            raise ValueError(f"history must end in [48,7], got {history.shape}")
        if not np.isfinite(history).all():
            raise ValueError("history must be finite")
        data["state"] = history
        if "actions" in data:
            data["actions"] = transforms.pad_to_dim(
                data["actions"], self.model_action_dim, axis=-1)
        return data


@dataclasses.dataclass(frozen=True)
class TemporalPi05Config(pi0_config.Pi0Config):
    temporal_history_length: int = TEMPORAL_HISTORY_LENGTH
    temporal_history_dim: int = TEMPORAL_HISTORY_DIM
    temporal_hidden_dim: int = TEMPORAL_HIDDEN_DIM

    def __post_init__(self):
        super().__post_init__()
        if not self.pi05:
            raise ValueError("temporal history wrapper requires pi05=True")
        if (self.temporal_history_length, self.temporal_history_dim) != (48, 7):
            raise ValueError("R4-A1 temporal history contract is fixed at [48,7]")

    def create(self, rng):
        return TemporalPi05(self, rngs=nnx.Rngs(rng))

    def inputs_spec(self, *, batch_size=1):
        observation, actions = super().inputs_spec(batch_size=batch_size)
        observation = dataclasses.replace(
            observation,
            state=jax.ShapeDtypeStruct(
                [batch_size, self.temporal_history_length, self.temporal_history_dim],
                jnp.float32),
        )
        return observation, actions


class TemporalPi05(_pi0.Pi0):
    """PI0.5 with a small causal GRU injected into an existing prefix token."""

    def __init__(self, config: TemporalPi05Config, rngs: nnx.Rngs):
        super().__init__(config, rngs)
        width = _gemma.get_config(config.paligemma_variant).width
        hidden = int(config.temporal_hidden_dim)
        self.temporal_input_projection = nnx.Linear(
            config.temporal_history_dim, 3 * hidden, rngs=rngs)
        self.temporal_hidden_projection = nnx.Linear(
            hidden, 3 * hidden, use_bias=False, rngs=rngs)
        self.history_output_projection = nnx.Linear(
            hidden, width, rngs=rngs,
            kernel_init=jax.nn.initializers.zeros,
            bias_init=jax.nn.initializers.zeros)
        self.temporal_hidden_dim = hidden

    def encode_history(self, history):
        if history.ndim != 3 or history.shape[-2:] != (48, 7):
            raise ValueError(f"normalized history must be [B,48,7], got {history.shape}")
        hidden = jnp.zeros(
            (history.shape[0], self.temporal_hidden_dim), dtype=history.dtype)
        for index in range(TEMPORAL_HISTORY_LENGTH):
            input_gates = self.temporal_input_projection(history[:, index])
            hidden_gates = self.temporal_hidden_projection(hidden)
            input_reset, input_update, input_candidate = jnp.split(input_gates, 3, axis=-1)
            hidden_reset, hidden_update, hidden_candidate = jnp.split(hidden_gates, 3, axis=-1)
            reset = jax.nn.sigmoid(input_reset + hidden_reset)
            update = jax.nn.sigmoid(input_update + hidden_update)
            candidate = jnp.tanh(input_candidate + reset * hidden_candidate)
            hidden = update * hidden + (1.0 - update) * candidate
        return hidden

    def embed_prefix(self, obs: _model.Observation):
        tokens, input_mask, ar_mask = super().embed_prefix(obs)
        injection = self.history_output_projection(self.encode_history(obs.state))
        tokens = inject_last_valid_token(tokens, input_mask, injection)
        return tokens, input_mask, ar_mask


def inject_last_valid_token(tokens, input_mask, injection):
    """Add one embedding to the last true mask position of each sample."""
    if tokens.ndim != 3 or input_mask.shape != tokens.shape[:2]:
        raise ValueError("tokens/mask must be [B,S,E] and [B,S]")
    if injection.shape != (tokens.shape[0], tokens.shape[2]):
        raise ValueError("history injection must be [B,E]")
    positions = jnp.arange(tokens.shape[1])[None, :]
    last_valid = jnp.max(jnp.where(input_mask, positions, -1), axis=1)
    selector = positions == last_valid[:, None]
    return tokens + selector[..., None].astype(tokens.dtype) * injection[:, None, :]


def temporal_parameter_paths(params):
    """Canonical new-parameter predicate shared by loader/tests."""
    from flax import traverse_util
    flat = traverse_util.flatten_dict(params, sep="/")
    prefixes = (
        "temporal_input_projection/",
        "temporal_hidden_projection/",
        "history_output_projection/",
    )
    return tuple(sorted(key for key in flat if key.startswith(prefixes)))

