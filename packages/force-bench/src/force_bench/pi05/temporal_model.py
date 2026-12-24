"""ContactBench-only PI0.5 wrapper with a causal proprioceptive history token."""
from __future__ import annotations

import dataclasses
import time

import einops
from flax import struct
import flax.nnx as nnx
import jax
import jax.numpy as jnp
import numpy as np

from openpi import transforms
from openpi.models import gemma as _gemma
from openpi.models import model as _model
from openpi.models import pi0 as _pi0
from openpi.models import pi0_config
from openpi.policies import policy as _policy
from openpi.shared import array_typing as at

from .temporal_history import (
    TEMPORAL_ENCODER_VERSION, TEMPORAL_HISTORY_DIM,
    TEMPORAL_HISTORY_LENGTH,
)

TEMPORAL_HIDDEN_DIM = 64


@struct.dataclass
class TemporalObservation(_model.Observation):
    """ContactBench R4 observation with history carried outside OpenPI state."""

    temporal_history: at.Float[at.Array, "*b t d"] | None = None

    @classmethod
    def from_dict(cls, data):
        if "temporal_history" not in data:
            raise ValueError("R4-A1 observation requires temporal_history")
        base = _model.Observation.from_dict(data)
        history = data["temporal_history"]
        if history.ndim < 2 or history.shape[-2:] != (
                TEMPORAL_HISTORY_LENGTH, TEMPORAL_HISTORY_DIM):
            raise ValueError(
                f"temporal_history must end in [48,7], got {history.shape}")
        return cls(
            images=base.images,
            image_masks=base.image_masks,
            state=base.state,
            tokenized_prompt=base.tokenized_prompt,
            tokenized_prompt_mask=base.tokenized_prompt_mask,
            token_ar_mask=base.token_ar_mask,
            token_loss_mask=base.token_loss_mask,
            temporal_history=history,
        )


def preprocess_temporal_observation(rng, observation, *, train=False):
    """Run upstream image preprocessing without dropping R4 history."""
    if not isinstance(observation, TemporalObservation):
        raise TypeError("R4-A1 model requires TemporalObservation")
    base = _model.preprocess_observation(rng, observation, train=train)
    return TemporalObservation(
        images=base.images,
        image_masks=base.image_masks,
        state=base.state,
        tokenized_prompt=base.tokenized_prompt,
        tokenized_prompt_mask=base.tokenized_prompt_mask,
        token_ar_mask=base.token_ar_mask,
        token_loss_mask=base.token_loss_mask,
        temporal_history=observation.temporal_history,
    )


@dataclasses.dataclass(frozen=True)
class PrepareTemporalHistoryInput(transforms.DataTransformFn):
    """Keep A3 state 2-D and expose normalized history as a separate leaf."""

    model_action_dim: int

    def __call__(self, data):
        history = np.asarray(data.pop("history"), dtype=np.float32)
        if history.shape[-2:] != (TEMPORAL_HISTORY_LENGTH, TEMPORAL_HISTORY_DIM):
            raise ValueError(f"history must end in [48,7], got {history.shape}")
        if not np.isfinite(history).all():
            raise ValueError("history must be finite")
        state = np.asarray(data["state"], dtype=np.float32)
        if state.ndim != 1:
            raise ValueError(f"state must remain one-dimensional before batching, got {state.shape}")
        data["state"] = transforms.pad_to_dim(
            state, self.model_action_dim, axis=-1)
        data["temporal_history"] = history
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
        temporal_observation = TemporalObservation(
            images=observation.images,
            image_masks=observation.image_masks,
            state=observation.state,
            tokenized_prompt=observation.tokenized_prompt,
            tokenized_prompt_mask=observation.tokenized_prompt_mask,
            token_ar_mask=observation.token_ar_mask,
            token_loss_mask=observation.token_loss_mask,
            temporal_history=jax.ShapeDtypeStruct(
                [batch_size, self.temporal_history_length,
                 self.temporal_history_dim], jnp.float32),
        )
        return temporal_observation, actions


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

    def _validate_history(self, history):
        if history.ndim != 3 or history.shape[-2:] != (48, 7):
            raise ValueError(
                f"normalized history must be [B,48,7], got {history.shape}")

    def _history_step(self, hidden, input_gates):
        hidden_gates = self.temporal_hidden_projection(hidden)
        input_reset, input_update, input_candidate = jnp.split(
            input_gates, 3, axis=-1)
        hidden_reset, hidden_update, hidden_candidate = jnp.split(
            hidden_gates, 3, axis=-1)
        reset = jax.nn.sigmoid(input_reset + hidden_reset)
        update = jax.nn.sigmoid(input_update + hidden_update)
        candidate = jnp.tanh(
            input_candidate + reset * hidden_candidate)
        next_hidden = update * hidden + (1.0 - update) * candidate
        return next_hidden, None

    def encode_history_reference(self, history):
        """Reference R4-A1 recurrence retained only for equivalence tests."""
        self._validate_history(history)
        hidden = jnp.zeros(
            (history.shape[0], self.temporal_hidden_dim), dtype=history.dtype)
        for index in range(TEMPORAL_HISTORY_LENGTH):
            input_gates = self.temporal_input_projection(history[:, index])
            hidden, _ = self._history_step(hidden, input_gates)
        return hidden

    def encode_history(self, history):
        """Vectorize input projection and scan the unchanged GRU recurrence."""
        self._validate_history(history)
        hidden = jnp.zeros(
            (history.shape[0], self.temporal_hidden_dim), dtype=history.dtype)
        # The input projection is independent of recurrent state. Computing it
        # once avoids 48 separately traced projection calls while preserving
        # the original parameter tree and gate equations.
        input_gates = self.temporal_input_projection(history)
        time_major_gates = jnp.swapaxes(input_gates, 0, 1)
        hidden, _ = jax.lax.scan(
            self._history_step, hidden, time_major_gates)
        return hidden

    def embed_prefix(self, obs: TemporalObservation):
        tokens, input_mask, ar_mask = super().embed_prefix(obs)
        if obs.temporal_history is None:
            raise ValueError("R4-A1 temporal_history is missing")
        injection = self.history_output_projection(
            self.encode_history(obs.temporal_history))
        tokens = inject_last_valid_token(tokens, input_mask, injection)
        return tokens, input_mask, ar_mask

    def compute_loss(self, rng, observation, actions, *, train=False):
        preprocess_rng, noise_rng, time_rng = jax.random.split(rng, 3)
        observation = preprocess_temporal_observation(
            preprocess_rng, observation, train=train)

        batch_shape = actions.shape[:-2]
        noise = jax.random.normal(noise_rng, actions.shape)
        time_value = (
            jax.random.beta(time_rng, 1.5, 1, batch_shape) * 0.999 + 0.001)
        time_expanded = time_value[..., None, None]
        x_t = time_expanded * noise + (1 - time_expanded) * actions
        u_t = noise - actions

        prefix_tokens, prefix_mask, prefix_ar_mask = self.embed_prefix(
            observation)
        suffix_tokens, suffix_mask, suffix_ar_mask, adarms_cond = (
            self.embed_suffix(observation, x_t, time_value))
        input_mask = jnp.concatenate([prefix_mask, suffix_mask], axis=1)
        ar_mask = jnp.concatenate(
            [prefix_ar_mask, suffix_ar_mask], axis=0)
        attn_mask = _pi0.make_attn_mask(input_mask, ar_mask)
        positions = jnp.cumsum(input_mask, axis=1) - 1
        (_, suffix_out), _ = self.PaliGemma.llm(
            [prefix_tokens, suffix_tokens],
            mask=attn_mask,
            positions=positions,
            adarms_cond=[None, adarms_cond],
        )
        v_t = self.action_out_proj(
            suffix_out[:, -self.action_horizon:])
        return jnp.mean(jnp.square(v_t - u_t), axis=-1)

    def sample_actions(
            self, rng, observation, *, num_steps=10, noise=None):
        observation = preprocess_temporal_observation(
            None, observation, train=False)
        dt = -1.0 / num_steps
        batch_size = observation.state.shape[0]
        if noise is None:
            noise = jax.random.normal(
                rng, (batch_size, self.action_horizon, self.action_dim))

        prefix_tokens, prefix_mask, prefix_ar_mask = self.embed_prefix(
            observation)
        prefix_attn_mask = _pi0.make_attn_mask(
            prefix_mask, prefix_ar_mask)
        positions = jnp.cumsum(prefix_mask, axis=1) - 1
        _, kv_cache = self.PaliGemma.llm(
            [prefix_tokens, None],
            mask=prefix_attn_mask,
            positions=positions,
        )

        def step(carry):
            x_t, time_value = carry
            suffix_tokens, suffix_mask, suffix_ar_mask, adarms_cond = (
                self.embed_suffix(
                    observation, x_t,
                    jnp.broadcast_to(time_value, batch_size)))
            suffix_attn_mask = _pi0.make_attn_mask(
                suffix_mask, suffix_ar_mask)
            prefix_to_suffix_mask = einops.repeat(
                prefix_mask, "b p -> b s p", s=suffix_tokens.shape[1])
            full_attn_mask = jnp.concatenate(
                [prefix_to_suffix_mask, suffix_attn_mask], axis=-1)
            suffix_positions = (
                jnp.sum(prefix_mask, axis=-1)[:, None]
                + jnp.cumsum(suffix_mask, axis=-1) - 1)
            (_, suffix_out), _ = self.PaliGemma.llm(
                [None, suffix_tokens],
                mask=full_attn_mask,
                positions=suffix_positions,
                kv_cache=kv_cache,
                adarms_cond=[None, adarms_cond],
            )
            v_t = self.action_out_proj(
                suffix_out[:, -self.action_horizon:])
            return x_t + dt * v_t, time_value + dt

        def cond(carry):
            _, time_value = carry
            return time_value >= -dt / 2

        x_0, _ = jax.lax.while_loop(cond, step, (noise, 1.0))
        return x_0


class TemporalPolicy(_policy.Policy):
    """OpenPI Policy transport that constructs TemporalObservation."""

    @classmethod
    def from_policy(cls, policy):
        if getattr(policy, "_is_pytorch_model", False):
            raise ValueError("R4-A1 temporal policy supports the official JAX model only")
        result = cls.__new__(cls)
        result.__dict__.update(policy.__dict__)
        return result

    def infer(self, obs: dict, *, noise: np.ndarray | None = None) -> dict:
        inputs = jax.tree.map(lambda x: x, obs)
        inputs = self._input_transform(inputs)
        inputs = jax.tree.map(
            lambda x: jnp.asarray(x)[np.newaxis, ...], inputs)
        self._rng, sample_rng = jax.random.split(self._rng)
        sample_kwargs = dict(self._sample_kwargs)
        if noise is not None:
            noise = jnp.asarray(noise)
            if noise.ndim == 2:
                noise = noise[None, ...]
            sample_kwargs["noise"] = noise
        observation = TemporalObservation.from_dict(inputs)
        started = time.monotonic()
        outputs = {
            "state": inputs["state"],
            "actions": self._sample_actions(
                sample_rng, observation, **sample_kwargs),
        }
        elapsed = time.monotonic() - started
        outputs = jax.tree.map(lambda x: np.asarray(x[0, ...]), outputs)
        outputs = self._output_transform(outputs)
        outputs["policy_timing"] = {"infer_ms": elapsed * 1000}
        return outputs


def install_temporal_data_loader_transport():
    """Install a ContactBench-only dispatch without modifying pinned OpenPI."""
    from openpi.training import data_loader

    current = data_loader.DataLoaderImpl
    if getattr(current, "_contactbench_temporal_dispatch", False):
        return

    class ContactBenchDataLoaderImpl(current):
        _contactbench_temporal_dispatch = True

        def __iter__(self):
            for batch in self._data_loader:
                observation_cls = (
                    TemporalObservation
                    if "temporal_history" in batch else _model.Observation)
                yield observation_cls.from_dict(batch), batch["actions"]

    data_loader.DataLoaderImpl = ContactBenchDataLoaderImpl


def inject_last_valid_token(tokens, input_mask, injection):
    """Add one embedding to the last true mask position of each sample."""
    if tokens.ndim != 3 or input_mask.shape != tokens.shape[:2]:
        raise ValueError("tokens/mask must be [B,S,E] and [B,S]")
    if injection.shape != (tokens.shape[0], tokens.shape[2]):
        raise ValueError("history injection must be [B,E]")
    positions = jnp.arange(tokens.shape[1])[None, :]
    last_valid = jnp.max(
        jnp.where(input_mask, positions, -1), axis=1)
    selector = positions == last_valid[:, None]
    return (
        tokens
        + selector[..., None].astype(tokens.dtype)
        * injection[:, None, :]
    )


def temporal_parameter_paths(params):
    """Return only numeric trainable leaves in the temporal namespaces."""
    from flax import traverse_util
    flat = traverse_util.flatten_dict(params, sep="/")
    prefixes = (
        "temporal_input_projection/",
        "temporal_hidden_projection/",
        "history_output_projection/",
    )

    def is_numeric_parameter(value):
        if isinstance(value, nnx.VariableState):
            value = value.value
        return (
            value is not None
            and hasattr(value, "shape")
            and hasattr(value, "dtype")
        )

    return tuple(sorted(
        key for key, value in flat.items()
        if key.startswith(prefixes) and is_numeric_parameter(value)))
