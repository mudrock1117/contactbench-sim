import json

import numpy as np
import pytest

pytest.importorskip("jax")
import flax.nnx as nnx
import jax
import jax.numpy as jnp

from openpi.models import model as openpi_model
from force_bench.pi05.temporal_model import (
    PrepareTemporalHistoryInput,
    TemporalObservation,
    TemporalPi05Config,
    install_temporal_data_loader_transport,
    inject_last_valid_token,
    temporal_parameter_paths,
)
from force_bench.pi05.temporal_weight_loader import R4A1WarmStartWeightLoader


def _transformed_sample():
    transform = PrepareTemporalHistoryInput(32)
    return transform({
        "state": np.arange(31, dtype=np.float32),
        "history": np.zeros((48, 7), np.float32),
        "tokenized_prompt": np.arange(8, dtype=np.int32),
        "tokenized_prompt_mask": np.ones(8, bool),
        "actions": np.zeros((32, 10), np.float32),
    })


def _batched_observation_dict(batch_size=4):
    return {
        "image": {
            name: np.zeros((batch_size, 16, 16, 3), np.float32)
            for name in openpi_model.IMAGE_KEYS
        },
        "image_mask": {
            name: np.ones((batch_size,), bool)
            for name in openpi_model.IMAGE_KEYS
        },
        "state": np.zeros((batch_size, 32), np.float32),
        "tokenized_prompt": np.ones((batch_size, 8), np.int32),
        "tokenized_prompt_mask": np.ones((batch_size, 8), bool),
        "temporal_history": np.zeros((batch_size, 48, 7), np.float32),
        "actions": np.zeros((batch_size, 32, 32), np.float32),
    }


def test_history_transport_preserves_a3_state_and_adds_separate_leaf():
    output = _transformed_sample()
    assert output["state"].shape == (32,)
    assert output["temporal_history"].shape == (48, 7)
    assert output["actions"].shape == (32, 32)
    np.testing.assert_array_equal(output["state"][:31], np.arange(31))
    np.testing.assert_array_equal(output["tokenized_prompt"], np.arange(8))
    assert "history" not in output


def test_temporal_observation_from_dict_keeps_state_2d_and_history_3d():
    batch = _batched_observation_dict()
    observation = TemporalObservation.from_dict(batch)
    assert observation.state.shape == (4, 32)
    assert observation.state.ndim == 2
    assert observation.temporal_history.shape == (4, 48, 7)
    assert observation.temporal_history.ndim == 3


def test_contactbench_loader_dispatch_reaches_previous_failure_path():
    install_temporal_data_loader_transport()
    from openpi.training import data_loader

    loader = data_loader.DataLoaderImpl.__new__(
        data_loader.DataLoaderImpl)
    loader._data_loader = [_batched_observation_dict()]
    observation, actions = next(iter(loader))
    assert isinstance(observation, TemporalObservation)
    assert observation.state.shape == (4, 32)
    assert observation.temporal_history.shape == (4, 48, 7)
    assert actions.shape == (4, 32, 32)


def test_non_temporal_openpi_observation_contract_is_unchanged():
    batch = _batched_observation_dict()
    batch.pop("temporal_history")
    observation = openpi_model.Observation.from_dict(batch)
    assert type(observation) is openpi_model.Observation
    assert observation.state.shape == (4, 32)


def test_temporal_model_inputs_spec_and_compute_loss_transport():
    config = TemporalPi05Config(
        pi05=True,
        action_dim=32,
        action_horizon=32,
        paligemma_variant="dummy",
        action_expert_variant="dummy",
    )
    observation_spec, action_spec = config.inputs_spec(batch_size=2)
    assert observation_spec.state.shape == (2, 32)
    assert observation_spec.temporal_history.shape == (2, 48, 7)
    model = config.create(jax.random.key(0))
    observation = jax.tree.map(
        lambda spec: jnp.ones(spec.shape, spec.dtype),
        observation_spec)
    actions = jnp.zeros(action_spec.shape, action_spec.dtype)
    loss = model.compute_loss(
        jax.random.key(1), observation, actions, train=False)
    assert loss.shape == (2, 32)
    assert np.isfinite(np.asarray(loss)).all()


def test_history_encoder_has_differentiable_input_path():
    config = TemporalPi05Config(
        pi05=True,
        action_dim=32,
        action_horizon=32,
        paligemma_variant="dummy",
        action_expert_variant="dummy",
    )
    model = config.create(jax.random.key(2))
    history = jnp.ones((1, 48, 7), jnp.float32)
    tangent = jnp.full_like(history, 0.01)
    _, derivative = jax.jvp(model.encode_history, (history,), (tangent,))
    assert np.isfinite(np.asarray(derivative)).all()
    assert np.any(np.asarray(derivative) != 0)


def test_injection_uses_each_samples_last_valid_token_without_sequence_change():
    tokens = jnp.zeros((2, 6, 3))
    mask = jnp.asarray([
        [True, True, False, False, False, False],
        [False, True, True, False, True, False],
    ])
    injection = jnp.asarray([[1, 2, 3], [4, 5, 6]], dtype=jnp.float32)
    result = np.asarray(inject_last_valid_token(tokens, mask, injection))
    np.testing.assert_array_equal(result[0, 1], [1, 2, 3])
    np.testing.assert_array_equal(result[1, 4], [4, 5, 6])
    assert np.count_nonzero(result[0, :1]) == 0
    assert np.count_nonzero(result[1, :4]) == 0
    assert result.shape == (2, 6, 3)


def test_zero_injection_is_exact_identity():
    rng = np.random.default_rng(0)
    tokens = jnp.asarray(rng.normal(size=(2, 9, 5)), dtype=jnp.float32)
    mask = jnp.asarray([[True] * 4 + [False] * 5, [False, True] * 4 + [True]])
    result = inject_last_valid_token(tokens, mask, jnp.zeros((2, 5)))
    np.testing.assert_array_equal(np.asarray(result), np.asarray(tokens))


def test_strict_a3_loader_allows_only_named_temporal_parameters(monkeypatch):
    reference = {
        "old": {"kernel": np.zeros((2, 2), np.float32)},
        "temporal_input_projection": {"kernel": np.ones((7, 192), np.float32)},
        "temporal_hidden_projection": {
            "kernel": np.ones((64, 192), np.float32),
            "bias": None,
        },
        "history_output_projection": {"kernel": np.zeros((64, 8), np.float32)},
    }
    monkeypatch.setattr(
        "force_bench.pi05.temporal_weight_loader._model.restore_params",
        lambda *args, **kwargs: {"old": {"kernel": np.ones((2, 2), np.float32)}})
    result = R4A1WarmStartWeightLoader("unused").load(reference)
    np.testing.assert_array_equal(result["old"]["kernel"], 1)
    np.testing.assert_array_equal(
        result["history_output_projection"]["kernel"], 0)


def test_strict_a3_loader_rejects_non_r4_missing_and_shape_mismatch(monkeypatch):
    reference = {
        "old": {"kernel": np.zeros((2, 2), np.float32),
                "bias": np.zeros((2,), np.float32)},
        "temporal_input_projection": {"kernel": np.ones((7, 192), np.float32)},
    }
    monkeypatch.setattr(
        "force_bench.pi05.temporal_weight_loader._model.restore_params",
        lambda *args, **kwargs: {"old": {"kernel": np.ones((2, 2), np.float32)}})
    with pytest.raises(ValueError, match="non-R4"):
        R4A1WarmStartWeightLoader("unused").load(reference)
    monkeypatch.setattr(
        "force_bench.pi05.temporal_weight_loader._model.restore_params",
        lambda *args, **kwargs: {
            "old": {"kernel": np.ones((3, 2), np.float32),
                    "bias": np.zeros((2,), np.float32)}})
    with pytest.raises(ValueError, match="shape mismatch"):
        R4A1WarmStartWeightLoader("unused").load(reference)


def test_strict_r4_loader_preserves_none_structural_slot(monkeypatch):
    reference = {
        "old": {"kernel": np.zeros((2, 2), np.float32)},
        "temporal_hidden_projection": {
            "kernel": np.zeros((64, 192), np.float32),
            "bias": None,
        },
    }
    loaded = {
        "old": {"kernel": np.ones((2, 2), np.float32)},
        "temporal_hidden_projection": {
            "kernel": np.ones((64, 192), np.float32),
            "bias": None,
        },
    }
    monkeypatch.setattr(
        "force_bench.pi05.temporal_weight_loader._model.restore_params",
        lambda *args, **kwargs: loaded)
    result = R4A1WarmStartWeightLoader("unused").load(reference)
    assert result["temporal_hidden_projection"]["bias"] is None
    np.testing.assert_array_equal(
        result["temporal_hidden_projection"]["kernel"], 1)


@pytest.mark.parametrize(
    ("reference_bias", "loaded_bias"),
    [
        (None, np.zeros((192,), np.float32)),
        (np.zeros((192,), np.float32), None),
    ],
)
def test_strict_r4_loader_rejects_none_numeric_structure_mismatch(
        monkeypatch, reference_bias, loaded_bias):
    reference = {
        "old": {"kernel": np.zeros((2, 2), np.float32)},
        "temporal_hidden_projection": {
            "kernel": np.zeros((64, 192), np.float32),
            "bias": reference_bias,
        },
    }
    loaded = {
        "old": {"kernel": np.ones((2, 2), np.float32)},
        "temporal_hidden_projection": {
            "kernel": np.ones((64, 192), np.float32),
            "bias": loaded_bias,
        },
    }
    monkeypatch.setattr(
        "force_bench.pi05.temporal_weight_loader._model.restore_params",
        lambda *args, **kwargs: loaded)
    with pytest.raises(ValueError, match="structure mismatch"):
        R4A1WarmStartWeightLoader("unused").load(reference)


def test_strict_r4_loader_numeric_leaf_same_shape_passes(monkeypatch):
    reference = {
        "old": {"kernel": np.zeros((2, 2), np.float32)},
        "temporal_input_projection": {
            "kernel": np.zeros((7, 192), np.float32),
        },
    }
    loaded = {
        "old": {"kernel": np.ones((2, 2), np.float32)},
        "temporal_input_projection": {
            "kernel": np.ones((7, 192), np.float32),
        },
    }
    monkeypatch.setattr(
        "force_bench.pi05.temporal_weight_loader._model.restore_params",
        lambda *args, **kwargs: loaded)
    result = R4A1WarmStartWeightLoader("unused").load(reference)
    np.testing.assert_array_equal(
        result["temporal_input_projection"]["kernel"], 1)


def _temporal_objective(model, history, *, reference):
    encoder = (
        model.encode_history_reference if reference
        else model.encode_history)
    hidden = encoder(history)
    projected = model.history_output_projection(hidden)
    # The hidden term exercises recurrent parameter gradients even though the
    # formal output projection is intentionally zero-initialized.
    return jnp.sum(hidden * hidden) + jnp.sum(projected)


def test_scan_encoder_matches_reference_forward_and_recurrent_backward():
    config = TemporalPi05Config(
        pi05=True,
        action_dim=32,
        action_horizon=32,
        paligemma_variant="dummy",
        action_expert_variant="dummy",
    )
    model = config.create(jax.random.key(11))
    history = jax.random.normal(jax.random.key(12), (3, 48, 7))
    reference = model.encode_history_reference(history)
    optimized = model.encode_history(history)
    np.testing.assert_allclose(
        np.asarray(optimized), np.asarray(reference),
        rtol=2e-5, atol=2e-6)

    reference_grad = jax.grad(
        lambda value: _temporal_objective(
            model, value, reference=True))(history)
    optimized_grad = jax.grad(
        lambda value: _temporal_objective(
            model, value, reference=False))(history)
    assert np.isfinite(np.asarray(reference_grad)).all()
    assert np.isfinite(np.asarray(optimized_grad)).all()
    np.testing.assert_allclose(
        np.asarray(optimized_grad), np.asarray(reference_grad),
        rtol=5e-5, atol=5e-6)


def _numeric_gradient_leaf(leaf, path):
    wrapper_type = type(leaf).__name__
    if isinstance(leaf, nnx.VariableState):
        leaf = leaf.value
    if leaf is None:
        raise AssertionError(
            f"{path}: gradient leaf is None after extracting {wrapper_type}")
    if not isinstance(leaf, (jax.Array, np.ndarray, np.generic, int, float)):
        raise AssertionError(
            f"{path}: unsupported gradient leaf "
            f"type={type(leaf)!r} wrapper_type={wrapper_type!r}")
    array = np.asarray(leaf)
    if array.dtype == np.dtype("O") or not np.issubdtype(
            array.dtype, np.number):
        raise AssertionError(
            f"{path}: non-numeric gradient leaf "
            f"type={type(leaf)!r}, dtype={array.dtype!r}")
    return array


def test_scan_preserves_temporal_parameter_tree_and_parameter_gradients():
    config = TemporalPi05Config(
        pi05=True,
        action_dim=32,
        action_horizon=32,
        paligemma_variant="dummy",
        action_expert_variant="dummy",
    )
    model = config.create(jax.random.key(21))
    history = jax.random.normal(jax.random.key(22), (2, 48, 7))
    graphdef, state = nnx.split(model)

    def objective(model_state, reference):
        instance = nnx.merge(graphdef, model_state)
        return _temporal_objective(
            instance, history, reference=reference)

    reference_grads = jax.grad(
        lambda value: objective(value, True))(state)
    optimized_grads = jax.grad(
        lambda value: objective(value, False))(state)
    reference_flat = reference_grads.to_pure_dict()
    optimized_flat = optimized_grads.to_pure_dict()
    paths = temporal_parameter_paths(state.to_pure_dict())
    expected_paths = {
        "temporal_input_projection/kernel",
        "temporal_input_projection/bias",
        "temporal_hidden_projection/kernel",
        "history_output_projection/kernel",
        "history_output_projection/bias",
    }
    assert set(paths) == expected_paths
    from flax import traverse_util
    state_flat = traverse_util.flatten_dict(
        state.to_pure_dict(), sep="/")
    reference_flat = traverse_util.flatten_dict(reference_flat, sep="/")
    optimized_flat = traverse_util.flatten_dict(optimized_flat, sep="/")
    structural_path = "temporal_hidden_projection/bias"
    assert structural_path in state_flat
    state_bias = state_flat[structural_path]
    if isinstance(state_bias, nnx.VariableState):
        state_bias = state_bias.value
    assert state_bias is None
    for gradients in (reference_flat, optimized_flat):
        assert structural_path in gradients
        bias_gradient = gradients[structural_path]
        if isinstance(bias_gradient, nnx.VariableState):
            bias_gradient = bias_gradient.value
        assert bias_gradient is None
    metrics = {}
    for path in paths:
        reference_leaf = reference_flat[path]
        optimized_leaf = optimized_flat[path]
        reference_numeric = _numeric_gradient_leaf(
            reference_leaf, f"reference:{path}")
        optimized_numeric = _numeric_gradient_leaf(
            optimized_leaf, f"optimized:{path}")
        assert reference_numeric.shape == optimized_numeric.shape
        assert np.isfinite(reference_numeric).all()
        assert np.isfinite(optimized_numeric).all()
        # Use float64 only for stable host-side error summaries; the original
        # numeric dtypes are retained and reported above.
        expected = reference_numeric.astype(np.float64, copy=False)
        actual = optimized_numeric.astype(np.float64, copy=False)
        difference = np.abs(actual - expected)
        max_abs_diff = float(difference.max())
        denominator = max(
            float(np.max(np.abs(expected))),
            np.finfo(np.float64).tiny)
        metrics[path] = {
            "reference_leaf_type": type(reference_leaf).__name__,
            "optimized_leaf_type": type(optimized_leaf).__name__,
            "reference_numeric_type": type(reference_numeric).__name__,
            "optimized_numeric_type": type(optimized_numeric).__name__,
            "reference_dtype": str(reference_numeric.dtype),
            "optimized_dtype": str(optimized_numeric.dtype),
            "shape": list(expected.shape),
            "reference_norm": float(np.linalg.norm(expected)),
            "optimized_norm": float(np.linalg.norm(actual)),
            "max_abs_diff": max_abs_diff,
            "mean_abs_diff": float(difference.mean()),
            "max_relative_diff": float(max_abs_diff / denominator),
            "allclose": bool(np.allclose(
                actual, expected, rtol=5e-5, atol=5e-6)),
        }
        np.testing.assert_allclose(
            actual, expected, rtol=5e-5, atol=5e-6)
    print(json.dumps(metrics, indent=2, allow_nan=False))


def test_scan_preserves_prefix_contract_and_full_loss(monkeypatch):
    config = TemporalPi05Config(
        pi05=True,
        action_dim=32,
        action_horizon=32,
        paligemma_variant="dummy",
        action_expert_variant="dummy",
    )
    model = config.create(jax.random.key(31))
    observation_spec, action_spec = config.inputs_spec(batch_size=1)
    observation = jax.tree.map(
        lambda spec: jnp.ones(spec.shape, spec.dtype),
        observation_spec)
    actions = jnp.zeros(action_spec.shape, action_spec.dtype)
    rng = jax.random.key(32)

    optimized_prefix = model.embed_prefix(observation)
    optimized_loss = model.compute_loss(
        rng, observation, actions, train=False)
    monkeypatch.setattr(
        type(model), "encode_history",
        type(model).encode_history_reference)
    reference_prefix = model.embed_prefix(observation)
    reference_loss = model.compute_loss(
        rng, observation, actions, train=False)

    assert optimized_prefix[0].shape == reference_prefix[0].shape
    np.testing.assert_array_equal(
        np.asarray(optimized_prefix[1]),
        np.asarray(reference_prefix[1]))
    np.testing.assert_array_equal(
        np.asarray(optimized_prefix[2]),
        np.asarray(reference_prefix[2]))
    np.testing.assert_allclose(
        np.asarray(optimized_prefix[0]),
        np.asarray(reference_prefix[0]),
        rtol=2e-5, atol=2e-6)
    np.testing.assert_allclose(
        np.asarray(optimized_loss), np.asarray(reference_loss),
        rtol=5e-5, atol=5e-6)
