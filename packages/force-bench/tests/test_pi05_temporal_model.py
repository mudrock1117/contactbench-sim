import numpy as np
import pytest

pytest.importorskip("jax")
import jax.numpy as jnp

from force_bench.pi05.temporal_model import (
    PrepareTemporalHistoryInput,
    inject_last_valid_token,
)
from force_bench.pi05.temporal_weight_loader import R4A1WarmStartWeightLoader


def test_history_does_not_replace_prompt_state_until_after_tokenization():
    transform = PrepareTemporalHistoryInput(32)
    data = {
        "state": np.arange(31, dtype=np.float32),
        "history": np.zeros((48, 7), np.float32),
        "tokenized_prompt": np.arange(8, dtype=np.int32),
        "tokenized_prompt_mask": np.ones(8, bool),
        "actions": np.zeros((32, 10), np.float32),
    }
    output = transform(data)
    assert output["state"].shape == (48, 7)
    assert output["actions"].shape == (32, 32)
    np.testing.assert_array_equal(output["tokenized_prompt"], np.arange(8))
    assert "history" not in output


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

