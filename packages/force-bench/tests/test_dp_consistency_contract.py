"""Regression coverage for DP local/server observation protocol diagnostics."""

from __future__ import annotations

import json
import numpy as np
import pytest
import torch

from force_bench.dp import diagnose_official_consistency as diagnostic
from force_bench.dp.official_contract import (
    ABSOLUTE_OBSERVATION_REPRESENTATION,
    RELATIVE_ACTION_REPRESENTATION,
    RELATIVE_OBSERVATION_REPRESENTATION,
)


class _Config(dict):
    def __getattr__(self, name):
        try:
            return self[name]
        except KeyError as error:
            raise AttributeError(name) from error


class _Policy:
    def to(self, _device):
        return self

    def eval(self):
        return self


class _Workspace:
    def __init__(self, observation_representation):
        contract = {
            "action_representation": RELATIVE_ACTION_REPRESENTATION,
            "observation_representation": observation_representation,
            "train_episode_id": "seed26",
        }
        self.cfg = _Config(
            contactbench_contract=contract,
            task=_Config(dataset={"_target_": "unused"}),
            task_name="tighten_screw_with_allen_key_from_table",
        )
        self.model = _Policy()
        self.ema_model = None

    def load_checkpoint(self, **_kwargs):
        return {"checkpoint": "synthetic"}


class _Dataset:
    dataset_identity = "validation:seed34"

    def __getitem__(self, index):
        assert index == 0
        return {
            "obs": {
                "wrist_rgb": torch.zeros((2, 3, 240, 320)),
                "agent_pos": torch.zeros((2, 10)),
            }
        }


class _Client:
    last_predict_kwargs = None

    def __init__(self, _host, _port):
        pass

    def predict(self, _agent, _images, **kwargs):
        type(self).last_predict_kwargs = kwargs
        return {
            "actions": np.zeros((8, 10), np.float32),
            "action_pred": np.zeros((16, 10), np.float32),
            "model_sha256": np.frombuffer(b"model", dtype=np.uint8),
            "normalizer_keys": np.frombuffer(
                json.dumps(["action", "agent_pos"]).encode(), dtype=np.uint8
            ),
        }

    def close(self):
        pass


@pytest.mark.parametrize(
    "observation_representation",
    (
        RELATIVE_OBSERVATION_REPRESENTATION,
        ABSOLUTE_OBSERVATION_REPRESENTATION,
    ),
)
def test_consistency_diagnostic_resolves_observation_contract(
    monkeypatch, capsys, observation_representation
):
    workspace = _Workspace(observation_representation)
    monkeypatch.setattr(
        diagnostic, "workspace_from_yaml", lambda _path: workspace
    )
    monkeypatch.setattr(
        diagnostic,
        "validate_checkpoint_contract",
        lambda *_args, **_kwargs: {
            "inference_model": "model",
            "legacy_contract": False,
        },
    )
    monkeypatch.setattr(
        diagnostic,
        "instantiate_evaluation_dataset",
        lambda *_args, **_kwargs: _Dataset(),
    )
    monkeypatch.setattr(diagnostic, "InferenceClient", _Client)
    monkeypatch.setattr(
        diagnostic,
        "predict_with_seed",
        lambda *_args, **_kwargs: {
            "action": torch.zeros((1, 8, 10)),
            "action_pred": torch.zeros((1, 16, 10)),
        },
    )
    monkeypatch.setattr(
        diagnostic,
        "action_error",
        lambda *_args, **_kwargs: {"summary": {"max_abs": 0.0}},
    )
    monkeypatch.setattr(
        diagnostic,
        "model_state_fingerprint",
        lambda _policy: {"sha256": "model"},
    )
    monkeypatch.setattr(
        diagnostic,
        "tensor_summary",
        lambda value: {"shape": list(np.asarray(value).shape)},
    )

    assert diagnostic.main([
        "--config", "config.yaml",
        "--checkpoint", "checkpoint.ckpt",
        "--device", "cpu",
    ]) == 0

    report = json.loads(capsys.readouterr().out)
    assert report["observation_representation"] == observation_representation
    assert (
        _Client.last_predict_kwargs["observation_representation"]
        == observation_representation
    )
    assert report["action_representation"] == RELATIVE_ACTION_REPRESENTATION
