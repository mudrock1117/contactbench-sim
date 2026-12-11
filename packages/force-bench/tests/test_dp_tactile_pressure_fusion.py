from __future__ import annotations

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from force_bench.dp.official_contract import tactile_contract_from_contract
from force_bench.dp.tactile_encoder import (
    SharedTactilePressureEncoder, preprocess_tactile_pressure)


def test_pressure_log_transform_and_validity_semantics():
    pressure=torch.tensor([[[[0.0]*16]*16,[[10000.0]*16]*16]])
    valid=torch.tensor([[1.0,0.0]])
    transformed=preprocess_tactile_pressure(pressure,valid,10000.0)
    assert transformed.shape==(1,2,16,16)
    assert torch.count_nonzero(transformed[:,0])==0
    assert torch.count_nonzero(transformed[:,1])==0
    valid[:,1]=1
    transformed=preprocess_tactile_pressure(pressure,valid,10000.0)
    assert torch.allclose(
        transformed[:,1],torch.full_like(transformed[:,1],np.log(2.0)))


def test_shared_encoder_gates_invalid_pad_and_backpropagates():
    torch.manual_seed(0)
    encoder=SharedTactilePressureEncoder(10000.0)
    pressure=torch.full((3,2,16,16),40000.0,requires_grad=True)
    valid=torch.tensor([[1,0],[0,1],[1,1]],dtype=torch.float32)
    features=encoder(pressure,valid)
    assert features.shape==(3,34)
    assert torch.count_nonzero(features[0,16:32])==0
    assert torch.count_nonzero(features[1,:16])==0
    assert torch.equal(features[:,-2:],valid)
    features.sum().backward()
    grads=[p.grad for p in encoder.parameters()]
    assert all(g is not None and torch.isfinite(g).all() for g in grads)
    assert any(torch.count_nonzero(g) for g in grads)


def test_invalid_pad_values_do_not_change_model_condition():
    torch.manual_seed(1)
    encoder=SharedTactilePressureEncoder()
    valid=torch.tensor([[1.0,0.0]])
    first=torch.zeros(1,2,16,16)
    second=first.clone(); second[:,1]=1_000_000.0
    with torch.no_grad():
        assert torch.equal(encoder(first,valid),encoder(second,valid))


@pytest.mark.parametrize("bad", [float("nan"),float("inf"),-1.0])
def test_pressure_corruption_is_rejected(bad):
    pressure=torch.zeros(1,2,16,16); pressure[0,0,0,0]=bad
    with pytest.raises(ValueError):
        preprocess_tactile_pressure(pressure,torch.ones(1,2))


def test_tactile_checkpoint_contract_is_strict_and_legacy_is_disabled():
    assert tactile_contract_from_contract({})=={"enabled":False}
    contract=dict(
        tactile_enabled=True,policy_hz=12,tactile_shape=[2,16,16],
        tactile_dtype="float32",tactile_units="Pa",
        tactile_pad_order=["gel_left","gel_right"],tactile_valid_shape=[2],
        tactile_valid_semantics="valid zero differs from invalid zero",
        tactile_pressure_transform="log1p_pressure_pa_over_scale",
        tactile_pressure_scale_pa=10000.0,
        tactile_encoder_type="shared_dual_pad_cnn_gated_v1",
        tactile_feature_dim=34,tactile_sampling_hz=12,
        tactile_timestamp_semantics="post-physics")
    assert tactile_contract_from_contract(contract)["enabled"] is True
    with pytest.raises(ValueError):
        tactile_contract_from_contract({**contract,"tactile_pad_order":["right","left"]})
