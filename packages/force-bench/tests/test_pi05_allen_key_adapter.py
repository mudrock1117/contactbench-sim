"""Static/CPU contracts for D3 audit and Allen Key official pi0.5 adapter."""
import json
from pathlib import Path
from types import SimpleNamespace
import re
import numpy as np
import pytest
from force_bench.robot.eef_action import encode_relative_eef,decode_relative_eef

def test_anchor_local_relative_action_roundtrip():
    anchor=np.eye(4); anchor[:3,3]=[.3,-.2,.5]
    theta=.4
    anchor[:3,:3]=[[np.cos(theta),-np.sin(theta),0],
                   [np.sin(theta),np.cos(theta),0],[0,0,1]]
    relative=np.eye(4); relative[:3,3]=[.01,.02,-.03]
    target=anchor@relative
    action=encode_relative_eef(anchor,target,.031)
    decoded,width=decode_relative_eef(anchor,action)
    np.testing.assert_allclose(decoded,target,atol=1e-6)
    assert width==pytest.approx(.031)
    # Translation is anchor-local, not target_world-anchor_world.
    assert not np.allclose(action[:3],target[:3,3]-anchor[:3,3])

def test_allen_key_task_contract_is_24hz_and_official_lora(tmp_path):
    from force_bench.pi05.official import activate_openpi
    activate_openpi()
    from force_bench.pi05.config import make_config,ALLEN_KEY_ASSET_ID
    cfg=make_config("smoke_lora",exp_name="ak",data_path="d",
        model_root=tmp_path,task="tighten_screw_with_allen_key_from_table",
        split_manifest="split.json")
    assert cfg.model.pi05 and cfg.model.action_dim==32
    assert cfg.model.action_horizon==32
    assert cfg.model.paligemma_variant=="gemma_2b_lora"
    assert cfg.model.action_expert_variant=="gemma_300m_lora"
    assert repr(cfg.freeze_filter)==repr(cfg.model.get_freeze_filter())
    assert cfg.data.asset_id==ALLEN_KEY_ASSET_ID
    assert cfg.policy_metadata["policy_hz"]==24
    assert cfg.policy_metadata["prompt"]=="tighten the screw with the Allen key."
    assert cfg.policy_metadata["action_representation"].startswith("fixed_chunk_anchor")

def test_missing_camera_masks_do_not_claim_valid_images():
    from force_bench.pi05.official import activate_openpi
    activate_openpi()
    from force_bench.pi05.dataset import ContactBenchInputs,ALLEN_KEY_PROMPT
    from openpi.models import model
    x=ContactBenchInputs(model.ModelType.PI05)({
      "wrist_rgb":np.zeros((240,320,3),np.uint8),
      "state":np.zeros(10,np.float32),
      "actions":np.zeros((32,10),np.float32),"prompt":ALLEN_KEY_PROMPT})
    assert x["image_mask"]["left_wrist_0_rgb"]
    assert not x["image_mask"]["base_0_rgb"]
    assert not x["image_mask"]["right_wrist_0_rgb"]

def test_no_openpi_delta_actions_in_contactbench_factory(tmp_path):
    from force_bench.pi05.official import activate_openpi
    activate_openpi()
    from force_bench.pi05.config import make_config
    cfg=make_config("smoke_lora",exp_name="ak",model_root=tmp_path,
       task="tighten_screw_with_allen_key_from_table")
    data=cfg.data.create(cfg.assets_dirs,cfg.model)
    assert "DeltaActions" not in [type(x).__name__ for x in data.data_transforms.inputs]

def test_d3_audit_source_seals_seed35_and_never_guesses_39d_offsets():
    source=(Path(__file__).parents[1]/"src"/"force_bench"/"data"/"audit_d3_dataset.py").read_text()
    assert "26 <= int(seed) <= 34" in source
    assert "seed35_read" in source
    assert "observation field mapping" in source
    assert 'observations"][18' not in source
    assert not re.search(r"""observations[\'\"]?\s*\[\s*(?:[:,]\s*)?(?:18|19|20)\b""", source)
    from force_bench.data.audit_d3_dataset import _named_initial
    missing=[]
    result=_named_initial(SimpleNamespace(metadata={"episode_id":"example"}),missing)
    assert result=={}
    assert missing and missing[0]["field"]=="tool/screw initial pose"

def test_card_defaults_remain_24hz():
    from force_bench.pi05.dataset import TASK_SPECS
    assert TASK_SPECS["retrieve_card_from_deck"]["policy_hz"]==24
    assert TASK_SPECS["tighten_screw_with_allen_key_from_table"]["policy_hz"]==24


def test_allen_key_legacy_12hz_assets_are_explicitly_isolated(tmp_path):
    from force_bench.pi05.official import activate_openpi
    activate_openpi()
    from force_bench.pi05.config import (
        ALLEN_KEY_ASSET_ID_12HZ, make_config)
    cfg=make_config("smoke_lora",exp_name="legacy",model_root=tmp_path,
        task="tighten_screw_with_allen_key_from_table",policy_hz=12)
    assert cfg.policy_metadata["policy_hz"]==12
    assert cfg.data.asset_id==ALLEN_KEY_ASSET_ID_12HZ


def test_24hz_normalization_protocol_metadata_serializes_strict_json(tmp_path):
    from force_bench.pi05.compute_norm_stats import write_protocol_metadata
    from force_bench.pi05.config import ALLEN_KEY_ASSET_ID

    output = tmp_path / ALLEN_KEY_ASSET_ID
    protocol = {
        "task": "tighten_screw_with_allen_key_from_table",
        "asset_id": ALLEN_KEY_ASSET_ID,
        "policy_hz": np.int64(24),
        "physics_hz": np.int64(60),
        "prediction_horizon": np.int64(32),
        "observation_horizon": np.int64(1),
        "dataset_identity": tmp_path / "train",
        "fit_split": "train",
        "seed35_read": False,
    }
    path = write_protocol_metadata(output, protocol)
    payload = json.loads(path.read_text(encoding="utf-8"))
    assert path == output / "contactbench_protocol.json"
    assert payload["asset_id"] == "contactbench_allen_key_24hz"
    assert payload["policy_hz"] == 24
    assert payload["dataset_identity"] == str(tmp_path / "train")
    assert payload["fit_split"] == "train"
    assert payload["seed35_read"] is False


def test_normalization_protocol_rejects_nonfinite_metadata(tmp_path):
    from force_bench.pi05.compute_norm_stats import write_protocol_metadata

    with pytest.raises(ValueError):
        write_protocol_metadata(
            tmp_path,
            {"policy_hz": 24, "invalid": np.float64(np.nan)},
        )


def test_24hz_normalization_protocol_contract_rejects_missing_metadata():
    from force_bench.pi05.config import ALLEN_KEY_ASSET_ID
    from force_bench.pi05.inference import _validate_protocol_metadata

    valid = {
        "task": "tighten_screw_with_allen_key_from_table",
        "asset_id": ALLEN_KEY_ASSET_ID,
        "policy_hz": 24,
        "physics_hz": 60,
        "prediction_horizon": 32,
        "observation_horizon": 1,
        "action_representation":
            "fixed_chunk_anchor_relative_eef_xyz_rot6d_absolute_gripper_width_m",
        "sampling_protocol": "causal_v2_tolerant",
        "dataset_identity": "/datasets/train",
        "split_manifest_identity": "/datasets/split.json",
        "fit_split": "train",
        "seed35_read": False,
    }
    _validate_protocol_metadata(
        valid,
        asset_id=ALLEN_KEY_ASSET_ID,
        expected_policy_hz=24,
        expected_task="tighten_screw_with_allen_key_from_table",
    )
    for missing in (
        "sampling_protocol",
        "action_representation",
        "fit_split",
        "seed35_read",
        "dataset_identity",
        "split_manifest_identity",
    ):
        incomplete = dict(valid)
        incomplete.pop(missing)
        with pytest.raises(ValueError, match=missing):
            _validate_protocol_metadata(
                incomplete,
                asset_id=ALLEN_KEY_ASSET_ID,
                expected_policy_hz=24,
                expected_task="tighten_screw_with_allen_key_from_table",
            )


def test_24hz_normalization_protocol_rejects_12hz_asset_identity():
    from force_bench.pi05.config import (
        ALLEN_KEY_ASSET_ID, ALLEN_KEY_ASSET_ID_12HZ
    )
    from force_bench.pi05.inference import _validate_protocol_metadata

    protocol = {
        "task": "tighten_screw_with_allen_key_from_table",
        "asset_id": ALLEN_KEY_ASSET_ID_12HZ,
        "policy_hz": 12,
        "physics_hz": 60,
        "prediction_horizon": 32,
        "observation_horizon": 1,
        "action_representation":
            "fixed_chunk_anchor_relative_eef_xyz_rot6d_absolute_gripper_width_m",
        "sampling_protocol": "causal_v2_tolerant",
        "dataset_identity": "/datasets/train",
        "split_manifest_identity": "/datasets/split.json",
        "fit_split": "train",
        "seed35_read": False,
    }
    with pytest.raises(ValueError, match="mismatch"):
        _validate_protocol_metadata(
            protocol,
            asset_id=ALLEN_KEY_ASSET_ID,
            expected_policy_hz=24,
            expected_task="tighten_screw_with_allen_key_from_table",
        )
