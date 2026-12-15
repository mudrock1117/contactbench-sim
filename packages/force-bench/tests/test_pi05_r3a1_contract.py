"""R3-A1 state-contract and tokenizer fail-fast tests."""
from types import SimpleNamespace
import numpy as np
import pytest

from force_bench.pi05.progress_memory import (
    STATE_CONTRACT_LEGACY,
    STATE_CONTRACT_PROGRESS24,
    STATE_CONTRACT_CYCLE30, STATE_CONTRACT_QUALIFIED31,
)


def _protocol(contract, asset_id):
    result = {
        "task": "tighten_screw_with_allen_key_from_table",
        "asset_id": asset_id,
        "policy_hz": 24,
        "physics_hz": 60,
        "prediction_horizon": 32,
        "observation_horizon": 1,
        "action_representation":
            "fixed_chunk_anchor_relative_eef_xyz_rot6d_absolute_gripper_width_m",
        "sampling_protocol": "causal_v2_tolerant",
        "dataset_identity": "/datasets/d3",
        "split_manifest_identity": "/datasets/d3/split.json",
        "fit_split": "train",
        "seed35_read": False,
        "state_dim": (
            30 if contract == STATE_CONTRACT_CYCLE30
            else 24 if contract == STATE_CONTRACT_PROGRESS24 else 10),
        "state_contract": contract,
        "progress_memory_version": (
            "measured_path_memory_v1"
            if contract in (
                STATE_CONTRACT_PROGRESS24, STATE_CONTRACT_CYCLE30)
            else None),
        "progress_memory_hz": (
            60 if contract in (
                STATE_CONTRACT_PROGRESS24, STATE_CONTRACT_CYCLE30)
            else None),
    }
    if contract == STATE_CONTRACT_CYCLE30:
        result.update({
            "cycle_memory_version": "measured_cycle_memory_v1",
            "cycle_axis": [1.0, 0.0, 0.0],
            "cycle_axis_calibration":
                "train_measured_tcp_rotvec_uncentered_pca_v1",
            "cycle_axis_fit_split": "train",
            "cycle_axis_privileged_labels_used": False,
            "cycle_smoothing_window_s": 0.25,
            "cycle_direction_deadband_rad": 0.02,
            "cycle_minimum_reversal_rotation_rad": 0.20,
        })
    return result


def test_r3a1_protocol_mismatch_fails_without_shape_guessing():
    from force_bench.pi05.config import R3A1_PROGRESS24_ASSET_ID
    from force_bench.pi05.inference import _validate_protocol_metadata

    protocol = _protocol(
        STATE_CONTRACT_PROGRESS24, R3A1_PROGRESS24_ASSET_ID)
    _validate_protocol_metadata(
        protocol, asset_id=R3A1_PROGRESS24_ASSET_ID,
        expected_policy_hz=24,
        expected_task="tighten_screw_with_allen_key_from_table",
        expected_state_contract=STATE_CONTRACT_PROGRESS24)
    with pytest.raises(ValueError, match="mismatch"):
        _validate_protocol_metadata(
            protocol, asset_id=R3A1_PROGRESS24_ASSET_ID,
            expected_policy_hz=24,
            expected_task="tighten_screw_with_allen_key_from_table",
            expected_state_contract=STATE_CONTRACT_LEGACY)


def test_legacy_protocol_without_new_fields_remains_compatible():
    from force_bench.pi05.config import ALLEN_KEY_ASSET_ID
    from force_bench.pi05.inference import _validate_protocol_metadata

    protocol = _protocol(STATE_CONTRACT_LEGACY, ALLEN_KEY_ASSET_ID)
    protocol.pop("state_dim")
    protocol.pop("state_contract")
    _validate_protocol_metadata(
        protocol, asset_id=ALLEN_KEY_ASSET_ID,
        expected_policy_hz=24,
        expected_task="tighten_screw_with_allen_key_from_table",
        expected_state_contract=STATE_CONTRACT_LEGACY)


def test_contactbench_input_accepts_only_explicit_10_or_24_state():
    from force_bench.pi05.dataset import ContactBenchInputs
    from force_bench.pi05.official import activate_openpi
    activate_openpi()
    from openpi.models import model

    transform = ContactBenchInputs(model.ModelType.PI05)
    base = {
        "wrist_rgb": np.zeros((240, 320, 3), np.uint8),
        "prompt": "tighten the screw with the Allen key.",
    }
    assert transform({**base, "state": np.zeros(10, np.float32)})[
        "state"].shape == (10,)
    assert transform({**base, "state": np.zeros(24, np.float32)})[
        "state"].shape == (24,)
    assert transform({**base, "state": np.zeros(30, np.float32)})[
        "state"].shape == (30,)
    assert transform({**base, "state": np.zeros(31, np.float32)})[
        "state"].shape == (31,)
    with pytest.raises(ValueError, match=r"\[10\].*\[24\].*\[30\].*\[31\]"):
        transform({**base, "state": np.zeros(11, np.float32)})


def test_strict_token_guard_uses_actual_tokenizer_and_refuses_truncation():
    from force_bench.pi05.config import StrictPi05TokenizePrompt

    class Processor:
        def encode(self, text, add_bos):
            assert "State:" in text
            return list(range(len(text.split())))

    class Wrapped:
        tokenizer = SimpleNamespace(_tokenizer=Processor())
        discrete_state_input = True

        def __call__(self, data):
            return {**data, "called": True}

    typical = StrictPi05TokenizePrompt(Wrapped(), max_token_len=200)
    result = typical({
        "prompt": "tighten the screw with the Allen key.",
        "state": np.zeros(24, np.float32),
    })
    assert result["called"]

    too_short = StrictPi05TokenizePrompt(Wrapped(), max_token_len=5)
    with pytest.raises(ValueError, match="refusing truncation"):
        too_short({
            "prompt": "tighten the screw with the Allen key.",
            "state": np.ones(24, np.float32),
        })


def _resume_fixture(tmp_path, saved):
    from types import SimpleNamespace

    asset_id = saved["asset_id"]
    for step in (10000, 20000):
        asset_dir = (
            tmp_path / "checkpoints" / str(step) / "assets" / asset_id)
        asset_dir.mkdir(parents=True)
        if step == 20000:
            (asset_dir / "contactbench_training_config.json").write_text(
                __import__("json").dumps(saved), encoding="utf-8")
    return SimpleNamespace(
        resume=True,
        checkpoint_dir=tmp_path / "checkpoints",
        data=SimpleNamespace(asset_id=asset_id),
    )


def _r3a1_training_contract():
    return {
        "profile": "paper_lora",
        "task": "tighten_screw_with_allen_key_from_table",
        "asset_id": "contactbench_allen_key_r3a1_progress24_24hz",
        "policy_hz": 24,
        "physics_hz": 60,
        "prediction_horizon": 32,
        "observation_horizon": 1,
        "action_representation":
            "fixed_chunk_anchor_relative_eef_xyz_rot6d_absolute_gripper_width_m",
        "sampling_protocol": "causal_v2_tolerant",
        "dataset_identity": "tighten:/datasets/d3",
        "split_manifest_identity": "/datasets/d3/split.json",
        "paligemma_variant": "gemma_2b_lora",
        "action_expert_variant": "gemma_300m_lora",
        "batch_size": 4,
        "num_workers": 4,
        "ema_decay": None,
        "freeze_filter": "lora-filter",
        "state_dim": 24,
        "state_contract": STATE_CONTRACT_PROGRESS24,
        "progress_memory_version": "measured_path_memory_v1",
        "model_init": "warm_start",
        "warm_start_checkpoint": "/models/allen_key_paper_lora_40k/39999",
        "optimizer_restored": False,
        "normalizer_restored": False,
    }


def test_warm_started_experiment_resumes_without_repeating_warm_start(tmp_path):
    from force_bench.pi05.official_train import (
        _latest_checkpoint_asset_dir,
        _validate_resume_contract,
    )

    saved = _r3a1_training_contract()
    config = _resume_fixture(tmp_path, saved)
    requested = dict(saved)
    requested.update(
        model_init="pretrained_base",
        warm_start_checkpoint=None,
    )
    effective = _validate_resume_contract(config, requested)
    assert effective == saved
    assert effective["model_init"] == "warm_start"
    assert effective["warm_start_checkpoint"].endswith("/39999")
    assert requested["warm_start_checkpoint"] is None
    assert _latest_checkpoint_asset_dir(config) == (
        tmp_path / "checkpoints" / "20000" / "assets"
        / saved["asset_id"])


@pytest.mark.parametrize(
    ("field", "value"),
    (
        ("state_contract", STATE_CONTRACT_LEGACY),
        ("state_dim", 10),
        ("dataset_identity", "tighten:/datasets/other"),
        ("task", "retrieve_card_from_deck"),
        ("policy_hz", 12),
    ),
)
def test_resume_still_rejects_real_training_contract_changes(
        tmp_path, field, value):
    from force_bench.pi05.official_train import _validate_resume_contract

    saved = _r3a1_training_contract()
    config = _resume_fixture(tmp_path, saved)
    requested = dict(saved)
    requested.update(
        model_init="pretrained_base",
        warm_start_checkpoint=None,
    )
    requested[field] = value
    with pytest.raises(ValueError, match=field):
        _validate_resume_contract(config, requested)


def test_legacy_pretrained_base_resume_contract_is_unchanged(tmp_path):
    from force_bench.pi05.official_train import _validate_resume_contract

    saved = _r3a1_training_contract()
    saved.update(
        state_contract=STATE_CONTRACT_LEGACY,
        state_dim=10,
        progress_memory_version=None,
        model_init="pretrained_base",
        warm_start_checkpoint=None,
        asset_id="contactbench_allen_key_24hz",
    )
    config = _resume_fixture(tmp_path, saved)
    assert _validate_resume_contract(config, dict(saved)) == saved


def test_resume_and_warm_start_remain_mutually_exclusive(tmp_path):
    from force_bench.pi05.config import make_config

    with pytest.raises(ValueError, match="cannot use --resume"):
        make_config(
            "paper_lora",
            exp_name="invalid",
            model_root=tmp_path,
            task="tighten_screw_with_allen_key_from_table",
            state_contract=STATE_CONTRACT_PROGRESS24,
            resume=True,
            warm_start_checkpoint="/models/39999",
        )


def test_r3a2_protocol_and_server_contract_are_explicit():
    from force_bench.pi05.config import R3A2_CYCLE30_ASSET_ID
    from force_bench.pi05.inference import _validate_protocol_metadata

    protocol = _protocol(
        STATE_CONTRACT_CYCLE30, R3A2_CYCLE30_ASSET_ID)
    _validate_protocol_metadata(
        protocol,
        asset_id=R3A2_CYCLE30_ASSET_ID,
        expected_policy_hz=24,
        expected_task="tighten_screw_with_allen_key_from_table",
        expected_state_contract=STATE_CONTRACT_CYCLE30)
    wrong = dict(protocol)
    wrong["cycle_axis"] = [0.0, 0.0, 0.0]
    with pytest.raises(ValueError, match="cycle_axis"):
        _validate_protocol_metadata(
            wrong,
            asset_id=R3A2_CYCLE30_ASSET_ID,
            expected_policy_hz=24,
            expected_task="tighten_screw_with_allen_key_from_table",
            expected_state_contract=STATE_CONTRACT_CYCLE30)

    source = (
        Path(__file__).parents[1] / "src" / "force_bench" / "pi05"
        / "official_server.py").read_text(encoding="utf-8")
    assert '"state_dim": state_dim_for_contract(a.state_contract)' in source
    assert "cycle_axis mismatch between client and checkpoint asset" in source


def test_r3a2_config_uses_new_asset_and_can_warm_start_r3a1(
        tmp_path):
    from force_bench.pi05.config import (
        R3A2_CYCLE30_ASSET_ID,
        make_config,
    )

    asset = tmp_path / "assets" / R3A2_CYCLE30_ASSET_ID
    asset.mkdir(parents=True)
    protocol = _protocol(
        STATE_CONTRACT_CYCLE30, R3A2_CYCLE30_ASSET_ID)
    (asset / "contactbench_protocol.json").write_text(
        __import__("json").dumps(protocol), encoding="utf-8")
    warm = tmp_path / "checkpoints" / "r3a1" / "39999"
    config = make_config(
        "paper_lora",
        exp_name="r3a2",
        model_root=tmp_path,
        task="tighten_screw_with_allen_key_from_table",
        state_contract=STATE_CONTRACT_CYCLE30,
        warm_start_checkpoint=warm,
    )
    assert config.data.asset_id == R3A2_CYCLE30_ASSET_ID
    assert config.data.cycle_axis == (1.0, 0.0, 0.0)
    assert config.policy_metadata["state_dim"] == 30
    assert config.policy_metadata["state_contract"] == STATE_CONTRACT_CYCLE30
    assert config.policy_metadata["model_init"] == "warm_start"
    assert config.policy_metadata["warm_start_checkpoint"] == str(warm)
    # pi0.5 state is discrete prompt input; action/backbone parameter shapes
    # remain the already validated 32D model shapes.
    assert config.model.pi05
    assert config.model.action_dim == 32
    assert config.model.action_horizon == 32
