"""CPU/static contracts for the locked official OpenPI pi0.5 adapter."""
import numpy as np
import pytest


def _upstream_available():
    from force_bench.pi05.official import repository_root
    return (repository_root() / "third_party" / "openpi").is_dir()


def test_pi05_lock_is_exact():
    import yaml
    from force_bench.pi05 import OPENPI_COMMIT
    from force_bench.pi05.official import repository_root
    lock = yaml.safe_load((repository_root() / "upstreams.lock.yaml").read_text())
    assert lock["upstreams"]["openpi"]["commit"] == OPENPI_COMMIT


@pytest.mark.skipif(not _upstream_available(), reason="locked OpenPI checkout required")
def test_pi05_wrist_input_masks_and_official_padding():
    from force_bench.pi05.dataset import (
        ContactBenchInputs, ContactBenchOutputs, PROMPT)
    from force_bench.pi05.official import activate_openpi
    activate_openpi()
    from openpi.models import model
    from openpi.transforms import PadStatesAndActions

    raw = {
        "wrist_rgb": np.zeros((240, 320, 3), np.uint8),
        "state": np.array([0, 0, 0, 1, 0, 0, 0, 1, 0, 0.04], np.float32),
        "actions": np.zeros((32, 10), np.float32),
        "prompt": PROMPT,
    }
    value = ContactBenchInputs(model.ModelType.PI05)(raw)
    assert value["image"]["left_wrist_0_rgb"].shape == (240, 320, 3)
    assert value["image_mask"] == {
        "base_0_rgb": np.False_,
        "left_wrist_0_rgb": np.True_,
        "right_wrist_0_rgb": np.False_,
    }
    padded = PadStatesAndActions(32)(value)
    assert padded["state"].shape == (32,)
    assert padded["actions"].shape == (32, 32)
    output = ContactBenchOutputs()({"actions": padded["actions"]})
    assert output["actions"].shape == (32, 10)


def test_pi05_24hz_schedule_and_fixed_anchor_contract():
    from force_bench.data.timebase import PolicyFrameScheduler, PolicyTimeConfig
    from force_bench.robot.eef_action import encode_relative_eef
    schedule = PolicyFrameScheduler(PolicyTimeConfig(60, 24, 1, 32))
    assert [schedule.pop() for _ in range(4)] == [2, 3, 2, 3]
    anchor = np.eye(4)
    target_a = np.eye(4); target_a[0, 3] = 0.01
    target_b = np.eye(4); target_b[0, 3] = 0.02
    a = encode_relative_eef(anchor, target_a, 0.03)
    b = encode_relative_eef(anchor, target_b, 0.03)
    assert a.shape == b.shape == (10,)
    assert a[0] == pytest.approx(0.01)
    assert b[0] == pytest.approx(0.02)


@pytest.mark.skipif(not _upstream_available(), reason="locked OpenPI checkout required")
def test_pi05_config_uses_official_32d_pi05_without_delta_transform(tmp_path):
    from force_bench.pi05.config import make_config
    cfg = make_config(
        "smoke", exp_name="test", data_path="dataset", model_root=tmp_path)
    assert cfg.model.pi05 is True
    assert cfg.model.action_dim == 32
    assert cfg.model.action_horizon == 32
    data = cfg.data.create(cfg.assets_dirs, cfg.model)
    names = [type(value).__name__ for value in data.data_transforms.inputs]
    assert names == ["ContactBenchInputs"]
    assert "DeltaActions" not in names
    assert cfg.batch_size == 1 and cfg.num_train_steps == 10


@pytest.mark.skipif(not _upstream_available(), reason="locked OpenPI checkout required")
def test_pi05_smoke_memory_profiles_preserve_official_contract(tmp_path):
    from force_bench.pi05.config import make_config

    smoke = make_config("smoke", exp_name="full", model_root=tmp_path)
    no_ema = make_config("smoke_no_ema", exp_name="no_ema", model_root=tmp_path)
    lora = make_config("smoke_lora", exp_name="lora", model_root=tmp_path)
    paper = make_config("paper", exp_name="paper", model_root=tmp_path)

    assert smoke.ema_decay == paper.ema_decay == 0.999
    assert no_ema.ema_decay is None
    assert lora.ema_decay is None
    for cfg in (smoke, no_ema, lora):
        assert cfg.batch_size == 1
        assert cfg.num_train_steps == 10
        assert cfg.model.pi05 is True
        assert cfg.model.action_dim == 32
        assert cfg.model.action_horizon == 32
        assert cfg.weight_loader.params_path.endswith("pi05_base/params")
    assert no_ema.model.paligemma_variant == "gemma_2b"
    assert no_ema.model.action_expert_variant == "gemma_300m"
    assert lora.model.paligemma_variant == "gemma_2b_lora"
    assert lora.model.action_expert_variant == "gemma_300m_lora"
    assert repr(lora.freeze_filter) == repr(lora.model.get_freeze_filter())
    assert repr(no_ema.freeze_filter) == repr(no_ema.model.get_freeze_filter())


@pytest.mark.skipif(not _upstream_available(), reason="locked OpenPI checkout required")
def test_pi05_normalization_validation_requires_exact_10d(tmp_path):
    from force_bench.pi05.config import ASSET_ID
    from force_bench.pi05.inference import _validate_stats
    from force_bench.pi05.official import activate_openpi
    activate_openpi()
    from openpi.shared import normalize
    good = normalize.NormStats(
        mean=np.zeros(10), std=np.ones(10),
        q01=np.zeros(10), q99=np.ones(10))
    normalize.save(tmp_path / "assets" / ASSET_ID, {
        "state": good, "actions": good})
    loaded = _validate_stats(tmp_path)
    assert set(loaded) == {"state", "actions"}

    bad = normalize.NormStats(
        mean=np.zeros(9), std=np.ones(9),
        q01=np.zeros(9), q99=np.ones(9))
    normalize.save(tmp_path / "assets" / ASSET_ID, {
        "state": good, "actions": bad})
    with pytest.raises(ValueError, match="invalid actions"):
        _validate_stats(tmp_path)


@pytest.mark.skipif(not _upstream_available(), reason="locked OpenPI checkout required")
def test_pi05_offline_and_online_share_policy_loader():
    from force_bench.pi05.inference import load_policy
    from force_bench.pi05 import official_predict, official_server
    assert official_predict.load_policy is load_policy
    assert official_server.load_policy is load_policy



@pytest.mark.skipif(not _upstream_available(), reason="locked OpenPI checkout required")
def test_pi05_paper_lora_profile_and_overrides(tmp_path):
    from force_bench.pi05.config import make_config

    cfg = make_config(
        "paper_lora", exp_name="formal", model_root=tmp_path,
        task="tighten_screw_with_allen_key_from_table",
        data_path=tmp_path / "dataset",
        split_manifest=tmp_path / "split.json",
    )
    assert cfg.model.pi05 is True
    assert cfg.model.paligemma_variant == "gemma_2b_lora"
    assert cfg.model.action_expert_variant == "gemma_300m_lora"
    assert repr(cfg.freeze_filter) == repr(cfg.model.get_freeze_filter())
    assert cfg.batch_size == 4
    assert cfg.num_train_steps == 40_000
    assert cfg.num_workers == 4
    assert cfg.log_interval == 100
    assert cfg.save_interval == 1_000
    assert cfg.keep_period == 5_000
    assert cfg.lr_schedule.warmup_steps == 500
    assert cfg.lr_schedule.peak_lr == pytest.approx(5e-5)
    assert cfg.lr_schedule.decay_steps == 40_000
    assert cfg.lr_schedule.decay_lr == pytest.approx(5e-6)
    assert cfg.ema_decay is None
    assert cfg.fsdp_devices == 1
    assert cfg.wandb_enabled is False
    assert cfg.seed == 0
    assert cfg.policy_metadata["training_split"] == "train"

    overridden = make_config(
        "paper_lora", exp_name="override", model_root=tmp_path,
        batch_size=2, num_train_steps=2_000, num_workers=2,
        save_interval=200, log_interval=20,
    )
    assert overridden.batch_size == 2
    assert overridden.num_train_steps == 2_000
    assert overridden.num_workers == 2
    assert overridden.save_interval == 200
    assert overridden.log_interval == 20
    assert overridden.lr_schedule.decay_steps == 2_000
    assert overridden.lr_schedule.warmup_steps == 500
    for name, value in (
        ("batch_size", 0), ("num_train_steps", -1),
        ("num_workers", -1), ("save_interval", 0), ("log_interval", 0),
    ):
        with pytest.raises(ValueError, match=name):
            make_config(
                "paper_lora", exp_name="invalid", model_root=tmp_path,
                **{name: value},
            )


@pytest.mark.skipif(not _upstream_available(), reason="locked OpenPI checkout required")
def test_pi05_original_profiles_remain_distinct_from_paper_lora(tmp_path):
    from force_bench.pi05.config import make_config

    smoke = make_config("smoke", exp_name="smoke", model_root=tmp_path)
    smoke_no_ema = make_config(
        "smoke_no_ema", exp_name="no_ema", model_root=tmp_path)
    smoke_lora = make_config(
        "smoke_lora", exp_name="smoke_lora", model_root=tmp_path)
    paper = make_config("paper", exp_name="paper", model_root=tmp_path)
    paper_lora = make_config(
        "paper_lora", exp_name="paper_lora", model_root=tmp_path)
    assert [cfg.num_train_steps for cfg in (
        smoke, smoke_no_ema, smoke_lora)] == [10, 10, 10]
    assert paper.num_train_steps == 20_000
    assert paper.batch_size == 64
    assert paper.ema_decay == pytest.approx(0.999)
    assert paper_lora.num_train_steps == 40_000
    assert paper_lora.batch_size == 4
    assert paper_lora.ema_decay is None


def test_pi05_all_entrypoints_accept_paper_lora():
    from force_bench.pi05.config import PROFILE_CHOICES
    from force_bench.pi05 import official_predict, official_server, official_train

    assert "paper_lora" in PROFILE_CHOICES
    for module in (official_train, official_predict, official_server):
        source = __import__("inspect").getsource(module)
        assert "PROFILE_CHOICES" in source


@pytest.mark.skipif(not _upstream_available(), reason="locked OpenPI checkout required")
def test_pi05_checkpoint_asset_callback_saves_protocol(tmp_path, monkeypatch):
    import json
    from types import SimpleNamespace

    from force_bench.pi05.config import ALLEN_KEY_ASSET_ID
    from force_bench.pi05.official import activate_openpi
    from force_bench.pi05.official_train import _install_checkpoint_asset_saver

    activate_openpi()
    from openpi.shared import normalize
    import openpi.training.checkpoints as checkpoints

    stats = normalize.NormStats(
        mean=np.zeros(10), std=np.ones(10),
        q01=np.zeros(10), q99=np.ones(10))
    data_config = SimpleNamespace(
        norm_stats={"state": stats, "actions": stats},
        asset_id=ALLEN_KEY_ASSET_ID,
    )
    loader = SimpleNamespace(data_config=lambda: data_config)
    captured = {}
    manager = SimpleNamespace(save=lambda step, items: captured.update(
        step=step, items=items))
    monkeypatch.setattr(
        checkpoints, "_split_params", lambda state: ("train", "params"))
    protocol = {
        "task": "tighten_screw_with_allen_key_from_table",
        "asset_id": ALLEN_KEY_ASSET_ID,
        "policy_hz": 24,
        "physics_hz": 60,
        "prediction_horizon": 32,
        "observation_horizon": 1,
        "action_representation":
            "fixed_chunk_anchor_relative_eef_xyz_rot6d_absolute_gripper_width_m",
        "sampling_protocol": "causal_v2_tolerant",
        "dataset_identity": "/dataset",
        "split_manifest_identity": "/split.json",
        "fit_split": "train",
        "seed35_read": False,
    }
    contract = {"profile": "paper_lora", "batch_size": 4}
    _install_checkpoint_asset_saver(protocol, contract)
    checkpoints.save_state(manager, object(), loader, 1000)
    captured["items"]["assets"](tmp_path / "assets")
    destination = tmp_path / "assets" / ALLEN_KEY_ASSET_ID
    assert (destination / "norm_stats.json").is_file()
    assert json.loads(
        (destination / "contactbench_protocol.json").read_text()) == protocol
    assert json.loads(
        (destination / "contactbench_training_config.json").read_text()
    ) == contract


@pytest.mark.skipif(not _upstream_available(), reason="locked OpenPI checkout required")
def test_pi05_resume_contract_requires_exact_metadata(tmp_path):
    import json
    from force_bench.pi05.config import make_config
    from force_bench.pi05.official_train import (
        _training_contract, _validate_resume_contract)

    cfg = make_config(
        "paper_lora", exp_name="resume", model_root=tmp_path, resume=True)
    contract = _training_contract("paper_lora", cfg)
    asset_dir = (
        cfg.checkpoint_dir / "1000" / "assets" / cfg.data.asset_id)
    asset_dir.mkdir(parents=True)
    path = asset_dir / "contactbench_training_config.json"
    path.write_text(json.dumps(contract))
    _validate_resume_contract(cfg, contract)
    changed = dict(contract)
    changed["batch_size"] = 8
    path.write_text(json.dumps(changed))
    with pytest.raises(ValueError, match="configuration mismatch"):
        _validate_resume_contract(cfg, contract)


def test_pi05_training_protocol_source_fails_fast(tmp_path):
    import json
    from pathlib import Path
    from force_bench.pi05.config import make_config
    from force_bench.pi05.official_train import _load_and_validate_protocol

    cfg = make_config(
        "paper_lora",
        exp_name="protocol",
        data_path=tmp_path / "dataset",
        model_root=tmp_path / "models",
        task="tighten_screw_with_allen_key_from_table",
        split_manifest=tmp_path / "split.json",
        policy_hz=24,
    )
    with pytest.raises(FileNotFoundError, match="contactbench_protocol"):
        _load_and_validate_protocol(cfg)

    asset_dir = Path(cfg.data.assets_dir) / cfg.data.asset_id
    asset_dir.mkdir(parents=True)
    protocol = {
        "asset_id": cfg.data.asset_id,
        "task": cfg.policy_metadata["task"],
        "policy_hz": 24,
        "physics_hz": 60,
        "prediction_horizon": 32,
        "observation_horizon": 1,
        "action_representation":
            "fixed_chunk_anchor_relative_eef_xyz_rot6d_absolute_gripper_width_m",
        "sampling_protocol": "causal_v2_tolerant",
        "fit_split": "train",
        "seed35_read": False,
        "dataset_identity": str((tmp_path / "wrong").resolve()),
        "split_manifest_identity": str((tmp_path / "split.json").resolve()),
    }
    (asset_dir / "contactbench_protocol.json").write_text(
        json.dumps(protocol), encoding="utf-8")
    with pytest.raises(ValueError, match=r"normalization assets do not match training data:.*dataset_identity"):
        _load_and_validate_protocol(cfg)
