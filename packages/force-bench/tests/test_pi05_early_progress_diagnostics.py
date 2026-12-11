"""CPU-only tests for early physical-progress divergence diagnostics."""
import json

import numpy as np

from force_bench.pi05.early_progress_diagnostics import (
    _is_seed35_reference,
    _progress_conditioned_geometry,
    build_early_progress_report,
    progress_from_expert_endpoints,
    write_report,
)


def _write_expert(path):
    np.savez_compressed(
        path,
        t=np.asarray([0.0, 10.0, 20.0, 30.0]),
        q=np.asarray([-10.0, -5.0, -5.0, 0.0]),
        z=np.asarray([0.004, 0.002, 0.002, 0.0]),
        tcp_x=np.asarray([0.0, 0.1, 0.2, 0.3]),
        tcp_y=np.zeros(4), tcp_z=np.zeros(4),
        key_x=np.asarray([0.01, 0.11, 0.21, 0.31]),
        key_y=np.zeros(4), key_z=np.zeros(4),
        ph=np.asarray([0, 1, 2, 3], dtype=np.int64),
        phases=np.asarray(["a", "b", "c", "d"], dtype=object),
        t_starts=np.asarray({"a": 0.0}, dtype=object),
    )


def _poses(x):
    result = np.repeat(np.eye(4)[None], len(x), axis=0)
    result[:, 0, 3] = x
    return result


def _write_rollout(root, q, z, tcp_x):
    root.mkdir()
    timestamp = np.arange(len(q), dtype=np.float64) * 0.1
    tcp = _poses(np.asarray(tcp_x, dtype=np.float64))
    key = tcp.copy()
    key[:, 0, 3] += 0.01
    np.savez_compressed(
        root / "physics_steps.npz",
        timestamp=timestamp,
        screw_angle_rad=np.asarray(q, dtype=np.float64),
        screw_head_rise_m=np.asarray(z, dtype=np.float64),
        tcp_world=tcp,
        allen_key_world=key,
        key_screw_contact_force_N=np.ones(len(q)),
        insertion_depth_m=np.full(len(q), 0.003),
        valid_insertion=np.ones(len(q), dtype=bool),
        drive_torque_Nm=np.zeros(len(q)),
    )
    np.savez_compressed(
        root / "policy_steps.npz",
        action_success=np.r_[np.ones(len(q) - 1, dtype=bool), False],
        replan_index=np.arange(len(q), dtype=np.int64),
        command_timestamp=timestamp,
    )


def test_negative_expert_angle_normalizes_zero_to_one_without_abs():
    expert_q = np.asarray([-10.0, -5.0, 0.0])
    expert_z = np.asarray([0.004, 0.002, 0.0])
    progress = progress_from_expert_endpoints(
        expert_q, expert_z, expert_q, expert_z)
    np.testing.assert_allclose(progress["q_progress"], [0.0, 0.5, 1.0])
    np.testing.assert_allclose(progress["z_progress"], [0.0, 0.5, 1.0])
    np.testing.assert_allclose(
        progress["combined_progress"], [0.0, 0.5, 1.0])


def test_rollout_stuck_at_large_negative_initial_angle_stays_zero():
    expert_q = np.asarray([-10.0, 0.0])
    expert_z = np.asarray([0.004, 0.0])
    progress = progress_from_expert_endpoints(
        np.full(8, -10.0), np.full(8, 0.004), expert_q, expert_z)
    np.testing.assert_allclose(progress["q_progress"], 0.0)
    np.testing.assert_allclose(progress["z_progress"], 0.0)
    np.testing.assert_allclose(progress["combined_progress"], 0.0)


def test_tool_motion_without_screw_progress_reports_early_stall(tmp_path):
    expert = tmp_path / "expert_log.npz"
    rollout = tmp_path / "rollout"
    _write_expert(expert)
    count = 11
    _write_rollout(
        rollout, np.full(count, -10.0), np.full(count, 0.004),
        np.linspace(0.0, 0.02, count))
    report = build_early_progress_report(rollout, expert)
    assert report["decision"]["classification"] == (
        "EARLY_PHYSICAL_PROGRESS_STALL")
    assert report["progress_stall"]["detected"] is True
    assert report["progress_stall"]["progress_stalled_near_initial"] is True
    assert report["rollout_progress"]["combined_final"] == 0.0


def test_progress_established_then_stalled_is_distinguished(tmp_path):
    expert = tmp_path / "expert_log.npz"
    rollout = tmp_path / "rollout"
    _write_expert(expert)
    q = np.r_[np.linspace(-10.0, -7.0, 5), np.full(8, -7.0)]
    z = np.r_[np.linspace(0.004, 0.0028, 5), np.full(8, 0.0028)]
    _write_rollout(rollout, q, z, np.arange(len(q)) * 0.002)
    report = build_early_progress_report(rollout, expert)
    assert report["decision"]["classification"] == (
        "PROGRESS_ESTABLISHED_THEN_LOST")
    assert report["progress_stall"]["detected"] is True
    assert report["progress_stall"]["progress_at_onset"] >= 0.2


def test_progress_candidates_do_not_use_timestamp_and_keep_duplicates():
    expert_progress = np.asarray([0.0, 0.5, 0.5, 1.0])
    rollout_progress = np.asarray([0.5])
    rollout_tcp = np.asarray([[0.0, 0.0, 0.0]])
    rollout_key = np.asarray([[0.01, 0.0, 0.0]])
    rollout_relative = rollout_key - rollout_tcp
    expert_tcp = np.asarray([
        [0.0, 0.0, 0.0], [0.1, 0.0, 0.0],
        [0.2, 0.0, 0.0], [0.3, 0.0, 0.0]])
    expert_key = expert_tcp + [0.01, 0.0, 0.0]
    result = _progress_conditioned_geometry(
        [0], rollout_progress, rollout_tcp, rollout_key, rollout_relative,
        expert_progress, expert_tcp, expert_key,
        expert_key - expert_tcp)[0]
    assert result["candidate_count"] == 2
    assert result["timestamp_used_for_matching"] is False


def test_seed35_reference_check_uses_exact_path_components(tmp_path):
    assert _is_seed35_reference(
        tmp_path / "data" / "seed_35" / "episode" / "expert_log.npz")
    assert _is_seed35_reference(
        tmp_path / "data" / "seed35" / "episode" / "expert_log.npz")
    assert not _is_seed35_reference(
        tmp_path / "test_seed35_is_rejected_before0" / "expert_log.npz")
    assert not _is_seed35_reference(
        tmp_path / "backup_seed35_notes" / "expert_log.npz")
    assert not _is_seed35_reference(
        tmp_path / "some_seed35_string" / "expert_log.npz")


def test_seed35_is_rejected_before_read_and_json_is_strict(tmp_path):
    sealed = tmp_path / "seed_35" / "expert_log.npz"
    try:
        build_early_progress_report(tmp_path / "missing_rollout", sealed)
    except ValueError as error:
        assert "Seed35" in str(error)
    else:
        raise AssertionError("Seed35 reference was not rejected")

    expert = tmp_path / "expert_log.npz"
    rollout = tmp_path / "rollout"
    _write_expert(expert)
    count = 11
    _write_rollout(
        rollout, np.full(count, -10.0), np.full(count, 0.004),
        np.linspace(0.0, 0.02, count))
    report = build_early_progress_report(rollout, expert)
    write_report(rollout, report)
    loaded = json.loads(
        (rollout / "early_progress_diagnostics.json").read_text())
    assert loaded["expert_reference"]["object_metadata_loaded"] is False
    with np.load(rollout / "physics_steps.npz", allow_pickle=False) as data:
        assert data["screw_angle_rad"].shape == (count,)
