"""E2-B5-A regression coverage for absolute EEF action semantics."""
from pathlib import Path

import numpy as np
import pytest

from force_bench.dp.official_contract import (
    ABSOLUTE_ACTION_REPRESENTATION,
    ABSOLUTE_OBSERVATION_REPRESENTATION,
    RELATIVE_ACTION_REPRESENTATION,
    RELATIVE_OBSERVATION_REPRESENTATION,
    action_representation_from_contract,
    encode_eef_action,
)
from force_bench.robot.eef_action import (
    decode_absolute_eef,
    decode_relative_eef,
    encode_absolute_eef,
)


def _pose(xyz=(0.4, 0.0, 0.2), angle=0.0):
    c, s = np.cos(angle), np.sin(angle)
    result = np.eye(4)
    result[:3, :3] = ((c, -s, 0.0), (s, c, 0.0), (0.0, 0.0, 1.0))
    result[:3, 3] = xyz
    return result


def test_absolute_eef_round_trip_and_layout():
    target = _pose((0.51, -0.03, 0.17), 0.41)
    action = encode_absolute_eef(target, 0.037)
    decoded, width = decode_absolute_eef(action)
    assert action.shape == (10,)
    np.testing.assert_allclose(decoded, target, atol=1e-7)
    assert width == pytest.approx(0.037)


@pytest.mark.parametrize("execution_horizon", (1, 2, 4, 8))
def test_absolute_world_targets_are_invariant_to_execution_horizon(execution_horizon):
    targets = [_pose((0.42 + 0.002 * i, -0.01, 0.2), 0.02 * i)
               for i in range(8)]
    absolute = np.stack([encode_absolute_eef(target, 0.04) for target in targets])
    actual_anchor = _pose((0.39, 0.015, 0.19), -0.08)

    # Online conversion is performed once at replan using one measured anchor.
    relative = np.stack([
        encode_eef_action(
            RELATIVE_ACTION_REPRESENTATION, anchor_world=actual_anchor,
            target_world=target, gripper_width_m=action[9])
        for action, target in zip(absolute, targets)
    ])
    recovered = [
        decode_relative_eef(actual_anchor, action)[0]
        for action in relative[:execution_horizon]
    ]
    for target, decoded in zip(targets, recovered):
        np.testing.assert_allclose(decoded, target, atol=1e-7)


def test_absolute_labels_do_not_depend_on_recorded_anchor():
    target = _pose((0.48, 0.02, 0.13), 0.3)
    a = encode_eef_action(
        ABSOLUTE_ACTION_REPRESENTATION,
        anchor_world=_pose((0.1, 0.2, 0.3)),
        target_world=target, gripper_width_m=0.021)
    b = encode_eef_action(
        ABSOLUTE_ACTION_REPRESENTATION,
        anchor_world=_pose((0.7, -0.2, 0.1)),
        target_world=target, gripper_width_m=0.021)
    np.testing.assert_array_equal(a, b)


def test_contract_defaults_legacy_to_relative_and_preserves_explicit_absolute():
    assert action_representation_from_contract({}) == RELATIVE_ACTION_REPRESENTATION
    assert action_representation_from_contract({
        "action_representation": ABSOLUTE_ACTION_REPRESENTATION
    }) == ABSOLUTE_ACTION_REPRESENTATION


def test_absolute_profile_declares_dataset_and_checkpoint_contract():
    path = Path(__file__).parents[1] / "config" / "dp" / (
        "official_allen_key_single_episode_absolute_v2.yaml")
    text = path.read_text()
    assert text.count(ABSOLUTE_ACTION_REPRESENTATION) >= 3
    assert "action_reference_frame: world" in text
    assert "sampling_protocol: causal_v2_tolerant" in text
    assert "n_action_steps: 8" in text
    assert "horizon: 16" in text


@pytest.mark.parametrize(
    "representation,observation_representation",
    (
        (RELATIVE_ACTION_REPRESENTATION,
         RELATIVE_OBSERVATION_REPRESENTATION),
        (ABSOLUTE_ACTION_REPRESENTATION,
         RELATIVE_OBSERVATION_REPRESENTATION),
        (RELATIVE_ACTION_REPRESENTATION,
         ABSOLUTE_OBSERVATION_REPRESENTATION),
        (ABSOLUTE_ACTION_REPRESENTATION,
         ABSOLUTE_OBSERVATION_REPRESENTATION),
    ))
def test_teacher_forced_window_uses_dataset_action_encoding(
        representation, observation_representation):
    from types import SimpleNamespace

    from force_bench.data.timebase import CAUSAL_PROTOCOL, causal_indices
    from force_bench.dp.evaluate_official_trajectory import _window
    from force_bench.dp.official_dataset import _pose_matrix

    class Episode:
        def __init__(self):
            self.path = Path("/synthetic/episode")
            self.metadata = {"episode_id": "synthetic"}
            self.values = {
                "timestamps": np.arange(62, dtype=np.float64) / 60.0,
                "action_anchor_tcp_pose_world_xyzw": [],
                "action_tcp_target_world_xyzw": [],
                "action_anchor_gripper_width_m": np.linspace(0.03, 0.04, 61),
                "action_gripper_width_m": np.linspace(0.01, 0.04, 61),
            }
            for index in range(61):
                angle = index * 0.003
                q = [0.0, 0.0, np.sin(angle / 2), np.cos(angle / 2)]
                anchor = [
                    0.35 + index * 5e-5,
                    -0.02 - index * 1e-5,
                    0.18 + index * 2e-5,
                    *q]
                target = [
                    0.35 + index * 1e-4, -0.02 + index * 2e-5,
                    0.18 + index * 1e-5, *q]
                self.values["action_anchor_tcp_pose_world_xyzw"].append(anchor)
                self.values["action_tcp_target_world_xyzw"].append(target)

        def __getitem__(self, key):
            return self.values[key]

    episode = Episode()
    ticks = np.arange(12, dtype=np.float64) / 12.0

    class Base:
        @staticmethod
        def _causal_images(camera, state_t):
            return {
                "frames": np.zeros((2, 240, 320, 3), dtype=np.uint8),
                "timestamps": np.asarray(state_t),
                "valid": np.ones(2, dtype=bool),
            }

    dataset = SimpleNamespace(
        timing=SimpleNamespace(
            observation_horizon=2,
            sampling_protocol=CAUSAL_PROTOCOL),
        action_representation=representation,
        observation_representation=observation_representation,
        camera="wrist",
        base=Base())
    item = {
        "episode": episode,
        "policy_ticks": ticks,
        "cameras": {"wrist": object()},
    }

    sample = _window(dataset, item, 1)
    source_t = episode["timestamps"][:-1]
    expected_indices = causal_indices(
        source_t, ticks[1:9], protocol=CAUSAL_PROTOCOL)
    anchor_index = int(causal_indices(
        source_t, [ticks[1]], protocol=CAUSAL_PROTOCOL)[0])
    anchor = _pose_matrix(
        episode["action_anchor_tcp_pose_world_xyzw"][anchor_index])
    expected = np.stack([
        encode_eef_action(
            representation,
            anchor_world=anchor,
            target_world=_pose_matrix(
                episode["action_tcp_target_world_xyzw"][index]),
            gripper_width_m=episode["action_gripper_width_m"][index])
        for index in expected_indices
    ]).astype(np.float32)

    assert sample["expert"].shape == (8, 10)
    assert sample["expert"].dtype == np.float32
    assert np.isfinite(sample["expert"]).all()
    np.testing.assert_array_equal(sample["source_indices"], expected_indices)
    np.testing.assert_allclose(sample["expert"], expected, atol=1e-6)
    np.testing.assert_allclose(
        sample["expert"][:, 9],
        episode["action_gripper_width_m"][expected_indices], atol=1e-7)

    history_indices = causal_indices(
        source_t, ticks[[0, 1]], protocol=CAUSAL_PROTOCOL)
    expected_widths = episode["action_anchor_gripper_width_m"][history_indices]
    assert sample["agent"].shape == (2, 10)
    np.testing.assert_allclose(sample["agent"][:, 9], expected_widths, atol=1e-7)
    np.testing.assert_allclose(sample["rgb_times"], ticks[[0, 1]], atol=1e-12)
    assert sample["rgb_times"][0] < sample["rgb_times"][1]

    if observation_representation == RELATIVE_OBSERVATION_REPRESENTATION:
        np.testing.assert_allclose(sample["agent"][-1, :3], 0.0, atol=1e-7)
        np.testing.assert_allclose(
            sample["agent"][-1, 3:9], [1, 0, 0, 0, 1, 0], atol=1e-7)
    else:
        expected_poses = np.stack([
            _pose_matrix(
                episode["action_anchor_tcp_pose_world_xyzw"][index])
            for index in history_indices])
        expected_agent = np.stack([
            encode_absolute_eef(pose, width)
            for pose, width in zip(expected_poses, expected_widths)])
        np.testing.assert_allclose(sample["agent"], expected_agent, atol=1e-7)
        assert not np.allclose(sample["agent"][0, :3],
                               sample["agent"][1, :3])
        assert not np.allclose(sample["agent"][0, 3:9],
                               sample["agent"][1, 3:9])

    # Observation semantics cannot alter the action labels.
    other_observation = (
        ABSOLUTE_OBSERVATION_REPRESENTATION
        if observation_representation == RELATIVE_OBSERVATION_REPRESENTATION
        else RELATIVE_OBSERVATION_REPRESENTATION)
    other_dataset = SimpleNamespace(
        timing=SimpleNamespace(
            observation_horizon=2,
            sampling_protocol=CAUSAL_PROTOCOL),
        action_representation=representation,
        observation_representation=other_observation,
        camera="wrist",
        base=Base())
    other_sample = _window(other_dataset, item, 1)
    np.testing.assert_allclose(other_sample["expert"], sample["expert"],
                               atol=1e-7)


def test_official_executable_slice_selects_indices_one_through_eight():
    from force_bench.dp.diagnostics import official_executable_slice

    prediction = np.arange(16 * 10, dtype=np.float32).reshape(1, 16, 10)
    executable = official_executable_slice(
        prediction, n_obs_steps=2, n_action_steps=8)
    assert executable.shape == (1, 8, 10)
    np.testing.assert_array_equal(executable, prediction[:, 1:9])



def test_official_evaluator_uses_full_action_prediction_not_executable_action():
    from force_bench.dp.diagnostics import (
        official_executable_slice, official_prediction_sequence)

    full = np.arange(16 * 10, dtype=np.float32).reshape(1, 16, 10)
    executable = full[:, 1:9].copy()
    result = {"action_pred": full, "action": executable}

    selected = official_prediction_sequence(result)
    assert selected.shape == (1, 16, 10)
    sliced = official_executable_slice(
        selected, n_obs_steps=2, n_action_steps=8)
    np.testing.assert_array_equal(sliced, executable)

    # An action-only result is already sliced and must never be sliced again.
    with pytest.raises(KeyError, match="full-horizon 'action_pred'"):
        official_prediction_sequence({"action": executable})
