import ast
import copy
from pathlib import Path
import numpy as np
import pytest

from force_bench.pi05.qualified_cycle_memory import (
    QualifiedCycleMemory, calibrate_qualified_cycle_memory)
from force_bench.pi05.qualified_cycle_recovery_memory import (
    QUALIFIED_CYCLE_RECOVERY_MEMORY_VERSION,
    NEGATIVE_RESET_CALIBRATION_VERSION,
    QualifiedCycleRecoveryMemory,
    calibrate_negative_reset_memory,
    validate_negative_reset_calibration,
)


def _pose(angle, x=0.0):
    return np.array([x, 0, 0, np.sin(angle/2), 0, 0, np.cos(angle/2)],
                    np.float64)


def _trajectory(cycles=5):
    angles = [0.0]
    positions = [0.0]
    for _ in range(cycles):
        for _ in range(75):
            angles.append(angles[-1] + 1.49 / 75)
            positions.append(positions[-1] + 0.0066 / 75)
        for _ in range(91):
            angles.append(angles[-1] - 1.53 / 91)
            positions.append(positions[-1] + 0.035 / 91)
    poses = np.stack([_pose(a, x) for a, x in zip(angles, positions)])
    times = np.arange(len(poses), dtype=np.float64) / 60.0
    return poses, times


def _calibration():
    poses, times = _trajectory()
    positive = calibrate_qualified_cycle_memory([poses], [times])
    negative = calibrate_negative_reset_memory([poses], [times], positive)
    return poses, times, positive, negative


def test_recovery_calibration_is_train_only_deterministic():
    poses, times, positive, negative = _calibration()
    again = calibrate_negative_reset_memory([poses], [times], positive)
    assert negative == again
    assert negative["fit_split"] == "train"
    assert negative["privileged_labels_used"] is False
    assert negative["validation_refit"] is False
    assert negative["seed35_read"] is False
    assert negative["version"] == NEGATIVE_RESET_CALIBRATION_VERSION
    assert negative["memory_version"] == QUALIFIED_CYCLE_RECOVERY_MEMORY_VERSION


def test_b1_first_31_dimensions_are_exactly_a3():
    poses, times, positive, negative = _calibration()
    a3 = QualifiedCycleMemory(copy.deepcopy(positive))
    b1 = QualifiedCycleRecoveryMemory(
        copy.deepcopy(positive), copy.deepcopy(negative))
    a3_rows = np.stack([a3.update(p, t) for p, t in zip(poses, times)])
    b1_rows = np.stack([b1.update(p, t) for p, t in zip(poses, times)])
    assert b1_rows.shape[1] == 8
    np.testing.assert_array_equal(b1_rows[:, :7], a3_rows)
    assert a3.effective_stroke_sum == b1.effective_stroke_sum
    assert a3.qualified_progress == b1.qualified_progress
    assert a3.current_completion == b1.current_positive_completion


def test_reset_completion_direction_growth_canonical_and_overshoot():
    poses, times, positive, negative = _calibration()
    memory = QualifiedCycleRecoveryMemory(positive, negative)
    memory.reset(poses[0], times[0])
    median = negative["negative_rotation_magnitude"]["median"]
    scale = negative["negative_rotation_magnitude"]["scale"]
    tracker = memory._base._tracker

    tracker._direction = 1
    tracker._segment_signed = median
    assert memory.current_reset_completion == 0.0

    tracker._direction = -1
    tracker._segment_signed = -0.20 * median
    early = memory.current_reset_completion
    tracker._segment_signed = -0.60 * median
    middle = memory.current_reset_completion
    assert 0.0 < early < middle < 1.0

    tracker._segment_signed = -median
    assert memory.current_reset_completion == pytest.approx(1.0)

    tracker._segment_signed = -(median + 4.0 * scale)
    assert 0.0 <= memory.current_reset_completion < 0.01
    assert np.isfinite(memory.current_reset_completion)


def test_negative_state_does_not_change_positive_progress():
    poses, times, positive, negative = _calibration()
    a3 = QualifiedCycleMemory(copy.deepcopy(positive))
    b1 = QualifiedCycleRecoveryMemory(
        copy.deepcopy(positive), copy.deepcopy(negative))
    for pose, timestamp in zip(poses, times):
        a3.update(pose, timestamp)
        b1.update(pose, timestamp)
    assert a3.events == b1.events
    assert a3.effective_stroke_sum == b1.effective_stroke_sum
    assert a3.qualified_progress == b1.qualified_progress
    assert a3.current_completion == b1.current_positive_completion


def test_wrong_recovery_version_fails_fast():
    _, _, _, negative = _calibration()
    negative["memory_version"] = "wrong"
    with pytest.raises(ValueError, match="calibration mismatch"):
        validate_negative_reset_calibration(negative)


def test_dataset_recovery_contract_dispatch_reaches_b1_guard(tmp_path):
    from force_bench.pi05.dataset import ContactBenchPi05Dataset
    from force_bench.pi05.progress_memory import STATE_CONTRACT_RECOVERY32

    with pytest.raises(
            ValueError,
            match="R3-B1 state contract requires train-fitted negative reset calibration"):
        ContactBenchPi05Dataset(
            tmp_path,
            task="tighten_screw_with_allen_key_from_table",
            split="train",
            state_contract=STATE_CONTRACT_RECOVERY32,
            qualified_cycle_calibration={},
            negative_reset_calibration=None,
        )


def test_b1_module_wiring_declares_every_referenced_b1_symbol():
    root = Path(__file__).parents[1] / "src" / "force_bench" / "pi05"
    requirements = {
        "dataset.py": {
            "STATE_CONTRACT_RECOVERY32",
            "build_qualified_cycle_recovery_memory",
            "causal_recovery_memory_at",
        },
        "compute_norm_stats.py": {
            "STATE_CONTRACT_RECOVERY32", "R3B1_RECOVERY32_ASSET_ID",
            "calibrate_negative_reset_memory",
        },
        "inference.py": {
            "STATE_CONTRACT_RECOVERY32", "R3B1_RECOVERY32_ASSET_ID",
            "validate_negative_reset_calibration",
        },
        "official_train.py": {"STATE_CONTRACT_RECOVERY32"},
        "official_evaluate.py": {"STATE_CONTRACT_RECOVERY32"},
        "official_predict.py": {"STATE_CONTRACT_RECOVERY32"},
        "official_server.py": {"STATE_CONTRACT_RECOVERY32"},
        "run_closed_loop.py": {
            "STATE_CONTRACT_RECOVERY32", "QualifiedCycleRecoveryMemory",
            "validate_negative_reset_calibration",
        },
    }
    for filename, required in requirements.items():
        source = (root / filename).read_text(encoding="utf-8")
        tree = ast.parse(source, filename=filename)
        declared = set()
        referenced = set()
        for node in ast.walk(tree):
            if isinstance(node, (ast.FunctionDef, ast.ClassDef)):
                declared.add(node.name)
            elif isinstance(node, ast.ImportFrom):
                declared.update(alias.asname or alias.name for alias in node.names)
            elif isinstance(node, ast.Import):
                declared.update(alias.asname or alias.name.split(".")[0]
                                for alias in node.names)
            elif isinstance(node, ast.Name):
                referenced.add(node.id)
        assert required <= referenced, (filename, required - referenced)
        assert required <= declared, (filename, required - declared)
