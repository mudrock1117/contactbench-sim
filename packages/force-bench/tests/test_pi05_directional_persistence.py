import ast
import copy
from pathlib import Path
import numpy as np
import pytest

from force_bench.pi05.directional_persistence_memory import (
    DIRECTIONAL_PERSISTENCE_EPS_MOTION_RAD,
    DirectionalPersistenceMemory,
)
from force_bench.pi05.progress_memory import (
    STATE_CONTRACT_PERSISTENCE32, state_dim_for_contract)
from force_bench.pi05.qualified_cycle_memory import (
    QualifiedCycleMemory, calibrate_qualified_cycle_memory)


def _pose(angle):
    return np.array(
        [0, 0, 0, np.sin(angle / 2), 0, 0, np.cos(angle / 2)],
        np.float64)


def _calibration():
    angles = [0.0]
    for _ in range(5):
        angles.extend(np.linspace(angles[-1], angles[-1] + 1.5, 31)[1:])
        angles.extend(np.linspace(angles[-1], angles[-1] - 1.5, 31)[1:])
    poses = np.stack([_pose(value) for value in angles])
    times = np.arange(len(poses), dtype=np.float64) / 60.0
    return calibrate_qualified_cycle_memory([poses], [times])


def _run_increments(increments):
    memory = DirectionalPersistenceMemory(copy.deepcopy(_calibration()))
    angle = 0.0
    memory.update(_pose(angle), 0.0)
    rows = []
    for index, increment in enumerate(increments, 1):
        angle += increment
        rows.append(memory.update(_pose(angle), index / 60.0))
    return memory, np.asarray(rows)


@pytest.mark.parametrize("sign", (-1.0, 1.0))
def test_pure_one_direction_has_unit_persistence(sign):
    _, rows = _run_increments([sign * 0.05] * 4)
    assert rows[-1, 7] == pytest.approx(1.0, abs=1e-6)


def test_cancellation_and_partial_cancellation_follow_exact_formula():
    _, cancelled = _run_increments([-0.05, 0.05, -0.05, 0.05])
    assert cancelled[-1, 7] == pytest.approx(0.0, abs=1e-6)
    _, partial = _run_increments([-0.10, -0.10, 0.05])
    assert partial[-1, 7] == pytest.approx(0.6, abs=1e-6)


def test_near_zero_is_finite_zero():
    memory, rows = _run_increments([0.0, 0.0])
    assert memory.dominant_abs < DIRECTIONAL_PERSISTENCE_EPS_MOTION_RAD
    assert rows[-1, 7] == 0.0
    assert np.isfinite(rows).all()


def test_confirmed_reversal_resets_current_segment_accumulators():
    calibration = _calibration()
    memory = DirectionalPersistenceMemory(copy.deepcopy(calibration))
    angle = 0.0
    memory.update(_pose(angle), 0.0)
    for index in range(1, 8):
        angle += 0.05
        memory.update(_pose(angle), index / 60.0)
    initial_events = len(memory.events)
    for index in range(8, 16):
        angle -= 0.05
        memory.update(_pose(angle), index / 60.0)
        if len(memory.events) > initial_events:
            break
    assert memory._base._tracker._direction == -1
    assert memory.dominant_abs == pytest.approx(
        abs(memory._base._tracker._segment_signed), rel=1e-6)
    assert memory.directional_persistence == pytest.approx(1.0, abs=1e-6)


def test_causal_prefix_is_independent_of_future_poses():
    increments = [-0.05, -0.05, 0.02, -0.04, 0.03]
    _, prefix = _run_increments(increments[:3])
    _, full = _run_increments(increments)
    np.testing.assert_array_equal(prefix, full[:3])


def test_first_seven_memory_values_are_exactly_a3():
    calibration = _calibration()
    a3 = QualifiedCycleMemory(copy.deepcopy(calibration))
    c1 = DirectionalPersistenceMemory(copy.deepcopy(calibration))
    angles = np.cumsum([0.0, 0.05, 0.05, -0.03, 0.04, -0.02])
    times = np.arange(len(angles), dtype=np.float64) / 60.0
    a3_rows = np.stack([a3.update(_pose(a), t) for a, t in zip(angles, times)])
    c1_rows = np.stack([c1.update(_pose(a), t) for a, t in zip(angles, times)])
    assert c1_rows.shape == (len(angles), 8)
    np.testing.assert_array_equal(c1_rows[:, :7], a3_rows)


def test_contract_dim_and_dataset_dispatch_guard(tmp_path):
    assert state_dim_for_contract(STATE_CONTRACT_PERSISTENCE32) == 32
    from force_bench.pi05.dataset import ContactBenchPi05Dataset
    with pytest.raises(ValueError, match="train-fitted qualification calibration"):
        ContactBenchPi05Dataset(
            tmp_path,
            task="tighten_screw_with_allen_key_from_table",
            split="train",
            state_contract=STATE_CONTRACT_PERSISTENCE32,
            qualified_cycle_calibration=None,
        )


def test_c1_wiring_symbols_are_declared_and_referenced():
    root = Path(__file__).parents[1] / "src" / "force_bench" / "pi05"
    requirements = {
        "dataset.py": {
            "STATE_CONTRACT_PERSISTENCE32",
            "build_directional_persistence_memory",
            "causal_directional_persistence_at",
        },
        "compute_norm_stats.py": {
            "STATE_CONTRACT_PERSISTENCE32", "R3C1_PERSISTENCE32_ASSET_ID",
            "DIRECTIONAL_PERSISTENCE_MEMORY_VERSION",
        },
        "inference.py": {
            "STATE_CONTRACT_PERSISTENCE32", "R3C1_PERSISTENCE32_ASSET_ID",
            "DIRECTIONAL_PERSISTENCE_MEMORY_VERSION",
        },
        "official_train.py": {"STATE_CONTRACT_PERSISTENCE32"},
        "official_evaluate.py": {"STATE_CONTRACT_PERSISTENCE32"},
        "official_predict.py": {"STATE_CONTRACT_PERSISTENCE32"},
        "official_server.py": {"STATE_CONTRACT_PERSISTENCE32"},
        "run_closed_loop.py": {
            "STATE_CONTRACT_PERSISTENCE32",
            "DirectionalPersistenceMemory",
            "DIRECTIONAL_PERSISTENCE_MEMORY_VERSION",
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
            elif isinstance(node, ast.Name):
                referenced.add(node.id)
        assert required <= declared, (filename, required - declared)
        assert required <= referenced, (filename, required - referenced)
