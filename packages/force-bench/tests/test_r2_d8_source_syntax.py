"""Dependency-free syntax and CLI contract checks for the R2-D8 sources."""

from __future__ import annotations

import ast
from pathlib import Path


PACKAGE_ROOT = Path(__file__).resolve().parents[1]
R2_D8_PYTHON_FILES = (
    "src/force_bench/pi05/audit_allen_key_dataset.py",
    "src/force_bench/pi05/compute_norm_stats.py",
    "src/force_bench/pi05/official_train.py",
    "src/force_bench/pi05/official_predict.py",
    "src/force_bench/pi05/official_server.py",
    "src/force_bench/pi05/run_closed_loop.py",
    "src/force_bench/pi05/batch_expert_replay.py",
    "src/force_bench/pi05/analyze_expert_replay.py",
    "src/force_bench/pi05/dataset.py",
    "src/force_bench/pi05/config.py",
    "src/force_bench/pi05/inference.py",
    "src/force_bench/policy/replay_allen_key.py",
    "src/force_bench/policy/replay_protocol.py",
    "tests/test_pi05_24hz_protocol.py",
    "tests/test_pi05_allen_key_adapter.py",
    "tests/test_pi05_batch_expert_replay.py",
)
AUDIT_SOURCE = PACKAGE_ROOT / "src/force_bench/pi05/audit_allen_key_dataset.py"


def _parse(path: Path) -> ast.Module:
    return ast.parse(path.read_text(encoding="utf-8"), filename=str(path))


def _add_argument_calls(tree: ast.AST) -> dict[str, ast.Call]:
    calls: dict[str, ast.Call] = {}
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        func = node.func
        if not isinstance(func, ast.Attribute) or func.attr != "add_argument":
            continue
        if not node.args:
            continue
        option = node.args[0]
        if isinstance(option, ast.Constant) and isinstance(option.value, str):
            calls[option.value] = node
    return calls


def _keywords(call: ast.Call) -> dict[str, ast.expr]:
    return {kw.arg: kw.value for kw in call.keywords if kw.arg is not None}


def test_r2_d8_python_sources_parse_with_ast():
    for relative_path in R2_D8_PYTHON_FILES:
        path = PACKAGE_ROOT / relative_path
        assert path.is_file(), relative_path
        _parse(path)


def test_audit_cli_declares_24hz_split_limit_and_output():
    calls = _add_argument_calls(_parse(AUDIT_SOURCE))

    policy = _keywords(calls["--policy-hz"])
    assert isinstance(policy["type"], ast.Name)
    assert policy["type"].id == "int"
    assert ast.literal_eval(policy["choices"]) == (12, 24)
    assert ast.literal_eval(policy["default"]) == 24

    split = _keywords(calls["--split"])
    assert ast.literal_eval(split["choices"]) == ("train", "validation")
    assert ast.literal_eval(split["default"]) == "train"

    limit = _keywords(calls["--limit"])
    assert isinstance(limit["type"], ast.Name)
    assert limit["type"].id == "int"

    output = _keywords(calls["--output"])
    assert ast.literal_eval(output["required"]) is True
