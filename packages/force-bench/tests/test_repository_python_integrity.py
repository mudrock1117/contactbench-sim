"""Dependency-light regression coverage for the repository integrity auditor."""

from __future__ import annotations

import importlib.util
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[3]
AUDITOR_PATH = REPO_ROOT / "scripts" / "audit_python_integrity.py"


def _load_auditor():
    spec = importlib.util.spec_from_file_location(
        "_contactbench_integrity_audit", AUDITOR_PATH
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_all_self_authored_python_sources_parse_with_ast():
    auditor = _load_auditor()
    files, skipped = auditor.discover_python_files(REPO_ROOT)
    assert files
    assert all(Path(path).name in {"scripts", "assets", "examples"} for path in skipped)
    issues = [
        issue
        for path in files
        for issue in auditor.parse_python_file(path)
    ]
    assert issues == []


def test_integrity_audit_excludes_upstreams_data_and_generated_outputs():
    auditor = _load_auditor()
    files, _ = auditor.discover_python_files(REPO_ROOT)
    relative = [path.relative_to(REPO_ROOT).parts for path in files]
    assert any(parts[0] == "assets" for parts in relative)
    assert all("third_party" not in parts for parts in relative)
    assert all("outputs" not in parts for parts in relative)
    assert all("datasets" not in parts for parts in relative)
    assert all(".venv" not in parts for parts in relative)


def test_missing_optional_checker_is_reported_not_claimed(monkeypatch):
    auditor = _load_auditor()
    monkeypatch.setattr(auditor.shutil, "which", lambda _name: None)
    issues, status = auditor.run_external_checker(
        [AUDITOR_PATH], checker="auto"
    )
    assert issues == []
    assert status["status"] == "unavailable"
    assert "did not run" in status["message"]


def test_syntax_issue_returns_location_and_category(tmp_path):
    auditor = _load_auditor()
    broken = tmp_path / "broken.py"
    broken.write_text("value = (1\\n", encoding="utf-8")
    issues = auditor.parse_python_file(broken)
    assert len(issues) == 1
    assert issues[0]["category"] == "syntax"
    assert issues[0]["line"] == 1
