#!/usr/bin/env python3
"""Repository-wide, dependency-light Python integrity audit.

The audit never imports project modules.  It parses self-authored Python source
and optionally delegates undefined-name/import analysis to an installed Ruff or
Pyflakes executable.
"""

from __future__ import annotations

import argparse
import ast
import json
import re
import shutil
import subprocess
import sys
import tokenize
from pathlib import Path


DEFAULT_SCAN_ROOTS = ("packages", "scripts", "assets", "examples")
EXCLUDED_PARTS = frozenset({
    ".git", ".mypy_cache", ".pytest_cache", ".ruff_cache", ".tox", ".venv",
    "__pycache__", "build", "checkpoints", "datasets",
    "dist", "outputs", "third_party", "venv",
})
CONFLICT_MARKERS = ("<<<<<<<", "=======", ">>>>>>>")
RUFF_BASE_CODES = ("E9", "F63", "F7", "F811", "F821", "F841", "F541")


def _inside_excluded(path: Path, root: Path) -> bool:
    try:
        relative = path.relative_to(root)
    except ValueError:
        return True
    return any(part in EXCLUDED_PARTS for part in relative.parts)


def discover_python_files(repo_root: Path, scan_roots=None):
    """Return sorted self-authored Python files without entering data/upstreams."""
    repo_root = repo_root.resolve()
    roots = tuple(scan_roots or DEFAULT_SCAN_ROOTS)
    files = set()
    skipped = []
    for name in roots:
        root = (repo_root / name).resolve()
        if not root.exists():
            skipped.append(str(root))
            continue
        for path in root.rglob("*.py"):
            if not _inside_excluded(path, repo_root):
                files.add(path.resolve())
    for path in repo_root.glob("*.py"):
        if not _inside_excluded(path, repo_root):
            files.add(path.resolve())
    return sorted(files), skipped


def _issue(path, line, column, code, category, message):
    return {
        "path": str(path),
        "line": int(line),
        "column": int(column),
        "code": str(code),
        "category": str(category),
        "message": str(message),
    }


def parse_python_file(path: Path):
    """Return deterministic syntax/source-integrity findings for one file."""
    issues = []
    try:
        source = path.read_text(encoding="utf-8")
    except (OSError, UnicodeError) as error:
        return [_issue(path, 0, 0, "READ", "read_error", error)]

    for number, line in enumerate(source.splitlines(), 1):
        stripped = line.lstrip()
        if stripped.startswith(CONFLICT_MARKERS):
            issues.append(_issue(
                path, number, 1, "MERGE", "merge_conflict",
                "unresolved merge conflict marker",
            ))
    try:
        ast.parse(source, filename=str(path))
    except (SyntaxError, ValueError) as error:
        issues.append(_issue(
            path,
            getattr(error, "lineno", 0) or 0,
            getattr(error, "offset", 0) or 0,
            type(error).__name__,
            "syntax",
            getattr(error, "msg", str(error)),
        ))
        return issues

    try:
        with path.open("rb") as stream:
            list(tokenize.tokenize(stream.readline))
    except (IndentationError, SyntaxError, tokenize.TokenError) as error:
        issues.append(_issue(
            path,
            getattr(error, "lineno", 0) or 0,
            getattr(error, "offset", 0) or 0,
            type(error).__name__,
            "tokenize",
            str(error),
        ))
    return issues


def _classify_checker_code(code):
    if code == "F401":
        return "unused_import"
    if code == "F811":
        return "redefined_symbol"
    if code == "F821":
        return "undefined_name"
    if code == "F841":
        return "unused_variable"
    if code == "F541":
        return "empty_f_string"
    if code.startswith("E9"):
        return "syntax"
    if code.startswith(("F63", "F7")):
        return "invalid_code"
    return "static_analysis"


def _run_ruff(executable, files, include_unused_imports):
    select = list(RUFF_BASE_CODES)
    if include_unused_imports:
        select.append("F401")
    command = [
        executable, "check", "--output-format=json",
        "--select", ",".join(select), *map(str, files),
    ]
    result = subprocess.run(command, text=True, capture_output=True, check=False)
    if result.returncode not in (0, 1):
        raise RuntimeError(
            f"Ruff failed with exit {result.returncode}: {result.stderr.strip()}"
        )
    payload = json.loads(result.stdout or "[]")
    issues = []
    for item in payload:
        location = item.get("location") or {}
        code = item.get("code") or "RUFF"
        issues.append(_issue(
            item.get("filename", ""),
            location.get("row", 0),
            location.get("column", 0),
            code,
            _classify_checker_code(code),
            item.get("message", ""),
        ))
    return issues


_PYFLAKES_LINE = re.compile(
    r"^(?P<path>.*?):(?P<line>\d+):(?P<column>\d+):\s*(?P<message>.*)$"
)


def _run_pyflakes(executable, files):
    result = subprocess.run(
        [executable, *map(str, files)],
        text=True,
        capture_output=True,
        check=False,
    )
    if result.returncode not in (0, 1):
        raise RuntimeError(
            f"Pyflakes failed with exit {result.returncode}: {result.stderr.strip()}"
        )
    issues = []
    for line in result.stdout.splitlines():
        match = _PYFLAKES_LINE.match(line)
        if not match:
            continue
        message = match.group("message")
        category = (
            "undefined_name" if "undefined name" in message
            else "unused_import" if "imported but unused" in message
            else "static_analysis"
        )
        issues.append(_issue(
            match.group("path"), match.group("line"), match.group("column"),
            "PYFLAKES", category, message,
        ))
    return issues


def run_external_checker(files, checker="auto", include_unused_imports=False):
    """Run an installed checker or report explicitly that it was unavailable."""
    if checker == "none":
        return [], {"requested": "none", "status": "disabled"}
    ruff = shutil.which("ruff")
    pyflakes = shutil.which("pyflakes")
    selected = checker
    if selected == "auto":
        selected = "ruff" if ruff else "pyflakes" if pyflakes else None
    if selected == "ruff":
        if not ruff:
            return [], {"requested": checker, "status": "unavailable", "tool": "ruff"}
        return _run_ruff(ruff, files, include_unused_imports), {
            "requested": checker, "status": "completed", "tool": "ruff",
        }
    if selected == "pyflakes":
        if not pyflakes:
            return [], {
                "requested": checker, "status": "unavailable", "tool": "pyflakes",
            }
        return _run_pyflakes(pyflakes, files), {
            "requested": checker, "status": "completed", "tool": "pyflakes",
        }
    return [], {
        "requested": checker,
        "status": "unavailable",
        "tool": None,
        "message": "Neither Ruff nor Pyflakes is installed; symbol checks did not run.",
    }


def audit_repository(
    repo_root: Path,
    *,
    scan_roots=None,
    checker="auto",
    include_unused_imports=False,
):
    files, skipped = discover_python_files(repo_root, scan_roots)
    issues = []
    for path in files:
        issues.extend(parse_python_file(path))
    checker_issues, checker_status = run_external_checker(
        files, checker=checker,
        include_unused_imports=include_unused_imports,
    )
    issues.extend(checker_issues)
    return {
        "repo_root": str(repo_root.resolve()),
        "scan_roots": list(scan_roots or DEFAULT_SCAN_ROOTS),
        "scanned_file_count": len(files),
        "scanned_files": [str(path) for path in files],
        "skipped_missing_roots": skipped,
        "excluded_parts": sorted(EXCLUDED_PARTS),
        "checker": checker_status,
        "issue_count": len(issues),
        "issues": issues,
    }


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--repo-root",
        default=str(Path(__file__).resolve().parents[1]),
    )
    parser.add_argument("--scan-root", action="append", dest="scan_roots")
    parser.add_argument(
        "--checker", choices=("auto", "ruff", "pyflakes", "none"), default="auto",
    )
    parser.add_argument("--include-unused-imports", action="store_true")
    parser.add_argument("--json-output")
    args = parser.parse_args(argv)

    report = audit_repository(
        Path(args.repo_root),
        scan_roots=args.scan_roots,
        checker=args.checker,
        include_unused_imports=args.include_unused_imports,
    )
    for issue in report["issues"]:
        print(
            f'{issue["path"]}:{issue["line"]}:{issue["column"]}: '
            f'{issue["code"]} [{issue["category"]}] {issue["message"]}'
        )
    checker = report["checker"]
    print(
        f'scanned={report["scanned_file_count"]} '
        f'issues={report["issue_count"]} '
        f'checker_status={checker["status"]} '
        f'checker_tool={checker.get("tool")}'
    )
    if checker["status"] == "unavailable":
        print(
            checker.get(
                "message",
                f'Requested checker {checker.get("tool")!r} is not installed; '
                "that analysis was not executed.",
            ),
            file=sys.stderr,
        )
    if args.json_output:
        output = Path(args.json_output)
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(
            json.dumps(report, indent=2, allow_nan=False) + "\n",
            encoding="utf-8",
        )
    return 1 if report["issues"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
