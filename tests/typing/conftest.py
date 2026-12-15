"""Run test functions through ty, without calling their bodies.

Use assert_type for inferred types and a trailing # E: rule-name for an expected error.
"""

from __future__ import annotations

import ast
import io
import json
import subprocess
import sys
import tokenize

from collections import defaultdict
from pathlib import Path

import pytest


_FAILURES = pytest.StashKey[list[str]]()


def _ty_executable() -> str:
    candidate = Path(sys.executable).with_name("ty")
    return str(candidate) if candidate.is_file() else "ty"


def _check(paths: set[Path]) -> dict[Path, list[tuple[int, str, str]]]:
    result = subprocess.run(
        [
            _ty_executable(),
            "check",
            "--output-format",
            "gitlab",
            "--error-on-warning",
            *sorted(paths),
        ],
        capture_output=True,
        text=True,
    )
    if result.returncode not in (0, 1) or not result.stdout.strip():
        raise pytest.UsageError(f"ty check failed: {result.stderr or result.stdout}")

    diagnostics = defaultdict(list)
    for diagnostic in json.loads(result.stdout):
        location = diagnostic["location"]
        path = Path(location["path"]).resolve()
        if path not in paths or "positions" not in location:
            raise pytest.UsageError(f"{path}: {diagnostic['description']}")
        line = location["positions"]["begin"]["line"]
        diagnostics[path].append((line, diagnostic["check_name"], diagnostic["description"]))
    return diagnostics


def _match(path: Path, diagnostics: list[tuple[int, str, str]]) -> dict[str, list[str]]:
    source = path.read_text(encoding="utf-8")
    owners = {}
    for node in ast.parse(source).body:
        if isinstance(node, ast.FunctionDef) and node.name.startswith("test_"):
            start = min((d.lineno for d in node.decorator_list), default=node.lineno)
            for line in range(start, (node.end_lineno or node.lineno) + 1):
                owners[line] = node.name

    expected = set()
    for token in tokenize.generate_tokens(io.StringIO(source).readline):
        if token.type == tokenize.COMMENT and token.string.startswith("# E:"):
            expected.add((token.start[0], token.string[4:].strip()))

    failures = defaultdict(list)

    def fail(line: int, message: str) -> None:
        detail = f"{path}:{line}: {message}"
        if line not in owners:
            raise pytest.UsageError(detail)
        failures[owners[line]].append(detail)

    for line, rule, description in diagnostics:
        if (line, rule) in expected:
            expected.remove((line, rule))
        else:
            fail(line, description)
    for line, rule in sorted(expected):
        fail(line, f"expected diagnostic [{rule}] was not emitted")
    return failures


def pytest_collection_finish(session: pytest.Session) -> None:
    if session.config.option.collectonly:
        return
    files = defaultdict(list)
    for item in session.items:
        if item.path.parent == Path(__file__).parent and isinstance(item, pytest.Function):
            files[item.path.resolve()].append(item)
    if not files:
        return

    diagnostics = _check(set(files))
    for path, items in files.items():
        failures = _match(path, diagnostics[path])
        for item in items:
            item.stash[_FAILURES] = failures[item.originalname]


@pytest.hookimpl(tryfirst=True)
def pytest_pyfunc_call(pyfuncitem: pytest.Function) -> bool | None:
    if _FAILURES not in pyfuncitem.stash:
        return None
    if failures := pyfuncitem.stash[_FAILURES]:
        pytest.fail("\n".join(failures), pytrace=False)
    return True
