"""Syntax gate: every module of the package and the tests parses with Python 3.11 grammar and starts with ``from __future__ import annotations``."""
from __future__ import annotations

import ast
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
SCAN_DIRS = ("tests", "acoustic_tracking")


def _files() -> list[Path]:
    out: list[Path] = []
    for d in SCAN_DIRS:
        base = ROOT / d
        if base.is_dir():
            out.extend(sorted(p for p in base.rglob("*.py") if "__pycache__" not in p.parts))
    return out


def _has_future_annotations_first(tree: ast.Module) -> bool:
    body = list(tree.body)
    if body and isinstance(body[0], ast.Expr) and isinstance(
            getattr(body[0], "value", None), ast.Constant) and isinstance(body[0].value.value, str):
        body = body[1:]
    if not body:
        return True
    first = body[0]
    return (isinstance(first, ast.ImportFrom) and first.module == "__future__"
            and any(a.name == "annotations" for a in first.names))


@pytest.mark.parametrize("path", _files(), ids=lambda p: str(p.relative_to(ROOT)))
def test_py311_syntax_and_future_import(path: Path) -> None:
    src = path.read_text(encoding="utf-8")
    tree = ast.parse(src, filename=str(path), feature_version=(3, 11))
    if src.strip():
        assert _has_future_annotations_first(tree), (
            f"{path.relative_to(ROOT)}: first statement after the docstring must be "
            "'from __future__ import annotations'")


def test_scan_finds_files() -> None:
    assert _files(), "syntax gate scanned no files"
