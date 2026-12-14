# SPDX-License-Identifier: GPL-3.0-or-later
"""core/, data/ and dataprep/ must not import a deep-learning framework.

This is the hinge of the design: both frameworks train on batches produced by
the same NumPy code. The rule is checked twice, by ruff (TID251) and here, by
parsing every file so that imports inside functions are caught too.
"""

import ast
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src" / "chessnn"
NEUTRAL_DIRS = [SRC / "core", SRC / "data", ROOT / "dataprep"]
# shared run plumbing outside those folders, also used by both frameworks
NEUTRAL_FILES = [SRC / "live.py", SRC / "runs.py", SRC / "train_panel.py"]
FORBIDDEN = {"torch", "jax", "jaxlib", "equinox", "optax", "flax"}


def _imported_roots(tree: ast.AST) -> set[str]:
    roots = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            roots.update(alias.name.split(".")[0] for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module and node.level == 0:
            roots.add(node.module.split(".")[0])
    return roots


def _neutral_files() -> list[Path]:
    return sorted([p for d in NEUTRAL_DIRS for p in d.rglob("*.py")] + NEUTRAL_FILES)


def test_neutral_packages_exist() -> None:
    assert _neutral_files(), "expected Python files under core/, data/ and dataprep/"


@pytest.mark.parametrize("path", _neutral_files(), ids=lambda p: str(p.relative_to(ROOT)))
def test_no_framework_imports(path: Path) -> None:
    tree = ast.parse(path.read_text(), filename=str(path))
    bad = _imported_roots(tree) & FORBIDDEN
    assert not bad, f"{path.relative_to(ROOT)} imports {sorted(bad)}"


def test_detector_catches_forbidden_import() -> None:
    tree = ast.parse("def f():\n    import torch.nn as nn\nfrom jax import numpy\n")
    assert _imported_roots(tree) & FORBIDDEN == {"torch", "jax"}
