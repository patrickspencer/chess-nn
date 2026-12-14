# SPDX-License-Identifier: GPL-3.0-or-later
"""Where each architecture's code lives.

Architectures are folders under ``models/`` at the top of the repository
(``models/mlp/torch_model.py``, ``models/mlp/jax_model.py``). That folder is
not part of the installed ``chessnn`` package, so :func:`import_model` puts
the repository root on ``sys.path`` when it is not there already (pytest does
it through ``pythonpath``; the ``chessnn`` command needs it here).
"""

import importlib
import sys
from pathlib import Path
from types import ModuleType

REPO = Path(__file__).resolve().parents[3]

#: architecture -> the board view it reads (a function in chessnn.core.encoding)
ARCHITECTURES = {
    "mlp": "flat",
}

#: shape of one example in each view (see chessnn.core.encoding)
VIEW_SHAPES = {
    "flat": (781,),
    "planes": (19, 8, 8),
    "tokens": (64,),
}

FRAMEWORK_MODULES = {"torch": "torch_model", "jax": "jax_model"}


def models_dir() -> Path:
    return REPO / "models"


def ensure_repo_on_path() -> None:
    root = str(REPO)
    if root not in sys.path:
        sys.path.insert(0, root)


def import_model(arch: str, framework: str) -> ModuleType:
    """The module defining ``arch``'s network body for ``framework``."""
    if arch not in ARCHITECTURES:
        raise KeyError(f"unknown architecture {arch!r}; known: {sorted(ARCHITECTURES)}")
    ensure_repo_on_path()
    return importlib.import_module(f"models.{arch}.{FRAMEWORK_MODULES[framework]}")


def view(arch: str) -> str:
    return ARCHITECTURES[arch]


def input_shape(arch: str) -> tuple[int, ...]:
    return VIEW_SHAPES[view(arch)]
