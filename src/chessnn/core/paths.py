# SPDX-License-Identifier: GPL-3.0-or-later
"""Where data and runs live.

Both default to folders in the home directory, outside any synced folder,
and can be moved with environment variables:

- ``CHESSNN_DATA``: processed shards, test sets, caches (default ``~/chess-nn-data``)
- ``CHESSNN_RUNS``: training runs, logs, checkpoints (default ``~/chess-nn-runs``)
"""

import os
from pathlib import Path

DATA_ENV = "CHESSNN_DATA"
RUNS_ENV = "CHESSNN_RUNS"
DEFAULT_DATA = "~/chess-nn-data"
DEFAULT_RUNS = "~/chess-nn-runs"


def _resolve(env: str, default: str) -> Path:
    value = os.environ.get(env) or default
    return Path(value).expanduser().resolve()


def data_dir() -> Path:
    """Root folder for datasets (``$CHESSNN_DATA``)."""
    return _resolve(DATA_ENV, DEFAULT_DATA)


def runs_dir() -> Path:
    """Root folder for training runs (``$CHESSNN_RUNS``)."""
    return _resolve(RUNS_ENV, DEFAULT_RUNS)
