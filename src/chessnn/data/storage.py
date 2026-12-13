# SPDX-License-Identifier: GPL-3.0-or-later
"""Disk use of the data folder, against the cap (15 GB by default)."""

import os
from pathlib import Path

from chessnn.core.paths import data_dir

DEFAULT_CAP_GB = 15.0


def cap_gb() -> float:
    return float(os.environ.get("CHESSNN_DATA_CAP_GB", DEFAULT_CAP_GB))


def disk_usage(path: Path) -> int:
    """Bytes used by the regular files under ``path`` (symlinks not followed)."""
    total = 0
    for root, _, files in os.walk(path):
        for f in files:
            fp = Path(root) / f
            if not fp.is_symlink():
                total += fp.stat().st_size
    return total


def usage_report() -> tuple[list[tuple[str, int]], int]:
    """(name, bytes) for each dataset and test set, and the total of the data folder."""
    root = data_dir()
    rows = []
    for sub in ("datasets", "testsets"):
        for d in sorted((root / sub).glob("*")) if (root / sub).exists() else []:
            if d.is_dir():
                rows.append((f"{sub}/{d.name}", disk_usage(d)))
    total = disk_usage(root) if root.exists() else 0
    return rows, total


def check_cap() -> None:
    """Raise if the data folder is over the cap."""
    _, total = usage_report()
    if total / 1e9 > cap_gb():
        raise RuntimeError(
            f"{data_dir()} uses {total / 1e9:.1f} GB, over the {cap_gb():.0f} GB cap"
            " (set by CHESSNN_DATA_CAP_GB)"
        )
