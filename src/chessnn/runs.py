# SPDX-License-Identifier: GPL-3.0-or-later
"""Run folders under ``$CHESSNN_RUNS`` (framework-neutral).

A training run writes to ``$CHESSNN_RUNS/<run-id>/``::

    config.json        the resolved RunConfig
    run.json           code commit, dataset manifest hash, versions, hardware
    metrics.jsonl      one JSON object per logging step and per validation
    tb/                TensorBoard events
    checkpoint.*       the latest resumable state (weights, optimizer, step)
    model.safetensors  final weights (written when the budget is reached)
    meta.json          what a published checkpoint carries (docs: weights)
"""

import hashlib
import json
import os
import platform
import subprocess
import sys
import time
from importlib import metadata
from pathlib import Path

from chessnn.core import encoding, moves, paths
from chessnn.core.config import RunConfig
from chessnn.data import records

REPO = Path(__file__).resolve().parents[2]


def new_run_id(cfg: RunConfig) -> str:
    stamp = time.strftime("%Y%m%d-%H%M%S")
    return f"{cfg.name}-{cfg.data}-seed{cfg.seed}-{stamp}"


def run_dir(run_id: str) -> Path:
    return paths.runs_dir() / run_id


def git_info(ignore: tuple[str, ...] = ()) -> dict:
    """Code commit, and whether the tree differs from it (outside ``ignore`` paths)."""

    def run(*args):
        r = subprocess.run(["git", *args], cwd=REPO, capture_output=True, text=True)
        return r.stdout.strip()

    excludes = [f":(exclude){p}" for p in ignore]
    status = run("status", "--porcelain", "--", ".", *excludes)
    return {"commit": run("rev-parse", "HEAD"), "dirty": bool(status)}


def hardware(device: str) -> dict:
    chip = platform.processor() or platform.machine()
    if sys.platform == "darwin":
        r = subprocess.run(
            ["sysctl", "-n", "machdep.cpu.brand_string"], capture_output=True, text=True
        )
        chip = r.stdout.strip() or chip
    return {"device": device, "chip": chip, "os": platform.system(), "cpus": os.cpu_count()}


def versions(framework_pkgs: tuple[str, ...]) -> dict:
    out = {
        "record": records.RECORD_VERSION,
        "encoding": encoding.ENCODING_VERSION,
        "moves": moves.MOVES_VERSION,
        "moves_sha256": moves.vocab_sha256(),
        "python": sys.version.split()[0],
    }
    for p in ("numpy", *framework_pkgs):
        out[p] = metadata.version(p)
    return out


def manifest_sha256(dataset_dir: Path) -> str:
    return hashlib.sha256((dataset_dir / "manifest.json").read_bytes()).hexdigest()


def write_json(path: Path, obj) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2) + "\n")
    tmp.replace(path)


class MetricsLog:
    """Append-only ``metrics.jsonl``."""

    def __init__(self, path: Path):
        self.path = path

    def write(self, **row) -> None:
        with self.path.open("a") as f:
            f.write(json.dumps(row) + "\n")

    def truncate_after(self, step: int) -> None:
        """Drop rows logged after ``step`` (they are repeated after a resume)."""
        rows = [r for r in self.read() if r["step"] <= step]
        tmp = self.path.with_suffix(".tmp")
        tmp.write_text("".join(json.dumps(r) + "\n" for r in rows))
        tmp.replace(self.path)

    def read(self) -> list[dict]:
        if not self.path.exists():
            return []
        return [json.loads(line) for line in self.path.read_text().splitlines() if line]
