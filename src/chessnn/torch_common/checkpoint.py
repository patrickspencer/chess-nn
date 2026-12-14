# SPDX-License-Identifier: GPL-3.0-or-later
"""Checkpoint I/O for PyTorch runs.

Two kinds of file:

- ``checkpoint.pt``: the resumable training state (weights, optimizer,
  scheduler, step, positions, validation history, RNG state). Written
  atomically, so a crash mid-write leaves the previous one intact. It is a
  pickle and stays local; it is never published.
- ``model.safetensors``: the final weights only, the format published
  checkpoints use (docs: weights). Loadable without running any pickle.
"""

import hashlib
from pathlib import Path

import torch
from safetensors.torch import load_file, save_file
from torch import nn

CHECKPOINT = "checkpoint.pt"
WEIGHTS = "model.safetensors"


def save_state(run_dir: Path, state: dict) -> None:
    path = run_dir / CHECKPOINT
    tmp = path.with_suffix(".pt.tmp")
    torch.save(state, tmp)
    tmp.replace(path)


def load_state(run_dir: Path) -> dict | None:
    path = run_dir / CHECKPOINT
    if not path.exists():
        return None
    return torch.load(path, map_location="cpu", weights_only=False)


def save_weights(model: nn.Module, path: Path) -> str:
    """Write the state dict as safetensors; return the file's sha256."""
    tensors = {k: v.detach().to("cpu").contiguous() for k, v in model.state_dict().items()}
    tmp = path.with_suffix(".tmp")
    save_file(tensors, str(tmp), metadata={"format": "pt"})
    tmp.replace(path)
    return sha256_file(path)


def load_weights(model: nn.Module, path: Path) -> None:
    model.load_state_dict(load_file(str(path)))


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()
