# SPDX-License-Identifier: GPL-3.0-or-later
"""Deterministic batch loader over memory-mapped record shards.

Deliberately not ``torch.utils.data.DataLoader``: a plain NumPy generator, so
PyTorch (``torch.from_numpy``) and JAX (``jnp.asarray``) train on identical
batches. Given the same shards, seed and batch size it yields the same batches
in the same order every time, and it can resume from any (epoch, step).

Order within an epoch: shards in a seeded random order; within each shard,
records in a seeded random permutation; batches cut in that order, carrying
across shard boundaries. The last incomplete batch of an epoch is dropped
(a ragged batch would make JAX recompile).
"""

from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from chessnn.data.records import RECORD_DTYPE


def open_shards(paths: list[Path]) -> list[np.ndarray]:
    shards = []
    for p in paths:
        arr = np.load(p, mmap_mode="r")
        if arr.dtype != RECORD_DTYPE:
            raise ValueError(f"{p}: record dtype does not match rec-v1")
        shards.append(arr)
    return shards


@dataclass
class Position:
    epoch: int = 0
    step: int = 0  # batches already yielded in this epoch


class BatchLoader:
    def __init__(self, shard_paths: list[Path], batch_size: int, seed: int):
        self.paths = [Path(p) for p in shard_paths]
        self.shards = open_shards(self.paths)
        self.batch_size = batch_size
        self.seed = seed
        self.sizes = np.array([len(s) for s in self.shards], dtype=np.int64)
        self.total = int(self.sizes.sum())

    @property
    def batches_per_epoch(self) -> int:
        return self.total // self.batch_size

    def _epoch_order(self, epoch: int) -> list[tuple[int, np.ndarray]]:
        rng = np.random.default_rng([self.seed, epoch])
        order = rng.permutation(len(self.shards))
        return [(int(i), rng.permutation(int(self.sizes[i]))) for i in order]

    def epoch(self, epoch: int = 0, start_step: int = 0) -> Iterator[np.ndarray]:
        """Yield record batches of one epoch, starting after ``start_step`` batches."""
        bs = self.batch_size
        skip = start_step * bs
        pending: list[np.ndarray] = []
        pending_n = 0
        for shard_index, perm in self._epoch_order(epoch):
            if skip >= len(perm):
                skip -= len(perm)
                continue
            perm = perm[skip:]
            skip = 0
            shard = self.shards[shard_index]
            pos = 0
            while pos < len(perm):
                take = min(bs - pending_n, len(perm) - pos)
                idx = np.sort(perm[pos : pos + take])  # sorted gather is kinder to the page cache
                chunk = shard[idx]
                # restore the permuted order after the sorted gather
                chunk = chunk[np.argsort(np.argsort(perm[pos : pos + take]))]
                pending.append(chunk)
                pending_n += take
                pos += take
                if pending_n == bs:
                    yield np.concatenate(pending) if len(pending) > 1 else pending[0]
                    pending, pending_n = [], 0

    def __iter__(self) -> Iterator[np.ndarray]:
        epoch = 0
        while True:
            yield from self.epoch(epoch)
            epoch += 1
