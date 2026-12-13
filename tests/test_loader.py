# SPDX-License-Identifier: GPL-3.0-or-later
"""The deterministic batch loader."""

import numpy as np

from chessnn.data import records
from chessnn.data.loader import BatchLoader


def make_shards(tmp_path, sizes):
    paths, start = [], 0
    for i, n in enumerate(sizes):
        rec = records.empty(n)
        rec["game_hash"] = np.arange(start, start + n, dtype=np.uint64)
        start += n
        p = tmp_path / f"shard-{i:03d}.npy"
        np.save(p, rec)
        paths.append(p)
    return paths


def ids(batches):
    return [b["game_hash"].tolist() for b in batches]


def test_deterministic_and_complete(tmp_path):
    paths = make_shards(tmp_path, [37, 50, 13])
    a = ids(BatchLoader(paths, 8, seed=5).epoch(0))
    b = ids(BatchLoader(paths, 8, seed=5).epoch(0))
    assert a == b
    assert len(a) == 100 // 8
    flat = [x for batch in a for x in batch]
    assert len(set(flat)) == len(flat) == 96  # no repeats, last ragged batch dropped
    assert ids(BatchLoader(paths, 8, seed=6).epoch(0)) != a
    assert ids(BatchLoader(paths, 8, seed=5).epoch(1)) != a


def test_resume_mid_epoch(tmp_path):
    paths = make_shards(tmp_path, [37, 50, 13])
    loader = BatchLoader(paths, 8, seed=5)
    full = ids(loader.epoch(2))
    for start in (0, 1, 4, 6, 11):
        assert ids(loader.epoch(2, start_step=start)) == full[start:]


def test_shuffles_within_shard(tmp_path):
    paths = make_shards(tmp_path, [64])
    batch = next(BatchLoader(paths, 64, seed=0).epoch(0))
    assert sorted(batch["game_hash"].tolist()) == list(range(64))
    assert batch["game_hash"].tolist() != list(range(64))
