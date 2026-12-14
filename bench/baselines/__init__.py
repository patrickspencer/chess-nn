# SPDX-License-Identifier: GPL-3.0-or-later
"""Baselines in every table (plan, section 8.2).

- ``random``: a uniformly random legal move.
- ``freq-<dataset>``: the move most often played in this exact position in
  the dataset's train split; add-one smoothing over the legal moves gives its
  probabilities, so a position never seen in training gets the uniform
  distribution, that is, a random move.
- ``material``: a one-ply material counter: takes the legal move that wins
  the most material (captures and promotions), ties broken at random. It
  gives a ranking but no probabilities, so its likelihood is not reported.

None of them puts probability on illegal moves or predicts the result.
"""

import numpy as np

from chessnn.core import paths
from chessnn.data.loader import open_shards

NAMES = ("random", "freq-small-v1", "material")


def random(legal: dict, recs: np.ndarray, **_) -> dict:
    counts = np.diff(legal["offsets"])
    logp = -np.log(np.repeat(counts, counts).astype(np.float64))
    return {"scores": np.zeros(len(legal["moves"])), "logp": logp, "illegal": np.zeros(len(recs))}


def material(legal: dict, recs: np.ndarray, **_) -> dict:
    return {"scores": legal["gain"].astype(np.float64), "illegal": np.zeros(len(recs))}


def move_counts(dataset: str, legal: dict, recs: np.ndarray, log=print) -> np.ndarray:
    """How often each legal move of each test position was played in ``dataset``'s train split."""
    test_hashes = np.unique(recs["pos_hash"])
    keys = []
    shards = sorted((paths.data_dir() / "datasets" / dataset / "train").glob("shard-*.npy"))
    if not shards:
        raise FileNotFoundError(f"no train shards for {dataset}")
    for shard in open_shards(shards):
        h = np.asarray(shard["pos_hash"])
        m = np.isin(h, test_hashes)
        idx = np.searchsorted(test_hashes, h[m])
        keys.append(idx.astype(np.int64) * 4096 + shard["move"][m].astype(np.int64))
    log(f"{dataset}: {sum(len(k) for k in keys):,} train positions match a test position")
    uniq, cnt = np.unique(np.concatenate(keys), return_counts=True)
    counts = np.diff(legal["offsets"])
    pos = np.searchsorted(test_hashes, recs["pos_hash"])
    q = np.repeat(pos.astype(np.int64), counts) * 4096 + legal["moves"].astype(np.int64)
    j = np.clip(np.searchsorted(uniq, q), 0, len(uniq) - 1)
    return np.where(uniq[j] == q, cnt[j], 0)


def frequency(legal: dict, recs: np.ndarray, dataset: str = "small-v1", log=print, **_) -> dict:
    c = move_counts(dataset, legal, recs, log).astype(np.float64)
    off = legal["offsets"]
    counts = np.diff(off)
    total = np.add.reduceat(c, off[:-1])
    denom = np.repeat(total + counts, counts)
    return {"scores": c, "logp": np.log((c + 1) / denom), "illegal": np.zeros(len(recs))}


def get(name: str):
    if name == "random":
        return random, {}
    if name == "material":
        return material, {}
    if name.startswith("freq-"):
        return frequency, {"dataset": name.removeprefix("freq-")}
    raise KeyError(f"unknown baseline {name!r}; known: {NAMES}")
