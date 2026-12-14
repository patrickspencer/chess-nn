# SPDX-License-Identifier: GPL-3.0-or-later
"""Human-suite metrics: move match, likelihood, illegal mass, outcome prediction.

Every predictor (model or baseline) hands back, for each test position, a
score per *legal* move (aligned with the legal-move cache), and optionally
normalised log-probabilities over the legal moves, the probability it put on
illegal moves, and win/draw/loss probabilities.

Per position:

- ``top{k}``: is the played move among the k best-scored legal moves. Ties
  count fractionally: if g legal moves score higher than the played move and
  t others score the same, the hit is ``clip((k - g) / (t + 1), 0, 1)``, the
  chance of a hit under a uniformly random tie-break. No noise, no seed, and
  the random baseline comes out at exactly k / (number of legal moves).
- ``nll_bits``: -log2 p(played move), p renormalised over the legal moves.
- ``illegal``: probability on illegal moves before that renormalisation.
- ``value_logloss`` (nats), ``value_brier`` (sum over W/D/L of squared error)
  and ``value_acc`` of the value head against the game result.

Aggregates are means over positions; confidence intervals come from a
bootstrap over *games* (positions of one game are not independent).
"""

import numpy as np

from chessnn.core import targets
from chessnn.data import records as R

TOP_K = (1, 3, 5)
METRICS = (
    "top1",
    "top3",
    "top5",
    "nll_bits",
    "illegal",
    "value_logloss",
    "value_brier",
    "value_acc",
)
CALIBRATION_BINS = 10


def per_position(legal: dict, pred: dict, recs: np.ndarray) -> dict[str, np.ndarray]:
    off = legal["offsets"]
    n = len(off) - 1
    counts = np.diff(off)
    scores = np.asarray(pred["scores"], dtype=np.float64)
    played_score = scores[legal["played"]]
    rep = np.repeat(played_score, counts)
    starts = off[:-1]
    greater = np.add.reduceat((scores > rep).astype(np.int64), starts)
    ties = np.add.reduceat((scores == rep).astype(np.int64), starts) - 1
    out = {f"top{k}": np.clip((k - greater) / (ties + 1), 0.0, 1.0) for k in TOP_K}
    nan = np.full(n, np.nan)
    logp = pred.get("logp")
    if logp is not None:
        logp = np.asarray(logp, dtype=np.float64)
        out["nll_bits"] = -logp[legal["played"]] / np.log(2)
        out["p_top"] = np.exp(np.maximum.reduceat(logp, starts))
    else:
        out["nll_bits"] = nan
        out["p_top"] = nan
    ill = pred.get("illegal")
    out["illegal"] = np.asarray(ill, dtype=np.float64) if ill is not None else nan
    v = pred.get("value")
    if v is not None:
        v = np.asarray(v, dtype=np.float64)
        wdl = targets.result_to_wdl_index(recs["result"])
        onehot = np.eye(3)[wdl]
        out["value_logloss"] = -np.log(np.clip(v[np.arange(n), wdl], 1e-12, 1))
        out["value_brier"] = ((v - onehot) ** 2).sum(1)
        out["value_acc"] = (v.argmax(1) == wdl).astype(np.float64)
    else:
        for k in ("value_logloss", "value_brier", "value_acc"):
            out[k] = nan
    return out


def slices(recs: np.ndarray, novel: np.ndarray) -> dict[str, np.ndarray]:
    """Named boolean masks over the test positions."""
    ply = recs["ply"].astype(np.int64)
    tc = recs["tc_class"]
    out = {
        "all": np.ones(len(recs), dtype=bool),
        "novel": novel,
        "seen_in_train": ~novel,
        "plies_0_19": ply < 20,
        "plies_20_59": (ply >= 20) & (ply < 60),
        "plies_60_plus": ply >= 60,
        "low_clock": (recs["flags"] & R.FLAG_LOW_CLOCK) > 0,
    }
    for i, name in enumerate(targets.TC_NAMES):
        m = tc == i
        if m.any():
            out[f"tc_{name}"] = m
    bucket = targets.rating_bucket(recs["mover_rating"]) * targets.RATING_BUCKET_WIDTH
    for b in np.unique(bucket):
        out[f"rating_{int(b)}"] = bucket == b
    return out


def calibration(pp: dict) -> dict | None:
    """Expected calibration error of the top move's probability (10 equal-width bins)."""
    p = pp["p_top"]
    if np.isnan(p).all():
        return None
    hit = pp["top1"]
    edges = np.linspace(0, 1, CALIBRATION_BINS + 1)
    idx = np.clip(np.digitize(p, edges) - 1, 0, CALIBRATION_BINS - 1)
    bins, ece = [], 0.0
    for b in range(CALIBRATION_BINS):
        m = idx == b
        if not m.any():
            continue
        conf, acc = float(p[m].mean()), float(hit[m].mean())
        ece += m.mean() * abs(conf - acc)
        bins.append({"lo": float(edges[b]), "n": int(m.sum()), "confidence": conf, "accuracy": acc})
    return {"ece": float(ece), "bins": bins}


def aggregate(
    pp: dict, masks: dict[str, np.ndarray], games: np.ndarray, n_boot: int, seed: int
) -> dict[str, dict]:
    """Mean of each metric on each slice, with a 95% bootstrap interval over games."""
    _, g = np.unique(games, return_inverse=True)
    n_games = int(g.max()) + 1
    present = [m for m in METRICS if not np.isnan(pp[m]).all()]
    names = list(masks)
    # per-game sums: columns (slice, metric) and per-game counts per slice
    sums = np.zeros((n_games, len(names) * len(present)))
    cnts = np.zeros((n_games, len(names)))
    for si, s in enumerate(names):
        m = masks[s]
        cnts[:, si] = np.bincount(g[m], minlength=n_games)
        for mi, k in enumerate(present):
            sums[:, si * len(present) + mi] = np.bincount(g[m], weights=pp[k][m], minlength=n_games)
    point_s = sums.sum(0)
    point_c = cnts.sum(0)
    rng = np.random.default_rng(seed)
    boot = np.empty((n_boot, sums.shape[1]))
    for start in range(0, n_boot, 100):
        b = min(100, n_boot - start)
        w = np.stack(
            [np.bincount(rng.integers(0, n_games, n_games), minlength=n_games) for _ in range(b)]
        ).astype(np.float64)
        bs, bc = w @ sums, w @ cnts
        boot[start : start + b] = bs / np.repeat(np.maximum(bc, 1), len(present), axis=1)
    lo, hi = np.percentile(boot, [2.5, 97.5], axis=0)
    out = {}
    for si, s in enumerate(names):
        row = {"positions": int(point_c[si]), "games": int((cnts[:, si] > 0).sum())}
        for mi, k in enumerate(present):
            j = si * len(present) + mi
            v = point_s[j] / point_c[si] if point_c[si] else float("nan")
            row[k] = {
                "value": round(float(v), 6),
                "ci95": [round(float(lo[j]), 6), round(float(hi[j]), 6)],
            }
        out[s] = row
    return out
