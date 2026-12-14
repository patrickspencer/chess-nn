# SPDX-License-Identifier: GPL-3.0-or-later
"""One predictor + one suite -> one results JSON in ``bench/results/<testset>/``.

Results are append-only: an existing file is never overwritten (``--force``
only for a file not yet committed, at your own risk).
"""

import json
import time
import tomllib
from pathlib import Path

import numpy as np

from bench import baselines, legal
from bench.metrics import human
from chessnn import runs
from chessnn.core import paths
from chessnn.data.loader import open_shards

BENCH = Path(__file__).resolve().parent
RESULTS = BENCH / "results"


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def load_suite(name: str) -> dict:
    return tomllib.loads((BENCH / "suites" / f"{name}.toml").read_text())


def load_testset(name: str) -> tuple[np.ndarray, str]:
    d = paths.data_dir() / "testsets" / name
    shards = sorted((d / "test").glob("shard-*.npy"))
    if not shards:
        raise FileNotFoundError(f"test set {name} not found in {d}; run make data-small")
    recs = np.concatenate([np.asarray(s) for s in open_shards(shards)])
    return recs, runs.manifest_sha256(d)


def novel_mask(dataset: str, recs: np.ndarray) -> np.ndarray:
    seen = np.load(paths.data_dir() / "datasets" / dataset / "train_pos_hashes.npy")
    return ~np.isin(recs["pos_hash"], seen)


def result_path(testset: str, entry_id: str, limit: int | None = None) -> Path:
    if limit:  # trial runs on part of the test set never go into the record
        return BENCH.parent / "build" / "bench" / testset / f"{entry_id}-first{limit}.json"
    return RESULTS / testset / f"{entry_id}.json"


def evaluate(suite: dict, recs, legal_moves, pred, novel) -> dict:
    pp = human.per_position(legal_moves, pred, recs)
    masks = human.slices(recs, novel)
    return {
        "slices": human.aggregate(pp, masks, recs["game_hash"], suite["bootstrap"], suite["seed"]),
        "calibration": human.calibration(pp),
    }


def run(
    suite_name: str,
    *,
    baseline: str | None = None,
    run_id: str | None = None,
    entry_id: str | None = None,
    device: str = "cpu",
    force: bool = False,
    limit: int | None = None,
) -> Path:
    suite = load_suite(suite_name)
    testset = suite["testset"]
    if baseline:
        entry_id = f"baseline-{baseline}"
    elif not entry_id:
        raise ValueError(
            "a model result needs --id (its weights id, for example mlp-human-s-pt-v1)"
        )
    out = result_path(testset, entry_id, limit)
    if out.exists() and not force:
        raise FileExistsError(f"{out} exists; results are append-only")

    recs, ts_sha = load_testset(testset)
    if limit:
        recs = recs[:limit]
    log(f"{testset}: {len(recs):,} positions")
    lm = legal.load(testset, ts_sha, recs, limit, log)
    novel = novel_mask(suite["novel_reference"], recs)
    log(f"novel positions (not in {suite['novel_reference']} train): {novel.mean():.1%}")

    entry: dict = {"id": entry_id}
    t0 = time.time()
    if baseline:
        fn, kw = baselines.get(baseline)
        pred = fn(lm, recs, log=log, **kw)
        entry.update(kind="baseline", name=baseline, params=0)
    else:
        from bench import models

        rd = runs.run_dir(run_id)
        meta = json.loads((rd / "meta.json").read_text())
        cfg, model = models.load_torch(rd, device)
        log(f"{run_id}: predicting on {device}")
        pred = models.predict_torch(model, cfg, lm, recs, device)
        entry.update(
            kind="model",
            run_id=run_id,
            architecture=meta["architecture"],
            variant=meta["variant"],
            size=meta["size"],
            framework=meta["framework"],
            params=meta["params"],
            seed=meta["seed"],
            track={
                "variant": meta["variant"],
                "data": meta["dataset"]["name"],
                "positions": meta["positions_seen"],
            },
            weights_sha256=meta["weights_sha256"],
            code=meta["code"],
        )
        log("timing CPU inference")
        entry["inference"] = models.inference_speed(model, cfg, recs)
    log(
        f"predicted in {time.time() - t0:.0f} s;"
        f" scoring with {suite['bootstrap']} bootstrap resamples"
    )
    result = {
        "suite": suite["name"],
        "testset": testset,
        "testset_manifest_sha256": ts_sha,
        "positions": int(len(recs)),
        "novel_reference": suite["novel_reference"],
        "entry": entry,
        **evaluate(suite, recs, lm, pred, novel),
        # results and generated tables are the bench's own output, not code
        "bench_code": runs.git_info(ignore=("bench/results", "docs/generated")),
        "created": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
    }
    if limit:
        result["limit"] = limit
    out.parent.mkdir(parents=True, exist_ok=True)
    runs.write_json(out, result)
    a = result["slices"]["all"]
    log(f"top-1 {100 * a['top1']['value']:.2f}%  -> {out}")
    return out
