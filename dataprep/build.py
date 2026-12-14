# SPDX-License-Identifier: GPL-3.0-or-later
"""Build a dataset from a recipe: fetch -> prefilter -> balance -> parse -> split -> shuffle.

A recipe (``dataprep/recipes/<name>.toml``) names its months, how many zstd
frames to read from each, the filters, how many games to keep, and the test
set it is paired with. The build is resumable: each month's parsed records go
to ``<output>/.work/`` and are reused if the recipe has not changed, so an
interrupted download does not start over. The work folder is deleted after a
successful build unless ``--keep-work`` is given. ``--fresh`` deletes the
output first and starts from nothing.

Output, under ``$CHESSNN_DATA``::

    datasets/<name>/train/shard-00000.npy ...    rec-v1 records, pre-shuffled
    datasets/<name>/val/shard-00000.npy ...
    datasets/<name>/games.parquet                one row per game (hashes, no names)
    datasets/<name>/train_pos_hashes.npy         sorted unique position hashes of train
    datasets/<name>/manifest.json
    testsets/<name>/...                          the same layout, split "test"
"""

import hashlib
import heapq
import json
import shutil
import subprocess
import sys
import time
import tomllib
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from importlib import metadata
from multiprocessing import get_context
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from chessnn.core import encoding, moves
from chessnn.core.paths import data_dir
from chessnn.core.targets import TC_NAMES
from chessnn.data import manifest as M
from chessnn.data import records as R
from chessnn.data import storage
from dataprep import fetch, prefilter, progress, split
from dataprep.parse_games import GAME_COLUMNS, GameInput, parse_chunk
from dataprep.shuffle import write_shards

RECIPES = Path(__file__).parent / "recipes"
REPO = Path(__file__).resolve().parents[1]
PARSE_CHUNK = 250


def log(msg: str) -> None:
    progress.current.log(f"[{time.strftime('%H:%M:%S')}] {msg}")


# --- recipes ------------------------------------------------------------------


@dataclass
class SplitSpec:
    name: str
    months: list[str] = field(default_factory=list)
    frames_per_month: int = 0
    games_per_month: int = 0  # balanced target; 0 = keep every game


@dataclass
class Recipe:
    name: str
    kind: str  # "dataset" or "testset"
    source: str  # "slices" (multi-frame months), "whole" (whole remote files), "local" (a file)
    seed: int
    shard_records: int
    frames_per_slice: int
    filters: prefilter.Filters
    balance: bool
    splits: list[SplitSpec]
    hash_splits: dict[str, int]  # for source "whole"/"local": split by game-id hash
    whole_months: list[str]
    local_path: str | None
    testset: str | None
    text: str  # the TOML itself, for the manifest and the work-cache key

    @property
    def out_dir(self) -> Path:
        sub = "testsets" if self.kind == "testset" else "datasets"
        return data_dir() / sub / self.name

    @property
    def key(self) -> str:
        return hashlib.sha256(self.text.encode()).hexdigest()[:16]


def load_recipe(name_or_path: str) -> Recipe:
    path = Path(name_or_path)
    if not path.exists():
        path = RECIPES / f"{name_or_path}.toml"
    text = path.read_text()
    d = tomllib.loads(text)
    return Recipe(
        name=d["name"],
        kind=d.get("kind", "dataset"),
        source=d["source"],
        seed=d.get("seed", 1),
        shard_records=d.get("shard_records", 1_000_000),
        frames_per_slice=d.get("frames_per_slice", 3),
        filters=prefilter.Filters.from_dict(d.get("filters", {})),
        balance=d.get("balance", True),
        splits=[SplitSpec(**s) for s in d.get("splits", [])],
        hash_splits=d.get("hash_splits", {}),
        whole_months=d.get("whole_months", []),
        local_path=d.get("local_path"),
        testset=d.get("testset"),
        text=text,
    )


# --- selection ----------------------------------------------------------------


class Balancer:
    """Keep, per average-rating bucket, the ``cap`` games with the smallest game hash.

    Smallest-hash selection is deterministic and independent of the order
    slices arrive in, and a uniform sample of the games seen.
    """

    def __init__(self, flt: prefilter.Filters, total: int):
        self.edges = prefilter.rating_buckets(flt)
        self.cap = max(1, total // len(self.edges)) if total else None
        self.heaps: dict[int, list] = defaultdict(list)
        self.seen: Counter = Counter()

    def bucket(self, g: prefilter.Game) -> int:
        return int(self.edges[np.searchsorted(self.edges, g.avg_rating, side="right") - 1])

    def offer(self, g: prefilter.Game) -> None:
        b = self.bucket(g)
        self.seen[b] += 1
        h = R.string_hash64(g.game_id)
        item = (-h, g.game_id, to_input(g))
        heap = self.heaps[b]
        if self.cap is None or len(heap) < self.cap:
            heapq.heappush(heap, item)
        elif -h > heap[0][0]:
            heapq.heapreplace(heap, item)

    def selected(self) -> list[GameInput]:
        out = [item for heap in self.heaps.values() for item in heap]
        out.sort(key=lambda it: -it[0])  # by game hash: a fixed order for parsing
        return [it[2] for it in out]

    def counts(self) -> dict:
        return {
            "per_bucket_cap": self.cap,
            "seen_per_bucket": {str(k): v for k, v in sorted(self.seen.items())},
            "kept_per_bucket": {str(k): len(v) for k, v in sorted(self.heaps.items())},
        }


def to_input(g: prefilter.Game) -> GameInput:
    return GameInput(
        movetext=g.movetext,
        game_id=g.game_id,
        white=g.headers.get("White", ""),
        black=g.headers.get("Black", ""),
        white_rating=g.white_rating,
        black_rating=g.black_rating,
        tc_base=g.tc_base,
        tc_inc=g.tc_inc,
        tc_class=g.tc_class,
        result=g.result,
    )


# --- parsing --------------------------------------------------------------------


def parse_games(games: list[GameInput], min_plies: int, workers: int):
    """Replay games in a process pool; results in input order.

    Reports each finished chunk to the progress panel.
    """
    progress.current.start_parse(len(games))
    chunks = [games[i : i + PARSE_CHUNK] for i in range(0, len(games), PARSE_CHUNK)]
    recs, rows, dropped = [], {k: [] for k in GAME_COLUMNS}, Counter()
    if workers <= 1 or len(chunks) <= 1:
        results = (parse_chunk(c, min_plies) for c in chunks)
        pool = None
    else:
        pool = get_context("spawn").Pool(workers)
        results = pool.imap(_parse_star, [(c, min_plies) for c in chunks])
    try:
        for r, rw, d in results:
            progress.current.parse_step(len(rw["game_hash"]) + sum(d.values()), len(r), d)
            recs.append(r)
            for k in GAME_COLUMNS:
                rows[k].extend(rw[k])
            dropped.update(d)
    finally:
        if pool is not None:
            pool.close()
            pool.join()
    return (np.concatenate(recs) if recs else R.empty(0)), rows, dropped


def _parse_star(args):
    return parse_chunk(*args)


# --- one month (or one file) into the work folder ------------------------------


def work_paths(work: Path, split_name: str, label: str) -> tuple[Path, Path, Path]:
    stem = work / f"{split_name}-{label}"
    return stem.with_suffix(".npy"), stem.with_suffix(".games.parquet"), stem.with_suffix(".json")


_COLUMN_TYPES = {
    "game_hash": pa.uint64(),
    "game_id": pa.string(),
    "white_hash": pa.uint32(),
    "black_hash": pa.uint32(),
    "white_rating": pa.int16(),
    "black_rating": pa.int16(),
    "tc_base": pa.int32(),
    "tc_inc": pa.int16(),
    "tc_class": pa.int8(),
    "result": pa.int8(),
    "plies": pa.int16(),
    "has_clock": pa.bool_(),
    "has_eval": pa.bool_(),
    "month": pa.string(),
    "split": pa.string(),
}


def games_table(rows: dict) -> pa.Table:
    """The game table with fixed column types (game_hash is an unsigned 64-bit value)."""
    return pa.table({k: pa.array(v, type=_COLUMN_TYPES[k]) for k, v in rows.items()})


def save_work(work: Path, split_name: str, label: str, recs, rows, info: dict) -> None:
    npy, games, meta = work_paths(work, split_name, label)
    np.save(npy, recs)
    pq.write_table(games_table(rows), games)
    meta.write_text(json.dumps(info, indent=2) + "\n")  # written last: marks the month complete


def load_work(work: Path, split_name: str, label: str, key: str):
    npy, games, meta = work_paths(work, split_name, label)
    if not meta.exists():
        return None
    info = json.loads(meta.read_text())
    if info.get("recipe_key") != key:
        return None
    return np.load(npy), pq.read_table(games).to_pydict(), info


def build_month(rc: Recipe, sp: SplitSpec, month: str, workers: int, cache: Path | None):
    """Fetch frame slices spread over a month, filter, balance and parse them."""
    url = fetch.month_url(month)
    n_slices = max(1, -(-sp.frames_per_month // rc.frames_per_slice))
    with fetch.client() as cl:
        remote = fetch.head(cl, url)
    offsets = fetch.slice_offsets(remote.size, n_slices)
    log(f"{sp.name} {month}: {remote.size / 1e9:.1f} GB, {n_slices} slices")
    progress.current.start_unit(f"{sp.name} {month}", n_slices)
    counts = prefilter.Counts()
    bal = Balancer(rc.filters, sp.games_per_month if rc.balance else 0)
    slices = []
    t0 = time.time()
    compressed = 0

    def get(off):
        with fetch.client() as cl:
            return fetch.fetch_frames(
                cl, url, off, rc.frames_per_slice, cache, progress=progress.current
            )

    with ThreadPoolExecutor(max_workers=2) as pool:  # Lichess throttles more connections
        for i, sl in enumerate(pool.map(get, offsets)):
            compressed += sl.end - sl.start
            slices.append(sl.describe())
            for raw in prefilter.split_games(sl.data, whole=False):
                g = prefilter.check(raw, rc.filters, counts)
                if g is not None:
                    bal.offer(g)
            progress.current.slice_done(i + 1, counts, bal if rc.balance else None)
            if (i + 1) % 5 == 0 or i + 1 == n_slices:
                rate = compressed / max(1e-9, time.time() - t0) / 1e6
                log(f"  {i + 1}/{n_slices} slices, {compressed / 1e6:.0f} MB at {rate:.2f} MB/s, "
                    f"{counts.seen} games seen, {counts.kept} pass filters")  # fmt: skip
    if len({s["start"] for s in slices}) != len(slices):
        raise RuntimeError(f"{month}: overlapping slices; lower frames_per_month")
    selected = bal.selected()
    t1 = time.time()
    recs, rows, dropped = parse_games(selected, rc.filters.min_plies, workers)
    n_games = len(rows["game_hash"])
    log(f"  parsed {n_games} games -> {len(recs)} positions in {time.time() - t1:.0f} s")
    info = {
        "recipe_key": rc.key,
        "month": month,
        "source": {
            "url": url,
            "content_length": remote.size,
            "last_modified": remote.last_modified,
            "slices": slices,
            "compressed_bytes": compressed,
        },
        "prefilter": counts.as_dict(),
        "balance": bal.counts(),
        "parse_dropped": dict(dropped),
        "games": len(rows["game_hash"]),
        "positions": int(len(recs)),
        "seconds": round(time.time() - t0, 1),
    }
    return recs, rows, info


def build_whole(rc: Recipe, label: str, text: bytes, source: dict, workers: int):
    """A whole file (``tiny``, ``fixture``): filter everything, split by game hash."""
    counts = prefilter.Counts()
    progress.current.start_unit(label)
    per_split: dict[str, list[GameInput]] = defaultdict(list)
    for raw in prefilter.split_games(text, whole=True):
        g = prefilter.check(raw, rc.filters, counts)
        if g is not None:
            per_split[split.hash_split(g.game_id, rc.hash_splits)].append(to_input(g))
    progress.current.slice_done(0, counts)
    out = {}
    for name in rc.hash_splits:
        games = sorted(per_split[name], key=lambda g: R.string_hash64(g.game_id))
        recs, rows, dropped = parse_games(games, rc.filters.min_plies, workers)
        out[name] = (
            recs,
            rows,
            {
                "recipe_key": rc.key,
                "month": label,
                "source": source,
                "prefilter": counts.as_dict(),
                "parse_dropped": dict(dropped),
                "games": len(rows["game_hash"]),
                "positions": int(len(recs)),
            },
        )
    return out


# --- assembling -------------------------------------------------------------------


def git_commit() -> dict:
    def run(*args):
        return subprocess.run(
            ["git", *args], cwd=REPO, capture_output=True, text=True
        ).stdout.strip()

    return {"commit": run("rev-parse", "HEAD"), "dirty": bool(run("status", "--porcelain"))}


def versions() -> dict:
    pkgs = ("chess", "numpy", "zstandard", "pyarrow", "httpx")
    return {
        "record": R.RECORD_VERSION,
        "record_size": R.RECORD_SIZE,
        "encoding": encoding.ENCODING_VERSION,
        "moves": moves.MOVES_VERSION,
        "moves_sha256": moves.vocab_sha256(),
        "python": sys.version.split()[0],
        **{p: metadata.version(p) for p in pkgs},
    }


def summarise(recs: np.ndarray, rows: dict) -> dict:
    """Counts for the manifest: games and positions per rating bucket and time control."""
    avg = (np.asarray(rows["white_rating"]) + np.asarray(rows["black_rating"])) // 2
    game_bucket = Counter(int(b) for b in (avg // 100) * 100)
    pos_bucket = Counter(int(b) for b in (recs["mover_rating"] // 100) * 100)
    tc = Counter(TC_NAMES[c] for c in rows["tc_class"])
    return {
        "games": len(rows["game_hash"]),
        "positions": int(len(recs)),
        "games_per_avg_rating_bucket": {str(k): v for k, v in sorted(game_bucket.items())},
        "positions_per_mover_rating_bucket": {str(k): v for k, v in sorted(pos_bucket.items())},
        "games_per_time_control": dict(sorted(tc.items())),
        "games_with_clock": int(np.sum(rows["has_clock"])),
        "games_with_eval": int(np.sum(rows["has_eval"])),
        "positions_flagged_low_clock": int(np.sum(recs["flags"] & R.FLAG_LOW_CLOCK > 0)),
        "positions_flagged_opening": int(np.sum(recs["flags"] & R.FLAG_OPENING > 0)),
    }


def build(
    rc: Recipe,
    workers: int,
    fresh: bool = False,
    cache: Path | None = None,
    keep_work: bool = False,
) -> Path:
    out = rc.out_dir
    if rc.kind == "testset" and (out / M.MANIFEST_NAME).exists():
        problems = M.verify_files(out)
        if problems:
            raise RuntimeError(f"frozen test set {rc.name} fails verification: {problems[:5]}")
        log(f"test set {rc.name} exists and verifies; not rebuilt (test sets are frozen)")
        return out
    if fresh and out.exists():
        log(f"--fresh: removing {out}")
        shutil.rmtree(out)
    work = out / ".work"
    work.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    code = git_commit()  # the code that runs is the code at the start
    n_units = sum(len(sp.months) for sp in rc.splits) if rc.source == "slices" else 1
    progress.current.reset(rc.name, n_units)
    storage.check_cap()

    # 1. every (split, month) into the work folder
    parts: dict[str, list] = defaultdict(list)  # split -> [(recs, rows, info)]
    if rc.source == "slices":
        for sp in rc.splits:
            for month in sp.months:
                got = load_work(work, sp.name, month, rc.key)
                if got is None:
                    got = build_month(rc, sp, month, workers, cache)
                    save_work(work, sp.name, month, *got)
                    storage.check_cap()
                else:
                    log(f"{sp.name} {month}: reusing parsed work ({got[2]['positions']} positions)")
                progress.current.end_unit(len(got[0]))
                parts[sp.name].append(got)
    else:
        label = rc.local_path or ",".join(rc.whole_months)
        cached = {n: load_work(work, n, "whole", rc.key) for n in rc.hash_splits}
        if all(v is not None for v in cached.values()):
            log("reusing parsed work")
            for n, v in cached.items():
                parts[n].append(v)
        else:
            text, source = read_whole_source(rc, cache)
            for n, got in build_whole(rc, label, text, source, workers).items():
                save_work(work, n, "whole", *got)
                parts[n].append(got)
        progress.current.end_unit(sum(len(it[0]) for its in parts.values() for it in its))

    # 2. leak assertions, then shuffle and write each split
    split_months = {sp.name: sp.months for sp in rc.splits}
    game_hashes = {}
    split_rows = {}
    split_recs = {}
    for name, items in parts.items():
        recs = np.concatenate([it[0] for it in items])
        rows = {k: [v for it in items for v in it[1][k]] for k in GAME_COLUMNS}
        rows["month"] = [it[2]["month"] for it in items for _ in it[1]["game_hash"]]
        split_recs[name], split_rows[name] = recs, rows
        game_hashes[name] = np.asarray(rows["game_hash"], dtype=np.uint64)
        split.assert_records_match_games(recs["game_hash"], game_hashes[name], name)

    test_dir = None
    if rc.testset:
        test_dir = data_dir() / "testsets" / rc.testset
        test_rc = load_recipe(f"testset-{rc.testset}")
        if not (test_dir / M.MANIFEST_NAME).exists():
            raise RuntimeError(
                f"build the test set first: python -m dataprep build testset-{rc.testset}"
            )
        test_games = pq.read_table(test_dir / "games.parquet", columns=["game_hash"])
        game_hashes["test"] = test_games["game_hash"].to_numpy().astype(np.uint64)
        split_months["test"] = [m for sp in test_rc.splits for m in sp.months]
    split.assert_months(split_months, "test" if "test" in split_months else None)
    split.assert_disjoint_games(game_hashes)
    log("leak assertions passed: months disjoint, test month latest, no game in two splits")

    files = []
    split_summary = {}
    all_rows = defaultdict(list)
    progress.current.start_write(
        sum(max(1, -(-len(r) // rc.shard_records)) for r in split_recs.values())
    )
    for i, (name, recs) in enumerate(sorted(split_recs.items())):
        files += write_shards(
            recs,
            out / name,
            seed=rc.seed * 1000 + i,
            shard_records=rc.shard_records,
            on_shard=progress.current.shard_done,
        )
        split_summary[name] = summarise(recs, split_rows[name])
        for k, v in split_rows[name].items():
            all_rows[k].extend(v)
        all_rows["split"].extend([name] * len(split_rows[name]["game_hash"]))
        log(f"{name}: {len(recs)} positions in {-(-len(recs) // rc.shard_records)} shards")
    pq.write_table(games_table(dict(all_rows)), out / "games.parquet")
    files.append({"path": "games.parquet", "sha256": M.sha256_file(out / "games.parquet")})
    if "train" in split_recs:
        pos = np.unique(split_recs["train"]["pos_hash"])
        np.save(out / "train_pos_hashes.npy", pos)
        files.append(
            {"path": "train_pos_hashes.npy", "sha256": M.sha256_file(out / "train_pos_hashes.npy")}
        )

    infos = {name: [it[2] for it in items] for name, items in parts.items()}
    manifest = {
        "name": rc.name,
        "kind": rc.kind,
        "license": "CC0-1.0 (derived from the Lichess open database, CC0)",
        "built": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "build_seconds": round(time.time() - t0, 1),
        "code": code,
        "versions": versions(),
        "recipe": tomllib.loads(rc.text),
        "testset": rc.testset,
        "splits": split_summary,
        "sources": infos,
        "leak_checks": {
            "months_disjoint_and_test_latest": True,
            "games_disjoint_across_splits": sorted(game_hashes),
        },
        "files": files,
    }
    M.write_manifest(out, manifest)
    if not keep_work:
        shutil.rmtree(work)
    storage.check_cap()
    log(f"done: {out} ({storage.disk_usage(out) / 1e9:.2f} GB) in {time.time() - t0:.0f} s")
    return out


def read_whole_source(rc: Recipe, cache: Path | None) -> tuple[bytes, dict]:
    if rc.source == "local":
        path = Path(rc.local_path)
        if not path.is_absolute():
            path = REPO / path
        raw = path.read_bytes()
        text = fetch.decompress_all(raw) if path.suffix == ".zst" else raw
        return text, {"path": rc.local_path, "sha256": hashlib.sha256(raw).hexdigest()}
    texts, sources = [], []
    with fetch.client() as cl:
        for month in rc.whole_months:
            url = fetch.month_url(month)
            log(f"downloading the whole of {url}")
            progress.current.start_unit(f"download {month}")
            text, digest, size = fetch.fetch_whole(cl, url, cache, progress=progress.current)
            texts.append(text)
            sources.append({"url": url, "content_length": size, "sha256": digest})
    return b"\n\n".join(texts), {"files": sources}
