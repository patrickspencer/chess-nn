# SPDX-License-Identifier: GPL-3.0-or-later
"""Regenerate the committed fixtures in ``dataprep/fixtures`` (run rarely).

    uv run python -m dataprep.make_fixtures

Selection is deterministic given the source bytes, which are recorded in
``fixtures/SOURCES.json`` with their sha256:

* ``games.pgn``: from one zstd frame in the middle of the 2026-11 dump, about
  150 games that pass the human filters (chosen first to cover queen
  promotion, underpromotion, en passant, both castlings, engine evaluations
  and mates, then by smallest game hash) and about 50 that fail them, a few
  for each rejection reason. Player names are replaced by pseudonyms.
* ``evals.jsonl``: the first 200 lines of ``lichess_db_eval.jsonl.zst``.
* ``puzzles.csv``: the header and first 200 rows of ``lichess_db_puzzle.csv.zst``.

The golden outputs (``fixtures/golden``) are written by
``python -m dataprep.make_fixtures --golden`` from ``games.pgn``.
"""

import argparse
import hashlib
import json
import re
from collections import defaultdict
from pathlib import Path

import chess
import numpy as np
import zstandard

from chessnn.data import records as R
from dataprep import fetch, prefilter
from dataprep.parse_games import BadGame, GameInput, parse_chunk, replay

FIXTURES = Path(__file__).parent / "fixtures"
GOLDEN = FIXTURES / "golden"
MONTH = "2026-11"
N_PASS, N_FAIL, PER_REASON = 150, 50, 10
EVAL_URL = "https://database.lichess.org/lichess_db_eval.jsonl.zst"
PUZZLE_URL = "https://database.lichess.org/lichess_db_puzzle.csv.zst"
FEATURES = (
    "promotion",
    "underpromotion",
    "en_passant",
    "castle_short",
    "castle_long",
    "eval",
    "mate",
)


def features(g: prefilter.Game) -> set[str]:
    out = set()
    if "%eval" in g.movetext:
        out.add("eval")
    if "[%eval #" in g.movetext:
        out.add("mate")
    board = chess.Board()
    try:
        cols, _ = replay(to_input(g), 0)
    except BadGame:
        return out
    for f, t, p in zip(cols["from"], cols["to"], cols["promo"], strict=True):
        move = chess.Move(f, t, p or None)
        if p == chess.QUEEN:
            out.add("promotion")
        elif p:
            out.add("underpromotion")
        if board.is_en_passant(move):
            out.add("en_passant")
        if board.is_kingside_castling(move):
            out.add("castle_short")
        if board.is_queenside_castling(move):
            out.add("castle_long")
        board.push(move)
    return out


def to_input(g: prefilter.Game) -> GameInput:
    return GameInput(
        g.movetext, g.game_id, g.headers.get("White", ""), g.headers.get("Black", ""),
        g.white_rating, g.black_rating, g.tc_base, g.tc_inc, g.tc_class, g.result,
    )  # fmt: skip


def pseudonymise(raw: bytes) -> bytes:
    def repl(m: re.Match) -> bytes:
        pseudo = f"player-{R.username_hash(m[2].decode()):08x}"
        return m[1] + pseudo.encode() + b'"]'

    return re.sub(rb'^(\[(?:White|Black) ")([^"]*)"\]', repl, raw, flags=re.M)


def head_lines(url: str, n_lines: int) -> tuple[list[bytes], dict]:
    """The first ``n_lines`` lines of a remote .zst file (decoded from its start)."""
    dobj = zstandard.ZstdDecompressor().decompressobj()
    text, got = b"", 0
    with fetch.client() as cl:
        r = cl.get(url, headers={"Range": "bytes=0-4194303"})
        r.raise_for_status()
        raw = r.content
        got = len(raw)
    # these files are pzstd output too: skip the leading skippable frame
    start = fetch.find_frame_header(raw)
    text = dobj.decompress(raw[start + fetch.SKIPPABLE_HEADER if start >= 0 else 0 :])
    lines = text.split(b"\n")[:n_lines]
    return lines, {"url": url, "bytes": [0, got], "sha256": hashlib.sha256(raw).hexdigest()}


def make_games() -> dict:
    url = fetch.month_url(MONTH)
    with fetch.client() as cl:
        remote = fetch.head(cl, url)
        sl = fetch.fetch_frames(cl, url, remote.size // 2, 1)
    raws = prefilter.split_games(sl.data, whole=False)
    flt = prefilter.Filters()
    passing, failing = [], defaultdict(list)
    for raw in raws:
        c = prefilter.Counts()
        g = prefilter.check(raw, flt, c)
        if g is not None:
            passing.append((R.string_hash64(g.game_id), raw, g))
        else:
            reason = next(iter(c.dropped))
            failing[reason].append((R.string_hash64(raw.decode(errors="replace")), raw))
    passing.sort(key=lambda x: x[0])
    chosen, covered = [], set()
    tagged = [(h, raw, g, features(g)) for h, raw, g in passing]
    for feat in FEATURES:  # cover each feature with up to 3 games
        for item in tagged:
            if len([c for c in chosen if feat in c[3]]) >= 3:
                break
            if feat in item[3] and item not in chosen:
                chosen.append(item)
        covered |= {f for c in chosen for f in c[3]}
    for item in tagged:
        if len(chosen) >= N_PASS:
            break
        if item not in chosen:
            chosen.append(item)
    # short games are rejected by the parser, not the prefilter: include some
    short = [it for it in tagged if len(it[2].movetext.split("{")) < 12 and it not in chosen][:5]
    rejected = []  # round-robin over reasons so every reason is represented
    queues = {r: [raw for _, raw in sorted(failing[r])[:PER_REASON]] for r in sorted(failing)}
    while len(rejected) < N_FAIL and any(queues.values()):
        for r in sorted(queues):
            if queues[r] and len(rejected) < N_FAIL:
                rejected.append(queues[r].pop(0))
    games = [it[1] for it in chosen + short] + rejected
    games.sort(key=lambda raw: hashlib.sha256(raw).digest())  # mixed order
    FIXTURES.mkdir(parents=True, exist_ok=True)
    text = b"\n\n".join(pseudonymise(g.rstrip()) for g in games) + b"\n"
    (FIXTURES / "games.pgn").write_bytes(text)
    return {
        "url": url,
        "content_length": remote.size,
        "last_modified": remote.last_modified,
        "slice": sl.describe(),
        "games_pass": len(chosen) + len(short),
        "games_reject": len(rejected),
        "reject_reasons": sorted(failing),
        "features_covered": sorted(covered),
    }


def make_golden() -> dict:
    """Parse games.pgn and pin the records (sha256 of the bytes and a decoded sample)."""
    recs, rows, counts, dropped = fixture_records()
    GOLDEN.mkdir(parents=True, exist_ok=True)
    digest = hashlib.sha256(recs.tobytes()).hexdigest()
    sample = [record_to_json(r) for r in recs[:40]]
    golden = {
        "record_version": R.RECORD_VERSION,
        "records": int(len(recs)),
        "games": len(rows["game_hash"]),
        "records_sha256": digest,
        "prefilter": counts.as_dict(),
        "parse_dropped": dict(sorted(dropped.items())),
    }
    (GOLDEN / "games.json").write_text(json.dumps(golden, indent=2) + "\n")
    (GOLDEN / "games-sample.json").write_text(json.dumps(sample, indent=1) + "\n")
    return golden


def fixture_records():
    """Records of every fixture game that passes, in file order (no shuffle)."""
    text = (FIXTURES / "games.pgn").read_bytes()
    flt = prefilter.Filters()
    counts = prefilter.Counts()
    games = []
    for raw in prefilter.split_games(text, whole=True):
        g = prefilter.check(raw, flt, counts)
        if g is not None:
            games.append(to_input(g))
    recs, rows, dropped = parse_chunk(games, flt.min_plies)
    return recs, rows, counts, dropped


def record_to_json(r: np.void) -> dict:
    out = {}
    for name in R.RECORD_DTYPE.names:
        v = r[name]
        out[name] = bytes(v).hex() if name == "board" else int(v)
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--golden", action="store_true", help="only rewrite the golden files")
    args = ap.parse_args()
    if not args.golden:
        sources = {"games": make_games()}
        lines, src = head_lines(EVAL_URL, 200)
        (FIXTURES / "evals.jsonl").write_bytes(b"\n".join(lines) + b"\n")
        sources["evals"] = {**src, "lines": len(lines)}
        lines, src = head_lines(PUZZLE_URL, 201)
        (FIXTURES / "puzzles.csv").write_bytes(b"\n".join(lines) + b"\n")
        sources["puzzles"] = {**src, "rows": len(lines) - 1}
        (FIXTURES / "SOURCES.json").write_text(json.dumps(sources, indent=2) + "\n")
        print(json.dumps(sources, indent=2))
    print(json.dumps(make_golden(), indent=2))


if __name__ == "__main__":
    main()
