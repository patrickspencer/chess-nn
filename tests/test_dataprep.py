# SPDX-License-Identifier: GPL-3.0-or-later
"""dataprep: tokenizer semantics, fixtures and golden files, frame scanning, splits."""

import hashlib
import json
import struct

import chess
import numpy as np
import pytest
import zstandard

from chessnn.core import encoding, moves
from chessnn.data import manifest
from chessnn.data import records as R
from dataprep import build, fetch, make_fixtures, prefilter, report, split
from dataprep.parse_games import GameInput, parse_chunk, tokenize

# --- tokenizer and per-position semantics ---------------------------------------

MOVETEXT = (
    "1. e4 { [%eval 0.3] [%clk 0:03:00] } 1... e5?! { [%eval 1.13] [%clk 0:03:00] } "
    "2. Nf3 { [%eval #4] [%clk 0:02:55] } 2... Nc6 { [%eval -2.5] [%clk 0:02:58] } "
    "3. Bb5 $1 { [%clk 0:02:50] } 3... a6 { [%clk 0:02:59] } 4. Ba4 { [%clk 0:02:49] } "
    "4... Nf6 { [%clk 0:02:20] } 5. O-O { [%clk 0:02:40] } 5... Be7 { [%clk 0:02:21] } 1-0"
)


def game_input(movetext=MOVETEXT, result=1):
    return GameInput(movetext, "abcdefgh", "Alice", "Bob", 1500, 1600, 180, 2, 2, result)


def test_tokenize():
    toks = tokenize(MOVETEXT)
    assert [t[0] for t in toks[:3]] == ["e4", "e5", "Nf3"]
    assert toks[0][1] == 180 and toks[2][1] == 175
    assert (toks[0][2], toks[0][3]) == (R.EVAL_CP, 30)
    assert (toks[2][2], toks[2][3]) == (R.EVAL_MATE, 4)
    assert toks[4][2] == R.EVAL_NONE
    assert len(toks) == 10


def test_record_semantics():
    rec, rows, dropped = parse_chunk([game_input()], min_plies=10)
    assert not dropped and len(rec) == 10
    # eval after move k is the eval of the position before move k+1, mover's side
    assert rec["eval_kind"][0] == R.EVAL_NONE
    assert (rec["eval_kind"][1], rec["eval"][1]) == (R.EVAL_CP, -30)  # Black to move
    assert (rec["eval_kind"][2], rec["eval"][2]) == (R.EVAL_CP, 113)  # White to move
    assert (rec["eval_kind"][3], rec["eval"][3]) == (R.EVAL_MATE, -4)  # White mates: bad for Black
    assert (rec["eval_kind"][4], rec["eval"][4]) == (R.EVAL_CP, -250)
    # clocks: first move of each side spends 0 and starts from the base time
    np.testing.assert_array_equal(rec["clock"][:4], [180, 180, 180, 180])
    np.testing.assert_array_equal(rec["time_spent"][:4], [0, 0, 7, 4])  # 180+2-175, 180+2-178
    assert rec["time_spent"][7] == 41  # 179 + 2 - 140
    assert (rec["flags"] & R.FLAG_HAS_CLOCK).all() and (rec["flags"] & R.FLAG_EVAL_GAME).all()
    assert ((rec["flags"] & R.FLAG_OPENING) > 0).sum() == 10
    np.testing.assert_array_equal(rec["result"], [1, -1] * 5)
    np.testing.assert_array_equal(rec["mover_rating"][:2], [1500, 1600])
    castle = moves.move_to_index(chess.Move.from_uci("e1g1"), chess.WHITE)
    assert rec["move"][8] == castle
    assert rows["plies"] == [10]


def test_bad_and_short_games_are_dropped():
    bad = game_input("1. e4 e5 2. Ke3 Nc6 3. Nf3 Nf6 4. Bc4 Bc5 5. O-O O-O 1-0")
    short = game_input("1. e4 e5 2. Nf3 1-0")
    _, _, dropped = parse_chunk([bad, short], min_plies=10)
    assert dropped == {"bad_move": 1, "short": 1}


# --- prefilter -------------------------------------------------------------------

HEADERS = """[Event "Rated Blitz game"]
[Site "https://lichess.org/game/{gid}"]
[White "a"]
[Black "b"]
[Result "1-0"]
[WhiteElo "{we}"]
[BlackElo "1500"]
[WhiteRatingDiff "+5"]
[BlackRatingDiff "-5"]
[TimeControl "{tc}"]
[Termination "{term}"]
"""


def pgn(gid="g1", we=1500, tc="180+2", term="Normal", extra=""):
    return (HEADERS.format(gid=gid, we=we, tc=tc, term=term) + extra + "\n1. e4 e5 1-0").encode()


@pytest.mark.parametrize(
    "raw,reason",
    [
        (pgn(we=599), "rating_range"),
        (pgn(tc="60+0"), "tc_bullet"),
        (pgn(tc="-"), "time_control"),
        (pgn(term="Abandoned"), "termination"),
        (pgn(extra='[Variant "Chess960"]\n'), "variant_or_fen"),
        (pgn(extra='[BlackTitle "BOT"]\n'), "bot"),
    ],
)
def test_prefilter_reasons(raw, reason):
    c = prefilter.Counts()
    assert prefilter.check(raw, prefilter.Filters(), c) is None
    assert c.dropped == {reason: 1}


def test_prefilter_keeps():
    c = prefilter.Counts()
    g = prefilter.check(pgn(), prefilter.Filters(), c)
    assert g is not None and g.game_id == "g1" and g.tc_class == 2 and c.kept == 1


def test_split_games_drops_partial_ends():
    games = [pgn(gid=f"g{i}") for i in range(4)]
    text = b"\n\n".join(games)
    assert len(prefilter.split_games(text, whole=True)) == 4
    cut = text[10:-5]  # cut inside the first and the last game
    got = prefilter.split_games(cut, whole=False)
    assert [prefilter.check(g, prefilter.Filters(), prefilter.Counts()).game_id for g in got] == [
        "g1",
        "g2",
    ]


# --- fetch: the pzstd frame structure -------------------------------------------


def pzstd_like(chunks: list[bytes]) -> bytes:
    out = b""
    for c in chunks:
        frame = zstandard.ZstdCompressor().compress(c)
        out += fetch.SKIPPABLE_MAGIC + struct.pack("<II", 4, len(frame)) + frame
    return out


def test_frame_scanning():
    chunks = [bytes([65 + i]) * 5000 for i in range(5)]
    data = pzstd_like(chunks)
    start = fetch.find_frame_header(data, 3)  # from inside the first frame
    assert start > 0 and data[start : start + 4] == fetch.SKIPPABLE_MAGIC
    n = fetch._frames_length(data[start:], 2)
    assert fetch.decompress_all(data[start : start + n]) == chunks[1] + chunks[2]
    assert fetch._frames_length(data[start : start + 20], 2) is None
    assert fetch.slice_offsets(1000, 4) == [125, 375, 625, 875]


# --- splits ------------------------------------------------------------------------


def test_leak_assertions():
    split.assert_months({"train": ["2026-01"], "val": ["2026-02"], "test": ["2026-03"]}, "test")
    with pytest.raises(split.LeakError):
        split.assert_months({"train": ["2026-01", "2026-03"], "test": ["2026-03"]}, "test")
    with pytest.raises(split.LeakError):
        split.assert_months({"train": ["2026-04"], "test": ["2026-03"]}, "test")
    a = np.array([1, 2, 3], dtype=np.uint64)
    split.assert_disjoint_games({"train": a, "test": a + 10})
    with pytest.raises(split.LeakError):
        split.assert_disjoint_games({"train": a, "test": a + 2})
    with pytest.raises(split.LeakError):
        split.assert_disjoint_games({"train": np.array([1, 1], dtype=np.uint64)})


def test_hash_split_is_stable():
    fr = {"train": 90, "val": 5, "test": 5}
    names = [split.hash_split(f"id{i}", fr) for i in range(2000)]
    assert names == [split.hash_split(f"id{i}", fr) for i in range(2000)]
    assert 0.85 < names.count("train") / 2000 < 0.95


def test_balancer_independent_of_order():
    flt = prefilter.Filters()
    games = []
    for i in range(300):
        raw = pgn(gid=f"g{i}", we=600 + (i * 37) % 2200)
        games.append(prefilter.check(raw, flt, prefilter.Counts()))
    picks = []
    for order in (games, games[::-1]):
        bal = build.Balancer(flt, total=44)  # cap 2 per bucket
        for g in order:
            bal.offer(g)
        picks.append([g.game_id for g in bal.selected()])
    assert picks[0] == picks[1]
    assert len(picks[0]) <= 44


# --- fixtures and golden files ------------------------------------------------------


def test_fixture_sizes():
    total = sum(p.stat().st_size for p in make_fixtures.FIXTURES.rglob("*") if p.is_file())
    assert total < 1_000_000
    assert len((make_fixtures.FIXTURES / "evals.jsonl").read_text().splitlines()) == 200
    assert len((make_fixtures.FIXTURES / "puzzles.csv").read_text().splitlines()) == 201


def test_golden_records():
    recs, rows, counts, dropped = make_fixtures.fixture_records()
    golden = json.loads((make_fixtures.GOLDEN / "games.json").read_text())
    assert golden["records"] == len(recs)
    assert golden["prefilter"] == counts.as_dict()
    sample = json.loads((make_fixtures.GOLDEN / "games-sample.json").read_text())
    assert [make_fixtures.record_to_json(r) for r in recs[: len(sample)]] == sample
    assert hashlib.sha256(recs.tobytes()).hexdigest() == golden["records_sha256"]


def test_fixture_records_replay_exactly():
    """Every record rebuilds a valid board on which the stored move is legal,
    and following the moves of a game reproduces the next record's board."""
    recs, _, _, _ = make_fixtures.fixture_records()
    prev = None
    for r in recs:
        b = encoding.to_board(
            r["board"], r["stm"], r["castling"], r["ep_file"], r["halfmove"], r["ply"]
        )
        assert b.is_valid()
        m = moves.index_to_move(int(r["move"]), b)
        assert b.is_legal(m)
        if prev is not None and prev[0] == r["game_hash"] and r["ply"] == prev[1] + 1:
            assert b.fen(en_passant="legal").split()[:4] == prev[2]
        b.push(m)
        prev = (r["game_hash"], r["ply"], b.fen(en_passant="legal").split()[:4])
    spent = recs["time_spent"][recs["time_spent"] != R.U16_NONE]
    assert (spent < 3600).all()


def test_build_fixture_recipe(tmp_path, monkeypatch):
    monkeypatch.setenv("CHESSNN_DATA", str(tmp_path))
    rc = build.load_recipe("fixture")
    out = build.build(rc, workers=1)
    m = manifest.read_manifest(out)
    assert manifest.verify_files(out) == []
    golden = json.loads((make_fixtures.GOLDEN / "games.json").read_text())
    assert m["splits"]["train"]["positions"] == golden["records"]
    assert m["versions"]["moves_sha256"] == moves.vocab_sha256()
    assert (out / "train_pos_hashes.npy").exists() and not (out / ".work").exists()
    text = report.report(m["name"], None)
    assert f"*{m['splits']['train']['positions']:,}*" in text
    assert text.count("|===") == 2


def test_progress_panel_draws_and_logs():
    import io
    from collections import Counter

    from dataprep import progress

    out = io.StringIO()
    p = progress.Progress(enabled=True, stream=out)
    p.reset("x", units=2)
    p.start_unit("train 2026-04", n_slices=4)
    p.add_bytes(5_000_000)
    p.retry("ReadTimeout: timed out; retry 1/5")
    c = prefilter.Counts(seen=100, kept=60, dropped=Counter({"tc_bullet": 40}))
    p.slice_done(2, c)
    p.start_parse(60)
    p.parse_step(30, 2000, Counter({"short": 1}))
    text = "\n".join(p.lines())
    assert "2/4 slices" in text and "60 pass (60%)" in text and "bullet 40" in text
    assert "30/60 games" in text and "retries 1" in text and "too short 1" in text
    p.draw()
    p.log("[00:00:00] a log line")
    assert "a log line" in out.getvalue() and "\x1b[" in out.getvalue()
    assert not progress.Progress(stream=io.StringIO()).enabled  # not a terminal
