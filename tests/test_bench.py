# SPDX-License-Identifier: GPL-3.0-or-later
"""bench/: legal-move cache, metrics, baselines and the acceptance verdict."""

import chess
import numpy as np
import pytest

from bench import baselines, compare, legal
from bench.metrics import human
from chessnn.core import encoding, moves
from chessnn.data import records as R
from dataprep import make_fixtures


@pytest.fixture(scope="module")
def fixture_records():
    recs, _, _, _ = make_fixtures.fixture_records()
    return recs[:400]


def record_of(board: chess.Board, move: chess.Move) -> np.ndarray:
    r = R.empty(1)
    f = encoding.board_fields(board)
    for k, v in f.items():
        if k != "fullmove":
            r[k] = v
    r["move"] = moves.move_to_index(move, board.turn)
    return r


def test_legal_cache_on_fixture(fixture_records):
    lm = legal.compute(fixture_records, workers=1)
    off = lm["offsets"]
    assert len(off) == len(fixture_records) + 1 and off[-1] == len(lm["moves"])
    assert (lm["moves"][lm["played"]] == fixture_records["move"]).all()
    assert ((lm["played"] >= off[:-1]) & (lm["played"] < off[1:])).all()
    assert np.diff(off)[0] == 20  # the start position


def test_material_gain():
    b = chess.Board("4k3/8/8/3q4/4P3/8/8/4K3 w - - 0 1")  # pawn can take a queen
    lm = legal.compute(record_of(b, chess.Move.from_uci("e4d5")), workers=1)
    assert lm["gain"][lm["played"][0]] == 9
    assert lm["gain"].max() == 9 and sorted(set(lm["gain"].tolist())) == [0, 9]
    b = chess.Board("4k3/P7/8/8/8/8/8/4K3 w - - 0 1")
    lm = legal.compute(record_of(b, chess.Move.from_uci("a7a8q")), workers=1)
    assert lm["gain"][lm["played"][0]] == 8


def test_ties_count_fractionally():
    legal_moves = {"offsets": np.array([0, 4, 6]), "played": np.array([1, 4])}
    pred = {"scores": np.array([1.0, 1.0, 1.0, 0.0, 5.0, 2.0])}
    recs = R.empty(2)
    pp = human.per_position(legal_moves, pred, recs)
    assert pp["top1"].tolist() == [pytest.approx(1 / 3), 1.0]
    assert pp["top3"].tolist() == [1.0, 1.0]
    assert np.isnan(pp["nll_bits"]).all()


def test_random_baseline_is_exact(fixture_records):
    lm = legal.compute(fixture_records, workers=1)
    pp = human.per_position(lm, baselines.random(lm, fixture_records), fixture_records)
    n = np.diff(lm["offsets"])
    assert np.allclose(pp["top1"], 1 / n)
    assert np.allclose(pp["top5"], np.minimum(5, n) / n)
    assert np.allclose(pp["nll_bits"], np.log2(n))


def test_aggregate_interval_brackets_value(fixture_records):
    lm = legal.compute(fixture_records, workers=1)
    pp = human.per_position(lm, baselines.material(lm, fixture_records), fixture_records)
    novel = np.arange(len(fixture_records)) % 3 == 0
    masks = human.slices(fixture_records, novel)
    agg = human.aggregate(pp, masks, fixture_records["game_hash"], 200, 0)
    a = agg["all"]["top1"]
    assert a["ci95"][0] <= a["value"] <= a["ci95"][1]
    assert agg["all"]["positions"] == len(fixture_records)
    assert agg["novel"]["positions"] == novel.sum()
    assert "nll_bits" not in agg["all"]  # the material player gives no probabilities


def test_frequency_baseline(tmp_path, monkeypatch, fixture_records):
    monkeypatch.setenv("CHESSNN_DATA", str(tmp_path))
    d = tmp_path / "datasets" / "fx" / "train"
    d.mkdir(parents=True)
    np.save(d / "shard-00000.npy", fixture_records)
    lm = legal.compute(fixture_records, workers=1)
    pred = baselines.frequency(lm, fixture_records, dataset="fx", log=lambda m: None)
    pp = human.per_position(lm, pred, fixture_records)
    # every test position is in "train" here, so the played move has a count
    assert (pred["scores"][lm["played"]] >= 1).all()
    # the start position: played moves of 20-ish games; probabilities sum to one
    off = lm["offsets"]
    assert np.allclose(np.add.reduceat(np.exp(pred["logp"]), off[:-1]), 1.0)
    assert pp["top1"].mean() > 0.5


def test_verdict():
    def res(eid, kind, all1, novel1):
        def m(v):
            return {"value": v, "ci95": [v - 0.01, v + 0.01]}

        return {
            "entry": {"id": eid, "kind": kind},
            "slices": {"all": {"top1": m(all1)}, "novel": {"top1": m(novel1)}},
        }

    suite = {
        "acceptance": [
            {"metric": "top1", "slice": "all", "beat": ["freq-small-v1"]},
            {"metric": "top1", "slice": "novel", "beat": ["random"]},
        ]
    }
    rs = [
        res("baseline-freq-small-v1", "baseline", 0.30, 0.05),
        res("baseline-random", "baseline", 0.06, 0.06),
        res("m", "model", 0.40, 0.065),
    ]
    v = compare.verdict(suite, rs)
    assert [x["pass"] for x in v] == [True, False]
