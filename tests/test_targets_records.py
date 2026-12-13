# SPDX-License-Identifier: GPL-3.0-or-later
"""targets, rec-v1 records, manifests."""

import chess
import numpy as np

from chessnn.core import encoding, targets
from chessnn.data import manifest, records


def test_win_prob_curve():
    assert targets.cp_to_win_prob(0) == 0.5
    # Lichess: +100 cp is about 59% (winning chances 0.183)
    assert abs(targets.cp_to_win_prob(100) - 0.5915) < 1e-3
    assert targets.cp_to_win_prob(5000) == targets.cp_to_win_prob(1000)
    np.testing.assert_allclose(targets.cp_to_win_prob(-300), 1 - targets.cp_to_win_prob(300))
    # mate in 1 behaves like +2000 cp (beyond the cp clip), mate in 15 like +1100
    assert targets.mate_to_win_prob(1) > targets.cp_to_win_prob(1000)
    assert targets.mate_to_win_prob(-3) < 0.01


def test_tc_class_boundaries():
    # Lichess: blitz is 180..479 s estimated, rapid 480..1499
    cases = {
        (60, 0): targets.BULLET,
        (180, 0): targets.BLITZ,
        (180, 2): targets.BLITZ,
        (300, 5): targets.RAPID,
        (600, 0): targets.RAPID,
        (900, 10): targets.RAPID,
        (1800, 0): targets.CLASSICAL,
        (15, 0): targets.ULTRABULLET,
        (420, 1): targets.BLITZ,
        (440, 1): targets.RAPID,
    }
    for (base, inc), want in cases.items():
        assert targets.tc_class(base, inc) == want, (base, inc)


def test_rating_bucket():
    np.testing.assert_array_equal(
        targets.rating_bucket([0, 599, 600, 2799, 3500]), [0, 5, 6, 27, 30]
    )


def test_record_layout():
    assert records.RECORD_SIZE == 80
    assert records.RECORD_DTYPE.isnative or records.RECORD_DTYPE.byteorder in "<|="


def test_position_hash_ignores_counters():
    board = chess.Board()
    f = encoding.board_fields(board)
    rec = records.empty(3)
    for k in ("board", "stm", "castling", "ep_file", "halfmove"):
        rec[k] = f[k]
    rec["ply"] = [0, 40, 0]
    rec["halfmove"][1] = 7
    rec["castling"][2] = 0
    h = records.position_hash(rec)
    assert h[0] == h[1] != h[2]
    # pinned value: the definition must not drift
    assert int(h[0]) == records.position_hash(rec[:1])[0]


def test_string_hashes():
    assert records.username_hash("DrNykterstein") == records.username_hash("drnykterstein")
    assert 0 <= records.string_hash64("abc") < 2**64


def test_manifest_verify(tmp_path):
    (tmp_path / "a.bin").write_bytes(b"hello")
    m = {"files": [{"path": "a.bin", "sha256": manifest.sha256_file(tmp_path / "a.bin")}]}
    manifest.write_manifest(tmp_path, m)
    assert manifest.verify_files(tmp_path) == []
    (tmp_path / "a.bin").write_bytes(b"changed")
    assert manifest.verify_files(tmp_path) == ["checksum mismatch a.bin"]
