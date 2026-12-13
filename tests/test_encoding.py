# SPDX-License-Identifier: GPL-3.0-or-later
"""enc-v1: board encoding and the network views."""

import chess
import numpy as np

from chessnn.core import encoding
from chessnn.data import records
from tests.test_moves import random_games


def fields_to_record(f: dict, ply: int) -> np.ndarray:
    rec = records.empty(1)
    for k in ("board", "stm", "castling", "ep_file", "halfmove"):
        rec[k] = f[k]
    rec["ply"] = ply
    return rec


def test_round_trip_random_positions():
    n = 0
    for board, _ in random_games(40, seed=11):
        f = encoding.board_fields(board)
        ply = board.ply()
        back = encoding.to_board(
            f["board"], f["stm"], f["castling"], f["ep_file"], f["halfmove"], ply
        )
        # Compare with "legal" en passant semantics, the ones enc-v1 keeps.
        assert back.fen(en_passant="legal") == board.fen(en_passant="legal")
        n += 1
    assert n > 1000


def test_start_position_codes():
    f = encoding.board_fields(chess.Board())
    codes = encoding.unpack(f["board"][None, :])[0]
    assert list(codes[:8]) == [4, 2, 3, 5, 6, 3, 2, 4]  # mover's back rank: R N B Q K B N R
    assert (codes[8:16] == 1).all()
    assert (codes[48:56] == 7).all()
    assert list(codes[56:]) == [10, 8, 9, 11, 12, 9, 8, 10]
    assert f["castling"] == 15 and f["ep_file"] == -1 and f["stm"] == 0


def test_black_view_is_mirror_of_white_view():
    # After 1. e4 e5 2. Nf3 the position seen by Black should equal the colour-
    # flipped position seen by White.
    board = chess.Board()
    for san in ("e4", "e5", "Nf3"):
        board.push_san(san)
    mirrored = board.mirror()  # flips colours and ranks, White to move
    a = encoding.board_fields(board)
    b = encoding.board_fields(mirrored)
    np.testing.assert_array_equal(a["board"], b["board"])
    assert a["castling"] == b["castling"]
    assert a["stm"] == 1 and b["stm"] == 0


def test_en_passant_only_when_legal():
    board = chess.Board()
    board.push_san("e4")  # ep square e3 set by python-chess, but no capture possible
    assert encoding.board_fields(board)["ep_file"] == -1
    board = chess.Board("rnbqkbnr/ppp1pppp/8/8/3pP3/8/PPPP1PPP/RNBQKBNR b KQkq e3 0 3")
    assert encoding.board_fields(board)["ep_file"] == 4


def test_pack_unpack():
    rng = np.random.default_rng(0)
    codes = rng.integers(0, 13, size=(50, 64), dtype=np.uint8)
    np.testing.assert_array_equal(encoding.unpack(encoding.pack(codes)), codes)


def _records_for(boards):
    recs = []
    for b in boards:
        recs.append(fields_to_record(encoding.board_fields(b), b.ply()))
    return np.concatenate(recs)


def test_views_shapes_and_contents():
    board = chess.Board("rnbqkbnr/ppp1pppp/8/8/3pP3/8/PPPP1PPP/RNBQKBNR b KQkq e3 0 3")
    recs = _records_for([chess.Board(), board])
    t = encoding.tokens(recs)
    p = encoding.planes(recs)
    fl = encoding.flat(recs)
    assert t.shape == (2, 64) and p.shape == (2, 19, 8, 8) and fl.shape == (2, 781)
    # one piece per occupied square
    assert p[:, :12].sum() == 64
    assert fl[:, :768].sum() == 64
    # start position: mover's king (code 6 -> channel 5) on e1 = row 0, col 4
    assert p[0, 5, 0, 4] == 1.0
    # en passant: e-file target, from Black's mirrored view on row 5
    assert p[1, 16, 5, 4] == 1.0 and p[1, 16].sum() == 1.0
    assert fl[1, 772 + 4] == 1.0
    assert (p[:, 18] == 1).all()
    assert (p[0, 12:16] == 1).all()
