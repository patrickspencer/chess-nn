# SPDX-License-Identifier: GPL-3.0-or-later
"""moves-v1: the fixed move vocabulary."""

import random

import chess
import numpy as np
import pytest

from chessnn.core import moves


def random_games(n_games: int, seed: int, max_plies: int = 300):
    """Seeded random legal games: they hit promotions, underpromotions,
    en passant and castling far more often than real games do."""
    rng = random.Random(seed)
    for _ in range(n_games):
        board = chess.Board()
        for _ in range(max_plies):
            legal = list(board.legal_moves)
            if not legal:
                break
            # prefer special moves so they are well covered
            special = [
                m for m in legal if m.promotion or board.is_en_passant(m) or board.is_castling(m)
            ]
            move = rng.choice(special) if special and rng.random() < 0.5 else rng.choice(legal)
            yield board.copy(stack=False), move
            board.push(move)


def test_vocab_size():
    assert moves.VOCAB_SIZE == 1858
    assert len(set(moves.ENTRIES)) == moves.VOCAB_SIZE
    assert list(moves.ENTRIES) == sorted(moves.ENTRIES)


def test_vocab_frozen():
    # If this changes, the vocabulary changed and every trained policy head is
    # invalid: bump MOVES_VERSION instead of editing the hash.
    assert (
        moves.vocab_sha256() == "7daa7cab2ecf22fb164992ac078ba9a3f806f6182d5dc996490d99d01655dc66"
    )


def test_lut_inverse():
    for i, (f, t, p) in enumerate(moves.ENTRIES):
        assert moves.LUT[(f * 64 + t) * 4 + p] == i
    assert (moves.LUT >= 0).sum() == moves.VOCAB_SIZE


def test_every_legal_move_round_trips():
    seen_kinds = {"promotion": 0, "underpromotion": 0, "en_passant": 0, "castling": 0}
    n = 0
    for board, _ in random_games(60, seed=1):
        for move in board.legal_moves:
            idx = moves.move_to_index(move, board.turn)
            assert moves.index_to_move(idx, board) == move
            n += 1
            if move.promotion == chess.QUEEN:
                seen_kinds["promotion"] += 1
            elif move.promotion:
                seen_kinds["underpromotion"] += 1
            if board.is_en_passant(move):
                seen_kinds["en_passant"] += 1
            if board.is_castling(move):
                seen_kinds["castling"] += 1
    assert n > 50_000
    assert all(v > 0 for v in seen_kinds.values()), seen_kinds


def test_legal_mask_matches_legal_moves():
    for board, _ in random_games(5, seed=2, max_plies=80):
        mask = moves.legal_mask(board)
        assert mask.sum() == board.legal_moves.count()


def test_encode_moves_vectorised_matches_scalar():
    rows = [(b, m) for b, m in random_games(20, seed=3)]
    idx = moves.encode_moves(
        [m.from_square for _, m in rows],
        [m.to_square for _, m in rows],
        [m.promotion or 0 for _, m in rows],
        [b.turn == chess.BLACK for b, _ in rows],
    )
    expected = [moves.move_to_index(m, b.turn) for b, m in rows]
    np.testing.assert_array_equal(idx, expected)


def test_mirroring_is_colour_symmetric():
    # 1. e4 for White and 1... e5 for Black are the same mover-relative move.
    e4 = moves.move_to_index(chess.Move.from_uci("e2e4"), chess.WHITE)
    e5 = moves.move_to_index(chess.Move.from_uci("e7e5"), chess.BLACK)
    assert e4 == e5
    assert moves.vocab_uci()[e4] == "e2e4"


def test_move_outside_vocab_raises():
    with pytest.raises(KeyError):
        moves.move_to_index(chess.Move.from_uci("a1b4"), chess.WHITE)
