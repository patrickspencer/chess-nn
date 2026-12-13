# SPDX-License-Identifier: GPL-3.0-or-later
"""The fixed move vocabulary (``moves-v1``).

Every move is described from the point of view of the side to move: when Black
is to move, the board is mirrored vertically (rank 1 <-> rank 8, square
``s -> s ^ 56``) so that the mover always plays "up the board". The vocabulary
is then the same for both colours.

Entries, in a fixed order (by from-square, then to-square, then promotion):

* every from -> to pair a queen could make on an empty board (rank, file and
  diagonal lines, any distance): 1,456 pairs;
* every knight jump: 336 pairs;
* underpromotions (knight, bishop, rook) from the 7th to the 8th rank, straight
  or capturing diagonally: 22 pawn moves x 3 pieces = 66 entries.

Total 1,858 entries. A promotion to a queen is the plain from -> to move
(the only legal pawn move to the last rank that is not an underpromotion).
Castling uses the king's two-square move (``e1g1``, ``e1c1``), which is in the
queen set. Squares use python-chess numbering (a1 = 0, b1 = 1, ..., h8 = 63).
"""

import hashlib
from functools import lru_cache

import chess
import numpy as np

MOVES_VERSION = "moves-v1"

#: Promotion codes stored in the vocabulary. Queen promotion is code 0.
PROMO_NONE, PROMO_KNIGHT, PROMO_BISHOP, PROMO_ROOK = 0, 1, 2, 3
_PROMO_FROM_PIECE = {None: 0, chess.QUEEN: 0, chess.KNIGHT: 1, chess.BISHOP: 2, chess.ROOK: 3}
_PIECE_FROM_PROMO = {1: chess.KNIGHT, 2: chess.BISHOP, 3: chess.ROOK}

NO_MOVE = 0xFFFF  # sentinel used in records


def _build() -> list[tuple[int, int, int]]:
    entries = []
    for f in range(64):
        fr, ff = divmod(f, 8)
        for t in range(64):
            if t == f:
                continue
            tr, tf = divmod(t, 8)
            dr, df = tr - fr, tf - ff
            queen = dr == 0 or df == 0 or abs(dr) == abs(df)
            knight = (abs(dr), abs(df)) in ((1, 2), (2, 1))
            if queen or knight:
                entries.append((f, t, PROMO_NONE))
            if fr == 6 and tr == 7 and abs(df) <= 1:
                for p in (PROMO_KNIGHT, PROMO_BISHOP, PROMO_ROOK):
                    entries.append((f, t, p))
    return entries


ENTRIES: tuple[tuple[int, int, int], ...] = tuple(_build())
VOCAB_SIZE = len(ENTRIES)

#: (from, to, promo) of each index, as arrays.
FROM_SQ = np.array([e[0] for e in ENTRIES], dtype=np.int8)
TO_SQ = np.array([e[1] for e in ENTRIES], dtype=np.int8)
PROMO = np.array([e[2] for e in ENTRIES], dtype=np.int8)

#: Lookup table: LUT[(from * 64 + to) * 4 + promo] -> index, or -1.
LUT = np.full(64 * 64 * 4, -1, dtype=np.int16)
LUT[(FROM_SQ.astype(np.int32) * 64 + TO_SQ) * 4 + PROMO] = np.arange(VOCAB_SIZE, dtype=np.int16)


def mirror_square(sq: int) -> int:
    """Flip a square vertically (a1 <-> a8)."""
    return sq ^ 56


def move_to_index(move: chess.Move, turn: chess.Color) -> int:
    """Vocabulary index of ``move`` played by ``turn``. Raises KeyError if absent."""
    f, t = move.from_square, move.to_square
    if turn == chess.BLACK:
        f, t = f ^ 56, t ^ 56
    idx = int(LUT[(f * 64 + t) * 4 + _PROMO_FROM_PIECE[move.promotion]])
    if idx < 0:
        raise KeyError(f"move {move.uci()} is not in {MOVES_VERSION}")
    return idx


def encode_moves(from_sq, to_sq, promo_piece, black) -> np.ndarray:
    """Vectorised :func:`move_to_index`.

    ``promo_piece`` uses python-chess piece types (0 for none); ``black`` is a
    boolean array saying the mover is Black. Returns int16, -1 where absent.
    """
    from_sq = np.asarray(from_sq, dtype=np.int32)
    to_sq = np.asarray(to_sq, dtype=np.int32)
    flip = np.where(np.asarray(black, dtype=bool), 56, 0)
    promo_lut = np.array([0, 0, 1, 2, 3, 0, 0], dtype=np.int32)  # none,P,N,B,R,Q,K
    code = promo_lut[np.asarray(promo_piece, dtype=np.int32)]
    return LUT[(((from_sq ^ flip) * 64) + (to_sq ^ flip)) * 4 + code]


def index_to_move(index: int, board: chess.Board) -> chess.Move:
    """The real move for vocabulary ``index`` in ``board`` (un-mirrored).

    A plain pawn move to the last rank becomes a queen promotion.
    """
    f, t, p = ENTRIES[index]
    if board.turn == chess.BLACK:
        f, t = f ^ 56, t ^ 56
    promotion = _PIECE_FROM_PROMO.get(p)
    if (
        promotion is None
        and board.piece_type_at(f) == chess.PAWN
        and chess.square_rank(t) in (0, 7)
    ):
        promotion = chess.QUEEN
    return chess.Move(f, t, promotion)


def legal_mask(board: chess.Board) -> np.ndarray:
    """Boolean mask over the vocabulary: True for each legal move in ``board``."""
    mask = np.zeros(VOCAB_SIZE, dtype=bool)
    for move in board.legal_moves:
        mask[move_to_index(move, board.turn)] = True
    return mask


def vocab_uci() -> list[str]:
    """The vocabulary as UCI strings from the mover's side (``e7e8n`` style)."""
    names = {0: "", 1: "n", 2: "b", 3: "r"}
    return [chess.square_name(f) + chess.square_name(t) + names[p] for f, t, p in ENTRIES]


@lru_cache(maxsize=1)
def vocab_sha256() -> str:
    """Fingerprint of the vocabulary; frozen for ``moves-v1`` by a test."""
    return hashlib.sha256("\n".join(vocab_uci()).encode()).hexdigest()
