# SPDX-License-Identifier: GPL-3.0-or-later
"""Board encoding (``enc-v1``).

A position is stored from the point of view of the side to move: when Black is
to move the board is mirrored vertically and the colours are swapped, so the
mover's pieces always start on ranks 1-2 and move up.

Stored form (in each record): 64 squares x 4 bits = 32 bytes. Square ``s``
(python-chess numbering, a1 = 0) is the low nibble of byte ``s // 2`` when
``s`` is even and the high nibble when odd. Piece codes:

====  ========================================
0     empty
1-6   mover's pawn, knight, bishop, rook, queen, king
7-12  opponent's pawn, knight, bishop, rook, queen, king
====  ========================================

Castling rights are 4 bits (1 mover king side, 2 mover queen side, 4 opponent
king side, 8 opponent queen side); the en passant file (0-7, or -1) is kept
only when an en passant capture is actually legal, as in a FEN with "legal"
en passant.

Views built from records for the networks (all NumPy):

* :func:`tokens`: ``(N, 64)`` piece codes, for the transformer;
* :func:`planes`: ``(N, 19, 8, 8)`` float32, channels-first, for the resnet.
  Channels 0-11 one-hot pieces (codes 1-12), 12-15 castling bits as constant
  planes, 16 the en passant target square, 17 the halfmove clock / 100 as a
  constant plane, 18 all ones (lets a padded convolution see the board edge).
  Row ``r`` is rank ``r + 1`` from the mover's side, column ``c`` is file ``c``;
* :func:`flat`: ``(N, 781)`` float32 for the mlp: 768 one-hot piece-squares,
  4 castling bits, 8 en passant file one-hot, 1 halfmove clock / 100.
"""

import chess
import numpy as np

ENCODING_VERSION = "enc-v1"
N_PIECE_CODES = 13
PLANES = 19
FLAT_SIZE = 64 * 12 + 4 + 8 + 1

_SHIFTS = np.arange(64, dtype=np.uint64)


def _bits(bb: np.ndarray) -> np.ndarray:
    """(N,) uint64 bitboards -> (N, 64) bool, square-indexed."""
    return ((bb[:, None] >> _SHIFTS[None, :]) & np.uint64(1)).astype(bool)


def _flip_vertical(bb: np.ndarray) -> np.ndarray:
    """Mirror bitboards a1 <-> a8 (reverse the byte order of each uint64)."""
    return bb.byteswap()


def codes_from_bitboards(pawns, knights, bishops, rooks, queens, kings, white, black_to_move):
    """Vectorised piece codes, from python-chess bitboards.

    All inputs are length-N arrays (uint64 for bitboards, bool for
    ``black_to_move``). Returns (N, 64) uint8 codes from the mover's side.
    """
    pieces = [
        np.asarray(x, dtype=np.uint64) for x in (pawns, knights, bishops, rooks, queens, kings)
    ]
    white = np.asarray(white, dtype=np.uint64)
    btm = np.asarray(black_to_move, dtype=bool)
    occupied = pieces[0] | pieces[1] | pieces[2] | pieces[3] | pieces[4] | pieces[5]
    mover = np.where(btm, occupied & ~white, white)
    opponent = occupied & ~mover
    codes = np.zeros((len(white), 64), dtype=np.uint8)
    for i, bb in enumerate(pieces):
        for side, offset in ((mover, 1), (opponent, 7)):
            sel = bb & side
            sel = np.where(btm, _flip_vertical(sel), sel)
            codes[_bits(sel)] = i + offset
    return codes


def pack(codes: np.ndarray) -> np.ndarray:
    """(N, 64) codes -> (N, 32) packed bytes."""
    codes = np.asarray(codes, dtype=np.uint8)
    return (codes[:, 0::2] | (codes[:, 1::2] << 4)).astype(np.uint8)


def unpack(packed: np.ndarray) -> np.ndarray:
    """(N, 32) packed bytes -> (N, 64) codes."""
    packed = np.asarray(packed, dtype=np.uint8)
    out = np.empty((packed.shape[0], 64), dtype=np.uint8)
    out[:, 0::2] = packed & 0x0F
    out[:, 1::2] = packed >> 4
    return out


def castling_bits(rights: np.ndarray, black_to_move: np.ndarray) -> np.ndarray:
    """python-chess ``castling_rights`` bitmasks -> 4-bit mover-relative flags."""
    rights = np.asarray(rights, dtype=np.uint64)
    btm = np.asarray(black_to_move, dtype=bool)

    def has(sq):
        return ((rights >> np.uint64(sq)) & np.uint64(1)).astype(np.uint8)

    wk, wq, bk, bq = has(chess.H1), has(chess.A1), has(chess.H8), has(chess.A8)
    white_view = wk | (wq << 1) | (bk << 2) | (bq << 3)
    black_view = bk | (bq << 1) | (wk << 2) | (wq << 3)
    return np.where(btm, black_view, white_view).astype(np.uint8)


def board_fields(board: chess.Board) -> dict:
    """Encode one python-chess board (slow path, for tests and play)."""
    btm = np.array([board.turn == chess.BLACK])
    codes = codes_from_bitboards(
        [board.pawns],
        [board.knights],
        [board.bishops],
        [board.rooks],
        [board.queens],
        [board.kings],
        [board.occupied_co[chess.WHITE]],
        btm,
    )
    ep = -1
    if board.ep_square is not None and board.has_legal_en_passant():
        ep = chess.square_file(board.ep_square)
    return {
        "board": pack(codes)[0],
        "stm": int(btm[0]),
        "castling": int(castling_bits(np.array([board.castling_rights], dtype=np.uint64), btm)[0]),
        "ep_file": ep,
        "halfmove": min(board.halfmove_clock, 255),
        "fullmove": board.fullmove_number,
    }


_PIECE_OF_CODE = {
    **{c: chess.Piece(c, True) for c in range(1, 7)},
    **{c: chess.Piece(c - 6, False) for c in range(7, 13)},
}


def to_board(
    packed_board, stm: int, castling: int, ep_file: int, halfmove: int, ply: int
) -> chess.Board:
    """Rebuild the real python-chess board from stored fields (inverse of encoding)."""
    codes = unpack(np.asarray(packed_board, dtype=np.uint8)[None, :])[0]
    black = bool(stm)
    board = chess.Board(None)
    for sq in range(64):
        c = int(codes[sq])
        if c:
            p = _PIECE_OF_CODE[c]  # colour True = mover
            real_sq = sq ^ 56 if black else sq
            board.set_piece_at(real_sq, chess.Piece(p.piece_type, p.color != black))
    board.turn = not black
    mover_k, mover_q, opp_k, opp_q = (bool(castling & b) for b in (1, 2, 4, 8))
    white_k, white_q, black_k, black_q = (
        (opp_k, opp_q, mover_k, mover_q) if black else (mover_k, mover_q, opp_k, opp_q)
    )
    rights = 0
    for flag, sq in (
        (white_k, chess.H1),
        (white_q, chess.A1),
        (black_k, chess.H8),
        (black_q, chess.A8),
    ):
        if flag:
            rights |= chess.BB_SQUARES[sq]
    board.castling_rights = rights
    if ep_file >= 0:
        board.ep_square = chess.square(ep_file, 2 if black else 5)
    board.halfmove_clock = int(halfmove)
    board.fullmove_number = int(ply) // 2 + 1
    return board


# --- views for the networks -------------------------------------------------


def tokens(records: np.ndarray) -> np.ndarray:
    """(N, 64) uint8 piece codes."""
    return unpack(records["board"])


def planes(records: np.ndarray) -> np.ndarray:
    """(N, 19, 8, 8) float32 planes, channels first."""
    codes = unpack(records["board"])
    n = codes.shape[0]
    out = np.zeros((n, PLANES, 64), dtype=np.float32)
    rows = np.arange(n)[:, None]
    sq = np.arange(64)[None, :]
    occ = codes > 0
    ch = codes.astype(np.int64) - 1
    out[np.broadcast_to(rows, codes.shape)[occ], ch[occ], np.broadcast_to(sq, codes.shape)[occ]] = (
        1.0
    )
    castling = records["castling"]
    for i in range(4):
        out[:, 12 + i, :] = ((castling >> i) & 1)[:, None]
    ep = records["ep_file"].astype(np.int64)
    has_ep = ep >= 0
    out[np.nonzero(has_ep)[0], 16, 40 + ep[has_ep]] = 1.0  # target square on rank 6 (mover's side)
    out[:, 17, :] = (records["halfmove"].astype(np.float32) / 100.0)[:, None]
    out[:, 18, :] = 1.0
    return out.reshape(n, PLANES, 8, 8)


def flat(records: np.ndarray) -> np.ndarray:
    """(N, 781) float32 vector."""
    codes = unpack(records["board"])
    n = codes.shape[0]
    out = np.zeros((n, FLAT_SIZE), dtype=np.float32)
    occ = codes > 0
    rows = np.broadcast_to(np.arange(n)[:, None], codes.shape)
    sq = np.broadcast_to(np.arange(64)[None, :], codes.shape)
    out[rows[occ], (codes.astype(np.int64)[occ] - 1) * 64 + sq[occ]] = 1.0
    castling = records["castling"]
    for i in range(4):
        out[:, 768 + i] = (castling >> i) & 1
    ep = records["ep_file"].astype(np.int64)
    has_ep = ep >= 0
    out[np.nonzero(has_ep)[0], 772 + ep[has_ep]] = 1.0
    out[:, 780] = records["halfmove"].astype(np.float32) / 100.0
    return out
