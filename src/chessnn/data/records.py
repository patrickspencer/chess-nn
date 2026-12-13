# SPDX-License-Identifier: GPL-3.0-or-later
"""The binary record format (``rec-v1``): one fixed-width record per position.

Records are a NumPy structured dtype (packed, little-endian), written to
``.npy`` shards that are read with ``numpy.load(..., mmap_mode="r")``. The
layout is specified here independently of Python so another implementation
can write identical bytes; ``dataprep/fixtures/golden`` pins it.

Unknown values use sentinels: ``0xFFFF`` for unsigned 16-bit fields,
``eval_kind == 0`` for "no evaluation", ``ep_file == -1`` for "no en passant".
"""

import hashlib

import numpy as np

RECORD_VERSION = "rec-v1"

U16_NONE = 0xFFFF

# Flags (bit values)
FLAG_LOW_CLOCK = 1  # mover had under LOW_CLOCK_SECONDS before the move
FLAG_OPENING = 2  # ply < OPENING_PLIES
FLAG_HAS_CLOCK = 4  # clock and time_spent are known
FLAG_EVAL_GAME = 8  # the game carries engine evaluations

LOW_CLOCK_SECONDS = 30
OPENING_PLIES = 10

# Sources
SOURCE_GAME, SOURCE_EVAL_FILE, SOURCE_PUZZLE = 0, 1, 2

# Evaluation kinds
EVAL_NONE, EVAL_CP, EVAL_MATE = 0, 1, 2

RECORD_DTYPE = np.dtype(
    [
        ("board", "u1", (32,)),  # enc-v1 packed board, mover's side
        ("stm", "u1"),  # side to move in the real game: 0 White, 1 Black
        ("castling", "u1"),  # 4 bits, mover-relative (see encoding)
        ("ep_file", "i1"),  # -1 none
        ("halfmove", "u1"),  # halfmove clock, capped at 255
        ("ply", "<u2"),  # plies played before this position
        ("move", "<u2"),  # moves-v1 index of the move played, or U16_NONE
        ("best_move", "<u2"),  # moves-v1 index of the engine's best move, or U16_NONE
        ("eval_kind", "u1"),  # EVAL_NONE / EVAL_CP / EVAL_MATE
        ("eval", "<i2"),  # mover's side: centipawns (clipped to +-32000) or mate in N moves
        ("result", "i1"),  # game result for the mover: +1 win, 0 draw, -1 loss
        ("tc_class", "u1"),  # chessnn.core.targets time-control class
        ("tc_base", "<u2"),  # initial clock, seconds
        ("tc_inc", "u1"),  # increment, seconds
        ("mover_rating", "<u2"),
        ("opp_rating", "<u2"),
        ("clock", "<u2"),  # mover's clock before the move, seconds, or U16_NONE
        ("time_spent", "<u2"),  # seconds spent on the move, or U16_NONE
        ("flags", "u1"),
        ("source", "u1"),
        ("mover_hash", "<u4"),  # hash of the mover's username (for "unseen player" slices)
        ("pos_hash", "<u8"),  # position hash, see position_hash()
        ("game_hash", "<u8"),  # hash of the game id
    ]
)
RECORD_SIZE = RECORD_DTYPE.itemsize


def empty(n: int) -> np.ndarray:
    return np.zeros(n, dtype=RECORD_DTYPE)


def _mix64(x: np.ndarray) -> np.ndarray:
    """splitmix64 finaliser, on uint64 arrays (wrapping arithmetic)."""
    x = x.copy()
    x ^= x >> np.uint64(30)
    x *= np.uint64(0xBF58476D1CE4E5B9)
    x ^= x >> np.uint64(27)
    x *= np.uint64(0x94D049BB133111EB)
    x ^= x >> np.uint64(31)
    return x


def position_hash(records: np.ndarray) -> np.ndarray:
    """64-bit hash of the position itself: board, side to move, castling, en passant.

    Move counters, ratings and everything else are excluded, so the same
    position reached in two games has the same hash. Definition (all uint64,
    wrapping): read the 32 board bytes as four little-endian words w0..w3 and
    let w4 = stm | castling << 8 | (ep_file + 1) << 16; then
    ``h = 0x9E3779B97F4A7C15; for w in w0..w4: h = mix64(h ^ w) `` where mix64
    is the splitmix64 finaliser.
    """
    with np.errstate(over="ignore"):
        words = np.ascontiguousarray(records["board"]).view("<u8").reshape(-1, 4)
        extra = (
            records["stm"].astype(np.uint64)
            | (records["castling"].astype(np.uint64) << np.uint64(8))
            | ((records["ep_file"].astype(np.int64) + 1).astype(np.uint64) << np.uint64(16))
        )
        h = np.full(len(records), 0x9E3779B97F4A7C15, dtype=np.uint64)
        for w in (words[:, 0], words[:, 1], words[:, 2], words[:, 3], extra):
            h = _mix64(h ^ w)
    return h


def string_hash64(s: str) -> int:
    """64-bit hash of a string (BLAKE2b, 8-byte digest, little-endian)."""
    return int.from_bytes(hashlib.blake2b(s.encode(), digest_size=8).digest(), "little")


def string_hash32(s: str) -> int:
    """32-bit hash of a string (BLAKE2b, 4-byte digest, little-endian)."""
    return int.from_bytes(hashlib.blake2b(s.encode(), digest_size=4).digest(), "little")


def username_hash(name: str) -> int:
    """Lichess usernames are case-insensitive."""
    return string_hash32(name.lower())
