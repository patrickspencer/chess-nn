# SPDX-License-Identifier: GPL-3.0-or-later
"""Legal moves of every test position, computed once and cached.

For a test set of N positions the cache holds, in CSR form:

- ``offsets`` (N + 1): position i's legal moves are ``offsets[i]:offsets[i+1]``
- ``moves`` (M,): their moves-v1 vocabulary indices
- ``gain`` (M,): material won by the move in pawns (captured piece P1 N3 B3
  R5 Q9, en passant 1, plus the promotion's gain: queen 8, rook 4, bishop
  and knight 2); the material-counting baseline uses it
- ``played`` (N,): index into ``moves`` of the move actually played

It is stored in ``$CHESSNN_DATA/cache/`` under the test set's manifest hash,
so a rebuilt test set never reuses a stale cache.
"""

import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import chess
import numpy as np

from chessnn.core import encoding, moves, paths

VALUES = {chess.PAWN: 1, chess.KNIGHT: 3, chess.BISHOP: 3, chess.ROOK: 5, chess.QUEEN: 9}
CHUNK = 20_000


def _legal_chunk(recs: np.ndarray):
    counts = np.zeros(len(recs), dtype=np.int64)
    mv: list[int] = []
    gain: list[int] = []
    played = np.full(len(recs), -1, dtype=np.int64)
    for i, r in enumerate(recs):
        board = encoding.to_board(
            r["board"],
            int(r["stm"]),
            int(r["castling"]),
            int(r["ep_file"]),
            int(r["halfmove"]),
            int(r["ply"]),
        )
        n = 0
        for m in board.legal_moves:
            idx = moves.move_to_index(m, board.turn)
            g = 0
            if board.is_en_passant(m):
                g = 1
            else:
                captured = board.piece_type_at(m.to_square)
                if captured:
                    g = VALUES[captured]
            if m.promotion:
                g += VALUES[m.promotion] - 1
            if idx == r["move"]:
                played[i] = len(mv)
            mv.append(idx)
            gain.append(g)
            n += 1
        counts[i] = n
    return counts, np.array(mv, dtype=np.int16), np.array(gain, dtype=np.int8), played


def compute(recs: np.ndarray, workers: int | None = None) -> dict[str, np.ndarray]:
    chunks = [np.array(recs[i : i + CHUNK]) for i in range(0, len(recs), CHUNK)]
    workers = workers or max(1, min(4, (os.cpu_count() or 2) - 2))
    if workers == 1 or len(chunks) == 1:
        parts = [_legal_chunk(c) for c in chunks]
    else:
        with ProcessPoolExecutor(workers) as ex:
            parts = list(ex.map(_legal_chunk, chunks))
    counts = np.concatenate([p[0] for p in parts])
    offsets = np.zeros(len(counts) + 1, dtype=np.int64)
    np.cumsum(counts, out=offsets[1:])
    if any((p[3] < 0).any() for p in parts):
        raise ValueError("a played move is not legal in its position: the test set is corrupt")
    # chunk-relative indices -> indices into the whole moves array
    played = np.concatenate([p[3] + offsets[i * CHUNK] for i, p in enumerate(parts)])
    return {
        "offsets": offsets,
        "moves": np.concatenate([p[1] for p in parts]),
        "gain": np.concatenate([p[2] for p in parts]),
        "played": played,
    }


def cache_path(testset: str, manifest_sha: str, limit: int | None = None) -> Path:
    part = f"-first{limit}" if limit else ""
    return paths.data_dir() / "cache" / f"legal-{testset}-{manifest_sha[:16]}{part}.npz"


def load(
    testset: str, manifest_sha: str, recs: np.ndarray, limit: int | None = None, log=print
) -> dict[str, np.ndarray]:
    """Legal moves of ``recs`` (the test set, or its first ``limit`` positions)."""
    path = cache_path(testset, manifest_sha, limit)
    if path.exists():
        with np.load(path) as z:
            return {k: z[k] for k in z.files}
    log(f"computing legal moves of {len(recs):,} positions (cached afterwards in {path})")
    out = compute(recs)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp.npz")
    np.savez(tmp, **out)
    tmp.replace(path)
    return out
