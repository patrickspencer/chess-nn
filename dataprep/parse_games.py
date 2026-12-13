# SPDX-License-Identifier: GPL-3.0-or-later
"""Replay games and write one rec-v1 record per position (multiprocess).

Movetext is tokenised here rather than with ``chess.pgn``: Lichess movetext
is regular (move numbers, SAN with optional ``!?`` annotations, ``{ ... }``
comments carrying ``[%clk h:mm:ss]`` and ``[%eval x]``, a result), and a
small tokenizer is several times faster than building a game tree. It is also
insulated from python-chess changes to PGN comment handling (2.0 made
comments lists).

Semantics, checked on 2026-11 games:

* ``[%eval x]`` after move *k* evaluates the position *after* move *k*,
  from White's side (pawns, or ``#n`` for mate in n, negative = Black
  mates). So the record of the position before move *k + 1* takes it, negated
  when Black is to move. The starting position has no evaluation.
* ``[%clk]`` after a move is the mover's clock after that move. On each
  side's first move Lichess shows the base time (no time is taken and no
  increment is added). So the clock before a move is the same side's previous
  ``%clk`` (the base time for its first move), and
  ``time_spent = clock_before + increment - clock_after``, clamped at 0;
  it is 0 on each side's first move.
"""

import re
from collections import Counter
from dataclasses import dataclass

import chess
import numpy as np

from chessnn.core import encoding
from chessnn.core.moves import encode_moves
from chessnn.data import records as R

_TOKEN = re.compile(r"\{([^}]*)\}|(\S+)")
_CLK = re.compile(r"\[%clk (\d+):(\d+):(\d+(?:\.\d+)?)\]")
_EVAL = re.compile(r"\[%eval (#?)(-?\d+(?:\.\d+)?)")
_MOVE_NUMBER = re.compile(r"^\d+\.(\.\.)?$")
_RESULTS = frozenset(("1-0", "0-1", "1/2-1/2", "*"))
_EVAL_CLIP = 32000


@dataclass
class GameInput:
    """What a worker needs to replay one game (small, cheap to pickle)."""

    movetext: str
    game_id: str
    white: str
    black: str
    white_rating: int
    black_rating: int
    tc_base: int
    tc_inc: int
    tc_class: int
    result: int  # White's view


def tokenize(movetext: str):
    """Return [(san, clk_seconds | None, eval_kind, eval_value)] in order."""
    out = []
    for comment, tok in _TOKEN.findall(movetext):
        if tok:
            if _MOVE_NUMBER.match(tok) or tok in _RESULTS or tok.startswith("$"):
                continue
            # a move number glued to the move ("1.e4") is not produced by Lichess
            out.append([tok.rstrip("!?"), None, R.EVAL_NONE, 0])
        elif out:
            m = _CLK.search(comment)
            if m:
                out[-1][1] = int(m[1]) * 3600 + int(m[2]) * 60 + int(float(m[3]))
            e = _EVAL.search(comment)
            if e:
                if e[1]:
                    out[-1][2], out[-1][3] = R.EVAL_MATE, int(e[2])
                else:
                    cp = round(float(e[2]) * 100)
                    out[-1][2], out[-1][3] = R.EVAL_CP, max(-_EVAL_CLIP, min(_EVAL_CLIP, cp))
    return out


class BadGame(Exception):
    pass


def replay(g: GameInput, min_plies: int):
    """Replay one game. Returns (columns dict of per-position lists, info) or raises BadGame."""
    moves = tokenize(g.movetext)
    if len(moves) < min_plies:
        raise BadGame("short")
    board = chess.Board()
    cols = {
        k: []
        for k in (
            "pawns knights bishops rooks queens kings white turn castling ep halfmove "
            "from to promo eval_kind eval clock spent"
        ).split()
    }
    has_clock = all(m[1] is not None for m in moves)
    has_eval = any(m[2] != R.EVAL_NONE for m in moves)
    last_clock = [g.tc_base, g.tc_base]  # by colour: 0 White, 1 Black
    first_move = [True, True]
    prev_eval = (R.EVAL_NONE, 0)
    for san, clk, ekind, evalue in moves:
        try:
            move = board.parse_san(san)
        except ValueError as exc:
            raise BadGame("bad_move") from exc
        side = 0 if board.turn == chess.WHITE else 1
        cols["pawns"].append(board.pawns)
        cols["knights"].append(board.knights)
        cols["bishops"].append(board.bishops)
        cols["rooks"].append(board.rooks)
        cols["queens"].append(board.queens)
        cols["kings"].append(board.kings)
        cols["white"].append(board.occupied_co[chess.WHITE])
        cols["turn"].append(side)
        cols["castling"].append(board.castling_rights)
        ep = -1
        if board.ep_square is not None and board.has_legal_en_passant():
            ep = chess.square_file(board.ep_square)
        cols["ep"].append(ep)
        cols["halfmove"].append(min(board.halfmove_clock, 255))
        cols["from"].append(move.from_square)
        cols["to"].append(move.to_square)
        cols["promo"].append(move.promotion or 0)
        kind, val = prev_eval
        if kind != R.EVAL_NONE and side == 1:
            val = -val
        cols["eval_kind"].append(kind)
        cols["eval"].append(val)
        if has_clock:
            before = last_clock[side]
            spent = 0 if first_move[side] else max(0, before + g.tc_inc - clk)
            cols["clock"].append(min(before, R.U16_NONE - 1))
            cols["spent"].append(min(spent, R.U16_NONE - 1))
            last_clock[side] = clk
        else:
            cols["clock"].append(R.U16_NONE)
            cols["spent"].append(R.U16_NONE)
        first_move[side] = False
        prev_eval = (ekind, evalue)
        board.push(move)
    return cols, {"plies": len(moves), "has_clock": has_clock, "has_eval": has_eval}


def encode_game_columns(cols: dict, g: GameInput) -> np.ndarray:
    """Vectorised encoding of one game's positions into rec-v1 records."""
    n = len(cols["turn"])
    rec = R.empty(n)
    btm = np.asarray(cols["turn"], dtype=bool)
    codes = encoding.codes_from_bitboards(
        cols["pawns"], cols["knights"], cols["bishops"], cols["rooks"], cols["queens"],
        cols["kings"], cols["white"], btm,
    )  # fmt: skip
    rec["board"] = encoding.pack(codes)
    rec["stm"] = btm
    rec["castling"] = encoding.castling_bits(np.asarray(cols["castling"], dtype=np.uint64), btm)
    rec["ep_file"] = cols["ep"]
    rec["halfmove"] = cols["halfmove"]
    rec["ply"] = np.arange(n)
    idx = encode_moves(cols["from"], cols["to"], cols["promo"], btm)
    if (idx < 0).any():
        raise BadGame("move_not_in_vocab")
    rec["move"] = idx
    rec["best_move"] = R.U16_NONE
    rec["eval_kind"] = cols["eval_kind"]
    rec["eval"] = cols["eval"]
    white_result = np.int8(g.result)
    rec["result"] = np.where(btm, -white_result, white_result)
    rec["tc_class"] = g.tc_class
    rec["tc_base"] = min(g.tc_base, R.U16_NONE - 1)
    rec["tc_inc"] = min(g.tc_inc, 255)
    rec["mover_rating"] = np.where(btm, g.black_rating, g.white_rating)
    rec["opp_rating"] = np.where(btm, g.white_rating, g.black_rating)
    clock = np.asarray(cols["clock"], dtype=np.int64)
    rec["clock"] = clock
    rec["time_spent"] = cols["spent"]
    flags = np.zeros(n, dtype=np.uint8)
    has_clock = clock != R.U16_NONE
    flags |= np.where(has_clock & (clock < R.LOW_CLOCK_SECONDS), R.FLAG_LOW_CLOCK, 0).astype(
        np.uint8
    )
    flags |= np.where(rec["ply"] < R.OPENING_PLIES, R.FLAG_OPENING, 0).astype(np.uint8)
    flags |= np.where(has_clock, R.FLAG_HAS_CLOCK, 0).astype(np.uint8)
    if any(k != R.EVAL_NONE for k in cols["eval_kind"]):
        flags |= R.FLAG_EVAL_GAME
    rec["flags"] = flags
    rec["source"] = R.SOURCE_GAME
    rec["mover_hash"] = np.where(btm, R.username_hash(g.black), R.username_hash(g.white))
    rec["game_hash"] = R.string_hash64(g.game_id)
    rec["pos_hash"] = R.position_hash(rec)
    return rec


GAME_COLUMNS = (
    "game_hash game_id white_hash black_hash white_rating black_rating tc_base tc_inc "
    "tc_class result plies has_clock has_eval"
).split()


def parse_chunk(games: list[GameInput], min_plies: int):
    """Worker entry point: replay and encode a list of games.

    Returns (records, game rows as a dict of lists, drop counts).
    """
    parts = []
    rows = {k: [] for k in GAME_COLUMNS}
    dropped = Counter()
    for g in games:
        try:
            cols, info = replay(g, min_plies)
            rec = encode_game_columns(cols, g)
        except BadGame as exc:
            dropped[str(exc)] += 1
            continue
        parts.append(rec)
        rows["game_hash"].append(int(rec["game_hash"][0]))
        rows["game_id"].append(g.game_id)
        rows["white_hash"].append(R.username_hash(g.white))
        rows["black_hash"].append(R.username_hash(g.black))
        rows["white_rating"].append(g.white_rating)
        rows["black_rating"].append(g.black_rating)
        rows["tc_base"].append(g.tc_base)
        rows["tc_inc"].append(g.tc_inc)
        rows["tc_class"].append(g.tc_class)
        rows["result"].append(g.result)
        rows["plies"].append(info["plies"])
        rows["has_clock"].append(info["has_clock"])
        rows["has_eval"].append(info["has_eval"])
    recs = np.concatenate(parts) if parts else R.empty(0)
    return recs, rows, dropped
