# SPDX-License-Identifier: GPL-3.0-or-later
"""Split PGN text into games and filter them on headers alone.

No chess logic runs here: a game is kept or dropped from its tag pairs, so
this stage is fast (the plan measured about 120,000 games/s). Every reason a
game is dropped is counted, and the counts go into the manifest.

Filters (plan 4.3, with the thresholds measured in milestone 1):

* standard chess only: no ``Variant`` or ``FEN`` tag;
* no player with the ``BOT`` title;
* ``Termination`` is ``Normal`` or ``Time forfeit``;
* both ratings present and within [min_rating, max_rating];
* ``|WhiteRatingDiff|`` and ``|BlackRatingDiff|`` at most ``max_rating_diff``
  (a proxy for provisional ratings; 30 was chosen from the measured
  distribution, see the decision log);
* time-control class in the allowed set (Lichess classes, base + 40 x inc);
* a result of 1-0, 0-1 or 1/2-1/2.

Games shorter than ``min_plies`` and games with an illegal or unparsable move
are dropped later, by the parser, which counts them too.
"""

import re
from collections import Counter
from dataclasses import dataclass, field

import numpy as np

from chessnn.core.targets import TC_NAMES, tc_class

_TAG = re.compile(rb'^\[(\w+) "((?:[^"\\]|\\.)*)"\]\s*$', re.M)
_EVENT_SPLIT = b"\n\n[Event "
RESULTS = {"1-0": 1, "0-1": -1, "1/2-1/2": 0}


@dataclass
class Filters:
    min_rating: int = 600
    max_rating: int = 2800
    max_rating_diff: int = 30
    tc_classes: tuple[str, ...] = ("blitz", "rapid")
    terminations: tuple[str, ...] = ("Normal", "Time forfeit")
    min_plies: int = 10

    @classmethod
    def from_dict(cls, d: dict) -> "Filters":
        d = dict(d)
        for k in ("tc_classes", "terminations"):
            if k in d:
                d[k] = tuple(d[k])
        return cls(**d)

    def as_dict(self) -> dict:
        return {
            "min_rating": self.min_rating,
            "max_rating": self.max_rating,
            "max_rating_diff": self.max_rating_diff,
            "tc_classes": list(self.tc_classes),
            "terminations": list(self.terminations),
            "min_plies": self.min_plies,
        }


@dataclass
class Game:
    headers: dict[str, str]
    movetext: str
    game_id: str
    white_rating: int
    black_rating: int
    tc_base: int
    tc_inc: int
    tc_class: int
    result: int  # +1 White won, 0 draw, -1 Black won

    @property
    def avg_rating(self) -> int:
        return (self.white_rating + self.black_rating) // 2


@dataclass
class Counts:
    seen: int = 0
    kept: int = 0
    dropped: Counter = field(default_factory=Counter)

    def add(self, other: "Counts") -> None:
        self.seen += other.seen
        self.kept += other.kept
        self.dropped.update(other.dropped)

    def as_dict(self) -> dict:
        return {"seen": self.seen, "kept": self.kept, "dropped": dict(sorted(self.dropped.items()))}


def split_games(text: bytes, whole: bool) -> list[bytes]:
    """Split PGN text into games.

    With ``whole`` False (a slice cut at arbitrary bytes), the partial game at
    each end is dropped: only games lying between two ``[Event`` starts are
    returned. With ``whole`` True the text is a complete file.
    """
    parts = text.split(_EVENT_SPLIT)
    if whole:
        if parts and parts[0].startswith(b"[Event "):
            parts[0] = parts[0][len(b"[Event ") :]
        parts = [p for p in parts if p.strip()]
        return [b"[Event " + p for p in parts]
    # parts[0] is the tail of a game cut by the slice start (or the start of
    # the first game if the slice began exactly on it, which we drop anyway);
    # parts[-1] may be cut by the slice end.
    return [b"[Event " + p for p in parts[1:-1]]


def parse_time_control(tc: str) -> tuple[int, int] | None:
    if "+" not in tc:
        return None  # "-" (correspondence) or malformed
    base, inc = tc.split("+", 1)
    if not (base.isdigit() and inc.isdigit()):
        return None
    return int(base), int(inc)


def _int(s: str | None) -> int | None:
    if s is None:
        return None
    try:
        return int(s)
    except ValueError:
        return None


def check(raw: bytes, flt: Filters, counts: Counts) -> Game | None:
    """Parse one game's headers and apply the filters. Counts every outcome."""
    counts.seen += 1
    head, sep, movetext = raw.partition(b"\n\n")
    if not sep:
        counts.dropped["malformed"] += 1
        return None
    h = {k.decode(): v.decode("utf-8", "replace") for k, v in _TAG.findall(head)}

    def drop(reason: str) -> None:
        counts.dropped[reason] += 1

    if "Variant" in h or "FEN" in h:
        return drop("variant_or_fen")
    if h.get("WhiteTitle") == "BOT" or h.get("BlackTitle") == "BOT":
        return drop("bot")
    if h.get("Termination") not in flt.terminations:
        return drop("termination")
    result = RESULTS.get(h.get("Result", ""))
    if result is None:
        return drop("result")
    tc = parse_time_control(h.get("TimeControl", ""))
    if tc is None:
        return drop("time_control")
    cls = int(tc_class(*tc))
    if TC_NAMES[cls] not in flt.tc_classes:
        return drop(f"tc_{TC_NAMES[cls]}")
    wr, br = _int(h.get("WhiteElo")), _int(h.get("BlackElo"))
    if wr is None or br is None:
        return drop("rating_missing")
    if not (flt.min_rating <= wr <= flt.max_rating and flt.min_rating <= br <= flt.max_rating):
        return drop("rating_range")
    wd, bd = _int(h.get("WhiteRatingDiff")), _int(h.get("BlackRatingDiff"))
    if wd is None or bd is None:
        return drop("rating_diff_missing")
    if abs(wd) > flt.max_rating_diff or abs(bd) > flt.max_rating_diff:
        return drop("provisional")
    site = h.get("Site", "")
    game_id = site.rsplit("/", 1)[-1]
    if not game_id:
        return drop("no_site")
    counts.kept += 1
    return Game(
        headers=h,
        movetext=movetext.decode("utf-8", "replace"),
        game_id=game_id,
        white_rating=wr,
        black_rating=br,
        tc_base=tc[0],
        tc_inc=tc[1],
        tc_class=cls,
        result=result,
    )


def rating_buckets(flt: Filters, width: int = 100) -> np.ndarray:
    """Average-rating buckets used for balancing: 600, 700, ..., 2700."""
    return np.arange(flt.min_rating, flt.max_rating, width)
