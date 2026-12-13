# SPDX-License-Identifier: GPL-3.0-or-later
"""Targets and small conversions shared by every model.

Win probability from an engine evaluation follows the curve Lichess uses for
its accuracy and "winning chances" figures (scalachess ``eval.scala`` and lila
``winningChances.ts``, checked 2026-12-13)::

    winning_chances(cp) = 2 / (1 + exp(-0.00368208 * cp)) - 1      in [-1, 1]
    win_prob(cp)        = (1 + winning_chances(cp)) / 2             in [0, 1]

with centipawns clipped to [-1000, 1000] first, and a mate in ``m`` treated as
``(21 - min(10, |m|)) * 100`` centipawns with the sign of ``m``.
"""

import numpy as np

MULTIPLIER = -0.00368208
CP_CLIP = 1000

# Time-control classes, Lichess definitions (scalachess Speed.scala):
# estimated duration = base seconds + 40 * increment seconds.
ULTRABULLET, BULLET, BLITZ, RAPID, CLASSICAL, CORRESPONDENCE = range(6)
TC_NAMES = ("ultrabullet", "bullet", "blitz", "rapid", "classical", "correspondence")

RATING_BUCKET_WIDTH = 100
N_RATING_BUCKETS = 31  # 0-99, 100-199, ..., 3000+


def _raw_winning_chances(cp):
    return 2.0 / (1.0 + np.exp(MULTIPLIER * np.asarray(cp, dtype=np.float64))) - 1.0


def cp_to_win_prob(cp):
    """Centipawns (mover's side) -> win probability for the mover, Lichess curve."""
    cp = np.clip(np.asarray(cp, dtype=np.float64), -CP_CLIP, CP_CLIP)
    return (1.0 + _raw_winning_chances(cp)) / 2.0


def mate_to_win_prob(mate):
    """Mate in ``mate`` moves (positive: mover mates) -> win probability."""
    mate = np.asarray(mate, dtype=np.float64)
    cp = (21.0 - np.minimum(10.0, np.abs(mate))) * 100.0 * np.sign(mate)
    return (1.0 + _raw_winning_chances(cp)) / 2.0


def tc_class(base_seconds, increment_seconds):
    """Lichess speed class from a clock (``base+inc`` in seconds)."""
    est = np.asarray(base_seconds) + 40 * np.asarray(increment_seconds)
    return np.select(
        [est < 30, est < 180, est < 480, est < 1500], [ULTRABULLET, BULLET, BLITZ, RAPID], CLASSICAL
    ).astype(np.uint8)


def rating_bucket(rating):
    """100-point bucket index (0 for 0-99, ..., 30 for 3000 and above)."""
    r = np.asarray(rating, dtype=np.int64)
    return np.clip(r // RATING_BUCKET_WIDTH, 0, N_RATING_BUCKETS - 1)


def result_to_wdl_index(result):
    """Mover-relative result (+1, 0, -1) -> class index (0 win, 1 draw, 2 loss)."""
    return (1 - np.asarray(result, dtype=np.int64)).astype(np.int64)
