# SPDX-License-Identifier: GPL-3.0-or-later
"""From a batch of records to network inputs and targets (NumPy only).

Both frameworks call :func:`make_batch` on the same records and wrap the
arrays (``torch.from_numpy``, ``jnp.asarray``), so they see identical inputs.

Context (the human variant's extra inputs), four small integers per position:

=============  =====================================================
``mover``      mover's rating bucket, 100 points wide (0 .. 30)
``opponent``   opponent's rating bucket (0 .. 30)
``tc``         time-control class (chessnn.core.targets, 0 .. 5)
``clock``      mover's clock before the move, bucketed (0 .. 7):
               0 unknown, then under 10 s, 30 s, 1 min, 2 min, 5 min,
               10 min, and 10 min or more
=============  =====================================================

Time spent on the move is *not* an input: it is known only after the move.
"""

import numpy as np

from chessnn.core import encoding, targets
from chessnn.data.records import U16_NONE

CONTEXT_FIELDS = ("mover", "opponent", "tc", "clock")
#: number of values of each context field (embedding table sizes)
CONTEXT_SIZES = {
    "mover": targets.N_RATING_BUCKETS,
    "opponent": targets.N_RATING_BUCKETS,
    "tc": len(targets.TC_NAMES),
    "clock": 8,
}
CLOCK_EDGES = np.array([10, 30, 60, 120, 300, 600])


def clock_bucket(clock) -> np.ndarray:
    c = np.asarray(clock, dtype=np.int64)
    b = 1 + np.searchsorted(CLOCK_EDGES, c, side="right")
    return np.where(c == U16_NONE, 0, b).astype(np.int64)


def context(records: np.ndarray) -> np.ndarray:
    """(N, 4) int64: mover bucket, opponent bucket, time-control class, clock bucket."""
    return np.stack(
        [
            targets.rating_bucket(records["mover_rating"]),
            targets.rating_bucket(records["opp_rating"]),
            records["tc_class"].astype(np.int64),
            clock_bucket(records["clock"]),
        ],
        axis=1,
    )


def make_batch(records: np.ndarray, view: str) -> dict[str, np.ndarray]:
    """Inputs and targets for one batch.

    ``x``: the board in the architecture's view; ``ctx``: (N, 4) context;
    ``move``: the move played (vocabulary index); ``wdl``: 0 win, 1 draw,
    2 loss for the mover.
    """
    x = getattr(encoding, view)(records)
    return {
        "x": x,
        "ctx": context(records),
        "move": records["move"].astype(np.int64),
        "wdl": targets.result_to_wdl_index(records["result"]),
    }
