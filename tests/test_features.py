# SPDX-License-Identifier: GPL-3.0-or-later
import numpy as np

from chessnn.core import features
from chessnn.data.records import U16_NONE, empty


def test_clock_bucket():
    got = features.clock_bucket([U16_NONE, 0, 9, 10, 59, 60, 299, 600, 5000])
    assert got.tolist() == [0, 1, 1, 2, 3, 4, 5, 7, 7]


def test_context_and_targets():
    r = empty(3)
    r["mover_rating"] = [650, 1999, 3100]
    r["opp_rating"] = [700, 2000, 0]
    r["tc_class"] = [2, 3, 2]
    r["clock"] = [U16_NONE, 45, 700]
    r["result"] = [1, 0, -1]
    r["move"] = [5, 6, 7]
    b = features.make_batch(r, "flat")
    assert b["ctx"].tolist() == [[6, 7, 2, 0], [19, 20, 3, 3], [30, 0, 2, 7]]
    assert b["wdl"].tolist() == [0, 1, 2]
    assert b["x"].shape == (3, 781) and b["x"].dtype == np.float32
    assert (b["ctx"].max(0) < [features.CONTEXT_SIZES[f] for f in features.CONTEXT_FIELDS]).all()
