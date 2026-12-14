# SPDX-License-Identifier: GPL-3.0-or-later
import numpy as np
import pytest

torch = pytest.importorskip("torch")

from chessnn.core import config, features  # noqa: E402
from chessnn.core.moves import VOCAB_SIZE  # noqa: E402
from chessnn.data.records import empty  # noqa: E402
from chessnn.torch_common import net  # noqa: E402


def test_preset_loads():
    cfg = config.load("mlp", "human", "s")
    assert cfg.name == "mlp-human-s-pt"
    assert cfg.model == {"hidden": 512, "layers": 3}


@pytest.mark.parametrize("use_context", [True, False])
def test_shapes(use_context):
    cfg = config.load("mlp", "human", "s")
    cfg.use_context = use_context
    model = net.ChessNet(cfg)
    recs = empty(5)
    recs["mover_rating"] = 1500
    recs["clock"] = 0xFFFF
    b = net.to_tensors(features.make_batch(recs, "flat"), torch.device("cpu"))
    out = model(b["x"], b["ctx"])
    assert out["policy"].shape == (5, VOCAB_SIZE)
    assert out["value"].shape == (5, 3)
    assert np.isfinite(out["policy"].detach().numpy()).all()
