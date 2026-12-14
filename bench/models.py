# SPDX-License-Identifier: GPL-3.0-or-later
"""Run a trained model over the test set, and time it.

The model sees the same inputs as in training (board view and context from
the record). Its policy logits are gathered at the legal moves: the softmax
mass outside them is the illegal mass, and the log-probabilities are
renormalised over the legal moves before scoring.
"""

import json
import time
from pathlib import Path

import numpy as np

from chessnn.core import features, registry
from chessnn.core.config import RunConfig


def load_torch(run_dir: Path, device: str = "cpu"):
    import torch

    from chessnn.torch_common import checkpoint, net

    cfg = RunConfig.from_dict(json.loads((run_dir / "config.json").read_text()))
    model = net.ChessNet(cfg)
    checkpoint.load_weights(model, run_dir / checkpoint.WEIGHTS)
    model.eval().to(torch.device(device))
    return cfg, model


def predict_torch(model, cfg, legal: dict, recs: np.ndarray, device="cpu", batch=4096) -> dict:
    import torch

    from chessnn.torch_common import net

    view = registry.view(cfg.arch)
    off = legal["offsets"]
    counts = np.diff(off)
    logp = np.empty(len(legal["moves"]))
    illegal = np.empty(len(recs))
    value = np.empty((len(recs), 3))
    dev = torch.device(device)
    with torch.no_grad():
        for i in range(0, len(recs), batch):
            r = recs[i : i + batch]
            b = net.to_tensors(features.make_batch(np.asarray(r), view), dev)
            out = model(b["x"], b["ctx"])
            lp = torch.log_softmax(out["policy"].float(), 1).cpu().numpy().astype(np.float64)
            value[i : i + len(r)] = torch.softmax(out["value"].float(), 1).cpu().numpy()
            a, z = off[i], off[i + len(r)]
            c = counts[i : i + len(r)]
            rows = np.repeat(np.arange(len(r)), c)
            g = lp[rows, legal["moves"][a:z].astype(np.int64)]
            mass = np.add.reduceat(np.exp(g), off[i : i + len(r)] - a)
            illegal[i : i + len(r)] = 1 - mass
            logp[a:z] = g - np.log(np.repeat(mass, c))
    return {"scores": logp, "logp": logp, "illegal": illegal, "value": value}


def inference_speed(model, cfg, recs: np.ndarray, seconds: float = 3.0) -> dict:
    """Positions per second on one CPU thread, at batch 1 and batch 256.

    Measured from records to output (input preparation included), after a
    warm-up, on the CPU with ``torch.set_num_threads(1)``.
    """
    import torch

    from chessnn.torch_common import net

    view = registry.view(cfg.arch)
    old = torch.get_num_threads()
    torch.set_num_threads(1)
    model = model.to("cpu")
    out = {}
    try:
        for bs in (1, 256):
            n = done = 0
            t0 = None
            with torch.no_grad():
                while True:
                    r = np.asarray(recs[(n * bs) % (len(recs) - bs) :][:bs])
                    b = net.to_tensors(features.make_batch(r, view), torch.device("cpu"))
                    model(b["x"], b["ctx"])
                    n += 1
                    if n == 5:
                        t0 = time.perf_counter()
                    elif n > 5:
                        done += bs
                        if time.perf_counter() - t0 > seconds:
                            break
            out[f"batch_{bs}"] = round(done / (time.perf_counter() - t0))
    finally:
        torch.set_num_threads(old)
    out["unit"] = "positions/s, one CPU thread, records to outputs"
    return out
