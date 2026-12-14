# SPDX-License-Identifier: GPL-3.0-or-later
"""Loss and training metrics (the formulas are in the evaluation chapter).

Human variant::

    policy = cross_entropy(policy_logits, move played)          (nats)
    value  = cross_entropy(value_logits, game result as W/D/L)  (nats)
    loss   = policy + value_weight * value

No legal-move masking in training: the probability a model puts on illegal
moves is reported by the benchmark instead.
"""

import torch
import torch.nn.functional as F


def losses(out: dict, batch: dict, value_weight: float) -> dict[str, torch.Tensor]:
    policy = F.cross_entropy(out["policy"], batch["move"])
    value = F.cross_entropy(out["value"], batch["wdl"])
    return {"loss": policy + value_weight * value, "policy": policy, "value": value}


@torch.no_grad()
def counts(out: dict, batch: dict) -> dict[str, torch.Tensor]:
    """Correct predictions in the batch (summed, still on the device)."""
    return {
        "top1": (out["policy"].argmax(1) == batch["move"]).sum(),
        "value_acc": (out["value"].argmax(1) == batch["wdl"]).sum(),
    }
