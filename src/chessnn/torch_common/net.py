# SPDX-License-Identifier: GPL-3.0-or-later
"""The network around an architecture's body: context embedding in, heads out.

::

    board view ─┐
                ├─> Body (models/<arch>/torch_model.py) ─> features ─┬─> policy (N, 1858)
    context ─> ContextEmbedding ─┘                                   └─> value  (N, 3)

The body decides how to use the context vector (the mlp concatenates it to
its input). The heads are plain linear layers: policy logits over the move
vocabulary, value logits for win / draw / loss from the mover's side.
"""

import torch
from torch import nn

from chessnn.core import features, registry
from chessnn.core.config import RunConfig
from chessnn.core.moves import VOCAB_SIZE

#: embedding width of each context field
CONTEXT_DIMS = {"mover": 32, "opponent": 32, "tc": 8, "clock": 8}


class ContextEmbedding(nn.Module):
    """(N, 4) integer context -> (N, 80) float: one learned table per field."""

    def __init__(self):
        super().__init__()
        self.tables = nn.ModuleDict(
            {
                name: nn.Embedding(features.CONTEXT_SIZES[name], CONTEXT_DIMS[name])
                for name in features.CONTEXT_FIELDS
            }
        )
        self.out_features = sum(CONTEXT_DIMS.values())

    def forward(self, ctx: torch.Tensor) -> torch.Tensor:
        parts = [self.tables[name](ctx[:, i]) for i, name in enumerate(features.CONTEXT_FIELDS)]
        return torch.cat(parts, dim=1)


class ChessNet(nn.Module):
    def __init__(self, cfg: RunConfig):
        super().__init__()
        module = registry.import_model(cfg.arch, "torch")
        self.context = ContextEmbedding() if cfg.use_context else None
        ctx_features = self.context.out_features if self.context is not None else 0
        self.body = module.Body(
            input_shape=registry.input_shape(cfg.arch), ctx_features=ctx_features, **cfg.model
        )
        self.policy = nn.Linear(self.body.out_features, VOCAB_SIZE)
        self.value = nn.Linear(self.body.out_features, 3)

    def forward(self, x: torch.Tensor, ctx: torch.Tensor) -> dict[str, torch.Tensor]:
        c = self.context(ctx) if self.context is not None else None
        h = self.body(x, c)
        return {"policy": self.policy(h), "value": self.value(h)}


def n_params(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())


def to_tensors(batch: dict, device: torch.device) -> dict[str, torch.Tensor]:
    return {k: torch.from_numpy(v).to(device, non_blocking=True) for k, v in batch.items()}
