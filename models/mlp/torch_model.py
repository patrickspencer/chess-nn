# SPDX-License-Identifier: GPL-3.0-or-later
"""PyTorch body of the mlp: flat board (781 values) plus context, then
``layers`` fully connected layers of width ``hidden`` with ReLU.

The heads (policy, value) and the context embedding are shared by every
architecture and live in ``chessnn.torch_common.net``.
"""

import torch
from torch import nn


class Body(nn.Module):
    def __init__(self, input_shape, ctx_features: int = 0, hidden: int = 512, layers: int = 3):
        super().__init__()
        (n_in,) = input_shape
        dims = [n_in + ctx_features] + [hidden] * layers
        self.layers = nn.ModuleList(nn.Linear(a, b) for a, b in zip(dims, dims[1:], strict=False))
        self.out_features = hidden

    def forward(self, x: torch.Tensor, ctx: torch.Tensor | None) -> torch.Tensor:
        h = x if ctx is None else torch.cat([x, ctx], dim=1)
        for layer in self.layers:
            h = torch.relu(layer(h))
        return h
