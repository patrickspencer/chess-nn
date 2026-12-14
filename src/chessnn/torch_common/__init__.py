# SPDX-License-Identifier: GPL-3.0-or-later
"""Pieces shared by every PyTorch model: context embedding, heads, loss,
training loop, checkpoints. Each architecture supplies only its network body
(``models/<arch>/torch_model.py``)."""
