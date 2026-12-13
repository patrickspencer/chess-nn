# SPDX-License-Identifier: GPL-3.0-or-later
"""chess-nn: neural networks that learn chess from the Lichess open database.

Shared, framework-neutral code lives in ``chessnn.core`` and ``chessnn.data``
(NumPy only). PyTorch- and JAX-specific code lives elsewhere.
"""

from importlib.metadata import PackageNotFoundError, version

try:
    __version__ = version("chessnn")
except PackageNotFoundError:  # running from a source tree without installing
    __version__ = "0.0.0+unknown"
