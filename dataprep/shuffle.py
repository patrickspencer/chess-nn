# SPDX-License-Identifier: GPL-3.0-or-later
"""Write records as pre-shuffled shards.

Positions from one game are strongly correlated, so a split's records are
shuffled across games once, here, and training then reads shards in order
(the loader still adds its own seeded shard order and per-shard permutation).

The ``small`` recipe fits in memory (about 20 million records x 80 bytes =
1.6 GB), so this is a single in-memory permutation. ``medium`` will need a
two-pass bucket shuffle; that waits for milestone 9.
"""

from pathlib import Path

import numpy as np

from chessnn.data.manifest import sha256_file


def write_shards(
    records: np.ndarray,
    folder: Path,
    seed: int,
    shard_records: int,
    prefix: str = "shard",
    on_shard=None,
) -> list[dict]:
    """Shuffle ``records`` with ``seed`` and write ``prefix-00000.npy`` ... into ``folder``.

    Returns manifest entries (path relative to the parent of ``folder``,
    records, sha256). ``on_shard()`` is called after each shard is written.
    """
    folder.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    perm = rng.permutation(len(records))
    entries = []
    n_shards = max(1, -(-len(records) // shard_records))
    # equal-sized shards rather than a full ones and a small last one
    bounds = np.linspace(0, len(records), n_shards + 1).astype(np.int64)
    for i in range(n_shards):
        idx = np.sort(perm[bounds[i] : bounds[i + 1]])
        part = records[idx]
        # undo the sort: the shard keeps the random order
        part = part[np.argsort(np.argsort(perm[bounds[i] : bounds[i + 1]]))]
        path = folder / f"{prefix}-{i:05d}.npy"
        np.save(path, part)
        entries.append(
            {
                "path": f"{folder.name}/{path.name}",
                "records": int(len(part)),
                "sha256": sha256_file(path),
            }
        )
        if on_shard is not None:
            on_shard()
    return entries
