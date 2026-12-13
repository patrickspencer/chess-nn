# SPDX-License-Identifier: GPL-3.0-or-later
"""Assign games to splits, and the leak assertions that fail a build.

Rules (plan 4.5): split by game, never by position; train, validation and
test come from different calendar months, test the most recent; test sets are
frozen. The assertions here run at the end of every build and raise
:class:`LeakError` on any violation.
"""

import numpy as np

from chessnn.data.records import string_hash64


class LeakError(AssertionError):
    pass


def hash_split(game_id: str, fractions: dict[str, int]) -> str:
    """Assign a game to a split by its id hash (the ``tiny`` recipe only).

    ``fractions`` maps split names to integer percentages summing to 100.
    """
    if sum(fractions.values()) != 100:
        raise ValueError("split percentages must sum to 100")
    r = string_hash64("split:" + game_id) % 100
    acc = 0
    for name, pct in fractions.items():
        acc += pct
        if r < acc:
            return name
    raise AssertionError("unreachable")


def assert_months(split_months: dict[str, list[str]], test_split: str | None) -> None:
    """Months of different splits are disjoint; the test month is the latest."""
    seen: dict[str, str] = {}
    for name, months in split_months.items():
        for m in months:
            if m in seen and seen[m] != name:
                raise LeakError(f"month {m} is in both {seen[m]} and {name}")
            seen[m] = name
    if test_split and test_split in split_months:
        test_first = min(split_months[test_split])
        for name, months in split_months.items():
            if name != test_split and months and max(months) >= test_first:
                raise LeakError(
                    f"split {name} has month {max(months)} not before test {test_first}"
                )


def assert_disjoint_games(game_hashes: dict[str, np.ndarray]) -> None:
    """No game hash appears twice within a split or in two splits."""
    names = list(game_hashes)
    for name in names:
        h = game_hashes[name]
        if len(np.unique(h)) != len(h):
            raise LeakError(f"duplicate games inside split {name}")
    for i, a in enumerate(names):
        for b in names[i + 1 :]:
            common = np.intersect1d(game_hashes[a], game_hashes[b])
            if len(common):
                raise LeakError(f"{len(common)} games are in both {a} and {b}")


def assert_records_match_games(
    records_game_hashes: np.ndarray, games: np.ndarray, name: str
) -> None:
    """Every record of a split belongs to a game of that split."""
    missing = np.setdiff1d(np.unique(records_game_hashes), games)
    if len(missing):
        raise LeakError(f"{len(missing)} games have records in {name} but are not listed in it")


def assert_positions_excluded(
    train_pos_hashes: np.ndarray, forbidden: np.ndarray, what: str
) -> None:
    """No training position hash is in ``forbidden`` (used for the strong variant)."""
    common = np.intersect1d(train_pos_hashes, forbidden)
    if len(common):
        raise LeakError(f"{len(common)} training positions are in {what}")
