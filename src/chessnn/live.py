# SPDX-License-Identifier: GPL-3.0-or-later
"""A live status panel for long-running commands (data preparation, training).

On a terminal, a block of lines is redrawn in place a few times a second by a
background thread, and ordinary log lines scroll above it, so the history of
the run is kept. When the output is not a terminal, or ``CHESSNN_PROGRESS=0``
is set, no panel is drawn and log lines are printed as usual.

Subclasses provide :meth:`Panel.lines` and keep their state under
``self.lock``. Plain Python: used by framework-neutral code as well.
"""

import os
import shutil
import sys
import threading
import time
from collections import Counter

REFRESH_S = 0.25
BAR = 24


def bar(frac: float, width: int = BAR) -> str:
    frac = min(1.0, max(0.0, frac))
    full = int(frac * width)
    return "[" + "#" * full + "-" * (width - full) + "]"


def duration(s: float) -> str:
    s = int(max(0, s))
    h, rem = divmod(s, 3600)
    m, sec = divmod(rem, 60)
    return f"{h}:{m:02d}:{sec:02d}" if h else f"{m:02d}:{sec:02d}"


def num(x: int) -> str:
    return f"{x:,}"


def eta(elapsed: float, frac: float) -> str:
    return f"ETA {duration(elapsed / frac - elapsed)}" if 0.01 < frac < 1 else "ETA --:--"


def top(c: Counter, names: dict | None = None, k: int = 4) -> str:
    if not c:
        return "none"
    names = names or {}
    return ", ".join(f"{names.get(r, r)} {num(v)}" for r, v in c.most_common(k))


class Panel:
    """Base class: drawing, log lines above the panel, the refresh thread."""

    def __init__(self, enabled: bool | None = None, stream=None):
        self.stream = stream or sys.stderr
        if enabled is None:
            enabled = self.stream.isatty() and os.environ.get("CHESSNN_PROGRESS", "1") != "0"
        self.enabled = enabled
        self.lock = threading.RLock()
        self._drawn = 0
        self._thread = None
        self._stop = threading.Event()

    def lines(self) -> list[str]:
        raise NotImplementedError

    def _clear(self) -> None:
        if self._drawn:
            self.stream.write(f"\x1b[{self._drawn}F\x1b[J")
            self._drawn = 0

    def draw(self) -> None:
        if not self.enabled:
            return
        width = shutil.get_terminal_size((100, 20)).columns - 1
        with self.lock:
            text = [ln[:width] for ln in self.lines()]
            self._clear()
            self.stream.write("\n".join(text) + "\n")
            self.stream.flush()
            self._drawn = len(text)

    def log(self, line: str) -> None:
        """Print a line above the panel (or just print it when there is no panel)."""
        with self.lock:
            if self.enabled:
                self._clear()
                self.stream.write(line + "\n")
                self.stream.flush()
                self.draw()
            else:
                print(line, flush=True)

    def stamp(self, msg: str) -> None:
        self.log(f"[{time.strftime('%H:%M:%S')}] {msg}")

    def __enter__(self):
        if self.enabled:
            self._stop.clear()
            self._thread = threading.Thread(target=self._loop, daemon=True)
            self._thread.start()
        return self

    def __exit__(self, *exc):
        if self._thread is not None:
            self._stop.set()
            self._thread.join()
            self._thread = None
            self.draw()  # leave the final state on screen

    def _loop(self) -> None:
        while not self._stop.wait(REFRESH_S):
            try:
                self.draw()
            except Exception:  # a drawing bug must never kill the run
                pass
