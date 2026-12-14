# SPDX-License-Identifier: GPL-3.0-or-later
"""A live status panel for ``python -m dataprep build``.

On a terminal the build shows a block of lines that is redrawn in place a
few times a second: where the build is (month i of n, slices, parsing,
writing), download speed, how many games pass the filters and why the others
were dropped, how full the rating buckets are, and any network retries or
rejected games. Ordinary log lines scroll above the block, so the history of
the run is kept.

When the output is not a terminal (``make data-small > log``) or
``CHESSNN_PROGRESS=0`` is set, no panel is drawn and the build prints only
its usual timestamped lines.
"""

import os
import shutil
import sys
import threading
import time
from collections import Counter

BAR = 24
REFRESH_S = 0.25

# prefilter / parse drop reasons, in words
REASONS = {
    "tc_bullet": "bullet",
    "tc_ultrabullet": "ultrabullet",
    "tc_classical": "classical",
    "tc_correspondence": "correspondence",
    "provisional": "provisional rating",
    "rating_range": "rating out of range",
    "rating_diff_missing": "no rating change",
    "rating_missing": "no rating",
    "time_control": "no time control",
    "variant_or_fen": "variant / set-up",
    "no_site": "no game id",
    "bad_move": "bad move",
    "move_not_in_vocab": "move not in vocabulary",
    "short": "too short",
}


def _bar(frac: float, width: int = BAR) -> str:
    frac = min(1.0, max(0.0, frac))
    full = int(frac * width)
    return "[" + "#" * full + "-" * (width - full) + "]"


def _dur(s: float) -> str:
    s = int(max(0, s))
    h, rem = divmod(s, 3600)
    m, sec = divmod(rem, 60)
    return f"{h}:{m:02d}:{sec:02d}" if h else f"{m:02d}:{sec:02d}"


def _n(x: int) -> str:
    return f"{x:,}"


def _reasons(c: Counter, k: int = 4) -> str:
    if not c:
        return "none"
    return ", ".join(f"{REASONS.get(r, r)} {_n(v)}" for r, v in c.most_common(k))


class Progress:
    """Build state, updated by the build and drawn by a background thread."""

    def __init__(self, enabled: bool | None = None, stream=None):
        self.stream = stream or sys.stderr
        if enabled is None:
            enabled = self.stream.isatty() and os.environ.get("CHESSNN_PROGRESS", "1") != "0"
        self.enabled = enabled
        self.lock = threading.RLock()
        self._drawn = 0
        self._thread = None
        self._stop = threading.Event()
        self.reset("")

    # --- state, set by the build ------------------------------------------------
    def reset(self, title: str, units: int = 0) -> None:
        with self.lock:
            self.title = title
            self.t0 = time.time()
            self.units = units  # months (or whole files) to process
            self.units_done = 0
            self.unit_label = ""
            self.phase = "starting"
            self.unit_frac = 0.0
            self.slices = (0, 0)
            self.bytes = 0
            self.t_unit = time.time()
            self.t_dl_end = None
            self.t_parse = time.time()
            self.seen = 0
            self.kept = 0
            self.dropped = Counter()
            self.buckets = (0, 0, 0)  # full, total, selected games
            self.parsed = (0, 0)  # games done, games total
            self.positions = 0
            self.parse_dropped = Counter()
            self.total_positions = 0
            self.retries = 0
            self.errors: list[str] = []
            self.shards = (0, 0)

    def start_unit(self, label: str, n_slices: int = 0) -> None:
        with self.lock:
            self.unit_label = label
            self.phase = "download"
            self.unit_frac = 0.0
            self.slices = (0, n_slices)
            self.bytes = 0
            self.t_unit = time.time()
            self.t_dl_end = None
            self.seen = self.kept = 0
            self.dropped = Counter()
            self.buckets = (0, 0, 0)
            self.parsed = (0, 0)
            self.positions = 0
            self.parse_dropped = Counter()

    def end_unit(self, positions: int) -> None:
        with self.lock:
            self.units_done += 1
            self.unit_frac = 0.0
            self.total_positions += positions

    def add_bytes(self, n: int) -> None:
        with self.lock:
            self.bytes += n

    def retry(self, msg: str) -> None:
        with self.lock:
            self.retries += 1
            self.errors = (self.errors + [f"{time.strftime('%H:%M:%S')} {msg}"])[-3:]

    def slice_done(self, done: int, counts, balancer=None) -> None:
        with self.lock:
            n = self.slices[1]
            self.slices = (done, n)
            self.seen, self.kept = counts.seen, counts.kept
            self.dropped = Counter(counts.dropped)
            if balancer is not None:
                cap = balancer.cap
                total = len(balancer.edges)
                full = sum(1 for h in balancer.heaps.values() if cap and len(h) >= cap)
                sel = sum(len(h) for h in balancer.heaps.values())
                self.buckets = (full, total, sel)
            self.unit_frac = 0.85 * done / max(1, n)

    def start_parse(self, games: int) -> None:
        with self.lock:
            self.phase = "parse"
            if self.t_dl_end is None:
                self.t_dl_end = time.time()
            self.t_parse = time.time()
            self.parsed = (0, games)

    def parse_step(self, games: int, positions: int, dropped: Counter) -> None:
        with self.lock:
            done, total = self.parsed
            self.parsed = (done + games, total)
            self.positions += positions
            self.parse_dropped.update(dropped)
            if total:
                self.unit_frac = 0.85 + 0.15 * self.parsed[0] / total

    def start_write(self, shards: int) -> None:
        with self.lock:
            self.phase = "write"
            self.unit_label = "shuffle and write shards"
            self.shards = (0, shards)

    def shard_done(self) -> None:
        with self.lock:
            self.shards = (self.shards[0] + 1, self.shards[1])

    # --- drawing ------------------------------------------------------------------
    def lines(self) -> list[str]:
        with self.lock:
            now = time.time()
            el = now - self.t0
            frac = (self.units_done + self.unit_frac) / self.units if self.units else 0.0
            eta = f"ETA {_dur(el / frac - el)}" if 0.02 < frac < 1 else "ETA --:--"
            out = [f"dataprep build {self.title}   elapsed {_dur(el)}   {eta}"]
            out.append(
                f"  Overall  {_bar(frac)} {min(self.units_done + 1, self.units)}/{self.units}"
                f"  {self.unit_label}"
                if self.phase != "write"
                else f"  Overall  {_bar(1.0)} {self.units}/{self.units}  all months read"
            )
            if self.phase == "write":
                d, n = self.shards
                out.append(f"  Write    {_bar(d / max(1, n))} {d}/{n} shards")
                out.append(f"  Records  {_n(self.total_positions)} positions in total")
            else:
                d, n = self.slices
                dt = max(1e-6, (self.t_dl_end or now) - self.t_unit)
                if n or self.bytes:
                    out.append(
                        f"  Download {_bar(d / max(1, n))} {d}/{n} slices  "
                        f"{self.bytes / 1e6:.0f} MB  {self.bytes / dt / 1e6:.2f} MB/s"
                        + ("  done" if self.t_dl_end else "")
                    )
                pct = f" ({100 * self.kept / self.seen:.0f}%)" if self.seen else ""
                out.append(f"  Filter   {_n(self.seen)} games seen, {_n(self.kept)} pass{pct}")
                out.append(f"           dropped: {_reasons(self.dropped)}")
                full, total, sel = self.buckets
                if total:
                    out.append(
                        f"  Balance  {_bar(full / total)} {full}/{total} rating buckets full,"
                        f" {_n(sel)} games selected"
                    )
                pd, pt = self.parsed
                rate = pd / max(1e-6, now - self.t_parse) if self.phase == "parse" else 0
                out.append(
                    f"  Parse    {_bar(pd / pt if pt else 0)} {_n(pd)}/{_n(pt)} games,"
                    f" {_n(self.positions)} positions" + (f", {rate:.0f} games/s" if rate else "")
                )
                out.append(
                    f"  Records  {_n(self.total_positions + self.positions)} positions so far"
                )
            rejected = sum(self.parse_dropped.values())
            out.append(
                f"  Problems network retries {self.retries}; games rejected while parsing"
                f" {_n(rejected)}" + (f" ({_reasons(self.parse_dropped)})" if rejected else "")
            )
            for e in self.errors:
                out.append(f"           {e}")
        return out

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
            self.draw()


# One panel per process; disabled (plain logging) unless main() turns it on.
current = Progress(enabled=False)
