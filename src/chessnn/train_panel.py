# SPDX-License-Identifier: GPL-3.0-or-later
"""Live panel for ``chessnn train`` (both frameworks).

::

    chessnn train mlp-human-s-pt on small-v1   device mps   elapsed 12:03   ETA 48:10
      Progress [######------------------] 30.1M / 150.0M positions (20%)  epoch 1.86
      Speed    52,310 positions/s   step 29,400   lr 1.80e-03
      Train    loss 3.412   policy 2.981 (top-1 31.2%)   value 0.862 (acc 52.0%)
      Val      at 28.0M: policy 3.010 (top-1 30.8%)   value 0.871 (acc 51.2%)
      Trend    val top-1 18.1 > 24.5 > 28.2 > 30.8 %
      Saved    checkpoint 2 min ago (next in 8 min)
      Problems none

Train figures are averages since the previous log step; validation runs on a
fixed subset of the validation split every ``eval_every_positions``.
"""

import time

from chessnn.live import Panel, bar, duration, eta, num


def _m(x: float) -> str:
    return f"{x / 1e6:.1f}M"


class TrainPanel(Panel):
    def __init__(self, title: str, total_positions: int, device: str, enabled=None, stream=None):
        super().__init__(enabled, stream)
        self.title = title
        self.device = device
        self.total = total_positions
        self.t0 = time.time()
        self.start_positions = 0
        self.positions = 0
        self.step = 0
        self.epoch = 0.0
        self.lr = 0.0
        self.speed = 0.0
        self.train: dict | None = None
        self.val: dict | None = None
        self.val_history: list[float] = []
        self.saved_at: float | None = None
        self.save_every_s = 600.0
        self.phase = "starting"
        self.problems: list[str] = []
        self.nonfinite = 0

    def resume_from(self, positions: int, val_history: list[float]) -> None:
        with self.lock:
            self.start_positions = self.positions = positions
            self.val_history = list(val_history)

    def update_train(self, step, positions, epoch, lr, speed, metrics: dict) -> None:
        with self.lock:
            self.step, self.positions, self.epoch, self.lr = step, positions, epoch, lr
            self.speed = speed
            self.train = metrics
            self.phase = "training"

    def update_val(self, positions: int, metrics: dict) -> None:
        with self.lock:
            self.val = {"at": positions, **metrics}
            self.val_history.append(metrics["top1"])

    def set_phase(self, phase: str) -> None:
        with self.lock:
            self.phase = phase

    def saved(self) -> None:
        with self.lock:
            self.saved_at = time.time()

    def problem(self, msg: str) -> None:
        with self.lock:
            self.problems = (self.problems + [f"{time.strftime('%H:%M:%S')} {msg}"])[-3:]

    def lines(self) -> list[str]:
        with self.lock:
            now = time.time()
            el = now - self.t0
            done = self.positions - self.start_positions
            left = self.total - self.start_positions
            frac = done / left if left > 0 else 1.0
            out = [
                f"chessnn train {self.title}   device {self.device}   elapsed {duration(el)}"
                f"   {eta(el, frac)}   [{self.phase}]"
            ]
            pct = 100 * self.positions / max(1, self.total)
            out.append(
                f"  Progress {bar(self.positions / max(1, self.total))} {_m(self.positions)}"
                f" / {_m(self.total)} positions ({pct:.0f}%)  epoch {self.epoch:.2f}"
            )
            out.append(
                f"  Speed    {num(int(self.speed))} positions/s   step {num(self.step)}"
                f"   lr {self.lr:.2e}"
            )
            t = self.train
            if t:
                out.append(
                    f"  Train    loss {t['loss']:.3f}   policy {t['policy']:.3f}"
                    f" (top-1 {100 * t['top1']:.1f}%)   value {t['value']:.3f}"
                    f" (acc {100 * t['value_acc']:.1f}%)"
                )
            else:
                out.append("  Train    (first steps)")
            v = self.val
            if v:
                out.append(
                    f"  Val      at {_m(v['at'])}: policy {v['policy']:.3f}"
                    f" (top-1 {100 * v['top1']:.1f}%)   value {v['value']:.3f}"
                    f" (acc {100 * v['value_acc']:.1f}%)"
                )
                hist = self.val_history[-6:]
                out.append(
                    "  Trend    val top-1 " + " > ".join(f"{100 * h:.1f}" for h in hist) + " %"
                )
            else:
                out.append("  Val      not yet")
            if self.saved_at:
                ago = (now - self.saved_at) / 60
                nxt = max(0.0, (self.save_every_s - (now - self.saved_at)) / 60)
                out.append(f"  Saved    checkpoint {ago:.0f} min ago (next in {nxt:.0f} min)")
            else:
                out.append("  Saved    no checkpoint yet")
            if not self.problems and not self.nonfinite:
                out.append("  Problems none")
            else:
                out.append(f"  Problems non-finite losses {self.nonfinite}")
                out.extend(f"           {p}" for p in self.problems)
            return out
