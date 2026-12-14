# SPDX-License-Identifier: GPL-3.0-or-later
"""The PyTorch training loop, shared by every architecture.

One run = one :class:`~chessnn.core.config.RunConfig` trained for
``train.positions`` positions on the dataset's train split, with:

- batches from :class:`~chessnn.data.loader.BatchLoader` (the same batches the
  JAX loop sees), converted to arrays on a prefetch thread;
- AdamW, linear warmup then cosine decay to ``lr * min_lr_ratio``, gradient
  clipping;
- validation on a fixed subset of the val split every
  ``eval_every_positions``;
- a resumable ``checkpoint.pt`` every ``checkpoint_minutes``, on Ctrl-C and
  at the end, holding the loader position too, so a resumed run sees exactly
  the batches the uninterrupted run would have;
- ``metrics.jsonl`` and TensorBoard events;
- at the end, ``model.safetensors`` and ``meta.json``.
"""

import json
import math
import queue
import signal
import threading
import time
from pathlib import Path

import numpy as np
import torch

from chessnn import runs
from chessnn.core import features, paths, registry
from chessnn.core.config import RunConfig
from chessnn.data.loader import BatchLoader
from chessnn.torch_common import checkpoint, loss, net
from chessnn.train_panel import TrainPanel

PREFETCH = 8


class NonFiniteLoss(RuntimeError):
    pass


def pick_device(name: str | None = None) -> torch.device:
    if name:
        return torch.device(name)
    if torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def dataset_dir(name: str) -> Path:
    return paths.data_dir() / "datasets" / name


def split_shards(name: str, split: str) -> list[Path]:
    return sorted((dataset_dir(name) / split).glob("shard-*.npy"))


def lr_lambda(cfg: RunConfig):
    """Multiplier of the peak lr at optimizer step ``s``."""
    t = cfg.train
    total = max(1, t.positions // t.batch_size)
    warm = max(1, t.warmup_positions // t.batch_size)

    def f(s: int) -> float:
        if s < warm:
            return (s + 1) / warm
        frac = min(1.0, (s - warm) / max(1, total - warm))
        return t.min_lr_ratio + (1 - t.min_lr_ratio) * 0.5 * (1 + math.cos(math.pi * frac))

    return f


class Prefetcher:
    """Turn loader batches into input arrays on a background thread.

    Yields ``(global_step, arrays)``; global step ``g`` is batch
    ``g % batches_per_epoch`` of epoch ``g // batches_per_epoch``.
    """

    def __init__(self, loader: BatchLoader, view: str, start: int, stop: int):
        self.loader, self.view = loader, view
        self.start, self.stop = start, stop
        self.q: queue.Queue = queue.Queue(maxsize=PREFETCH)
        self.halt = threading.Event()
        self.error: BaseException | None = None
        self.thread = threading.Thread(target=self._run, daemon=True)
        self.thread.start()

    def _run(self) -> None:
        try:
            bpe = self.loader.batches_per_epoch
            g = self.start
            while g < self.stop and not self.halt.is_set():
                epoch, step = divmod(g, bpe)
                for recs in self.loader.epoch(epoch, step):
                    if g >= self.stop or self.halt.is_set():
                        break
                    item = (g, features.make_batch(recs, self.view))
                    while not self.halt.is_set():
                        try:
                            self.q.put(item, timeout=0.2)
                            break
                        except queue.Full:
                            continue
                    g += 1
        except BaseException as e:  # surfaced in the training thread
            self.error = e
        finally:
            self.q.put(None)

    def __iter__(self):
        while True:
            item = self.q.get()
            if item is None:
                if self.error:
                    raise self.error
                return
            yield item

    def close(self) -> None:
        self.halt.set()
        while self.thread.is_alive():
            try:
                self.q.get(timeout=0.1)
            except queue.Empty:
                pass
        self.thread.join()


def val_records(cfg: RunConfig) -> np.ndarray | None:
    """The fixed validation subset: the first ``val_positions`` of the val split."""
    shards = split_shards(cfg.data, "val")
    if not shards or cfg.train.val_positions <= 0:
        return None
    bs = cfg.train.batch_size
    vl = BatchLoader(shards, bs, seed=0)
    n = min(cfg.train.val_positions // bs, vl.batches_per_epoch)
    if n == 0:
        return None
    out = []
    for i, recs in enumerate(vl.epoch(0)):
        if i >= n:
            break
        out.append(np.array(recs))
    return np.concatenate(out)


@torch.no_grad()
def evaluate(model, recs: np.ndarray, view: str, device, batch_size: int) -> dict:
    """Policy NLL (nats), top-1, value cross-entropy and value accuracy."""
    model.eval()
    tot = {"policy": 0.0, "value": 0.0, "top1": 0.0, "value_acc": 0.0}
    n = 0
    for i in range(0, len(recs), batch_size):
        b = net.to_tensors(features.make_batch(recs[i : i + batch_size], view), device)
        out = model(b["x"], b["ctx"])
        k = len(b["move"])
        ls = loss.losses(out, b, 0.0)
        c = loss.counts(out, b)
        tot["policy"] += float(ls["policy"]) * k
        tot["value"] += float(ls["value"]) * k
        tot["top1"] += float(c["top1"])
        tot["value_acc"] += float(c["value_acc"])
        n += k
    model.train()
    return {k: v / n for k, v in tot.items()}


def _meta(cfg, run_id, model, rd: Path, info: dict, state: dict, sha: str) -> dict:
    return {
        "id": None,  # assigned when published (docs: weights)
        "run_id": run_id,
        "architecture": cfg.arch,
        "variant": cfg.variant,
        "size": cfg.size,
        "framework": cfg.framework,
        "params": net.n_params(model),
        "config": cfg.to_dict(),
        "versions": info["versions"],
        "dataset": {"name": cfg.data, "manifest_sha256": info["dataset_manifest_sha256"]},
        "positions_seen": state["positions"],
        "seed": cfg.seed,
        "code": info["code"],
        "hardware": info["hardware"],
        "wall_seconds": round(state["wall_seconds"], 1),
        "cost_usd": 0.0,
        "parent": None,
        "resumes": info.get("resumes", []),
        "weights_sha256": sha,
        "val": state["val_history"][-1] if state["val_history"] else None,
        "status": "candidate",
    }


def train(
    cfg: RunConfig | None = None,
    *,
    resume: str | None = None,
    device: str | None = None,
    progress: bool | None = None,
    stop_after_steps: int | None = None,
) -> Path:
    """Train (or resume) a run; return its folder.

    ``stop_after_steps`` makes the run checkpoint and return after that many
    optimizer steps in this session, as if interrupted (used by tests).
    """
    if resume:
        rd = runs.run_dir(resume)
        cfg = RunConfig.from_dict(json.loads((rd / "config.json").read_text()))
        run_id = resume
    else:
        assert cfg is not None
        run_id = runs.new_run_id(cfg)
        rd = runs.run_dir(run_id)
    t = cfg.train
    dev = pick_device(device)
    torch.manual_seed(cfg.seed)
    view = registry.view(cfg.arch)

    shards = split_shards(cfg.data, "train")
    if not shards:
        raise FileNotFoundError(f"no train shards in {dataset_dir(cfg.data)}")
    loader = BatchLoader(shards, t.batch_size, cfg.seed)
    bpe = loader.batches_per_epoch
    if bpe == 0:
        raise ValueError(f"{cfg.data} has fewer train positions than one batch")
    total_steps = t.positions // t.batch_size

    model = net.ChessNet(cfg).to(dev)
    decay, no_decay = [], []
    for name, p in model.named_parameters():
        (no_decay if p.ndim < 2 or "context" in name else decay).append(p)
    opt = torch.optim.AdamW(
        [
            {"params": decay, "weight_decay": t.weight_decay},
            {"params": no_decay, "weight_decay": 0},
        ],
        lr=t.lr,
        betas=tuple(t.betas),
        eps=t.eps,
    )
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda(cfg))

    state = {"step": 0, "positions": 0, "val_history": [], "wall_seconds": 0.0}
    saved = None
    if resume:
        saved = checkpoint.load_state(rd)
        if saved is None:
            raise FileNotFoundError(f"{rd} has no {checkpoint.CHECKPOINT}")
        model.load_state_dict(saved["model"])
        opt.load_state_dict(saved["optimizer"])
        sched.load_state_dict(saved["scheduler"])
        torch.set_rng_state(saved["torch_rng"])
        state = saved["state"]
        info = json.loads((rd / "run.json").read_text())
        info.setdefault("resumes", []).append(
            {
                "step": state["step"],
                "code": runs.git_info(),
                "time": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
            }
        )
        info["status"] = "running"
        runs.write_json(rd / "run.json", info)
        # rows logged after the checkpoint are replayed by this session
        runs.MetricsLog(rd / "metrics.jsonl").truncate_after(state["step"])
    else:
        rd.mkdir(parents=True, exist_ok=False)
        runs.write_json(rd / "config.json", cfg.to_dict())
        info = {
            "run_id": run_id,
            "code": runs.git_info(),
            "dataset_manifest_sha256": runs.manifest_sha256(dataset_dir(cfg.data)),
            "versions": runs.versions(("torch", "safetensors")),
            "hardware": runs.hardware(str(dev)),
            "params": net.n_params(model),
            "started": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
            "status": "running",
        }
        runs.write_json(rd / "run.json", info)

    if state["step"] >= total_steps and (rd / checkpoint.WEIGHTS).exists():
        print(f"{run_id} is already finished: {rd}")
        return rd

    metrics = runs.MetricsLog(rd / "metrics.jsonl")
    from torch.utils.tensorboard import SummaryWriter

    tb = SummaryWriter(str(rd / "tb"), purge_step=state["step"] or None)
    vrecs = val_records(cfg)
    panel = TrainPanel(f"{cfg.name} on {cfg.data}", t.positions, str(dev), enabled=progress)
    panel.save_every_s = t.checkpoint_minutes * 60
    panel.resume_from(state["positions"], [v["top1"] for v in state["val_history"]])

    # The running sums behind the next train row; kept in the checkpoint so a
    # resumed run logs the same rows as an uninterrupted one.
    win = {"acc": None, "n": 0}
    if saved is not None and saved.get("log_window") is not None:
        win["acc"] = saved["log_window"]["acc"].to(dev)
        win["n"] = saved["log_window"]["n"]

    def snapshot() -> dict:
        return {
            "log_window": None
            if win["acc"] is None
            else {"acc": win["acc"].detach().cpu().clone(), "n": win["n"]},
            "model": model.state_dict(),
            "optimizer": opt.state_dict(),
            "scheduler": sched.state_dict(),
            "torch_rng": torch.get_rng_state(),
            "state": state,
            "config": cfg.to_dict(),
        }

    def save() -> None:
        panel.set_phase("saving")
        checkpoint.save_state(rd, snapshot())
        panel.saved()

    def validate() -> None:
        if vrecs is None:
            return
        panel.set_phase("validating")
        v = evaluate(model, vrecs, view, dev, t.batch_size)
        state["val_history"].append({"positions": state["positions"], **v})
        metrics.write(kind="val", step=state["step"], positions=state["positions"], **v)
        for k, x in v.items():
            tb.add_scalar(f"val/{k}", x, state["step"])
        panel.update_val(state["positions"], v)
        panel.stamp(
            f"val at {state['positions'] / 1e6:.1f}M: policy {v['policy']:.3f}"
            f" top-1 {100 * v['top1']:.1f}%  value {v['value']:.3f} acc {100 * v['value_acc']:.1f}%"
        )

    # SIGTERM (kill, logout) behaves like Ctrl-C: checkpoint, then stop.
    def on_term(signum, frame):
        raise KeyboardInterrupt

    old_term = (
        signal.signal(signal.SIGTERM, on_term)
        if threading.current_thread() is threading.main_thread()
        else None
    )

    pre = Prefetcher(loader, view, state["step"], total_steps)
    interrupted = False
    session_steps = 0
    t_session = time.time()
    wall0 = state["wall_seconds"]
    with panel:
        panel.stamp(
            f"run {run_id}: {net.n_params(model):,} parameters, {bpe:,} batches per epoch,"
            f" {total_steps:,} steps on {dev}"
        )
        if state["step"]:
            panel.stamp(f"resumed at step {state['step']:,} ({state['positions']:,} positions)")
        t_log = time.time()
        t_saved = time.time()
        next_eval = (state["positions"] // t.eval_every_positions + 1) * t.eval_every_positions
        try:
            for g, arrays in pre:
                b = net.to_tensors(arrays, dev)
                out = model(b["x"], b["ctx"])
                ls = loss.losses(out, b, t.value_weight)
                opt.zero_grad(set_to_none=True)
                ls["loss"].backward()
                if t.grad_clip > 0:
                    torch.nn.utils.clip_grad_norm_(model.parameters(), t.grad_clip)
                opt.step()
                sched.step()
                c = loss.counts(out, b)
                row = torch.stack(
                    [
                        ls["loss"].detach(),
                        ls["policy"].detach(),
                        ls["value"].detach(),
                        c["top1"].float(),
                        c["value_acc"].float(),
                    ]
                )
                win["acc"] = row if win["acc"] is None else win["acc"] + row
                win["n"] += 1
                state["step"] = g + 1
                state["positions"] = (g + 1) * t.batch_size
                session_steps += 1

                if state["step"] % t.log_every_steps == 0 or state["step"] == total_steps:
                    a = (win["acc"] / win["n"]).tolist()
                    if not all(math.isfinite(x) for x in a[:3]):
                        panel.nonfinite += 1
                        panel.problem(f"non-finite loss at step {state['step']}")
                        raise NonFiniteLoss(f"non-finite loss at step {state['step']}")
                    bs = t.batch_size
                    m = {
                        "loss": a[0],
                        "policy": a[1],
                        "value": a[2],
                        "top1": a[3] / bs,
                        "value_acc": a[4] / bs,
                    }
                    now = time.time()
                    speed = win["n"] * bs / max(1e-9, now - t_log)
                    lr = sched.get_last_lr()[0]
                    metrics.write(
                        kind="train",
                        step=state["step"],
                        positions=state["positions"],
                        lr=lr,
                        speed=round(speed),
                        **m,
                    )
                    for k, x in m.items():
                        tb.add_scalar(f"train/{k}", x, state["step"])
                    tb.add_scalar("train/lr", lr, state["step"])
                    panel.update_train(
                        state["step"], state["positions"], state["step"] / bpe, lr, speed, m
                    )
                    win["acc"], win["n"], t_log = None, 0, now

                if state["positions"] >= next_eval and state["step"] < total_steps:
                    validate()
                    next_eval += t.eval_every_positions
                    t_log = time.time()  # validation time is not training speed
                state["wall_seconds"] = wall0 + time.time() - t_session
                if time.time() - t_saved > t.checkpoint_minutes * 60:
                    save()
                    t_saved = time.time()
                    t_log = time.time()
                if stop_after_steps and session_steps >= stop_after_steps:
                    interrupted = True
                    break
        except KeyboardInterrupt:
            interrupted = True
        except NonFiniteLoss:
            info["status"] = "failed: non-finite loss"
            runs.write_json(rd / "run.json", info)
            raise
        finally:
            pre.close()
            if old_term is not None:
                signal.signal(signal.SIGTERM, old_term)

        state["wall_seconds"] = wall0 + time.time() - t_session
        if interrupted:
            save()
            tb.close()
            panel.stamp(
                f"stopped at step {state['step']:,}; checkpoint saved."
                f" Resume with: chessnn train --resume {run_id}"
            )
            return rd

        validate()
        save()
        panel.set_phase("writing weights")
        sha = checkpoint.save_weights(model, rd / checkpoint.WEIGHTS)
        meta = _meta(cfg, run_id, model, rd, info, state, sha)
        runs.write_json(rd / "meta.json", meta)
        info["status"] = "finished"
        info["finished"] = time.strftime("%Y-%m-%dT%H:%M:%S%z")
        runs.write_json(rd / "run.json", info)
        tb.close()
        panel.set_phase("done")
        panel.stamp(f"finished: {rd}")
    return rd
