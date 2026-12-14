# SPDX-License-Identifier: GPL-3.0-or-later
"""The PyTorch training loop on a tiny dataset made from the fixture games (CPU)."""

import json

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from chessnn import cli  # noqa: E402
from chessnn.core import config  # noqa: E402
from chessnn.torch_common import checkpoint, train  # noqa: E402
from dataprep import make_fixtures  # noqa: E402


@pytest.fixture(scope="module")
def fixture_records():
    recs, _, _, _ = make_fixtures.fixture_records()
    return recs


@pytest.fixture
def dataset(tmp_path, monkeypatch, fixture_records):
    monkeypatch.setenv("CHESSNN_DATA", str(tmp_path / "data"))
    monkeypatch.setenv("CHESSNN_RUNS", str(tmp_path / "runs"))
    monkeypatch.setenv("CHESSNN_PROGRESS", "0")
    d = tmp_path / "data" / "datasets" / "fx"
    (d / "train").mkdir(parents=True)
    (d / "val").mkdir()
    n = len(fixture_records)
    np.save(d / "train" / "shard-00000.npy", fixture_records[: n // 2])
    np.save(d / "train" / "shard-00001.npy", fixture_records[n // 2 : n - 256])
    np.save(d / "val" / "shard-00000.npy", fixture_records[n - 256 :])
    (d / "manifest.json").write_text(json.dumps({"name": "datasets/fx"}))
    return "fx"


def tiny_cfg(data, positions=64 * 30):
    return config.load(
        "mlp",
        "human",
        "s",
        data=data,
        overrides={
            "batch_size": 64,
            "positions": positions,
            "warmup_positions": 64 * 3,
            "eval_every_positions": 64 * 10,
            "val_positions": 128,
            "log_every_steps": 5,
        },
    )


def test_lr_schedule():
    cfg = tiny_cfg("x", positions=64 * 100)
    f = train.lr_lambda(cfg)
    assert f(0) == pytest.approx(1 / 3)
    assert f(2) == pytest.approx(1.0)
    assert f(99) == pytest.approx(cfg.train.min_lr_ratio, abs=1e-3)
    assert all(f(s) >= f(s + 1) for s in range(3, 99))


def test_train_end_to_end(dataset):
    cfg = tiny_cfg(dataset)
    cfg.model = {"hidden": 32, "layers": 2}
    rd = train.train(cfg, device="cpu", progress=False)
    rows = [json.loads(x) for x in (rd / "metrics.jsonl").read_text().splitlines()]
    kinds = [r["kind"] for r in rows]
    assert kinds.count("train") == 6 and kinds.count("val") == 3
    first, last = rows[0], [r for r in rows if r["kind"] == "train"][-1]
    assert last["policy"] < first["policy"]
    meta = json.loads((rd / "meta.json").read_text())
    assert meta["positions_seen"] == 64 * 30 and meta["status"] == "candidate"
    assert meta["weights_sha256"] == checkpoint.sha256_file(rd / "model.safetensors")
    assert json.loads((rd / "run.json").read_text())["status"] == "finished"


def test_resume_matches_uninterrupted(dataset):
    def run(stop):
        cfg = tiny_cfg(dataset)
        cfg.model = {"hidden": 32, "layers": 2}
        rd = train.train(cfg, device="cpu", progress=False, stop_after_steps=stop)
        if stop:
            assert not (rd / "model.safetensors").exists()
            rd = train.train(resume=rd.name, device="cpu", progress=False)
        return rd

    import time

    a = run(None)
    time.sleep(1.1)  # run ids carry the time to the second
    b = run(12)
    rows_a = (a / "metrics.jsonl").read_text().splitlines()
    rows_b = (b / "metrics.jsonl").read_text().splitlines()
    strip = [{k: v for k, v in json.loads(r).items() if k != "speed"} for r in rows_a]
    assert strip == [{k: v for k, v in json.loads(r).items() if k != "speed"} for r in rows_b]
    assert [r["step"] for r in json.loads((b / "run.json").read_text())["resumes"]] == [12]
    wa = checkpoint.load_state(a)["model"]
    wb = checkpoint.load_state(b)["model"]
    for k in wa:
        assert torch.equal(wa[k], wb[k]), k


def test_cli_train(dataset, tmp_path):
    rc = cli.main(
        [
            "train",
            "--arch",
            "mlp",
            "--variant",
            "human",
            "--size",
            "s",
            "--data",
            dataset,
            "--positions",
            "2048",
            "--device",
            "cpu",
            "--no-progress",
        ]
    )
    assert rc == 0
    (rd,) = (tmp_path / "runs").iterdir()
    assert rd.name.startswith("mlp-human-s-pt-fx-seed0-")
    assert (rd / "model.safetensors").exists()


def test_train_panel_draws():
    import io

    from chessnn.train_panel import TrainPanel

    out = io.StringIO()
    p = TrainPanel("mlp-human-s-pt on small-v1", 200_000_000, "mps", enabled=True, stream=out)
    p.draw()
    m = {"loss": 3.4, "policy": 2.9, "value": 0.86, "top1": 0.31, "value_acc": 0.52}
    p.update_train(29_400, 30_100_000, 1.86, 1.8e-3, 52_310.0, m)
    p.update_val(28_000_000, {"policy": 3.0, "top1": 0.308, "value": 0.87, "value_acc": 0.51})
    p.saved()
    p.problem("non-finite loss at step 5")
    p.log("a log line")
    text = out.getvalue()
    assert "30.1M / 200.0M positions (15%)" in text
    assert "top-1 31.0%" in text and "val top-1 30.8 %" in text
    assert "a log line" in text and "non-finite loss at step 5" in text
