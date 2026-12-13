# SPDX-License-Identifier: GPL-3.0-or-later
from pathlib import Path

import pytest

from chessnn import __version__
from chessnn.cli import main
from chessnn.core import paths


def test_version(capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit) as exc:
        main(["--version"])
    assert exc.value.code == 0
    assert __version__ in capsys.readouterr().out


def test_paths_follow_environment(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setenv(paths.DATA_ENV, str(tmp_path / "d"))
    monkeypatch.setenv(paths.RUNS_ENV, str(tmp_path / "r"))
    assert paths.data_dir() == (tmp_path / "d").resolve()
    assert paths.runs_dir() == (tmp_path / "r").resolve()


def test_paths_default_to_home(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv(paths.DATA_ENV, raising=False)
    monkeypatch.delenv(paths.RUNS_ENV, raising=False)
    assert paths.data_dir() == (Path.home() / "chess-nn-data").resolve()
    assert paths.runs_dir() == (Path.home() / "chess-nn-runs").resolve()
