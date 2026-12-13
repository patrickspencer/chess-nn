# AGENTS.md: rules for coding agents in chess-nn

This repository is **public**. Read this before the first change.

## Build and test

- Python 3.13, managed by uv (`.python-version`). Do not use the system `python3`.
- `make test` creates `.venv` (marked `com.dropbox.ignored` on macOS, since the
  repo lives in Dropbox) and runs pytest. `make lint` runs ruff check and
  ruff format --check. Both must pass before a commit.
- `make docs` builds `build/docs/index.html` with Asciidoctor and fails on any
  warning (broken include, broken cross-reference). Run it after touching
  any `.adoc` file.
- Dependency groups: `uv sync` installs `dev` and `data` (both light). Add
  `--group torch`, `--group jax`, `--group bench` or `--all-groups` when a task
  needs them. Versions are pinned in `pyproject.toml` and locked in `uv.lock`;
  after changing dependencies run `uv lock` and commit the lock file.
- On the shared Mac, heavy jobs go one at a time through the machine's build
  queue: `buildq run -- <cmd>` with `BUILDQ_LABEL` set. A "another build is
  running" message means queued, not failed: wait. Long training runs are not
  put through the queue (they would block it for hours); run them with
  `nice` and say that one is running. Data preparation (`make data-small`,
  `python -m dataprep build ...`) is in the same class: run it under `nice`.
- Data preparation streams from database.lichess.org: at most two connections
  (the server throttles more), never download a whole monthly file on the Mac,
  and keep `$CHESSNN_DATA` under its cap (`chessnn data du`; 15 GB by default,
  `CHESSNN_DATA_CAP_GB`). Test sets under `$CHESSNN_DATA/testsets` are frozen:
  never rebuild or edit one in place; a change is a new version name.
- A change to the record format, encoding or move vocabulary needs a new
  version (`rec-v2`, `enc-v2`, `moves-v2`), not an edit. The golden files in
  `dataprep/fixtures/golden` and the frozen vocabulary hash in
  `tests/test_moves.py` catch accidental changes; regenerate golden files only
  for an intended change (`python -m dataprep.make_fixtures --golden`).

## Layout rules

- `src/chessnn/core`, `src/chessnn/data` and `dataprep/` are framework-neutral:
  NumPy only.
  Importing torch, jax, equinox or optax there is a lint error (ruff TID251) and
  a test failure (`tests/test_framework_neutral.py`).
- Each architecture is `models/<arch>/` with `torch_model.py` and
  `jax_model.py` side by side. JAX: plain JAX for `mlp`, Equinox for the
  others. Flax is not used.
- Docs are AsciiDoc under `docs/`, included from `docs/index.adoc`. When a
  measurement or a closer look changes the design, record it in
  `docs/decisions.adoc` with the reason. Porting lessons go in
  `docs/jax-notes.adoc` when first met.

## What never goes in git

- Data, shards, checkpoints, weights, run outputs. They live in
  `$CHESSNN_DATA` (default `~/chess-nn-data`) and `$CHESSNN_RUNS`
  (default `~/chess-nn-runs`), outside the repo and outside Dropbox.
  Exception: the small CC0 fixtures under `dataprep/fixtures/`.
- Secrets, tokens, API keys (they belong in the macOS keychain or the
  environment), cost or billing figures, IP addresses, account ids,
  personal machine paths. GPU renting lives in a separate private repo;
  this repo knows nothing about any cloud provider.
- Planning documents kept outside the repo are not copied in or referenced.

## Commits

- Small commits, one piece of work each. Pushing to `main` is fine.
- Every commit has a subject line and a descriptive body explaining what
  changed and why.
- No `Co-Authored-By` trailers and no mention of AI tools in commit messages.

## Licensing

Code and published weights: GPL-3.0-or-later (`LICENSE`). Processed datasets,
test sets and fixtures: CC0. New source files start with
`# SPDX-License-Identifier: GPL-3.0-or-later`.
