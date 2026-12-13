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
- Dependency groups: `uv sync` installs only `dev`. Add `--group data`,
  `--group torch`, `--group jax`, `--group bench` or `--all-groups` when a task
  needs them. Versions are pinned in `pyproject.toml` and locked in `uv.lock`;
  after changing dependencies run `uv lock` and commit the lock file.
- On the shared Mac, heavy jobs go one at a time through the machine's build
  queue: `buildq run -- <cmd>` with `BUILDQ_LABEL` set. A "another build is
  running" message means queued, not failed: wait. Long training runs are not
  put through the queue (they would block it for hours); run them with
  `nice` and say that one is running.

## Layout rules

- `src/chessnn/core` and `src/chessnn/data` are framework-neutral: NumPy only.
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
