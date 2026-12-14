# chess-nn: common tasks. Run `make help` for the list.
#
# Heavy jobs on the shared Mac (long builds, full data preparation) go through
# the machine's build queue; see AGENTS.md.

SHELL := /bin/bash
UV ?= uv
ASCIIDOCTOR ?= asciidoctor
DOCS_OUT := build/docs

.PHONY: help venv sync test lint fmt docs docs-watch clean data-tiny data-small data-du fixtures train-mlp

help:
	@echo "make sync        create/refresh .venv (dev and data groups)"
	@echo "make test        run the test suite"
	@echo "make lint        ruff check + format check"
	@echo "make fmt         ruff format + autofix"
	@echo "make docs        build $(DOCS_OUT)/index.html (fails on any warning)"
	@echo "make docs-watch  rebuild the docs whenever an .adoc file changes"
	@echo "make data-tiny   build the tiny dataset (2013-01, about a minute)"
	@echo "make data-small  build testsets/human-v1 (once) and small-v1 from nothing"
	@echo "make data-du     disk use of the data folder against the cap"
	@echo "make train-mlp   train mlp-human-s (PyTorch) on small-v1, about 1h45 on an M1"
	@echo "make clean       remove build output and caches"

# On macOS inside Dropbox, keep the virtual environment and build output out of
# sync: create the folders first and mark them ignored before anything is
# written into them. Harmless elsewhere.
venv:
	@mkdir -p .venv build
	@if [ "$$(uname)" = Darwin ]; then \
	  xattr -w com.dropbox.ignored 1 .venv; xattr -w com.dropbox.ignored 1 build; fi

sync: venv
	$(UV) sync --locked

test: sync
	$(UV) run --locked pytest

lint: sync
	$(UV) run --locked ruff check .
	$(UV) run --locked ruff format --check .

fmt: sync
	$(UV) run --locked ruff check --fix .
	$(UV) run --locked ruff format .

docs: venv
	@command -v $(ASCIIDOCTOR) >/dev/null || { \
	  echo "asciidoctor not found: brew install asciidoctor (or gem install asciidoctor rouge)"; exit 1; }
	$(ASCIIDOCTOR) --failure-level WARN --trace -D $(DOCS_OUT) docs/index.adoc
	@echo "built $(DOCS_OUT)/index.html"

# Polls once a second; no extra tool needed.
docs-watch:
	@$(MAKE) --no-print-directory docs || true
	@while true; do \
	  if [ -n "$$(find docs models bench README.adoc -name '*.adoc' -newer $(DOCS_OUT)/index.html 2>/dev/null | head -1)" ]; then \
	    $(MAKE) --no-print-directory docs || touch $(DOCS_OUT)/index.html; fi; \
	  sleep 1; done

clean:
	rm -rf build/docs .pytest_cache .ruff_cache
	find . -path ./.venv -prune -o -name __pycache__ -type d -prune -exec rm -rf {} +

# Data preparation downloads from database.lichess.org (about 1.2 GB for
# small, about half an hour at the speed the server allows) and parses with
# every core but two. It is long-running, not a compile, so it runs under
# nice rather than through the build queue.
data-tiny: sync
	nice -n 10 $(UV) run --locked python -m dataprep build tiny --fresh

data-small: sync
	nice -n 10 $(UV) run --locked python -m dataprep build testset-human-v1
	nice -n 10 $(UV) run --locked python -m dataprep build small --fresh
	$(UV) run --locked chessnn data du

data-du: sync
	$(UV) run --locked chessnn data du

# Regenerate dataprep/fixtures from Lichess (rarely; the result is committed).
fixtures: sync
	$(UV) run --locked python -m dataprep.make_fixtures

# Training is long-running, not a compile: it runs under nice, not through the
# build queue. Ctrl-C saves a checkpoint; `chessnn train --resume RUN_ID`
# continues it.
train-mlp: sync
	nice -n 10 $(UV) run --locked chessnn train --arch mlp --variant human --size s --framework torch
