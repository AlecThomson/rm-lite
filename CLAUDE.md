# rm-lite

Mini reimplementation of RM-Tools. Fully typed Python, mypy strict on
`rm_lite/*`.

## Data (this repo only, overrides global caution)

Root FITS cutouts and `scratch.ipynb` are dev/test fixtures, not SKA proprietary
data. OK to read/run directly. Same for anything under `tests/` or
`rm_lite/data/`.

## Environment

Use `uv run` for everything. Never call `pytest`/`mypy`/`ruff` bare.

## Verify gate (run before calling any task done)

```bash
uv run pytest tests/<touched modules>
uv run prek run --hook-stage manual --all-files
```

Locally, run only the tests for the modules you touched. Never run the full
suite locally; push and let GitHub CI run it (`.github/workflows/ci.yml`), then
check the result there.

`--hook-stage manual` because that is what CI passes (the `prek` job). Today it
runs the same hooks as the bare invocation, so match it rather than discover the
difference the first time a manual-stage hook is added.

## Docs

`docs/` uses sphinx-autoapi + myst-nb. When a public function/param in
`rm_lite/` changes shape, update its docstring in the same change. Only touch
the example notebooks when they would otherwise be wrong or broken, not for
every code change.

## Code style

- Functions: short Google docstrings (`Args:`/`Returns:`/`Raises:` where
  useful). NamedTuple fields and comments: terse one-liners (`"""Does X"""`).
- Write like a human, not a manual. No over-explaining, no em/en dashes anywhere
  (docs, comments, commit messages, prose).
- `from __future__ import annotations` required in every module (ruff isort
  enforces).
- Python must be fully typed. mypy strict + `disallow_untyped_defs` on
  `rm_lite.*`.
- Ruff ruleset is wide (see `pyproject.toml`); don't add per-file ignores
  without asking.
- Prefer plain Options/Results containers (NamedTuple/dataclass) over full OOP
  with methods and inheritance. Functions take an Options object, return a
  Results object. Reach for a class-with-methods only when state genuinely needs
  to persist across calls.

## Example notebooks demonstrate, they don't test

Notebooks in `docs/examples/` are for a radio astronomer reading them, not a
test suite. They must run (CI executes them), and a claim in the prose should be
backed by a plot or a printed number the reader can see. Do not stack up
assertions or tolerance checks: those belong in `tests/`. At most, assert the
one headline result a notebook exists to show. Never print "OK" for something
that was not checked.

Write the prose like the original 1D/2D notebooks: short, plain sentences in the
terms an astronomer uses. No bold in prose, no sales language ("wins", "buys
you", "safe to leave on"), no invented jargon ("floor", "support", "knob",
"point-safe"), and no history of the code ("as before this option existed").
Stale docs are worse than no docs.

## Template

This repo is generated from
[python-template](https://github.com/AlecThomson/python-template) with Copier.
Tooling config (prek hooks, ruff, mypy, ty, pytest, CI and CD) comes from the
template and arrives in "Template sync" PRs. Change shared tooling in the
template, not here, unless it is specific to this project.
