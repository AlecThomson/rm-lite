# Contributing

Set up a development environment with [uv](https://docs.astral.sh/uv/):

```bash
uv sync
uv run prek install
```

Run the checks and tests:

```bash
uv run prek run --all-files
uv run pytest
```

CI runs the same checks, then the tests on every supported Python. Tooling is
shared with other projects through
[python-template](https://github.com/AlecThomson/python-template), so changes
to shared configuration belong there.
