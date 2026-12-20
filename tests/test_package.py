from __future__ import annotations

import importlib.metadata

import rm_lite as m


def test_version() -> None:
    assert importlib.metadata.version("rm-lite") == m.__version__
