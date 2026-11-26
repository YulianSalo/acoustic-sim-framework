"""Shared pytest configuration: thread pinning, paths, terrain-tile skip."""
from __future__ import annotations

import os

# N7: pin before any numpy import (also done in tests/__init__.py).
for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
             "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_var] = "1"

from pathlib import Path  # noqa: E402

import pytest  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parent.parent
TILE_PATH = REPO_ROOT / "terrain_data" / "N50E019.hgt"


@pytest.fixture(scope="session")
def repo_root() -> Path:
    return REPO_ROOT


@pytest.fixture(scope="session")
def tile_path() -> Path:
    return TILE_PATH


def pytest_collection_modifyitems(config, items):
    """Auto-skip ``needs_terrain`` tests when the SRTM tile is absent."""
    if TILE_PATH.exists():
        return
    skip = pytest.mark.skip(reason=f"terrain tile missing: {TILE_PATH}")
    for item in items:
        if "needs_terrain" in item.keywords:
            item.add_marker(skip)
