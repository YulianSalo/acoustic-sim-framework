"""Shared paths for the paper scripts.

Every script in ``paper/`` starts with

    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import common

which puts the repository root (``acoustic_tracking``, ``terrain_uav_poc``) and ``paper/`` on
``sys.path``, so the scripts run from any working directory, also with ``python -I``.

Directories:
  ROOT     repository root
  FIGURES  paper/figures/   figure PNG/PDF files and the small markdown tables written with them
  RESULTS  paper/results/   cached simulation results (JSON, text output, NPZ time series)
  DATA     paper/data/      input data (digitised engine spectrum)

Terrain: the package loads the SRTM tile from the cwd-relative path ``terrain_data/N50E019.hgt``
(``acoustic_tracking.environment.terrain.HGT_FILE``). ``terrain_tile()`` checks that the tile is
present, changes the working directory to the repository root (so the package default also
resolves) and returns the absolute tile path, which the scripts pass to ``load_terrain``.
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PAPER = ROOT / "paper"
FIGURES = PAPER / "figures"
RESULTS = PAPER / "results"
DATA = PAPER / "data"
TILE = ROOT / "terrain_data" / "N50E019.hgt"

for _p in (str(PAPER), str(ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)


def terrain_tile() -> str:
    """Absolute path of the SRTM tile N50E019; also sets the cwd to the repository root."""
    if not TILE.is_file():
        raise FileNotFoundError(
            f"SRTM tile not found: {TILE}. Place the 1-arc-second tile N50E019.hgt "
            "(3601 x 3601, big-endian int16) in terrain_data/ (see terrain_data/terrain_tiles.md).")
    os.chdir(ROOT)
    return str(TILE)


def results_path(name: str) -> Path:
    """Path for a result file: names without a directory part go to paper/results/."""
    p = Path(name)
    if p.is_absolute() or p.parent != Path("."):
        return p
    RESULTS.mkdir(parents=True, exist_ok=True)
    return RESULTS / p
