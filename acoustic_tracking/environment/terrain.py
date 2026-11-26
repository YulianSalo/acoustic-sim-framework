"""Terrain: SRTM tile load, elevation lookup and line-of-sight ray march.

Loads an SRTM ``.hgt`` tile, crops it to the region of interest (ROI), and gives
clamped, linearly interpolated elevation queries in a local ENU metric frame
(x east, y north, metres) about the ROI centre, using flat-earth scaling.
``check_los`` ray-marches between two points against the terrain.

Used by ``propagation.terrain_intensity`` and the simulation loop.

Notes: ``HGT_FILE`` is relative to the current working directory (run from the
repository root); ``load_terrain`` prints to stdout.
"""
from __future__ import annotations

import numpy as np
from scipy.interpolate import RegularGridInterpolator

# ── Tile & region constants ────────────────────────────────────

HGT_FILE = "terrain_data/N50E019.hgt"
TILE_SIZE = 3601

CENTER_LAT, CENTER_LON = 50.50, 19.50      # Tile center — flat terrain
HALF_LAT, HALF_LON = 0.135, 0.210          # ~30×30 km crop

M_PER_DEG_LAT = 111_320.0
M_PER_DEG_LON = 111_320.0 * np.cos(np.radians(CENTER_LAT))

def xy_to_latlon(x_m: float, y_m: float) -> tuple[float, float]:
    """Convert local Cartesian coordinates back to WGS84 Lat/Lon."""
    lat = (y_m / M_PER_DEG_LAT) + CENTER_LAT
    lon = (x_m / M_PER_DEG_LON) + CENTER_LON
    return lat, lon

# ── Load and crop ──────────────────────────────────────────────

def load_terrain(hgt_file=HGT_FILE, half_size_m=None):
    """Load SRTM tile, crop to ROI, return metric grids and interpolator.

    ``half_size_m``: half side (m) of a square ROI about the tile centre. None keeps the
    default ~30 x 30 km crop (``HALF_LAT``, ``HALF_LON``).
    """
    print("Loading SRTM terrain data...")
    raw = np.fromfile(hgt_file, dtype=">i2").reshape(TILE_SIZE, TILE_SIZE)

    lat_full = np.linspace(51.0, 50.0, TILE_SIZE)
    lon_full = np.linspace(19.0, 20.0, TILE_SIZE)

    if half_size_m is None:
        half_lat, half_lon = HALF_LAT, HALF_LON
    else:
        half_lat = half_size_m / M_PER_DEG_LAT
        half_lon = half_size_m / M_PER_DEG_LON

    lat_mask = (lat_full >= CENTER_LAT - half_lat) & (lat_full <= CENTER_LAT + half_lat)
    lon_mask = (lon_full >= CENTER_LON - half_lon) & (lon_full <= CENTER_LON + half_lon)

    lat_crop = lat_full[lat_mask]
    lon_crop = lon_full[lon_mask]
    elev_crop = raw[np.ix_(lat_mask, lon_mask)].astype(float)

    x_m = (lon_crop - CENTER_LON) * M_PER_DEG_LON
    y_m = (lat_crop - CENTER_LAT) * M_PER_DEG_LAT
    y_m_asc = y_m[::-1]
    elev_asc = elev_crop[::-1, :]

    interp = RegularGridInterpolator(
        (y_m_asc, x_m), elev_asc, method="linear",
        bounds_error=False, fill_value=None,
    )

    print(f"Terrain: {len(x_m)}×{len(y_m_asc)}, "
          f"elev {elev_asc.min():.0f}–{elev_asc.max():.0f} m")

    return TerrainModel(x_m, y_m_asc, elev_asc, interp)


class TerrainModel:
    """Encapsulates the cropped terrain grid and interpolator."""

    def __init__(self, x_m, y_m, elev, interp):
        self.x_m = x_m
        self.y_m = y_m
        self.elev = elev
        self.interp = interp
        self.x_min, self.x_max = float(x_m.min()), float(x_m.max())
        self.y_min, self.y_max = float(y_m.min()), float(y_m.max())

    def terrain_z(self, x, y):
        """Elevation at metric (x, y), clamped to grid bounds."""
        x = np.clip(x, self.x_min, self.x_max)
        y = np.clip(y, self.y_min, self.y_max)
        return float(self.interp((y, x)))

    def snap_to_surface(self, pos, height_above_ground=2.0):
        """Return pos with z set to terrain + offset."""
        z = self.terrain_z(pos[0], pos[1]) + height_above_ground
        return np.array([pos[0], pos[1], z])


def check_los(terrain, pos_a, pos_b, n_samples=100):
    """Ray-march between two points; return (is_clear, max_obstruction_height)."""
    t = np.linspace(0, 1, n_samples)[1:-1]
    max_excess = 0.0
    for ti in t:
        p = pos_a + ti * (pos_b - pos_a)
        ground_z = terrain.terrain_z(p[0], p[1])
        excess = ground_z - p[2]
        if excess > max_excess:
            max_excess = excess
    return max_excess <= 0, max_excess
