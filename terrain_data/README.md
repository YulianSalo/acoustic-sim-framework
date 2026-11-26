# Terrain data

The simulation needs one SRTM 1-arc-second elevation tile:

| File | Coverage | Format | Size | SHA-256 of the file used for the paper |
|---|---|---|---|---|
| `N50E019.hgt` | 50–51° N, 19–20° E (southern Poland) | 3601 × 3601 big-endian int16, metres above the EGM96 geoid | 25 934 402 bytes | `45c1d841ff76f87ebbf6e5041a9d2a680372caa52020b55964665a614ee38508` |

Place it here as `terrain_data/N50E019.hgt` (the path is relative to the repository root,
`acoustic_tracking/environment/terrain.py: HGT_FILE`; run the code from the repository root).
The tile is not part of this repository. Tests that need it are marked `needs_terrain` and
are skipped when it is missing.

## How to obtain it

SRTM data (Shuttle Radar Topography Mission, NASA/NGA, distributed by NASA LP DAAC and USGS)
are in the public domain. The product is **NASA SRTM Global 1 arc second, version 3
(SRTMGL1.003)**, DOI [10.5067/MEaSUREs/SRTM/SRTMGL1.003](https://doi.org/10.5067/MEaSUREs/SRTM/SRTMGL1.003).

1. Create a free NASA Earthdata login (https://urs.earthdata.nasa.gov).
2. Download the tile `N50E019.SRTMGL1.hgt.zip`, e.g. from NASA Earthdata Search
   (https://search.earthdata.nasa.gov, collection "SRTMGL1") or the LP DAAC data pool.
3. Unzip it and rename/move the file to `terrain_data/N50E019.hgt`.
4. Check the file: `shasum -a 256 terrain_data/N50E019.hgt` (macOS) or
   `sha256sum terrain_data/N50E019.hgt` (Linux) should print the checksum above.

The same data are also available from USGS EarthExplorer ("SRTM 1 Arc-Second Global"),
usually in other file formats (GeoTIFF, BIL, DTED); those need a conversion to the raw
`.hgt` layout above and may not reproduce the checksum byte for byte.

Only a square of at most about 9 km × 9 km around 50.5° N, 19.5° E is read
(`scenario_half_size` in `terrain_uav_poc/simulation.py`).

Acknowledgement: SRTM data courtesy of NASA JPL / NASA LP DAAC and USGS.
