"""Coordinate helpers: geographic <-> local Cartesian (km) around an origin."""
from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path

import numpy as np
from pyproj import Transformer


@lru_cache(maxsize=8)
def _transformers(lat0: float, lon0: float):
    # Azimuthal equidistant projection centred on the origin: distances from
    # the caldera centre are exact, and distortion is negligible over ~50 km.
    local = f"+proj=aeqd +lat_0={lat0} +lon_0={lon0} +datum=WGS84 +units=m +no_defs"
    fwd = Transformer.from_crs("EPSG:4326", local, always_xy=True)
    inv = Transformer.from_crs(local, "EPSG:4326", always_xy=True)
    return fwd, inv


def to_local_km(lon, lat, lat0: float, lon0: float):
    fwd, _ = _transformers(lat0, lon0)
    x, y = fwd.transform(np.asarray(lon, float), np.asarray(lat, float))
    return np.asarray(x) / 1e3, np.asarray(y) / 1e3


def to_lonlat(x_km, y_km, lat0: float, lon0: float):
    _, inv = _transformers(lat0, lon0)
    lon, lat = inv.transform(np.asarray(x_km, float) * 1e3, np.asarray(y_km, float) * 1e3)
    return np.asarray(lon), np.asarray(lat)


def load_coastline_km(path: Path, lat0: float, lon0: float) -> list[np.ndarray]:
    """Read a GeoJSON (Multi)LineString coastline and project every line to km."""
    gj = json.loads(Path(path).read_text())
    lines = []
    for feat in gj["features"]:
        geom = feat["geometry"]
        parts = geom["coordinates"] if geom["type"] == "MultiLineString" else [geom["coordinates"]]
        for part in parts:
            a = np.asarray(part, float)
            x, y = to_local_km(a[:, 0], a[:, 1], lat0, lon0)
            lines.append(np.column_stack([x, y]))
    return lines
