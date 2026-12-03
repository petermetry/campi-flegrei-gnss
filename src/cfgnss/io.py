"""Download and parse GNSS products from the Nevada Geodetic Laboratory (NGL).

NGL publishes daily station positions for >20,000 stations, processed with
GipsyX in the IGS20 frame. The ``tenv3`` files give east/north/up positions;
plate-fixed versions (e.g. ``EU`` = Eurasia-fixed) remove rigid plate motion so
local deformation is easier to see.

Reference: Blewitt, G., Hammond, W. C., & Kreemer, C. (2018). Harnessing the
GPS data explosion for interdisciplinary science. Eos, 99.
"""
from __future__ import annotations

import datetime as dt
import urllib.request
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

NGL_BASE = "https://geodesy.unr.edu"
TENV3_URL = NGL_BASE + "/gps_timeseries/IGS20/tenv3/{frame}/{station}.{frame}.tenv3"
STEPS_URL = NGL_BASE + "/NGLStationPages/steps.txt"

TENV3_COLUMNS = [
    "site", "yymmmdd", "decyear", "mjd", "week", "dow", "reflon",
    "e0", "east", "n0", "north", "u0", "up", "ant",
    "sig_e", "sig_n", "sig_u", "corr_en", "corr_eu", "corr_nu",
    "lat", "lon", "height",
]

_MONTHS = {m: i for i, m in enumerate(
    ["JAN", "FEB", "MAR", "APR", "MAY", "JUN", "JUL", "AUG", "SEP", "OCT", "NOV", "DEC"], start=1)}


def download(url: str, dest: Path, overwrite: bool = False, timeout: int = 120) -> Path:
    """Download ``url`` to ``dest`` unless it already exists."""
    dest = Path(dest)
    if dest.exists() and not overwrite:
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    with urllib.request.urlopen(url, timeout=timeout) as r, open(tmp, "wb") as f:
        f.write(r.read())
    tmp.replace(dest)
    return dest


def download_tenv3(station: str, raw_dir: Path, frame: str = "EU", overwrite: bool = False) -> Path:
    url = TENV3_URL.format(frame=frame, station=station.upper())
    return download(url, Path(raw_dir) / f"{station.upper()}.{frame}.tenv3", overwrite=overwrite)


def download_steps(raw_dir: Path, overwrite: bool = False) -> Path:
    return download(STEPS_URL, Path(raw_dir) / "steps.txt", overwrite=overwrite)


def parse_yymmmdd(s: str) -> dt.date:
    """Parse NGL dates like ``22DEC16`` (2022-12-16). Years >= 90 are 19xx."""
    yy, mon, dd = int(s[:2]), _MONTHS[s[2:5].upper()], int(s[5:7])
    year = 1900 + yy if yy >= 90 else 2000 + yy
    return dt.date(year, mon, dd)


def decimal_year(d: dt.date) -> float:
    start = dt.date(d.year, 1, 1)
    end = dt.date(d.year + 1, 1, 1)
    return d.year + (d - start).days / (end - start).days


def read_tenv3(path: Path) -> pd.DataFrame:
    """Read an NGL tenv3 file.

    Returns a DataFrame with decimal-year time ``t``, calendar ``date``,
    east/north/up positions ``e, n, u`` in metres (relative to the series
    median, so numbers stay small) and their 1-sigma formal errors.
    """
    df = pd.read_csv(path, sep=r"\s+", skiprows=1, names=TENV3_COLUMNS)
    out = pd.DataFrame({
        "t": df["decyear"].astype(float),
        "date": pd.to_datetime(df["mjd"], unit="D", origin=pd.Timestamp("1858-11-17")),
        "e": df["e0"] + df["east"],
        "n": df["n0"] + df["north"],
        "u": df["u0"] + df["up"],
        "sig_e": df["sig_e"], "sig_n": df["sig_n"], "sig_u": df["sig_u"],
        "ant": df["ant"],
    })
    for c in ("e", "n", "u"):
        out[c] = out[c] - out[c].median()
    lon = float(df["lon"].iloc[-1]) % 360.0
    out.attrs.update(
        station=str(df["site"].iloc[0]),
        lat=float(df["lat"].iloc[-1]),
        lon=lon - 360.0 if lon > 180 else lon,
        height=float(df["height"].iloc[-1]),
    )
    return out.sort_values("t").reset_index(drop=True)


@dataclass(frozen=True)
class Step:
    station: str
    date: dt.date
    kind: int            # 1 = equipment/processing change, 2 = earthquake
    info: str            # description (kind 1) or event id (kind 2)
    magnitude: float | None = None
    distance_km: float | None = None

    @property
    def t(self) -> float:
        return decimal_year(self.date)


def read_steps(path: Path, station: str) -> list[Step]:
    """Return NGL step-file entries for one station.

    Kind-1 lines: ``SITE YYMMMDD 1 description``.
    Kind-2 lines: ``SITE YYMMMDD 2 threshold_km distance_km magnitude event_id``.
    """
    steps: list[Step] = []
    with open(path) as f:
        for line in f:
            p = line.split()
            if len(p) < 4 or p[0] != station.upper():
                continue
            date = parse_yymmmdd(p[1])
            kind = int(p[2])
            if kind == 1:
                steps.append(Step(p[0], date, 1, " ".join(p[3:])))
            elif kind == 2 and len(p) >= 7:
                steps.append(Step(p[0], date, 2, p[6], magnitude=float(p[5]), distance_km=float(p[4])))
    return sorted(steps, key=lambda s: s.date)


def antenna_height_changes(df: pd.DataFrame) -> list[float]:
    """Epochs where the antenna height in the station metadata changes.

    These are not always listed in NGL's steps file, but a wrong antenna
    height in the RINEX metadata produces a vertical offset of exactly the
    height error, so every change is a candidate step.
    """
    a = df["ant"].to_numpy()
    idx = [i for i in range(1, len(a)) if a[i] != a[i - 1]]
    return [float(df["t"].iloc[i]) for i in idx]


def station_coords(frames: dict[str, pd.DataFrame]) -> pd.DataFrame:
    return pd.DataFrame(
        [{"station": k, "lat": v.attrs["lat"], "lon": v.attrs["lon"], "height": v.attrs["height"],
          "t_start": float(v["t"].iloc[0]), "t_end": float(v["t"].iloc[-1]), "n_days": len(v)}
         for k, v in frames.items()]
    ).set_index("station")

