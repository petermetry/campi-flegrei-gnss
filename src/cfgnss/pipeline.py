"""End-to-end pipeline: download -> trajectory models -> epoch velocities -> Mogi inversions -> figures.

Run from the project root:

    python -m cfgnss.pipeline                 # uses config.toml, downloads missing data
    python -m cfgnss.pipeline --offline       # only use files already in data/raw
"""
from __future__ import annotations

import argparse
import json
import sys
import tomllib
from pathlib import Path

import numpy as np
import pandas as pd

from . import geo, io, mogi, plotting
from .timeseries import detect_offsets, fit_trajectory

COMPONENTS = ("e", "n", "u")

# Published values at Rione Terra (RITE), used only as an independent check.
# Rates: INGV Osservatorio Vesuviano surveillance bulletins (2025-2026) and press
# reports of them; cumulative: De Martino et al. (2021, Remote Sensing 13:2725) and
# INGV monthly bulletins. Times are decimal years. See README for links.
PUBLISHED_RATES = [
    {"t1": 2024.65, "t2": 2025.12, "mm_per_month": 10},
    {"t1": 2025.12, "t2": 2025.25, "mm_per_month": 30},
    {"t1": 2025.25, "t2": 2025.77, "mm_per_month": 15},
    {"t1": 2025.77, "t2": 2025.96, "mm_per_month": 25},
    {"t1": 2025.96, "t2": 2026.09, "mm_per_month": 15},
    {"t1": 2026.09, "t2": 2026.80, "mm_per_month": 10},
]
PUBLISHED_CUMULATIVE = [   # uplift at RITE since November 2005 (2005.85)
    {"t": 2019.95, "m": 0.650, "label": "~65 cm by Dec 2019 (De Martino et al. 2021)"},
    {"t": 2026.08, "m": 1.615, "label": "161.5 cm (INGV, Jan 2026)"},
    {"t": 2026.33, "m": 1.645, "label": "164.5 cm (INGV, Apr 2026)"},
    {"t": 2026.66, "m": 1.685, "label": "168.5 cm (INGV, Aug 2026)"},
]
# Periods with a published central uplift, for the effective-depth analysis.
DEPTH_PERIODS = [
    {"name": "Nov 2005 - Dec 2019", "t1": 2005.85, "t2": 2019.95, "uplift_m": 0.650, "sigma_m": 0.03},
    {"name": "Dec 2019 - Jan 2026", "t1": 2019.95, "t2": 2026.08, "uplift_m": 0.965, "sigma_m": 0.04},
    {"name": "Jan 2025 - Jul 2026", "t1": 2025.00, "t2": 2026.55, "uplift_m": 0.295, "sigma_m": 0.02},
]


def load_config(path: Path) -> dict:
    with open(path, "rb") as f:
        return tomllib.load(f)


def fit_station(df: pd.DataFrame, steps: list[io.Step], tcfg: dict) -> tuple[dict, list[dict]]:
    """Fit e/n/u trajectory models with offsets from three sources.

    1. NGL steps file: equipment changes, plus earthquakes that pass the
       distance rule and are not explicitly ignored;
    2. antenna-height changes in the tenv3 metadata column;
    3. data-driven detection of remaining jumps in the residuals.
    """
    records = []
    for st in steps:
        if st.kind == 1:
            records.append({"t": st.t, "date": st.date.isoformat(), "source": "NGL equipment", "info": st.info})
        elif (st.distance_km is not None and st.distance_km <= tcfg["earthquake_max_distance_km"]
              and st.info not in tcfg["ignore_events"]):
            records.append({"t": st.t, "date": st.date.isoformat(), "source": "NGL earthquake", "info": st.info})
    for t in io.antenna_height_changes(df):
        records.append({"t": t, "date": _date(df, t), "source": "antenna-height metadata", "info": "height changed"})

    def _fit(recs):
        times = sorted({r["t"] for r in recs})
        return {c: fit_trajectory(df["t"], df[c], df[f"sig_{c}"], times,
                                  knot_spacing=tcfg["knot_spacing_yr"], smoothing=tcfg["smoothing"],
                                  clip=tcfg["outlier_clip_sigma"]) for c in COMPONENTS}

    fits = _fit(records)
    thresholds = {"e": tcfg["detect_threshold_horizontal_mm"] / 1e3,
                  "n": tcfg["detect_threshold_horizontal_mm"] / 1e3,
                  "u": tcfg["detect_threshold_vertical_mm"] / 1e3}
    for _ in range(3):                                    # a few detection rounds
        new = []
        for c in COMPONENTS:
            resid = df[c].to_numpy() - fits[c].predict(df["t"].to_numpy())
            for t in detect_offsets(df["t"].to_numpy(), resid, thresholds[c]):
                if all(abs(t - r["t"]) > 30 / 365.25 for r in records + new):
                    new.append({"t": t, "date": _date(df, t), "source": "detected", "info": f"jump in {c}"})
        if not new:
            break
        records += new
        fits = _fit(records)
    modelled = set(fits["u"].step_times)
    records = [r for r in records if r["t"] in modelled]
    for r in records:
        i = fits["u"].step_times.index(r["t"])
        r["offset_u_mm"] = float(fits["u"].coef[fits["u"].sl_steps][i] * 1e3)
    return fits, sorted(records, key=lambda r: r["t"])


def _date(df: pd.DataFrame, t: float) -> str:
    i = int(np.argmin(np.abs(df["t"].to_numpy() - t)))
    return df["date"].iloc[i].date().isoformat()


def coverage(df: pd.DataFrame, t1: float, t2: float) -> float:
    """Fraction of days in [t1, t2] that have an observation."""
    n = ((df["t"] >= t1) & (df["t"] <= t2)).sum()
    return float(n / max((t2 - t1) * 365.25, 1))


def run(config_path: Path, offline: bool = False) -> dict:
    root = config_path.parent
    cfg = load_config(config_path)
    o = cfg["origin"]
    lat0, lon0 = o["lat"], o["lon"]
    raw = root / cfg["data"]["raw_dir"]
    out = root / "results"
    figs = out / "figures"
    figs.mkdir(parents=True, exist_ok=True)

    # 1. data -----------------------------------------------------------------
    stations = cfg["data"]["stations"]
    if not offline:
        print("Downloading NGL products (skipped when already cached)...")
        io.download_steps(raw)
        for s in stations:
            io.download_tenv3(s, raw, frame=cfg["data"]["frame"])
    frames = {s: io.read_tenv3(raw / f"{s}.{cfg['data']['frame']}.tenv3") for s in stations}
    coords = io.station_coords(frames)
    coords["x_km"], coords["y_km"] = geo.to_local_km(coords["lon"], coords["lat"], lat0, lon0)
    coords["r_km"] = np.hypot(coords["x_km"], coords["y_km"])

    # 2. trajectory models -----------------------------------------------------
    print("Fitting trajectory models...")
    fits, used_steps = {}, {}
    for s in stations:
        all_steps = io.read_steps(raw / "steps.txt", s)
        fits[s], used_steps[s] = fit_station(frames[s], all_steps, cfg["trajectory"])
        f = fits[s]["u"]
        print(f"  {s}: {f.info['n_obs']} days, {f.info['n_outliers']} outliers, "
              f"{len(f.step_times)} offsets, WRMS e/n/u = "
              f"{fits[s]['e'].wrms*1e3:.1f}/{fits[s]['n'].wrms*1e3:.1f}/{f.wrms*1e3:.1f} mm")

    station_rows = []
    for s in stations:
        row = coords.loc[s].to_dict() | {"station": s}
        for c in COMPONENTS:
            row[f"wrms_{c}_mm"] = fits[s][c].wrms * 1e3
            row[f"outliers_{c}"] = fits[s][c].info["n_outliers"]
        row["offsets"] = "; ".join(f"{r['date']} {r['source']} ({r['offset_u_mm']:+.0f} mm up)"
                                   for r in used_steps[s])
        station_rows.append(row)
    stations_df = pd.DataFrame(station_rows).set_index("station").sort_values("r_km")
    stations_df.to_csv(out / "stations.csv", float_format="%.4f")

    # 3. epoch velocities + Mogi inversions -----------------------------------
    icfg = cfg["inversion"]
    margin = icfg["edge_margin_yr"]
    vel_rows, inv_results = [], []
    for ep in cfg["epochs"]:
        rows = []
        for s in stations_df.index:
            f = fits[s]
            if f["u"].t_range[0] > ep["t1"] - margin or f["u"].t_range[1] < ep["t2"] + margin:
                continue
            if coverage(frames[s], ep["t1"], ep["t2"]) < icfg["min_coverage"]:
                continue
            # the velocity S(t2)-S(t1) must not rest on spline interpolation across a gap
            w = icfg["boundary_window_yr"]
            if (coverage(frames[s], ep["t1"], ep["t1"] + w) < 0.5
                    or coverage(frames[s], ep["t2"] - w, ep["t2"]) < 0.5):
                continue
            r = {"epoch": ep["name"], "station": s}
            for c in COMPONENTS:
                v, sg = f[c].mean_velocity(ep["t1"], ep["t2"])
                floor = icfg["sigma_floor_vertical"] if c == "u" else icfg["sigma_floor_horizontal"]
                r[f"v{c}_mm_yr"] = v * 1e3
                r[f"s{c}_formal_mm_yr"] = sg * 1e3
                r[f"s{c}_mm_yr"] = float(np.hypot(sg * 1e3, floor))
            rows.append(r)
        ev = pd.DataFrame(rows)
        if len(ev) < 3:
            print(f"Epoch {ep['name']}: only {len(ev)} usable stations, skipped")
            continue
        vel_rows.append(ev)
        names = list(ev["station"])
        xs = stations_df.loc[names, "x_km"].to_numpy()
        ys = stations_df.loc[names, "y_km"].to_numpy()
        obs = ev[["ve_mm_yr", "vn_mm_yr", "vu_mm_yr"]].to_numpy()
        sig = ev[["se_mm_yr", "sn_mm_yr", "su_mm_yr"]].to_numpy()

        # multi-start to avoid local minima in the depth/volume valley
        fix, fix_d = None, None
        if ep.get("geometry_from"):
            prev = next(R for R in inv_results if R["name"] == ep["geometry_from"])
            fix = tuple(prev["result"].params[:2])
            fix_d = float(prev["result"].params[2])
        best = None
        for d0 in (1.5, 3.0, 5.0):
            for dv0 in (0.5, 2.0, 8.0):
                r_ = mogi.invert(xs, ys, obs, sig, p0=(0.0, 0.0, d0, dv0, 0.0, 0.0), fix_xy=fix,
                                 fix_depth=fix_d, translation=icfg["estimate_translation"])
                if best is None or r_.chi2 < best.chi2:
                    best = r_
        best = mogi.monte_carlo(best, n=icfg["monte_carlo_samples"], seed=42)
        depths = np.linspace(0.5, 8.0, 151)
        dv_max = max(4 * best.params[3], 1.0)
        dvs = np.linspace(0.0, dv_max, 121)
        grid = mogi.misfit_grid(best, depths, dvs)
        src_lon, src_lat = geo.to_lonlat(best.params[0], best.params[1], lat0, lon0)
        lo, hi = best.peak_uplift_interval()
        summary = {
            "epoch": ep["name"], "t1": ep["t1"], "t2": ep["t2"], "note": ep.get("note", ""),
            "geometry_from": ep.get("geometry_from", None),
            "stations": names,
            "params": dict(zip(mogi.PARAM_NAMES, map(float, best.params))),
            "sigmas_mc": dict(zip(mogi.PARAM_NAMES, map(float, best.sigmas))),
            "source_lon": float(src_lon), "source_lat": float(src_lat),
            "chi2": best.chi2, "dof": best.dof, "reduced_chi2": best.reduced_chi2,
            "peak_uplift_mm_yr": best.peak_uplift_mm(),
            "peak_uplift_mm_yr_95": [lo, hi],
            "residuals_mm_yr": {n_: dict(zip(COMPONENTS, map(float, best.obs[i] - best.pred[i])))
                                for i, n_ in enumerate(names)},
            "mc_samples": int(len(best.samples)),
        }
        (out / f"mogi_{ep['name'].replace(' ', '_')}.json").write_text(json.dumps(summary, indent=2))
        inv_results.append({"name": ep["name"], "stations": names, "result": best, "summary": summary,
                            "grid": grid, "grid_depths": depths, "grid_dv": dvs,
                            "figures": ep.get("figures", ["map"])})
        p, sd = best.params, best.sigmas
        print(f"Epoch {ep['name']}: {', '.join(names)} | depth {p[2]:.2f}±{sd[2]:.2f} km, "
              f"dV {p[3]:.2f}±{sd[3]:.2f} Mm3/yr, source ({p[0]:.2f}, {p[1]:.2f}) km, "
              f"translation ({p[4]:.1f}, {p[5]:.1f}) mm/yr, chi2/dof {best.reduced_chi2:.2f}, "
              f"peak uplift {best.peak_uplift_mm():.0f} mm/yr ({lo:.0f}-{hi:.0f})")
    pd.concat(vel_rows).to_csv(out / "epoch_velocities.csv", index=False, float_format="%.3f")

    # 4. implied uplift at the source centre from rim-station radial motion ----
    # Mogi geometry from the epoch with near-field coverage; the regional
    # translation of that inversion is removed from the horizontals first.
    icr = cfg["implied_rate"]
    ref = next(R for R in inv_results if R["name"] == icr["geometry_from"])["result"].params
    tt = np.arange(2004.0, 2027.0, 1 / 52)
    curves, rows = [], []
    for s in stations_df.index:
        x, y = stations_df.loc[s, ["x_km", "y_km"]]
        r = float(np.hypot(x - ref[0], y - ref[1]))
        if r > icr["max_distance_km"] or r < 4 or fits[s]["u"].t_range[1] - fits[s]["u"].t_range[0] < 4:
            continue
        t, rad, sig = radial_series(frames[s], fits[s], x - ref[0], y - ref[1], ref[4], ref[5])
        f = fit_trajectory(t, rad, sig, [], knot_spacing=icr["knot_spacing_yr"], smoothing=icr["smoothing"],
                           clip=cfg["trajectory"]["outlier_clip_sigma"])
        g_r = r * ref[2] ** 2 / (r**2 + ref[2] ** 2) ** 1.5        # u_r(r) / u_z(0) for a Mogi source
        has_data = _near_data(t, tt, max_gap_days=45)
        cum = (f.predict(tt, parts=("spline",)) - f.predict([max(tt[0], f.t_range[0])], parts=("spline",))) / g_r
        v, sv = f.velocity(tt)
        cum[~has_data] = np.nan
        v[~has_data] = np.nan
        curves.append({"station": s, "r_km": r, "g_r": g_r, "t": tt, "cum_m": cum,
                       "rate_mm_month": v / g_r * 1e3 / 12, "rate_sig_mm_month": sv / g_r * 1e3 / 12,
                       "t_obs": t, "rad_obs_m": rad, "t_start": f.t_range[0]})
    # Stations that start later, and segments after a data gap longer than a year
    # (whose level is not recoverable: the offset at the restart trades off with
    # the spline across the gap), are aligned to the mean of the other stations.
    todo = []
    for c in curves:
        c["aligned"] = []
        c["final"] = np.zeros(len(tt), bool)
        for k, (i0, i1) in enumerate(_segments(c["t"], c["cum_m"], min_gap_yr=1.0)):
            if k == 0 and c["t_start"] < 2005.5:
                c["final"][i0:i1] = True                # reference segments start with the unrest
            else:
                todo.append((i0, i1, c))
    for i0, i1, c in sorted(todo, key=lambda x: x[0]):  # align in chronological order
        for j in range(i0, min(i1, i0 + 26)):           # first week (within ~6 months) with overlap
            others = [o["cum_m"][j] for o in curves
                      if o is not c and o["final"][j] and np.isfinite(o["cum_m"][j])]
            if others and np.isfinite(c["cum_m"][j]):
                c["cum_m"][i0:i1] += np.mean(others) - c["cum_m"][j]
                c["aligned"].append(float(tt[j]))
                break
        c["final"][i0:i1] = True
    for c in curves:
        for ti, cm, rm, rs in zip(tt, c["cum_m"], c["rate_mm_month"], c["rate_sig_mm_month"]):
            if np.isfinite(cm):
                rows.append({"station": c["station"], "t": round(float(ti), 4), "implied_cum_uplift_m": cm,
                             "implied_rate_mm_month": rm, "rate_sigma_formal_mm_month": rs})
    pd.DataFrame(rows).to_csv(out / "implied_centre_uplift.csv", index=False, float_format="%.4f")

    # 4b. effective source depth from the ratio rim-radial / published central uplift
    lat_r, lon_r = cfg["origin"]["lat"], cfg["origin"]["lon"]
    rite_xy = np.array(geo.to_local_km(lon_r, lat_r, lat0, lon0)) - ref[:2]
    depth_rows = effective_depths(curves, DEPTH_PERIODS, float(np.hypot(*rite_xy)), seed=1)
    pd.DataFrame(depth_rows).to_csv(out / "effective_depth.csv", index=False, float_format="%.3f")

    # 5. figures ---------------------------------------------------------------
    print("Drawing figures...")
    qa = cfg["figures"]["qa_station"]
    f_qa = fits[qa]["u"]
    plotting.offset_qa(frames[qa], f_qa, used_steps[qa], figs / "fig1_offset_qa.png",
                       window=tuple(cfg["figures"]["qa_window"]))
    plotting.implied_cumulative(curves, figs / "fig2_implied_cumulative_uplift.png", PUBLISHED_CUMULATIVE, ref[2])
    plotting.implied_rate(curves, figs / "fig3_implied_uplift_rate.png", PUBLISHED_RATES, ref[2])
    coast = geo.load_coastline_km(root / "data" / "coastline_campi_flegrei.geojson", lat0, lon0)
    plotting.effective_depth(depth_rows, figs / "fig6_effective_depth.png", ref[2])
    plotting.inversion_panels([R for R in inv_results if "map" in R["figures"]], coast,
                              figs / "fig4_mogi_inversions.png")
    plotting.tradeoff([R for R in inv_results if "tradeoff" in R["figures"]],
                      figs / "fig5_depth_volume_tradeoff.png")

    write_summary(out, stations_df, inv_results, curves, depth_rows)
    print(f"Done. Results in {out}")
    return {"stations": stations_df, "inversions": inv_results, "curves": curves}


def radial_series(df: pd.DataFrame, fits: dict, dx_km: float, dy_km: float, te_mm: float, tn_mm: float):
    """Outward (radial) horizontal position relative to the source, cleaned.

    Seasonal terms and offsets are removed with the station's trajectory
    models, and the regional translation (mm/yr) is removed as a linear trend.
    """
    t = df["t"].to_numpy()
    keep = fits["e"].keep & fits["n"].keep
    e = fits["e"].correct(t, df["e"].to_numpy()) - te_mm / 1e3 * (t - t[0])
    n = fits["n"].correct(t, df["n"].to_numpy()) - tn_mm / 1e3 * (t - t[0])
    r = np.hypot(dx_km, dy_km)
    c, s = dx_km / r, dy_km / r
    rad = e * c + n * s
    sig = np.sqrt((df["sig_e"].to_numpy() * c) ** 2 + (df["sig_n"].to_numpy() * s) ** 2)
    return t[keep], rad[keep], sig[keep]


def _segments(t: np.ndarray, v: np.ndarray, min_gap_yr: float) -> list[tuple[int, int]]:
    """Index ranges of finite runs in ``v`` separated by gaps longer than ``min_gap_yr``."""
    ok = np.flatnonzero(np.isfinite(v))
    if not len(ok):
        return []
    breaks = np.flatnonzero(np.diff(t[ok]) > min_gap_yr) + 1
    starts = np.concatenate([[0], breaks])
    ends = np.concatenate([breaks, [len(ok)]])
    return [(int(ok[a]), int(ok[b - 1]) + 1) for a, b in zip(starts, ends)]


def effective_depths(curves: list[dict], periods: list[dict], r_rite_km: float, seed: int = 0,
                     n_mc: int = 2000) -> list[dict]:
    """Solve u_r(r) / u_z(r_RITE) = observed ratio for the Mogi depth d.

    For a Mogi source, u_r(r)/u_z(0) = r d^2 / (r^2 + d^2)^1.5, which increases
    monotonically with d for d < r*sqrt(2); RITE sits a few hundred metres from
    the best-fit source, so u_z(r_RITE)/u_z(0) = d^3/(r_RITE^2 + d^2)^1.5 is
    included. Uncertainty: Monte Carlo over the rim radial displacement
    (+/- 1.5 mm, flicker-noise level for multi-year GNSS displacements) and the
    published uplift (+/- sigma_m).
    """
    from scipy.optimize import brentq

    def ratio(d, r):
        return (r * d**2 / (r**2 + d**2) ** 1.5) / (d**3 / (r_rite_km**2 + d**2) ** 1.5)

    def solve(target, r):
        lo, hi = 0.2, r * 1.4
        f = lambda d: ratio(d, r) - target  # noqa: E731
        if f(lo) * f(hi) > 0:
            return np.nan
        return brentq(f, lo, hi)

    rng = np.random.default_rng(seed)
    rows = []
    for per in periods:
        for c in curves:
            t_obs, rad = c["t_obs"], c["rad_obs_m"]
            def window_median(t0):
                m = np.abs(t_obs - t0) < 15 / 365.25
                return np.median(rad[m]) if m.sum() >= 10 else np.nan
            a, b = window_median(per["t1"]), window_median(per["t2"])
            if not (np.isfinite(a) and np.isfinite(b)):
                continue
            if np.any(np.diff(t_obs[(t_obs >= per["t1"]) & (t_obs <= per["t2"])]) > 1.0):
                continue                                   # no gaps longer than a year inside the period
            radial = b - a
            target = radial / per["uplift_m"]
            d = solve(target, c["r_km"])
            mc = [solve((radial + rng.normal(0, 0.0015)) / (per["uplift_m"] + rng.normal(0, per["sigma_m"])),
                        c["r_km"]) for _ in range(n_mc)]
            mc = np.array(mc)
            mc = mc[np.isfinite(mc)]
            lo, hi = np.percentile(mc, [2.5, 97.5]) if len(mc) > 50 else (np.nan, np.nan)
            rows.append({"period": per["name"], "t1": per["t1"], "t2": per["t2"], "station": c["station"],
                         "r_km": c["r_km"], "radial_mm": radial * 1e3, "uplift_m": per["uplift_m"],
                         "ratio": target, "depth_km": d, "depth_lo": lo, "depth_hi": hi})
    return rows


def _near_data(t_obs: np.ndarray, t_grid: np.ndarray, max_gap_days: float) -> np.ndarray:
    i = np.clip(np.searchsorted(t_obs, t_grid), 1, len(t_obs) - 1)
    d = np.minimum(np.abs(t_obs[i] - t_grid), np.abs(t_obs[i - 1] - t_grid))
    inside = (t_grid >= t_obs[0]) & (t_grid <= t_obs[-1])
    return inside & (d * 365.25 <= max_gap_days)


def write_summary(out: Path, stations_df: pd.DataFrame, inv: list[dict], curves: list[dict],
                  depth_rows: list[dict]):
    lines = ["# Results summary (auto-generated by `python -m cfgnss.pipeline`)", ""]
    lines += ["## Stations", "", "| Station | Distance (km) | Span | WRMS e/n/u (mm) | Offsets modelled |",
              "|---|---:|---|---|---|"]
    for s, r in stations_df.iterrows():
        lines.append(f"| {s} | {r.r_km:.1f} | {r.t_start:.1f}–{r.t_end:.1f} | "
                     f"{r.wrms_e_mm:.1f}/{r.wrms_n_mm:.1f}/{r.wrms_u_mm:.1f} | {r.offsets or '–'} |")
    lines += ["", "## Mogi inversions", "",
              "| Epoch | Stations | Depth (km) | ΔV (10⁶ m³/yr) | Source offset from Rione Terra (km E, N) "
              "| χ²/dof | Peak uplift (mm/yr, 95%) |", "|---|---|---|---|---|---:|---|"]
    for R in inv:
        p, sd, sm = R["result"].params, R["result"].sigmas, R["summary"]
        lo, hi = sm["peak_uplift_mm_yr_95"]
        lines.append(f"| {R['name']} | {', '.join(R['stations'])} | {p[2]:.2f} ± {sd[2]:.2f} | "
                     f"{p[3]:.2f} ± {sd[3]:.2f} | {p[0]:+.2f} ± {sd[0]:.2f}, {p[1]:+.2f} ± {sd[1]:.2f} | "
                     f"{sm['reduced_chi2']:.2f} | {sm['peak_uplift_mm_yr']:.0f} ({lo:.0f}–{hi:.0f}) |")
    lines += ["", "## Uplift at the centre implied by rim-station radial motion", "",
              "| Station | Distance (km) | Implied cumulative uplift since start (m) | "
              "Implied rate, 6-month window ending 3 months before the last day (mm/month) |",
              "|---|---:|---:|---:|"]
    for c in curves:
        ok = np.flatnonzero(np.isfinite(c["cum_m"]))
        if not len(ok):
            continue
        t_end = c["t"][ok[-1]]
        m = (c["t"] > t_end - 0.75) & (c["t"] <= t_end - 0.25) & np.isfinite(c["rate_mm_month"])
        rate = np.nanmean(c["rate_mm_month"][m]) if m.any() else np.nan
        lines.append(f"| {c['station']} | {c['r_km']:.1f} | {c['cum_m'][ok[-1]]:.2f} (to {t_end:.2f}) | {rate:.1f} |")
    lines += ["", "## Effective Mogi depth from rim radial displacement vs published central uplift", "",
              "| Period | Station | Rim radial (mm) | Central uplift (m) | Ratio | Depth (km, 95%) |",
              "|---|---|---:|---:|---:|---|"]
    for r in depth_rows:
        lines.append(f"| {r['period']} | {r['station']} | {r['radial_mm']:.1f} | {r['uplift_m']:.3f} | "
                     f"{r['ratio']:.4f} | {r['depth_km']:.2f} ({r['depth_lo']:.2f}–{r['depth_hi']:.2f}) |")
    (out / "summary.md").write_text("\n".join(lines) + "\n")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", type=Path, default=Path("config.toml"))
    ap.add_argument("--offline", action="store_true", help="do not download; use cached files only")
    a = ap.parse_args(argv)
    if not a.config.exists():
        sys.exit(f"Config not found: {a.config} (run from the project root)")
    run(a.config.resolve(), offline=a.offline)


if __name__ == "__main__":
    main()
