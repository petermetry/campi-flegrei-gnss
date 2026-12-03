"""Figures for the Campi Flegrei GNSS project (matplotlib only)."""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

INK = "#1f2328"
MUTED = "#6e7781"
OBS = "#24292f"
MODEL = "#cf222e"
ACCENT = "#0969da"
STATION_COLORS = ["#0969da", "#cf222e", "#1a7f37", "#8250df", "#bf8700", "#57606a", "#e16f24", "#116329", "#953800"]
# One colour per station across every figure.
STATION_COLOR = {"LICO": "#0969da", "IPRO": "#cf222e", "FRUL": "#1a7f37", "MAFE": "#8250df", "TAI1": "#bf8700",
                 "NAPO": "#57606a", "POIS": "#e16f24", "MORU": "#953800", "ENAV": "#116329"}


def color(station: str, i: int = 0) -> str:
    return STATION_COLOR.get(station, STATION_COLORS[i % len(STATION_COLORS)])

plt.rcParams.update({
    "figure.dpi": 110, "savefig.dpi": 170, "font.size": 9.5,
    "axes.edgecolor": MUTED, "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": MUTED,
    "axes.spines.top": False, "axes.spines.right": False, "axes.titleweight": "bold",
    "axes.titlesize": 10, "legend.frameon": False,
})


def _save(fig, path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return path


def offset_qa(df, fit, steps: list[dict], path: Path, window=(2021.5, 2024.5)):
    """Before/after view of the offset handling for one station (vertical)."""
    t = df["t"].to_numpy()
    m = (t >= window[0]) & (t <= window[1])
    raw = (df["u"].to_numpy() - fit.predict(t, parts=("seasonal",))) * 1e3
    clean = fit.correct(t, df["u"].to_numpy()) * 1e3
    model = fit.predict(t, parts=("spline", "steps")) * 1e3
    fig, axes = plt.subplots(2, 1, figsize=(10, 5.6), sharex=True)
    k = fit.keep
    ax = axes[0]
    ax.plot(t[m & k], raw[m & k], ".", ms=1.6, color="#8c959f", rasterized=True)
    ax.plot(t[m & ~k], raw[m & ~k], "x", ms=3, color="#d0d7de", rasterized=True)
    ax.plot(t[m], model[m], color=MODEL, lw=1.3, label="trajectory model (spline + offsets)")
    for st in steps:
        if window[0] <= st["t"] <= window[1]:
            ax.axvline(st["t"], color=ACCENT, lw=0.9, ls="--")
            ax.text(st["t"], 0.5, f" {st['date']}\n {st['source']}\n {st['offset_u_mm']:+.0f} mm",
                    transform=ax.get_xaxis_transform(), va="center", fontsize=7.5, color=ACCENT,
                    bbox=dict(fc="white", ec="none", alpha=0.85, pad=1))
    ax.set_ylabel("Up (mm)")
    ax.set_title(f"{df.attrs['station']}: vertical position as published (seasonal terms removed)", loc="left")
    ax.legend(loc="lower right")
    ax.grid(alpha=0.25, lw=0.5)
    ax = axes[1]
    ax.plot(t[m & k], clean[m & k], ".", ms=1.6, color="#8c959f", rasterized=True)
    ax.plot(t[m], fit.predict(t[m], parts=("spline",)) * 1e3, color=MODEL, lw=1.3)
    lo, hi = np.percentile(clean[m & k], [0.5, 99.5])
    ax.set_ylim(lo - 10, hi + 10)
    ax.set_ylabel("Up (mm)")
    ax.set_title("After removing the estimated offsets (outliers hidden)", loc="left")
    ax.grid(alpha=0.25, lw=0.5)
    fig.tight_layout()
    return _save(fig, path)


def implied_cumulative(curves: list[dict], path: Path, published: list[dict], depth_km: float):
    """Cumulative uplift at the source centre reconstructed from each rim station's radial motion."""
    fig, ax = plt.subplots(figsize=(10, 4.4))
    for i, c in enumerate(curves):
        col = color(c["station"], i)
        ax.plot(c["t"], c["cum_m"], color=col, lw=1.6, label=f"{c['station']} ({c['r_km']:.1f} km)")
    for k, p in enumerate(published):
        ax.plot(p["t"], p["m"], "D", color=INK, ms=6, zorder=5)
        ax.annotate(p["label"], (p["t"], p["m"]), xytext=(-8, 4 - 11 * (k % 3 if k else 0)),
                    textcoords="offset points", ha="right", fontsize=7.5, color=INK)
    if published:
        ax.plot([], [], "D", color=INK, ms=6, label="measured at Rione Terra (published)")
    ax.set_xlim(2004.5, 2027.2)
    ax.set_ylabel("Implied uplift above source (m)")
    ax.set_title("Uplift at the caldera centre reconstructed from horizontal motion 9–14 km away "
                 f"(Mogi, depth {depth_km:.1f} km from 2016–18)", loc="left")
    ax.set_ylim(-0.05, 1.85)
    ax.legend(loc="upper left", ncol=2)
    ax.grid(alpha=0.25, lw=0.5)
    return _save(fig, path)


def implied_rate(curves: list[dict], path: Path, published: list[dict], depth_km: float):
    """Uplift rate at the source centre implied by rim radial velocity, vs published INGV rates."""
    fig, ax = plt.subplots(figsize=(10, 4.4))
    for i, c in enumerate(curves):
        col = color(c["station"], i)
        ok = np.flatnonzero(np.isfinite(c["rate_mm_month"]))
        edge = c["t"] > c["t"][ok[-1]] - 0.25 if len(ok) else np.zeros(len(c["t"]), bool)
        body = np.where(edge, np.nan, c["rate_mm_month"])
        tail = np.where(edge | np.roll(edge, -1), c["rate_mm_month"], np.nan)
        ax.fill_between(c["t"], body - 2 * c["rate_sig_mm_month"], body + 2 * c["rate_sig_mm_month"],
                        color=col, alpha=0.10, lw=0)
        ax.plot(c["t"], body, color=col, lw=1.4, label=f"{c['station']}")
        ax.plot(c["t"], tail, color=col, lw=1.0, ls=":")
    for p in published:
        ax.plot([p["t1"], p["t2"]], [p["mm_per_month"]] * 2, color=INK, lw=3.2, solid_capstyle="butt")
    if published:
        ax.plot([], [], color=INK, lw=3.2, label="INGV, Rione Terra (published)")
    ax.axhline(0, color=MUTED, lw=0.7)
    ax.set_xlim(2010, 2027.2)
    ax.set_ylim(-5, 40)
    ax.set_ylabel("Uplift rate above source (mm/month)")
    ax.set_title("Uplift rate at the centre implied by rim radial velocity (±2σ formal; dotted = last 3 months, "
                 "spline end effect)", loc="left")
    ax.legend(loc="upper left", ncol=3)
    ax.grid(alpha=0.25, lw=0.5)
    return _save(fig, path)


def effective_depth(rows: list[dict], path: Path, depth_ref: float):
    """Effective Mogi depth per period and station, from rim-radial / central-uplift ratios."""
    import pandas as pd
    df = pd.DataFrame(rows)
    periods = list(dict.fromkeys(df["period"]))
    stations = list(dict.fromkeys(df["station"]))
    fig, ax = plt.subplots(figsize=(10, 4.0))
    width = 0.8 / max(len(stations), 1)
    for j, st in enumerate(stations):
        col = color(st, j)
        for i, per in enumerate(periods):
            r = df[(df.period == per) & (df.station == st)]
            if r.empty:
                continue
            r = r.iloc[0]
            x = i - 0.4 + width * (j + 0.5)
            ax.errorbar(x, r.depth_km, yerr=[[r.depth_km - r.depth_lo], [r.depth_hi - r.depth_km]],
                        fmt="o", color=col, ms=6, capsize=3, label=st if i == len(periods) - 1 or
                        st not in df[df.period == periods[-1]].station.values else None)
    ax.axhline(depth_ref, color=MUTED, ls="--", lw=1)
    ax.text(-0.55, depth_ref, f"depth from the 2016–18 inversion: {depth_ref:.1f} km", va="bottom", ha="left",
            fontsize=8, color=MUTED)
    ax.set_xticks(range(len(periods)))
    ax.set_xticklabels(periods)
    ax.set_xlim(-0.6, len(periods) - 0.4)
    ax.invert_yaxis()
    ax.set_ylabel("Effective source depth (km)")
    ax.set_title("Effective Mogi depth from rim radial displacement ÷ published central uplift (95% MC)", loc="left")
    handles, labels = ax.get_legend_handles_labels()
    uniq = dict(zip(labels, handles))
    ax.legend(uniq.values(), uniq.keys(), ncol=len(uniq), loc="upper left")
    ax.set_ylim(depth_ref + 0.35, 1.0)
    ax.grid(alpha=0.25, lw=0.5, axis="y")
    return _save(fig, path)


def _confidence_ellipse(ax, xy_samples, color, n_std=2.0):
    if xy_samples is None or len(xy_samples) < 10:
        return
    cov = np.cov(xy_samples.T)
    mu = xy_samples.mean(axis=0)
    vals, vecs = np.linalg.eigh(cov)
    th = np.linspace(0, 2 * np.pi, 100)
    circ = np.column_stack([np.cos(th), np.sin(th)]) * (n_std * np.sqrt(np.maximum(vals, 0)))
    pts = circ @ vecs.T + mu
    ax.plot(pts[:, 0], pts[:, 1], color=color, lw=1.2)


def inversion_panels(results: list[dict], coast: list[np.ndarray], path: Path):
    """Map (obs vs model horizontal velocity) + radial profile for each epoch."""
    n = len(results)
    fig, axes = plt.subplots(2, n, figsize=(5.2 * n, 9.4), gridspec_kw={"height_ratios": [1.25, 1]})
    axes = np.atleast_2d(axes).reshape(2, n)
    for k, R in enumerate(results):
        ax = axes[0, k]
        for line in coast:
            ax.plot(line[:, 0], line[:, 1], color="#8c959f", lw=0.8)
        res = R["result"]
        vmax = np.nanmax(np.hypot(res.obs[:, 0], res.obs[:, 1]))
        scale = 6.0 / max(vmax, 1e-6)          # km of arrow per mm/yr
        for i, st in enumerate(R["stations"]):
            x, y = res.x_km[i], res.y_km[i]
            ax.plot(x, y, "^", color=INK, ms=6, zorder=5)
            ax.annotate(st, (x, y), xytext=(4, -10) if st != "POIS" else (-28, -10), textcoords="offset points",
                        fontsize=8, color=INK)
            if np.all(np.isfinite(res.obs[i, :2])):
                ax.arrow(x, y, res.obs[i, 0] * scale, res.obs[i, 1] * scale, color=OBS, width=0.06,
                         head_width=0.45, length_includes_head=True, zorder=4)
            ax.arrow(x, y, res.pred[i, 0] * scale, res.pred[i, 1] * scale, color=MODEL, width=0.04,
                     head_width=0.35, length_includes_head=True, zorder=6, alpha=0.9)
        if res.samples is not None and not res.fixed_xy:
            ax.plot(res.samples[:, 0], res.samples[:, 1], ".", ms=1.5, color=ACCENT, alpha=0.25)
            _confidence_ellipse(ax, res.samples[:, :2], ACCENT)
        ax.plot(res.params[0], res.params[1], "*", color=ACCENT, ms=14, mec="white", zorder=7)
        ax.plot(0, 0, "o", ms=5, mfc="white", mec=INK, zorder=7)
        ax.annotate("Rione Terra", (0, 0), xytext=(5, 5), textcoords="offset points", fontsize=7.5, color=MUTED)
        # arrow key
        key = 10 ** np.floor(np.log10(vmax)) if vmax > 0 else 1
        ax.arrow(-13.5, -11.5, key * scale, 0, color=OBS, width=0.06, head_width=0.45, length_includes_head=True)
        ax.text(-13.5, -10.6, f"{key:g} mm/yr", fontsize=7.5, color=INK)
        ax.set_xlim(-15, 18)
        ax.set_ylim(-13, 13)
        ax.set_aspect("equal")
        ax.set_xlabel("East of Rione Terra (km)")
        ax.set_ylabel("North (km)")
        p, s = res.params, res.sigmas
        ax.set_title(f"{R['name']}: horizontal velocity (black GNSS, red model)", loc="left")
        depth_txt = (f"depth {p[2]:.1f} km (fixed)" if res.fixed_depth else f"depth {p[2]:.1f} ± {s[2]:.1f} km")
        ax.text(0.98, 0.03,
                f"{depth_txt}\nΔV {p[3]:.2f} ± {s[3]:.2f} ×10⁶ m³/yr\n"
                f"peak uplift {res.peak_uplift_mm():.0f} mm/yr\n"
                f"χ²/dof {res.reduced_chi2:.1f}  ({len(R['stations'])} stations)",
                transform=ax.transAxes, va="bottom", ha="right", fontsize=8,
                bbox=dict(fc="white", ec="#d0d7de", boxstyle="round,pad=0.3"))
        ax.grid(alpha=0.2, lw=0.5)

        # radial profile
        ax = axes[1, k]
        dx, dy = res.x_km - p[0], res.y_km - p[1]
        r = np.hypot(dx, dy)
        # remove the estimated regional translation before projecting onto the radial direction
        ve, vn = res.obs[:, 0] - p[4], res.obs[:, 1] - p[5]
        ur_obs = (ve * dx + vn * dy) / np.where(r > 0, r, 1)
        ur_sig = np.sqrt((res.sig[:, 0] * dx) ** 2 + (res.sig[:, 1] * dy) ** 2) / np.where(r > 0, r, 1)
        rr = np.linspace(0, max(16, r.max() + 2), 300)
        from .mogi import forward_mm
        prof = forward_mm(p[:4], p[0] + rr, np.full_like(rr, p[1]))
        ax.plot(rr, prof[:, 2], color=MODEL, lw=1.6, label="Mogi vertical")
        ax.plot(rr, prof[:, 0], color=MODEL, lw=1.2, ls="--", label="Mogi radial")
        ax.errorbar(r, res.obs[:, 2], yerr=2 * res.sig[:, 2], fmt="o", color=INK, ms=5, capsize=2, label="GNSS vertical")
        ax.errorbar(r, ur_obs, yerr=2 * ur_sig, fmt="s", mfc="white", color=INK, ms=5, capsize=2, label="GNSS radial")
        for i, st in enumerate(R["stations"]):
            ax.annotate(st, (r[i], res.obs[i, 2]), xytext=(4, 4), textcoords="offset points", fontsize=7.5)
        ax.set_yscale("symlog", linthresh=1, linscale=0.4)
        ax.axhline(0, color=MUTED, lw=0.6)
        ax.set_xlabel("Distance from best-fit source (km)")
        ax.set_ylabel("Velocity (mm/yr, symlog)")
        ax.set_title(f"{R['name']}: velocity vs distance (±2σ)", loc="left")
        ax.legend(fontsize=7.5)
        ax.grid(alpha=0.25, lw=0.5)
    fig.tight_layout()
    return _save(fig, path)


def tradeoff(results: list[dict], path: Path):
    """Chi-square landscape in depth / volume-rate space: shows the classic trade-off."""
    n = len(results)
    fig, axes = plt.subplots(1, n, figsize=(5.2 * n, 4.2))
    axes = np.atleast_1d(axes)
    for ax, R in zip(axes, results):
        g, d, v = R["grid"], R["grid_depths"], R["grid_dv"]
        res = R["result"]
        dchi = g - g.min()
        cs = ax.contourf(v, d, np.log10(dchi + 1), levels=20, cmap="Greys_r")
        ax.contour(v, d, dchi, levels=[2.30, 6.18], colors=[ACCENT, ACCENT], linewidths=[1.4, 0.8],
                   linestyles=["-", "--"])
        if res.samples is not None:
            ax.plot(res.samples[:, 3], res.samples[:, 2], ".", ms=1.5, color=MODEL, alpha=0.3)
        ax.plot(res.params[3], res.params[2], "*", color=MODEL, ms=12, mec="white")
        ax.invert_yaxis()
        ax.set_xlabel("Volume change rate ΔV (10⁶ m³/yr)")
        ax.set_ylabel("Source depth (km)")
        ax.set_title(f"{R['name']}: misfit landscape (Δχ² 1σ/2σ)", loc="left")
        fig.colorbar(cs, ax=ax, label="log₁₀(Δχ² + 1)", shrink=0.85)
    fig.tight_layout()
    return _save(fig, path)
