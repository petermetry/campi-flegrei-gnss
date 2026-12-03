"""Mogi point pressure source in an elastic half-space, and its inversion.

Mogi (1958) / McTigue (1987) small-source limit. For a source at depth d
with volume change dV, the surface displacement at horizontal distance r is

    u_z = (1 - nu) / pi * dV * d / R^3
    u_r = (1 - nu) / pi * dV * r / R^3,      R = sqrt(r^2 + d^2)

with Poisson's ratio nu (0.25 for a Poisson solid). Displacements are in
metres when dV is in m^3 and lengths in metres. Applying the same formulas
to *rates* (dV per year) gives velocities.

Assumptions worth stating in an interview: homogeneous, isotropic, linear
elastic half-space; flat surface (station heights here are < 0.3 km versus
a source depth of a few km); source radius << depth; no viscous or
poro-elastic effects. Campi Flegrei is better described by a sill-like or
more complex source, so the Mogi depth should be read as an *effective* depth.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.optimize import least_squares

NU = 0.25


def mogi(x, y, x0, y0, depth, dV, nu: float = NU):
    """Surface displacement (ue, un, uz) of a Mogi source.

    x, y, x0, y0, depth in metres; dV in m^3. Returns metres.
    """
    dx = np.asarray(x, float) - x0
    dy = np.asarray(y, float) - y0
    r = np.hypot(dx, dy)
    R3 = (r**2 + depth**2) ** 1.5
    c = (1.0 - nu) * dV / np.pi
    uz = c * depth / R3
    ur = c * r / R3
    with np.errstate(invalid="ignore", divide="ignore"):
        ue = np.where(r > 0, ur * dx / r, 0.0)
        un = np.where(r > 0, ur * dy / r, 0.0)
    return ue, un, uz


def peak_uplift(depth, dV, nu: float = NU):
    """Vertical displacement directly above the source (r = 0)."""
    return (1.0 - nu) * dV / (np.pi * depth**2)


# Parameter vector p = [x0_km, y0_km, depth_km, dV_Mm3, te_mm, tn_mm]
#   dV in 1e6 m^3 per unit time; (te, tn) is a uniform horizontal translation
#   that absorbs regional (non-volcanic) motion left in the plate-fixed frame,
#   e.g. the few mm/yr of Apennine/Tyrrhenian motion relative to stable Eurasia.
PARAM_NAMES = ("x0_km", "y0_km", "depth_km", "dV_Mm3", "te_mm", "tn_mm")


def _forward(p, x_km, y_km, nu=NU):
    ue, un, uz = mogi(x_km * 1e3, y_km * 1e3, p[0] * 1e3, p[1] * 1e3, p[2] * 1e3, p[3] * 1e6, nu)
    out = np.column_stack([ue, un, uz]) * 1e3      # millimetres (per unit time)
    if len(p) > 4:
        out[:, 0] += p[4]
        out[:, 1] += p[5]
    return out


@dataclass
class MogiResult:
    params: np.ndarray          # best fit, see PARAM_NAMES
    cov: np.ndarray             # linearised covariance (scaled by reduced chi^2 if > 1)
    chi2: float
    dof: int
    obs: np.ndarray             # (n, 3) mm
    sig: np.ndarray             # (n, 3) mm
    pred: np.ndarray            # (n, 3) mm
    x_km: np.ndarray
    y_km: np.ndarray
    fixed_xy: bool
    fixed_depth: bool = False
    translation: bool = True
    samples: np.ndarray | None = None    # Monte Carlo parameter samples

    @property
    def reduced_chi2(self) -> float:
        return self.chi2 / max(self.dof, 1)

    @property
    def sigmas(self) -> np.ndarray:
        if self.samples is not None and len(self.samples) > 10:
            return np.std(self.samples, axis=0, ddof=1)
        return np.sqrt(np.diag(self.cov))

    def peak_uplift_mm(self) -> float:
        return float(peak_uplift(self.params[2] * 1e3, self.params[3] * 1e6) * 1e3)

    def peak_uplift_interval(self, q=(2.5, 97.5)) -> tuple[float, float]:
        if self.samples is None:
            return (np.nan, np.nan)
        pu = peak_uplift(self.samples[:, 2] * 1e3, self.samples[:, 3] * 1e6) * 1e3
        lo, hi = np.percentile(pu, q)
        return float(lo), float(hi)


def invert(
    x_km,
    y_km,
    obs_mm,
    sig_mm,
    p0=(0.0, 0.0, 3.0, 1.0, 0.0, 0.0),
    fix_xy: tuple[float, float] | None = None,
    fix_depth: float | None = None,
    translation: bool = True,
    depth_bounds=(0.5, 15.0),
    nu: float = NU,
) -> MogiResult:
    """Weighted non-linear least squares for a Mogi source.

    obs_mm, sig_mm : (n, 3) arrays of east, north, up displacement (or rate)
    and 1-sigma; NaNs are ignored (e.g. a station with no horizontal data).
    fix_xy         : optionally hold the horizontal source position fixed.
    fix_depth      : optionally hold the source depth fixed (km).
    translation    : also estimate a uniform horizontal translation (te, tn).
    """
    x_km, y_km = np.asarray(x_km, float), np.asarray(y_km, float)
    obs, sig = np.asarray(obs_mm, float), np.asarray(sig_mm, float)
    use = np.isfinite(obs) & np.isfinite(sig) & (sig > 0)

    free = np.array([fix_xy is None, fix_xy is None, fix_depth is None, True, translation, translation])
    p_full = np.zeros(6)
    p_full[:len(p0)] = p0
    if fix_xy is not None:
        p_full[:2] = fix_xy
    if fix_depth is not None:
        p_full[2] = fix_depth
    if not translation:
        p_full[4:] = 0.0

    lb_full = np.array([-30.0, -30.0, depth_bounds[0], -1e4, -50.0, -50.0])
    ub_full = np.array([30.0, 30.0, depth_bounds[1], 1e4, 50.0, 50.0])

    def resid(q):
        p = p_full.copy()
        p[free] = q
        return ((_forward(p, x_km, y_km, nu) - obs) / sig)[use]

    sol = least_squares(resid, p_full[free], bounds=(lb_full[free], ub_full[free]), x_scale="jac")
    p_best = p_full.copy()
    p_best[free] = sol.x
    chi2 = float(np.sum(sol.fun**2))
    dof = int(use.sum() - free.sum())
    J = sol.jac
    cov_free = np.linalg.pinv(J.T @ J)
    rc = chi2 / max(dof, 1)
    if rc > 1:
        cov_free *= rc
    cov = np.zeros((6, 6))
    cov[np.ix_(free, free)] = cov_free
    return MogiResult(p_best, cov, chi2, dof, obs, sig, _forward(p_best, x_km, y_km, nu),
                      x_km, y_km, fixed_xy=fix_xy is not None, fixed_depth=fix_depth is not None,
                      translation=translation)


def monte_carlo(res: MogiResult, n: int = 500, seed: int = 0, nu: float = NU) -> MogiResult:
    """Re-invert ``n`` noisy realisations of the data to map parameter uncertainty.

    Noise is drawn from the (already inflated) data sigmas; if the fit has
    reduced chi^2 > 1 the sigmas are scaled up accordingly so the spread is
    not over-optimistic.
    """
    rng = np.random.default_rng(seed)
    scale = np.sqrt(max(res.reduced_chi2, 1.0))
    fix = tuple(res.params[:2]) if res.fixed_xy else None
    fix_d = float(res.params[2]) if res.fixed_depth else None
    samples = []
    for _ in range(n):
        noisy = res.obs + rng.standard_normal(res.obs.shape) * res.sig * scale
        try:
            r = invert(res.x_km, res.y_km, noisy, res.sig, p0=res.params, fix_xy=fix, fix_depth=fix_d,
                       translation=res.translation, nu=nu)
            samples.append(r.params)
        except (ValueError, np.linalg.LinAlgError):
            continue
    res.samples = np.array(samples)
    return res


def misfit_grid(res: MogiResult, depths_km, dV_Mm3, nu: float = NU) -> np.ndarray:
    """Chi-square on a (depth, dV) grid; source position and translation held at best fit."""
    use = np.isfinite(res.obs) & np.isfinite(res.sig)
    out = np.empty((len(depths_km), len(dV_Mm3)))
    for i, d in enumerate(depths_km):
        for j, v in enumerate(dV_Mm3):
            p = res.params.copy()
            p[2], p[3] = d, v
            pred = _forward(p, res.x_km, res.y_km, nu)
            out[i, j] = np.sum((((pred - res.obs) / res.sig)[use]) ** 2)
    return out


def forward_mm(params, x_km, y_km, nu: float = NU) -> np.ndarray:
    return _forward(np.asarray(params, float), np.asarray(x_km, float), np.asarray(y_km, float), nu)
