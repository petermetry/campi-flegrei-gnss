"""Trajectory model for GNSS position time series.

Campi Flegrei uplift is not linear: rates changed by more than an order of
magnitude between 2005 and 2026. A constant-velocity trajectory model would
be wrong, so the secular part is a *penalised cubic B-spline* (P-spline,
Eilers & Marx 1996). The full model for one component is

    y(t) = S(t) + a1 sin(2 pi t) + b1 cos(2 pi t) + a2 sin(4 pi t) + b2 cos(4 pi t)
           + sum_k  o_k H(t - t_k) + noise

* S(t)  cubic B-spline with uniformly spaced knots (default 0.25 yr) whose
        coefficients are tied by a second-difference roughness penalty,
* the sin/cos terms absorb annual + semi-annual loading signals,
* o_k   offsets at equipment changes (Heaviside steps).

The velocity is the analytical derivative S'(t), so uplift-rate changes are
estimated without arbitrary moving windows. Outliers are removed iteratively
with a robust (MAD-based) threshold.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy.interpolate import BSpline

DEGREE = 3


def _knots(t0: float, t1: float, spacing: float) -> np.ndarray:
    n_int = max(int(np.ceil((t1 - t0) / spacing)), 1)
    inner = np.linspace(t0, t1, n_int + 1)
    return np.concatenate([[t0] * DEGREE, inner, [t1] * DEGREE])


def _basis(knots: np.ndarray, t: np.ndarray, deriv: int = 0) -> np.ndarray:
    n = len(knots) - DEGREE - 1
    spl = BSpline(knots, np.eye(n), DEGREE, extrapolate=False)
    if deriv:
        spl = spl.derivative(deriv)
    B = spl(np.asarray(t, dtype=float))
    return np.nan_to_num(B)


@dataclass
class TrajectoryFit:
    knots: np.ndarray
    step_times: list[float]
    coef: np.ndarray
    cov: np.ndarray
    keep: np.ndarray                 # boolean mask of observations used
    wrms: float                      # weighted RMS of residuals (data units)
    variance_factor: float           # a-posteriori variance of unit weight
    t_range: tuple[float, float]
    info: dict = field(default_factory=dict)

    # ---- column layout -------------------------------------------------
    @property
    def n_spline(self) -> int:
        return len(self.knots) - DEGREE - 1

    @property
    def sl_spline(self) -> slice:
        return slice(0, self.n_spline)

    @property
    def sl_seasonal(self) -> slice:
        return slice(self.n_spline, self.n_spline + 4)

    @property
    def sl_steps(self) -> slice:
        return slice(self.n_spline + 4, self.n_spline + 4 + len(self.step_times))

    # ---- evaluation ----------------------------------------------------
    def design(self, t: np.ndarray, deriv: int = 0) -> np.ndarray:
        return design_matrix(t, self.knots, self.step_times, deriv=deriv)

    def predict(self, t, parts=("spline", "seasonal", "steps")) -> np.ndarray:
        A = self.design(np.atleast_1d(t))
        mask = np.zeros(A.shape[1], bool)
        for p in parts:
            mask[getattr(self, f"sl_{p}")] = True
        return A[:, mask] @ self.coef[mask]

    def correct(self, t, y, remove=("seasonal", "steps")) -> np.ndarray:
        """Return observations with the chosen model parts removed."""
        return np.asarray(y) - self.predict(t, parts=remove)

    def velocity(self, t) -> tuple[np.ndarray, np.ndarray]:
        """Secular velocity S'(t) and its formal 1-sigma (units per year)."""
        t = np.atleast_1d(np.asarray(t, float))
        D = _basis(self.knots, t, deriv=1)
        s = self.sl_spline
        v = D @ self.coef[s]
        C = self.cov[s, s]
        sig = np.sqrt(np.einsum("ij,jk,ik->i", D, C, D))
        inside = (t >= self.t_range[0]) & (t <= self.t_range[1])
        v[~inside] = np.nan
        sig[~inside] = np.nan
        return v, sig

    def mean_velocity(self, t1: float, t2: float) -> tuple[float, float]:
        """Average secular velocity between t1 and t2: (S(t2)-S(t1))/(t2-t1)."""
        if t1 < self.t_range[0] or t2 > self.t_range[1]:
            return np.nan, np.nan
        B = _basis(self.knots, np.array([t1, t2]))
        g = (B[1] - B[0]) / (t2 - t1)
        s = self.sl_spline
        v = float(g @ self.coef[s])
        sig = float(np.sqrt(g @ self.cov[s, s] @ g))
        return v, sig

    def step_offsets(self) -> list[tuple[float, float, float]]:
        s = self.sl_steps
        sig = np.sqrt(np.diag(self.cov[s, s]))
        return [(t, float(o), float(e)) for t, o, e in zip(self.step_times, self.coef[s], sig)]


def design_matrix(t, knots, step_times, deriv: int = 0) -> np.ndarray:
    t = np.asarray(t, float)
    B = _basis(knots, t, deriv=deriv)
    w = 2 * np.pi
    if deriv == 0:
        seas = np.column_stack([np.sin(w * t), np.cos(w * t), np.sin(2 * w * t), np.cos(2 * w * t)])
        steps = np.column_stack([(t >= tk).astype(float) for tk in step_times]) if step_times else np.empty((len(t), 0))
    else:
        seas = np.zeros((len(t), 4))
        steps = np.zeros((len(t), len(step_times)))
    return np.hstack([B, seas, steps])


def detect_offsets(t, resid, threshold: float, window_days: float = 45.0, min_obs: int = 20,
                   separation_days: float = 90.0) -> list[float]:
    """Find abrupt jumps in a residual series.

    For every epoch the median of the residuals in the ``window_days`` before
    and after is compared; peaks of |after - before| above ``threshold`` that
    are at least ``separation_days`` apart are returned. Real deformation at
    the caldera rim changes by at most a few mm per month, so a jump of many mm
    from one day to the next is an instrumental or metadata offset.
    """
    t = np.asarray(t, float)
    r = np.asarray(resid, float)
    w = window_days / 365.25
    stat = np.zeros(len(t))
    lo = np.searchsorted(t, t - w)
    hi = np.searchsorted(t, t + w)
    for i in range(len(t)):
        before = r[lo[i]:i]
        after = r[i:hi[i]]
        if len(before) >= min_obs and len(after) >= min_obs:
            stat[i] = np.median(after) - np.median(before)
    found: list[float] = []
    order = np.argsort(-np.abs(stat))
    for i in order:
        if abs(stat[i]) < threshold:
            break
        if all(abs(t[i] - f) > separation_days / 365.25 for f in found):
            found.append(float(t[i]))
    return sorted(found)


def fit_trajectory(
    t,
    y,
    sigma,
    step_times=(),
    knot_spacing: float = 0.25,
    smoothing: float = 1.0,
    clip: float = 4.0,
    n_iter: int = 5,
    min_obs_per_side: int = 30,
) -> TrajectoryFit:
    """Robust weighted P-spline trajectory fit.

    Parameters
    ----------
    t, y, sigma : arrays (decimal years, metres, metres)
    step_times  : candidate offset epochs (decimal years)
    knot_spacing: spline knot spacing in years
    smoothing   : roughness-penalty weight, in units of the median data weight
    clip        : outlier threshold in robust standard deviations
    """
    t = np.asarray(t, float)
    y = np.asarray(y, float)
    sigma = np.asarray(sigma, float)
    ok = np.isfinite(t) & np.isfinite(y) & np.isfinite(sigma) & (sigma > 0)
    t, y, sigma = t[ok], y[ok], sigma[ok]

    # Only estimate offsets that have enough data on both sides.
    steps = sorted({float(s) for s in step_times
                    if (t < s).sum() >= min_obs_per_side and (t >= s).sum() >= min_obs_per_side})

    knots = _knots(t.min(), t.max(), knot_spacing)
    A = design_matrix(t, knots, steps)
    n_spl = len(knots) - DEGREE - 1
    w = 1.0 / sigma**2

    # Second-difference penalty on spline coefficients only.
    D2 = np.diff(np.eye(n_spl), n=2, axis=0)
    P = np.zeros((A.shape[1], A.shape[1]))
    P[:n_spl, :n_spl] = D2.T @ D2
    lam = smoothing * np.median(w) * len(t) / n_spl

    keep = np.ones(len(t), bool)
    for _ in range(n_iter):
        Aw = A[keep] * w[keep, None]
        N = A[keep].T @ Aw + lam * P
        coef = np.linalg.solve(N, Aw.T @ y[keep])
        r = y - A @ coef
        z = r / sigma
        scale = 1.4826 * np.median(np.abs(z[keep] - np.median(z[keep])))
        new_keep = np.abs(z - np.median(z[keep])) < clip * scale
        if np.array_equal(new_keep, keep):
            break
        keep = new_keep

    r = (y - A @ coef)[keep]
    dof = max(keep.sum() - A.shape[1], 1)
    vf = float(np.sum(w[keep] * r**2) / dof)
    Ninv = np.linalg.inv(N)
    cov = vf * Ninv @ (A[keep].T @ (A[keep] * w[keep, None])) @ Ninv
    wrms = float(np.sqrt(np.sum(w[keep] * r**2) / np.sum(w[keep])))

    full_keep = np.zeros(ok.shape, bool)
    full_keep[np.flatnonzero(ok)[keep]] = True
    return TrajectoryFit(knots, steps, coef, cov, full_keep, wrms, vf, (float(t.min()), float(t.max())),
                         info={"n_obs": int(keep.sum()), "n_outliers": int((~keep).sum()), "lambda": lam})
