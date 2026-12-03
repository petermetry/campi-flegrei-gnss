import numpy as np
import pytest

from cfgnss import mogi


def test_peak_uplift_matches_closed_form():
    d, dV = 3000.0, 1e6
    _, _, uz = mogi.mogi(0.0, 0.0, 0.0, 0.0, d, dV)
    assert uz == pytest.approx(0.75 * dV / (np.pi * d**2))
    assert mogi.peak_uplift(d, dV) == pytest.approx(uz)


def test_radial_symmetry_and_ratio():
    d, dV, r = 2500.0, 3e6, 4000.0
    th = np.linspace(0, 2 * np.pi, 8, endpoint=False)
    ue, un, uz = mogi.mogi(r * np.cos(th), r * np.sin(th), 0, 0, d, dV)
    ur = np.hypot(ue, un)
    assert np.allclose(uz, uz[0]) and np.allclose(ur, ur[0])
    # u_r / u_z = r / d for a point source
    assert ur[0] / uz[0] == pytest.approx(r / d)
    # horizontal displacement points away from the source on inflation
    assert np.allclose(np.arctan2(un, ue) % (2 * np.pi), th)


def test_inversion_recovers_synthetic_source():
    rng = np.random.default_rng(1)
    x = rng.uniform(-12, 12, 12)
    y = rng.uniform(-12, 12, 12)
    true = np.array([0.8, -0.5, 3.1, 2.5, -1.0, 2.0])
    obs = mogi.forward_mm(true, x, y)
    sig = np.full_like(obs, 0.5)
    res = mogi.invert(x, y, obs + rng.normal(0, 0.1, obs.shape), sig, p0=(0, 0, 2, 1, 0, 0))
    assert np.allclose(res.params, true, atol=0.15)
    assert res.reduced_chi2 < 2


def test_fixed_geometry_estimates_only_volume():
    x = np.array([8.0, -9.0, 2.0, -3.0])
    y = np.array([5.0, 3.0, -9.0, -6.0])
    true = np.array([0.5, 0.0, 3.0, 4.0, 0.0, 0.0])
    obs = mogi.forward_mm(true, x, y)
    res = mogi.invert(x, y, obs, np.ones_like(obs), p0=(0, 0, 3.0, 1.0), fix_xy=(0.5, 0.0), fix_depth=3.0,
                      translation=False)
    assert res.params[2] == 3.0 and res.params[0] == 0.5
    assert res.params[3] == pytest.approx(4.0, rel=1e-4)
