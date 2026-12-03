import numpy as np
import pytest

from cfgnss.timeseries import detect_offsets, fit_trajectory


def synthetic(seed=0):
    rng = np.random.default_rng(seed)
    t = np.arange(2010.0, 2020.0, 1 / 365.25)
    # rate changes from 2 mm/yr to 12 mm/yr at 2015 (smoothly), annual term, 20 mm offset in 2017.3
    v = np.where(t < 2015, 0.002, 0.012)
    pos = np.cumsum(v) / 365.25
    y = pos + 0.002 * np.sin(2 * np.pi * t) + np.where(t >= 2017.3, 0.020, 0.0)
    return t, y + rng.normal(0, 0.003, t.size), np.full(t.size, 0.003), v


def test_offset_and_velocity_recovered():
    t, y, s, v = synthetic()
    f = fit_trajectory(t, y, s, step_times=[2017.3], knot_spacing=0.5)
    (_, off, err), = f.step_offsets()
    assert off == pytest.approx(0.020, abs=3 * err + 1e-3)
    vel, _ = f.velocity(np.array([2012.0, 2018.5]))
    assert vel[0] == pytest.approx(0.002, abs=0.0015)
    assert vel[1] == pytest.approx(0.012, abs=0.0015)
    m, _ = f.mean_velocity(2016.0, 2019.0)
    assert m == pytest.approx(0.012, abs=0.001)


def test_outliers_are_rejected():
    t, y, s, _ = synthetic(1)
    y = y.copy()
    y[::200] += 0.2
    f = fit_trajectory(t, y, s, step_times=[2017.3])
    assert (~f.keep[::200]).all()


def test_detect_offsets_finds_unlisted_jump():
    t, y, s, _ = synthetic(2)
    f = fit_trajectory(t, y, s, step_times=[])          # offset not supplied
    found = detect_offsets(t, y - f.predict(t), threshold=0.010)
    assert any(abs(x - 2017.3) < 0.05 for x in found)
