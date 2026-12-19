"""A dry, isothermal atmosphere at rest must stay at rest.

The semi-implicit scheme treats the gravity-wave terms implicitly, so a
30-minute step at T40 holds a resting state. Stepped explicitly (as v0.3.1 was,
by a stray ``explicit = .true.`` default in params.f90), the fastest Lamb wave
at the truncation has omega*dt = c sqrt(n(n+1)) / a * dt ~ 4, well beyond SSP-RK3's
stability limit of sqrt(3), and the round-off grows to NaN within ~10 steps.
"""
from datetime import timedelta

import numpy as np

import climt
from gfs_dynamical_core import GFSDynamicalCore


def test_isothermal_atmosphere_at_rest_stays_at_rest():
    dycore = GFSDynamicalCore([], number_of_damped_levels=3)
    grid = climt.get_grid(nx=126, ny=64, nz=25)          # truncation 126/3 - 2 = 40
    state = climt.get_default_state([dycore], grid_state=grid)
    state["air_temperature"].values[...] = 290.0
    state["specific_humidity"].values[...] = 0.0
    state["eastward_wind"].values[...] = 0.0
    state["northward_wind"].values[...] = 0.0
    timestep = timedelta(minutes=30)
    for _ in range(24):
        diagnostics, state = dycore(state, timestep)
        state.update(diagnostics)
    u = np.asarray(state["eastward_wind"].values)
    assert np.isfinite(u).all()
    assert np.abs(u).max() < 1e-6
