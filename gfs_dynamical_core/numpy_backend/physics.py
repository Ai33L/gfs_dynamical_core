"""Held-Suarez (1994) forcing + time-split physics application — pure numpy.

`held_suarez_tendency` is the analytic Newtonian-relaxation + Rayleigh-friction
forcing (identical to ``climt.HeldSuarez`` and the JAX reference in
``examples/ml_physics_emulator_jax.py``). `apply_physics` projects grid-space
(du, dv, dT) tendencies onto vorticity/divergence/temperature spectral
coefficients and applies them time-split after the dynamics step.

Everything here is numpy-only (no climt, no jax) — this is the climt-free
Held-Suarez demo path (decision D8).
"""

import numpy as np

from .states import SpectralState
from .transforms import enforce_triangular_truncation, s2_forward_np

# Standard Held-Suarez (1994) constants.
_DAY = 86400.0
_K_A = 1.0 / (40.0 * _DAY)
_K_S = 1.0 / (4.0 * _DAY)
_K_F = 1.0 / (1.0 * _DAY)
_SIGMA_B = 0.7
_DELTA_TY = 60.0  # K, equator-to-pole equilibrium gradient
_DELTA_THZ = 10.0  # K, static stability parameter
P0 = 1.0e5  # reference pressure (Pa)


def held_suarez_tendency(grid, press, sin2_lat, cos2_lat, kappa, p0=P0):
    """Analytic Held-Suarez forcing -> (du/dt, dv/dt, dT/dt) in grid space.

    Args:
        grid: GridState (uses .u, .v, .temperature).
        press: PressureDiagnostics (uses .prs, .ps).
        sin2_lat, cos2_lat: sin^2(lat), cos^2(lat), broadcastable to
            (lev, lat, lon) — e.g. shape (1, lat, 1).
        kappa: R/cp.
    """
    sigma = press.prs / press.ps[None, :, :]  # (lev, lat, lon)
    p_over_p0 = press.prs / p0

    t_eq = 315.0 - _DELTA_TY * sin2_lat - _DELTA_THZ * np.log(p_over_p0) * cos2_lat
    t_eq = np.maximum(200.0, t_eq * p_over_p0**kappa)

    fac = np.clip((sigma - _SIGMA_B) / (1.0 - _SIGMA_B), 0.0, None)
    k_t = _K_A + (_K_S - _K_A) * fac * cos2_lat**2
    k_v = _K_F * fac

    dt_dt = -k_t * (grid.temperature - t_eq)
    du_dt = -k_v * grid.u
    dv_dt = -k_v * grid.v
    return du_dt, dv_dt, dt_dt


def apply_physics(spec, du, dv, dtemp, dt_step, trans_config):
    """spec -> spec + dt_step * physics, projecting grid (du, dv, dT) onto
    vorticity/divergence/temperature spectral coefficients.

    Numpy port of ``GFSDynamicsJAX._apply_physics_tendencies`` /
    ``examples.ml_physics_emulator_jax.apply_physics``. lnps and tracers are
    untouched (Held-Suarez forces winds + temperature only).
    """
    L = trans_config.L
    T = trans_config.truncation
    radius = trans_config.radius
    kf0 = trans_config.kernels.forward(0)
    kf1 = trans_config.kernels.forward(1)
    kfm1 = trans_config.kernels.forward(-1)

    l_arr = np.arange(L)
    lf = np.sqrt(l_arr * (l_arr + 1))[:, None]

    F1 = s2_forward_np(-dv + 1j * du, kf1, spin=1)
    Fm1 = s2_forward_np(dv + 1j * du, kfm1, spin=-1)
    rp = lf * F1 / radius
    rm = lf * Fm1 / radius
    vort_t = (rp - rm) / 2j
    div_t = (rp + rm) / 2
    temp_t = s2_forward_np(dtemp, kf0)

    vort_t = enforce_triangular_truncation(vort_t, L, T)
    div_t = enforce_triangular_truncation(div_t, L, T)
    temp_t = enforce_triangular_truncation(temp_t, L, T)

    return SpectralState(
        vorticity=spec.vorticity + dt_step * vort_t,
        divergence=spec.divergence + dt_step * div_t,
        temperature=spec.temperature + dt_step * temp_t,
        log_surface_pressure=spec.log_surface_pressure,
        tracers=spec.tracers,
    )
