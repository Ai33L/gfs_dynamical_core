"""Numpy port of the dycore time stepper — explicit 3-stage RK only.

Per the browser plan (decision D6), the numpy/browser backend uses *explicit*
stepping and omits the semi-implicit machinery entirely (no linear solve, no
amhyb/bmhyb matrices) — so there is no `np.linalg` in this path. This mirrors
the `explicit=True` branch of `gfs_dynamical_core.jax.stepper.advance`; optional
forward-implicit horizontal diffusion (a per-mode diagonal scaling) is kept,
since it is a plain division and is needed for long-run stability (R5).
"""

from dataclasses import dataclass

import numpy as np

from .dynamics import DynamicsConfig, get_spectral_tendencies
from .states import SpectralState
from .transforms import TransformConfig


@dataclass
class StepperConfig:
    """Explicit 3-stage Runge-Kutta config (numpy)."""

    a21: float = 1.0
    a31: float = 0.25
    a32: float = 0.25
    b1: float = 1.0 / 6.0
    b2: float = 1.0 / 6.0
    b3: float = 2.0 / 3.0
    explicit: bool = True

    # Optional forward-implicit horizontal diffusion (per-mode diagonal scaling).
    disspec: np.ndarray = None  # (L, 2L-1)
    diff_prof: np.ndarray = None  # (n_lev,)
    dmp_prof: np.ndarray = None  # (n_lev,)

    dt: float = 1200.0


def advance(
    state: SpectralState,
    phis_grads,
    dyn_config: DynamicsConfig,
    trans_config: TransformConfig,
    stepper_config: StepperConfig,
    latitudes,
) -> SpectralState:
    """Advance the spectral state one timestep with the explicit 3-stage RK."""
    if not stepper_config.explicit:
        raise NotImplementedError(
            "numpy backend supports explicit stepping only (decision D6)."
        )
    dt = stepper_config.dt
    sc = stepper_config

    def tends(s):
        return get_spectral_tendencies(
            s, phis_grads, dyn_config, trans_config, latitudes
        )

    # --- Stage 1 ---
    t0 = tends(state)
    state1 = SpectralState(
        vorticity=state.vorticity + sc.a21 * dt * t0.d_vorticity_d_t,
        divergence=state.divergence + sc.a21 * dt * t0.d_divergence_d_t,
        temperature=state.temperature + sc.a21 * dt * t0.d_temperature_d_t,
        log_surface_pressure=state.log_surface_pressure
        + sc.a21 * dt * t0.d_log_surface_pressure_d_t,
        tracers=state.tracers + sc.a21 * dt * t0.d_tracers_d_t,
    )

    # --- Stage 2 ---
    t1 = tends(state1)
    state2 = SpectralState(
        vorticity=state.vorticity
        + dt * (sc.a31 * t0.d_vorticity_d_t + sc.a32 * t1.d_vorticity_d_t),
        divergence=state.divergence
        + dt * (sc.a31 * t0.d_divergence_d_t + sc.a32 * t1.d_divergence_d_t),
        temperature=state.temperature
        + dt * (sc.a31 * t0.d_temperature_d_t + sc.a32 * t1.d_temperature_d_t),
        log_surface_pressure=state.log_surface_pressure
        + dt
        * (
            sc.a31 * t0.d_log_surface_pressure_d_t
            + sc.a32 * t1.d_log_surface_pressure_d_t
        ),
        tracers=state.tracers
        + dt * (sc.a31 * t0.d_tracers_d_t + sc.a32 * t1.d_tracers_d_t),
    )

    # --- Stage 3 ---
    t2 = tends(state2)

    def comb(x0, x1, x2):
        return dt * (sc.b1 * x0 + sc.b2 * x1 + sc.b3 * x2)

    vort3 = state.vorticity + comb(
        t0.d_vorticity_d_t, t1.d_vorticity_d_t, t2.d_vorticity_d_t
    )
    div3 = state.divergence + comb(
        t0.d_divergence_d_t, t1.d_divergence_d_t, t2.d_divergence_d_t
    )
    temp3 = state.temperature + comb(
        t0.d_temperature_d_t, t1.d_temperature_d_t, t2.d_temperature_d_t
    )
    lnps3 = state.log_surface_pressure + comb(
        t0.d_log_surface_pressure_d_t,
        t1.d_log_surface_pressure_d_t,
        t2.d_log_surface_pressure_d_t,
    )
    tracers3 = state.tracers + comb(
        t0.d_tracers_d_t, t1.d_tracers_d_t, t2.d_tracers_d_t
    )

    # Forward-implicit horizontal diffusion (per-mode diagonal scaling).
    if sc.disspec is not None and sc.diff_prof is not None:
        disspec = sc.disspec[None, :, :]
        diff_prof = sc.diff_prof[:, None, None]
        dmp_prof = (
            sc.dmp_prof[:, None, None]
            if sc.dmp_prof is not None
            else np.zeros_like(diff_prof)
        )
        denom_vort_div = 1.0 - (disspec * diff_prof - dmp_prof) * dt
        denom_temp_tracers = 1.0 - (disspec * diff_prof) * dt
        vort3 = vort3 / denom_vort_div
        div3 = div3 / denom_vort_div
        temp3 = temp3 / denom_temp_tracers
        tracers3 = tracers3 / denom_temp_tracers[None, :, :, :]

    return SpectralState(
        vorticity=vort3,
        divergence=div3,
        temperature=temp3,
        log_surface_pressure=lnps3,
        tracers=tracers3,
    )
