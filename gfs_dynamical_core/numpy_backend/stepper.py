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


def init_diffusion_operators(
    dyn_config: DynamicsConfig,
    trans_config: TransformConfig,
    dt: float,
    number_of_damped_levels: int = 0,
    damping_timescale: float = 2.0 * 86400,
) -> dict:
    """Numpy port of ``jax.stepper.init_diffusion_operators`` (Fortran
    ``setdampspec``). Returns disspec, diff_prof, dmp_prof as numpy arrays.

    The operators are dt-independent (dt kept for signature parity). Used to
    populate `StepperConfig.disspec/diff_prof/dmp_prof` for long-run stability.
    """
    ak = np.asarray(dyn_config.ak, dtype=np.float64)
    bk = np.asarray(dyn_config.bk, dtype=np.float64)
    rerth = float(dyn_config.radius)
    toa_pressure = float(dyn_config.toa_pressure)
    n_lev = len(ak) - 1
    L = trans_config.L
    ntrunc = trans_config.truncation

    pdryini = 1.0e5  # reference surface pressure for sigma levels
    si = np.empty(n_lev + 1)
    for k in range(n_lev + 1):
        si[k] = (ak[k] - toa_pressure) / (pdryini - toa_pressure) + bk[k]
    sl = 0.5 * (si[:-1] + si[1:])

    ndiss = 8
    hdif_fac = 1.0
    hdif_fac2 = 1.0

    if ntrunc > 170:
        efold = 3600.0 / (hdif_fac2 * (ntrunc / 170.0) ** 4 * 1.1)
    elif ntrunc == 126 or ntrunc == 170:
        efold = 1.0 / (hdif_fac2 * 12.0e15 / rerth**4 * (80.0 * 81.0) ** 2)
    else:
        efold = 1.0 / (hdif_fac2 * 3.0e15 / rerth**4 * (80.0 * 81.0) ** 2)
    efold = 2.0 * efold

    if ntrunc > 170:
        fshk = 2.2 * hdif_fac
    elif ntrunc == 126:
        fshk = 1.5 * hdif_fac
    else:
        fshk = 1.0 * hdif_fac

    diff_prof = sl ** np.log(1.0 / fshk)

    slrd0 = si[n_lev - number_of_damped_levels] if number_of_damped_levels > 0 else 0.0
    dmp_prof1 = 1.0 / damping_timescale
    dmp_prof = np.zeros(n_lev)
    for k in range(n_lev):
        if slrd0 > 0 and sl[k] < slrd0:
            dmp_prof[k] = dmp_prof1 * np.log(slrd0 / sl[k])

    l_arr = np.arange(L, dtype=np.float64)
    m_arr = np.arange(-L + 1, L, dtype=np.float64)
    l_grid, m_grid = np.meshgrid(l_arr, m_arr, indexing="ij")
    lap_2d = -(l_grid * (l_grid + 1.0))
    min_lap = -(ntrunc * (ntrunc + 1.0))
    with np.errstate(divide="ignore", invalid="ignore"):
        ratio = np.where(min_lap != 0, lap_2d / min_lap, 0.0)
    disspec_2d = -(1.0 / efold) * np.abs(ratio) ** (ndiss / 2)
    disspec_2d[0, :] = 0.0
    mask = (l_grid <= ntrunc) & (np.abs(m_grid) <= l_grid)
    disspec_2d = np.where(mask, disspec_2d, 0.0)

    return dict(disspec=disspec_2d, diff_prof=diff_prof, dmp_prof=dmp_prof)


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
