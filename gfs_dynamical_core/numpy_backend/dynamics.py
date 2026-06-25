"""Numpy port of ``gfs_dynamical_core.jax.dynamics``.

Pure-numpy grid-space dynamics: pressure diagnostics, vertical velocities,
vertical advection (incl. Thuburn positive-definite tracer scheme), pressure
gradient force, energy conversion, and tendency assembly. All array ops mirror
the JAX backend verbatim; JAX's ``.at[i].set`` becomes in-place numpy writes and
the tracer ``vmap`` becomes a small Python loop over the (usually 1) tracer.
"""

from dataclasses import dataclass

import numpy as np

from .states import GridGradients, GridState, SpectralState, SpectralTendencies
from .transforms import (
    TransformConfig,
    grid_to_spectral_tendencies,
    spectral_to_grid,
)


@dataclass
class DynamicsConfig:
    """Configuration and constants for GFS dynamics (numpy)."""

    ak: np.ndarray  # (n_lev + 1,) bottom-to-top
    bk: np.ndarray  # (n_lev + 1,) bottom-to-top
    ck: np.ndarray  # (n_lev,)
    dbk: np.ndarray  # (n_lev,)
    rk: float  # R / Cp (kappa)
    toa_pressure: float
    radius: float
    omega: float
    g: float
    rd: float
    rv: float
    cp: float
    cvap: float


@dataclass
class PressureDiagnostics:
    ps: np.ndarray
    pk: np.ndarray
    dp: np.ndarray
    prs: np.ndarray
    alfa: np.ndarray
    rlnp: np.ndarray


@dataclass
class VerticalVelocities:
    omega: np.ndarray
    etadot: np.ndarray
    d_log_ps_d_t: np.ndarray


@dataclass
class GridTendencies:
    u_flux: np.ndarray
    v_flux: np.ndarray
    temp_tend: np.ndarray
    log_ps_tend: np.ndarray
    tracer_tends: np.ndarray
    kinetic_energy: np.ndarray


def compute_pressure_diagnostics(log_ps, config: DynamicsConfig):
    """Pressure diagnostics from log surface pressure (bottom-to-top)."""
    ps = np.exp(log_ps)
    pk = config.ak[:, None, None] + config.bk[:, None, None] * (
        ps[None, :, :] - config.toa_pressure
    )
    dp = pk[:-1] - pk[1:]
    rk = config.rk
    pk_below = pk[:-1]
    pk_above = pk[1:]
    prs = (
        (
            np.maximum(pk_below, 1e-10) ** (rk + 1)
            - np.maximum(pk_above, 1e-10) ** (rk + 1)
        )
        / ((rk + 1) * dp)
    ) ** (1 / rk)
    # The top interface can have pk -> 0 (e.g. ak=0, bk=0 at TOA), giving
    # inf/nan in rlnp/alfa here; both are overwritten at [-1] below (matching
    # the JAX version, which produces the same values silently).
    with np.errstate(divide="ignore", invalid="ignore"):
        rlnp = np.log(pk[:-1] / pk[1:])
        alfa = 1.0 - (pk[1:] / dp) * rlnp

    # Top-layer boundary values (must use original rlnp before zeroing it).
    alfa = np.array(alfa)
    rlnp = np.array(rlnp)
    alfa[-1] = np.log(2.0)
    rlnp[-1] = 0.0

    return PressureDiagnostics(ps=ps, pk=pk, dp=dp, prs=prs, alfa=alfa, rlnp=rlnp)


def compute_vertical_velocities(grid_state, grid_grads, press_diag, config):
    """omega, etadot, and log surface pressure tendency (bottom-to-top)."""
    cg = (
        grid_state.u * grid_grads.d_log_ps_d_lambda
        + grid_state.v * grid_grads.d_log_ps_d_phi
    )
    div_dp = grid_state.divergence * press_diag.dp
    cg_dbk = cg * config.dbk[:, None, None]

    db_rev = np.cumsum(np.flip(div_dp, axis=0), axis=0)
    cb_rev = np.cumsum(np.flip(cg_dbk, axis=0), axis=0)
    db = np.flip(db_rev, axis=0)
    cb = np.flip(cb_rev, axis=0)

    cb_with_zero = np.concatenate([cb, np.zeros_like(cb[:1])], axis=0)
    db_with_zero = np.concatenate([db, np.zeros_like(db[:1])], axis=0)

    d_log_ps_d_t = -db_with_zero[0] / press_diag.ps - cb_with_zero[0]

    bk = config.bk[:, None, None]
    etadot = (
        -press_diag.ps[None, :, :] * (bk * d_log_ps_d_t[None, :, :] + cb_with_zero)
        - db_with_zero
    )

    ps = press_diag.ps[None, :, :]
    db_km1 = db_with_zero[1:]
    cb_km1 = cb_with_zero[1:]

    workb = press_diag.rlnp * (db_km1 + ps * cb_km1) + press_diag.alfa * (
        div_dp + ps * cg * config.dbk[:, None, None]
    )
    workc = (
        ps
        * cg
        * (
            config.dbk[:, None, None]
            + config.ck[:, None, None] * press_diag.rlnp / press_diag.dp
        )
    )
    omega = (workc - workb) / press_diag.dp

    return VerticalVelocities(omega=omega, etadot=etadot, d_log_ps_d_t=d_log_ps_d_t)


def compute_vertical_advection(data, etadot, dp):
    """Second-order centered vertical advection (bottom-to-top)."""
    vadv_bot = (0.5 / dp[0]) * etadot[1] * (data[0] - data[1])
    vadv_top = (0.5 / dp[-1]) * etadot[-2] * (data[-2] - data[-1])
    vadv_mid = (0.5 / dp[1:-1]) * (
        etadot[1:-2] * (data[:-2] - data[1:-1]) + etadot[2:-1] * (data[1:-1] - data[2:])
    )
    return np.concatenate([vadv_bot[None], vadv_mid, vadv_top[None]], axis=0)


def compute_vertical_advection_tracers(data, etadot, dp):
    """Thuburn (1993) positive-definite flux-limited tracer advection."""
    datag_half = 0.5 * (data[:-1] + data[1:])
    datag_d = data[1:] - data[:-1]

    data_bot = data[0]
    data_above_bot = data[1]
    datag_d_bot = np.where(
        data_bot >= 0,
        data_bot - np.maximum(0.0, 2.0 * data_bot - data_above_bot),
        data_bot - np.minimum(0.0, 2.0 * data_bot - data_above_bot),
    )

    data_top = data[-1]
    data_below_top = data[-2]
    datag_d_top = np.where(
        data_top >= 0,
        np.maximum(0.0, 2.0 * data_top - data_below_top) - data_top,
        np.minimum(0.0, 2.0 * data_top - data_below_top) - data_top,
    )

    datag_d_full = np.concatenate(
        [datag_d_bot[None], datag_d, datag_d_top[None]], axis=0
    )

    epstiny = np.finfo(data.dtype).tiny
    datag_d_full = np.where(
        np.abs(datag_d_full) < epstiny,
        np.sign(datag_d_full) * epstiny + np.where(datag_d_full == 0, epstiny, 0),
        datag_d_full,
    )

    etadot_int = etadot[1:-1]
    phi_down = datag_d_full[2:] / datag_d_full[1:-1]
    phi_up = datag_d_full[:-2] / datag_d_full[1:-1]

    limiter_down = (phi_down + np.abs(phi_down)) / (1.0 + np.abs(phi_down))
    limiter_up = (phi_up + np.abs(phi_up)) / (1.0 + np.abs(phi_up))

    datag_half_limited = np.where(
        etadot_int > 0.0,
        data[1:] + limiter_down * (datag_half - data[1:]),
        data[:-1] + limiter_up * (datag_half - data[:-1]),
    )

    datag_half_full = np.concatenate([data[:1], datag_half_limited, data[-1:]], axis=0)

    vadv = (1.0 / dp) * (
        (datag_half_full[:-1] * etadot[:-1] - datag_half_full[1:] * etadot[1:])
        + data * (etadot[1:] - etadot[:-1])
    )
    return vadv


def compute_pressure_gradient_force(
    virtual_temp, grid_grads, press_diag, config, surface_geopotential_grads
):
    """Horizontal pressure gradient force components (bottom-to-top)."""
    rd = config.rd
    ps = press_diag.ps
    dlnpsdx = grid_grads.d_log_ps_d_lambda
    dlnpsdy = grid_grads.d_log_ps_d_phi
    dphisdx, dphisdy = surface_geopotential_grads

    bk_bot = config.bk[:-1, None, None]
    bk_top = config.bk[1:, None, None]

    bk_rlnp = np.where(bk_top > 1e-10, bk_top * press_diag.rlnp, 0.0)
    cofb_pressure = -(1.0 / press_diag.dp) * (
        bk_rlnp + press_diag.alfa * config.dbk[:, None, None]
    )
    cofb_pressure = np.array(cofb_pressure)
    cofb_pressure[-1] = -(1.0 / press_diag.dp[-1]) * (
        press_diag.alfa[-1] * config.dbk[-1]
    )

    pk_bot = press_diag.pk[:-1]
    pk_top = press_diag.pk[1:]

    term1 = bk_bot * pk_top / np.where(pk_bot > 1e-10, pk_bot, 1.0) - bk_top
    cofa_coef = bk_top - pk_top * config.dbk[:, None, None] / press_diag.dp
    term2 = np.where(np.abs(cofa_coef) > 1e-15, press_diag.rlnp * cofa_coef, 0.0)
    cofa = -(1.0 / press_diag.dp) * (term1 + term2)

    safe_pk = np.where(press_diag.pk > 1e-10, press_diag.pk, 1.0)
    bk_ratio = np.where(press_diag.pk > 1e-10, config.bk[:, None, None] / safe_pk, 0.0)

    bk_ratio_diff = bk_ratio[:-1] - bk_ratio[1:]
    delta_geo = -rd * bk_ratio_diff * virtual_temp

    shifted_delta_geo = np.concatenate(
        [np.zeros_like(delta_geo[:1]), delta_geo[:-1]], axis=0
    )
    px2_factor = np.cumsum(shifted_delta_geo, axis=0)

    integrand_x = -rd * press_diag.rlnp * grid_grads.d_t_d_lambda
    integrand_y = -rd * press_diag.rlnp * grid_grads.d_t_d_phi

    shifted_x = np.concatenate([np.zeros_like(integrand_x[:1]), integrand_x[:-1]], axis=0)
    shifted_y = np.concatenate([np.zeros_like(integrand_y[:1]), integrand_y[:-1]], axis=0)

    px3u = np.cumsum(shifted_x, axis=0)
    px3v = np.cumsum(shifted_y, axis=0)

    pgf_x = (
        cofb_pressure * rd * virtual_temp * ps[None, :, :] * dlnpsdx[None, :, :]
        - dphisdx[None, :, :]
        + px2_factor * ps[None, :, :] * dlnpsdx[None, :, :]
        + px3u
        - rd * press_diag.alfa * grid_grads.d_t_d_lambda
        - cofa * rd * virtual_temp * ps[None, :, :] * dlnpsdx[None, :, :]
    )
    pgf_y = (
        cofb_pressure * rd * virtual_temp * ps[None, :, :] * dlnpsdy[None, :, :]
        - dphisdy[None, :, :]
        + px2_factor * ps[None, :, :] * dlnpsdy[None, :, :]
        + px3v
        - rd * press_diag.alfa * grid_grads.d_t_d_phi
        - cofa * rd * virtual_temp * ps[None, :, :] * dlnpsdy[None, :, :]
    )
    return pgf_x, pgf_y


def compute_energy_conversion(omega, virtual_temp, specific_humidity, config):
    """Thermodynamic energy conversion term."""
    term = 1.0 + (config.cvap / config.cp - 1.0) * specific_humidity
    return config.rk * omega * virtual_temp / term


def assemble_grid_tendencies(
    grid_state, grid_grads, vvels, press_diag, pgf, energy_conv, config, latitudes
):
    """Assemble all grid-space tendencies."""
    u, v = grid_state.u, grid_state.v
    vort = grid_state.vorticity
    pgf_x, pgf_y = pgf
    vadv_u = compute_vertical_advection(u, vvels.etadot, press_diag.dp)
    vadv_v = compute_vertical_advection(v, vvels.etadot, press_diag.dp)
    vadv_t = compute_vertical_advection(
        grid_state.temperature, vvels.etadot, press_diag.dp
    )

    f = 2.0 * config.omega * np.sin(latitudes)
    abs_vort = vort + f[None, :, None]
    u_flux = u * abs_vort + (vadv_v - pgf_y)
    v_flux = v * abs_vort - (vadv_u - pgf_x)
    temp_tend = (
        -u * grid_grads.d_t_d_lambda - v * grid_grads.d_t_d_phi - vadv_t + energy_conv
    )

    n_tracers = grid_state.tracers.shape[0]
    tracer_tends = np.stack(
        [
            (
                -u * grid_grads.d_tracers_d_lambda[i]
                - v * grid_grads.d_tracers_d_phi[i]
                - compute_vertical_advection_tracers(
                    grid_state.tracers[i], vvels.etadot, press_diag.dp
                )
            )
            for i in range(n_tracers)
        ],
        axis=0,
    )

    ke = 0.5 * (u**2 + v**2)
    return GridTendencies(
        u_flux=u_flux,
        v_flux=v_flux,
        temp_tend=temp_tend,
        log_ps_tend=vvels.d_log_ps_d_t,
        tracer_tends=tracer_tends,
        kinetic_energy=ke,
    )


def full_dynamics_step(grid_state, grid_grads, phis_grads, config, latitudes):
    """Full dynamical core step in grid space -> GridTendencies."""
    press_diag = compute_pressure_diagnostics(grid_state.log_surface_pressure, config)
    vvels = compute_vertical_velocities(grid_state, grid_grads, press_diag, config)
    pgf = compute_pressure_gradient_force(
        grid_state.temperature, grid_grads, press_diag, config, phis_grads
    )
    energy_conv = compute_energy_conversion(
        vvels.omega, grid_state.temperature, grid_state.tracers[0], config
    )
    return assemble_grid_tendencies(
        grid_state, grid_grads, vvels, press_diag, pgf, energy_conv, config, latitudes
    )


def get_spectral_tendencies(
    spec_state: SpectralState,
    phis_grads,
    dyn_config: DynamicsConfig,
    trans_config: TransformConfig,
    latitudes,
) -> SpectralTendencies:
    """Spectral tendencies from spectral state (no dry-mass fixer path yet)."""
    grid_state, grid_grads = spectral_to_grid(spec_state, trans_config)
    grid_tends = full_dynamics_step(
        grid_state, grid_grads, phis_grads, dyn_config, latitudes
    )
    return grid_to_spectral_tendencies(grid_tends, trans_config)
