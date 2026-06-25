"""M0 — Jablonowski-Williamson / DCMIP-4.1 baroclinic wave, pure-numpy backend.

Dry adiabatic test (no physics, no dry-mass fixer) with explicit RK stepping.
Initial conditions come from climt's DcmipInitialConditions on the s2fft GL grid
(latitudes match to ~1e-14). The dynamics is the pure-numpy backend — no jax, no
Fortran. This is the M0 validation driver: it checks explicit stability (R6) and
produces surface-pressure-anomaly snapshots for the day-7-9 wave.

Usage:
    python -m examples.baroclinic_wave_numpy --L 64 --days 9 --dt 150
"""

import argparse
import os
import time

os.environ.setdefault("JAX_PLATFORMS", "cpu")

import numpy as np
from sympl import get_constant

import climt
from gfs_dynamical_core.numpy_backend import stepper as nstepper
from gfs_dynamical_core.numpy_backend import transforms as ntransforms
from gfs_dynamical_core.numpy_backend.dynamics import DynamicsConfig
from gfs_dynamical_core.numpy_backend.states import GridState


def build_initial_state(L, n_lev):
    """DCMIP-4.1 baroclinic-wave IC on the GL grid via climt."""
    grid = climt.get_grid(nx=2 * L - 1, ny=L, nz=n_lev)
    dcmip = climt.DcmipInitialConditions(add_perturbation=True)
    state = climt.get_default_state([], grid_state=grid)
    state.update(dcmip(state))
    return state


def configs_from_state(state, L):
    ak = np.asarray(state["atmosphere_hybrid_sigma_pressure_a_coordinate_on_interface_levels"].values)
    bk = np.asarray(state["atmosphere_hybrid_sigma_pressure_b_coordinate_on_interface_levels"].values)
    dbk = bk[:-1] - bk[1:]
    ck = ak[:-1] * bk[1:] - ak[1:] * bk[:-1]
    rd = get_constant("gas_constant_of_dry_air", "J kg^-1 K^-1")
    cp = get_constant("heat_capacity_of_dry_air_at_constant_pressure", "J kg^-1 K^-1")
    dyn = DynamicsConfig(
        ak=ak, bk=bk, ck=ck, dbk=dbk, rk=rd / cp,
        toa_pressure=get_constant("top_of_model_pressure", "Pa"),
        radius=get_constant("planetary_radius", "m"),
        omega=get_constant("planetary_rotation_rate", "s^-1"),
        g=get_constant("gravitational_acceleration", "m s^-2"),
        rd=rd, rv=get_constant("gas_constant_of_vapor_phase", "J kg^-1 K^-1"),
        cp=cp, cvap=get_constant("heat_capacity_of_vapor_phase", "J kg^-1 K^-1"),
    )
    kpath = f"build/kernels/kernels_gl_L{L}.npz"
    if os.path.exists(kpath):
        kernels = ntransforms.load_kernels(kpath)
    else:
        kernels = ntransforms.KernelSet(
            L=L, sampling="gl",
            kernels={(s, f): ntransforms.bake_kernel(L, "gl", s, f)
                     for (s, f) in ntransforms._DYCORE_KERNELS})
    trans = ntransforms.TransformConfig(L=L, kernels=kernels, radius=dyn.radius)
    return dyn, trans


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--L", type=int, default=64)
    p.add_argument("--n_lev", type=int, default=20)
    p.add_argument("--days", type=float, default=9.0)
    p.add_argument("--dt", type=float, default=150.0)
    p.add_argument("--report_every_hours", type=float, default=24.0)
    args = p.parse_args(argv)

    state = build_initial_state(args.L, args.n_lev)
    dyn, trans = configs_from_state(state, args.L)

    u = np.asarray(state["eastward_wind"].values)
    v = np.asarray(state["northward_wind"].values)
    temp = np.asarray(state["air_temperature"].values)
    ps = np.asarray(state["surface_air_pressure"].values)
    q = np.asarray(state["specific_humidity"].values)
    n_lev, n_lat, n_lon = temp.shape

    grid0 = GridState(
        u=u, v=v, temperature=temp, vorticity=np.zeros_like(u),
        divergence=np.zeros_like(u), log_surface_pressure=np.log(ps),
        tracers=np.stack([q], axis=0))
    spec = ntransforms.grid_to_spectral(grid0, trans)

    # Aquaplanet: flat topography -> zero surface-geopotential gradients.
    phis_grads = (np.zeros((n_lat, n_lon)), np.zeros((n_lat, n_lon)))
    latitudes = ntransforms.get_gaussian_latitudes(args.L)

    diff = nstepper.init_diffusion_operators(dyn, trans, args.dt)
    sc = nstepper.StepperConfig(dt=args.dt, explicit=True, **diff)

    n_steps = int(args.days * 86400 / args.dt)
    report_every = max(1, int(args.report_every_hours * 3600 / args.dt))
    print(f"L={args.L} n_lev={n_lev} grid={n_lat}x{n_lon} ntrunc={trans.truncation} "
          f"dt={args.dt}s  steps={n_steps} ({args.days} days)")

    snapshots = {}
    t0 = time.time()
    for step in range(1, n_steps + 1):
        spec = nstepper.advance(spec, phis_grads, dyn, trans, sc, latitudes)
        if step % report_every == 0 or step == n_steps:
            grid, _ = ntransforms.spectral_to_grid(spec, trans)
            ps_g = np.exp(grid.log_surface_pressure.real)
            ps_anom = ps_g - ps_g.mean(axis=1, keepdims=True)
            day = step * args.dt / 86400.0
            vmax = float(np.abs(grid.u.real).max())
            finite = np.isfinite(ps_g).all()
            print(f"  day {day:5.2f}  ps_anom[hPa] min/max "
                  f"{ps_anom.min()/100:+7.2f}/{ps_anom.max()/100:+7.2f}  "
                  f"|u|max {vmax:6.1f} m/s  finite={finite}  "
                  f"({(time.time()-t0)/step*1000:.0f} ms/step)")
            snapshots[round(day, 2)] = ps_anom / 100.0
            if not finite:
                print("  ** non-finite state — explicit run unstable, stopping **")
                break

    np.savez("build/baroclinic_numpy_snapshots.npz",
             **{f"day_{k}": v for k, v in snapshots.items()})
    print(f"done in {time.time()-t0:.1f}s; snapshots -> build/baroclinic_numpy_snapshots.npz")


if __name__ == "__main__":
    main()
