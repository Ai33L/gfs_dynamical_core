"""M1 — Held-Suarez (1994) long-run demo, fully climt-free, pure-numpy backend.

No climt, no jax, no Fortran: hardcoded physical constants, a numpy isothermal-
at-rest initial condition (Held-Suarez forgets its IC and converges to its own
statistical equilibrium), sigma vertical coordinates, explicit stepping, and the
analytic Held-Suarez forcing applied time-split after each dynamics step.

This is the headline in-browser artifact (decision D8) and a long-run stability
test. It accumulates the time-mean zonal-mean zonal wind — the diagnostic whose
two midlatitude jets are the Held-Suarez climate signature.

    python -m examples.held_suarez_numpy --L 32 --days 30 --dt 400
"""

import argparse
import os
import time

os.environ.setdefault("JAX_PLATFORMS", "cpu")

import numpy as np

from gfs_dynamical_core.numpy_backend import physics as phys
from gfs_dynamical_core.numpy_backend import stepper as nstepper
from gfs_dynamical_core.numpy_backend import transforms as nt
from gfs_dynamical_core.numpy_backend.dynamics import (
    DynamicsConfig,
    compute_pressure_diagnostics,
)
from gfs_dynamical_core.numpy_backend.states import GridState

# Hardcoded standard constants (no climt / sympl dependency).
RD, CP, RV, CVAP = 287.0, 1004.0, 461.0, 1810.0
OMEGA, RADIUS, G = 7.292e-5, 6.371e6, 9.81


def build_config(L, n_lev):
    # Pure-sigma vertical coordinate (Held & Suarez 1994 use sigma levels).
    ak = np.zeros(n_lev + 1)
    bk = np.linspace(1.0, 0.0, n_lev + 1)  # bottom-to-top: surface=1, TOA=0
    dbk = bk[:-1] - bk[1:]
    ck = ak[:-1] * bk[1:] - ak[1:] * bk[:-1]
    dyn = DynamicsConfig(
        ak=ak, bk=bk, ck=ck, dbk=dbk, rk=RD / CP, toa_pressure=0.0,
        radius=RADIUS, omega=OMEGA, g=G, rd=RD, rv=RV, cp=CP, cvap=CVAP)
    kpath = f"build/kernels/kernels_gl_L{L}.npz"
    if os.path.exists(kpath):
        kernels = nt.load_kernels(kpath)  # numpy-only, no jax/s2fft (browser path)
    else:
        kernels = nt.KernelSet(
            L=L, sampling="gl",
            kernels={(s, f): nt.bake_kernel(L, "gl", s, f)
                     for (s, f) in nt._DYCORE_KERNELS})
    trans = nt.TransformConfig(L=L, kernels=kernels, radius=RADIUS)
    return dyn, trans


def initial_state(L, n_lev, trans, seed=0):
    """Isothermal atmosphere at rest + a tiny temperature perturbation."""
    n_lat, n_lon = L, 2 * L - 1
    rng = np.random.default_rng(seed)
    temp = 264.0 + 0.5 * rng.standard_normal((n_lev, n_lat, n_lon))
    u = np.zeros((n_lev, n_lat, n_lon))
    v = np.zeros((n_lev, n_lat, n_lon))
    lnps = np.log(1.0e5) * np.ones((n_lat, n_lon))
    q = np.zeros((1, n_lev, n_lat, n_lon))  # dry
    z = np.zeros((n_lev, n_lat, n_lon))
    grid = GridState(u=u, v=v, temperature=temp, vorticity=z, divergence=z,
                     log_surface_pressure=lnps, tracers=q)
    return nt.grid_to_spectral(grid, trans)


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--L", type=int, default=32)
    p.add_argument("--n_lev", type=int, default=20)
    p.add_argument("--days", type=float, default=30.0)
    p.add_argument("--dt", type=float, default=400.0)
    p.add_argument("--avg_from_day", type=float, default=10.0,
                   help="accumulate zonal-mean stats after this day (spin-up).")
    p.add_argument("--report_every_hours", type=float, default=24.0)
    args = p.parse_args(argv)

    dyn, trans = build_config(args.L, args.n_lev)
    spec = initial_state(args.L, args.n_lev, trans)

    lat = nt.get_gaussian_latitudes(args.L)
    sin2 = (np.sin(lat) ** 2)[None, :, None]
    cos2 = (np.cos(lat) ** 2)[None, :, None]
    kappa = dyn.rk
    phis_grads = (np.zeros((args.L, 2 * args.L - 1)),
                  np.zeros((args.L, 2 * args.L - 1)))

    diff = nstepper.init_diffusion_operators(dyn, trans, args.dt)
    sc = nstepper.StepperConfig(dt=args.dt, explicit=True, **diff)

    n_steps = int(args.days * 86400 / args.dt)
    report_every = max(1, int(args.report_every_hours * 3600 / args.dt))
    print(f"Held-Suarez L={args.L} n_lev={args.n_lev} ntrunc={trans.truncation} "
          f"dt={args.dt}s steps={n_steps} ({args.days} days)")

    umean_sum = np.zeros((args.n_lev, args.L))  # time + zonal mean accumulator
    n_avg = 0
    t0 = time.time()
    for step in range(1, n_steps + 1):
        grid, _ = nt.spectral_to_grid(spec, trans)
        press = compute_pressure_diagnostics(grid.log_surface_pressure.real, dyn)
        du, dv, dtemp = phys.held_suarez_tendency(grid, press, sin2, cos2, kappa)
        spec = nstepper.advance(spec, phis_grads, dyn, trans, sc, lat)
        spec = phys.apply_physics(spec, du, dv, dtemp, args.dt, trans)

        day = step * args.dt / 86400.0
        if day >= args.avg_from_day:
            g2, _ = nt.spectral_to_grid(spec, trans)
            umean_sum += g2.u.real.mean(axis=2)
            n_avg += 1

        if step % report_every == 0 or step == n_steps:
            g2, _ = nt.spectral_to_grid(spec, trans)
            umax = float(np.abs(g2.u.real).max())
            tmin, tmax = float(g2.temperature.real.min()), float(g2.temperature.real.max())
            finite = np.isfinite(g2.u.real).all()
            print(f"  day {day:5.1f}  |u|max {umax:6.1f}  T {tmin:5.0f}-{tmax:3.0f}K  "
                  f"finite={finite}  ({(time.time()-t0)/step*1000:.0f} ms/step)")
            if not finite:
                print("  ** non-finite — unstable, stopping **")
                break

    if n_avg > 0:
        umean = umean_sum / n_avg
        np.savez("build/held_suarez_numpy.npz", umean=umean,
                 lat=np.degrees(lat), bk=dyn.bk)
        jets = umean.max(axis=0)  # strongest wind per latitude column
        print(f"time-mean zonal-mean u: peak {umean.max():.1f} m/s; "
              f"max-by-lat jets at "
              f"{np.degrees(lat)[np.argsort(jets)[-2:]].round(0)} deg")
    print(f"done in {time.time()-t0:.1f}s -> build/held_suarez_numpy.npz")


if __name__ == "__main__":
    main()
