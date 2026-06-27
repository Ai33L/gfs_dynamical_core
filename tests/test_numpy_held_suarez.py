"""M1 — Held-Suarez forcing + time-split physics, numpy vs jax parity.

Combined with the already-proven `advance == jax` (test_numpy_dycore), these two
component-parity checks cover the whole climt-free Held-Suarez path.
"""

import os

os.environ["JAX_PLATFORMS"] = "cpu"
os.environ["JAX_ENABLE_X64"] = "True"

import numpy as np


def _kernels(L):
    from gfs_dynamical_core.numpy_backend import transforms as nt
    return nt.KernelSet(
        L=L, sampling="gl",
        kernels={(s, f): nt.bake_kernel(L, "gl", s, f)
                 for (s, f) in nt._DYCORE_KERNELS})


def test_held_suarez_tendency_matches_jax():
    """numpy Held-Suarez forcing reproduces the jax reference formula."""
    from jax import config as jax_config

    jax_config.update("jax_enable_x64", True)
    import jax.numpy as jnp

    from gfs_dynamical_core.numpy_backend import physics as nphys
    from gfs_dynamical_core.numpy_backend import transforms as nt
    from gfs_dynamical_core.numpy_backend.dynamics import compute_pressure_diagnostics
    from gfs_dynamical_core.numpy_backend.states import GridState

    from tests.test_numpy_dycore import _mock_dynamics_configs

    L, n_lev = 16, 10
    n_lat, n_lon = L, 2 * L - 1
    _, ndyncfg = _mock_dynamics_configs(n_lev)
    kappa = ndyncfg.rk
    rng = np.random.default_rng(21)

    temp = 250.0 + 30.0 * rng.standard_normal((n_lev, n_lat, n_lon))
    u = 10.0 * rng.standard_normal((n_lev, n_lat, n_lon))
    v = 5.0 * rng.standard_normal((n_lev, n_lat, n_lon))
    lnps = np.log(1e5) * np.ones((n_lat, n_lon))
    z = np.zeros((n_lev, n_lat, n_lon))
    grid = GridState(u=u, v=v, temperature=temp, vorticity=z, divergence=z,
                     log_surface_pressure=lnps, tracers=z[None])
    press = compute_pressure_diagnostics(lnps, ndyncfg)

    lat = nt.get_gaussian_latitudes(L)
    sin2 = (np.sin(lat) ** 2)[None, :, None]
    cos2 = (np.cos(lat) ** 2)[None, :, None]
    du, dv, dt = nphys.held_suarez_tendency(grid, press, sin2, cos2, kappa)

    # Inline jax reference (same analytic formula).
    P0 = 1.0e5
    sigma = jnp.asarray(press.prs) / jnp.asarray(press.ps)[None]
    pop0 = jnp.asarray(press.prs) / P0
    t_eq = 315.0 - 60.0 * jnp.asarray(sin2) - 10.0 * jnp.log(pop0) * jnp.asarray(cos2)
    t_eq = jnp.maximum(200.0, t_eq * pop0**kappa)
    fac = jnp.clip((sigma - 0.7) / 0.3, 0.0, None)
    k_t = 1.0 / (40 * 86400) + (1.0 / (4 * 86400) - 1.0 / (40 * 86400)) * fac * jnp.asarray(cos2) ** 2
    k_v = 1.0 / 86400 * fac
    dt_ref = -k_t * (jnp.asarray(temp) - t_eq)
    du_ref = -k_v * jnp.asarray(u)
    dv_ref = -k_v * jnp.asarray(v)

    np.testing.assert_allclose(du, np.asarray(du_ref), atol=1e-14, rtol=1e-12)
    np.testing.assert_allclose(dv, np.asarray(dv_ref), atol=1e-14, rtol=1e-12)
    np.testing.assert_allclose(dt, np.asarray(dt_ref), atol=1e-12, rtol=1e-12)


def test_apply_physics_matches_jax():
    """numpy apply_physics reproduces the jax spectral projection + time-split."""
    from jax import config as jax_config

    jax_config.update("jax_enable_x64", True)
    import jax
    import jax.numpy as jnp

    from gfs_dynamical_core.jax import transforms as jt
    from gfs_dynamical_core.jax.states import SpectralState as JSpec
    from gfs_dynamical_core.numpy_backend import physics as nphys
    from gfs_dynamical_core.numpy_backend import transforms as nt
    from gfs_dynamical_core.numpy_backend.states import SpectralState as NSpec

    L, n_lev = 16, 6
    n_lat, n_lon = L, 2 * L - 1
    radius, dt_step = 6.371e6, 600.0
    rng = np.random.default_rng(22)

    def c3():
        return rng.standard_normal((n_lev, L, 2 * L - 1)) + 1j * rng.standard_normal(
            (n_lev, L, 2 * L - 1))

    vort, div, temp = c3(), c3(), c3()
    lnps = rng.standard_normal((L, 2 * L - 1)) + 1j * rng.standard_normal((L, 2 * L - 1))
    trac = c3()[None]
    du = rng.standard_normal((n_lev, n_lat, n_lon))
    dv = rng.standard_normal((n_lev, n_lat, n_lon))
    dtemp = rng.standard_normal((n_lev, n_lat, n_lon))

    # numpy
    ntrans = nt.TransformConfig(L=L, kernels=_kernels(L), radius=radius)
    nspec = NSpec(vorticity=vort, divergence=div, temperature=temp,
                  log_surface_pressure=lnps, tracers=trac)
    nout = nphys.apply_physics(nspec, du, dv, dtemp, dt_step, ntrans)

    # jax reference (mirrors examples.ml_physics_emulator_jax.apply_physics)
    jt.prebuild_kernels(L, "gl")
    T = ntrans.truncation
    l_factor = jnp.sqrt(jnp.arange(L) * (jnp.arange(L) + 1))

    def uv_to_vrtdiv(u, v):
        F1 = jt.s2_forward(-v + 1j * u, L, "gl", spin=1)
        Fm1 = jt.s2_forward(v + 1j * u, L, "gl", spin=-1)
        rp = l_factor[:, None] * F1 / radius
        rm = l_factor[:, None] * Fm1 / radius
        return (rp - rm) / 2j, (rp + rm) / 2

    vort_t, div_t = jax.vmap(uv_to_vrtdiv)(jnp.asarray(du), jnp.asarray(dv))
    temp_t = jax.vmap(lambda f: jt.s2_forward(f, L, "gl"))(jnp.asarray(dtemp))
    vort_t = jt.enforce_triangular_truncation(vort_t, L, T)
    div_t = jt.enforce_triangular_truncation(div_t, L, T)
    temp_t = jt.enforce_triangular_truncation(temp_t, L, T)
    jout = JSpec(
        vorticity=jnp.asarray(vort) + dt_step * vort_t,
        divergence=jnp.asarray(div) + dt_step * div_t,
        temperature=jnp.asarray(temp) + dt_step * temp_t,
        log_surface_pressure=jnp.asarray(lnps),
        tracers=jnp.asarray(trac))

    for field in ("vorticity", "divergence", "temperature"):
        np.testing.assert_allclose(
            getattr(nout, field), np.asarray(getattr(jout, field)),
            atol=1e-8, rtol=1e-8, err_msg=f"apply_physics {field} mismatch")
