"""WP1 — pure-numpy dycore port, validated against the JAX backend.

Each layer (transforms -> dynamics -> stepper) is pinned to its JAX counterpart
on a random state, so the numpy backend is numerically identical to the
already-validated JAX/Fortran dycore. Final target: reproduce
`tests/test_jax_stepper.py::test_advance_explicit` and the L=64 baroclinic wave.
"""

import os

os.environ["JAX_PLATFORMS"] = "cpu"
os.environ["JAX_ENABLE_X64"] = "True"

import numpy as np
import pytest


def _random_spectral(L, n_lev, n_tracers, seed):
    """Random complex spectral arrays (numpy) for the dycore state shapes."""
    rng = np.random.default_rng(seed)

    def c(*shape):
        return rng.standard_normal(shape) + 1j * rng.standard_normal(shape)

    return {
        "vorticity": c(n_lev, L, 2 * L - 1),
        "divergence": c(n_lev, L, 2 * L - 1),
        "temperature": c(n_lev, L, 2 * L - 1),
        "log_surface_pressure": c(L, 2 * L - 1),
        "tracers": c(n_tracers, n_lev, L, 2 * L - 1),
    }


def test_spectral_to_grid_matches_jax():
    """numpy spectral_to_grid reproduces jax spectral_to_grid (state+gradients)."""
    from jax import config as jax_config

    jax_config.update("jax_enable_x64", True)
    import jax.numpy as jnp

    from gfs_dynamical_core.jax import states as jstates
    from gfs_dynamical_core.jax import transforms as jtransforms
    from gfs_dynamical_core.numpy_backend import states as nstates
    from gfs_dynamical_core.numpy_backend import transforms as ntransforms

    L, n_lev, n_tracers = 8, 4, 2
    arrs = _random_spectral(L, n_lev, n_tracers, seed=0)

    # JAX reference
    jspec = jstates.SpectralState(**{k: jnp.asarray(v) for k, v in arrs.items()})
    jcfg = jtransforms.TransformConfig(L=L)
    jtransforms.prebuild_kernels(L, "gl")
    jgrid, jgrads = jtransforms.spectral_to_grid(jspec, jcfg)

    # numpy port
    nspec = nstates.SpectralState(**{k: np.asarray(v) for k, v in arrs.items()})
    kernels = ntransforms.KernelSet(
        L=L,
        sampling="gl",
        kernels={
            (s, f): ntransforms.bake_kernel(L, "gl", s, f)
            for (s, f) in ntransforms._DYCORE_KERNELS
        },
    )
    ncfg = ntransforms.TransformConfig(L=L, kernels=kernels)
    ngrid, ngrads = ntransforms.spectral_to_grid(nspec, ncfg)

    for field in ("u", "v", "temperature", "vorticity", "divergence",
                  "log_surface_pressure", "tracers"):
        np.testing.assert_allclose(
            getattr(ngrid, field), np.asarray(getattr(jgrid, field)),
            atol=1e-11, rtol=1e-11, err_msg=f"GridState.{field} mismatch",
        )
    for field in ("d_log_ps_d_phi", "d_log_ps_d_lambda", "d_t_d_phi",
                  "d_t_d_lambda", "d_tracers_d_phi", "d_tracers_d_lambda"):
        np.testing.assert_allclose(
            getattr(ngrads, field), np.asarray(getattr(jgrads, field)),
            atol=1e-11, rtol=1e-11, err_msg=f"GridGradients.{field} mismatch",
        )


def _mock_dynamics_configs(n_lev):
    """Matching jax + numpy DynamicsConfig (mirrors test_jax_dynamics)."""
    import jax.numpy as jnp

    from gfs_dynamical_core.jax import dynamics as jdyn
    from gfs_dynamical_core.numpy_backend import dynamics as ndyn

    ak = np.zeros(n_lev + 1)
    bk = np.linspace(1.0, 0.0, n_lev + 1)
    dbk = bk[:-1] - bk[1:]
    ck = ak[1:] * bk[:-1] - ak[:-1] * bk[1:]
    common = dict(rk=0.286, toa_pressure=0.0, radius=6.371e6, omega=7.292e-5,
                  g=9.81, rd=287.0, rv=461.0, cp=1004.0, cvap=1810.0)
    jcfg = jdyn.DynamicsConfig(
        ak=jnp.asarray(ak), bk=jnp.asarray(bk), ck=jnp.asarray(ck),
        dbk=jnp.asarray(dbk), **common)
    ncfg = ndyn.DynamicsConfig(ak=ak, bk=bk, ck=ck, dbk=dbk, **common)
    return jcfg, ncfg


def test_get_spectral_tendencies_matches_jax():
    """numpy get_spectral_tendencies reproduces the jax dynamics layer."""
    from jax import config as jax_config

    jax_config.update("jax_enable_x64", True)
    import jax.numpy as jnp

    from gfs_dynamical_core.jax import dynamics as jdyn
    from gfs_dynamical_core.jax import states as jstates
    from gfs_dynamical_core.jax import transforms as jtransforms
    from gfs_dynamical_core.numpy_backend import dynamics as ndyn
    from gfs_dynamical_core.numpy_backend import states as nstates
    from gfs_dynamical_core.numpy_backend import transforms as ntransforms

    L, n_lev, n_tracers = 8, 6, 1
    n_lat, n_lon = L, 2 * L - 1
    rng = np.random.default_rng(7)

    # Physically sensible grid state -> spectral via jax's validated transform.
    lats = jtransforms.get_gaussian_latitudes(L)
    u = 0.5 * rng.standard_normal((n_lev, n_lat, n_lon))
    v = 0.5 * rng.standard_normal((n_lev, n_lat, n_lon))
    temp = 280.0 + 0.5 * rng.standard_normal((n_lev, n_lat, n_lon))
    lnps = np.log(1e5) + 1e-3 * rng.standard_normal((n_lat, n_lon))
    q = 1e-3 + 1e-4 * rng.standard_normal((n_tracers, n_lev, n_lat, n_lon))
    jcfg = jtransforms.TransformConfig(L=L)
    jtransforms.prebuild_kernels(L, "gl")
    jgrid = jstates.GridState(
        u=jnp.asarray(u), v=jnp.asarray(v), temperature=jnp.asarray(temp),
        vorticity=jnp.zeros((n_lev, n_lat, n_lon)),
        divergence=jnp.zeros((n_lev, n_lat, n_lon)),
        log_surface_pressure=jnp.asarray(lnps), tracers=jnp.asarray(q))
    jspec = jtransforms.grid_to_spectral(jgrid, jcfg)

    phis_grads_j = (jnp.zeros((n_lat, n_lon)), jnp.zeros((n_lat, n_lon)))
    jdyncfg, ndyncfg = _mock_dynamics_configs(n_lev)
    jtends = jdyn.get_spectral_tendencies(jspec, phis_grads_j, jdyncfg, jcfg, lats)

    # numpy: same spectral state + configs.
    kernels = ntransforms.KernelSet(
        L=L, sampling="gl",
        kernels={(s, f): ntransforms.bake_kernel(L, "gl", s, f)
                 for (s, f) in ntransforms._DYCORE_KERNELS})
    ncfg = ntransforms.TransformConfig(L=L, kernels=kernels)
    nspec = nstates.SpectralState(
        vorticity=np.asarray(jspec.vorticity),
        divergence=np.asarray(jspec.divergence),
        temperature=np.asarray(jspec.temperature),
        log_surface_pressure=np.asarray(jspec.log_surface_pressure),
        tracers=np.asarray(jspec.tracers))
    phis_grads_n = (np.zeros((n_lat, n_lon)), np.zeros((n_lat, n_lon)))
    ntends = ndyn.get_spectral_tendencies(
        nspec, phis_grads_n, ndyncfg, ncfg, np.asarray(lats))

    for field in ("d_vorticity_d_t", "d_divergence_d_t", "d_temperature_d_t",
                  "d_log_surface_pressure_d_t", "d_tracers_d_t"):
        np.testing.assert_allclose(
            getattr(ntends, field), np.asarray(getattr(jtends, field)),
            atol=1e-9, rtol=1e-9, err_msg=f"SpectralTendencies.{field} mismatch")


def test_advance_explicit_matches_jax():
    """numpy explicit `advance` reproduces jax explicit `advance` for one step —
    the WP1 acceptance target (mirrors test_jax_stepper::test_advance_explicit)."""
    from jax import config as jax_config

    jax_config.update("jax_enable_x64", True)
    import jax.numpy as jnp

    from gfs_dynamical_core.jax import stepper as jstepper
    from gfs_dynamical_core.jax import transforms as jtransforms
    from gfs_dynamical_core.numpy_backend import stepper as nstepper
    from gfs_dynamical_core.numpy_backend import transforms as ntransforms

    L, n_lev = 4, 10
    n_lat, n_lon = L, 2 * L - 1
    jdyncfg, ndyncfg = _mock_dynamics_configs(n_lev)
    lats = jtransforms.get_gaussian_latitudes(L)

    # Mock state: zeros except a single lnps coefficient (as in the jax test).
    lnps0 = np.zeros((L, 2 * L - 1), dtype=np.complex128)
    lnps0[0, L - 1] = 1.0
    z3 = np.zeros((n_lev, L, 2 * L - 1), dtype=np.complex128)
    ztr = np.zeros((1, n_lev, L, 2 * L - 1), dtype=np.complex128)

    # JAX advance
    from gfs_dynamical_core.jax import states as jstates

    jstate = jstates.SpectralState(
        vorticity=jnp.asarray(z3), divergence=jnp.asarray(z3),
        temperature=jnp.asarray(z3), log_surface_pressure=jnp.asarray(lnps0),
        tracers=jnp.asarray(ztr))
    jtrans = jtransforms.TransformConfig(L=L, radius=1.0)
    jtransforms.prebuild_kernels(L, "gl")
    jsc = jstepper.StepperConfig(dt=10.0, explicit=True)
    jphis = (jnp.zeros((n_lat, n_lon)), jnp.zeros((n_lat, n_lon)))
    jnew = jstepper.advance(jstate, jphis, jdyncfg, jtrans, jsc, lats)

    # numpy advance
    from gfs_dynamical_core.numpy_backend import states as nstates

    kernels = ntransforms.KernelSet(
        L=L, sampling="gl",
        kernels={(s, f): ntransforms.bake_kernel(L, "gl", s, f)
                 for (s, f) in ntransforms._DYCORE_KERNELS})
    ntrans = ntransforms.TransformConfig(L=L, kernels=kernels, radius=1.0)
    nstate = nstates.SpectralState(
        vorticity=z3.copy(), divergence=z3.copy(), temperature=z3.copy(),
        log_surface_pressure=lnps0.copy(), tracers=ztr.copy())
    nsc = nstepper.StepperConfig(dt=10.0, explicit=True)
    nphis = (np.zeros((n_lat, n_lon)), np.zeros((n_lat, n_lon)))
    nnew = nstepper.advance(nstate, nphis, ndyncfg, ntrans, nsc, np.asarray(lats))

    for field in ("vorticity", "divergence", "temperature",
                  "log_surface_pressure", "tracers"):
        np.testing.assert_allclose(
            getattr(nnew, field), np.asarray(getattr(jnew, field)),
            atol=1e-10, rtol=1e-8, err_msg=f"SpectralState.{field} mismatch")
