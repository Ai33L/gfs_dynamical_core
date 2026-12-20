import os

os.environ["JAX_PLATFORMS"] = "cpu"
os.environ["JAX_ENABLE_X64"] = "True"

from datetime import timedelta

import climt
import jax
from jax import config as _jaxcfg

_jaxcfg.update("jax_enable_x64", True)

import numpy as np
from sympl import get_numpy_arrays_with_properties

from gfs_dynamical_core.component_jax import GFSDynamicsJAX
from gfs_dynamical_core.jax.pure_step import GFSSetup, gfs_setup, gfs_step


def _raw_state_from_climt(dycore, state):
    raw_state = get_numpy_arrays_with_properties(state, dycore.input_properties)
    raw_state["tracers"] = dycore._tracer_packer.pack(state)
    return raw_state


def _raw_tendencies_from_climt(dycore, tendencies):
    raw = {}
    for name, value in tendencies.items():
        if name in dycore.input_properties:
            units = dycore.input_properties[name]["units"] + " s^-1"
            dims = dycore.input_properties[name]["dims"]
        elif name == "specific_humidity":
            units = "kg/kg s^-1"
            dims = ("mid_levels", "lat", "lon")
        else:
            continue
        raw[name] = np.ascontiguousarray(
            value.to_units(units).transpose(*dims).values
        )
    return raw


def test_gfs_setup_returns_namedtuple_with_expected_fields():
    L, n_lev = 16, 10
    grid = climt.get_grid(nx=2 * L - 1, ny=L, nz=n_lev)
    dycore = GFSDynamicsJAX()
    state = climt.get_default_state([dycore], grid_state=grid)
    raw_state = _raw_state_from_climt(dycore, state)

    setup, spec_state = gfs_setup(
        raw_state,
        timestep_seconds=600.0,
        options={"adiabatic": False, "zero_negative_moisture": True},
    )

    assert isinstance(setup, GFSSetup)
    assert isinstance(setup, tuple)
    for field in (
        "dyn_config",
        "trans_config",
        "stepper_config",
        "phis_grads",
        "latitudes",
        "gauss_weights",
        "pdryini",
        "fvirt",
        "zero_negative_moisture",
        "tracer_names",
    ):
        assert hasattr(setup, field)
    assert setup.tracer_names == ("specific_humidity",)
    assert spec_state.temperature.shape == (n_lev, L, 2 * L - 1)


def test_three_steps_match_gfs_dynamics_jax_held_suarez():
    L, n_lev = 16, 10
    ts = timedelta(minutes=10)
    grid = climt.get_grid(nx=2 * L - 1, ny=L, nz=n_lev)
    hs = climt.HeldSuarez()

    dycore = GFSDynamicsJAX(tendency_component_list=[hs])
    state = climt.get_default_state([dycore], grid_state=grid)
    # Give the state nonzero zonal wind and meridional temperature structure
    # so Held-Suarez produces nontrivial tendencies on every step.
    lat_rad = np.deg2rad(state["latitude"].values)[None, :, :]
    state["eastward_wind"].values[:] = 10.0 * np.cos(lat_rad)
    state["air_temperature"].values[:] = 250.0 + 30.0 * np.cos(lat_rad)

    hs_tends, _ = hs(state)
    raw_state0 = _raw_state_from_climt(dycore, state)
    raw_tends = _raw_tendencies_from_climt(dycore, hs_tends)

    # Path A: three GFSDynamicsJAX.array_call steps with fixed tendencies.
    raw_cur = dict(raw_state0)
    for _ in range(3):
        _, out_a = dycore.array_call(raw_cur, ts, prognostic_tendencies=hs_tends)
        raw_cur = dict(raw_cur)
        raw_cur.update(out_a)

    # Path B: gfs_setup + three jax.jit(gfs_step) calls.
    setup, spec = gfs_setup(
        raw_state0,
        timestep_seconds=ts.total_seconds(),
        options={
            "adiabatic": False,
            "zero_negative_moisture": True,
            "tracer_names": tuple(dycore._tracer_packer.tracer_names),
        },
    )
    jit_step = jax.jit(gfs_step)
    grid_cur = raw_state0
    for _ in range(3):
        spec, out_b = jit_step(spec, grid_cur, raw_tends, setup)
        grid_cur = out_b

    assert set(out_a.keys()) == set(out_b.keys())
    for key in out_a:
        np.testing.assert_allclose(out_b[key], out_a[key], rtol=1e-12, atol=1e-12)

    for field in (
        "vorticity",
        "divergence",
        "temperature",
        "log_surface_pressure",
        "tracers",
    ):
        np.testing.assert_allclose(
            np.asarray(getattr(spec, field)),
            np.asarray(getattr(dycore._spec_state, field)),
            rtol=1e-12,
            atol=1e-12,
        )


def test_gfs_step_works_inside_lax_scan_and_adiabatic():
    L, n_lev = 16, 10
    ts = timedelta(minutes=10)
    grid = climt.get_grid(nx=2 * L - 1, ny=L, nz=n_lev)
    dycore = GFSDynamicsJAX(adiabatic=True)
    state = climt.get_default_state([dycore], grid_state=grid)
    raw_state0 = _raw_state_from_climt(dycore, state)

    setup, spec0 = gfs_setup(
        raw_state0,
        timestep_seconds=ts.total_seconds(),
        options={"adiabatic": True, "zero_negative_moisture": True},
    )
    assert setup.gauss_weights is None
    assert setup.pdryini is None

    # Empty tendencies dict (missing keys default to zero).
    empty_tends = {}

    def scan_body(carry, _):
        spec, g = carry
        spec_new, out = gfs_step(spec, g, empty_tends, setup)
        return (spec_new, out), out["air_temperature"]

    # Initial carry grid must match the pytree structure returned by gfs_step.
    spec1, grid1 = jax.jit(gfs_step)(spec0, raw_state0, empty_tends, setup)
    (spec_scan, grid_scan), _ = jax.lax.scan(
        scan_body, (spec1, grid1), None, length=2
    )

    spec_seq, grid_seq = spec1, grid1
    jit_step = jax.jit(gfs_step)
    for _ in range(2):
        spec_seq, grid_seq = jit_step(spec_seq, grid_seq, empty_tends, setup)

    for key in grid_seq:
        np.testing.assert_allclose(grid_scan[key], grid_seq[key], rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(
        np.asarray(spec_scan.temperature),
        np.asarray(spec_seq.temperature),
        rtol=1e-12,
        atol=1e-12,
    )


def test_gfs_step_matches_array_call_with_moisture_and_ps_tendencies():
    from sympl import DataArray

    L, n_lev = 16, 10
    ts = timedelta(minutes=10)
    grid = climt.get_grid(nx=2 * L - 1, ny=L, nz=n_lev)
    dycore = GFSDynamicsJAX(zero_negative_moisture=True)
    state = climt.get_default_state([dycore], grid_state=grid)
    state["specific_humidity"].values[:] = 0.005

    raw_state0 = _raw_state_from_climt(dycore, state)
    t_tend = np.full((n_lev, L, 2 * L - 1), 1e-4)
    q_tend = np.full((n_lev, L, 2 * L - 1), -2e-5)  # drives q negative -> tests clip
    ps_tend = np.full((L, 2 * L - 1), 0.1)

    da_tends = {
        "air_temperature": DataArray(
            t_tend, dims=("mid_levels", "lat", "lon"), attrs={"units": "K s^-1"}
        ),
        "specific_humidity": DataArray(
            q_tend, dims=("mid_levels", "lat", "lon"), attrs={"units": "kg/kg s^-1"}
        ),
        "surface_air_pressure": DataArray(
            ps_tend, dims=("lat", "lon"), attrs={"units": "Pa s^-1"}
        ),
    }
    raw_tends = _raw_tendencies_from_climt(dycore, da_tends)

    _, out_a = dycore.array_call(raw_state0, ts, prognostic_tendencies=da_tends)

    setup, spec0 = gfs_setup(
        raw_state0,
        timestep_seconds=ts.total_seconds(),
        options={
            "adiabatic": False,
            "zero_negative_moisture": True,
            "tracer_names": tuple(dycore._tracer_packer.tracer_names),
        },
    )
    _, out_b = jax.jit(gfs_step)(spec0, raw_state0, raw_tends, setup)

    assert (np.asarray(out_b["specific_humidity"]) >= 0.0).all()
    for key in out_a:
        np.testing.assert_allclose(out_b[key], out_a[key], rtol=1e-12, atol=1e-12)
