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
from gfs_dynamical_core.jax.pure_step import (
    GFSSetup,
    gfs_setup,
    gfs_step,
    spectral_state_from_grid,
)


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


def _register_test_tracer(name, default_value, units="kg/kg"):
    from sympl import register_tracer
    import climt._core.initialization as cinit

    register_tracer(name, units)
    cinit.default_values[name] = {
        "value": default_value,
        "units": units,
        "domain": "atmosphere",
    }


def _unregister_test_tracer(name):
    from sympl._core.tracers import _tracer_names, _tracer_unit_dict
    import climt._core.initialization as cinit

    _tracer_unit_dict.pop(name, None)
    while name in _tracer_names:
        _tracer_names.remove(name)
    cinit.default_values.pop(name, None)


def test_array_call_converts_registered_tracer_tendency_units():
    from sympl import DataArray

    _register_test_tracer("unit_test_tracer", 0.0, units="kg/kg")
    try:
        L, n_lev = 16, 10
        ts = timedelta(minutes=10)
        grid = climt.get_grid(nx=2 * L - 1, ny=L, nz=n_lev)
        dycore = GFSDynamicsJAX()
        state = climt.get_default_state([dycore], grid_state=grid)
        raw_state0 = _raw_state_from_climt(dycore, state)

        # Supply tendency in g/kg s^-1; registered tracer unit is kg/kg.
        tend_g_per_kg_s = np.full((n_lev, L, 2 * L - 1), 1.0e-3)
        tend_kg_per_kg_s = tend_g_per_kg_s * 1.0e-3
        da_tends = {
            "unit_test_tracer": DataArray(
                tend_g_per_kg_s,
                dims=("mid_levels", "lat", "lon"),
                attrs={"units": "g/kg s^-1"},
            ),
        }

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
        _, out_b = jax.jit(gfs_step)(
            spec0, raw_state0, {"unit_test_tracer": tend_kg_per_kg_s}, setup
        )

        # Verify unit conversion occurred (1e-6 kg/kg s^-1 * 600 s = 6e-4, not 0.6).
        np.testing.assert_allclose(
            out_a["tracers"][1], tend_kg_per_kg_s * ts.total_seconds(), rtol=1e-6
        )
        for key in out_a:
            np.testing.assert_allclose(out_b[key], out_a[key], rtol=1e-12, atol=1e-12)
    finally:
        _unregister_test_tracer("unit_test_tracer")


def test_array_call_raises_for_unregistered_tracer_tendency():
    import pytest
    from sympl import DataArray

    L, n_lev = 16, 10
    ts = timedelta(minutes=10)
    grid = climt.get_grid(nx=2 * L - 1, ny=L, nz=n_lev)
    dycore = GFSDynamicsJAX()
    state = climt.get_default_state([dycore], grid_state=grid)
    raw_state0 = _raw_state_from_climt(dycore, state)
    # Initialize _setup, then inject an unregistered tracer name into _setup.
    dycore.array_call(raw_state0, ts)
    dycore._setup = dycore._setup._replace(
        tracer_names=("specific_humidity", "unregistered_tracer")
    )
    da_tends = {
        "unregistered_tracer": DataArray(
            np.zeros((n_lev, L, 2 * L - 1)),
            dims=("mid_levels", "lat", "lon"),
            attrs={"units": "g/kg s^-1"},
        ),
    }
    with pytest.raises(KeyError, match="unregistered_tracer"):
        dycore.array_call(raw_state0, ts, prognostic_tendencies=da_tends)


def test_air_pressure_on_interface_levels_is_bottom_to_top():
    L, n_lev = 16, 10
    ts = timedelta(minutes=10)
    grid = climt.get_grid(nx=2 * L - 1, ny=L, nz=n_lev)
    dycore = GFSDynamicsJAX()
    state = climt.get_default_state([dycore], grid_state=grid)
    raw_state0 = _raw_state_from_climt(dycore, state)

    setup, spec0 = gfs_setup(raw_state0, timestep_seconds=ts.total_seconds())
    _, out = jax.jit(gfs_step)(spec0, raw_state0, {}, setup)

    p_if_in = (
        state["air_pressure_on_interface_levels"]
        .transpose("interface_levels", "lat", "lon")
        .values
    )
    p_if_out = np.asarray(out["air_pressure_on_interface_levels"])
    assert (p_if_in[0] > p_if_in[-1]).all()
    assert (p_if_out[0] > p_if_out[-1]).all()
    np.testing.assert_allclose(p_if_out[0], out["surface_air_pressure"], rtol=1e-12)
    np.testing.assert_allclose(p_if_out, p_if_in, rtol=1e-6)


def test_damped_levels_and_damping_timescale_wired_through_setup_and_component():
    L, n_lev = 16, 10
    ts = timedelta(minutes=10)
    grid = climt.get_grid(nx=2 * L - 1, ny=L, nz=n_lev)
    dycore_default = GFSDynamicsJAX()
    state = climt.get_default_state([dycore_default], grid_state=grid)
    raw_state0 = _raw_state_from_climt(dycore_default, state)

    setup_undamped, _ = gfs_setup(raw_state0, timestep_seconds=ts.total_seconds())
    assert np.all(np.asarray(setup_undamped.stepper_config.dmp_prof) == 0.0)

    setup_damped, _ = gfs_setup(
        raw_state0,
        timestep_seconds=ts.total_seconds(),
        options={"number_of_damped_levels": 3, "damping_timescale": 86400.0},
    )
    dmp_setup = np.asarray(setup_damped.stepper_config.dmp_prof)
    assert np.all(dmp_setup[:-3] == 0.0)
    assert np.all(dmp_setup[-3:] > 0.0)

    dycore_damped = GFSDynamicsJAX(
        number_of_damped_levels=3, damping_timescale=86400.0
    )
    dycore_damped.array_call(raw_state0, ts)
    np.testing.assert_allclose(
        np.asarray(dycore_damped.stepper_config.dmp_prof),
        dmp_setup,
        rtol=1e-12,
        atol=0.0,
    )


def test_component_with_wildcard_specific_humidity_dims():
    from sympl import TendencyComponent

    class WildcardMoistureTendency(TendencyComponent):
        input_properties = {
            "specific_humidity": {"dims": ["*", "mid_levels"], "units": "kg/kg"},
        }
        tendency_properties = {
            "specific_humidity": {"dims": ["*", "mid_levels"], "units": "kg/kg s^-1"},
        }
        diagnostic_properties = {}

        def array_call(self, state):
            return {"specific_humidity": np.full_like(state["specific_humidity"], 1e-7)}, {}

    L, n_lev = 16, 10
    ts = timedelta(minutes=10)
    grid = climt.get_grid(nx=2 * L - 1, ny=L, nz=n_lev)
    comp = WildcardMoistureTendency()
    dycore = GFSDynamicsJAX(tendency_component_list=[comp])
    assert dycore.input_properties["specific_humidity"]["dims"] == ["*", "mid_levels"]

    state = climt.get_default_state([dycore], grid_state=grid)
    state["specific_humidity"].values[:] = 0.005
    _, new_state = dycore(state, timestep=ts)

    expected = 0.005 + 1e-7 * ts.total_seconds()
    np.testing.assert_allclose(
        new_state["specific_humidity"].values, expected, rtol=1e-6
    )


def test_component_with_aliased_interface_pressure():
    from sympl import TendencyComponent

    class AliasedInterfacePressureComponent(TendencyComponent):
        input_properties = {
            "air_pressure_on_interface_levels": {
                "dims": ["interface_levels", "lat", "lon"],
                "units": "Pa",
                "alias": "p_int",
            },
        }
        tendency_properties = {}
        diagnostic_properties = {}

        def array_call(self, state):
            assert "p_int" in state
            return {}, {}

    L, n_lev = 16, 10
    ts = timedelta(minutes=10)
    grid = climt.get_grid(nx=2 * L - 1, ny=L, nz=n_lev)
    comp = AliasedInterfacePressureComponent()
    dycore = GFSDynamicsJAX(tendency_component_list=[comp])
    assert dycore.input_properties["air_pressure_on_interface_levels"]["alias"] == "p_int"

    state = climt.get_default_state([dycore], grid_state=grid)
    _, new_state = dycore(state, timestep=ts)

    assert "air_pressure_on_interface_levels" in new_state
    p_if = new_state["air_pressure_on_interface_levels"].values
    assert (p_if[0] > p_if[-1]).all()


def test_spectral_state_from_grid_recovers_the_stepped_state():
    """A run can restart from its grid fields: the spectral state rebuilt from
    gfs_step's grid output equals the spectral state it carried, to round-off."""
    L, n_lev = 16, 10
    ts = timedelta(minutes=10)
    grid = climt.get_grid(nx=2 * L - 1, ny=L, nz=n_lev)
    dycore = GFSDynamicsJAX()
    state = climt.get_default_state([dycore], grid_state=grid)
    state["eastward_wind"].values[...] = 5.0
    raw_state0 = _raw_state_from_climt(dycore, state)
    setup, spec0 = gfs_setup(raw_state0, timestep_seconds=ts.total_seconds())

    spec, out = spec0, raw_state0
    for _ in range(3):
        spec, out = gfs_step(spec, out, {}, setup)
    rebuilt = spectral_state_from_grid(out, setup)
    for field in ("vorticity", "divergence", "temperature", "log_surface_pressure", "tracers"):
        expected = np.asarray(getattr(spec, field))
        scale = max(float(np.max(np.abs(expected))), 1e-30)
        np.testing.assert_allclose(
            np.asarray(getattr(rebuilt, field)), expected, rtol=0, atol=1e-10 * scale
        )
