"""The JAX core steps virtual temperature, as the Fortran core does.

``air_temperature`` is converted to T (1 + fvirt q) on the way into the spectral
state and back on the way out, so moisture acts on the pressure gradient and the
energy conversion, and a humidity tendency on its own leaves the temperature alone.
"""
import os

os.environ["JAX_PLATFORMS"] = "cpu"
os.environ["JAX_ENABLE_X64"] = "True"

from datetime import timedelta

import climt
import jax

jax.config.update("jax_enable_x64", True)

import numpy as np
from sympl import TendencyComponent, get_numpy_arrays_with_properties

from gfs_dynamical_core import GFSDynamicalCore
from gfs_dynamical_core.component_jax import GFSDynamicsJAX
from gfs_dynamical_core.jax.pure_step import gfs_setup, gfs_step, spectral_state_from_grid
from gfs_dynamical_core.jax.transforms import spectral_to_grid

NLAT, NLEV = 32, 10
STEP = timedelta(minutes=10)


class Moistening(TendencyComponent):
    """A warming and a moistening of the lower layers, as physics would give."""
    input_properties = {
        "air_temperature": {"dims": ["mid_levels", "lat", "lon"], "units": "degK"},
    }
    tendency_properties = {
        "air_temperature": {"units": "degK s^-1"},
        "specific_humidity": {"dims": ["mid_levels", "lat", "lon"], "units": "kg/kg s^-1"},
    }
    diagnostic_properties = {}

    def __init__(self, warming, moistening):
        self.warming, self.moistening = warming, moistening
        super().__init__()

    def array_call(self, state):
        lower = np.zeros(state["air_temperature"].shape)
        lower[:3] = 1.0
        return {"air_temperature": self.warming * lower,
                "specific_humidity": self.moistening * lower}, {}


def make_state(core, moist):
    state = climt.get_default_state(
        [core], grid_state=climt.get_grid(nx=2 * NLAT - 1, ny=NLAT, nz=NLEV))
    lat = np.deg2rad(state["latitude"].values)[None]
    lon = np.deg2rad(state["longitude"].values)[None]
    sigma = (state["air_pressure"] / state["surface_air_pressure"]).transpose(
        "mid_levels", "lat", "lon").values
    state["air_temperature"].values[:] = 250.0 + 40.0 * sigma * np.cos(lat) ** 2
    state["eastward_wind"].values[:] = 10.0 * np.cos(lat)
    state["specific_humidity"].values[:] = (
        moist * 0.018 * sigma ** 3 * np.cos(lat) ** 2 * (1.0 + 0.3 * np.cos(2.0 * lon) * np.cos(lat) ** 2))
    return state


def run(core_class, moist, steps=12):
    core = core_class([Moistening(2e-5, moist * 2e-8)])
    state = make_state(core, moist)
    for _ in range(steps):
        diagnostics, new = core(state, STEP)
        state.update(new)
    return {name: state[name].transpose("mid_levels", "lat", "lon").values
            for name in ("air_temperature", "eastward_wind", "northward_wind", "specific_humidity")}


def rms(field):
    return float(np.sqrt(np.mean(np.asarray(field) ** 2)))


def test_moisture_acts_as_in_the_fortran_core():
    """The change that moisture makes to the flow and the temperature is the Fortran core's."""
    fortran = [run(GFSDynamicalCore, moist) for moist in (0.0, 1.0)]
    jax_core = [run(GFSDynamicsJAX, moist) for moist in (0.0, 1.0)]
    for name in ("air_temperature", "eastward_wind", "northward_wind"):
        effect = fortran[1][name] - fortran[0][name]
        error = (jax_core[1][name] - jax_core[0][name]) - effect
        print(f"{name}: moisture effect {rms(effect):.3e}, error {rms(error):.3e}, "
              f"moist difference {rms(jax_core[1][name] - fortran[1][name]):.3e}, "
              f"dry difference {rms(jax_core[0][name] - fortran[0][name]):.3e}")
        assert rms(error) < 0.01 * rms(effect), name


def raw_state(core, state):
    raw = get_numpy_arrays_with_properties(state, core.input_properties)
    raw["tracers"] = core._tracer_packer.pack(state)
    return raw


def test_humidity_tendency_does_not_change_the_temperature():
    """Air at rest, uniform but for the humidity profile: evaporation adds vapour, not heat."""
    core = GFSDynamicsJAX()
    state = climt.get_default_state(
        [core], grid_state=climt.get_grid(nx=2 * NLAT - 1, ny=NLAT, nz=NLEV))
    state["air_temperature"].values[:] = 280.0
    state["specific_humidity"].values[:] = 0.008
    raw = raw_state(core, state)
    setup, spec = gfs_setup(raw, STEP.total_seconds())
    moistening = np.zeros(raw["air_temperature"].shape)
    moistening[0] = 2e-7                    # 0.12 g/kg in the step; 0.02 K if it counted as heat
    _, out = gfs_step(spec, raw, {"specific_humidity": moistening}, setup)
    np.testing.assert_allclose(np.asarray(out["specific_humidity"][0]), 0.008 + 1.2e-4, rtol=1e-3)
    np.testing.assert_allclose(np.asarray(out["air_temperature"][0]), 280.0, rtol=0, atol=2e-4)


def test_spectral_state_carries_the_virtual_temperature():
    core = GFSDynamicsJAX()
    raw = raw_state(core, make_state(core, 1.0))
    setup, spec = gfs_setup(raw, STEP.total_seconds())
    grid, _ = spectral_to_grid(spec, setup.trans_config)
    virtual = np.asarray(raw["air_temperature"]) * (1.0 + setup.fvirt * np.asarray(raw["tracers"][0]))
    np.testing.assert_allclose(np.asarray(grid.temperature.real), virtual, atol=1e-2)


def test_moist_restart_from_grid_fields():
    """spectral_state_from_grid gives the carried state back when the air is moist."""
    core = GFSDynamicsJAX()
    out = raw_state(core, make_state(core, 1.0))
    setup, spec = gfs_setup(out, STEP.total_seconds())
    for _ in range(3):
        spec, out = gfs_step(spec, out, {}, setup)
    rebuilt = spectral_state_from_grid(out, setup)
    expected = np.asarray(spec.temperature)
    np.testing.assert_allclose(np.asarray(rebuilt.temperature), expected, rtol=0,
                               atol=1e-10 * np.abs(expected).max())
