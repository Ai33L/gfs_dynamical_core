"""A registered tracer must be advected even when a physics component returns a tendency for it."""
import gc
import os
os.environ.setdefault("JAX_PLATFORMS", "cpu")
from datetime import timedelta

import numpy as np
import pytest
from sympl import Stepper, TimeDifferencingWrapper, register_tracer
from sympl._core.tracers import reset_packers, reset_tracers
import climt
from gfs_dynamical_core import GFSDynamicalCore
from gfs_dynamical_core.component_jax import GFSDynamicsJAX

DYCORES = [GFSDynamicalCore, GFSDynamicsJAX]

NAME = "cloud_liquid_water_mixing_ratio"

pytestmark = pytest.mark.skipif(
    NAME not in climt._core.initialization.default_values,
    reason="this climt (0.31.0 or older) does not register {}".format(NAME),
)


class Warm(Stepper):
    """Raises surface_temperature, which no dycore steps, by 1 K a step."""
    input_properties = {"surface_temperature": {"dims": ["lat", "lon"], "units": "degK"}}
    output_properties = {"surface_temperature": {"units": "degK"}}
    diagnostic_properties = {}

    def array_call(self, state, timestep):
        return {}, {"surface_temperature": state["surface_temperature"] + 1.0}


class Increment(Stepper):
    """Adds `amount` kg/kg to the tracer each step (0: returns it unchanged)."""
    # explicit dims: GFSDynamicsJAX rejects '*' for a tracer it also declares
    input_properties = {NAME: {"dims": ["mid_levels", "lat", "lon"], "units": "kg/kg"}}
    output_properties = {NAME: {"units": "kg/kg"}}
    diagnostic_properties = {}

    def __init__(self, amount=0.0):
        self.amount = amount
        super().__init__()

    def array_call(self, state, timestep):
        return {}, {NAME: state[NAME] + self.amount}


def run(dycore_class, components, steps=12, out=NAME):
    # The Fortran core is one per process, and a GFSDynamicalCore shuts it down when
    # garbage collected: free earlier instances before building a new one.
    gc.collect()
    reset_tracers()
    reset_packers()
    register_tracer(NAME, "kg/kg")
    dycore = dycore_class(components)
    # the JAX core runs on s2fft's Gauss-Legendre grid: nx = 2 L - 1 for ny = L
    nx = 31 if dycore_class is GFSDynamicsJAX else 32
    state = climt.get_default_state([dycore] + list(components),
                                    grid_state=climt.get_grid(nx=nx, ny=16, nz=10))
    lon = state["longitude"].values
    state["eastward_wind"].values[:] = 20.0
    state[NAME].values[:] = (1e-3 * np.exp(-(((lon - 180.0) / 30.0) ** 2)))[None]
    for _ in range(steps):
        _, new = dycore(state, timedelta(minutes=10))
        state.update(new)
    return state[out].values.copy()


@pytest.fixture(autouse=True)
def _clean_tracers():
    yield
    reset_tracers()
    reset_packers()


@pytest.mark.parametrize("dycore_class", DYCORES)
def test_tracer_advected_when_physics_returns_zero_tendency(dycore_class):
    alone = run(dycore_class, [])
    with_physics = run(dycore_class, [TimeDifferencingWrapper(Increment(0.0))])
    assert np.abs(alone - run(dycore_class, [])).max() == 0.0     # the run is deterministic
    assert np.abs(alone - run(dycore_class, [], steps=0)).max() > 1e-5   # and it advects
    np.testing.assert_allclose(with_physics, alone, rtol=0, atol=1e-12)


@pytest.mark.parametrize("dycore_class", DYCORES)
def test_tracer_increment_added_to_advected_tracer(dycore_class):
    alone = run(dycore_class, [])
    with_physics = run(dycore_class, [TimeDifferencingWrapper(Increment(1e-6))], steps=12)
    # the dycore applies a constant increment once per step on top of the advection
    np.testing.assert_allclose(with_physics - alone, 12 * 1e-6, rtol=0, atol=1e-9)


@pytest.mark.parametrize("dycore_class", DYCORES)
def test_tendency_of_quantity_the_dycore_does_not_step_is_applied(dycore_class):
    start = run(dycore_class, [TimeDifferencingWrapper(Warm())], steps=0, out="surface_temperature")
    warmed = run(dycore_class, [TimeDifferencingWrapper(Warm())], steps=3, out="surface_temperature")
    np.testing.assert_allclose(warmed - start, 3.0, rtol=0, atol=1e-9)
