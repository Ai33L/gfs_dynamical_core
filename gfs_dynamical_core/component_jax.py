import jax
import jax.numpy as jnp
import numpy as np
from sympl import (
    TendencyStepper,
    get_constant,
    get_tracer_input_properties,
    get_tracer_names,
    ImplicitTendencyComponentComposite,
    get_numpy_arrays_with_properties,
    restore_data_arrays_with_properties,
)

from ._property_utils import GFSError, get_valid_properties
from .topography import TopographyFilter, DEFAULT_FACTOR_AT_TRUNCATION
from .jax.pure_step import (
    _grid_to_initial_spectral,
    _step_with_phys_tends,
    gfs_setup,
    gfs_step,
)
from .jax.stepper import (
    PhysicsTendencies,
    advance,
    advance_with_tendencies,
)


class GFSDynamicsJAX(TendencyStepper):
    """
    JAX-based implementation of the GFS dynamical core (component-driven).
    """

    uses_tracers = True
    tracer_dims = ("tracer", "mid_levels", "lat", "lon")
    prepend_tracers = (("specific_humidity", "kg/kg"),)

    # base (dynamics-only) property dicts; merged with component props in __init__
    _gfs_input_properties = {
        "air_temperature": {"units": "K", "dims": ["mid_levels", "lat", "lon"]},
        "eastward_wind": {"units": "m s^-1", "dims": ["mid_levels", "lat", "lon"]},
        "northward_wind": {"units": "m s^-1", "dims": ["mid_levels", "lat", "lon"]},
        "surface_air_pressure": {"units": "Pa", "dims": ["lat", "lon"]},
        "surface_geopotential": {"units": "m^2 s^-2", "dims": ["lat", "lon"]},
        "atmosphere_hybrid_sigma_pressure_a_coordinate_on_interface_levels": {
            "units": "dimensionless",
            "dims": ["interface_levels"],
            "alias": "a_coord",
        },
        "atmosphere_hybrid_sigma_pressure_b_coordinate_on_interface_levels": {
            "units": "dimensionless",
            "dims": ["interface_levels"],
            "alias": "b_coord",
        },
        "air_pressure": {"units": "Pa", "dims": ["mid_levels", "lat", "lon"]},
    }

    _gfs_output_properties = {
        "air_temperature": {"units": "K", "dims": ["mid_levels", "lat", "lon"]},
        "eastward_wind": {"units": "m s^-1", "dims": ["mid_levels", "lat", "lon"]},
        "northward_wind": {"units": "m s^-1", "dims": ["mid_levels", "lat", "lon"]},
        "surface_air_pressure": {"units": "Pa", "dims": ["lat", "lon"]},
        "air_pressure": {"units": "Pa", "dims": ["mid_levels", "lat", "lon"]},
        "air_pressure_on_interface_levels": {
            "units": "Pa",
            "dims": ["interface_levels", "lat", "lon"],
        },
    }

    _gfs_diagnostic_properties = {}

    # Override TendencyStepper's abstract/computed properties so these can be
    # set as plain instance attributes in __init__ (mirrors GFSDynamicalCore
    # in component.py). Class-level values default to the base (no extra
    # components) property dicts so that climt.get_default_state([cls], ...)
    # works even when called with the class itself (not yet instantiated) —
    # matches the convention used by climt TendencyComponents such as
    # HeldSuarez, which expose input_properties as a class attribute.
    # __init__ overwrites these with per-instance dicts merged with whatever
    # tendency_component_list was passed in.
    input_properties = _gfs_input_properties
    output_properties = _gfs_output_properties
    diagnostic_properties = _gfs_diagnostic_properties

    @property
    def spectral_names(self):
        return (
            "eastward_wind",
            "northward_wind",
            "air_temperature",
            "surface_air_pressure",
        ) + get_tracer_names()

    def __init__(
        self,
        tendency_component_list=None,
        adiabatic=False,
        zero_negative_moisture=True,
        topography_filter_factor=DEFAULT_FACTOR_AT_TRUNCATION,
        number_of_damped_levels=0,
        damping_timescale=2.0 * 86400,
        **kwargs,
    ):
        tendency_component_list = tendency_component_list or []
        self._tendency_component = ImplicitTendencyComponentComposite(
            *tendency_component_list
        )
        bad = set(
            self._tendency_component.diagnostic_properties.keys()
        ).intersection(self.spectral_names)
        if bad:
            raise GFSError(
                "Components may not emit {} as diagnostics; these are stepped "
                "spectrally.".format(bad)
            )

        self.input_properties = dict(self._gfs_input_properties)
        self.output_properties = dict(self._gfs_output_properties)
        self.diagnostic_properties = dict(self._gfs_diagnostic_properties)

        super().__init__(**kwargs)

        self.input_properties.update(
            get_valid_properties(
                self._gfs_input_properties,
                self._tendency_component.input_properties,
                "input",
            )
        )
        self.output_properties.update(
            get_valid_properties(
                self._gfs_output_properties,
                self._tendency_component.tendency_properties,
                "output",
            )
        )
        self.diagnostic_properties.update(
            get_valid_properties(
                self._gfs_diagnostic_properties,
                self._tendency_component.diagnostic_properties,
                "diagnostic",
            )
        )

        self.adiabatic = adiabatic
        self._zero_negative_moisture = zero_negative_moisture
        self.number_of_damped_levels = number_of_damped_levels
        self.damping_timescale = damping_timescale
        # ---- existing jnp-pipeline state (unchanged) ----
        self._setup = None
        self.dyn_config = None
        self.trans_config = None
        self.stepper_config = None
        self._phis_grads = None
        # Hoskins (1980) filter of nonzero surface geopotential, applied once
        # at the model truncation L - 1; None turns it off.
        self._topography_filter = TopographyFilter(topography_filter_factor)
        self._latitudes = None
        # Dry-mass fixer state (computed once from the initial state).
        # Not used when adiabatic=True (matches Fortran run.f90 line 330).
        self._gauss_weights = None
        self._pdryini = None

        # JIT-compile the stepper. All config dataclasses are flax structs
        # (static fields marked pytree_node=False), so they trace cleanly.
        # First call compiles (~30 s); subsequent steps run fully fused.
        self._jit_advance = jax.jit(advance)
        # Pure-function variant that also applies a time-split physics
        # increment (grid-space PhysicsTendencies -> spectral) inside the
        # same jit trace. Used whenever self._phys_tendencies is set.
        self._jit_advance_t = jax.jit(advance_with_tendencies)
        self._jit_gfs_step = jax.jit(gfs_step)
        self._jit_step_phys = jax.jit(_step_with_phys_tends)
        # Cached spectral state: only do grid_to_spectral once (for the
        # initial condition).  After that, advance directly in spectral
        # space to avoid repeated grid→spectral→grid round-trip errors.
        self._spec_state = None
        # Optional physics tendencies (numpy/jnp grid arrays), applied
        # time-split after the dynamics step — mirrors Fortran run.f90's
        # getphytend adjustment and the wrapper's assign_tendencies path.
        self._phys_tendencies = None

    def _fvirt(self):
        """(1 - Rd/Rv) / (Rd/Rv) — virtual-temperature moisture coefficient."""
        rd = get_constant("gas_constant_of_dry_air", "J kg^-1 K^-1")
        rv = get_constant("gas_constant_of_vapor_phase", "J kg^-1 K^-1")
        return (1 - rd / rv) / (rd / rv)

    def set_physics_tendencies(self, u_tend=None, v_tend=None, t_tend=None):
        """Set grid-space physics tendencies (e.g. Held-Suarez forcing) to be
        applied as a time-split adjustment after the next dynamics step.

        Arrays must be (n_lev, n_lat, n_lon) bottom-to-top, SI units
        (m s^-2 for winds, K s^-1 for temperature). Call with no arguments
        to clear. Mirrors Fortran: tendencies are computed from the state
        at the START of the step and applied AFTER dynamics as
        ``x += dt * tendency`` (run.f90 physics block).
        """
        if u_tend is None and v_tend is None and t_tend is None:
            self._phys_tendencies = None
        else:
            u_t = jnp.asarray(u_tend)
            v_t = jnp.asarray(v_tend)
            t_t = jnp.asarray(t_tend)
            n_lev, n_lat, n_lon = t_t.shape
            # Number of tracers must match the dynamical core's tracer stack
            # (always >= 1: specific_humidity is prepended). Zero tendency
            # for all of them since this legacy path only forces u/v/T.
            n_tracers = len(self._tracer_packer.tracer_names)
            self._phys_tendencies = PhysicsTendencies(
                u=u_t,
                v=v_t,
                virtual_temperature=t_t,
                log_surface_pressure=jnp.zeros((n_lat, n_lon)),
                tracers=jnp.zeros((n_tracers, n_lev, n_lat, n_lon)),
            )

    def __call__(self, state, timestep):
        """Fortran-style, component-driven step: gather physics tendencies
        from ``self._tendency_component`` and route them through the pure
        ``advance_with_tendencies`` alongside the dynamics step.

        Mirrors ``GFSDynamicalCore.__call__`` in component.py, simplified
        since JAX handles its own internal sub-stepping (no air_pressure
        consistency assertions needed here).
        """
        raw_state = get_numpy_arrays_with_properties(state, self.input_properties)
        raw_state["tracers"] = self._tracer_packer.pack(state)
        raw_state["time"] = state["time"]

        tendencies, diagnostics = self._tendency_component(state, timestep)
        for name, value in tendencies.items():
            if name in self.input_properties:
                tendencies[name] = value.to_units(
                    self.input_properties[name]["units"] + " s^-1"
                )

        raw_diag, raw_new = self.array_call(
            raw_state, timestep, prognostic_tendencies=tendencies
        )

        new_state = self._tracer_packer.unpack(raw_new.pop("tracers"), state)
        new_state.update(
            restore_data_arrays_with_properties(
                raw_new, self._gfs_output_properties, state, self._gfs_input_properties,
                ignore_missing=True,
            )
        )
        diagnostics.update(
            restore_data_arrays_with_properties(
                raw_diag, self.diagnostic_properties, state, self.input_properties,
                ignore_missing=True,
            )
        )
        # As in GFSDynamicalCore: quantities the core does not step (not its own
        # outputs, not a packed tracer) get a forward-Euler update from their
        # physics tendency; the core already applied the rest inside the step.
        stepped = set(self._gfs_output_properties) | set(self._tracer_packer.tracer_names)
        for name in set(tendencies).difference(stepped):
            new_state[name] = state[name] + tendencies[name] * timestep.total_seconds()
        for key in state.keys():
            if key not in new_state:
                new_state[key] = state[key]
        return diagnostics, new_state

    def array_call(self, state, timestep, prognostic_tendencies=None):
        prognostic_tendencies = prognostic_tendencies or {}
        dt = timestep.total_seconds()

        if self._setup is None:
            options = {
                "adiabatic": self.adiabatic,
                "zero_negative_moisture": self._zero_negative_moisture,
                "topography_filter_factor": (
                    self._topography_filter.factor_at_truncation
                ),
                "tracer_names": tuple(self._tracer_packer.tracer_names),
                "number_of_damped_levels": self.number_of_damped_levels,
                "damping_timescale": self.damping_timescale,
            }
            self._setup, spec_init = gfs_setup(state, dt, options)
            self.dyn_config = self._setup.dyn_config
            self.trans_config = self._setup.trans_config
            self.stepper_config = self._setup.stepper_config
            self._phis_grads = self._setup.phis_grads
            self._latitudes = self._setup.latitudes
            self._gauss_weights = self._setup.gauss_weights
            self._pdryini = self._setup.pdryini
            if self._spec_state is None:
                self._spec_state = spec_init

        if self._spec_state is None:
            self._spec_state = _grid_to_initial_spectral(
                state, self._setup.trans_config
            )

        spec_orig = self._spec_state

        if prognostic_tendencies:
            tend_names = {
                "eastward_wind",
                "northward_wind",
                "air_temperature",
                "surface_air_pressure",
                *self._setup.tracer_names,
            }
            tracer_props = get_tracer_input_properties(
                self.prepend_tracers, self.tracer_dims
            )
            raw_tends = {}
            for name in tend_names:
                if name in prognostic_tendencies:
                    if name in self._gfs_input_properties:
                        props = self._gfs_input_properties[name]
                    elif name in tracer_props:
                        props = tracer_props[name]
                    else:
                        raise KeyError(
                            f"Unknown target units/dims for tendency {name!r}"
                        )
                    arr = (
                        prognostic_tendencies[name]
                        .to_units(props["units"] + " s^-1")
                        .transpose(*props["dims"])
                        .values
                    )
                    raw_tends[name] = jnp.asarray(np.ascontiguousarray(arr))
            jax_grid = {
                "air_temperature": jnp.asarray(state["air_temperature"]),
                "surface_air_pressure": jnp.asarray(state["surface_air_pressure"]),
                "tracers": jnp.asarray(state["tracers"]),
            }
            spec_final, raw_out = self._jit_gfs_step(
                spec_orig, jax_grid, raw_tends, self._setup
            )
        elif self._phys_tendencies is not None:
            # Legacy set_physics_tendencies path (plain virtual_temperature,
            # no moisture virtual-T conversion).
            spec_final, raw_out = self._jit_step_phys(
                spec_orig, self._phys_tendencies, self._setup
            )
        else:
            jax_grid = {
                "air_temperature": jnp.asarray(state["air_temperature"]),
                "surface_air_pressure": jnp.asarray(state["surface_air_pressure"]),
                "tracers": jnp.asarray(state["tracers"]),
            }
            spec_final, raw_out = self._jit_gfs_step(
                spec_orig, jax_grid, {}, self._setup
            )

        # Cache the (possibly moisture-clipped) spectral state for the next
        # call so we never re-do grid→spectral for the dynamics fields.
        self._spec_state = spec_final

        return {}, {k: jax.device_get(v) for k, v in raw_out.items()}
