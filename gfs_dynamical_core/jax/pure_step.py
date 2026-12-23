from typing import NamedTuple, Optional

import jax
import jax.numpy as jnp
import numpy as np
from sympl import get_constant

from .._property_utils import top_of_model_pressure
from ..topography import DEFAULT_FACTOR_AT_TRUNCATION, TopographyFilter
from .dynamics import DynamicsConfig, compute_pressure_diagnostics
from .states import GridState, SpectralState
from .stepper import (
    PhysicsTendencies,
    StepperConfig,
    advance_with_tendencies,
    init_diffusion_operators,
    init_semi_implicit_matrices,
)
from .transforms import (
    TransformConfig,
    enforce_triangular_truncation,
    get_gaussian_latitudes,
    grid_to_spectral,
    prebuild_kernels,
    s2_forward,
    s2_inverse,
    spectral_to_grid,
)


@jax.tree_util.register_pytree_node_class
class GFSSetup(NamedTuple):
    """Static and precomputed configuration produced by :func:`gfs_setup`."""

    dyn_config: DynamicsConfig
    trans_config: TransformConfig
    stepper_config: StepperConfig
    phis_grads: tuple[jnp.ndarray, jnp.ndarray]
    latitudes: jnp.ndarray
    gauss_weights: Optional[jnp.ndarray]
    pdryini: Optional[float]
    fvirt: float
    zero_negative_moisture: bool
    tracer_names: tuple[str, ...]

    def tree_flatten(self):
        children = (
            self.dyn_config,
            self.trans_config,
            self.stepper_config,
            self.phis_grads,
            self.latitudes,
            self.gauss_weights,
            self.pdryini,
            self.fvirt,
        )
        aux_data = (self.zero_negative_moisture, self.tracer_names)
        return children, aux_data

    @classmethod
    def tree_unflatten(cls, aux_data, children):
        zero_negative_moisture, tracer_names = aux_data
        return cls(*children, zero_negative_moisture, tracer_names)


def _fvirt(rd: float, rv: float) -> float:
    """(1 - Rd/Rv) / (Rd/Rv) — virtual-temperature moisture coefficient."""
    return (1.0 - rd / rv) / (rd / rv)


def _virtual_factor(tracers: jnp.ndarray, fvirt: float) -> jnp.ndarray | float:
    """T_v / T = 1 + fvirt q, with tracer 0 the specific humidity."""
    return 1 + fvirt * tracers[0] if tracers.shape[0] else 1.0


def _grid_to_initial_spectral(
    grid: dict[str, np.ndarray], trans_config: TransformConfig, fvirt: float
) -> SpectralState:
    """Spectral state of grid fields. Its temperature is the virtual temperature,
    the variable the dynamics step (as in the Fortran core)."""
    u = jnp.asarray(grid["eastward_wind"])
    v = jnp.asarray(grid["northward_wind"])
    temp = jnp.asarray(grid["air_temperature"])
    ps = jnp.asarray(grid["surface_air_pressure"])
    tracers = jnp.asarray(grid["tracers"])
    grid_orig = GridState(
        u=u,
        v=v,
        temperature=temp * _virtual_factor(tracers, fvirt),
        vorticity=jnp.zeros_like(u),
        divergence=jnp.zeros_like(u),
        log_surface_pressure=jnp.log(ps),
        tracers=tracers,
    )
    return grid_to_spectral(grid_orig, trans_config)


def gfs_setup(
    grid: dict[str, np.ndarray],
    timestep_seconds: float,
    options: Optional[dict] = None,
) -> tuple[GFSSetup, SpectralState]:
    """Build the precomputed GFS configuration and initial spectral state.

    Parameters
    ----------
    grid : dict[str, np.ndarray]
        Initial grid fields in the component's input units and dims
        (``eastward_wind``, ``northward_wind``, ``air_temperature``,
        ``surface_air_pressure``, ``surface_geopotential``, ``a_coord``,
        ``b_coord``, ``tracers`` with tracer 0 as ``specific_humidity``).
    timestep_seconds : float
        Model timestep in seconds.
    options : dict, optional
        Recognised keys:
        - ``adiabatic`` (bool, default ``False``)
        - ``zero_negative_moisture`` (bool, default ``True``)
        - ``topography_filter_factor`` (float or ``None``, default
          ``DEFAULT_FACTOR_AT_TRUNCATION``)
        - ``tracer_names`` (sequence of str, default ``("specific_humidity",)``)
        - ``number_of_damped_levels`` (int, default ``0``)
        - ``damping_timescale`` (float, seconds, default ``2.0 * 86400``)
    """
    options = options or {}
    adiabatic = options.get("adiabatic", False)
    zero_negative_moisture = options.get("zero_negative_moisture", True)
    topography_filter_factor = options.get(
        "topography_filter_factor", DEFAULT_FACTOR_AT_TRUNCATION
    )
    tracer_names = tuple(options.get("tracer_names", ("specific_humidity",)))
    number_of_damped_levels = options.get("number_of_damped_levels", 0)
    damping_timescale = options.get("damping_timescale", 2.0 * 86400)

    temp = jnp.asarray(grid["air_temperature"])
    ps = jnp.asarray(grid["surface_air_pressure"])
    tracers = jnp.asarray(grid["tracers"])
    if tracers.shape[0] != len(tracer_names):
        raise ValueError(
            f"Expected {len(tracer_names)} tracers matching tracer_names "
            f"{tracer_names}, got {tracers.shape[0]}"
        )
    phis = jnp.asarray(grid["surface_geopotential"])
    ak_jnp = jnp.asarray(grid["a_coord"])
    bk_jnp = jnp.asarray(grid["b_coord"])

    n_lev, n_lat, n_lon = temp.shape
    dt = float(timestep_seconds)

    # dbk = bk_below - bk_above (bottom-to-top: [1.0 (surf), ..., 0.0 (toa)])
    dbk = bk_jnp[:-1] - bk_jnp[1:]
    # ck[k] = ak_below*bk_above - ak_above*bk_below (bottom-to-top sign convention)
    ck = ak_jnp[:-1] * bk_jnp[1:] - ak_jnp[1:] * bk_jnp[:-1]

    rd = get_constant("gas_constant_of_dry_air", "J kg^-1 K^-1")
    rv = get_constant("gas_constant_of_vapor_phase", "J kg^-1 K^-1")
    cp = get_constant(
        "heat_capacity_of_dry_air_at_constant_pressure", "J kg^-1 K^-1"
    )
    cvap = get_constant("heat_capacity_of_vapor_phase", "J kg^-1 K^-1")
    radius = get_constant("planetary_radius", "m")
    omega = get_constant("planetary_rotation_rate", "s^-1")
    g = get_constant("gravitational_acceleration", "m s^-2")

    dyn_config = DynamicsConfig(
        ak=ak_jnp,
        bk=bk_jnp,
        ck=ck,
        dbk=dbk,
        rk=rd / cp,
        toa_pressure=top_of_model_pressure(
            np.asarray(grid["a_coord"]), np.asarray(grid["b_coord"])
        ),
        radius=radius,
        omega=omega,
        g=g,
        rd=rd,
        rv=rv,
        cp=cp,
        cvap=cvap,
    )

    # For GL sampling: n_lat = L, n_lon = 2*L - 1.
    L = n_lat
    trans_config = TransformConfig(L=L, sampling="gl", radius=dyn_config.radius)
    # Build precompute transform kernels eagerly — kernel construction is not
    # jit-traceable.
    prebuild_kernels(L, "gl")

    _default_sc = StepperConfig(dt=dt)
    si_matrices = init_semi_implicit_matrices(
        dyn_config,
        trans_config,
        dt,
        aa22=_default_sc.aa22,
        aa33=_default_sc.aa33,
        bb4=_default_sc.bb4,
    )
    diff_ops = init_diffusion_operators(
        dyn_config,
        trans_config,
        dt,
        number_of_damped_levels=number_of_damped_levels,
        damping_timescale=damping_timescale,
    )
    stepper_config = StepperConfig(
        dt=dt,
        explicit=False,
        amhyb=si_matrices["amhyb"],
        bmhyb=si_matrices["bmhyb"],
        tor_hyb=si_matrices["tor_hyb"],
        svhyb=si_matrices["svhyb"],
        d_hyb_m=si_matrices["d_hyb_m"],
        disspec=diff_ops["disspec"],
        diff_prof=diff_ops["diff_prof"],
        dmp_prof=diff_ops["dmp_prof"],
    )

    fvirt = _fvirt(rd, rv)
    spec_state = _grid_to_initial_spectral(grid, trans_config, fvirt)

    # Surface geopotential gradients on the native grid (static topography).
    sampling = trans_config.sampling
    topo_filter = TopographyFilter(topography_filter_factor)
    phis_filtered = jnp.asarray(topo_filter(np.asarray(phis), L - 1))
    phis_lm = s2_forward(phis_filtered, L, sampling)
    l_arr = jnp.arange(L)
    l_factor = jnp.sqrt(l_arr * (l_arr + 1))
    F1_phis_lm = -l_factor[:, None] * phis_lm
    f_phis_spin1 = s2_inverse(F1_phis_lm, L, sampling, spin=1)
    dphisdx = f_phis_spin1.imag / dyn_config.radius
    dphisdy = -f_phis_spin1.real / dyn_config.radius
    phis_grads = (dphisdx, dphisdy)

    latitudes = get_gaussian_latitudes(L)

    if not adiabatic:
        _, raw_weights = np.polynomial.legendre.leggauss(L)
        gauss_weights = jnp.array(raw_weights / 2.0)
        lnps_grid = jnp.log(ps)
        press_diag_init = compute_pressure_diagnostics(lnps_grid, dyn_config)
        q_init = (
            tracers[0] if tracers.shape[0] else jnp.zeros((n_lev, n_lat, n_lon))
        )
        pwat_init = jnp.sum(q_init * press_diag_init.dp, axis=0) / g
        w = gauss_weights[:, None]
        pmean_init = float(jnp.sum(w * ps) / n_lon)
        pwat_global_init = float(jnp.sum(w * pwat_init) / n_lon)
        pdryini = pmean_init - g * pwat_global_init
    else:
        gauss_weights = None
        pdryini = None

    setup = GFSSetup(
        dyn_config=dyn_config,
        trans_config=trans_config,
        stepper_config=stepper_config,
        phis_grads=phis_grads,
        latitudes=latitudes,
        gauss_weights=gauss_weights,
        pdryini=pdryini,
        fvirt=fvirt,
        zero_negative_moisture=bool(zero_negative_moisture),
        tracer_names=tracer_names,
    )
    return setup, spec_state


def spectral_state_from_grid(
    grid: dict[str, jnp.ndarray], setup: GFSSetup
) -> SpectralState:
    """The spectral state of grid fields, for restarting a run from them.

    ``grid`` holds ``eastward_wind``, ``northward_wind``, ``air_temperature``,
    ``surface_air_pressure`` and ``tracers`` in the component's input units and
    dims (the keys :func:`gfs_setup` takes and :func:`gfs_step` returns). The
    spectral state carries a single time level, so a run continued from
    ``spectral_state_from_grid(out, setup)`` matches one continued from the
    carried state to round-off. Jittable and differentiable.
    """
    return _grid_to_initial_spectral(grid, setup.trans_config, setup.fvirt)


def _real(arr: jnp.ndarray) -> jnp.ndarray:
    return arr.real if jnp.iscomplexobj(arr) else arr


def _build_physics_tendencies(
    grid: dict[str, jnp.ndarray],
    tendencies: dict[str, jnp.ndarray],
    setup: GFSSetup,
) -> Optional[PhysicsTendencies]:
    if not tendencies:
        return None

    temp = jnp.asarray(grid["air_temperature"])
    ps = jnp.asarray(grid["surface_air_pressure"])
    tracers = jnp.asarray(grid["tracers"])
    n_lev, n_lat, n_lon = temp.shape
    n_tracers = tracers.shape[0]
    q = tracers[0] if n_tracers else jnp.zeros((n_lev, n_lat, n_lon))

    def _tend_or_zero(name, shape):
        if name in tendencies:
            return jnp.asarray(tendencies[name])
        return jnp.zeros(shape)

    u_t = _tend_or_zero("eastward_wind", (n_lev, n_lat, n_lon))
    v_t = _tend_or_zero("northward_wind", (n_lev, n_lat, n_lon))
    t_t = _tend_or_zero("air_temperature", (n_lev, n_lat, n_lon))
    ps_t = _tend_or_zero("surface_air_pressure", (n_lat, n_lon))
    tracer_t = (
        jnp.stack(
            [
                _tend_or_zero(name, (n_lev, n_lat, n_lon))
                for name in setup.tracer_names
            ],
            axis=0,
        )
        if n_tracers
        else jnp.zeros((0, n_lev, n_lat, n_lon))
    )
    q_t = tracer_t[0] if n_tracers else jnp.zeros((n_lev, n_lat, n_lon))

    fvirt = setup.fvirt
    t_virt = temp * (1 + fvirt * q)
    virtual_temp_tend = t_t * (1 + fvirt * q) + fvirt * t_virt * q_t
    lnps_tend = ps_t / ps

    return PhysicsTendencies(
        u=u_t,
        v=v_t,
        virtual_temperature=virtual_temp_tend,
        log_surface_pressure=lnps_tend,
        tracers=tracer_t,
    )


def _step_with_phys_tends(
    spec_state: SpectralState,
    phys_tends: Optional[PhysicsTendencies],
    setup: GFSSetup,
) -> tuple[SpectralState, dict[str, jnp.ndarray]]:
    spec_final = advance_with_tendencies(
        spec_state,
        phys_tends,
        setup.phis_grads,
        setup.dyn_config,
        setup.trans_config,
        setup.stepper_config,
        setup.latitudes,
        setup.gauss_weights,
        setup.pdryini,
    )

    grid_final, _ = spectral_to_grid(spec_final, setup.trans_config)

    if setup.zero_negative_moisture and grid_final.tracers.shape[0] > 0:
        q0_clipped = jnp.maximum(grid_final.tracers[0].real, 0.0)
        grid_final = grid_final.replace(
            tracers=grid_final.tracers.at[0].set(q0_clipped)
        )
        L = setup.trans_config.L
        sampling = setup.trans_config.sampling
        T = setup.trans_config.truncation
        q0_spec = enforce_triangular_truncation(
            jax.vmap(lambda f: s2_forward(f, L, sampling))(q0_clipped), L, T
        )
        spec_final = spec_final.replace(
            tracers=spec_final.tracers.at[0].set(q0_spec)
        )

    log_ps = _real(grid_final.log_surface_pressure)
    pd = compute_pressure_diagnostics(log_ps, setup.dyn_config)
    tracers_out = _real(grid_final.tracers)

    out = {
        # the spectral state carries virtual temperature
        "air_temperature": _real(grid_final.temperature)
        / _virtual_factor(tracers_out, setup.fvirt),
        "eastward_wind": _real(grid_final.u),
        "northward_wind": _real(grid_final.v),
        "surface_air_pressure": jnp.exp(log_ps),
        "specific_humidity": tracers_out[0],
        "tracers": tracers_out,
        "air_pressure": _real(pd.prs),
        # pd.pk is already bottom-to-top (surface at index 0, TOA at -1),
        # matching climt.get_grid and Fortran component.py output after its
        # flip back from Fortran top-to-bottom order.
        "air_pressure_on_interface_levels": _real(pd.pk),
    }
    return spec_final, out


def gfs_step(
    spec_state: SpectralState,
    grid: dict[str, jnp.ndarray],
    tendencies: dict[str, jnp.ndarray],
    setup: GFSSetup,
) -> tuple[SpectralState, dict[str, jnp.ndarray]]:
    """Advance the spectral state by one pure, jittable GFS timestep.

    Parameters
    ----------
    spec_state : SpectralState
        Current spectral state.
    grid : dict[str, jnp.ndarray]
        Current grid fields containing at least ``air_temperature``,
        ``surface_air_pressure``, and ``tracers`` (tracer 0 is
        ``specific_humidity``). Pass only JAX/numpy array values when calling
        under ``jax.jit``.
    tendencies : dict[str, jnp.ndarray]
        Physics tendencies keyed by state name (``eastward_wind``,
        ``northward_wind``, ``air_temperature``, ``surface_air_pressure``,
        and names in ``setup.tracer_names``) in component units per second.
        Missing keys default to zero.
    setup : GFSSetup
        Configuration returned by :func:`gfs_setup`.
    """
    phys_tends = _build_physics_tendencies(grid, tendencies, setup)
    return _step_with_phys_tends(spec_state, phys_tends, setup)
