"""Pure-numpy spherical-harmonic transforms via precomputed Wigner-d kernels.

These reproduce s2fft's precompute transform (the JAX path the dycore uses,
``s2fft.precompute_transforms.spherical.{forward,inverse}_transform_jax``) for
``sampling="gl"``, ``reality=False`` — exactly the configuration
`gfs_dynamical_core.jax.transforms` runs. The transform reduces to a dense
``einsum`` against a precomputed kernel plus a 1-D FFT over longitude, both of
which are numpy-native (and available in Pyodide).

`bake_kernel` is an *offline* build step: it imports s2fft to construct the
kernel, which is then serialized and shipped. The runtime functions
(`s2_forward_np`, `s2_inverse_np`) take the kernel as data and import neither
jax nor s2fft, so this module is safe to import in a numpy-only environment.
"""

from dataclasses import dataclass, field

import numpy as np

from .states import (
    GridGradients,
    GridState,
    SpectralState,
    SpectralTendencies,
)

# The five (spin, forward) kernels the dycore's transforms require
# (mirrors `gfs_dynamical_core.jax.transforms.prebuild_kernels`).
_DYCORE_KERNELS = [(0, True), (0, False), (1, True), (1, False), (-1, True)]


def _kernel_key(spin: int, forward: bool) -> str:
    """Stable, filename-safe key for a (spin, forward) kernel in the .npz."""
    sign = "p" if spin >= 0 else "m"
    return f"k_s{sign}{abs(spin)}_{'fwd' if forward else 'inv'}"


@dataclass
class KernelSet:
    """In-memory bundle of baked transform kernels + grid metadata.

    Carries only numpy arrays and plain metadata, so it is safe to construct
    and use in a numpy-only (Pyodide) runtime.
    """

    L: int
    sampling: str
    kernels: dict  # (spin, forward) -> np.ndarray

    def forward(self, spin: int) -> np.ndarray:
        return self.kernels[(spin, True)]

    def inverse(self, spin: int) -> np.ndarray:
        return self.kernels[(spin, False)]


def get_grid_dimensions(L: int, sampling: str) -> tuple:
    """Returns (n_lat, n_lon) for a given L and sampling (mirrors jax)."""
    if sampling in ("gl", "mw"):
        return L, 2 * L - 1
    elif sampling == "dh":
        return 2 * L, 2 * L
    return L, 2 * L


@dataclass
class TransformConfig:
    """Numpy port of ``jax.transforms.TransformConfig`` + the baked kernels.

    Carries the precomputed `KernelSet` so `spectral_to_grid` needs no s2fft at
    runtime. Grid dims are derived from L and sampling, as in the JAX version.
    """

    L: int
    kernels: "KernelSet"
    sampling: str = "gl"
    ntrunc: int = None
    radius: float = 6371000.0

    @property
    def truncation(self) -> int:
        if self.ntrunc is not None:
            return self.ntrunc
        return int(self.n_lon / 3 - 2)

    @property
    def n_lat(self) -> int:
        return get_grid_dimensions(self.L, self.sampling)[0]

    @property
    def n_lon(self) -> int:
        return get_grid_dimensions(self.L, self.sampling)[1]


def get_gaussian_latitudes(L: int) -> np.ndarray:
    """Gaussian quadrature latitudes (radians), north-to-south — matches
    ``jax.transforms.get_gaussian_latitudes`` and s2fft GL row order."""
    cos_theta, _ = np.polynomial.legendre.leggauss(L)
    thetas = np.flip(np.arccos(cos_theta))
    return np.pi / 2.0 - thetas


def spectral_to_grid(spec_state: SpectralState, config: TransformConfig):
    """Numpy port of ``jax.transforms.spectral_to_grid``.

    The JAX version vmaps a per-level closure; here the per-level operations are
    fully batched through `s2_inverse_np` (einsum ellipsis handles the leading
    level/tracer axes), so no Python loop is needed. Returns (GridState,
    GridGradients).
    """
    L = config.L
    radius = config.radius
    kinv0 = config.kernels.inverse(0)
    kinv1 = config.kernels.inverse(1)

    l_arr = np.arange(L)
    l_factor = np.sqrt(l_arr * (l_arr + 1))
    inv_l_factor = np.where(l_arr > 0, 1.0 / np.where(l_arr > 0, l_factor, 1.0), 0.0)
    lf = l_factor[:, None]  # (L, 1) broadcasts over (..., L, 2L-1)
    ilf = inv_l_factor[:, None]

    vort = spec_state.vorticity
    div = spec_state.divergence
    temp = spec_state.temperature
    tracers = spec_state.tracers
    lnps_spec = spec_state.log_surface_pressure

    # Scalar fields
    grid_t = s2_inverse_np(temp, kinv0)
    grid_vort = s2_inverse_np(vort, kinv0)
    grid_div = s2_inverse_np(div, kinv0)
    grid_tracers = s2_inverse_np(tracers, kinv0)
    lnps = s2_inverse_np(lnps_spec, kinv0)

    # Vector transform (vort, div -> u, v) via spin-1
    f_spin1 = s2_inverse_np(ilf * (div + 1j * vort) * radius, kinv1, spin=1)
    grid_u = f_spin1.imag
    grid_v = -f_spin1.real

    # Gradients via spin-1 transform of -sqrt(l(l+1)) * flm
    f_t = s2_inverse_np(-lf * temp, kinv1, spin=1)
    grad_t_x = f_t.imag / radius
    grad_t_y = -f_t.real / radius

    f_tr = s2_inverse_np(-lf * tracers, kinv1, spin=1)
    grad_tracers_x = f_tr.imag / radius
    grad_tracers_y = -f_tr.real / radius

    f_lnps = s2_inverse_np(-lf * lnps_spec, kinv1, spin=1)
    grad_lnps_x = f_lnps.imag / radius
    grad_lnps_y = -f_lnps.real / radius

    grid_state = GridState(
        u=grid_u,
        v=grid_v,
        temperature=grid_t,
        vorticity=grid_vort,
        divergence=grid_div,
        log_surface_pressure=lnps,
        tracers=grid_tracers,
    )
    grid_grads = GridGradients(
        d_log_ps_d_lambda=grad_lnps_x,
        d_log_ps_d_phi=grad_lnps_y,
        d_t_d_lambda=grad_t_x,
        d_t_d_phi=grad_t_y,
        d_tracers_d_lambda=grad_tracers_x,
        d_tracers_d_phi=grad_tracers_y,
    )
    return grid_state, grid_grads


def s2_inverse_np(flm, kernel, spin: int = 0):
    """Inverse SHT (spectral -> grid), numpy port of ``inverse_transform_jax``.

    Args:
        flm: spectral coefficients, shape ``(..., L, 2L-1)`` (axes l, m last).
        kernel: Wigner-d kernel from ``bake_kernel(..., forward=False)``,
            shape ``(n_theta, L, 2L-1)``.
        spin: harmonic spin.

    Returns:
        Complex grid field, shape ``(..., n_theta, 2L-1)``.
    """
    ftm = np.einsum("...tlm,...lm->...tm", kernel.astype(np.complex128), flm)
    ftm = ftm * ((-1) ** spin)
    f = np.fft.ifftshift(ftm, axes=-1)
    f = np.fft.ifft(f, axis=-1, norm="forward")
    return f


def grid_to_spectral(grid_state: GridState, config: TransformConfig) -> SpectralState:
    """Numpy port of ``jax.transforms.grid_to_spectral`` (grid state -> spectral).

    Used to build initial conditions. (u, v) -> (vort, div) via the exact
    spin+1/spin-1 forward decomposition; scalars/tracers via spin-0 forward;
    all fields triangularly truncated. Fully batched (no per-level loop).
    """
    L = config.L
    T = config.truncation
    radius = config.radius
    kf0 = config.kernels.forward(0)
    kf1 = config.kernels.forward(1)
    kfm1 = config.kernels.forward(-1)

    l_arr = np.arange(L)
    lf = np.sqrt(l_arr * (l_arr + 1))[:, None]

    flm_temp = s2_forward_np(grid_state.temperature, kf0)
    flm_tracers = s2_forward_np(grid_state.tracers, kf0)
    flm_lnps = s2_forward_np(grid_state.log_surface_pressure, kf0)

    f_plus = -grid_state.v + 1j * grid_state.u  # spin +1
    f_minus = grid_state.v + 1j * grid_state.u  # spin -1
    F1_lm = s2_forward_np(f_plus, kf1, spin=1)
    Fm1_lm = s2_forward_np(f_minus, kfm1, spin=-1)
    result_p = lf * F1_lm / radius  # D + i*zeta
    result_m = lf * Fm1_lm / radius  # D - i*zeta
    flm_div = (result_p + result_m) / 2
    flm_vort = (result_p - result_m) / (2j)

    flm_vort = enforce_triangular_truncation(flm_vort, L, T)
    flm_div = enforce_triangular_truncation(flm_div, L, T)
    flm_temp = enforce_triangular_truncation(flm_temp, L, T)
    flm_lnps = enforce_triangular_truncation(flm_lnps, L, T)
    flm_tracers = enforce_triangular_truncation(flm_tracers, L, T)

    return SpectralState(
        vorticity=flm_vort,
        divergence=flm_div,
        temperature=flm_temp,
        log_surface_pressure=flm_lnps,
        tracers=flm_tracers,
    )


def enforce_triangular_truncation(flm, L, T):
    """Numpy port of ``jax.transforms.enforce_triangular_truncation``.

    Zeros modes with l > T or |m| > T (or |m| > l), then rebuilds negative-m
    coefficients from positive-m via the reality condition
    f_{l,-m} = (-1)^m conj(f_{l,+m}), zeroing Im at m=0 — essential for
    long-term stability (see the JAX docstring).
    """
    l_arr = np.arange(L)
    m_arr = np.arange(-L + 1, L)
    l_grid, m_grid = np.meshgrid(l_arr, m_arr, indexing="ij")
    mask = (l_grid <= T) & (np.abs(m_grid) <= T) & (np.abs(m_grid) <= l_grid)
    for _ in range(flm.ndim - 2):
        mask = np.expand_dims(mask, axis=0)
    flm = np.where(mask, flm, 0.0)

    m_vals = np.arange(-L + 1, L)
    sign = np.where(m_vals % 2 == 0, 1.0, -1.0)  # (-1)^m
    mirrored = sign * np.conj(flm[..., ::-1])
    flm = np.where(m_vals < 0, mirrored, flm)
    flm = np.where(m_vals == 0, flm.real.astype(flm.dtype), flm)
    return flm


def grid_to_spectral_tendencies(grid_tends, config: TransformConfig):
    """Numpy port of ``jax.transforms.grid_to_spectral_tendencies``.

    Scalar/tracer tendencies via forward spin-0; the (u_flux, v_flux) vector via
    the spin+1/spin-1 forward pair (exact div/curl decomposition for all m); the
    KE Laplacian added to the divergence tendency. Returns SpectralTendencies.
    """
    L = config.L
    T = config.truncation
    radius = config.radius
    kf0 = config.kernels.forward(0)
    kf1 = config.kernels.forward(1)
    kfm1 = config.kernels.forward(-1)

    l_arr = np.arange(L)
    l_factor = np.sqrt(l_arr * (l_arr + 1))
    lf = l_factor[:, None]

    # Scalars / tracers (batched leading axes handled by the einsum ellipsis).
    flm_temp = s2_forward_np(grid_tends.temp_tend, kf0)
    flm_lnps = s2_forward_np(grid_tends.log_ps_tend, kf0)
    flm_tracers = s2_forward_np(grid_tends.tracer_tends, kf0)

    # Vector tendencies (u_flux, v_flux) -> (d_vort, d_div).
    f_plus = -grid_tends.v_flux + 1j * grid_tends.u_flux  # spin +1
    f_minus = grid_tends.v_flux + 1j * grid_tends.u_flux  # spin -1
    F1_lm = s2_forward_np(f_plus, kf1, spin=1)
    Fm1_lm = s2_forward_np(f_minus, kfm1, spin=-1)
    result_p = lf * F1_lm / radius  # div(flux) + i*curl(flux)
    result_m = lf * Fm1_lm / radius  # div(flux) - i*curl(flux)
    div_of_flux = (result_p + result_m) / 2
    curl_of_flux = (result_p - result_m) / (2j)
    flm_vort = -div_of_flux
    flm_div = curl_of_flux

    # Add KE Laplacian to divergence tendency.
    ke_lm = s2_forward_np(grid_tends.kinetic_energy, kf0)
    laplacian_ke = -(l_arr * (l_arr + 1))[:, None] * ke_lm / (radius**2)
    flm_div = flm_div - laplacian_ke

    flm_vort = enforce_triangular_truncation(flm_vort, L, T)
    flm_div = enforce_triangular_truncation(flm_div, L, T)
    flm_temp = enforce_triangular_truncation(flm_temp, L, T)
    flm_lnps = enforce_triangular_truncation(flm_lnps, L, T)
    flm_tracers = enforce_triangular_truncation(flm_tracers, L, T)

    return SpectralTendencies(
        d_vorticity_d_t=flm_vort,
        d_divergence_d_t=flm_div,
        d_temperature_d_t=flm_temp,
        d_log_surface_pressure_d_t=flm_lnps,
        d_tracers_d_t=flm_tracers,
    )


def s2_forward_np(f, kernel, spin: int = 0):
    """Forward SHT (grid -> spectral), numpy port of ``forward_transform_jax``.

    Args:
        f: grid field, shape ``(..., n_theta, 2L-1)`` (axes theta, lon last).
        kernel: Wigner-d kernel from ``bake_kernel(..., forward=True)``,
            shape ``(n_theta, L, 2L-1)``.
        spin: harmonic spin.

    Returns:
        Complex spectral coefficients, shape ``(..., L, 2L-1)``.
    """
    ftm = np.fft.fft(f, axis=-1, norm="backward")
    ftm = np.fft.fftshift(ftm, axes=-1)
    flm = np.einsum("...tlm,...tm->...lm", kernel.astype(np.complex128), ftm)
    return flm * ((-1) ** spin)


def bake_kernel(L: int, sampling: str, spin: int, forward: bool) -> np.ndarray:
    """OFFLINE build step: construct the s2fft Wigner-d kernel as a numpy array.

    Imports s2fft lazily so this module stays importable without it. The
    returned array is what gets serialized and shipped to the browser; at
    runtime only `s2_forward_np`/`s2_inverse_np` (numpy-only) consume it.
    """
    from s2fft.precompute_transforms.construct import spin_spherical_kernel_jax

    kernel = spin_spherical_kernel_jax(
        L, spin=spin, sampling=sampling, forward=forward
    )
    return np.asarray(kernel)


def save_kernels(path, L: int, sampling: str = "gl") -> None:
    """OFFLINE build step: bake the dycore's five kernels at band-limit ``L``
    and serialize them (plus ``L``/``sampling`` metadata) to a single ``.npz``.

    This is the artifact shipped to the browser; loading it needs only numpy.
    """
    arrays = {"L": np.asarray(L), "sampling": np.asarray(sampling)}
    for spin, forward in _DYCORE_KERNELS:
        arrays[_kernel_key(spin, forward)] = bake_kernel(L, sampling, spin, forward)
    np.savez(path, **arrays)


def load_kernels(path) -> KernelSet:
    """Runtime-safe load of a baked kernel bundle (numpy-only, no s2fft/jax)."""
    data = np.load(path, allow_pickle=False)
    kernels = {
        (spin, forward): data[_kernel_key(spin, forward)]
        for spin, forward in _DYCORE_KERNELS
    }
    return KernelSet(
        L=int(data["L"]),
        sampling=str(data["sampling"]),
        kernels=kernels,
    )
