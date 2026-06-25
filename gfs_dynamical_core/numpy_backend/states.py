"""Numpy port of the dycore state containers (``gfs_dynamical_core.jax.states``).

Plain dataclasses holding numpy arrays — the JAX version uses ``flax.struct``
(pytree registration) which is unnecessary without jax transformations.
"""

from dataclasses import dataclass

import numpy as np


@dataclass
class SpectralState:
    """State of the dynamical core in spectral space."""

    vorticity: np.ndarray  # (levels, L, 2*L-1)
    divergence: np.ndarray  # (levels, L, 2*L-1)
    temperature: np.ndarray  # (levels, L, 2*L-1)
    log_surface_pressure: np.ndarray  # (L, 2*L-1)
    tracers: np.ndarray  # (n_tracers, levels, L, 2*L-1)


@dataclass
class GridState:
    """State of the dynamical core in grid space."""

    u: np.ndarray  # (levels, n_lat, n_lon)
    v: np.ndarray  # (levels, n_lat, n_lon)
    temperature: np.ndarray  # (levels, n_lat, n_lon)
    vorticity: np.ndarray  # (levels, n_lat, n_lon)
    divergence: np.ndarray  # (levels, n_lat, n_lon)
    log_surface_pressure: np.ndarray  # (n_lat, n_lon)
    tracers: np.ndarray  # (n_tracers, levels, n_lat, n_lon)


@dataclass
class GridGradients:
    """Spatial gradients in grid space."""

    d_log_ps_d_phi: np.ndarray  # (n_lat, n_lon)
    d_log_ps_d_lambda: np.ndarray  # (n_lat, n_lon)
    d_t_d_phi: np.ndarray  # (levels, n_lat, n_lon)
    d_t_d_lambda: np.ndarray  # (levels, n_lat, n_lon)
    d_tracers_d_phi: np.ndarray  # (n_tracers, levels, n_lat, n_lon)
    d_tracers_d_lambda: np.ndarray  # (n_tracers, levels, n_lat, n_lon)


@dataclass
class SpectralTendencies:
    """Tendencies of state variables in spectral space."""

    d_vorticity_d_t: np.ndarray  # (levels, L, 2*L-1)
    d_divergence_d_t: np.ndarray  # (levels, L, 2*L-1)
    d_temperature_d_t: np.ndarray  # (levels, L, 2*L-1)
    d_log_surface_pressure_d_t: np.ndarray  # (L, 2*L-1)
    d_tracers_d_t: np.ndarray  # (n_tracers, levels, L, 2*L-1)
