import numpy as np
import pytest

from gfs_dynamical_core.topography import (
    TopographyFilter,
    hoskins_filter,
    orthonormal_legendre,
)

NLAT, NLON = 64, 128
T = NLON // 3 - 2   # GFS truncation at this grid


def grid():
    sin_lat, _ = np.polynomial.legendre.leggauss(NLAT)
    lon = 2 * np.pi * np.arange(NLON) / NLON
    return sin_lat, lon


def harmonic(m, n):
    """Real spherical harmonic of order m, degree n on the Gaussian grid."""
    sin_lat, lon = grid()
    p = orthonormal_legendre(sin_lat, n)[m, n]
    return p[:, None] * np.cos(m * lon)[None, :]


def test_constant_is_unchanged():
    phi = np.full((NLAT, NLON), 9.81 * 500.0)
    np.testing.assert_allclose(hoskins_filter(phi, T), phi, rtol=1e-12)


@pytest.mark.parametrize("m, n", [(0, 5), (3, 10), (7, T)])
def test_harmonic_is_damped_by_its_factor(m, n):
    factor = 0.1
    expected = np.exp(np.log(factor) * (n * (n + 1) / (T * (T + 1))) ** 2)
    phi = harmonic(m, n)
    np.testing.assert_allclose(hoskins_filter(phi, T, factor), expected * phi, atol=1e-10)


def test_wavenumbers_above_truncation_are_removed():
    phi = harmonic(2, T + 3)
    np.testing.assert_allclose(hoskins_filter(phi, T), 0.0, atol=1e-10)


def test_no_damping_is_truncation_only_and_idempotent():
    rng = np.random.default_rng(0)
    phi = rng.standard_normal((NLAT, NLON))
    once = hoskins_filter(phi, T, 1.0)
    np.testing.assert_allclose(hoskins_filter(once, T, 1.0), once, atol=1e-10)


def test_step_topography_ripples_are_reduced():
    """A 4 km plateau with sharp edges. Far from it (>= 20 degrees away) the
    plain truncation leaves ~380 m Gibbs ripples and the filter ~25 m; the
    worst undershoot below sea level goes from ~-600 m to ~-240 m."""
    sin_lat, lon = grid()
    lat = np.degrees(np.arcsin(sin_lat))
    lon = np.degrees(lon)
    phi = np.zeros((NLAT, NLON))
    plateau = (np.abs(lat - 30) < 15)[:, None] & (lon < 180)[None, :]
    phi[plateau] = 9.81 * 4000.0
    far = (np.abs(lat - 30) > 35)[:, None] | ((lon > 200) & (lon < 340))[None, :]
    truncated = hoskins_filter(phi, T, 1.0)
    filtered = hoskins_filter(phi, T, 0.1)
    assert np.abs(filtered[far]).max() < 0.1 * np.abs(truncated[far]).max()
    assert filtered.min() > 0.5 * truncated.min()


def test_bad_factor_raises():
    with pytest.raises(ValueError):
        hoskins_filter(np.ones((NLAT, NLON)), T, 0.0)


def test_filter_object_passes_zero_and_disabled_through():
    zero = np.zeros((NLAT, NLON))
    assert TopographyFilter()(zero, T) is not None
    np.testing.assert_array_equal(TopographyFilter()(zero, T), zero)
    phi = harmonic(1, T)
    np.testing.assert_array_equal(TopographyFilter(None)(phi, T), phi)


def test_filter_object_caches_and_recomputes_on_change():
    filt = TopographyFilter()
    phi = harmonic(1, T)
    first = filt(phi, T)
    assert filt(phi.copy(), T) is first
    assert filt(2 * phi, T) is not first


def test_gfs_dycore_passes_filtered_topography(monkeypatch):
    import climt
    from gfs_dynamical_core import GFSDynamicalCore
    from gfs_dynamical_core import component

    seen = {}
    original = component._gfs_dynamics.set_topography

    def spy(topography):
        seen['phi'] = np.array(topography)
        return original(topography)

    monkeypatch.setattr(component._gfs_dynamics, 'set_topography', spy)
    dycore = GFSDynamicalCore()
    grid_state = climt.get_grid(nx=NLON, ny=NLAT, nz=10)
    state = climt.get_default_state([dycore], grid_state=grid_state)
    raw = np.zeros((NLAT, NLON))
    raw[20:30, 40:60] = 9.81 * 2000.0
    state['surface_geopotential'].values[:] = raw
    from datetime import timedelta
    dycore(state, timedelta(minutes=10))
    np.testing.assert_allclose(seen['phi'], hoskins_filter(raw, T), atol=1e-8)
    # the input state is left as it was
    np.testing.assert_array_equal(state['surface_geopotential'].values, raw)
