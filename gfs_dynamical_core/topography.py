"""Spectral filtering of the surface geopotential (topography).

A spectral model truncates the topography at its truncation T. Cutting
coastlines off sharply at that wavenumber leaves Gibbs ripples all over the
sphere, including fake hills over the open ocean, which force fixed patches of
rain. Following Hoskins (1980), each spherical-harmonic degree n is multiplied
by

    exp(-K [n(n+1) / (T(T+1))]^2),

with K chosen so that the factor equals ``factor_at_truncation`` at n = T. The
filtered field has no wavenumbers above T, so the dycore's own truncation
leaves it unchanged.

Moved here from ``examples/simcloud_test/amip_runs.py`` in climt (PR #211).

Hoskins, B. J. (1980). Representation of the Earth topography using spherical
harmonics. Mon. Wea. Rev., 108, 111-115.
"""

import numpy as np

DEFAULT_FACTOR_AT_TRUNCATION = 0.1


def hoskins_filter(phi, truncation, factor_at_truncation=DEFAULT_FACTOR_AT_TRUNCATION):
    """Hoskins (1980)-type filter of a field on a Gaussian (lat, lon) grid.

    Args:
        phi (ndarray): field of shape (nlat, nlon) on Gaussian latitudes and
            equally spaced longitudes. The filter treats north and south alike,
            so the order of the rows does not matter.
        truncation (int): triangular truncation T of the model.
        factor_at_truncation (float): damping factor applied to degree n = T,
            in (0, 1]. 1 truncates at T without damping.

    Returns:
        ndarray: the filtered field, same shape as ``phi``.
    """
    phi = np.asarray(phi, dtype=float)
    if not 0.0 < factor_at_truncation <= 1.0:
        raise ValueError("factor_at_truncation must be in (0, 1], got {}".format(
            factor_at_truncation))
    nlat, nlon = phi.shape
    if truncation > nlon // 2:
        raise ValueError("truncation {} too high for {} longitudes".format(truncation, nlon))
    n = np.arange(truncation + 1)
    strength = -np.log(factor_at_truncation)
    factors = np.exp(-strength * (n * (n + 1) / (truncation * (truncation + 1))) ** 2)

    sin_lat, weights = np.polynomial.legendre.leggauss(nlat)
    legendre = orthonormal_legendre(sin_lat, truncation)       # (m, n, lat)

    fourier = np.fft.rfft(phi, axis=1) / nlon                  # (lat, m)
    filtered = np.zeros_like(fourier)
    for m in range(truncation + 1):
        coefficients = 2 * np.pi * (legendre[m] * weights) @ fourier[:, m]    # one per degree n
        filtered[:, m] = (coefficients * factors) @ legendre[m]
    return np.fft.irfft(filtered * nlon, n=nlon, axis=1)


def orthonormal_legendre(x, truncation):
    """Associated Legendre functions P[m, n, :] at x = sin(latitude), for
    0 <= m <= n <= truncation, normalised so the spherical harmonics have unit
    integral over the sphere. Standard three-term recursion in n."""
    x = np.asarray(x, dtype=float)
    table = np.zeros((truncation + 1, truncation + 1, x.size))
    cos_lat = np.sqrt(1.0 - x ** 2)
    p_mm = np.full(x.size, 1.0 / np.sqrt(4.0 * np.pi))
    for m in range(truncation + 1):
        if m > 0:
            p_mm = np.sqrt((2 * m + 1) / (2 * m)) * cos_lat * p_mm
        table[m, m] = p_mm
        if m + 1 <= truncation:
            table[m, m + 1] = np.sqrt(2 * m + 3) * x * p_mm
        for n in range(m + 2, truncation + 1):
            a = np.sqrt((4 * n ** 2 - 1) / (n ** 2 - m ** 2))
            b = np.sqrt(((n - 1) ** 2 - m ** 2) / (4 * (n - 1) ** 2 - 1))
            table[m, n] = a * (x * table[m, n - 1] - b * table[m, n - 2])
    return table


class TopographyFilter(object):
    """Applies :func:`hoskins_filter` to a surface geopotential, caching the
    result so the (static) topography is filtered only once. All-zero input is
    passed through unchanged; ``factor_at_truncation=None`` disables the
    filter."""

    def __init__(self, factor_at_truncation=DEFAULT_FACTOR_AT_TRUNCATION):
        self.factor_at_truncation = factor_at_truncation
        self._key = None
        self._filtered = None

    def __call__(self, phi, truncation):
        phi = np.asarray(phi)
        if self.factor_at_truncation is None or not np.any(phi):
            return phi
        key = (truncation, phi.shape, hash(np.ascontiguousarray(phi).tobytes()))
        if key != self._key:
            self._filtered = hoskins_filter(phi, truncation, self.factor_at_truncation)
            self._key = key
        return self._filtered
