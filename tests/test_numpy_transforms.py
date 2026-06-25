"""WP2 — pure-numpy spherical-harmonic transform via baked kernels.

These tests pin the numpy transform (kernel `einsum` + `np.fft`) to s2fft's
JAX precompute transform that the dycore currently uses
(`gfs_dynamical_core.jax.transforms.s2_forward/s2_inverse`). The numpy path
must reproduce it to ~1e-10 so the browser backend is numerically identical to
the validated JAX backend, while depending only on numpy + a baked kernel.
"""

import os

os.environ["JAX_PLATFORMS"] = "cpu"
os.environ["JAX_ENABLE_X64"] = "True"

import numpy as np

import pytest

from gfs_dynamical_core.numpy_backend.transforms import (
    bake_kernel,
    load_kernels,
    s2_forward_np,
    s2_inverse_np,
    save_kernels,
)


def test_inverse_matches_s2fft():
    """Numpy inverse transform reproduces the JAX/s2fft inverse to 1e-10."""
    from jax import config

    config.update("jax_enable_x64", True)
    from gfs_dynamical_core.jax.transforms import s2_inverse

    L, sampling, spin = 8, "gl", 0
    rng = np.random.default_rng(0)
    flm = rng.standard_normal((L, 2 * L - 1)) + 1j * rng.standard_normal((L, 2 * L - 1))

    kernel = bake_kernel(L, sampling, spin, forward=False)
    ref = np.asarray(s2_inverse(flm, L, sampling, spin))
    got = s2_inverse_np(flm, kernel, spin)

    np.testing.assert_allclose(got, ref, atol=1e-10, rtol=1e-10)


@pytest.mark.parametrize("spin", [0, 1])
def test_forward_matches_s2fft(spin):
    """Numpy forward transform reproduces the JAX/s2fft forward to 1e-10.

    Covers spin 0 (scalars) and spin 1 (the vector/gradient transforms the
    dycore uses).
    """
    from jax import config

    config.update("jax_enable_x64", True)
    from gfs_dynamical_core.jax.transforms import s2_forward

    L, sampling = 8, "gl"
    n_theta = L  # gl sampling: n_lat == L
    rng = np.random.default_rng(1)
    f = rng.standard_normal((n_theta, 2 * L - 1)) + 1j * rng.standard_normal(
        (n_theta, 2 * L - 1)
    )

    kernel = bake_kernel(L, sampling, spin, forward=True)
    ref = np.asarray(s2_forward(f, L, sampling, spin))
    got = s2_forward_np(f, kernel, spin)

    np.testing.assert_allclose(got, ref, atol=1e-10, rtol=1e-10)


def test_saved_kernels_roundtrip_to_disk(tmp_path):
    """Kernels baked + saved to disk reload identically and a *loaded* kernel
    still reproduces s2fft — this is the path the browser actually ships."""
    from jax import config

    config.update("jax_enable_x64", True)
    from gfs_dynamical_core.jax.transforms import s2_inverse

    L, sampling, spin = 8, "gl", 0
    path = tmp_path / "kernels_L8.npz"
    save_kernels(path, L, sampling=sampling)

    kernels = load_kernels(path)
    assert kernels.L == L
    assert kernels.sampling == sampling

    rng = np.random.default_rng(2)
    flm = rng.standard_normal((L, 2 * L - 1)) + 1j * rng.standard_normal((L, 2 * L - 1))
    ref = np.asarray(s2_inverse(flm, L, sampling, spin))
    got = s2_inverse_np(flm, kernels.inverse(spin), spin)

    np.testing.assert_allclose(got, ref, atol=1e-10, rtol=1e-10)


def test_roundtrip_spectral_grid_spectral_identity():
    """grid->spectral->grid->spectral recovers the band-limited spectrum.

    Locks the gl-quadrature exactness the dycore relies on: once a field is
    band-limited, forward(inverse(.)) is the identity on it (to ~1e-12).
    """
    L, sampling, spin = 8, "gl", 0
    fwd = bake_kernel(L, sampling, spin, forward=True)
    inv = bake_kernel(L, sampling, spin, forward=False)

    rng = np.random.default_rng(3)
    grid = rng.standard_normal((L, 2 * L - 1)) + 1j * rng.standard_normal(
        (L, 2 * L - 1)
    )
    flm0 = s2_forward_np(grid, fwd, spin)  # band-limit it once
    flm1 = s2_forward_np(s2_inverse_np(flm0, inv, spin), fwd, spin)

    np.testing.assert_allclose(flm1, flm0, atol=1e-11, rtol=1e-11)


def test_batched_levels_match_per_level():
    """A (n_lev, L, 2L-1) batch transforms identically to looping per level —
    the dycore applies transforms to multi-level fields via this batch axis."""
    L, sampling, spin = 8, "gl", 0
    inv = bake_kernel(L, sampling, spin, forward=False)

    rng = np.random.default_rng(4)
    n_lev = 5
    flm = rng.standard_normal((n_lev, L, 2 * L - 1)) + 1j * rng.standard_normal(
        (n_lev, L, 2 * L - 1)
    )

    batched = s2_inverse_np(flm, inv, spin)
    per_level = np.stack([s2_inverse_np(flm[k], inv, spin) for k in range(n_lev)])

    np.testing.assert_allclose(batched, per_level, atol=1e-13, rtol=1e-13)


def test_runtime_path_imports_no_jax_or_s2fft():
    """The core browser premise: importing the numpy backend and running the
    runtime transform path must not import jax or s2fft (those are offline-only,
    inside `bake_kernel`/`save_kernels`)."""
    import subprocess
    import sys

    code = (
        "import sys\n"
        "import numpy as np\n"
        "import gfs_dynamical_core.numpy_backend.transforms as t\n"
        "k = np.zeros((4, 4, 7))\n"  # (n_theta, L, 2L-1) for L=4
        "flm = np.zeros((4, 7), complex)\n"
        "t.s2_inverse_np(flm, k)\n"
        "t.s2_forward_np(np.zeros((4, 7), complex), k)\n"
        "assert 'jax' not in sys.modules, 'jax leaked into runtime'\n"
        "assert 's2fft' not in sys.modules, 's2fft leaked into runtime'\n"
        "print('CLEAN')\n"
    )
    r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    assert "CLEAN" in r.stdout


def test_numpy_backend_imports_no_climt_or_fortran():
    """Importing the numpy backend must NOT pull in climt or the Fortran
    extension (`_gfs_dynamics`), so it loads in Pyodide where neither exists.
    The parent package's `.component` import is lazy; only `GFSDynamicalCore`
    access triggers it."""
    import subprocess
    import sys

    code = (
        "import sys\n"
        "import gfs_dynamical_core.numpy_backend.transforms\n"
        "assert 'climt' not in sys.modules, 'climt leaked into browser path'\n"
        "fortran = [m for m in sys.modules if m.endswith('_gfs_dynamics')]\n"
        "assert not fortran, f'Fortran ext leaked: {fortran}'\n"
        "print('CLEAN')\n"
    )
    r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    assert "CLEAN" in r.stdout


def test_top_of_model_pressure_defined_for_every_backend():
    """Top-of-model pressure is a universal core constant: importing the numpy
    backend (no Fortran component) must still leave it defined."""
    import subprocess
    import sys

    code = (
        "import gfs_dynamical_core.numpy_backend.transforms\n"
        "from sympl import get_constant\n"
        "assert float(get_constant('top_of_model_pressure', 'Pa')) == 20.0\n"
        "print('OK')\n"
    )
    r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    assert "OK" in r.stdout


def test_gfsdynamicalcore_still_importable_lazily():
    """Desktop API preserved: the lazy `__getattr__` still serves
    `GFSDynamicalCore` from the top-level package."""
    from gfs_dynamical_core import GFSDynamicalCore

    assert GFSDynamicalCore.__name__ == "GFSDynamicalCore"
