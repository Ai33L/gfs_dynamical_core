"""Pure-numpy backend for the GFS dynamical core (browser / Pyodide target).

Mirrors the validated JAX backend (`gfs_dynamical_core.jax`) using only numpy,
so it runs in Pyodide with no native dependencies. The spherical-harmonic
transform is driven by kernels baked offline from s2fft (see
``numpy_backend.transforms``); at runtime nothing here imports jax or s2fft.
"""
