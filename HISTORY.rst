=======
History
=======

v0.3.7
~~~~~~

* Upgrade s2fft 1.3.0 -> 1.6.0, jax/jaxlib 0.5.3 -> 0.10.1 and flax
  0.10.6 -> 0.12.8, so that GFS installs alongside climt's ``jax`` extra
  (``jax>=0.10.1``). Python 3.11 or newer is now required (s2fft 1.6 and
  jax 0.10 need it); Python 3.10 wheels are no longer built.
* s2fft 1.6's precompute inverse kernels include the Wigner-d pole fix, so
  JAX dycore results move at round-off level (about 1e-12 relative).
* Silence s2fft's "CUDA plugin is not installed" warning on import.
* The build finds Homebrew's versioned gfortran and gcc on Apple silicon and
  Intel Macs.

v0.3.6
~~~~~~

* Add ``gfs_dynamical_core.jax.pure_step`` with ``GFSSetup``, ``gfs_setup``,
  and ``gfs_step`` for pure, jittable (and ``jax.lax.scan``-compatible) GFS
  stepping. ``GFSDynamicsJAX.array_call`` now delegates to these functions.

v0.3.5
~~~~~~

* The model top's pressure is read from the grid (the top interface's ``a``
  coordinate, where ``b`` is zero), not from a ``top_of_model_pressure``
  sympl constant. Importing the package no longer sets that constant, so
  ``climt.get_grid(p_toa_in_Pa=...)`` reaches the core.

v0.1.23
~~~~~~~

* Pypi build for 'GENERIC' architecture on Linux and MacOS.

v0.1.9
~~~~~~

* GFS Dynamical core moved over from the CLiMT repository.
* Pypi build released for Linux and MacOS.