=======
History
=======

Unreleased
~~~~~~~~~~

* Fix: deleting a ``GFSDynamicalCore`` freed the Fortran arrays that every core in
  the process shares, so another core still in use crashed with a segmentation
  fault at its next step. The arrays are now freed with the last core that uses
  them. A process with one core was not affected.

v0.3.8
~~~~~~

* Fix: the JAX core stepped ``air_temperature`` where the dynamics step virtual
  temperature. It now converts to T (1 + fvirt q) on the way in and back on the
  way out, as the Fortran core does. Before, a humidity tendency warmed or cooled
  the air (evaporation by about 7 % of its latent heat), and moisture did not act
  on the pressure gradient. Results change wherever the humidity is not zero.
* ``SpectralState.temperature`` in the JAX core is now the virtual temperature. A
  spectral state saved by an older version, from a moist run, must be rebuilt from
  the grid fields with ``spectral_state_from_grid``.
* ``GFSDynamicsJAX.set_physics_tendencies`` takes a temperature tendency, not a
  virtual-temperature one, as documented.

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