=======
History
=======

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