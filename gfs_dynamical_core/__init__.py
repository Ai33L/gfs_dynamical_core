# -*- coding: utf-8 -*-
import sympl

# Top-of-model pressure is a universal core constant (every backend needs it),
# so define it at import for all backends.
sympl.set_constant("top_of_model_pressure", 20.0, "Pa")

__all__ = ["GFSDynamicalCore"]

__version__ = "0.3.0"


def __getattr__(name):
    # Lazily import the Fortran-backed component (PEP 562). This keeps
    # `from gfs_dynamical_core import GFSDynamicalCore` working on desktop while
    # letting the pure-numpy backend be imported in environments without the
    # `_gfs_dynamics` extension or climt (e.g. Pyodide/browser).
    if name == "GFSDynamicalCore":
        from .component import GFSDynamicalCore

        return GFSDynamicalCore
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
