# Browser/Pyodide numpy-backend — progress log

Changelog-style. Append new entries at the bottom; don't rewrite history.
Spec: `docs/specs/browser_aquaplanet_pyodide.md`. Each finding marked
[CODE] (read source) or [TEST] (ran a numerical/automated check).

---

## 2026-06-25 — WP2 transform core complete (numpy SHT via baked kernels)

**Status:** WP2 transform core DONE & green (7 tests). New code:
`gfs_dynamical_core/numpy_backend/{__init__,transforms,_bake_kernels}.py`;
tests in `tests/test_numpy_transforms.py`. Done via TDD (red→green each step).

- [CODE] s2fft's precompute transform (`spherical.{forward,inverse}_transform_jax`)
  for `sampling="gl", reality=False` (the dycore's config) reduces to:
  inverse = `einsum("...tlm,...lm->...tm", kernel, flm)` → `ifftshift` →
  `ifft(norm="forward")`; forward = `fft(norm="backward")` → `fftshift` →
  `einsum("...tlm,...tm->...lm", kernel, ftm)`, each ×`(-1)**spin`. All
  numpy-native (`np.fft`), kernel is the only precomputed object. Ported these
  verbatim to numpy in `numpy_backend/transforms.py`.
- [TEST] numpy inverse & forward match the gfs JAX wrappers
  (`jax.transforms.s2_{inverse,forward}`) to 1e-10, spin 0 and spin 1.
- [TEST] round-trip grid→spectral→grid→spectral is identity to 1e-11
  (confirms gl-quadrature exactness assumption holds in the numpy path).
- [TEST] batched `(n_lev, L, 2L-1)` transform == per-level loop (einsum ellipsis
  handles the level axis the dycore needs).
- [TEST] `save_kernels`/`load_kernels` (.npz bundle of the 5 dycore kernels
  `(spin,forward) ∈ {(0,T),(0,F),(1,T),(1,F),(-1,T)}`) round-trips; a *loaded*
  kernel still matches s2fft.
- [TEST] subprocess guard: importing `numpy_backend.transforms` + running the
  runtime path imports **no jax, no s2fft** (s2fft import is lazy, inside
  `bake_kernel`/`save_kernels` only). This is the core browser premise.
- [TEST] real bundles baked: **L=32 → 2.6 MB** (browser target; well under the
  ~5 MB the spec predicted), L=64 → 20.8 MB (desktop M0 validation only).
  Needs `JAX_PLATFORMS=cpu` + `JAX_ENABLE_X64=True` before s2fft import (Apple
  Metal backend raises `UNIMPLEMENTED: default_memory_space`); `_bake_kernels.py`
  sets these at module top.

**DECISION SURFACED (blocks browser packaging, not WP1):** the parent
`gfs_dynamical_core/__init__.py` imports `sympl` + `.component` → the Cython
Fortran extension `_gfs_dynamics.*.so`. That .so won't exist in Pyodide, so
`import gfs_dynamical_core.numpy_backend...` would fail there even though the
numpy backend itself is pure. The jax/s2fft-cleanliness test passes here only
because the .so exists in this env — it does **not** prove .so-independence.
Options for WP4 (need a call):
  1. Guard the `.component` import in the parent `__init__` (try/except) so the
     package imports without the Fortran extension — minimal, but silently
     swallowing an ImportError could mask real desktop build failures.
  2. Ship `numpy_backend` as a standalone top-level package for the browser so
     importing it never triggers the parent `__init__`.
  3. Lazy-import `.component` in the parent `__init__` (only on first use).
Not blocking WP1 (the dycore port) — only the eventual Pyodide bring-up.

**Next:** WP1 — port `states/dynamics/stepper` to numpy with `explicit=True`,
TDD against `tests/test_jax_stepper.py::test_advance_explicit`, then the L=64
explicit baroclinic wave (M0).

## 2026-06-25 — Packaging decision resolved (lazy component import)

User chose: lazy-load `GFSDynamicalCore` so the browser path doesn't drag in the
Fortran ext/climt. User constraint: **"every core should have top of pressure
defined"** → keep `top_of_model_pressure` universal, not Fortran-only.

- [CODE] Cause confirmed: `gfs_dynamical_core/__init__.py` did
  `from .component import GFSDynamicalCore`; `component.py` imports
  `climt._core` (line 1) and `_gfs_dynamics` (line 16) — so importing *any*
  submodule pulled climt + the Fortran `.so`.
- [CODE] Rewrote `__init__.py`: `sympl.set_constant("top_of_model_pressure",
  20.0, "Pa")` stays eager (universal); `GFSDynamicalCore` now served via PEP-562
  module `__getattr__` (lazy `.component` import). Fixed `__all__` (was the class
  object, now `["GFSDynamicalCore"]`).
- [TEST] New guards (in `test_numpy_transforms.py`): importing the numpy backend
  imports no climt and no `_gfs_dynamics`; `top_of_model_pressure` still defined
  after a numpy-only import; `from gfs_dynamical_core import GFSDynamicalCore`
  still works. All 10 transform/packaging tests green.
- [TEST] Regression check: `test_components.py` + `test_initialization.py` +
  `test_config_migration.py` → 18 passed (the Fortran/desktop path is intact).
  Only failure is the pre-existing `test_ruff_runnable` (ruff not on PATH; env
  issue, unrelated).

**Next (unchanged):** WP1 dycore port.

## 2026-06-25 — WP1 brick 1: `spectral_to_grid` ported (numpy == jax)

- [CODE] New `numpy_backend/states.py` (flax.struct → plain `@dataclass`) and
  `numpy_backend/transforms.py` additions: `TransformConfig` (carries the baked
  `KernelSet`), `get_grid_dimensions`, `get_gaussian_latitudes`,
  `spectral_to_grid`.
- [CODE] The JAX `spectral_to_grid` vmaps a per-level closure; the numpy port is
  fully batched through `s2_inverse_np` (einsum ellipsis handles the
  level/tracer leading axes) — no Python loop. Vector field (u,v) and all
  gradients via the spin-1 inverse, exactly as JAX.
- [TEST] `tests/test_numpy_dycore.py::test_spectral_to_grid_matches_jax`:
  numpy vs jax on a random (L=8, 4 levels, 2 tracers) state — all 7 GridState
  fields + 6 GridGradients fields match to **1e-11**. Green.

**Next:** WP1 brick 2 — dynamics layer (`get_spectral_tendencies`:
pressure diagnostics + grid tendencies + `grid_to_spectral_tendencies`), tested
against jax; then brick 3 — `advance` (explicit) == jax → reproduce
`test_advance_explicit`.

## 2026-06-25 — WP1 bricks 2 & 3 done: full explicit numpy step == jax

WP1 core acceptance met — the numpy backend reproduces a full explicit dycore
step, validated against the JAX backend. New: `numpy_backend/dynamics.py`,
`numpy_backend/stepper.py`; transforms gained `enforce_triangular_truncation` +
`grid_to_spectral_tendencies`.

- [CODE] Ported dynamics 1:1: pressure diagnostics, vertical velocities,
  centered + Thuburn tracer advection, pressure-gradient force, energy
  conversion, tendency assembly, `get_spectral_tendencies`. JAX `.at[i].set`
  → in-place numpy writes; the tracer `vmap` → a small loop over tracers; scalar
  `vmap`s collapse into batched `s2_forward_np`. Wrapped the TOA `rlnp`/`alfa`
  (pk→0) in `np.errstate` — values are overwritten at `[-1]`, matching JAX,
  output stays pristine.
- [CODE] Ported the stepper's **explicit** `advance` only (3-stage RK +
  optional per-mode diffusion); dropped the semi-implicit solve/matrices per D6
  → no `np.linalg` in the path. `explicit=False` raises NotImplementedError.
- [TEST] `tests/test_numpy_dycore.py` (3 tests, all green):
  `spectral_to_grid` == jax (1e-11); `get_spectral_tendencies` == jax (1e-9);
  explicit `advance` == jax on the `test_advance_explicit` setup (L=4, n_lev=10,
  dt=10) — all 5 state fields to 1e-8. Dynamics + stepper matched jax on the
  first parity run (faithful 1:1 port).
- [TEST] Whole `numpy_backend` (transforms+dynamics+stepper) imports with **zero**
  jax/jaxlib/s2fft/climt/Fortran in `sys.modules`. 13/13 numpy tests pass.

**Status:** WP1 core complete (explicit numpy step validated). NOT committed
(still on `jax-port`, untracked).
**Next:** M0 — L=64 explicit baroclinic wave. Needs: `grid_to_spectral` (DCMIP
ICs → spectral), diffusion setup (`disspec`/`diff_prof`), maybe the dry-mass
fixer (`compute_dry_mass_fixer`, not yet ported), and a CFL-safe `dt` for a
stable multi-day run (R6). This is where explicit stability gets stress-tested
and a human eyeball on the day-7–9 wave is worthwhile.

## 2026-06-25 — M0 in progress: numpy==jax trajectory parity + L=64 stability

- [CODE] Ported `grid_to_spectral` (numpy_backend/transforms.py) and
  `init_diffusion_operators` (numpy_backend/stepper.py — already pure-numpy in
  jax, just dropped jnp wrappers).
- [TEST] `tests/test_numpy_dycore.py` now 6 tests (16 total numpy, all green):
  + `grid_to_spectral` == jax (1e-10);
  + `init_diffusion_operators` disspec/diff_prof/dmp_prof == jax (1e-12);
  + **trajectory parity**: numpy & jax explicit integrators track over an 8-step
    rollout *with hyperdiffusion active* to 1e-6 — the rigorous M0 "numpy ==
    validated jax" criterion (and jax is already validated vs Fortran/JW06, so
    correctness transfers).
- [CODE] M0 driver `examples/baroclinic_wave_numpy.py`: DCMIP-4.1 IC via climt on
  the GL grid (climt ny=64 lats match s2fft GL to 1e-14), pure-numpy explicit
  run, dry/adiabatic (no dry-mass fixer needed), saves ps-anomaly snapshots.
- [TEST] L=64 smoke (0.25 day, dt=150s): **stable** — finite, |u|max ~30 m/s
  (physical), ps anomalies small/growing. **R6 looking good** at dt=150.
  **Speed ~1.37 s/step** single-thread numpy at L=64 ⇒ full 9-day run ≈ 2 h.

**Next:** full 9-day L=64 run (launched in background) → day-7–9 wave plot for a
human eyeball; that completes M0's qualitative check.

## 2026-06-25 — M0 PASSES: full 9-day L=64 baroclinic wave

- [TEST] Full 9-day L=64 explicit run (dt=150s, dry/adiabatic) completed —
  **stable every step (finite=True throughout)**. R6 resolved: explicit stepping
  holds for the whole baroclinic integration. Runtime ~2.8 h (~1.2–2.4 s/step;
  per-step rose mid-run, likely thermal/load).
- [TEST] Textbook JW06 growth — ps-anomaly (hPa) min/max by day:
  d5 −3.5/+2.8, d6 −7.4/+5.6, d7 −16.4/+10.3, d8 −35.7/+15.8,
  **d9 −60.2/+24.3** (cyclone-deepening asymmetry as in JW06). |u|max physical
  (37–44 m/s) throughout.
- [PLOT] `examples/plot_baroclinic_numpy.py` → build/baroclinic_numpy.png:
  NH wave train ~45–60°N, alternating H/L anomalies, eastward propagation,
  deep cyclones by day 9, SH quiet — matches the published Jablonowski–Williamson
  reference.

**M0 PASSES** — D7 criteria both met: (1) numpy == validated jax (trajectory
parity + 16 unit tests), (2) day-7–9 wave matches JW06 (qualitative). The
pure-numpy explicit dycore reproduces the baroclinic-wave benchmark.

**Next:** M1 — Held–Suarez long-run demo (climt-free; D8). Then WP3/WP4/WP5
Pyodide packaging + the in-browser T21 demo. (Note: `compute_dry_mass_fixer`
still unported — only needed for non-adiabatic moisture-conserving runs, not the
dry baroclinic test or H-S.)

## 2026-06-25 — M1 in progress: Held–Suarez climt-free path validated

- [CODE] `numpy_backend/physics.py`: `held_suarez_tendency` (analytic Newtonian
  relaxation + Rayleigh friction) and `apply_physics` (grid→spectral tendency
  projection, time-split). Pure numpy.
- [TEST] `tests/test_numpy_held_suarez.py` (2, green): forcing == jax H-S formula
  (1e-12); `apply_physics` == jax spectral projection (1e-8). With `advance==jax`
  (M0), the whole H-S loop is validated by composition. 18 numpy tests total.
- [CODE] `examples/held_suarez_numpy.py`: fully climt-free driver (hardcoded
  constants, numpy isothermal-rest IC, sigma coords, explicit). Loads pre-baked
  L=32 kernels (no in-process jax baking).
  + GOTCHA: in-process `bake_kernel` (jax/s2fft) hung the driver for minutes;
    switched to `load_kernels` (build/kernels/kernels_gl_L32.npz). The browser
    path loads kernels too, so this is the correct design.
- [CODE] `examples/plot_held_suarez_numpy.py`: u(lat,sigma) jet plot.
- [TEST] L=32 smoke (0.5 day): stable, **~205 ms/step** (~7× faster than L=64 —
  T21 browser target is fast). Full 30-day run launched (~22 min) to spin up the
  H-S jets.

**Next:** confirm 30-day jets (two midlat westerlies ~30 m/s) → M1 done; then
WP3/4/5 Pyodide bring-up.

## 2026-06-25 — M1 PASSES: climt-free Held–Suarez long run

- [TEST] Full 30-day L=32 (T19) H-S run, climt-free, explicit dt=400s —
  **stable every step**. Long-run stability confirmed for H-S (not just
  baroclinic). ~210 ms/step.
- [TEST] Spin-up followed the expected dynamics: thermal-wind jet build
  (d2–6, |u|max 2→5), baroclinic-instability onset (d8, |u|max 4.8→10.3
  exponential), eddy-driven equilibration (d10+, settling ~18–21 m/s).
- [PLOT] build/held_suarez_numpy.png (via examples/plot_held_suarez_numpy.py):
  **twin upper-trop westerly jets at ±36°, σ≈0.2, peak 13.6 m/s**, surface
  easterlies in tropics, zero line σ≈0.75 — textbook Held–Suarez structure.
  Amplitude below the canonical ~28 m/s (T19, only 30 days vs the ~40-day k_a
  interior timescale; midlat surface westerlies still emerging). Full H&S-1994
  statistics = a longer/higher-res desktop job, not needed for the demo.

**M1 PASSES** (D8): climt-free pure-numpy Held–Suarez demo is stable and
reproduces the H-S climate. Validated numerically (forcing + apply_physics ==
jax; advance == jax). 18 numpy tests green.

**Next:** WP3/WP4/WP5 — Pyodide bring-up + in-browser T21 demo. The browser
build will run exactly this H-S loop (it already loads kernels, no jax/s2fft/
climt). compute_dry_mass_fixer still unported (not needed for dry H-S).
