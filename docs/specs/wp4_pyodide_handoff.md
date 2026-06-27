# Handoff — WP4: Pyodide/browser bring-up of the numpy GFS dycore

**Date:** 2026-06-28
**Branch:** `browser-numpy-backend` (off `develop`/`jax-port`). 6 commits, **not pushed**.
**For:** a fresh session (human or model) starting the in-browser demo.
**Read first:** the scoping spec `docs/specs/browser_aquaplanet_pyodide.md` (decisions D1–D8) and the
changelog `docs/browser_port_progress_log.md`. This note is the "start here for WP4" summary.

---

## 1. Where things stand (done & validated)

The pure-numpy GFS dynamical core is **complete and validated**. Both standard dycore gates pass, and
the whole runtime path imports no jax / s2fft / climt / Fortran.

| Item | Status |
|---|---|
| WP2 — numpy spherical-harmonic transform via offline-baked kernels | ✅ |
| WP1 — full dycore port (transforms, dynamics, **explicit** stepper) | ✅ |
| Packaging — `GFSDynamicalCore` lazy-loaded (browser skips Fortran/climt) | ✅ (partial — see §4) |
| M0 — L=64 Jablonowski–Williamson baroclinic wave | ✅ textbook JW06 (−60/+24 hPa at d9) |
| M1 — L=32 climt-free Held–Suarez long run | ✅ twin jets ±36°, stable 30 days |
| Tests | ✅ **18 green** |

Numerical validation: numpy == the (already Fortran/JW06-validated) JAX backend — `spectral_to_grid`
1e-11, dynamics 1e-9, `advance` 1e-8, diffusion ops 1e-12, H-S forcing 1e-12, `apply_physics` 1e-8,
plus an 8-step trajectory-parity test with diffusion active.

---

## 2. Environment & how to run

- **Python / pytest (climt conda env):**
  `/Users/joymonteiro/miniconda3/envs/climt/bin/python` and `.../bin/pytest`
  (has numpy, jax, s2fft, climt, sympl). Use absolute paths — no `conda activate` needed.
- **Always** prefix jax/s2fft-touching commands with `JAX_PLATFORMS=cpu JAX_ENABLE_X64=True`
  (Apple Metal backend raises `UNIMPLEMENTED: default_memory_space` otherwise).
- **Run the tests:**
  `.../python -m pytest tests/test_numpy_transforms.py tests/test_numpy_dycore.py tests/test_numpy_held_suarez.py -q`
- **Bake kernels** (offline, needs s2fft): `python -m gfs_dynamical_core.numpy_backend._bake_kernels --L 32 64 --out build/kernels`
  → `build/kernels/kernels_gl_L32.npz` (2.6 MB, browser) + `..._L64.npz` (20.8 MB, desktop). `build/` is gitignored.
- **Reproduce M0:** `python -m examples.baroclinic_wave_numpy --L 64 --days 9 --dt 150` then `python -m examples.plot_baroclinic_numpy`.
- **Reproduce M1:** `python -m examples.held_suarez_numpy --L 32 --days 30 --dt 400` then `python -m examples.plot_held_suarez_numpy`.

---

## 3. The numpy backend (the code to ship)

`gfs_dynamical_core/numpy_backend/` — pure numpy, no jax/s2fft at runtime:
- `transforms.py` — `s2_forward_np`/`s2_inverse_np` (kernel einsum + `np.fft`), `KernelSet`,
  `load_kernels`/`save_kernels`/`bake_kernel`, `TransformConfig`, `spectral_to_grid`,
  `grid_to_spectral`, `grid_to_spectral_tendencies`, `enforce_triangular_truncation`,
  `get_gaussian_latitudes`.
- `states.py` — `SpectralState`/`GridState`/`GridGradients`/`SpectralTendencies` (plain dataclasses).
- `dynamics.py` — `DynamicsConfig`, pressure diagnostics, vertical velocities, advection (centered +
  Thuburn tracer), pressure-gradient force, energy conversion, `get_spectral_tendencies`.
- `stepper.py` — `StepperConfig`, **explicit-only** `advance` (D6: no semi-implicit solve, no
  `np.linalg`; `explicit=False` raises), `init_diffusion_operators`.
- `physics.py` — `held_suarez_tendency` (analytic forcing) + `apply_physics` (grid→spectral, time-split).
- `_bake_kernels.py` — offline kernel-baking CLI.

Demo drivers (climt-free except the M0 IC): `examples/{baroclinic_wave_numpy,held_suarez_numpy}.py`
+ plotters. The H-S driver is the model for the browser demo (hardcoded constants, numpy IC, loads
kernels).

---

## 4. WP4 plan — Pyodide bring-up

### Step 0 (DO FIRST) — make the package truly browser-minimal. ⚠️ blocker.
Importing `gfs_dynamical_core.numpy_backend` today pulls a **huge** tree, because the parent
`gfs_dynamical_core/__init__.py` does `import sympl`, and sympl → `xarray`(→`pandas`), `pint`, `scipy`,
and `numba`/`llvmlite`. **`llvmlite` has no wasm build** → Pyodide-fatal. The numpy backend needs none
of it.

- **Fix (recommended): fully lazy sympl.** Move `sympl.set_constant("top_of_model_pressure", 20.0,
  "Pa")` *out* of module top and *into* the existing lazy `__getattr__` `GFSDynamicalCore` branch
  (set the constant, then `from .component import GFSDynamicalCore`). Then importing `numpy_backend`
  runs an `__init__` that imports nothing but defines `__getattr__` — clean.
  - **DECISION NEEDED (confirm with user):** this changes when `top_of_model_pressure` gets set — it's
    no longer set on bare `import gfs_dynamical_core`, only when `GFSDynamicalCore` (Fortran path) is
    accessed. The user previously asked that "every core should have top of pressure defined." This is
    still honored: the numpy core gets `toa_pressure` from `DynamicsConfig` (the H-S driver hardcodes
    it; baroclinic reads it from climt). But confirm the user is OK moving the *sympl global* into the
    lazy branch. (Alternative — `try/except import sympl` — does NOT make the desktop import clean and
    can't be tested in the climt env, since sympl is present there; prefer the lazy move.)
- **TDD it:** extend the import-hygiene test in `tests/test_numpy_transforms.py` (subprocess pattern,
  like `test_numpy_backend_imports_no_climt_or_fortran`) to assert importing `numpy_backend` pulls
  **no `sympl`, `xarray`, `pandas`, `numba`** (numpy + stdlib only). With the lazy move this passes in
  the climt env; with try/except it would not.

### Step 1 — get the source into Pyodide.
- *Prototype:* `fetch` the `.py` files (`gfs_dynamical_core/__init__.py` + `numpy_backend/*.py`) and
  write them into Pyodide's virtual FS (recreate the package dir), then `import`. Fastest to pixels.
- *Release:* build a tiny pure-python wheel containing only those files and `micropip.install` it.
  (Do NOT reuse the main `setup.py` — it builds the Fortran extension.)

### Step 2 — kernels.
`fetch` `kernels_gl_L32.npz` (2.6 MB), write to Pyodide FS, `load_kernels(path)`. Already numpy-only
`np.load(path, allow_pickle=False)` — should just work. **Risk:** the npz stores `L` (0-d int array)
and `sampling` (0-d string array) as metadata; if Pyodide's numpy chokes on the string array, fall
back to storing metadata separately (e.g. a small JSON) or as plain arrays.

### Step 3 — `browser_demo.py`.
A trimmed port of `examples/held_suarez_numpy.py` as a stepper object: `build_config` (hardcoded
constants, `load_kernels`), `initial_state` (numpy isothermal-rest + perturbation), and `step()` doing
`spectral_to_grid → held_suarez_tendency → advance → apply_physics`, returning ONE field
(zonal wind / temperature / ps-anomaly) as a flat array for rendering. Keep the SpectralState in
Python across calls (don't round-trip through JS).

### Step 4 — Web Worker + canvas.
Worker loads Pyodide + numpy, sets up FS (package + kernel npz), imports `browser_demo`. On each
"step" message: run `step()`, post the field back as a typed array (`pyodide`'s `toJs`/buffer). Main
thread renders a colormapped heatmap to `<canvas>` (lat×lon), with play/pause/reset/speed + field
selector. **Single-threaded → no `SharedArrayBuffer`, no COOP/COEP headers** → plain static hosting.

### Step 5 — verify in a real browser.
Serve the page (`python -m http.server` in the demo dir) and drive it with the **Claude-in-Chrome
MCP** (`mcp__claude-in-chrome__*`): confirm Pyodide boots, the loop runs, the field animates, grab a
screenshot. That's the "works in a browser" proof. (Chrome MCP, not computer-use — browsers are
read-tier for computer-use.)

---

## 5. Performance & expectations
~210 ms/step native at L=32 (T19/T21). wasm-numpy is ~2–5× slower → ~0.5–1 s/step in-browser. Run
step+render async in the worker — it's "watch it evolve," not real-time, exactly the intended demo
(D3). L=32 ps-anomaly/jet fields evolve visibly over seconds–minutes.

---

## 6. Gotchas & decisions (don't re-derive)
- **In-process `bake_kernel` HANGS** (jax/s2fft init) — the browser/demo path must `load_kernels` from
  the `.npz`. (Cost the M1 driver minutes before the fix.)
- **Stepper is explicit-only** (D6). No semi-implicit, no `np.linalg`. Good for the browser; it's why
  R6 (explicit stability) mattered — and it held for both 9-day baroclinic and 30-day H-S runs.
- **`compute_dry_mass_fixer` is NOT ported.** Only needed for non-adiabatic moisture-conserving runs —
  not for the dry baroclinic test or H-S. Skip unless a moist demo is wanted.
- **climt's ny=L Gaussian grid == s2fft GL latitudes to 1e-14** — only relevant to the M0 IC (desktop);
  the browser H-S demo builds its IC in pure numpy (no climt).
- **Correctness is pinned at L=64; T21/L=32 is the browser *speed* target** (D7), not a correctness bar
  — the L=32 H-S jets are weaker (~13.6 m/s) than canonical (~28 m/s) due to resolution + 30-day spin
  up. That's expected, not a bug.

---

## 7. Open items after WP4
- WP5 polish: field selector, live zonal-mean panel, float32 kernels (halve the 2.6 MB), play/pause UX.
- Optional: port `grid_to_spectral` is done, but a moist/dry-mass-fixer path if a moist aquaplanet is
  wanted later.
- Decide release packaging (wheel vs. vendored source) for the climt-pure-python distribution.
- Push the branch / open a PR when ready (currently local-only).
