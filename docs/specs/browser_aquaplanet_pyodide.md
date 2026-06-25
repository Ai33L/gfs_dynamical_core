# GFS Aquaplanet in the Browser (Pyodide) — Feasibility & Scoping

## Design + implementation reference

**Status:** Scoping / feasibility. Untracked working document — not part of repo history yet.
**Date:** 2026-06-25
**Decision context:** Target chosen = **low-resolution teaching demo (T21)** running *entirely
in the browser* via Pyodide, consistent with the broader plan to ship climt with pure-Python
components usable in WASM. Recommended path = **pure-Python + numpy port of the existing JAX
dycore**, with the Rust/multithreaded-WASM route explicitly deferred (kept as §6 future track,
not on the critical path at T21).
**Intended use:** hand this to any capable implementer (human or model) and get a faithful
browser aquaplanet. Decisions are logged in §7; do not silently revisit them.

---

## 0. Executive summary

Running the GFS dynamical core entirely in the browser at T21 is **feasible today with low risk**,
and the cheapest route reuses work already done.

The repository contains three layers:

1. **Original Fortran dycore** (`gfs_dynamical_core/_lib/GFS/`, ~3,300 LOC) wrapped via Cython,
   linking **FFTW + OpenBLAS/LAPACK + SHTNS**. This native stack is the hard-to-port one and is
   **not** the path forward for the browser.
2. **JAX port** (`gfs_dynamical_core/jax/`, ~80 KB Python) — a from-scratch array reimplementation
   that does *not* touch FFTW/OpenBLAS/SHTNS/Fortran. Validated to Fortran bit-parity (per the
   project debugging notes: toa_pressure, reality-symmetry, scrambled-tendency bugs all fixed).
   Depends on `jax`/`jaxlib`, `flax`, `s2fft`, `sympl`.
3. **`component.py` / `component_jax.py`** — the sympl-facing wrappers.

The single fact that drives everything:

> **`jaxlib` has no Pyodide/WASM build** (XLA is a large C++ backend nobody ships for WASM), so
> the JAX port cannot run in the browser *as JAX*. But its **logic is fully portable to numpy**,
> and numpy runs natively in Pyodide. The port is near-mechanical (see §2), and the one exotic
> piece — the spherical-harmonic transform — already reduces to a **dense matrix contraction**
> whose kernels can be **precomputed offline and shipped**, removing the `s2fft`/`jaxlib`
> dependency at runtime entirely.

Net: the browser dycore is a numpy module + a bundle of precomputed `.npz` kernels, with **zero
native dependencies beyond what Pyodide already provides**. At T21 this is comfortably
demo-grade (§4).

---

## 1. Why the obvious routes don't work, and which one does

| Route | Verdict at T21 | Why |
|---|---|---|
| Ship the Fortran core to WASM (Emscripten) | ✗ off-path | Requires cross-compiling FFTW + OpenBLAS + SHTNS + ~3.3k LOC Fortran. Fortran→WASM (flang/LFortran) is immature; large effort for no benefit over §2. |
| Ship the JAX port as-is | ✗ blocked | `jaxlib` has no Pyodide wheel. XLA-in-WASM is not production-real. |
| **numpy port of the JAX logic** | ✓ **recommended** | Near-mechanical swap; numpy is in Pyodide; SHT becomes a shipped dense contraction. Stays pure-Python → fits the climt strategy. |
| Rust → multithreaded WASM | ◑ overkill at T21 | Highest performance ceiling, but a full rewrite in an unfamiliar language. Deferred — only justified if T42 real-time is later required (§6). |

---

## 2. The numpy port: surface area (measured, not estimated)

The JAX runtime path is written in plain array style. Audit of `gfs_dynamical_core/jax/*.py`:

- **No hard JAX control flow in the step path.** No `lax.scan`, `lax.cond`, `while_loop`,
  `fori_loop`, `custom_vjp`, or `pure_callback`. The only JAX-ism is **2 `jax.vmap` calls**
  (over tracers in `transforms.py:172` and `dynamics.py:388`) → replace with a Python loop over the
  tracer axis + `np.stack`, or broadcast directly.
- **All `jnp.*` calls have identical `np.*` equivalents**: `where`, `einsum`, `cumsum`,
  `concatenate`, `zeros_like`, `flip`, `abs`, `maximum/minimum`, `arange`, `meshgrid`, `conj`,
  `finfo`, `expand_dims`. This is a mechanical `jnp → np` swap.
- **No autodiff is needed at runtime** for the forward aquaplanet, so dropping JAX loses nothing
  for this use case. (If differentiability is wanted later, that's the JAX build, not the browser
  build — keep them as two backends behind one interface.)

### 2.1 The spherical-harmonic transform — the keystone

`transforms.py` already documents the unlock (paraphrasing the in-file comment at the top of the
file): s2fft's on-the-fly Wigner recursions are slow, so the code uses **precompute kernels** that
"reduce a transform to a dense contraction (~0.6 ms), ~12× faster… under jit they become baked-in
constants." Kernels are ~4 MB each at L=64; at **L=32 (T21) they are ~1 MB each**.

Implication for the browser:

1. **Offline (build step, dev machine with `s2fft`):** call `prebuild_kernels(L, sampling="gl")`
   for the five `(spin, forward)` combinations the dycore uses
   (`(0,T),(0,F),(1,T),(1,F),(-1,T)`), and serialize each kernel array to `.npz`.
2. **Runtime (browser, numpy only):** load the `.npz`, and replace `s2_forward` / `s2_inverse`
   with the same dense contraction s2fft performs internally — a `np.einsum` against the loaded
   kernel. No `s2fft`, no `jaxlib` imported at runtime.

This is the difference between "needs a WASM build of a transform library" and "loads a matrix and
multiplies." It is what makes the whole thing native-free.

### 2.2 Module-by-module port plan

| File | Port action |
|---|---|
| `jax/states.py` | `flax.struct` dataclasses → plain `@dataclass` (or `NamedTuple`). No math. |
| `jax/transforms.py` | `jnp→np`; replace `s2_forward/inverse` with kernel-`einsum`; drop `s2fft` import behind an offline-only path; `vmap`→loop. |
| `jax/dynamics.py` | `jnp→np`; one `vmap`→loop. Pure arithmetic otherwise. |
| `jax/stepper.py` | `jnp→np`, **explicit RK only** (`StepperConfig.explicit=True`). The `explicit` branch (`stepper.py:452,520,600`) bypasses `solve_implicit`, `compute_linear_tendencies`, and the entire `init_semi_implicit_matrices` precompute — so the browser runtime carries **no `np.linalg` at all**, and the amhyb/bmhyb/tor_hyb/`d_hyb_m`-inverse machinery is dropped from the port. |
| `component_jax.py` | Add a `backend="numpy"` path, or split a thin `component_numpy.py` reusing the same step functions. |

**Recommended structure:** parametrize the array module (`xp = numpy` or `jax.numpy`) so one
codebase yields both a differentiable JAX backend (desktop/server) and a numpy backend (browser),
sharing the validated math. This avoids a fork and keeps the bit-parity tests meaningful for both.

---

## 3. Pyodide packaging

- **Pyodide ships numpy + scipy** prebuilt. A pure-Python + numpy module needs no Emscripten work.
- **The H-S browser demo needs neither `climt` nor `sympl`.** It calls the bare functional core
  (`advance` / `apply_physics` / `spectral_to_grid` / `held_suarez_tendency`) in a plain `for` loop,
  not the sympl `Stepper`/climt-component wrappers — so the browser build sidesteps both dependency
  trees entirely (see §5/M1, D8). Keep the sympl/climt component wrappers for the desktop backend
  only.
- **Precomputed kernels** ship as static `.npz` assets fetched at load (≈ a few MB total at T21).
  Fetch lazily so first paint isn't blocked.
- **Headers:** the pure-numpy path needs *no* `SharedArrayBuffer`, so **no COOP/COEP headers
  required** — it works on a plain static host (GitHub Pages, etc.). (Only the Rust-threads route
  in §6 would need those headers.)

---

## 4. Performance reality at T21

T21 ⇒ truncation ≈ 21, L ≈ 32, grid ≈ 32×64, ~ up to ~28 levels. A step needs ~hundreds of
transforms (per-field × per-level); the transforms dominate cost, the dropped implicit solve was a
minor per-step cost. With the dense-kernel approach:

- Native numpy: ~tens of ms/step.
- WASM numpy (single thread): typically 2–10× slower → **~0.1–0.5 s/step** at T21.

**Explicit-stepping caveat (D6):** explicit RK is gravity-wave-CFL limited, so its stable `dt` is
smaller than the semi-implicit `dt` (which was the whole point of the semi-implicit scheme). The
number of steps per simulated day scales as `1/dt`, so wall-clock per sim-day is *higher* than a
semi-implicit run would be — the cheaper step does **not** fully compensate for the extra steps.
Plug in the known-stable explicit `dt` from the tested runs to get the real number:
`steps/sim-day = 86400 / dt`, `wall-clock/sim-day ≈ steps × per-step`. At T21 this still lands in
*tens of seconds to a couple of minutes per sim-day* — a *watch-it-evolve* teaching experience
(start an aquaplanet, see baroclinic waves / convective organization develop over minutes of
wall-clock). Not real-time, but exactly the "climate model in your browser" demo intended.
**No Rust needed to hit this.** If the explicit step count makes it sluggish and real-time matters,
that — not the implicit solve — becomes the reason to revisit §6.

Cheap wins if it feels sluggish: run the step in a **Web Worker** (UI stays responsive), use
`float32` kernels (halve memory + bandwidth), and pre-`einsum`-fuse the transform+gradient kernels.

---

## 5. Work packages (T21 browser demo)

### Primary validation gate (M0) — the baroclinic wave test

Like the Fortran and JAX backends, the numpy backend is "correct" only once it **passes the
Jablonowski–Williamson / DCMIP-4.1 baroclinic wave test** (the same gate the other versions cleared).
This gate is M0 and must pass on the desktop *before* any browser packaging (WP3–WP5). It is
composed of WP1 + WP2.

**Setup (mirror `examples/baroclinic_wave_jax.py`):** `climt.DcmipInitialConditions(add_perturbation=
True)` on the s2fft GL grid, but with `StepperConfig.explicit=True`.

**Resolution split (D7):**
- **Correctness is pinned at L=64** (`n_lon=127, n_lat=64, n_lev=20`), matching the existing
  validated JAX run — at very low resolution the wave is over-damped, so T21 is *not* the correctness
  bar.
- **T21 (L≈32) is the in-browser speed target.** Separately confirm the wave still develops
  recognizably at T21 (it will, more diffuse); that is a demo-quality check, not the pass/fail gate.

**Pass criteria (two levels):**
1. *Tight (numerical):* the explicit numpy run **tracks the explicit JAX backend** at L=64 to
   tolerance over the integration (same ICs, same `dt`) — this reuses the JAX backend's own
   validation against Fortran + the published reference.
2. *Confidence (qualitative):* by **day ~7–9** a NH-midlatitude wave train of surface-pressure
   highs/lows develops and begins breaking, matching the Jablonowski & Williamson (2006) / DCMIP-4.1
   reference (surface-pressure anomaly and 850-hPa temperature/vorticity patterns).

**WP1 — numpy backend, explicit stepping, baroclinic-wave-validated.** Parametrize `xp`; port
`states/transforms/dynamics/stepper` to run under numpy with `StepperConfig.explicit=True`. Drop the
semi-implicit matrix setup, `compute_linear_tendencies`, and `solve_implicit` from the browser path.
*Acceptance:* (a) reproduces `tests/test_jax_stepper.py::test_advance_explicit` to tolerance;
(b) **clears M0** — explicit numpy baroclinic wave at L=64 is stable to day 9 at a CFL-safe `dt` and
meets both pass criteria above; (c) the runtime module imports no `np.linalg` / `scipy.linalg`.
*Sub-task (R6):* establish the CFL-safe explicit `dt` for the L=64 multi-day run — single-step
parity (`test_advance_explicit`, `dt=10s`) does **not** prove multi-day stability.

**WP2 — offline kernel baking.** Script that builds and serializes the 5 transform kernels to `.npz`
(+ a manifest with L, sampling, grid dims) at **both L=64 (for the M0 validation gate) and L=32 (the
browser demo)**.
*Acceptance:* runtime numpy transform using loaded kernels matches `s2fft` to ~1e-10 on random
fields at each L; round-trip grid→spectral→grid identity to tolerance. (Bundle size: ~4 MB/kernel at
L=64, ~1 MB at L=32 — ship only the L=32 set to the browser.)

### First long-run demo (M1) — Held–Suarez, fully climt-free

The first *long* integration (and the headline browser artifact) is a **Held–Suarez (1994) run**, not
the baroclinic wave. Rationale: H-S is the standard long-run dycore benchmark (Newtonian relaxation
of temperature to an analytic radiative-equilibrium profile + Rayleigh friction of the winds), and it
is **entirely climt-free** — both its forcing *and* a suitable initial condition are pure-numpy:

- **Forcing already exists in pure form:** `examples/ml_physics_emulator_jax.py:153`
  (`held_suarez_tendency`) is a from-scratch JAX implementation, explicitly "identical to the forcing
  applied by `climt.HeldSuarez`", with no climt import. Port is `jnp→np`. (The other example,
  `examples/held_suarez.py`, *is* climt-based — do **not** use it as the template.)
- **No climt for the IC:** H-S forgets its initial state and converges to its own statistical
  equilibrium over ~spin-up, so an isothermal-at-rest atmosphere + small perturbation, generated
  directly in numpy, suffices. (This is the key contrast with M0, which uses
  `climt.DcmipInitialConditions` — the browser demo therefore needs **zero climt**.)

**Demo loop (port of `make_rollout.step`, with `jax.lax.scan` → plain `for`):**
`spectral_to_grid` → `compute_pressure_diagnostics` → `held_suarez_tendency` →
`advance(...)` (explicit dycore step) → `apply_physics` (transform grid tendencies back to spectral
and add). All steps are pure-numpy after the port.

**Dual purpose:** the H-S long run is *also* the strongest stress test of R6 — stable explicit
integration over hundreds of days is strong evidence the explicit scheme + CFL `dt` (+ any
hyperdiffusion) is sound.

**WP3 — Held–Suarez long-run, desktop (M1, climt-free).** Port `held_suarez_tendency` + the rollout
loop to numpy; generate the IC in numpy.
*Acceptance:* (a) the numpy H-S run is stable over a multi-hundred-day integration with explicit
stepping; (b) zonal-mean climate statistics (zonal jets, temperature, eddy fluxes) qualitatively
match Held & Suarez (1994) — validate at L=64 on desktop; (c) the run imports **no climt** (and, per
WP4, no jax/s2fft either).

**WP4 — runtime de-jaxification.** Ensure the numpy backend imports neither `jax` nor `s2fft` nor
`climt` (guard offline-only imports).
*Acceptance:* `python -c "import gfs_dynamical_core.numpy_backend"` and the H-S driver both run in a
venv with **only** numpy (+scipy) installed.

**WP5 — Pyodide bring-up (the H-S browser demo).** Load the numpy backend + L=32 kernels in Pyodide;
run the climt-free Held–Suarez loop at T21; hand state to a minimal canvas/plot (e.g. zonal-mean
zonal wind + a surface/temperature field).
*Acceptance:* a static page runs the H-S loop and renders an evolving field, on a plain host (no
special headers), in a mainstream browser. (Note: full H-S *statistics* need hundreds of sim-days;
in-browser this is "watch the jets and eddies emerge," with optional live zonal-mean accumulation —
the quantitative H&S-1994 comparison stays the desktop WP3 job.)

**WP6 — demo polish (optional).** Web Worker offload, play/pause, field selector, float32 path,
live zonal-mean statistics panel.

---

## 6. Deferred: Rust → multithreaded WASM (only if T42 real-time later)

Not on the T21 critical path. If a future goal is real-time T42:
- Rust compiles cleanly to WASM; `rayon` + wasm-SIMD + `SharedArrayBuffer` threads give the highest
  ceiling (plausibly real-time at low res). Requires COOP/COEP headers.
- **Correct order:** build the numpy version first (this doc), then rewrite in Rust *against the
  numpy version as an executable golden-output spec* — never rewrite in an unfamiliar language
  against an unvalidated target.
- **Cheaper middle path:** keep the numpy dycore but move only the **hot SHT contraction** into a
  small hand-written WASM kernel (Rust or C/Emscripten) — most of the speedup for a fraction of the
  rewrite.

---

## 7. Decision log

- **D1.** Browser path = numpy port of the JAX logic, *not* Fortran-to-WASM and *not* JAX-in-WASM.
  Rationale: `jaxlib` has no Pyodide build; the JAX logic is validated and near-mechanically
  portable; numpy is in Pyodide. (§0, §1)
- **D2.** SHT shipped as **offline-precomputed dense kernels** loaded at runtime, eliminating
  `s2fft`/`jaxlib` from the browser bundle. (§2.1)
- **D3.** Target resolution = **T21** (L≈32). At this size single-thread WASM-numpy is demo-grade
  (§4), so **Rust is deferred**, not adopted. (§6)
- **D4.** Prefer a **single parametrized codebase** (`xp = numpy | jax.numpy`) over a fork, so the
  differentiable JAX backend and the browser numpy backend share validated math and tests. (§2.2)
- **D5.** No COOP/COEP headers required for the T21 build (single-threaded). (§3)
- **D6.** Use **explicit RK time stepping** (`StepperConfig.explicit=True`), already tested in this
  repo, *not* the semi-implicit scheme. Rationale: eliminates the implicit linear solve and the
  amhyb/bmhyb/tor_hyb matrix machinery from the browser runtime → no `np.linalg` in WASM (kills R2),
  simpler port, fewer numerical-conditioning concerns. Accepted cost: gravity-wave-CFL-limited `dt`
  ⇒ more steps per sim-day (§4). (§2.2, §4, §8/R2)
- **D7.** Primary validation gate = the **Jablonowski–Williamson / DCMIP-4.1 baroclinic wave test**
  (same gate the Fortran and JAX backends passed), run with explicit stepping. **Correctness pinned
  at L=64** (matching the validated JAX run, where the wave is well-resolved); **T21 is the browser
  *speed* target only**, not the correctness bar. Must clear M0 on desktop before browser packaging.
  (§5/M0)
- **D8.** First long-run demo and headline browser artifact = a **Held–Suarez (1994) run**, not the
  baroclinic wave. It is **fully climt-free** (analytic forcing already exists in pure form at
  `examples/ml_physics_emulator_jax.py:153`; a numpy isothermal-rest IC suffices since H-S converges
  to its own equilibrium). M0 (baroclinic) remains the *correctness gate*; M1 (Held–Suarez) is the
  first *long* integration and doubles as the explicit long-run stability test (R6). Do **not** base
  the demo on `examples/held_suarez.py`, which is climt/Fortran-based. (§5/M1)

## 8. Risks

- **R1 — `s2fft` internal API drift.** The offline baking depends on `s2fft`'s precompute kernel
  layout and the exact contraction it performs. Mitigation: WP2 pins the contraction by matching
  s2fft output numerically; pin the `s2fft` version used for baking.
- **R2 — semi-implicit linear algebra in WASM. → ELIMINATED by D6.** Choosing explicit stepping
  removes the implicit solve entirely, so there is no `np.linalg`/LAPACK dependency or conditioning
  concern in the browser runtime. The residual risk migrates to **R5**.
- **R5 — explicit CFL stability / step count.** Explicit RK is gravity-wave-CFL limited; an
  oversized `dt` blows up (the project notes already record an explicit-mode blow-up that was
  ultimately the reality-symmetry bug, now fixed — but CFL still binds). Mitigation: use the
  known-stable `dt` from the tested explicit runs; if horizontal hyperdiffusion is needed for
  stability, apply it as a per-mode diagonal scaling (`ψ /= 1 + dt·K·[l(l+1)]ⁿ`), which is *not* a
  linear solve and stays pure-numpy. Budget wall-clock from `86400/dt` steps (§4).
- **R6 — explicit multi-day stability is unproven by existing tests.** The only explicit test
  (`test_advance_explicit`) is a *single* `dt=10s` step; it does not establish stability over a
  9-day baroclinic-wave integration at L=64. Mitigation: WP1 sub-task explicitly determines the
  CFL-safe `dt` and runs the full integration as part of clearing M0. The **M1 Held–Suarez long run
  (hundreds of days) is the definitive stability evidence** — if it holds, explicit stepping is sound
  for the browser demo. If explicit at L=64 proves marginal even at small `dt`, fall back to a 3-stage
  SSP-RK or add the per-mode hyperdiffusion of R5 — *not* the implicit solve (which would reintroduce
  R2 and break D6).
- **R3 — sympl/climt transitive deps. → AVOIDED for the H-S demo (D8).** The browser demo uses the
  bare functional core, not the sympl `Stepper`/climt components, so neither is imported in WASM. Risk
  only re-emerges if a later browser feature needs the component wrappers. (§3, §5/M1)
- **R4 — bundle size.** Kernels are a few MB at T21; fetch lazily and consider float32 storage.
