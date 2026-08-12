# Pixel-level validation on the GPU, and optimisation on top of it

How the mesh is built, how `u_ratio` is validated with cuDSS on an RTX A6000,
and how to run the pixel topology optimiser against it.

Every number quoted here was measured on this machine (A6000 48 GB VRAM, 31 GB
host RAM) at `f* = 2.0` on the `cell_designs_diffusion_2m` design.

---

## 1. The mesh

### 1.1 Geometry and the pixel scale

The cloak is a triangular annulus tiled with `20 x 15` macro cells of `50 x 50`
micro-pixels, i.e. a `750 x 1000` canvas, of which **248,193 pixels fall inside
the annulus**. The relevant scales:

| quantity | value |
|---|---|
| base element size `h_elem` at `refinement_factor = 1` | 57.66 mm |
| micro-pixel | 1.330 mm |
| cloak bbox | 1.330 x 1.000 m |
| cloak annulus area | ~0.32 m² |
| domain | 14.5 λ* x 5.305 λ*, λ* = 1.0 m |

So the resolution knob maps directly:

```
h_in            = h_elem / refinement_factor = 0.05766 / rf
elements/pixel  = 1.330e-3 / h_in            = rf / 43.4
```

`rf = 44` is 1 element per pixel, `rf = 87` is 2, `rf = 130` is 3.

### 1.2 Choose the builder — this matters more than it looks

`mesh.builder` selects where the refinement is actually spent:

| builder | refines | verdict |
|---|---|---|
| `legacy` (default) | graded by distance from the **inner (defect) triangle**, `DistMax = 2b = 2.0 m` | **do not use for pixel work** |
| `uniform_tri6` | uniform over the cloak **bounding box** | wasteful — bbox is ~3x the annulus |
| `uniform_cloak` | uniform over the **annulus** | **use this** |

The legacy builder is the trap. Its graded field means a nominal
`refinement_factor` is delivered only next to the defect. Measured on the actual
rf=130 mesh: 73% of cloak *elements* are at ≤1 px, but those are the small ones —
**by area** most of the cloak sits at 3–6 px/element:

| distance from defect | median px/element | % of cloak area |
|---|---|---|
| 0.000–0.133 m | 0.55 | ~19% |
| 0.133–0.267 m | 3.42 | ~35% |
| 0.267–0.400 m | 5.86 | ~27% |
| 0.400–0.533 m | 5.10 | ~15% |
| 0.533–0.666 m | 1.45 | ~3% |

(The last band goes fine again because the distance field also anchors on the
three outer corner points.) **Always report the measured `e_per_px` column, not
the nominal `rf`.** `convergence_sweep.py` computes it from the mesh.

### 1.3 Decouple the surface and far field — the big cost lever

`refinement_factor_surface` and `refinement_factor_outside` default to tracking
the cloak factor. Don't let them. The free-surface band is λ* deep and spans all
14.5 λ* of the domain — far more area than the 0.32 m² cloak — so tying it to the
cloak factor dominates the DOF count while doing nothing for microstructure
resolution. This is what made the historical rf=130 run cost ~103 GB.

Pinned at `surface: 6`, `outside: 1.0`, rf=130 is only ~921k nodes / 3.7M DOF.

Coarsening further is safe and cheap — measured on the `remove` path at rf=44:

| surface / outside | u_ratio |
|---|---|
| 6 / 1.0 (standard) | 0.7550 |
| 3 / 0.5 (optimiser) | 0.7618 (+0.9%) |

### 1.4 `mesh_voids`: how the pores are modelled

| value | meaning | use for |
|---|---|---|
| `remove` | pores cut out as genuine traction-free holes; only solid cement meshed (`extract_solid_submesh`, `drop_islands=True`) | **validation** |
| `weak` | full mesh, pores filled with `void_ratio x cement` | **optimisation** (differentiable) |

These are the field's *hard-kill* and *soft-kill* models. They agree once the
ersatz void is weak enough — see §3.2. `remove` roughly halves cloak DOF and
avoids spurious weak-material modes, which is why it is the validation model.

### 1.5 The reference solve

The defect-free reference is a homogeneous half-space, so annulus refinement is
wasted on it. It is solved **once** on its own coarse mesh
(`ref_refinement = 10`, ~140k–330k nodes depending on the surface settings —
80–90% fewer than the cloak mesh) and reused. `u_ratio` is then evaluated by
interpolating both fields onto **fixed surface x-positions**
(`REF_EVAL_POINTS = 400`, filtered to those outside the cloak footprint), which
makes the metric mesh-independent by construction rather than re-sampling a
different observable at every refinement.

---

## 2. Validation with cuDSS on the GPU

### 2.1 What it is

`vendor/cudss_solver.py` plugs NVIDIA cuDSS (via `nvmath.sparse.advanced.
DirectSolver`) into jax-fem through its `custom_solver` hook. It is
dimension-agnostic — it takes the PETSc matrix, hands the CSR to the GPU, keeps
one persistent solver per sparsity pattern, and pays only numeric
`factorize()` + `solve()` per call after a one-time `plan()`.

Enable with `solver: cudss` in the validation YAML.

### 2.2 Canonical config

```yaml
fem_config:   configs/fem_base.yaml
params:       data/optimized_params.npz
cell_designs: data/cell_designs_diffusion_2m

f_star:       2.0
builder:      uniform_cloak     # uniform in the ANNULUS
mesh_voids:   remove            # real holes
solver:       cudss
refinement_factor:         44   # = 1.01 el/px (measured)
refinement_factor_surface: 6
refinement_factor_outside: 1.0
ref_refinement:            10

cudss_hybrid_memory: false      # spill factor to pinned host memory
cudss_exclusive_gpu: false      # hold at most ONE factor in VRAM
cudss_verbose:       true
```

Run:

```bash
python run_validation.py configs/validate_diffusion_f2_cloak.yaml --refinement-factor 44
python convergence_sweep.py configs/... --refinements 22,44,66 --fresh
```

### 2.3 Measured performance

| e/px | rf | DOF | u_ratio | max\|u\|/p95 | cuDSS factor | total wall |
|---|---|---|---|---|---|---|
| 0.51 | 22 | 1.87M | 0.7124 | 3.8 | 1.16 s | 30 s |
| 1.01 | 44 | 4.00M | **0.7550** | 7.1 | 1.81 s | **89 s** |
| 1.27 | 55 | 5.51M | 0.7732 | 7.0 | 2.26 s | 117 s |
| 1.52 | 66 | 7.32M | — | — | — | **host OOM** |

**The solver is no longer the cost centre** — 2.26 s of a 117 s run. gmsh
meshing (~300 s at rf=44 for the full mesh) and jax-fem's CPU assembly are ~95%
of wall time. For comparison, umfpack took ~180 s for a mesh cuDSS factorises
in 1.8 s, and the historical rf=130 run needed 103 GB on another machine.

**The binding constraint is host RAM, not the GPU.** The A6000 peaked at
28.9 / 46 GB; the 31 GB host is what kills rf=66 during jax-fem assembly
(OOM-killed twice, including from a clean process). Chunked assembly or float32
`internal_vars` would unlock 2–3 el/px on this same hardware.

### 2.4 Reading the output

- **`u_ratio`** — surface transmission vs the defect-free reference; 1.0 is a
  perfect cloak.
- **`max|u|/p95`** — health check. ~4–7 is a physical wave field. Values in the
  thousands mean a broken model (an early weak-void run showed 5,440).
- **`e_per_px`** (sweep only) — measured from the mesh. Trust this, not `rf`.

### 2.5 Convergence status

`u_ratio` is **not converged**: 0.7124 → 0.7550 → 0.7732 and still rising at
1.27 el/px. The three points fit no power law `u* - C h^p` for any `p > 0`
(increment ratio 2.34 vs the ≥3.07 the form requires), so no extrapolated limit
is defensible. Quote **"≥0.77 and rising"**, not a converged value. Finishing
this needs the assembly-memory fix in §2.3.

### 2.6 Two gotchas

- **cuDSS `ALLOC_FAILED` on the adjoint.** jax-fem factorises `A^T` as a
  *second* solver; at 4.86M DOF the forward factor alone peaks near 30.8 GB, so
  the two cannot coexist. Set `cudss_exclusive_gpu: true` to hold one factor at
  a time (peak becomes `max`, not `sum`), at ~10 s re-plan per solve.
- **The sign-flip adjoint trick does NOT work in 2D.** `J A J = A^T` holds for
  the 3-D vec=6 operator (`bench/adjoint_trick.py` in nn-cloaking) but
  `tools/verify_signflip.py` measures **4.6e-3** relative error here — almost
  certainly jax-fem's row-elimination Dirichlet BCs zeroing rows but not
  columns. It is disabled by default; do not enable it.

---

## 3. Optimisation on top of this

`optimize_pixels.py` optimises the ~248k cloak pixels directly against the
pixel-resolved `u_ratio`, using adjoint gradients.

```bash
python optimize_pixels.py configs/optimize_f2.yaml --probe       # 1 fwd+grad
python optimize_pixels.py configs/optimize_f2.yaml --fdcheck     # verify gradient
python optimize_pixels.py configs/optimize_f2.yaml --void-sweep 1e-4,1e-6,1e-8
python optimize_pixels.py configs/optimize_f2.yaml               # full run
python tools/finalize_design.py output_opt_f2                    # export + plots
```

### 3.1 How it works

`DensityPixelProblem` replaces the hard `canvas[row,col] > 0.5` threshold with a
density read. The nearest-pixel lookup stays (it is exact — each quadrature
point belongs to one pixel, so `d/d(pixel k)` is the sum over its quadrature
points), and `set_params` rebuilds `internal_vars` so `ad_wrapper` can
differentiate through the solve. Stiffness and mass share the interpolation, so
the ersatz void has the solid's wave speed and cannot host spurious slow modes.

Optimisation **must** use `mesh_voids: weak` — you cannot differentiate through
a remeshed hole. Validate the result on `remove`.

### 3.2 Set `void_ratio` correctly — this is the one that bites

Measured on the warm start against the `remove` truth of 0.7618, same mesh:

| void_ratio | u_ratio | vs truth | solver rel_res |
|---|---|---|---|
| 1e-4 | 0.6897 | −0.0721 | 3.0e-11 |
| **1e-6** | **0.7611** | **−0.0007** | 3.2e-11 |
| 1e-8 | 0.7677 | +0.0059 | 4.0e-11 |
| 1e-9 | 0.3402 | −0.4216 | **2.8e-09** broken |
| 1e-12 | 0.7161 | −0.0457 | 3.7e-11 clean but wrong |

**Usable window: 1e-6 to 1e-8.** At 1e-6 soft-kill matches hard-kill to 0.09%.

The textbook SIMP value of **1e-9 does not transfer** — it is calibrated for
static compliance, whereas this operator is indefinite (`K - ω²M` + Rayleigh
PML) with a three-phase contrast (cement 3.3e10 / soil 4.3e8 / void), so too
weak a void admits near-null-space modes. The failure is *erratic, not
monotone* (1e-12 has a clean residual and is still 4.6% off) — the
spurious-localised-mode signature, not conditioning decay.

Running at 1e-4 produced a design that improved the surrogate by 16.5% and
validated at **0.1315**. Get this constant right.

### 3.3 Do not use a filter here

The cone filter destroys the design, because the cement ligaments are ~2.8 px
wide — already at the resolution limit — so any blur eats their cross-section:

| filter | u_ratio | gray |
|---|---|---|
| none | 0.6897 | 0% |
| r=2, β=1 | 0.2517 | 43.9% |
| r=2, β=16 | 0.5253 | 1.4% |
| r=2, β=32 | 0.6076 | 0.1% |

The β=32 row is the tell: with essentially no gray left it is still −12%,
because filtering leaves boundary pixels at ρ≈0.95 rather than 1. No β fixes
it. `filter_radius_px: 0`. This is safe for a binary warm start because
`project(0)=0` and `project(1)=1` exactly.

### 3.4 Use discrete flips, not MMA

MMA on the continuous relaxation **diverges** here (J 0.096 → 0.161 → 0.161 →
0.339). Not a tuning issue: grayness is physically catastrophic (8% gray =
−43% u_ratio), so every relaxed path between binary designs crosses a barrier
the linearisation cannot see. Small move limits freeze the design; high β kills
the projection derivative (~160x smaller at a bound pixel).

`optimizer: flips` (`run_flip_optimizer`) instead:

1. one forward + adjoint at the current **binary** design → `J`, `dJ/dρ`;
2. rank flips by first-order gain `-g_i (1 - 2ρ_i)`;
3. flip the best `k/2` void→solid **paired with** the best `k/2` solid→void, so
   volume is preserved exactly — no constraint needed;
4. the next iteration re-evaluates for real. Worse → revert to best and halve
   `k`; better → accept and grow `k` by 1.5x.

Only the *ranking* is first-order; a real solve adjudicates. Every iterate is
binary, so there is no relaxation gap to close at the end.

### 3.5 Measured outcome

19 iterations, ~95 s each, warm-started from the diffusion-2m design:

| | surrogate | validated (`remove`) |
|---|---|---|
| warm start | 0.7611 | 0.7550 |
| **optimised** | **0.8498** | **0.8040** |

**+6.5% on the real objective**, from **232 flipped pixels — 0.09% of the
cloak** — with volume preserved exactly. `max|u|/p95` *improved* 7.11 → 3.68 and
connectivity stayed healthy (13 → 19 components, islands 0.06%).

The productive step size shrinks as the design improves: 124 flips early, then
46, 70, finally **12** — after which even **2 flips cost 9.2%**. This design
sits in a very sharp optimum, which is why large batches and continuous
relaxation both fail.

### 3.6 Always re-validate

The surrogate tracks but is not exact: −0.09% on the warm start, +5.7% on the
optimised design. It over-predicts more as the design improves. Export with
`tools/finalize_design.py` (writes `best_design.npz` plus per-cell
`canvas.npy`) and run `run_validation.py` on the `remove` path for the number
you quote.
