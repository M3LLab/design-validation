# The cloak microstructure solid phase: cement, not soil

**Status:** fixed on branch `fix/cement-cloak-solid-phase`, commit `d361608`.

The pixel-level validation solved the perforated cloak in the **soil** background
material instead of the **cement** the cells are actually made of. The ligaments
came out ~83x too compliant, the cloak ended up *softer* than the ground around
it when the design calls for ~10x stiffer, and `u_ratio` measured nothing. This
note records what the two materials are, how the bug worked, why it is provably a
bug rather than a modelling choice, what changed, and how to tell it has not come
back.

---

## 1. The physical setup — two materials

| | background (soil) | microstructure (cement) | ratio |
|---|---|---|---|
| config block | `material:` | `material_micro:` | |
| E | 0.36 GPa | 30 GPa | **83x** |
| ν | 0.25 | 0.20 | |
| ρ | 1600 kg/m³ | 2300 kg/m³ | 1.44x |
| c_s | 300 m/s | 2331 m/s | 7.8x |
| λ | 1.44e8 Pa | 8.333e9 Pa | |
| μ | 1.44e8 Pa | 1.25e10 Pa | |
| C11 = λ+2μ | 4.32e8 Pa | 3.333e10 Pa | **77x** |

Both live in `configs/fem_base.yaml`. Soil is stated directly as `rho0`/`cs`;
`DerivedParams.from_config` fixes `c_p = √3·c_s`, hence ν = 0.25 exactly.

The cloak is a triangular annulus of square unit cells. Each cell is a **binary
perforation pattern** (`data/cell_designs_*/cell_XXX/canvas.npy`, 50x50 px) cut
out of the cement. With `mesh_voids: remove` the pores are meshed as genuine
traction-free holes, so only the solid phase is discretised and the cloak's
effective anisotropy *emerges from the geometry* — there is no prescribed `C(x)`
tensor in the cloak. That makes the identity of the perforated solid the single
most load-bearing material input in the whole validation.

---

## 2. What the code actually did

Every shipped config uses `mesh_voids: remove`, so the sweep took this path:

```
sweep_to_oom_solid.sh:131     python -u convergence_sweep.py <config>
convergence_sweep.py:226-227  mesh_voids=="remove" -> rv.build_solid_problem(...)
run_validation.py             solid_cfg = cfg.model_copy(update={"is_reference": True})
                              return build_problem(mesh, solid_cfg, dp, geometry)
problem.py:256                C0 = C_iso(params.lam, params.mu)     <- SOIL
problem.py:265                "_is_reference": cfg.is_reference     <- True
problem.py:42-47              if is_ref: _C_eff_pt(x) -> C0 ; _rho_eff_pt(x) -> rho0
```

`is_reference=True` returns **one constant tensor at every quadrature point**.
There is no spatial branch — no `in_cloak` test, no canvas lookup. The cloak
ligaments, the half-space and the PML all received the identical soil `C0`,
`rho0`. Cement appeared nowhere in the solve; `E_cement` existed only in
`TopoNeuralConfig`, read by the *design* pipeline (`solver.py:685-688`) and by
nothing in `run_validation.py`.

The legacy `mesh_voids: weak` path had the same defect from the other direction:
solid pixels inside the cloak used `C0` (soil), and the ersatz void medium was
scaled off soil rather than off the cement it stands in for.

### Why the shortcut looked reasonable

The docstring argued that with the pores cut out, "the meshed material is just
homogeneous cement + PML — identical to the reference material map", so the
reference builder could be reused. The first half is right: after `mesh_voids:
remove` the solid *is* piecewise uniform. The second half is where it goes wrong
— it is uniform **per region**, not globally, because the annulus and the
half-space are different materials. Reusing the homogeneous reference builder
silently collapsed both regions onto the reference's material, which is soil.

---

## 3. Why this is provably wrong, not a modelling choice

A perforated single-phase solid cannot be stiffer than the phase it is made of.
The Voigt bound gives `C_eff <= vf · C_solid <= C_solid` componentwise. Compare
that against the homogenised stiffnesses shipped with the designs
(`cell_designs_diffusion_2m/cell_*/weights.npz`, `pred_flat4` / `pred_rho`):

```
homogenised C11: min 6.522e+08   med 1.666e+09   max 3.522e+09 Pa
homogenised rho: min 739.7       med 1170        max 1494 kg/m^3

solid = SOIL    C_solid = 4.32e+08   vf <= 0.93   bound = 4.034e+08  -> VIOLATED by 8.7x
solid = CEMENT  C_solid = 3.333e+10  vf <= 0.65   bound = 2.165e+10  -> SATISFIED

cells exceeding the SOIL bound: 100/100
  violation factor: min 2.2x   med 5.8x   max 15.9x
```

**All 100 cloak cells**, not just the extremes — even the softest design needs
2.2x more stiffness than soil can supply at its own volume fraction. The designs
are unreachable in soil at any volume fraction, so soil cannot be what they were
homogenised in. Against cement every cell fits comfortably inside the bound, and
`vf² · C_cement` lands in the right range for a SIMP-scaled perforation.

Two corroborating details:

- `data/optimized_params.npz` row 0 — a *background* (non-cloak) cell — is
  exactly `[C11, C22, C66, C12] = [4.32e8, 4.32e8, 1.44e8, 1.44e8]`, ρ = 1600.
  That is `C_iso(λ, μ)` for soil on the nose. Background cells are soil; cloak
  cells are ~10x stiffer. Two materials, recorded in the data itself.
- Effective densities top out at 1494 < 1600 kg/m³, so vf < 1 always; against
  cement (2300) they imply vf ≈ 0.32–0.65, a plausible perforation.

### Magnitude of the error

Median cell, order of magnitude:

```
designed        C11 = 1.67e+09 Pa
actual (soil)   C11 ~ vf^2 * C_soil = 2.31e+08 Pa
                -> cloak ~7x too SOFT
```

And the sign is what really hurts: the cloak became **more compliant than the
half-space it is embedded in**, when the design requires it to be substantially
stiffer. It was not a detuned cloak, it was the wrong sign of contrast.

---

## 4. History — what the earlier commits did and did not fix

`git log -S` on the material block:

- `configs/fem_base.yaml`'s `material:` block has been **untouched since the
  initial commit** `940b31e`. The macro material was never the thing that changed.
- `e050071 new-mesh` introduced `build_solid_problem` and switched pores from
  weak-ersatz fill to traction-free holes. A genuine fix — to the **void model**,
  not the **solid phase**. This is the commit that most looks like it addressed
  the material, and it did not.
- The only `E_cement` occurrences ever on the validation path were inside a
  comment describing `void_ratio` ("E_void / E_cement"), deleted by that same
  commit. Cement was never plumbed in.

---

## 5. The fix

| File | Change |
|---|---|
| `vendor/rayleigh_cloak/config.py` | New `MicroMaterialConfig` (`E`, `nu`, `rho`, `enabled`) with plane-strain `lam`/`mu` properties and a validator; wired in as `SimulationConfig.material_micro` |
| `configs/fem_base.yaml` | New `material_micro:` block next to the soil `material:` block |
| `run_validation.py` | New `CementCloakProblem`; `build_solid_problem` drops the `is_reference=True` shortcut. `build_pixel_problem` / `PixelMaterialProblem` get the same two-phase solid |
| `sweep_to_oom_solid.sh` | Startup guard printing both materials, warning if `material_micro.enabled=false` |
| `README.md` | Documents the two-phase model |

The material map is now:

```python
def _C_pt(x):
    return jnp.where(geo.in_cloak(x), C_cement, C0)      # cement | soil

def _rho_pt(x):
    return jnp.where(geo.in_cloak(x), rho_cement, rho0)
```

The key structural point: `geometry.in_cloak` is **the same predicate that cuts
the pores** — `mesh.py:577` computes `is_void_pore = in_cloak & ~solid_pixel` on
element centroids. So the perforated region and the cement region coincide by
construction, not by coincidence. The only mismatch is sub-element (centroids for
cutting vs quadrature points for material), which is the discretisation
granularity the codebase already accepts elsewhere.

Both entry points — `run_validation.py` and `convergence_sweep.py:227` — call the
same `build_solid_problem`, so one change covers the single-run and sweep paths.

Deliberately unchanged: **the defect-free reference stays pure soil.** It is a
homogeneous half-space containing no microstructure, so `make_reference_cfg`
keeps `is_reference: True` and its uniform `C0`/`rho0`. Verified explicitly below.

`material_micro.enabled: false` reproduces the old single-material model. It
exists for A/B comparison and models nothing physical; both the script and the
solve print a warning when it is set.

---

## 6. Verification

### 6a. The assembled material itself

Built the problem through the exact sweep path and read `problem.internal_vars`
— the tensor the FEM actually assembles — at every quadrature point, rf = 4:

```
quadrature points: 340590
unique C11 : [4.32000e+08 3.33333e+10]        soil | cement
unique rho : [1600. 2300.]

quad points inside  annulus:   7797   -> all cement, full 2x2x2x2 tensor == C_iso(cement)
quad points outside annulus: 332793   -> all soil,   full tensor == C_iso(soil)

reference solve   : unique C11 [4.32e+08]  unique rho [1600.]     <- still homogeneous soil
legacy weak path  : unique C11 [3.33333e+04 4.32000e+08 3.33333e+10]   <- void | soil | cement
```

Spatial assignment was cross-checked against `geometry.in_cloak` evaluated
independently at the same points, and the full stiffness tensor compared against
`C_iso`, not just the `C11` component.

### 6b. End-to-end A/B through `sweep_to_oom_solid.sh`

Identical meshes, identical everything except the ligament material:

| rf | nodes / dof | e/px | **cement (fixed)** | soil (pre-fix) |
|---|---|---|---|---|
| 3 | 223070 / 892280 | 0.069 | **0.3131** | 0.1557 |
| 4 | 231674 / 926696 | 0.091 | **0.3061** | 0.0397 |

Soil does not merely read low — it *collapses* with refinement (−75% from rf 3→4)
while cement stays put (−2%). That instability is the fingerprint of the failure
originally reported as "killed performance".

**These `u_ratio` values are not physics.** At e/px ≈ 0.07–0.09 the mesh is ~40x
too coarse to see the ligaments; the microstructure is entirely unresolved. The
runs verify that the material now enters the solve and dominates the answer, not
what the cloak achieves. Real numbers need the production sweep at rf ≥ 130
(3 e/px).

---

## 7. How to check it has not regressed

The sweep prints both materials in its first two lines:

```
=== cloak solid = cement  E=3e+10 Pa  nu=0.2  rho=2300  (C11=3.333e+10, 77x the background)
=== background  = soil    E=3.6e+08 Pa  nu=0.25  rho=1600  (C11=4.32e+08)
```

One material, or a `material_micro.enabled=false` warning, means the regression is
back. For a direct assertion on the assembled tensor:

```bash
python -c "
import sys; sys.path.insert(0,'vendor'); sys.path.insert(0,'.')
import numpy as np, run_validation as rv
from rayleigh_cloak import load_config
from rayleigh_cloak.config import DerivedParams
base = load_config('configs/fem_base.yaml')
cfg = base.model_copy(update={'mesh': base.mesh.model_copy(update={
    'refinement_factor':4,'builder':'uniform_cloak',
    'refinement_factor_surface':6,'refinement_factor_outside':1.0}),'output_dir':'output'})
dp = DerivedParams.from_config(cfg); geom = rv._create_geometry(cfg, dp)
m = rv.generate_mesh_full(cfg, dp, geom); sub,_ = rv.extract_submesh(m, geom)
p = rv.build_solid_problem(sub, cfg, dp, geom)
print('C11:', np.unique(np.round(np.asarray(p.internal_vars[0])[...,0,0,0,0],3)))
print('rho:', np.unique(np.round(np.asarray(p.internal_vars[1]),3)))"
```

Two values each (≈3.33e10 / 4.32e8 and 2300 / 1600) means healthy. One value each
means the bug is back.

---

## 8. Open items

**The cement constants are not confirmed.** E = 30 GPa, ν = 0.2, ρ = 2300 are the
`TopoNeuralConfig` defaults — the only values recorded anywhere in this repo. The
Voigt bound puts the true solid phase somewhere in the 10–30 GPa range, but the
homogenisation dataset (`dataset/gmm_flat4.npz`, `output/dataset_30k.h5`) is not
in this repo, so the exact figures could not be checked against what the cells
were actually homogenised against. The cloak only matches its design if these are
right. They are config-only — a three-line edit in `configs/fem_base.yaml`, no
code change — so settle them before spending ~218 GB-hours at rf = 130.

**Keep the two homes in sync.** `material_micro.{E,nu,rho}` (validation) and
`optimization.topo_neural.{E_cement,nu_micro,rho_cement}` (design) must agree.
They are not currently coupled in code.

**`solver: petsc` does not work in `jax-fem-env`** on the dev box, for two
pre-existing reasons unrelated to this fix:

1. That env's PETSc is stock pip — no MUMPS, 32-bit `PetscInt`. `solver: petsc`
   fails outright in the reference solve with `Could not locate solver type
   mumps`. The Docker image is the 64-bit MUMPS build.
2. The documented fallback at `vendor/jax_fem/solver.py:93-98` does not work:
   `setFactorSolverType('mumps')` stays recorded on the PC after `setUp()` raises
   inside the `try`, so the later `ksp.solve()` re-raises. It cannot "fall back
   silently" to native LU as its comment claims.

The A/B above therefore ran with `solver: umfpack`. The production sweep needs
Docker or a MUMPS-enabled rebuild of that env.
