#!/usr/bin/env bash
# In-container smoke test (also runnable on the host with PYTHON=<env python>):
#   1. environment is importable (jax / petsc4py / gmsh / basix)
#   2. the NEW solid mesh works — void pores are cut out as holes, not filled
#   3. sweep_to_oom_solid.sh runs a couple of SMALL refinements end-to-end
#      (reference full-mesh solve + solid cloak solve) and writes convergence.csv
#   4. the sweep output is sane (rows written, max|u|/p95 bounded => solid mesh)
#
# Deliberately small (rf=3,4) so it fits a modest machine — a functional test,
# not the 3 e/px production sweep (which needs ~360 GB, see sweep_to_oom_solid.sh).
set -euo pipefail
cd "$(dirname "$0")"
PYTHON=${PYTHON:-python}
export MPLBACKEND=Agg HDF5_USE_FILE_LOCKING=FALSE

echo "############ 1. environment ############"
$PYTHON - <<'PY'
import sys
import jax, numpy, scipy, gmsh, meshio, basix
print("python  :", sys.version.split()[0])
print("jax     :", jax.__version__)
print("numpy   :", numpy.__version__, "| scipy", scipy.__version__)
try:
    from petsc4py import PETSc
    import petsc4py
    bits = numpy.dtype(PETSc.IntType).itemsize * 8
    print("petsc4py:", petsc4py.__version__, "| scalar", PETSc.ScalarType.__name__,
          "| PetscInt", f"int{bits}")
    # A 32-bit PetscInt wraps the CSR index downcast in vendor/jax_fem/solver.py
    # once the matrix passes 2**31 nonzeros — see check_petsc64.py.
    assert bits == 64, f"PETSc is {bits}-bit; rebuild with --with-64-bit-indices"
except Exception as e:
    print("petsc4py: MISSING —", e); raise
print("gmsh    :", gmsh.__version__ if hasattr(gmsh, "__version__") else "ok",
      "| meshio", meshio.__version__, "| basix ok")
PY

echo "############ 2. new mesh sanity — voids cut as holes ############"
$PYTHON - <<'PY'
import sys; sys.path.insert(0, "vendor"); sys.path.insert(0, ".")
from pathlib import Path
import numpy as np, run_validation as rv
from rayleigh_cloak import load_config
from rayleigh_cloak.config import DerivedParams
from rayleigh_cloak.mesh import extract_solid_submesh, extract_submesh
base = load_config("configs/fem_base.yaml")
cfg = base.model_copy(update={
    "domain": base.domain.model_copy(update={"f_star": 2.0}),
    "mesh": base.mesh.model_copy(update={"refinement_factor": 8, "builder": "uniform_cloak",
        "refinement_factor_surface": 6, "refinement_factor_outside": 1.0}),
    "output_dir": "output"})
dp = DerivedParams.from_config(cfg); geom = rv._create_geometry(cfg, dp)
canvas, *_r, bbox, _a, _b = rv.build_canvas(
    Path("data/optimized_params.npz"), Path("data/cell_designs_diffusion_2m"), cfg, dp)
full = rv.generate_mesh_full(cfg, dp, geom)
weak, _  = extract_submesh(full, geom)                       # defect only (old)
solid, _ = extract_solid_submesh(full, geom, canvas, bbox)   # defect + pores (new)
assert solid.cells.shape[0] < weak.cells.shape[0], "solid mesh must drop void elements"
dropped = weak.cells.shape[0] - solid.cells.shape[0]
frac = 100 * dropped / weak.cells.shape[0]
print(f"OK: full {full.cells.shape[0]} -> weak {weak.cells.shape[0]} -> solid {solid.cells.shape[0]} cells")
print(f"    void removal dropped {dropped} extra elements ({frac:.0f}%) as traction-free holes")
PY

echo "############ 3. sweep_to_oom_solid.sh at small refinement (rf=3,4) ############"
rm -f output_cloak/convergence.csv
START=3 STEP=1 MAX=4 MEM_CAP= FRESH=1 PYTHON="$PYTHON" \
    ./sweep_to_oom_solid.sh 2>&1 | tee sweep_test.out
if grep -q "DMUMPS" sweep_test.out; then
    echo "   -> confirmed: solves ran through MUMPS"
else
    echo "   -> note: MUMPS banner not seen (PETSc native LU fallback); fine at this size"
fi

echo "############ 4. check sweep results ############"
$PYTHON - <<'PY'
import csv, math
rows = list(csv.DictReader(open("output_cloak/convergence.csv")))
rows = [r for r in rows if r.get("u_ratio") not in (None, "", "OOM_KILLED")]
assert rows, "no valid rows written by the sweep"
for r in rows:
    ur, sp = float(r["u_ratio"]), float(r["maxu_over_p95"])
    assert math.isfinite(ur) and math.isfinite(sp), f"non-finite result: {r}"
    print(f"  rf={r['refinement']:>3}  nodes={r['nodes']:>8}  e/px={r['e_per_px']}  "
          f"u_ratio={ur:.4f}  max|u|/p95={sp:.1f}  rss={r['peak_rss_gb']}GB")
sp = max(float(r["maxu_over_p95"]) for r in rows)
assert sp < 1e4, f"max|u|/p95 blew up ({sp}) — not the solid mesh?"
print(f"OK: sweep wrote {len(rows)} rows; max|u|/p95={sp:.1f} bounded (solid mesh, pores as holes)")
PY
echo "############ ALL TESTS PASSED ############"
