#!/usr/bin/env bash
# Convergence sweep for the SOLID-ONLY mesh (mesh_voids: remove), starting at
# 3 e/px and sweeping upward until the machine runs out of memory — one
# refinement per subprocess. Intended for a big-memory box (see the table below).
#
# This is the sibling of sweep_to_oom.sh, updated for the new void model.
#
# WHAT'S DIFFERENT FROM sweep_to_oom.sh
#   * New void model: the microstructure pores are cut out of the mesh as genuine
#     traction-free holes (config `mesh_voids: remove`) and only the solid cement
#     is discretised — instead of filling the pores with weak "ersatz" material.
#     This is set in the CONFIG (validate_diffusion_f2_cloak.yaml already has it);
#     the script verifies it below.
#   * The memory guidance here is MEASURED on the solid mesh (~32.3 KB per
#     full-mesh node, MUMPS/PETSc), not guessed.
#
# ── MEMORY: the CLOAK solve is now the wall ──────────────────────────────────
#   The coarse-reference optimisation IS implemented now (run_validation.
#   make_reference_cfg): the defect-free REFERENCE is homogeneous, so it is solved
#   on its own mesh with the cloak annulus dropped to refinement 10, while the
#   free-surface and far-field sizing stay pinned to the cloak mesh's values —
#   the reference wave is resolved identically, it just stops paying for
#   microstructure it does not have. Set `ref_refinement:` in the config to change
#   it. convergence_sweep.py solves the reference ONCE for the whole sweep, since
#   its mesh no longer depends on refinement_factor.
#
#   So peak RAM is now set by the SOLID cloak solve, and the full mesh is only a
#   scaffold the submesh is cut from:
#
#     rf   e/px | solid DOF | est. peak RAM
#     120  2.8  |   21.1M   |   ~185 GB     <-- START
#     130  3.0  |   24.6M   |   ~218 GB
#     150  3.5  |   32.3M   |   ~293 GB
#     174  4.0  |   43.0M   |   ~399 GB
#
#   Basis: MUMPS in-core = 1.35 x 8 bytes x factor_entries, with
#   factor_entries/N = -2282 + 304.5*ln(N) (fitted to INFOG(29) over rf=5..30,
#   <0.3% error), plus a measured 10.1 KB/node for the jax-fem/scipy/PETSc side.
#   CAVEAT: that fill law is fitted to the FULL mesh. The solid mesh measured
#   25-45% LESS fill per node at rf<=30, because unresolved pores fragment the
#   connectivity — but that trend must reverse once the microstructure is
#   actually resolved (rf >= 44, 1 e/px), so the table above is the conservative
#   full-mesh-law bound. Treat it as an upper estimate, not a measurement.
#
#   Halve these again with out-of-core MUMPS if you are RAM-bound and have fast
#   scratch disk (measured -23% at rf=20, -37% at rf=30):
#     PETSC_OPTIONS="-mat_mumps_icntl_22 1" ./sweep_to_oom_solid.sh
#
#   HARD LIMIT: this PETSc is built with 32-bit indices (max 2.147e9). nnz(A) is
#   ~45.9 per DOF, and only the SOLID mesh is assembled into PETSc now, so the
#   ceiling is rf ~= 195 (the full mesh is never factorised, so its own larger nnz
#   no longer matters). Past that you need petsc/petsc4py built
#   --with-64-bit-indices; scipy promotes indptr to int64 and get_A()'s
#   .astype(PETSc.IntType) then silently WRAPS rather than raising. The loop below
#   prints a warning when the prediction crosses the limit.
#
# ── READING THE SWEEP ───────────────────────────────────────────────────────
#   * e_per_px: at/above 3.0 the microstructure is well resolved; below 1.0 the
#     mesh cannot see the cement ligaments and u_ratio is meaningless.
#   * maxu_over_p95: with the solid mesh this should stay BOUNDED and roughly flat
#     (measured ~7-17). It is no longer the ersatz-void diagnostic. If it runs away
#     now, suspect genuine mesh aliasing or a near-singular solve (e.g. a cement
#     island the connectivity filter missed), NOT weak material.
#
# Usage
#   MEM_CAP=950G ./sweep_to_oom_solid.sh                 # ~1 TB box, cap ~90% RAM
#   START=120 STEP=5 MEM_CAP=480G ./sweep_to_oom_solid.sh   # (these are the defaults)
#   PYTHON=/home/m3l/miniconda3/envs/jax-fem-env/bin/python ./sweep_to_oom_solid.sh
#   CONFIG=configs/validate_diffusion_f2_uniform.yaml ./sweep_to_oom_solid.sh
#
#   Run inside (or point PYTHON at) the env with a MUMPS-enabled PETSc — e.g. the
#   conda env `jax-fem-env`. A stock PyPI petsc4py has no MUMPS and will be far
#   more memory-hungry.

set -u
cd "$(dirname "$0")" || exit 1

CONFIG=${CONFIG:-configs/validate_diffusion_f2_cloak.yaml}
START=${START:-120}        # 2.8 e/px on the uniform_cloak builder (rf/43.4)
STEP=${STEP:-5}
MAX=${MAX:-2000}
MEM_CAP=${MEM_CAP:-}       # e.g. 950G. Empty = no cap (rely on the kernel OOM-killer).
FRESH=${FRESH:-0}          # 1 = start a new convergence.csv; 0 = append (safe to resume)
PYTHON=${PYTHON:-python}

# ── verify the config actually selects the new solid mesh ──
voids=$($PYTHON -c "import yaml;print((yaml.safe_load(open('$CONFIG')) or {}).get('mesh_voids','remove'))" 2>/dev/null)
if [ "$voids" != "remove" ]; then
    echo "!! WARNING: $CONFIG has mesh_voids='$voids' (expected 'remove')."
    echo "!! This sweep is for the solid-only mesh — set 'mesh_voids: remove' in the config,"
    echo "!! or you are sweeping the old weak-material mesh."
fi

# ── verify the cloak ligaments are CEMENT, not the soil background ──
# The cells are perforations of the cement solid phase; solving them in soil
# makes the cloak ~7x too soft (softer than its own surroundings) and u_ratio
# measures nothing. This is the check for that regression — see
# rayleigh_cloak.config.MicroMaterialConfig.
$PYTHON - "$CONFIG" <<'PY'
import sys, pathlib, yaml
sys.path.insert(0, "vendor")
from rayleigh_cloak import load_config
from rayleigh_cloak.config import DerivedParams
vc = yaml.safe_load(open(sys.argv[1])) or {}
cfg = load_config(str(pathlib.Path(".") / vc["fem_config"]))
mm, dp = cfg.material_micro, DerivedParams.from_config(cfg)
soil_C11 = dp.lam + 2 * dp.mu
if not mm.enabled:
    print("!! WARNING: material_micro.enabled=false — the cloak ligaments will be SOIL.")
    print("!! That is the pre-fix model: ~7x too soft, u_ratio is meaningless.")
else:
    cem_C11 = mm.lam + 2 * mm.mu
    print(f"=== cloak solid = cement  E={mm.E:.4g} Pa  nu={mm.nu}  rho={mm.rho:.4g}  "
          f"(C11={cem_C11:.4g}, {cem_C11/soil_C11:.0f}x the background)")
    print(f"=== background  = soil    E={2*dp.mu*(1+dp.nu):.4g} Pa  nu={dp.nu:.4g}  "
          f"rho={dp.rho0:.4g}  (C11={soil_C11:.4g})")
PY

OUT_DIR=$($PYTHON -c "import yaml;print((yaml.safe_load(open('$CONFIG')) or {}).get('output_dir','output'))")
CSV="$OUT_DIR/convergence.csv"
mkdir -p "$OUT_DIR"

echo "=== sweep_to_oom_solid: config=$CONFIG  voids=$voids  start=$START step=$STEP max=$MAX"
echo "=== mem_cap=${MEM_CAP:-<none>}  python=$PYTHON"
echo "=== csv=$CSV   (appended after every point; survives an OOM-kill)"

FIRST=1
for (( r=START; r<=MAX; r+=STEP )); do
    # Predicted sizes from the measured fit, so you can see the OOM coming.
    # Predicted sizes from the re-measured fit (see the MEMORY block above). Peak
    # now tracks the SOLID mesh, since the reference runs off a coarse mesh.
    read -r epx pf ps pg pn < <(awk -v r="$r" 'BEGIN{
        fn=352265+641.6*r*r; sn=330266+344.0*r*r;
        ent=(-2282+304.5*log(sn))*sn;
        pg=1.35*8*ent/1073741824 + 10.1*sn/1048576 + 0.5*fn/1048576;
        printf "%.1f %.2f %.2f %.0f %.2f", r/43.4, fn/1e6, sn/1e6, pg, 4*sn*45.9/1e9 }')
    echo "################ refinement=$r  (~$epx e/px)  $(date '+%F %T') ################"
    echo "     predicted: full(scaffold)=${pf}M nodes  solid=${ps}M nodes  est.peak~${pg} GB"
    awk -v n="$pn" 'BEGIN{ if (n > 2.147) printf \
        "     !! nnz(A)~%.2fe9 EXCEEDS the 32-bit PETSc index limit (2.147e9) -- needs a 64-bit-index build\n", n }'

    # --fresh only when explicitly asked, and only on the first point. Resuming a
    # sweep after an OOM (START=<next value>) must NOT wipe the rows already won.
    FRESH_FLAG=""
    if [ $FIRST -eq 1 ] && [ "$FRESH" = "1" ]; then FRESH_FLAG="--fresh"; fi
    FIRST=0

    if [ -n "$MEM_CAP" ] && command -v systemd-run >/dev/null 2>&1; then
        # Cap RAM with swap disabled so an oversized factorisation dies quickly and
        # cleanly (SIGKILL) instead of thrashing the box into swap for hours.
        systemd-run --user --scope -q \
            -p MemoryMax="$MEM_CAP" -p MemorySwapMax=0 \
            $PYTHON -u convergence_sweep.py "$CONFIG" --refinements "$r" $FRESH_FLAG
    else
        [ -n "$MEM_CAP" ] && echo "     (systemd-run unavailable; running without the $MEM_CAP cap)"
        $PYTHON -u convergence_sweep.py "$CONFIG" --refinements "$r" $FRESH_FLAG
    fi
    rc=$?

    if [ "$rc" -ne 0 ]; then
        echo "!!!! refinement=$r died with exit=$rc"
        echo "!!!! (137 / 9 = OOM-killed${MEM_CAP:+ at the $MEM_CAP cap} -> this is the memory wall)"
        echo "$r,OOM_KILLED,exit=$rc,,,,,," >> "$CSV"
        echo "!!!! STOPPING: $((r - STEP)) was the largest refinement that fit."
        break
    fi
    if tail -1 "$CSV" | grep -q FAIL; then
        echo "!!!! refinement=$r reported a caught failure (see $CSV) — STOPPING."
        break
    fi
done

echo "################ SWEEP DONE $(date '+%F %T') ################"
column -s, -t < "$CSV" 2>/dev/null || cat "$CSV"
