#!/usr/bin/env bash
# Install the standalone cloak-design-validation environment with uv.
#
#   ./install.sh              # CPU env + 64-bit MUMPS-enabled PETSc (fast big solves)
#   USE_MUMPS=0 ./install.sh  # skip MUMPS, scipy direct solver only
#
# The PETSc build uses --with-64-bit-indices (PetscInt = int64). At high refinement
# the assembled matrix passes 2**31 nonzeros, and vendor/jax_fem/solver.py casts the
# scipy CSR indices with .astype(PETSc.IntType) — on a 32-bit PETSc that downcast
# wraps silently and the solve returns garbage. See check_petsc64.py.
#
# Requires a C/Fortran compiler and MPI on the machine (PETSc builds from source).
# On Debian/Ubuntu:  sudo apt-get install build-essential gfortran libopenmpi-dev
# With USE_MUMPS=1 the PETSc build also compiles scalapack/metis/parmetis (CMake)
# and ptscotch (flex+bison) from source, so those three tools are needed too:
#                    sudo apt-get install cmake flex bison
set -euo pipefail
cd "$(dirname "$0")"

# ── 0. system build deps (Debian/Ubuntu) ─────────────────────────────
# PETSc builds from source, so it needs a C/Fortran compiler and MPI.
if command -v apt-get >/dev/null 2>&1; then
    # Base PETSc build needs a C/Fortran compiler + MPI. The MUMPS path also
    # builds scalapack/metis/parmetis (via CMake) and ptscotch (needs flex+bison)
    # from source, so a fresh machine must have those tools too — without them the
    # USE_MUMPS=1 PETSc configure fails partway through.
    pkgs=(build-essential gfortran libopenmpi-dev)
    if [ "${USE_MUMPS:-1}" = "1" ]; then
        pkgs+=(cmake flex bison)
    fi
    missing=()
    for pkg in "${pkgs[@]}"; do
        if ! dpkg -s "$pkg" >/dev/null 2>&1; then
            missing+=("$pkg")
        fi
    done
    if [ "${#missing[@]}" -gt 0 ]; then
        echo "== installing system packages: ${missing[*]} =="
        sudo apt-get update
        sudo apt-get install -y "${missing[@]}"
    else
        echo "== system build deps already present =="
    fi
fi

# ── 1. uv ────────────────────────────────────────────────────────────
if ! command -v uv >/dev/null 2>&1; then
    echo "== installing uv =="
    curl -LsSf https://astral.sh/uv/install.sh | sh
    export PATH="$HOME/.local/bin:$HOME/.cargo/bin:$PATH"
fi
uv --version

# ── 2. virtual env ───────────────────────────────────────────────────
echo "== creating .venv (python 3.12) =="
uv venv --python 3.12 .venv

# ── 3. MUMPS-enabled PETSc (default; USE_MUMPS=0 to skip), built BEFORE sync ─
if [ "${USE_MUMPS:-1}" = "1" ]; then
    echo "== building 64-bit MUMPS-enabled PETSc (this takes a while) =="
    # PETSc's metis/parmetis packages need CMake >= 3.26 and < 4. Older distros
    # (Debian bookworm ships 3.25.1) fail with "A package requires CMake version
    # 3.26.0 ... use --download-cmake"; a CMake 4.x is ignored entirely ("CMake not
    # found, needed to build METIS") because CMake 4 dropped the pre-3.5
    # cmake_minimum_required METIS still declares. Either way, hand PETSc its own.
    extra=""
    cmake_ver=$(cmake --version 2>/dev/null | head -1 | grep -oE '[0-9]+\.[0-9]+\.[0-9]+' || echo 0.0.0)
    oldest=$(printf '%s\n3.26.0\n' "$cmake_ver" | sort -V | head -1)
    if [ "$oldest" != "3.26.0" ] || [ "${cmake_ver%%.*}" -ge 4 ] 2>/dev/null; then
        echo "   cmake $cmake_ver outside [3.26, 4) -> adding --download-cmake"
        extra="--download-cmake"
    fi
    # --with-64-bit-indices makes PetscInt 64-bit so matrices past 2**31 nonzeros
    # index correctly. Do NOT add --with-64-bit-blas-indices: PETSc's MUMPS package
    # rejects it outright ("MUMPS cannot be used with with-64-bit-blas-indices"),
    # so BLAS/LAPACK must stay 32-bit-int. --download-mumps builds MUMPS in its
    # selective-64-bit mode, which pairs with either PETSc index size.
    PETSC_CONFIGURE_OPTIONS="--with-64-bit-indices --download-mumps --download-scalapack --download-metis --download-parmetis --download-ptscotch --with-debugging=0 $extra" \
        uv pip install --python .venv petsc petsc4py
fi

# ── 4. dependencies from pyproject.toml ──────────────────────────────
# petsc/petsc4py are listed only when step 3 was skipped. Naming them here with a
# 64-bit PETSc already installed risks uv resolving a different version and
# rebuilding it from the sdist WITHOUT PETSC_CONFIGURE_OPTIONS — i.e. silently
# replacing the 64-bit build with a stock 32-bit one.
echo "== installing dependencies =="
deps=(jax numpy scipy matplotlib meshio gmsh "fenics-basix>=0.9" h5py pydantic pyyaml pyfiglet)
if [ "${USE_MUMPS:-1}" != "1" ]; then
    deps+=(petsc petsc4py)
fi
uv pip install --python .venv "${deps[@]}"

# ── 5. verify the PETSc build is really 64-bit + MUMPS ───────────────
if [ "${USE_MUMPS:-1}" = "1" ]; then
    echo "== verifying 64-bit PETSc =="
    uv run --python .venv python check_petsc64.py
fi

# ── 6. vendor/ freshness ─────────────────────────────────────────────
# vendor/{rayleigh_cloak, jax_fem/solver.py, cudss_solver.py} are copies whose
# home is the nn-cloaking repo. In a standalone clone there is no parent and
# this is a no-op; checked out alongside (or inside) nn-cloaking it fails the
# install when the copies have drifted — which is exactly how the two forked
# silently before. Reconcile upstream, then: python tools/sync_vendor.py
echo "== vendor/ freshness check =="
python3 tools/sync_vendor.py --check

# ── 7. smoke test: imports resolve ───────────────────────────────────
echo "== import smoke test =="
uv run --python .venv python - <<'PY'
import sys, pathlib
sys.path.insert(0, str(pathlib.Path("vendor").resolve()))
import jax, jax_fem.solver, rayleigh_cloak, gmsh, meshio, h5py, pydantic, yaml
print("OK: jax", jax.__version__, "| jax_fem + rayleigh_cloak import fine")
PY

echo
echo "Done. Run a validation with:"
echo "    uv run --python .venv python run_validation.py configs/validate_diffusion_f2.yaml"
echo "(raise refinement_factor in the config as RAM allows; watch u_ratio converge)"
