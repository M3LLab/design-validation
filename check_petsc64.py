#!/usr/bin/env python
"""Verify the installed PETSc is a 64-bit-index build with a working MUMPS.

Used as a gate by both install.sh and the Dockerfile — exits non-zero if PetscInt
is 32-bit, so a build that silently fell back to the stock 32-bit PETSc fails loudly
instead of overflowing hours later mid-sweep.

Why 64-bit indices matter here: vendor/jax_fem/solver.py:386 hands the assembled
scipy CSR to PETSc.Mat().createAIJ() after .astype(PETSc.IntType). Once the matrix
has more than 2**31-1 nonzeros, scipy has already promoted indptr/indices to int64
and that downcast wraps silently, producing garbage indices (or an OverflowError).

Note on MUMPS: PETSc's --download-mumps always builds MUMPS in "selective 64-bit"
mode, which pairs with either PETSc index size. The factor workspace is addressed
with 64-bit integers, but the *input* matrix still goes through PetscMUMPSIntCast,
which caps n and nnz at PETSC_MUMPS_INT_MAX = 2**31-1. So 64-bit PetscInt buys a
much larger factorization, not an unbounded input matrix.
"""

import sys

import numpy as np
from petsc4py import PETSc

INT_MAX_32 = 2**31 - 1

idx = np.dtype(PETSc.IntType)
scalar = np.dtype(PETSc.ScalarType)
major, minor, patch = PETSc.Sys.getVersion()

print(f"PETSc version   : {major}.{minor}.{patch}")
print(f"PetscInt        : {idx} ({idx.itemsize * 8}-bit)")
print(f"PetscScalar     : {scalar}")
print(f"max index       : {np.iinfo(idx).max:,}")

# --- 1. index size -------------------------------------------------------
if idx.itemsize != 8:
    print(
        f"\nFAIL: PetscInt is {idx.itemsize * 8}-bit. Rebuild PETSc with "
        "--with-64-bit-indices in PETSC_CONFIGURE_OPTIONS.",
        file=sys.stderr,
    )
    sys.exit(1)

# --- 2. MUMPS is actually reachable as a factor type ---------------------
# Small SPD tridiagonal system solved with preonly+LU routed to MUMPS. If MUMPS
# is missing PETSc raises on setFactorSolverType, so this is a real check and not
# just a config-string grep.
n = 64
A = PETSc.Mat().createAIJ([n, n], nnz=3)
for i in range(n):
    A.setValue(i, i, 2.0)
    if i > 0:
        A.setValue(i, i - 1, -1.0)
    if i < n - 1:
        A.setValue(i, i + 1, -1.0)
A.assemble()

b = A.createVecLeft()
x = A.createVecRight()
b.set(1.0)

ksp = PETSc.KSP().create()
ksp.setOperators(A)
ksp.setType("preonly")
pc = ksp.getPC()
pc.setType("lu")
try:
    pc.setFactorSolverType("mumps")
except Exception as exc:  # noqa: BLE001 - want the message, whatever PETSc raises
    print(f"\nFAIL: MUMPS not available in this PETSc build — {exc}", file=sys.stderr)
    sys.exit(1)

ksp.setFromOptions()
ksp.solve(b, x)

r = b.duplicate()
A.mult(x, r)
r.axpy(-1.0, b)
resid = r.norm()
if not np.isfinite(resid) or resid > 1e-8:
    print(f"\nFAIL: MUMPS solve residual {resid:g} is not ~0", file=sys.stderr)
    sys.exit(1)

print(f"MUMPS LU solve  : ok (residual {resid:.2e})")

# --- 3. the specific downcast that used to wrap --------------------------
# Prove a >2**31 index survives the astype() in vendor/jax_fem/solver.py.
big = np.array([INT_MAX_32 + 1], dtype=np.int64).astype(PETSc.IntType, copy=False)
if int(big[0]) != INT_MAX_32 + 1:
    print(
        f"\nFAIL: index {INT_MAX_32 + 1} wrapped to {int(big[0])} on astype(PetscInt)",
        file=sys.stderr,
    )
    sys.exit(1)
print(f"index roundtrip : ok ({INT_MAX_32 + 1:,} survives astype(PetscInt))")

print("\nOK: 64-bit PETSc with MUMPS.")
print(
    f"    MUMPS input matrix still capped at n, nnz <= {INT_MAX_32:,} "
    "(PetscMUMPSIntCast); the factor workspace is 64-bit."
)
