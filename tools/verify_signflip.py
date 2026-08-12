"""Verify J A J = A^T for the 2-D cloak discretisation, on a small mesh.

The sign-flip adjoint lets ``A^T y = b`` be solved with the FORWARD factor
(``A x = J b; y = J x``), which is what makes gradient-based optimisation fit on
a 48 GB card — jax-fem otherwise factorises A^T as a second cuDSS solver and the
two factors together overflow it at ~4.9M DOF.

The identity is a property of the discretisation (complex-symmetric system
stored as real DOFs [Re_ux, Re_uy, Im_ux, Im_uy] per node), NOT of the mesh, so
checking it on a coarse mesh certifies it for every refinement. Doing it here
keeps the check out of the optimisation's hot path, where materialising a second
copy of A^T costs several GB at the worst possible moment.

    python tools/verify_signflip.py [refinement]
"""
import sys
from pathlib import Path

_HERE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_HERE / "vendor"))
sys.path.insert(0, str(_HERE))

import numpy as np
import jax.numpy as jnp

import run_validation as rv
from rayleigh_cloak import load_config
from rayleigh_cloak.config import DerivedParams
from rayleigh_cloak.mesh import extract_submesh
from rayleigh_cloak.solver import _create_geometry
from optimize_pixels import build_density_problem
from jax_fem.solver import get_A

rf = int(sys.argv[1]) if len(sys.argv) > 1 else 8

base = load_config(str(_HERE / "configs/fem_base.yaml"))
cfg = base.model_copy(update={
    "domain": base.domain.model_copy(update={"f_star": 2.0}),
    "mesh": base.mesh.model_copy(update={
        "refinement_factor": rf, "builder": "uniform_cloak",
        "refinement_factor_surface": 3.0, "refinement_factor_outside": 0.5}),
    "output_dir": "/tmp/signflip_check"})
Path("/tmp/signflip_check").mkdir(exist_ok=True)
dp = DerivedParams.from_config(cfg)
geom = _create_geometry(cfg, dp)

full = rv.generate_mesh_full(cfg, dp, geom)
cloak, _ = extract_submesh(full, geom)
print(f"mesh: {len(cloak.points):,} nodes, {4*len(cloak.points):,} DOF (rf={rf})")

prob = build_density_problem(cloak, cfg, dp, geom, (750, 1000),
                             (dp.x_c - dp.c, dp.x_c + dp.c, dp.y_top - dp.b, dp.y_top),
                             1e-4, 1.0)
prob.set_params(jnp.ones(750 * 1000) * 0.6)
# get_A reads problem.I/J/V, which only exist after an assembly pass.
from jax_fem.solver import solver as _solve
_solve(prob, {"umfpack_solver": {}, "linear": True})
A = get_A(prob)

n = A.getSize()[0]
indptr, indices, data = A.getValuesCSR()
import scipy.sparse as sp
Acsr = sp.csr_matrix((data, indices, indptr), shape=(n, n))

vec = 4
half = vec // 2
per_node = np.concatenate([np.ones(half), -np.ones(vec - half)])
J = np.tile(per_node, n // vec + 1)[:n]

rng = np.random.default_rng(0)
v = rng.standard_normal(n)
AT_v = Acsr.T @ v
JAJ_v = J * (Acsr @ (J * v))
err = np.linalg.norm(AT_v - JAJ_v) / np.linalg.norm(AT_v)

print(f"n = {n:,},  nnz = {Acsr.nnz:,}")
print(f"||J A J v - A^T v|| / ||A^T v|| = {err:.3e}   "
      f"{'OK — sign-flip adjoint is exact' if err < 1e-10 else 'MISMATCH — do NOT use it'}")
sys.exit(0 if err < 1e-10 else 1)
