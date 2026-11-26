#!/usr/bin/env python3
"""Evaluate binary canvases on the ersatz model AT THEIR OWN RESOLUTION.

``optimize_pixels.py --eval-canvases`` requires the canvas to match the design
grid, because the running problem's quadrature-point -> pixel map is built from
it. This builds the problem from the CANVAS instead, which is what lets a design
be evaluated on a grid finer than the one it was optimised on.

The point: a level-set optimum generally sits at sub-pixel boundary positions,
which the design grid can only express as partially-filled pixels. A partially
filled pixel is rendered by a Voigt (linear) average — half solid gives half the
stiffness — and that badly overestimates the stiffness of a cell containing a
void, so an optimiser can gain by exploiting the modelling error rather than the
physics. Thresholding the same contour onto a 4x finer canvas removes every
partial cell while keeping the geometry, so if the gain survives it was real.

    python tools/eval_canvas_native.py configs/levelset_14x10.yaml a.npy b.npy
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

_HERE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_HERE))
sys.path.insert(0, str(_HERE / "vendor"))

import jax.numpy as jnp
import numpy as np
import yaml

import run_validation as rv
from optimize_pixels import (build_density_problem, build_surface_interpolator,
                             make_objective)
from jax_fem.solver import ad_wrapper
from rayleigh_cloak import load_config
from rayleigh_cloak.config import DerivedParams
from rayleigh_cloak.loss import _surface_mag_along_x
from rayleigh_cloak.mesh import extract_submesh
from rayleigh_cloak.solver import _create_geometry

import logging
logging.getLogger("jax_fem").setLevel(logging.WARNING)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("config")
    ap.add_argument("canvases", nargs="+")
    args = ap.parse_args()

    vc = yaml.safe_load(open(args.config)) or {}
    out_dir = (_HERE / vc.get("output_dir", "output")).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    rv.start_logging(out_dir, "eval_native.log")

    shapes = {np.load(c).shape for c in args.canvases}
    if len(shapes) != 1:
        raise SystemExit(f"all canvases must share one shape, got {shapes}")
    H, W = shapes.pop()

    base = load_config(str((_HERE / vc["fem_config"]).resolve()))
    mesh_upd = {"refinement_factor": int(vc.get("refinement_factor", 44)),
                "builder": str(vc.get("builder", "uniform_cloak"))}
    for k in ("refinement_factor_surface", "refinement_factor_outside"):
        if vc.get(k) is not None:
            mesh_upd[k] = float(vc[k])
    cfg = base.model_copy(update={
        "domain": base.domain.model_copy(update={"f_star": float(vc.get("f_star", 2.0))}),
        "mesh": base.mesh.model_copy(update=mesh_upd),
        "output_dir": str(out_dir)})
    dp = DerivedParams.from_config(cfg)
    geometry = _create_geometry(cfg, dp)
    _c, _d, bbox = rv._cloak_geometry(cfg, dp)
    solver_opts = rv._make_solver_opts(vc)
    adj_opts = dict(solver_opts); adj_opts["_is_adjoint"] = True

    px = (bbox[1]-bbox[0])/W*1e3, (bbox[3]-bbox[2])/H*1e3
    print(f"=== native-resolution ersatz eval  canvas {H}x{W}  "
          f"pixel {px[0]:.3f}x{px[1]:.3f} mm  rf={cfg.mesh.refinement_factor} ===")

    t0 = time.time()
    full_mesh = rv.generate_mesh_full(cfg, dp, geometry)
    cloak_mesh, _kept = extract_submesh(full_mesh, geometry)
    print(f"  mesh: {len(cloak_mesh.points):,} nodes  ({time.time()-t0:.0f}s)")

    ref_mesh, u_ref = rv.solve_reference_coarse(
        cfg, dp, geometry, solver_opts, int(vc.get("ref_refinement", rv.REF_REFINEMENT)))
    x_eval = rv.reference_eval_x(geometry, dp,
                                int(vc.get("ref_eval_points", rv.REF_EVAL_POINTS)))
    rxs, rmag = _surface_mag_along_x(u_ref, ref_mesh, dp.y_top)
    ref_mean = float(np.mean(np.interp(x_eval, rxs, rmag)))

    problem = build_density_problem(cloak_mesh, cfg, dp, geometry, (H, W), bbox,
                                    float(vc.get("void_ratio", 1e-6)),
                                    float(vc.get("simp_p", 1.0)))
    fwd = ad_wrapper(problem, solver_opts, adj_opts)
    lo, hi, w = build_surface_interpolator(cloak_mesh, dp.y_top, x_eval)
    u_ratio_fn, _J = make_objective(fwd, lo, hi, w, ref_mean)

    mask = np.zeros(H * W, dtype=bool)
    mask[np.asarray(problem._pix_idx_qp).ravel()[
        np.asarray(problem._in_cloak_qp).ravel()]] = True
    print(f"  design pixels read by the mesh: {mask.sum():,} of {H*W:,}")
    mj = jnp.array(mask)

    print(f"\n  {'canvas':<34} {'ersatz':>8} {'vf':>8}")
    for c in args.canvases:
        a = np.load(c).astype(np.float64)
        r = float(u_ratio_fn(jnp.where(mj, jnp.array(a.ravel()), 1.0)))
        print(f"  {Path(c).name:<34} {r:>8.4f} {a.mean():>8.4f}", flush=True)


if __name__ == "__main__":
    main()
