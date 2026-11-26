#!/usr/bin/env python3
"""Does the differentiable ersatz model rank designs the way the real one does?

The optimiser cannot see a traction-free hole — changing a density would mean
remeshing — so it runs on the ``weak`` path, where every pore is meshed and
filled with ersatz material at ``void_ratio``. Every number that gets QUOTED is
measured on the ``remove`` path, where the pores are genuine holes. An optimiser
is only as good as the agreement between those two, and the agreement is
**design-dependent**: a previous run measured the offset on one design, assumed
it transferred, and walked straight into the surrogate's error — the optimised
design read 0.8034 on the surrogate and validated at 0.1315.

What matters is not the absolute offset but whether the two paths RANK designs
the same way. This script measures that directly: it takes a family of canvases
(e.g. the uniform boundary offsets ``optimize_pixels.py --ls-check`` writes),
solves each on the remove path, and prints them next to the ersatz numbers.

The full mesh and the reference solve are built ONCE and reused across every
canvas — they do not depend on the design — which is what makes a five-point
sweep a single-mesh job instead of five.

    python tools/ersatz_vs_void.py configs/levelset_14x10.yaml \\
        output_levelset_14x10/ls_check/canvas_offset_*.npy
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

_HERE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_HERE))
sys.path.insert(0, str(_HERE / "vendor"))

import numpy as np
import yaml

import run_validation as rv
from jax_fem.solver import solver as jax_fem_solver
from rayleigh_cloak import load_config
from rayleigh_cloak.config import DerivedParams
from rayleigh_cloak.loss import transmitted_displacement_ratio_fixed
from rayleigh_cloak.mesh import extract_solid_submesh
from rayleigh_cloak.solver import _create_geometry

import logging
logging.getLogger("jax_fem").setLevel(logging.WARNING)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("config", help="the optimisation config (for mesh + material knobs)")
    ap.add_argument("canvases", nargs="+", help=".npy binary canvases to validate")
    ap.add_argument("--ersatz", default=None,
                    help="comma-separated ersatz u_ratios in the same order, to "
                         "print side by side and correlate")
    args = ap.parse_args()

    vc = yaml.safe_load(open(args.config)) or {}
    out_dir = (_HERE / vc.get("output_dir", "output")).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    rv.start_logging(out_dir, "ersatz_vs_void.log")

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

    print(f"=== ersatz vs void  f*={cfg.domain.f_star}  rf={cfg.mesh.refinement_factor} "
          f"builder={cfg.mesh.builder} ===")
    t0 = time.time()
    full_mesh = rv.generate_mesh_full(cfg, dp, geometry)
    print(f"  full mesh: {len(full_mesh.points):,} nodes  ({time.time()-t0:.0f}s)")
    ref_mesh, u_ref = rv.solve_reference_coarse(
        cfg, dp, geometry, solver_opts, int(vc.get("ref_refinement", rv.REF_REFINEMENT)))
    x_eval = rv.reference_eval_x(geometry, dp,
                                int(vc.get("ref_eval_points", rv.REF_EVAL_POINTS)))

    ers = ([float(x) for x in args.ersatz.split(",")] if args.ersatz else
           [float("nan")] * len(args.canvases))
    print(f"\n  {'canvas':<28} {'remove':>8} {'ersatz':>8} {'diff':>8} {'nodes':>10}")
    rows = []
    for path, e in zip(args.canvases, ers):
        canvas = np.load(path)
        # The pores become genuine holes: this is the only physically correct
        # model, and it is the one that cannot be differentiated.
        cloak_mesh, _kept = extract_solid_submesh(full_mesh, geometry, canvas, bbox)
        problem = rv.build_solid_problem(cloak_mesh, cfg, dp, geometry)
        u = np.asarray(jax_fem_solver(problem, solver_options=solver_opts)[0])
        r = float(transmitted_displacement_ratio_fixed(
            u, u_ref, cloak_mesh, ref_mesh, x_eval, dp.y_top))
        rows.append((Path(path).name, r, e))
        print(f"  {Path(path).name:<28} {r:>8.4f} {e:>8.4f} {r-e:>+8.4f} "
              f"{len(cloak_mesh.points):>10,}", flush=True)

    with open(out_dir / "ersatz_vs_void.csv", "w") as f:
        f.write("canvas,u_ratio_remove,u_ratio_ersatz\n")
        for n, r, e in rows:
            f.write(f"{n},{r:.6f},{e:.6f}\n")

    if args.ersatz and len(rows) > 2:
        a = np.array([r for _n, r, _e in rows])
        b = np.array([e for _n, _r, e in rows])
        # Pearson says "do they move together", Spearman says "is the ORDER the
        # same" — the second is what an optimiser actually needs, since it only
        # ever compares candidates.
        order_a, order_b = np.argsort(np.argsort(a)), np.argsort(np.argsort(b))
        sp = np.corrcoef(order_a, order_b)[0, 1]
        print(f"\n  Pearson  r = {np.corrcoef(a, b)[0,1]:+.4f}")
        print(f"  Spearman r = {sp:+.4f}   (ranking agreement — the one that matters)")
        print(f"  mean offset (remove - ersatz) = {np.mean(a-b):+.4f}  "
              f"spread {np.std(a-b):.4f}")
    print(f"\n  -> {out_dir/'ersatz_vs_void.csv'}")


if __name__ == "__main__":
    main()
