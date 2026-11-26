"""Gradient-based pixel-level topology optimisation of the tiled triangular cloak.

What this does
--------------
Optimises the ~250k cement/void pixels of the cloak annulus directly against the
*pixel-resolved* FEM objective — the same ``u_ratio`` that ``run_validation.py``
reports — instead of going through per-cell homogenisation. The design variable
is one density per micro-pixel; the gradient comes from the adjoint
(``jax_fem.solver.ad_wrapper``), so its cost is one extra linear solve, not one
solve per variable. That is the only reason a 250k-variable problem is tractable
at ~1-2 min per iteration.

Why the model differs from ``mesh_voids: remove``
-------------------------------------------------
Validation meshes the pores as genuine traction-free holes, which is the
physically correct model and what the 0.755 number was measured with. That is
**not differentiable**: changing a density would require remeshing. So the
optimisation runs on the ``mesh_voids: weak`` path, where every pixel is meshed
and carries an interpolated material:

    lam(rho) = lam_cement * (v + (1-v) * rho_bar^p)      v = void_ratio
    mu (rho) = mu_cement  * (v + (1-v) * rho_bar^p)
    rho_mass = rho_cement * (v + (1-v) * rho_bar^p)

Stiffness and mass share the same interpolation, so the ersatz void has the same
wave speed as the solid and cannot host the spurious slow modes that plague
naive SIMP in dynamics (this is why ``max|u|/p95`` stays O(1) here). The final
design is re-validated on the ``remove`` path, which is the number to quote.

Density -> binary
-----------------
Continuous rho in [0,1] with a cone filter (radius in pixels, enforces a minimum
feature size and kills checkerboarding) and a tanh-Heaviside projection whose
sharpness ``beta`` is annealed upward. By high beta the field is essentially
binary, so thresholding at the end costs almost nothing. Nobody solves a 250k
binary problem combinatorially; this is the standard continuation route.

Usage
-----
    python optimize_pixels.py configs/optimize_f2.yaml            # full run
    python optimize_pixels.py configs/optimize_f2.yaml --probe    # 1 fwd+grad only
"""
from __future__ import annotations

import argparse
import os
import resource
import sys
import time
from pathlib import Path

_HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(_HERE / "vendor"))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import yaml

os.environ.setdefault("HDF5_USE_FILE_LOCKING", "FALSE")

import jax
import jax.numpy as jnp

import run_validation as rv
from rayleigh_cloak import load_config
from rayleigh_cloak.config import DerivedParams
from rayleigh_cloak.loss import displacement_magnitude
from rayleigh_cloak.materials import C_iso
from rayleigh_cloak.mesh import extract_submesh
from rayleigh_cloak.problem import (
    RayleighCloakProblem, _make_dirichlet_bc, _make_top_surface,
)
from rayleigh_cloak.absorbing import make_xi_profile
from rayleigh_cloak.solver import _create_geometry
from jax_fem.solver import ad_wrapper
from jax_fem.mma import MMA

import levelset as ls

import logging
logging.getLogger("jax_fem").setLevel(logging.WARNING)


def _rss_gb() -> float:
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0 / 1024.0


# ── differentiable pixel problem ────────────────────────────────────

class DensityPixelProblem(RayleighCloakProblem):
    """Pixel problem whose material is a *differentiable* function of density.

    ``run_validation.PixelMaterialProblem`` reads ``canvas[row, col] > 0.5`` —
    a hard threshold on an integer lookup, so d(material)/d(design) is zero
    everywhere and the design is invisible to the adjoint. Here the same
    nearest-pixel lookup is kept (it is exact: each quadrature point belongs to
    exactly one pixel, and the gradient w.r.t. pixel k is just the sum over the
    quadrature points that land in it — the element-density scheme), but it
    returns the *density* and the material is interpolated from it.

    ``set_params`` rebuilds ``internal_vars`` from the design vector on every
    call, which is what lets ``ad_wrapper`` differentiate through the solve.
    """

    def custom_init(self):
        geo = self._geometry
        x_min, x_max, y_min, y_max = type(self)._cloak_bbox
        H_pix, W_pix = type(self)._canvas_shape
        inv_dx, inv_dy = 1.0 / (x_max - x_min), 1.0 / (y_max - y_min)

        # Quadrature-point -> pixel index, and the in-cloak mask. Both are fixed
        # for the whole optimisation (the mesh never moves), so they are built
        # once here rather than per iteration.
        def _pix_idx(x):
            xn = (x[0] - x_min) * inv_dx
            yn = (x[1] - y_min) * inv_dy
            col = jnp.clip((xn * W_pix).astype(jnp.int32), 0, W_pix - 1)
            row = jnp.clip(((1.0 - yn) * H_pix).astype(jnp.int32), 0, H_pix - 1)
            return row * W_pix + col

        qp = self.physical_quad_points
        self._pix_idx_qp = jax.vmap(jax.vmap(_pix_idx))(qp)              # (n_el, n_q)
        self._in_cloak_qp = jax.vmap(jax.vmap(geo.in_cloak))(qp)         # (n_el, n_q)
        self._xi_qp = jax.vmap(jax.vmap(type(self).__dict__["_xi_fn"]))(qp)

        # A valid initial state so the problem can be built before set_params.
        self.set_params(jnp.ones(H_pix * W_pix))

    def set_params(self, rho_full):
        """``rho_full``: (H*W,) projected density over the whole canvas grid.

        Only entries under the cloak annulus can influence anything — the
        ``in_cloak`` mask discards the rest — but taking the full grid keeps this
        a plain gather, which differentiates cleanly and avoids a scatter.
        """
        cls = type(self)
        lam_s, mu_s, rho_s = cls._lam_solid, cls._mu_solid, cls._rho_solid
        lam0, mu0, rho0 = cls._lam_soil, cls._mu_soil, cls._rho0
        v, p = cls._void_ratio, cls._simp_p

        rho_qp = rho_full[self._pix_idx_qp]                              # (n_el, n_q)
        # Same interpolation for stiffness and mass => wave speed in the ersatz
        # void equals the solid's, so no spurious low-frequency void modes.
        w = v + (1.0 - v) * rho_qp ** p
        lam_qp = jnp.where(self._in_cloak_qp, lam_s * w, lam0)
        mu_qp = jnp.where(self._in_cloak_qp, mu_s * w, mu0)
        rho_m = jnp.where(self._in_cloak_qp, rho_s * w, rho0)

        C_qp = jax.vmap(jax.vmap(C_iso))(lam_qp, mu_qp)
        self.internal_vars = [C_qp, rho_m, self._xi_qp]


def build_density_problem(mesh, cfg, dp, geometry, canvas_shape, cloak_bbox,
                          void_ratio, simp_p):
    mm = cfg.material_micro
    Cls = type("DensityPixelInstance", (DensityPixelProblem,), {
        "_omega": dp.omega, "_geometry": geometry, "_is_reference": False,
        "_C0": C_iso(dp.lam, dp.mu), "_rho0": dp.rho0,
        "_xi_fn": make_xi_profile(dp),
        "_x_src": dp.x_src, "_sigma_src": dp.sigma_src, "_F0": dp.F0,
        "_cell_decomp": None, "_n_C_params": cfg.cells.n_C_params,
        "_source_type": cfg.source.source_type, "_wave_type": cfg.source.wave_type,
        "_lam_param": dp.lam, "_mu_param": dp.mu,
        "_lam_solid": mm.lam, "_mu_solid": mm.mu, "_rho_solid": mm.rho,
        "_lam_soil": dp.lam, "_mu_soil": dp.mu,
        "_canvas_shape": canvas_shape, "_cloak_bbox": cloak_bbox,
        "_void_ratio": void_ratio, "_simp_p": simp_p,
    })
    return Cls(mesh=mesh, vec=4, dim=2, ele_type=cfg.mesh.ele_type,
               dirichlet_bc_info=_make_dirichlet_bc(dp),
               location_fns=[_make_top_surface(dp)])


# ── differentiable surface metric ───────────────────────────────────

def build_surface_interpolator(cloak_mesh, y_top, x_eval):
    """Fixed linear map from the cloak solution to |u| at the eval x-positions.

    ``transmitted_displacement_ratio_fixed`` uses ``np.interp``, which is opaque
    to JAX. The mesh is frozen during optimisation, so the interpolation is a
    constant sparse operator: precompute the bracketing surface-node pair and
    weight for each eval position once, and the metric becomes differentiable
    (and much cheaper) for free.
    """
    pts = np.asarray(cloak_mesh.points)
    atol = 1e-6 * max(1.0, float(np.ptp(pts[:, 1])))
    top = np.where(np.isclose(pts[:, 1], y_top, atol=atol))[0]
    xs = pts[top, 0]
    order = np.argsort(xs)
    top, xs = top[order], xs[order]

    hi = np.clip(np.searchsorted(xs, x_eval), 1, len(xs) - 1)
    lo = hi - 1
    span = np.maximum(xs[hi] - xs[lo], 1e-30)
    w = np.clip((x_eval - xs[lo]) / span, 0.0, 1.0)
    return jnp.array(top[lo]), jnp.array(top[hi]), jnp.array(w)


def _mag(u_sel):
    """|u| on already-gathered nodes, with an epsilon under the sqrt.

    Two traps here, both of which produce NaN gradients rather than wrong
    numbers, so they are invisible until the adjoint reports rel_res = nan:

    1. Gather BEFORE taking the magnitude. Computing |u| over all nodes and then
       indexing makes the VJP evaluate d(sqrt)/du at *every* node — including
       Dirichlet-constrained ones where u = 0, where it is infinite. Multiplied
       by a zero cotangent that is inf*0 = NaN, which then poisons the whole
       gradient.
    2. Even on the gathered nodes, sqrt is not differentiable at 0, so keep a
       floor under it.
    """
    return jnp.sqrt(jnp.sum(u_sel ** 2, axis=-1) + 1e-30)


def make_objective(fwd, idx_lo, idx_hi, w, ref_mean):
    """J = (u_ratio - 1)^2, differentiable in the projected density.

    Returns u_ratio as an aux output so one value_and_grad call yields both the
    objective and the reported metric — recomputing u_ratio separately would
    cost a second full forward solve per iteration (~45 s at 4.9M DOF).
    """
    def _ratio(rho_full):
        u = fwd(rho_full)[0]
        at_x = (1.0 - w) * _mag(u[idx_lo]) + w * _mag(u[idx_hi])
        return jnp.mean(at_x) / ref_mean

    def J_with_ratio(rho_full):
        r = _ratio(rho_full)
        return (r - 1.0) ** 2, r

    return _ratio, J_with_ratio


# ── filter + projection ─────────────────────────────────────────────

def make_cone_filter(radius_px):
    """Cone (linear-hat) filter on the canvas grid; identity when radius <= 0.

    A filter normally buys a minimum feature size and kills checkerboarding, and
    it is standard in density topology optimisation. It is actively harmful
    HERE, and the reason is specific to this problem: the cloak's ligaments are
    ~2.8 px wide at 1 element/pixel, i.e. already at the resolution limit, so any
    blur eats the load-bearing cross-section. Measured on the warm start
    (u_ratio 0.6897 unfiltered):

        r=2, beta=1  -> 0.2517  (43.9% gray)
        r=2, beta=8  -> 0.3916  ( 8.1% gray)
        r=2, beta=16 -> 0.5253  ( 1.4% gray)
        r=2, beta=32 -> 0.6076  ( 0.1% gray)   <- still -12% at ~zero gray

    The last row is the telling one: with essentially no gray left, the design
    is still 12% worse, because filtering leaves boundary pixels at rho ~ 0.95
    rather than 1. So the cost is not intermediate density, it is softened
    ligament edges, and no amount of beta fixes it.

    Disabling the filter is safe for the warm start specifically because the
    tanh projection is exact at the ends: project(0)=0 and project(1)=1 for
    every beta. So an unfiltered binary design maps to itself at any beta, and
    the optimisation starts from exactly the design we validated.
    """
    if radius_px <= 0:
        return lambda rho_2d: rho_2d
    r = int(max(1, round(radius_px)))
    ax = np.arange(-r, r + 1)
    X, Y = np.meshgrid(ax, ax, indexing="ij")
    k = np.maximum(0.0, r - np.sqrt(X ** 2 + Y ** 2))
    k /= k.sum()
    kern = jnp.array(k)[None, None]

    def apply(rho_2d):
        out = jax.lax.conv_general_dilated(
            rho_2d[None, None], kern, (1, 1), "SAME")
        return out[0, 0]

    return apply


def project(rho, beta, eta=0.5):
    """tanh Heaviside. beta -> inf drives the field binary."""
    if beta <= 1e-6:
        return rho
    tb = jnp.tanh(beta * eta)
    return (tb + jnp.tanh(beta * (rho - eta))) / (tb + jnp.tanh(beta * (1.0 - eta)))


# ── frozen gate mask ────────────────────────────────────────────────

def gate_mask(H, W, cell_px, n_x, n_y, gate=(10, 15), width=5):
    """Pixels the CA generator freezes: the border gates on all four cell edges.

    Every dataset cell has solid pixels 10-14 and 35-39 on each edge, which is
    what makes neighbouring cells load-compatible by construction (100% of 20k
    dataset cells, verified previously). Holding them solid preserves that
    interface property through the optimisation instead of letting the optimiser
    quietly sever the load path.
    """
    m = np.zeros((H, W), dtype=bool)
    g0, g1 = gate
    lo = np.arange(g0, g1)
    hi = lo + (cell_px // 2)
    cols = np.concatenate([lo, hi])
    for iy in range(n_y):
        for ix in range(n_x):
            r0, c0 = iy * cell_px, ix * cell_px
            m[r0 + cols, c0] = True                    # left edge
            m[r0 + cols, c0 + cell_px - 1] = True      # right edge
            m[r0, c0 + cols] = True                    # bottom edge
            m[r0 + cell_px - 1, c0 + cols] = True      # top edge
    return m


# ── canvas resampling / warm start on an arbitrary cell grid ────────

def resample_canvas(canvas, out_shape, threshold=0.5):
    """Exact area-average resample of a binary canvas, then re-threshold.

    Both canvases cover the SAME physical cloak bounding box, so this is a
    change of pixel size, not of geometry: a feature keeps its metric width and
    only its width *in pixels* changes. Area averaging (rather than nearest) is
    what makes that true — it conserves the solid area of every source pixel, so
    the volume fraction is preserved to the thresholding error instead of being
    biased by which source pixel happens to sit under a target centre.

    Implemented as ``Wy @ canvas @ Wx.T`` with 1-D overlap-weight matrices, which
    is exact for any (even non-integer) ratio and costs one dense matmul.
    """
    H_in, W_in = canvas.shape
    H_out, W_out = out_shape

    def _weights(n_in, n_out):
        # edges of the target bins measured in source-pixel units
        e = np.linspace(0.0, n_in, n_out + 1)
        lo, hi = e[:-1, None], e[1:, None]
        src_lo = np.arange(n_in)[None, :]
        src_hi = src_lo + 1.0
        ov = np.clip(np.minimum(hi, src_hi) - np.maximum(lo, src_lo), 0.0, None)
        return ov / ov.sum(axis=1, keepdims=True)

    Wy, Wx = _weights(H_in, H_out), _weights(W_in, W_out)
    frac = Wy @ canvas.astype(np.float64) @ Wx.T
    return (frac > threshold).astype(np.uint8), frac


def upsample_nearest(canvas, out_shape):
    """Nearest-neighbour blow-up; used only to compare two pixel grids on ONE mesh."""
    H_out, W_out = out_shape
    ri = np.minimum((np.arange(H_out) * canvas.shape[0]) // H_out, canvas.shape[0] - 1)
    ci = np.minimum((np.arange(W_out) * canvas.shape[1]) // W_out, canvas.shape[1] - 1)
    return canvas[np.ix_(ri, ci)]


def load_warm_canvas(vc, cfg, dp):
    """Warm-start canvas on the *target* cell grid.

    Two sources, both tied to the same cloak bbox:

    ``init_canvas``  a ``best_design.npz`` written by a previous pixel run — the
                     strongest available start, since it already contains that
                     run's improvement (0.8340 validated for the finetuned one);
    otherwise        tile ``cell_designs`` through ``rv.build_canvas``, i.e. the
                     generated per-cell microstructures at their own grid.

    If ``grid.n_x/n_y/cell_px`` ask for a different decomposition than the source
    canvas has, the canvas is area-resampled onto it. The macro geometry is
    untouched by that: only the design's pixel size changes.
    """
    grid = vc.get("grid") or {}
    src_kind = "canvas"
    if vc.get("init_canvas"):
        npz = np.load(str((_HERE / vc["init_canvas"]).resolve()))
        canvas = np.asarray(npz["canvas_binary"]).astype(np.uint8)
        n_x_s, n_y_s = int(npz["n_x"]), int(npz["n_y"])
        cell_px_s = int(npz["cell_px"])
        _c, _d, bbox = rv._cloak_geometry(cfg, dp)
        print(f"  warm start: {vc['init_canvas']}  "
              f"(u_ratio {float(npz['u_ratio']):.4f} on its own weak-void model, "
              f"iter {int(npz['iteration'])})")
    else:
        src_kind = "tiled"
        canvas, (n_x_s, n_y_s), (cell_px_s, W_c), bbox, _, _ = rv.build_canvas(
            (_HERE / vc["params"]).resolve(),
            (_HERE / vc["cell_designs"]).resolve(), cfg, dp)
        if cell_px_s != W_c:
            raise ValueError(f"non-square source cells {cell_px_s}x{W_c}")

    n_x = int(grid.get("n_x", n_x_s))
    n_y = int(grid.get("n_y", n_y_s))
    cell_px = int(grid.get("cell_px", cell_px_s))
    src = canvas.copy()
    tgt_shape = (n_y * cell_px, n_x * cell_px)
    if tgt_shape != canvas.shape:
        canvas, _ = resample_canvas(canvas, tgt_shape)
        print(f"  regridded {src_kind} canvas {src.shape[0]}x{src.shape[1]} "
              f"(cells {n_x_s}x{n_y_s} of {cell_px_s}px) -> "
              f"{tgt_shape[0]}x{tgt_shape[1]} (cells {n_x}x{n_y} of {cell_px}px); "
              f"volume fraction {src.mean():.4f} -> {canvas.mean():.4f}")
    return canvas, src, (n_x, n_y), cell_px, bbox


# ── main ────────────────────────────────────────────────────────────

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("config")
    ap.add_argument("--probe", action="store_true",
                    help="One forward + one gradient, report time/memory, exit.")
    ap.add_argument("--void-sweep", default=None,
                    help="Comma-separated void_ratio values. Evaluates the BINARY "
                         "warm start (no filter, no projection) at each, reusing "
                         "one mesh, and compares against the remove-path truth. "
                         "Tests whether the soft-kill/hard-kill gap is a void "
                         "STIFFNESS effect (closes as ratio->0) or STRUCTURAL "
                         "(island dropping / mesh), which no ratio can fix.")
    ap.add_argument("--fdcheck", action="store_true",
                    help="Directional finite-difference check of the adjoint "
                         "gradient. Two extra forward solves; do this before "
                         "trusting a long run.")
    ap.add_argument("--eval", action="store_true",
                    help="Evaluate u_ratio of the warm start under several "
                         "parameterisations (no filter; filter+beta sweep), "
                         "reusing one mesh. Isolates whether a low u_ratio comes "
                         "from the weak-void model or from a too-soft projection.")
    ap.add_argument("--warm-check", action="store_true",
                    help="Evaluate the warm start BEFORE and AFTER the regrid on "
                         "one shared mesh (the coarse canvas is blown back up to "
                         "the source pixel grid, so the FEM discretisation is "
                         "identical and the only difference is the design). "
                         "Quantifies what the regrid cost.")
    ap.add_argument("--ls-check", action="store_true",
                    help="Level-set representation gate: binary -> phi -> area "
                         "fraction round trip, then u_ratio for uniform "
                         "sub-pixel boundary offsets. Answers (a) does the VOF "
                         "rendering reproduce the design, (b) can the objective "
                         "see motion finer than one pixel. Run before any "
                         "level-set optimisation.")
    ap.add_argument("--eval-canvases", nargs="+", default=None,
                    help="Evaluate each .npy BINARY canvas on the ersatz path, "
                         "reusing one mesh. Pair with tools/ersatz_vs_void.py on "
                         "the same files to compare the two models on identical "
                         "geometry — which a phi offset does NOT do, because "
                         "thresholding either discards the offset or jumps a "
                         "whole sub-cell.")
    ap.add_argument("--iters", type=int, default=None)
    args = ap.parse_args()

    vc = yaml.safe_load(open(args.config)) or {}
    out_dir = (_HERE / vc.get("output_dir", "output_opt")).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    rv.start_logging(out_dir, "optimize.log")

    f_star = float(vc.get("f_star", 2.0))
    refinement = int(vc.get("refinement_factor", 44))
    void_ratio = float(vc.get("void_ratio", 1e-4))
    simp_p = float(vc.get("simp_p", 1.0))
    vol_frac = float(vc.get("volume_fraction", 0.0)) or None
    filt_r = float(vc.get("filter_radius_px", 2.0))
    max_iters = int(args.iters or vc.get("max_iters", 120))
    move = float(vc.get("movelimit", 0.15))
    beta_sched = vc.get("beta_schedule", [[0, 1], [40, 2], [70, 4], [95, 8], [110, 16]])

    base = load_config(str((_HERE / vc["fem_config"]).resolve()))
    mesh_upd = {"refinement_factor": refinement,
                "builder": str(vc.get("builder", "uniform_cloak"))}
    for k in ("refinement_factor_surface", "refinement_factor_outside"):
        if vc.get(k) is not None:
            mesh_upd[k] = float(vc[k])
    cfg = base.model_copy(update={
        "domain": base.domain.model_copy(update={"f_star": f_star}),
        "mesh": base.mesh.model_copy(update=mesh_upd),
        "output_dir": str(out_dir)})
    dp = DerivedParams.from_config(cfg)
    geometry = _create_geometry(cfg, dp)

    print(f"=== pixel topology optimisation  f*={f_star}  rf={refinement} "
          f"ele={cfg.mesh.ele_type} builder={cfg.mesh.builder} ===")
    print(f"  void_ratio={void_ratio:g}  simp_p={simp_p}  filter_r={filt_r}px  "
          f"movelimit={move}  max_iters={max_iters}")

    # starting canvas = the current best design (warm start, not from scratch),
    # regridded onto the requested cell decomposition if one is given.
    canvas, canvas_src, (n_x, n_y), H_c, cloak_bbox = load_warm_canvas(vc, cfg, dp)
    H, W = canvas.shape
    pix_dx = (cloak_bbox[1] - cloak_bbox[0]) / W
    pix_dy = (cloak_bbox[3] - cloak_bbox[2]) / H
    print(f"  canvas {H}x{W} = {H*W:,} px  (cells {n_x}x{n_y} of {H_c}x{H_c})  "
          f"pixel {pix_dx*1e3:.3f}x{pix_dy*1e3:.3f} mm")

    from rayleigh_cloak.mesh import _resolve_mesh_sizes
    _h_elem, h_in, _h_out, _h_surf = _resolve_mesh_sizes(cfg, dp)
    print(f"  mesh h_in = {h_in*1e3:.3f} mm -> {pix_dx/h_in:.2f} x {pix_dy/h_in:.2f} "
          f"elements per design pixel")

    t0 = time.time()
    full_mesh = rv.generate_mesh_full(cfg, dp, geometry)
    cloak_mesh, kept = extract_submesh(full_mesh, geometry)   # keep pores (weak path)
    n_dof = 4 * len(cloak_mesh.points)
    print(f"  mesh: {len(cloak_mesh.points):,} nodes, {cloak_mesh.cells.shape[0]:,} "
          f"cells, {n_dof:,} DOF   ({time.time()-t0:.0f}s)")

    solver_opts = rv._make_solver_opts(vc)
    adj_opts = dict(solver_opts)
    adj_opts["_is_adjoint"] = True

    ref_ref = int(vc.get("ref_refinement", rv.REF_REFINEMENT))
    ref_mesh, u_ref = rv.solve_reference_coarse(cfg, dp, geometry, solver_opts, ref_ref)
    x_eval = rv.reference_eval_x(geometry, dp, int(vc.get("ref_eval_points",
                                                          rv.REF_EVAL_POINTS)))
    # reference |u| at the eval positions is a constant of the optimisation
    from rayleigh_cloak.loss import _surface_mag_along_x
    rxs, rmag = _surface_mag_along_x(u_ref, ref_mesh, dp.y_top)
    ref_mean = float(np.mean(np.interp(x_eval, rxs, rmag)))
    print(f"  reference: {len(ref_mesh.points):,} nodes @ rf={ref_ref}, "
          f"{len(x_eval)} eval points, mean|u_ref| = {ref_mean:.4e}")

    problem = build_density_problem(cloak_mesh, cfg, dp, geometry, (H, W),
                                    cloak_bbox, void_ratio, simp_p)
    fwd = ad_wrapper(problem, solver_opts, adj_opts)
    idx_lo, idx_hi, wgt = build_surface_interpolator(cloak_mesh, dp.y_top, x_eval)
    u_ratio_fn, J_fn = make_objective(fwd, idx_lo, idx_hi, wgt, ref_mean)

    # design domain: pixels that any quadrature point inside the cloak reads
    pix_idx = np.asarray(problem._pix_idx_qp).ravel()
    in_cl = np.asarray(problem._in_cloak_qp).ravel()
    design_mask = np.zeros(H * W, dtype=bool)
    design_mask[pix_idx[in_cl]] = True
    if bool(vc.get("freeze_gates", True)):
        gates = gate_mask(H, W, H_c, n_x, n_y).ravel() & design_mask
    else:
        # The gate freeze exists to keep GENERATED cells load-compatible at their
        # dataset positions (pixels 10-14 / 35-39 of a 50 px cell). After a
        # regrid those positions no longer correspond to anything in the source
        # design, and a directly-designed pixel field is not drawn from the
        # catalog, so there is nothing to preserve — freezing them would only
        # remove design freedom.
        gates = np.zeros(H * W, dtype=bool)
    free = design_mask & ~gates
    print(f"  design pixels: {design_mask.sum():,} in cloak, "
          f"{gates.sum():,} frozen gates, {free.sum():,} free")

    filt = make_cone_filter(filt_r)
    rho0_full = jnp.array(canvas.astype(np.float64).ravel())
    free_j, gates_j = jnp.array(free), jnp.array(gates)

    def to_physical(rho_free_full, beta):
        """design vector -> filtered, projected, gate-locked density on the grid"""
        r = filt(rho_free_full.reshape(H, W)).ravel()
        r = project(r, beta)
        r = jnp.where(gates_j, 1.0, r)          # gates stay solid
        return jnp.where(jnp.array(design_mask), r, 1.0)   # outside cloak unused

    def objective(rho_vec, beta):
        return J_fn(to_physical(rho_vec, beta))

    val_and_grad = jax.value_and_grad(objective, has_aux=True)

    # ── level-set parameterisation ──────────────────────────────────
    # phi lives on a k-times finer sub-grid than the design pixels, so the
    # contour can be placed more finely than one element can render it. The
    # material still reaches the solver as one density per element, via the
    # area fraction — that is the approximation --ls-check exists to measure.
    ls_k = int(vc.get("phi_subgrid", 2))
    # Band width in SUB-CELLS, converted to the design-pixel units phi is
    # measured in. One sub-cell is the only value that round-trips exactly: the
    # signed distance of a binary canvas is +-0.5 sub-cells at the boundary, so
    # a one-sub-cell band maps those back to exactly 1 and 0 and leaves no
    # partial cell anywhere until the contour actually moves. A band of one
    # DESIGN pixel at k=2 instead leaves 75% of the design partially filled at
    # zero displacement (measured), which is the grayness that costs 43% of
    # u_ratio.
    ls_w = float(vc.get("phi_band_sub", 1.0)) / ls_k
    Hs, Ws = H * ls_k, W * ls_k
    area_fraction = ls.make_area_fraction(H, W, ls_k, ls_w)
    mask_full = jnp.array(design_mask)

    def to_physical_ls(phi_flat):
        return jnp.where(mask_full, area_fraction(phi_flat.reshape(Hs, Ws)), 1.0)

    def objective_ls(phi_flat):
        return J_fn(to_physical_ls(phi_flat))

    val_and_grad_ls = jax.value_and_grad(objective_ls, has_aux=True)

    # ── void_ratio sweep: is the soft/hard-kill gap stiffness or structure? ──
    if args.void_sweep:
        mask_j = jnp.array(design_mask)

        def phys_raw(rho):                      # binary, no filter, no projection
            return jnp.where(mask_j, jnp.where(gates_j, 1.0, rho), 1.0)

        p_raw = phys_raw(rho0_full)
        print("\n  Standard SIMP practice is E_min/E0 ~ 1e-9; the 1e-4 used earlier")
        print("  is ~1e5 too stiff (void = 3.3 MPa, a real solid, not a hole).")
        print(f"\n  {'void_ratio':>12} {'u_ratio':>9} {'vs remove':>10}")
        REMOVE_TRUTH = 0.7618          # same design, same mesh knobs, pores cut out
        for v in [float(x) for x in args.void_sweep.split(",") if x.strip()]:
            type(problem)._void_ratio = v      # set_params reads this at call time
            r = float(u_ratio_fn(p_raw))
            print(f"  {v:>12.0e} {r:>9.4f} {r - REMOVE_TRUTH:>+10.4f}", flush=True)
        print(f"\n  remove-path truth for this design/mesh = {REMOVE_TRUTH:.4f}")
        return

    # ── finite-difference check of the adjoint gradient ─────────────
    if args.fdcheck:
        beta = 1.0
        (J0, r0), g = val_and_grad(rho0_full, beta)
        J0, g = float(J0), np.asarray(g)
        rng = np.random.default_rng(0)
        d = np.zeros_like(g)
        # Random direction on the free pixels only, pointing INTO the box so the
        # perturbation is not clipped: away from whichever bound each pixel is on.
        r0v = np.asarray(rho0_full)
        d[free] = np.where(r0v[free] > 0.5, -1.0, 1.0) * rng.uniform(0.5, 1.0,
                                                                    int(free.sum()))
        d /= np.linalg.norm(d)
        gd = float(g @ d)
        print(f"\n  J0 = {J0:.8f}   u_ratio = {float(r0):.6f}")
        print(f"  <g,d> (adjoint)      = {gd:+.6e}")
        print(f"  {'h':>8} {'(J(x+hd)-J0)/h':>18} {'rel. err':>10}")
        for h in (1e-2, 1e-3):
            (Jh, _), _ = val_and_grad(rho0_full + h * jnp.array(d), beta)
            fd = (float(Jh) - J0) / h
            print(f"  {h:>8.0e} {fd:>18.6e} {abs(fd-gd)/max(abs(gd),1e-30):>10.2%}",
                  flush=True)
        return

    # ── eval: which stage of the parameterisation costs performance? ─
    if args.eval:
        mask_j = jnp.array(design_mask)

        def phys_raw(rho):                      # no filter, no projection
            return jnp.where(mask_j, jnp.where(gates_j, 1.0, rho), 1.0)

        print("\n  parameterisation           u_ratio   gray%   vol")
        r = float(u_ratio_fn(phys_raw(rho0_full)))
        g = np.asarray(phys_raw(rho0_full))[design_mask]
        print(f"  {'binary (no filt/proj)':<25} {r:7.4f}  "
              f"{100*np.mean((g>0.05)&(g<0.95)):5.2f}  {g.mean():.3f}")
        for beta in (1.0, 4.0, 8.0, 16.0, 32.0, 64.0):
            p = to_physical(rho0_full, beta)
            r = float(u_ratio_fn(p))
            g = np.asarray(p)[design_mask]
            print(f"  {'filter r=%.1f, beta=%-4g' % (filt_r, beta):<25} {r:7.4f}  "
                  f"{100*np.mean((g>0.05)&(g<0.95)):5.2f}  {g.mean():.3f}", flush=True)
        return

    # ── what did the regrid cost? ───────────────────────────────────
    #
    # The two canvases are compared on ONE mesh: the regridded (coarse-pixel)
    # design is blown back up to the source pixel grid with nearest-neighbour,
    # which reproduces its geometry exactly (every coarse pixel is a union of
    # source pixels up to the grid ratio) without changing the discretisation.
    # So any difference in u_ratio is the DESIGN change from resampling, not a
    # mesh effect — which is the thing worth measuring before optimising on it.
    if args.warm_check:
        mask_j = jnp.array(design_mask)

        def phys_raw(c):
            r = jnp.array(np.asarray(c, dtype=np.float64).ravel())
            return jnp.where(mask_j, jnp.where(gates_j, 1.0, r), 1.0)

        back = upsample_nearest(canvas, canvas_src.shape)
        print(f"\n  source canvas   {canvas_src.shape[0]}x{canvas_src.shape[1]}"
              f"  vf={canvas_src.mean():.4f}")
        print(f"  regridded->back {back.shape[0]}x{back.shape[1]}"
              f"  vf={back.mean():.4f}  "
              f"changed {np.mean(back != canvas_src):.2%} of pixels")
        r_tgt = float(u_ratio_fn(phys_raw(canvas)))
        print(f"  u_ratio on target grid/mesh = {r_tgt:.4f}  "
              f"(this is what the optimisation starts from)", flush=True)
        if canvas_src.shape != (H, W):
            print("  NOTE: the source-grid comparison builds a SECOND problem on "
                  "the same mesh; at ~4.9M DOF the two together are near the host "
                  "RAM limit, so this is reported last and may be OOM-killed.")
            prob_s = build_density_problem(cloak_mesh, cfg, dp, geometry,
                                           canvas_src.shape, cloak_bbox,
                                           void_ratio, simp_p)
            fwd_s = ad_wrapper(prob_s, solver_opts, adj_opts)
            ratio_s, _ = make_objective(fwd_s, idx_lo, idx_hi, wgt, ref_mean)
            m_s = np.zeros(canvas_src.size, dtype=bool)
            m_s[np.asarray(prob_s._pix_idx_qp).ravel()[
                np.asarray(prob_s._in_cloak_qp).ravel()]] = True
            m_sj = jnp.array(m_s)

            def phys_src(c):
                r = jnp.array(np.asarray(c, dtype=np.float64).ravel())
                return jnp.where(m_sj, r, 1.0)

            r_src = float(ratio_s(phys_src(canvas_src)))
            r_back = float(ratio_s(phys_src(back)))
            print(f"\n  u_ratio source grid   = {r_src:.4f}")
            print(f"  u_ratio regridded     = {r_back:.4f}   "
                  f"({r_back - r_src:+.4f} from the regrid)")
        return

    # ── level-set representation gate ───────────────────────────────
    #
    # Two questions, both fatal if answered wrongly, both cheap:
    #   (a) does binary -> phi -> area fraction give back the design? If the
    #       VOF rendering is not faithful, the optimiser starts from a design
    #       that is not the one we measured, and every number after it is off
    #       by that offset;
    #   (b) can the objective SEE a sub-pixel boundary move? If u_ratio is flat
    #       under a +-0.25 px uniform offset, then boundary motion finer than a
    #       pixel is invisible to the physics and a level set buys nothing over
    #       the flips it is replacing.
    if args.ls_check:
        r_bin = float(u_ratio_fn(to_physical(rho0_full, 1.0)))
        phi0 = ls.signed_distance(canvas, ls_k)
        r_vof = float(u_ratio_fn(to_physical_ls(jnp.array(phi0.ravel()))))
        rho_v = np.asarray(to_physical_ls(jnp.array(phi0.ravel())))[design_mask]
        print(f"\n  (a) round trip   binary   u_ratio = {r_bin:.4f}")
        print(f"      phi -> area fraction  u_ratio = {r_vof:.4f}   "
              f"({r_vof - r_bin:+.4f})")
        print(f"      interface pixels (0.05<rho<0.95): "
              f"{100*np.mean((rho_v > 0.05) & (rho_v < 0.95)):.2f}% of the design")
        print(f"\n  (b) uniform boundary offset (dilate +, erode -)")
        print(f"      {'offset px':>10} {'u_ratio':>9} {'vs phi0':>9} {'vol':>7}")
        print(f"      {0.0:>10.2f} {r_vof:>9.4f} {0.0:>+9.4f} "
              f"{np.asarray(to_physical_ls(jnp.array(phi0.ravel())))[design_mask].mean():>7.4f}")
        offsets = [float(x) for x in
                   str(vc.get("ls_check_offsets", "-0.5,-0.25,0.25,0.5")).split(",")]
        ck_dir = out_dir / "ls_check"
        ck_dir.mkdir(exist_ok=True)
        for d in offsets:
            pv = jnp.array((phi0 + d).ravel())
            r = float(u_ratio_fn(to_physical_ls(pv)))
            v = float(np.asarray(to_physical_ls(pv))[design_mask].mean())
            print(f"      {d:>10.2f} {r:>9.4f} {r - r_vof:>+9.4f} {v:>7.4f}",
                  flush=True)
            # keep the thresholded canvas so the same perturbations can be run
            # through the remove path later without recomputing anything
            np.save(ck_dir / f"canvas_offset_{d:+.2f}.npy",
                    ls.threshold(phi0 + d, H, W, ls_k))
        print(f"\n  perturbed canvases -> {ck_dir} "
              f"(for a remove-path correlation check)")
        return

    # ── ersatz numbers for a set of binary canvases ─────────────────
    if args.eval_canvases:
        mask_j = jnp.array(design_mask)
        print(f"\n  {'canvas':<30} {'ersatz':>8} {'vf':>8}")
        for path in args.eval_canvases:
            c = np.load(path).astype(np.float64)
            if c.shape != (H, W):
                raise ValueError(f"{path}: {c.shape} != design grid {(H, W)}")
            r = float(u_ratio_fn(jnp.where(mask_j, jnp.array(c.ravel()), 1.0)))
            print(f"  {Path(path).name:<30} {r:>8.4f} {c.mean():>8.4f}", flush=True)
        return

    # ── probe ───────────────────────────────────────────────────────
    if args.probe:
        t = time.time()
        r = float(u_ratio_fn(to_physical(rho0_full, 1.0)))
        t_f = time.time() - t
        print(f"  [probe] forward: u_ratio={r:.4f}  {t_f:.1f}s  rss={_rss_gb():.1f}GB")
        t = time.time()
        (Jv, _r), g = val_and_grad(rho0_full, 1.0)
        t_g = time.time() - t
        g = np.asarray(g)
        print(f"  [probe] fwd+grad: J={float(Jv):.6f}  {t_g:.1f}s  rss={_rss_gb():.1f}GB")
        print(f"  [probe] |grad| nonzero={np.count_nonzero(g):,}  "
              f"max|g|={np.abs(g).max():.3e}  mean|g|={np.abs(g[free]).mean():.3e}")
        print(f"  [probe] projected full run: {max_iters} iters "
              f"~ {max_iters*t_g/3600:.1f} h")
        return

    # ── gradient-guided discrete flips (TOBS-style) ─────────────────
    #
    # Why not MMA / continuous relaxation here. The objective is effectively a
    # barrier against grayness: measured on this design, 8% gray costs 43% of
    # u_ratio and 1.4% gray costs 24%. Every continuous path between two binary
    # designs crosses that barrier, so MMA's linearised step grays the design and
    # the true objective falls off a cliff its model cannot see (observed: J
    # 0.096 -> 0.161 -> 0.161 -> 0.339 over four iterations). Shrinking the move
    # limit does not fix it, it just freezes the design near the start; and
    # raising beta does not either, because at beta=8 the projection derivative
    # at a bound pixel is ~160x smaller, so nothing can move.
    #
    # The gradient itself is fine — verified against finite differences to 0.55%
    # at h=1e-2 and 0.05% at h=1e-3. So use it to RANK discrete flips instead of
    # to take continuous steps. Every iterate stays binary, which means the
    # objective is always evaluated on a physically realisable design and there
    # is no relaxation gap to close at the end.
    #
    # Volume is held exactly constant by flipping equal numbers up and down, so
    # no volume constraint or Lagrange multiplier is needed.
    if str(vc.get("optimizer", "flips")).lower() == "levelset":
        run_levelset_optimizer(out_dir, canvas, design_mask, val_and_grad_ls,
                               to_physical_ls, u_ratio_fn, to_physical, H, W,
                               n_x, n_y, H_c, ls_k, max_iters, vc)
        return

    if str(vc.get("optimizer", "flips")).lower() == "adam":
        run_adam_optimizer(out_dir, rho0_full, free, design_mask, val_and_grad,
                           to_physical, H, W, n_x, n_y, H_c, max_iters,
                           float(vc.get("lr", 0.02)), beta_sched)
        return

    if str(vc.get("optimizer", "flips")).lower() == "flips":
        run_flip_optimizer(out_dir, rho0_full, free, design_mask, val_and_grad,
                           to_physical, H, W, n_x, n_y, H_c, max_iters,
                           int(vc.get("flips_per_iter", 2000)))
        return

    # ── MMA loop ────────────────────────────────────────────────────
    n = int(free.sum())
    mma = MMA()
    mma.setNumConstraints(1)
    mma.setNumDesignVariables(n)
    mma.setMinandMaxBoundsForDesignVariables(np.zeros((n, 1)), np.ones((n, 1)))
    xval = np.asarray(rho0_full)[free][:, None].copy()
    xold1, xold2 = xval.copy(), xval.copy()
    mma.registerMMAIter(xval, xold1, xold2)
    mma.setLowerAndUpperAsymptotes(np.ones((n, 1)), np.ones((n, 1)))
    mma.setScalingParams(1.0, np.zeros((1, 1)), 10000 * np.ones((1, 1)),
                         np.zeros((1, 1)))
    mma.setMoveLimit(move)

    if vol_frac is None:
        vol_frac = float(np.asarray(rho0_full)[free].mean())
    print(f"  volume constraint: mean(rho_free) <= {vol_frac:.4f} "
          f"(start {float(np.asarray(rho0_full)[free].mean()):.4f})")

    def beta_at(it):
        b = beta_sched[0][1]
        for k, v in beta_sched:
            if it >= k:
                b = v
        return float(b)

    hist, best = [], {"u_ratio": -1.0}
    csv = out_dir / "history.csv"
    with open(csv, "w") as f:
        f.write("iter,beta,J,u_ratio,vol,gray,wall_s,rss_gb\n")

    rho_vec = np.asarray(rho0_full).copy()
    for it in range(1, max_iters + 1):
        t_it = time.time()
        beta = beta_at(it)
        rho_vec[free] = xval[:, 0]
        (Jv, ratio), g = val_and_grad(jnp.array(rho_vec), beta)
        Jv, ratio, g = float(Jv), float(ratio), np.asarray(g)
        if not np.isfinite(Jv) or not np.isfinite(g).all():
            print(f"  [{it:3d}] NON-FINITE objective/gradient — stopping "
                  f"(J={Jv}, {np.count_nonzero(~np.isfinite(g))} bad entries)")
            break
        rp = np.asarray(to_physical(jnp.array(rho_vec), beta))
        vol = float(rp[free].mean())
        gray = float(np.mean((rp[free] > 0.05) & (rp[free] < 0.95)))

        # volume constraint  mean(rho)/vol_frac - 1 <= 0
        vc_val = np.array([vol / vol_frac - 1.0])
        dvc = np.zeros((1, n)); dvc[0, :] = 1.0 / (n * vol_frac)

        mma.setObjectiveWithGradient(np.array([[Jv]]), g[free][:, None])
        mma.setConstraintWithGradient(vc_val[:, None], dvc)
        mma.mmasub(xval)
        xmma, _, _ = mma.getOptimalValues()
        xold2, xold1 = xold1.copy(), xval.copy()
        xval = xmma.copy()
        mma.registerMMAIter(xval, xold1, xold2)

        wall, rss = time.time() - t_it, _rss_gb()
        print(f"  [{it:3d}] beta={beta:4.1f}  J={Jv:.6f}  u_ratio={ratio:.4f}  "
              f"vol={vol:.3f}  gray={gray:.3f}  {wall:.0f}s  {rss:.1f}GB", flush=True)
        with open(csv, "a") as f:
            f.write(f"{it},{beta},{Jv:.8f},{ratio:.6f},{vol:.4f},{gray:.4f},"
                    f"{wall:.1f},{rss:.2f}\n")
        hist.append((it, Jv, ratio))

        if ratio > best["u_ratio"]:
            best = {"u_ratio": ratio, "iter": it, "beta": beta,
                    "rho_design": rho_vec.copy(), "rho_phys": rp.copy()}
            save_design(out_dir, best, H, W, design_mask, n_x, n_y, H_c)

    print(f"\n=== best u_ratio = {best['u_ratio']:.4f} at iter {best['iter']} "
          f"(soft/weak-void model) ===")
    save_design(out_dir, best, H, W, design_mask, n_x, n_y, H_c, final=True)
    plot_history(out_dir, csv)


def run_levelset_optimizer(out_dir, canvas, design_mask, val_and_grad, to_physical_ls,
                           u_ratio_fn, to_physical_rho, H, W, n_x, n_y, cell_px,
                           k, max_iters, vc):
    """Move the cement/void boundary, instead of toggling pixels.

    One iteration is one forward + one adjoint, exactly as the flip optimiser,
    and the accept/reject architecture is the same (a real solve adjudicates,
    a rejection reverts and halves the step) because that is what kept the flip
    run honest. What changes is the move:

      * the step is measured in PIXELS OF BOUNDARY MOTION (``dt``), not in
        pixels toggled. ``dt = 0.25`` moves every stretch of interface by at
        most a quarter of a pixel — a ~9% change in a 2.8 px ligament, where
        the smallest flip was 36%. That is the whole point;
      * the velocity is filtered (not the density), which correlates
        neighbouring stretches of boundary and sets a minimum feature size
        without ever misreporting the material;
      * ``phi`` is re-distanced after every accepted step so ``dt`` keeps
        meaning a distance.

    The objective is evaluated on the area-fraction rendering, which has a
    partially-filled cell at the interface. Every ``binary_check_every``
    iterations the design is also thresholded and solved as a genuine binary
    canvas: that is the number that will survive to the remove path, and if the
    two drift apart the band is too wide. The saved best is always the binary
    one.

    Known limitation: no nucleation. A level set can thicken, thin, merge and
    pinch ligaments, but cannot open a new hole in the middle of solid material
    — nothing drives ``phi`` negative there. If the run flattens out with the
    topology unchanged, the fix is a topological-derivative seeding step, not a
    smaller ``dt``.
    """
    dt = float(vc.get("ls_dt_px", 0.25))
    dt0 = dt
    dt_min = float(vc.get("ls_dt_min_px", 0.02))
    vfilt = ls.make_velocity_filter(float(vc.get("ls_velocity_filter_sub", 3.0)))
    ext_band = float(vc.get("ls_extend_band_sub", 1.0)) / k
    renorm = bool(vc.get("ls_renormalize", False))
    # Percentile of |v| used to scale the step, over the design region. 100 is
    # scale-by-max, which is what a level set is normally written with and which
    # is WRONG when the velocity is spiky: the single largest pixel takes the
    # whole dt budget and everything else moves by a rounding error. Measured on
    # the first converged run: only 0.56% of the boundary had moved at all.
    # Scaling by a high percentile and clipping to dt moves the whole boundary
    # at a useful rate while still bounding the largest motion by dt.
    v_pct = float(vc.get("ls_velocity_percentile", 100.0))
    sub_mask = np.repeat(np.repeat(design_mask.reshape(H, W), k, 0), k, 1)
    # Keep every iterate a real, binary geometry: rebuild phi as the signed
    # distance of the current thresholded design each iteration, so the
    # area-fraction rendering of it is EXACTLY binary (boundary cells sit at
    # +-0.5 sub-cells, which the one-sub-cell band maps to exactly 1 and 0).
    # One forward+adjoint then yields both the true objective and the velocity.
    #
    # This is the answer to what v1 and v2 measured. Sub-pixel motion is not
    # available to this problem: the mesh renders geometry at ~1 element per
    # design pixel so it cannot see it, the linear (Voigt) density model lets
    # the optimiser fake it (v1 gained +0.062 while displacing the boundary by
    # 0.001 mm), and applying it coherently displaces ~4,600 pixel-equivalents
    # of material in one step when 2,000 pixel flips already hurt (v2, rejected
    # immediately). What the level set still provides, and flips do not, is a
    # move set of CONNECTED BOUNDARY SEGMENTS: the velocity is extended off the
    # contour and cone-filtered, so neighbouring boundary moves together and
    # ligaments thin or thicken as units instead of developing pixel speckle.
    binary_moves = bool(vc.get("ls_binary_moves", False))
    n_flip = int(vc.get("ls_flips_per_iter", 0))   # in DESIGN-pixel equivalents
    n_flip0 = n_flip
    v_clip_pct = float(vc.get("ls_velocity_clip_pct", 100.0))
    bin_every = int(vc.get("binary_check_every", 10))

    phi = ls.signed_distance(canvas, k)
    Hs, Ws = phi.shape

    def _redistance(sub_bin):
        """signed distance of a SUB-GRID binary field, in design-pixel units"""
        return ls.signed_distance(sub_bin.astype(np.uint8), 1) / float(k)

    if binary_moves:
        phi = _redistance(phi > 0.0)
    best = {"u_ratio": -1.0}
    csv = out_dir / "history.csv"
    with open(csv, "w") as f:
        f.write("iter,dt_px,J,u_ratio_vof,u_ratio_binary,vol,interface_frac,"
                "accepted,wall_s,rss_gb\n")

    prev_J, phi_accepted, g_accepted = None, phi.copy(), None
    stalls = 0
    for it in range(1, max_iters + 1):
        t_it = time.time()
        (Jv, ratio), g = val_and_grad(jnp.array(phi.ravel()))
        Jv, ratio = float(Jv), float(ratio)
        g = np.asarray(g).reshape(Hs, Ws)
        if not np.isfinite(Jv) or not np.isfinite(g).all():
            print(f"  [{it:3d}] non-finite objective/gradient — stopping")
            break

        accepted = True
        if prev_J is not None and Jv > prev_J:
            accepted = False
            phi = phi_accepted.copy()
            if n_flip:
                n_flip = max(2, n_flip // 2)      # halve the MATERIAL budget
            else:
                dt = max(dt_min, dt * 0.5)
            stalls += 1
            print(f"  [{it:3d}] J={Jv:.6f} u_ratio={ratio:.4f}  WORSE -> revert, "
                  f"dt={dt:.3f}px", flush=True)
        else:
            prev_J, phi_accepted, g_accepted = Jv, phi.copy(), g
            if it > 1:
                if n_flip:
                    n_flip = min(n_flip0, int(n_flip * 1.5) + 1)
                else:
                    dt = min(dt0, dt * 1.5)
            stalls = 0
            # Checkpoint the CONTINUOUS iterate separately from the best binary
            # one. They are not the same design and can be many iterations
            # apart: the binary threshold does not move until the contour has
            # crossed a sub-cell, so `best_phi` can sit at iteration 1 while the
            # level set has converged at iteration 4. Without this the converged
            # geometry is simply lost, and it is the thing worth interrogating.
            np.save(out_dir / "phi_last.npy", phi_accepted)
            with open(out_dir / "phi_last.txt", "w") as f:
                f.write(f"iter {it}  u_ratio_vof {ratio:.6f}  J {Jv:.8f}\n")

        rho_v = np.asarray(to_physical_ls(jnp.array(phi_accepted.ravel())))[design_mask]
        vol = float(rho_v.mean())
        # Deliberately a tight window: at 0.05/0.95 this read 0.000 while the
        # objective was moving by 0.02, because a boundary pixel at rho = 0.98
        # is already a real change to the physics. It is the diagnostic for the
        # band widening, so it has to see the first sliver of it.
        iface = float(np.mean((rho_v > 1e-3) & (rho_v < 1 - 1e-3)))

        # The binary design is the artifact; check it periodically and on every
        # new best, since the area-fraction objective is what is optimised but
        # the thresholded canvas is what gets validated.
        r_bin = float("nan")
        if accepted and (it % bin_every == 0 or it == 1 or ratio > best["u_ratio"]):
            cb = ls.threshold(phi_accepted, H, W, k)
            r_bin = float(u_ratio_fn(to_physical_rho(
                jnp.array(cb.astype(np.float64).ravel()), 1.0)))
            if r_bin > best["u_ratio"]:
                best = {"u_ratio": r_bin, "iter": it, "beta": 1.0,
                        "rho_design": rho_v_full(to_physical_ls, phi_accepted),
                        "rho_phys": cb.astype(np.float64).ravel()}
                save_design(out_dir, best, H, W, design_mask, n_x, n_y, cell_px)
                np.save(out_dir / "best_phi.npy", phi_accepted)
                # Also the contour at SUB-grid resolution. Thresholding onto the
                # design grid quantises the boundary back to whole pixels, which
                # throws away exactly the sub-pixel refinement this
                # parameterisation buys. The k-times finer canvas is a strictly
                # better description of the same geometry and the remove-path
                # mesher accepts a canvas of any resolution, so the design can
                # be validated at its real precision by raising refinement.
                np.save(out_dir / "best_canvas_sub.npy",
                        (phi_accepted > 0.0).astype(np.uint8))

        if accepted:
            print(f"  [{it:3d}] J={Jv:.6f}  u_ratio(vof)={ratio:.4f}  "
                  f"u_ratio(bin)={r_bin:.4f}  vol={vol:.4f}  iface={iface:.3f}  "
                  f"dt={dt:.3f}px  {time.time()-t_it:.0f}s  {_rss_gb():.1f}GB",
                  flush=True)
        with open(csv, "a") as f:
            f.write(f"{it},{dt:.4f},{Jv:.8f},{ratio:.6f},{r_bin:.6f},{vol:.4f},"
                    f"{iface:.4f},{int(accepted)},{time.time()-t_it:.1f},"
                    f"{_rss_gb():.2f}\n")

        if stalls >= 6 or (not n_flip and dt <= dt_min) or (n_flip0 and n_flip <= 2):
            print(f"  stopping: {stalls} consecutive rejections "
                  f"(dt={dt:.3f}px, budget={n_flip} px-equivalents)")
            break

        # Descend on the ACCEPTED design's velocity: extend it off the band,
        # smooth it (minimum feature size), normalise so the largest boundary
        # motion this step is exactly dt pixels, then restore |grad phi| = 1
        # without moving the contour.
        # Winsorise the RAW gradient before extension. |v| max was measured at
        # 6,500x its own p99, and with a spike that large the cone filter cannot
        # dilute it: the top-ranked move is always one of ~100 pathological
        # cells, and flipping just the top 2 of them cost 0.17 of u_ratio while
        # flipping 67 (which included them) gained 0.02. Clipping restores the
        # ranking to the broad, coherent part of the field, which is the part a
        # first-order model can actually be trusted about.
        gc = g_accepted
        bandm = (np.abs(phi_accepted) <= 0.5 / k + 1e-9) & sub_mask
        if v_clip_pct < 100.0 and bandm.any():
            lim = np.percentile(np.abs(gc[bandm]), v_clip_pct)
            if lim > 0:
                gc = np.clip(gc, -lim, lim)
        # Where does the raw sensitivity concentrate? Row 0 is the TOP of the
        # cloak bounding box (the free surface side).
        gb = np.abs(g_accepted) * bandm
        r_, c_ = np.unravel_index(int(np.argmax(gb)), gb.shape)
        print(f"       max|g| at row {r_}/{gb.shape[0]} (depth {100*r_/gb.shape[0]:.1f}% "
              f"of bbox), col {c_}/{gb.shape[1]} ({100*c_/gb.shape[1]:.1f}% across); "
              f"|g| max/p99 = {np.abs(g_accepted[bandm]).max()/max(np.percentile(np.abs(g_accepted[bandm]),99),1e-300):.0f}x",
              flush=True)
        v = ls.extend_velocity(gc, phi_accepted, ext_band)
        v = np.asarray(vfilt(jnp.array(v)))
        va = np.abs(v[sub_mask])
        scale = np.percentile(va, v_pct) if v_pct < 100.0 else va.max()
        if n_flip:
            # Size the step by HOW MUCH MATERIAL IT MOVES, not by a distance.
            # A boundary sub-cell sits at |phi| = 0.5/k, so it crosses when
            # |step| > 0.5/k; choosing the scale from the M-th largest |v| among
            # boundary cells makes exactly M of them flip. That puts the knob in
            # the same units as the flip optimiser's `flips_per_iter`, which is
            # the only step measure this problem has ever responded to sensibly:
            # 232 flips gained +6.5%, 2,000 flips lost. A distance-based dt
            # cannot express that — 0.05 px applied coherently along the whole
            # 92k-pixel boundary moves ~4,600 pixel-equivalents at once.
            cand = (np.abs(phi_accepted) <= 0.5 / k + 1e-9) & sub_mask
            vcand = np.abs(v[cand])
            M = min(int(n_flip * k * k), vcand.size)
            if M < 1:
                print("  stopping: no boundary candidates")
                break
            v_M = np.partition(vcand, -M)[-M]
            scale = max(v_M * k * dt / 0.5, 1e-300)
        if not scale > 0:
            print("  stopping: zero velocity")
            break
        step = dt * np.clip(v / scale, -1.0, 1.0)
        moving = float(np.mean(np.abs(step[sub_mask]) > 0.2 * dt))
        print(f"       velocity |v| p50/p90/p99/max = "
              f"{np.percentile(va,50):.2e}/{np.percentile(va,90):.2e}/"
              f"{np.percentile(va,99):.2e}/{va.max():.2e}   "
              f"{100*moving:.1f}% of the design steps >0.2*dt", flush=True)
        phi = phi_accepted - step
        if binary_moves:
            # Snap to the geometry the step actually produced. Quantisation is
            # WANTED here — it is what keeps the iterate realisable — and
            # re-distancing restores |grad phi| = 1 for free.
            flipped = int(np.sum((phi > 0) != (phi_accepted > 0)))
            print(f"       {flipped:,} sub-cells flipped "
                  f"({flipped/float(k*k):.0f} design-pixel equivalents)", flush=True)
            phi = _redistance(phi > 0.0)
        elif renorm:
            phi = ls.renormalize(phi, k)

    print(f"\n=== best BINARY u_ratio = {best['u_ratio']:.4f} at iter "
          f"{best.get('iter')} (weak-void model; validate on the remove path) ===")
    if best["u_ratio"] > 0:
        save_design(out_dir, best, H, W, design_mask, n_x, n_y, cell_px, final=True)
    plot_history(out_dir, csv)


def rho_v_full(to_physical_ls, phi):
    """Area-fraction density over the whole design grid (for the checkpoint)."""
    return np.asarray(to_physical_ls(jnp.array(phi.ravel())))


def run_adam_optimizer(out_dir, rho0_full, free, design_mask, val_and_grad,
                       to_physical, H, W, n_x, n_y, cell_px, max_iters, lr,
                       beta_sched):
    """Adam on the continuous density, with tanh-projection beta continuation.

    Kept as an alternative to the flips because a *continuous* step is the only
    way to move a design that is not already binary, and because the flip
    ranking is first-order in a single pixel while Adam accumulates curvature
    across iterations. It is NOT the default: on a binary warm start the
    relaxation has to pass through gray, and gray is physically catastrophic
    here (measured: 8% gray costs 43% of u_ratio), which is what made MMA
    diverge. Adam at a small learning rate stays much closer to the start than
    MMA's move-limited step did, but the same barrier is there — watch the
    ``gray`` column, and if u_ratio falls while gray rises, this is the wrong
    optimiser for that start.

    Every iterate is reported at its projected (physical) density, and the
    saved best is thresholded to binary, so the number quoted is always for a
    realisable design.
    """
    rho = np.asarray(rho0_full).copy()
    free_j = np.where(free)[0]
    m = np.zeros(len(free_j)); v = np.zeros(len(free_j))
    b1, b2, eps = 0.9, 0.999, 1e-8
    best = {"u_ratio": -1.0}
    csv = out_dir / "history.csv"
    with open(csv, "w") as f:
        f.write("iter,beta,J,u_ratio,vol,gray,gnorm,wall_s,rss_gb\n")

    def beta_at(it):
        b = beta_sched[0][1]
        for k, val in beta_sched:
            if it >= k:
                b = val
        return float(b)

    for it in range(1, max_iters + 1):
        t_it = time.time()
        beta = beta_at(it)
        (Jv, ratio), g = val_and_grad(jnp.array(rho), beta)
        Jv, ratio, g = float(Jv), float(ratio), np.asarray(g)
        if not np.isfinite(Jv) or not np.isfinite(g).all():
            print(f"  [{it:3d}] non-finite objective/gradient — stopping")
            break
        rp = np.asarray(to_physical(jnp.array(rho), beta))
        vol = float(rp[free].mean())
        gray = float(np.mean((rp[free] > 0.05) & (rp[free] < 0.95)))

        if ratio > best["u_ratio"]:
            best = {"u_ratio": ratio, "iter": it, "beta": beta,
                    "rho_design": rho.copy(),
                    "rho_phys": (rp > 0.5).astype(np.float64)}
            save_design(out_dir, best, H, W, design_mask, n_x, n_y, cell_px)

        gf = g[free_j]
        print(f"  [{it:3d}] beta={beta:4.1f}  J={Jv:.6f}  u_ratio={ratio:.4f}  "
              f"vol={vol:.4f}  gray={gray:.3f}  |g|={np.linalg.norm(gf):.2e}  "
              f"{time.time()-t_it:.0f}s  {_rss_gb():.1f}GB", flush=True)
        with open(csv, "a") as f:
            f.write(f"{it},{beta},{Jv:.8f},{ratio:.6f},{vol:.4f},{gray:.4f},"
                    f"{np.linalg.norm(gf):.4e},{time.time()-t_it:.1f},"
                    f"{_rss_gb():.2f}\n")

        m = b1 * m + (1 - b1) * gf
        v = b2 * v + (1 - b2) * gf ** 2
        step = lr * (m / (1 - b1 ** it)) / (np.sqrt(v / (1 - b2 ** it)) + eps)
        rho[free_j] = np.clip(rho[free_j] - step, 0.0, 1.0)

    print(f"\n=== best u_ratio = {best['u_ratio']:.4f} at iter {best['iter']} "
          f"(weak-void surrogate; validate on the remove path) ===")
    if best["u_ratio"] > 0:
        save_design(out_dir, best, H, W, design_mask, n_x, n_y, cell_px, final=True)
    plot_history(out_dir, csv)


def run_flip_optimizer(out_dir, rho0_full, free, design_mask, val_and_grad,
                       to_physical, H, W, n_x, n_y, cell_px, max_iters, k0):
    """Gradient-ranked binary pixel flips, volume-preserving.

    Each iteration:
      1. one forward + one adjoint at the CURRENT binary design -> J and dJ/drho;
      2. first-order gain of flipping pixel i is  -g_i * (1 - 2*rho_i);
      3. flip the k/2 best 0->1 together with the k/2 best 1->0, so the volume
         fraction is unchanged by construction;
      4. next iteration's forward re-evaluates J. If it got worse, revert to the
         best design and halve k; otherwise keep going.

    Only the ranking is first-order — acceptance is decided by the real solve, so
    a bad linearisation costs one iteration rather than corrupting the design.
    """
    rho = np.asarray(rho0_full).copy()
    free_idx = np.where(free)[0]
    best = {"u_ratio": -1.0}
    k = int(k0)
    csv = out_dir / "history.csv"
    with open(csv, "w") as f:
        f.write("iter,k,J,u_ratio,vol,n_flipped,accepted,wall_s,rss_gb\n")

    prev_J, pending, g_best, stalls = None, 0, None, 0
    for it in range(1, max_iters + 1):
        t_it = time.time()
        (Jv, ratio), g = val_and_grad(jnp.array(rho), 1.0)
        Jv, ratio, g = float(Jv), float(ratio), np.asarray(g)
        if not np.isfinite(Jv) or not np.isfinite(g).all():
            print(f"  [{it:3d}] non-finite objective/gradient — stopping")
            break

        accepted = True
        if prev_J is not None and Jv > prev_J:
            # The last batch made it worse: undo, and retry the SAME ranking
            # with a smaller budget. Re-ranking from the rejected design instead
            # is what broke the first attempt — the gradient then comes from a
            # progressively worse point, so shrinking k cannot recover (observed:
            # 2000 flips -> 0.6464, then 1000 flips -> 0.5548, worse with fewer
            # flips, which is impossible if the ranking is anchored correctly).
            accepted = False
            rho = best["rho_design"].copy()
            # Floor at 2, not 50. With the ranking anchored to the accepted
            # design, a fixed floor means the SAME flips are retried forever:
            # in the first run iterations 10 and 11 were bit-identical and it
            # would have burned all 60 iterations there.
            k = max(2, k // 2)
            stalls += 1
            print(f"  [{it:3d}] J={Jv:.6f} u_ratio={ratio:.4f}  WORSE after "
                  f"{pending} flips -> revert to iter {best['iter']}, k={k}",
                  flush=True)
        else:
            prev_J = Jv
            g_best = g                      # ranking anchor = accepted design
            # Grow on success. Without this k only ever shrinks, so one good
            # step permanently caps the step size and progress crawls.
            if it > 1:
                k = min(k0, int(k * 1.5) + 1)
            stalls = 0
            if ratio > best["u_ratio"]:
                best = {"u_ratio": ratio, "iter": it, "beta": 1.0,
                        "rho_design": rho.copy(), "rho_phys": rho.copy()}
                save_design(out_dir, best, H, W, design_mask, n_x, n_y, cell_px)
            print(f"  [{it:3d}] J={Jv:.6f}  u_ratio={ratio:.4f}  vol="
                  f"{rho[free].mean():.4f}  k={k}  {time.time()-t_it:.0f}s  "
                  f"{_rss_gb():.1f}GB", flush=True)

        with open(csv, "a") as f:
            f.write(f"{it},{k},{Jv:.8f},{ratio:.6f},{rho[free].mean():.4f},"
                    f"{pending},{int(accepted)},{time.time()-t_it:.1f},"
                    f"{_rss_gb():.2f}\n")

        # Rank flips by first-order gain, ALWAYS from the accepted design's
        # gradient; keep the volume fraction fixed by pairing up- and down-flips.
        gr = g_best if g_best is not None else g
        gain = -gr[free_idx] * (1.0 - 2.0 * rho[free_idx])
        is_void = rho[free_idx] < 0.5
        up = free_idx[is_void][np.argsort(-gain[is_void])][: k // 2]
        dn = free_idx[~is_void][np.argsort(-gain[~is_void])][: k // 2]
        m = min(len(up), len(dn))
        up, dn = up[:m], dn[:m]
        rho[up], rho[dn] = 1.0, 0.0
        pending = 2 * m
        if m == 0 or stalls >= 8:
            print(f"  stopping: {'no admissible flips' if m == 0 else
                  f'{stalls} consecutive rejections at k={k}'}")
            break

    print(f"\n=== best u_ratio = {best['u_ratio']:.4f} at iter {best['iter']} "
          f"(weak-void surrogate; validate on the remove path) ===")
    if best["u_ratio"] > 0:
        save_design(out_dir, best, H, W, design_mask, n_x, n_y, cell_px, final=True)
    plot_history(out_dir, csv)


def save_design(out_dir, best, H, W, design_mask, n_x, n_y, cell_px, final=False):
    """Reloadable checkpoint + per-cell canvases the validator can consume."""
    np.savez_compressed(
        out_dir / "best_design.npz",
        rho_design=best["rho_design"].reshape(H, W),
        rho_physical=best["rho_phys"].reshape(H, W),
        canvas_binary=(best["rho_phys"].reshape(H, W) > 0.5).astype(np.uint8),
        design_mask=design_mask.reshape(H, W),
        u_ratio=best["u_ratio"], iteration=best["iter"], beta=best["beta"],
        n_x=n_x, n_y=n_y, cell_px=cell_px)
    if final:
        # write per-cell canvas.npy so run_validation.py can validate this design
        cells_dir = out_dir / "cell_designs_optimized"
        cells_dir.mkdir(exist_ok=True)
        binary = (best["rho_phys"].reshape(H, W) > 0.5).astype(np.uint8)
        for ix in range(n_x):
            for iy in range(n_y):
                idx = ix * n_y + iy
                tile = binary[(n_y - 1 - iy) * cell_px:(n_y - iy) * cell_px,
                              ix * cell_px:(ix + 1) * cell_px]
                if tile.size == 0:
                    continue
                d = cells_dir / f"cell_{idx:03d}"
                d.mkdir(exist_ok=True)
                np.save(d / "canvas.npy", tile)
        print(f"  per-cell designs -> {cells_dir}")


def plot_history(out_dir, csv):
    d = np.genfromtxt(csv, delimiter=",", names=True)
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    if "u_ratio" in d.dtype.names:
        ax[0].plot(d["iter"], d["u_ratio"], "-", color="C2")
    else:                                   # level set: the objective is the
        ax[0].plot(d["iter"], d["u_ratio_vof"], "-", color="C2",
                   label="area fraction")   # area-fraction rendering, but the
        m = np.isfinite(d["u_ratio_binary"])  # binary one is the artifact
        ax[0].plot(d["iter"][m], d["u_ratio_binary"][m], "o-", color="C0",
                   ms=3, label="thresholded binary")
        ax[0].legend(fontsize=8)
    ax[0].axhline(1.0, ls="--", c="gray", lw=.8)
    ax[0].set_xlabel("iteration"); ax[0].set_ylabel("u_ratio"); ax[0].grid(alpha=.3)
    ax[1].semilogy(d["iter"], np.maximum(d["J"], 1e-12), "-", color="C3")
    ax[1].set_xlabel("iteration"); ax[1].set_ylabel("J = (u_ratio-1)$^2$")
    ax[1].grid(alpha=.3)
    fig.tight_layout(); fig.savefig(out_dir / "history.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    main()
