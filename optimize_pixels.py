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
          f"({1.330e-3/(0.05766/refinement):.2f} el/px)  ele={cfg.mesh.ele_type} "
          f"builder={cfg.mesh.builder} ===")
    print(f"  void_ratio={void_ratio:g}  simp_p={simp_p}  filter_r={filt_r}px  "
          f"movelimit={move}  max_iters={max_iters}")

    # starting canvas = the current best design (warm start, not from scratch)
    canvas, (n_x, n_y), (H_c, W_c), cloak_bbox, _, _ = rv.build_canvas(
        (_HERE / vc["params"]).resolve(), (_HERE / vc["cell_designs"]).resolve(),
        cfg, dp)
    H, W = canvas.shape
    print(f"  canvas {H}x{W} = {H*W:,} px  (cells {n_x}x{n_y} of {H_c}x{W_c})")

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
    gates = gate_mask(H, W, H_c, n_x, n_y).ravel() & design_mask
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
    ax[0].plot(d["iter"], d["u_ratio"], "-", color="C2")
    ax[0].axhline(1.0, ls="--", c="gray", lw=.8)
    ax[0].set_xlabel("iteration"); ax[0].set_ylabel("u_ratio"); ax[0].grid(alpha=.3)
    ax[1].semilogy(d["iter"], np.maximum(d["J"], 1e-12), "-", color="C3")
    ax[1].set_xlabel("iteration"); ax[1].set_ylabel("J = (u_ratio-1)$^2$")
    ax[1].grid(alpha=.3)
    fig.tight_layout(); fig.savefig(out_dir / "history.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    main()
