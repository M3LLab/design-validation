"""Level-set parameterisation of the pixel design field.

Why this exists
---------------
The flip optimiser's smallest possible move is one whole pixel of a ~2.8 px
ligament — a ~36% change in that ligament's cross-section. That is far outside
the validity of the first-order ranking that chooses the move, which is why the
accept/reject loop ends up rejecting every candidate and stalling (observed:
iterations 16-19 of the f2 run, all rejected, k floored). The design is a sharp
optimum and the move set is quantised much too coarsely to sit in it.

A level set replaces "which pixels are solid" with "where is the boundary": the
design variable is a scalar field ``phi`` whose zero contour is the
cement/void interface, and a step moves that contour by a fraction of a pixel.
Merging and pinching ligaments need no special handling — they are just ``phi``
changing sign. (The cost is that a *new* hole cannot appear: nothing pushes
``phi`` negative in a region where it is uniformly positive. See the
topological-derivative note in the optimiser.)

How the boundary reaches the solver
-----------------------------------
Material is one density per element, and the mesh runs at ~1 element per design
pixel, so a sub-pixel boundary can only be seen by the FEM as a *fractional*
element density. That is what ``area_fraction`` produces: a pixel the boundary
crosses at 40% gets rho = 0.4. This is the one genuinely approximate step —
it is a Voigt-type average of a partially filled element, and it is why
``--ls-check`` measures the binary -> phi -> rho round trip before anything is
optimised. Note the difference from a *density filter*, which was measured to
destroy this design: a filter reports rho ~ 0.95 for a pixel that is genuinely
100% solid (a lie about the geometry), whereas a boundary pixel at rho = 0.4
is a true statement about where the interface sits.

``phi`` is a plain 2-D scalar field on the same domain as the density canvas,
optionally on a ``k``-times finer sub-grid so the contour can be resolved more
finely than the elements can render it — that buys smoother gradients, not more
physics.
"""
from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
from scipy import ndimage


def signed_distance(canvas, k: int = 1) -> np.ndarray:
    """Signed distance to the material boundary, in DESIGN-PIXEL units.

    Positive inside the solid, negative in the void, |grad phi| = 1. Built with
    two Euclidean distance transforms on a ``k``-times upsampled copy of the
    binary canvas, so the sub-grid resolves the contour ``k`` times more finely
    than the canvas that generated it.
    """
    solid = np.asarray(canvas) > 0.5
    if k > 1:
        solid = np.kron(solid, np.ones((k, k), dtype=bool))
    d_in = ndimage.distance_transform_edt(solid)
    d_out = ndimage.distance_transform_edt(~solid)
    # -0.5 on each side so the contour sits on the boundary between the last
    # solid and the first void cell rather than through the centre of either.
    phi = np.where(solid, d_in - 0.5, -(d_out - 0.5))
    return phi.astype(np.float64) / float(k)


def make_area_fraction(H: int, W: int, k: int, w: float):
    """``phi`` on the (H*k, W*k) sub-grid -> density on the (H, W) design grid.

    ``clip(0.5 + phi/w, 0, 1)`` is the exact solid fraction of a cell that a
    straight interface crosses, for a cell of width ``w``; averaging the
    ``k*k`` sub-cells of a design pixel then gives that pixel's area fraction.
    Away from the boundary (|phi| > w/2) it is exactly 0 or 1, so the interior
    of every ligament stays fully solid — there is no global grayness.
    """
    def area_fraction(phi_2d):
        s = jnp.clip(0.5 + phi_2d / w, 0.0, 1.0)
        if k > 1:
            s = s.reshape(H, k, W, k).mean(axis=(1, 3))
        return s.ravel()

    return area_fraction


def threshold(phi_2d, H: int, W: int, k: int) -> np.ndarray:
    """Binary design canvas from ``phi``: solid where the majority of a design
    pixel's sub-cells are inside. This is the artifact that gets exported and
    validated on the remove path, so the quoted number is always for a design
    that exists."""
    s = (np.asarray(phi_2d) > 0.0).astype(np.float64)
    if k > 1:
        s = s.reshape(H, k, W, k).mean(axis=(1, 3))
    return (s > 0.5).astype(np.uint8)


def renormalize(phi_2d, k: int = 1, clip=(0.2, 5.0)) -> np.ndarray:
    """Restore ``|grad phi| ~ 1`` WITHOUT moving the zero contour.

    Gradient steps destroy ``|grad phi| = 1``: the field steepens where the
    velocity is large and flattens where it is small, after which a step of
    ``dt`` no longer moves the contour by ``dt`` pixels and the move limit stops
    meaning anything. Worse, the area-fraction band is defined by ``|phi| < w/2``,
    so a flattened ``phi`` silently widens the band and grays the design.

    The textbook fix is to re-distance by EDT from the thresholded field — and
    that is exactly wrong here. EDT snaps the contour to sub-cell boundaries, so
    it would quantise away every boundary move smaller than one sub-cell, which
    is the entire capability this parameterisation exists to provide. Instead
    use the first-order distance estimate ``phi / |grad phi|``: it is exact for
    a straight interface, and it fixes ``phi = 0`` pointwise, so the geometry
    cannot move at all.

    OFF BY DEFAULT — it is unstable under repetition, measured. Central
    differences give ``|grad phi| = 0`` on the SKELETON of a distance field
    (the ridge midway through a ligament, where the nearest boundary point
    flips side), the clip then multiplies phi there by 1/0.2 = 5, and the next
    call sees a field whose gradient is large next to those ridges and shrinks
    phi at the neighbouring boundary cells. Shrinking phi at a boundary cell
    pulls it INTO the area-fraction band, i.e. it manufactures gray where the
    geometry has not moved: two applications took u_ratio 0.8751 -> 0.4369 with
    the thresholded design bit-identical (``u_ratio_binary`` never moved).
    Note this cannot alter the geometry — dividing by a positive number
    preserves the sign of phi everywhere — it corrupts only how the SAME
    geometry is rendered. Fixing it properly needs an upwind/Godunov gradient
    rather than central differences; until then, run without it.
    """
    phi = np.asarray(phi_2d)
    gy, gx = np.gradient(phi)
    gmag = np.sqrt((gx * k) ** 2 + (gy * k) ** 2)
    return phi / np.clip(gmag, *clip)


def extend_velocity(v_2d, phi_2d, band) -> np.ndarray:
    """Carry the velocity off the narrow band, along normals to the contour.

    ``dJ/dphi`` is nonzero only where the area fraction is actually changing —
    a band one sub-cell wide around the contour. Stepping with that alone puts
    a kink in ``phi`` at the band edges and moves the contour out from under
    its own velocity within a few steps. The standard remedy is velocity
    extension: give every point the velocity of its nearest point on the
    contour, so a whole neighbourhood of level sets translates coherently and
    ``|grad phi|`` is preserved by the motion itself.
    """
    src = np.abs(np.asarray(phi_2d)) <= band
    if not src.any():
        return np.asarray(v_2d)
    _d, idx = ndimage.distance_transform_edt(~src, return_indices=True)
    return np.asarray(v_2d)[tuple(idx)]


def make_velocity_filter(radius_sub: float):
    """Cone filter applied to dJ/dphi — the VELOCITY, not the material.

    This is the level-set way to buy a minimum feature size and coherent
    boundary motion. Filtering the *density* was measured to be actively
    harmful here (r=2 took the warm start 0.6897 -> 0.2517, still only 0.6336 at
    beta=64) because it softens ligament edges that are genuinely solid.
    Filtering the velocity leaves the material description exact and only
    correlates how neighbouring stretches of boundary are allowed to move.
    """
    if radius_sub <= 0:
        return lambda g: g
    r = int(max(1, round(radius_sub)))
    ax = np.arange(-r, r + 1)
    X, Y = np.meshgrid(ax, ax, indexing="ij")
    kern = np.maximum(0.0, r - np.sqrt(X ** 2 + Y ** 2))
    kern /= kern.sum()
    kj = jnp.array(kern)[None, None]

    def apply(g_2d):
        return jax.lax.conv_general_dilated(g_2d[None, None], kj, (1, 1), "SAME")[0, 0]

    return apply
