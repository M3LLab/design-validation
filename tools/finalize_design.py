"""Turn ``best_design.npz`` into validatable artefacts + visualisations.

The optimiser checkpoints ``best_design.npz`` on every improvement, but only
writes the per-cell ``canvas.npy`` files when its loop ends normally. This
regenerates them from the checkpoint so ``run_validation.py`` can validate the
optimised design on the physically-correct ``mesh_voids: remove`` path — which
is the only number worth quoting, since the optimiser itself sees the weak-void
surrogate (measured offset on the warm start: 0.6897 surrogate vs 0.7618 truth).

    python tools/finalize_design.py output_opt_f2
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

out = Path(sys.argv[1] if len(sys.argv) > 1 else "output_opt_f2").resolve()
d = np.load(out / "best_design.npz")
binary = d["canvas_binary"].astype(np.uint8)
mask = d["design_mask"]
n_x, n_y, cell_px = int(d["n_x"]), int(d["n_y"]), int(d["cell_px"])
print(f"best u_ratio (weak-void surrogate) = {float(d['u_ratio']):.4f} "
      f"at iteration {int(d['iteration'])}")

# ── per-cell canvases so run_validation.py can consume the design ──
cells = out / "cell_designs_optimized"
cells.mkdir(exist_ok=True)
n = 0
for ix in range(n_x):
    for iy in range(n_y):
        idx = ix * n_y + iy
        tile = binary[(n_y - 1 - iy) * cell_px:(n_y - iy) * cell_px,
                      ix * cell_px:(ix + 1) * cell_px]
        if tile.shape != (cell_px, cell_px):
            continue
        cd = cells / f"cell_{idx:03d}"
        cd.mkdir(exist_ok=True)
        np.save(cd / "canvas.npy", tile)
        n += 1
print(f"wrote {n} per-cell canvases -> {cells}")

# ── structure image: optimised design, with changed pixels highlighted ──
orig = None
op = out / "warm_start_canvas.npy"
if op.exists():
    orig = np.load(op)

img = np.full(binary.shape + (3,), 245, np.uint8)
img[binary > 0] = (40, 60, 90)          # cement
img[(binary == 0) & mask] = (255, 255, 255)   # void inside cloak
if orig is not None:
    ch = (binary != orig) & mask
    img[ch] = (200, 60, 60)             # flipped pixels

fig, ax = plt.subplots(figsize=(10, 10 * img.shape[0] / img.shape[1]))
ax.imshow(img, interpolation="nearest", aspect="equal")
ax.set_xticks([]); ax.set_yticks([])
for s in ax.spines.values():
    s.set_visible(False)
ax.set_title(f"optimised cloak  —  u_ratio(surrogate) = {float(d['u_ratio']):.4f}")
fig.tight_layout(pad=0.2)
fig.savefig(out / "optimized_structure.png", dpi=180, bbox_inches="tight")
plt.close(fig)
print(f"structure -> {out/'optimized_structure.png'}")

# ── convergence history ──
h = np.genfromtxt(out / "history.csv", delimiter=",", names=True)
acc = h["accepted"] == 1
fig, ax = plt.subplots(1, 2, figsize=(11, 4))
ax[0].plot(h["iter"], h["u_ratio"], "-", color="0.7", lw=1, zorder=1)
ax[0].scatter(h["iter"][acc], h["u_ratio"][acc], c="C2", s=36, zorder=3,
              label="accepted")
ax[0].scatter(h["iter"][~acc], h["u_ratio"][~acc], c="C3", s=24, marker="x",
              zorder=3, label="rejected")
ax[0].axhline(np.max(h["u_ratio"]), ls="--", c="C2", lw=.8, alpha=.7)
ax[0].set_xlabel("iteration"); ax[0].set_ylabel("u_ratio (weak-void surrogate)")
ax[0].grid(alpha=.3); ax[0].legend(loc="lower right", fontsize=8)
ax[1].step(h["iter"], h["k"], where="mid", color="C0")
ax[1].set_yscale("log"); ax[1].set_xlabel("iteration")
ax[1].set_ylabel("flip budget k"); ax[1].grid(alpha=.3)
fig.tight_layout(); fig.savefig(out / "history.png", dpi=150)
plt.close(fig)
print(f"history   -> {out/'history.png'}")
