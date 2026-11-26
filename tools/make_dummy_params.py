#!/usr/bin/env python3
"""Write a placeholder ``optimized_params.npz`` for a given cell grid.

``run_validation.build_canvas`` sizes its per-cell geometry array from
``cell_C_flat.shape[0]``, so validating a design on a grid that never went
through the homogenised optimiser still needs a params file with the right
number of rows. The values themselves are unused for a design whose cells all
have a ``canvas.npy`` — they are only overwritten from each cell's
``weights.npz`` (absent here) and reported. They are written as NaN so that
anything that *does* consume them fails loudly instead of quietly using zeros.

    python tools/make_dummy_params.py output_pixel_14x10/params_14x10.npz 14 10
"""
import sys
from pathlib import Path

import numpy as np

out, n_x, n_y = Path(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3])
n = n_x * n_y
out.parent.mkdir(parents=True, exist_ok=True)
np.savez(out, cell_C_flat=np.full((n, 4), np.nan), cell_rho=np.full(n, np.nan))
print(f"wrote {out}  ({n} cells = {n_x}x{n_y})")
