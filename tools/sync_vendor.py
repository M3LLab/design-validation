#!/usr/bin/env python3
"""Refresh ``vendor/`` from the parent nn-cloaking checkout, or check it matches.

    python tools/sync_vendor.py            # copy parent -> vendor/
    python tools/sync_vendor.py --check    # diff only; exit 1 if vendor/ has drifted

Why this exists
---------------
``vendor/rayleigh_cloak``, ``vendor/jax_fem/solver.py`` and
``vendor/cudss_solver.py`` are copies of code whose home is the nn-cloaking
repo. They were copies for a good reason — this repo is meant to clone and run
standalone on a validation machine, with no dependency on the design repo — but
being copies, they drifted: every fix made while chasing a validation number
(``material_micro``, the disconnected-island cull, the ``uniform_cloak``
builder, the 64-bit PETSc index cast, ``exclusive_gpu``) was made HERE and never
went back upstream, so the two versions disagreed for months without anything
saying so.

The fix is not to delete the copies — that would break the standalone property.
It is to make them *derived* and *checked*: ``vendor/`` is always what actually
runs (so a validation run is reproducible from this repo alone), but it is
regenerated from the parent by this script and verified by ``--check``, which
``install.sh`` and the Docker build run. Drift is now loud instead of silent.

Direction is one-way: parent -> vendor. Edit the parent, then sync. If you must
hotfix here, sync it back upstream before committing, or ``--check`` will fail.
"""

from __future__ import annotations

import argparse
import filecmp
import shutil
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent.parent
IGNORE = shutil.ignore_patterns("__pycache__", "*.pyc", "nassar_experiments")

# (parent path, vendor path) — relative to the nn-cloaking root and to HERE.
# jax_fem/solver.py comes from patches/, not from the jax-fem/ checkout: that
# checkout is gitignored upstream, so patches/solver.py is its tracked original.
TREES = [("rayleigh_cloak", "vendor/rayleigh_cloak")]
FILES = [
    ("patches/solver.py", "vendor/jax_fem/solver.py"),
    ("rayleigh_cloak_3d/cudss_solver.py", "vendor/cudss_solver.py"),
]


def find_parent(explicit: str | None) -> Path | None:
    """Locate the nn-cloaking checkout this repo is vendored from, or None.

    None is a normal outcome: a standalone clone on a validation machine has no
    parent, and does not need one — ``vendor/`` is already populated and is what
    runs. Only a checkout sitting next to (or inside) nn-cloaking can sync.
    """
    candidates = [Path(explicit)] if explicit else [HERE.parent, HERE.parent / "nn-cloaking"]
    for c in candidates:
        if (c / "rayleigh_cloak" / "config.py").exists() and (c / "patches").is_dir():
            return c.resolve()
    if explicit:
        sys.exit(f"error: {explicit} is not an nn-cloaking checkout "
                 f"(no rayleigh_cloak/config.py + patches/)")
    return None


def diff_tree(src: Path, dst: Path) -> list[str]:
    """Relative paths under ``src`` that are missing from or differ in ``dst``."""
    out = []
    for s in sorted(src.rglob("*")):
        if s.is_dir() or "__pycache__" in s.parts or s.suffix == ".pyc":
            continue
        if "nassar_experiments" in s.parts:
            continue
        rel = s.relative_to(src)
        d = dst / rel
        if not d.exists() or not filecmp.cmp(s, d, shallow=False):
            out.append(str(rel))
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--check", action="store_true",
                    help="report drift and exit 1 instead of copying")
    ap.add_argument("--parent", default=None, help="path to the nn-cloaking checkout")
    args = ap.parse_args()

    parent = find_parent(args.parent)
    if parent is None:
        # Standalone clone: nothing to sync against, and vendor/ is authoritative.
        # Return 0 so install.sh / the Docker build can call --check unconditionally.
        print("no nn-cloaking checkout alongside this repo — "
              "using vendor/ as-is (standalone mode)")
        return 0 if args.check else 1
    print(f"parent: {parent}")
    drift: list[str] = []

    for src_rel, dst_rel in TREES:
        src, dst = parent / src_rel, HERE / dst_rel
        changed = diff_tree(src, dst)
        if args.check:
            drift += [f"{dst_rel}/{c}" for c in changed]
        else:
            shutil.rmtree(dst, ignore_errors=True)
            shutil.copytree(src, dst, ignore=IGNORE)
            print(f"  synced {dst_rel}/  ({len(changed)} file(s) changed)")

    for src_rel, dst_rel in FILES:
        src, dst = parent / src_rel, HERE / dst_rel
        same = dst.exists() and filecmp.cmp(src, dst, shallow=False)
        if args.check:
            if not same:
                drift.append(dst_rel)
        else:
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src, dst)
            print(f"  synced {dst_rel}  ({'unchanged' if same else 'updated'})")

    if args.check:
        if drift:
            print("\nvendor/ has drifted from the parent:")
            for d in drift:
                print(f"  {d}")
            print("\nReconcile upstream first, then: python tools/sync_vendor.py")
            return 1
        print("  vendor/ matches the parent")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
