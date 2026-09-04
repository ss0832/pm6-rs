# SPDX-License-Identifier: GPL-3.0-or-later
"""Scan one Cartesian coordinate and report MOPAC energies along the path.

Used to locate discontinuities in the PM6 correction terms: run the same path
with two methods and difference them, so the smooth SCF part cancels and only
the correction remains. A jump in that difference is a discontinuity in the
correction model itself.

Example -- isolate (D3 + H4 + H-H) for an ammonium/water pair by differencing
PM6-D3H4 against plain PM6::

    python tools/oracle/scan_coordinate.py nh4_water.xyz --atom 2 --axis z \\
        --lo 1.10 --hi 1.21 --steps 44 --charge 1 \\
        --method PM6-D3H4 --reference-method PM6

Prints a table and, at the end, the largest step-to-step jump in the difference
after subtracting the local linear trend -- i.e. the size of the discontinuity.
"""

import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import run_mopac  # noqa: E402

AXES = {"x": 0, "y": 1, "z": 2}


def scan(xyz, atom, axis, lo, hi, steps, method, charge, mult, reference_method=None):
    """Return [(coordinate, E_method, E_reference or None, difference or None)]."""
    base = run_mopac.read_xyz(xyz)
    if not 0 <= atom < len(base):
        raise SystemExit(f"atom index {atom + 1} outside a {len(base)}-atom geometry")
    rows = []
    for i in range(steps + 1):
        x = lo + (hi - lo) * i / steps
        delta = x - base[atom][1 + axis]
        disp = [(atom, axis, delta)]
        e = run_mopac.run(xyz, method, charge, mult, "1scf", displacements=disp)
        hof = e["heat_of_formation_kcal"]
        ref = None
        if reference_method:
            r = run_mopac.run(xyz, reference_method, charge, mult, "1scf", displacements=disp)
            ref = r["heat_of_formation_kcal"]
        rows.append((x, hof, ref, None if ref is None else hof - ref))
    return rows


def largest_jump(rows, column):
    """Largest |second difference| of `column`, i.e. the local non-smoothness.

    A smooth curve sampled on a uniform grid has a second difference of order
    h^2 * f''; a jump discontinuity leaves a residue of the jump size itself.
    """
    vals = [r[column] for r in rows]
    worst, at = 0.0, None
    for i in range(1, len(vals) - 1):
        if vals[i - 1] is None or vals[i] is None or vals[i + 1] is None:
            continue
        curv = abs(vals[i + 1] - 2 * vals[i] + vals[i - 1])
        if curv > worst:
            worst, at = curv, rows[i][0]
    return worst, at


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("xyz")
    ap.add_argument("--atom", type=int, required=True, help="1-based atom index")
    ap.add_argument("--axis", required=True, choices=list(AXES))
    ap.add_argument("--lo", type=float, required=True)
    ap.add_argument("--hi", type=float, required=True)
    ap.add_argument("--steps", type=int, default=40)
    ap.add_argument("--method", default="PM6-D3H4")
    ap.add_argument("--reference-method", default=None,
                    help="second method to difference against (cancels the SCF part)")
    ap.add_argument("--charge", type=int, default=0)
    ap.add_argument("--mult", type=int, default=1)
    args = ap.parse_args()

    rows = scan(args.xyz, args.atom - 1, AXES[args.axis], args.lo, args.hi,
                args.steps, args.method, args.charge, args.mult, args.reference_method)

    if args.reference_method:
        print(f"{'coord(A)':>10} {args.method:>18} {args.reference_method:>18} {'difference':>18}")
        for x, a, b, d in rows:
            print(f"{x:10.5f} {a:18.6f} {b:18.6f} {d:18.6f}")
        worst, at = largest_jump(rows, 3)
        label = f"{args.method} - {args.reference_method}"
    else:
        print(f"{'coord(A)':>10} {args.method:>18}")
        for x, a, _b, _d in rows:
            print(f"{x:10.5f} {a:18.6f}")
        worst, at = largest_jump(rows, 1)
        label = args.method

    h = (args.hi - args.lo) / args.steps
    print(f"\nlargest |second difference| of {label}: {worst:.6f} kcal/mol at {at}")
    print(f"grid spacing {h:.6f} A -- a smooth curve scales as h^2, a jump does not.")


if __name__ == "__main__":
    main()
