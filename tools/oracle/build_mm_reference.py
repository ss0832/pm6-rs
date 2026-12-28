#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-or-later
"""MOPAC with and without ``NOMM``, for molecules with ``CO-NH`` bonds.

Writes ``tests/data/mopac_mm_correction.tsv``, which ``tests/mm_correction.rs`` compares the
option ``mm_correction`` with: for each molecule the heat of formation with ``NOMM``, the one
without, and the difference between the two gradients. Every number comes out of MOPAC.

    python tools/oracle/fetch_mopac.py        # once, if MOPAC is not already present
    python tools/oracle/build_mm_reference.py
"""

from __future__ import annotations

import math
import os
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import run_mopac  # noqa: E402

OUT = Path(__file__).resolve().parents[2] / "tests" / "data" / "mopac_mm_correction.tsv"


def place(rows):
    """Cartesians of ``(symbol, i, r, j, angle, k, dihedral)`` rows, in A and degrees."""
    xyz = []
    for row in rows:
        n = len(xyz)
        if n == 0:
            xyz.append((row[0], 0.13, -0.21, 0.34))
            continue
        a = xyz[row[1]][1:]
        r = row[2]
        if n == 1:
            xyz.append((row[0], a[0] + r * 0.36, a[1] + r * 0.48, a[2] + r * 0.8))
            continue
        b, t = xyz[row[3]][1:], math.radians(row[4])
        if n == 2:
            c, p = (a[0] + 1.0, a[1] - 0.3, a[2] + 0.2), 0.0
        else:
            c, p = xyz[row[5]][1:], math.radians(row[6])
        sub = lambda u, v: [x - y for x, y in zip(u, v)]  # noqa: E731
        cross = lambda u, v: [u[1] * v[2] - u[2] * v[1], u[2] * v[0] - u[0] * v[2],  # noqa: E731
                              u[0] * v[1] - u[1] * v[0]]
        unit = lambda u: [x / math.sqrt(sum(y * y for y in u)) for x in u]  # noqa: E731
        ba = unit(sub(a, b))
        nrm = unit(cross(sub(b, c), ba))
        m = cross(nrm, ba)
        d = (-r * math.cos(t), r * math.sin(t) * math.cos(p), r * math.sin(t) * math.sin(p))
        xyz.append((row[0], *[a[i] + d[0] * ba[i] + d[1] * m[i] + d[2] * nrm[i] for i in range(3)]))
    return xyz


def methylacetamide(omega, h_out=0.0):
    """CH3-CO-NH-CH3 with the C-C-N-C dihedral at `omega`, N-H at `omega + 180 + h_out`."""
    return place([
        ("C",), ("C", 0, 1.51), ("O", 1, 1.23, 0, 121.0),
        ("N", 1, 1.37, 0, 116.0, 2, 180.0), ("H", 3, 1.01, 1, 119.0, 0, omega + 180.0 + h_out),
        ("C", 3, 1.45, 1, 122.0, 0, omega),
        ("H", 0, 1.09, 1, 109.5, 2, 0.0), ("H", 0, 1.09, 1, 109.5, 2, 120.0),
        ("H", 0, 1.09, 1, 109.5, 2, -120.0), ("H", 5, 1.09, 3, 109.5, 1, 180.0),
        ("H", 5, 1.09, 3, 109.5, 1, 60.0), ("H", 5, 1.09, 3, 109.5, 1, -60.0)])


def dipeptide(phi, psi, omega1, omega2):
    """Acetyl-alanine-methylamide."""
    return place([
        ("C",), ("C", 0, 1.51), ("O", 1, 1.23, 0, 121.0), ("N", 1, 1.35, 0, 116.0, 2, 180.0),
        ("H", 3, 1.01, 1, 119.0, 0, omega1 + 180.0), ("C", 3, 1.45, 1, 122.0, 0, omega1),
        ("C", 5, 1.53, 3, 110.0, 1, phi), ("C", 5, 1.53, 3, 110.0, 1, phi + 122.0),
        ("H", 5, 1.10, 3, 108.0, 1, phi - 118.0), ("O", 6, 1.23, 5, 120.0, 3, psi + 180.0),
        ("N", 6, 1.35, 5, 116.0, 3, psi), ("H", 10, 1.01, 6, 119.0, 5, omega2 + 180.0),
        ("C", 10, 1.45, 6, 122.0, 5, omega2),
        ("H", 0, 1.09, 1, 109.5, 2, 0.0), ("H", 0, 1.09, 1, 109.5, 2, 120.0),
        ("H", 0, 1.09, 1, 109.5, 2, -120.0), ("H", 7, 1.09, 5, 109.5, 3, 60.0),
        ("H", 7, 1.09, 5, 109.5, 3, 180.0), ("H", 7, 1.09, 5, 109.5, 3, -60.0),
        ("H", 12, 1.09, 10, 109.5, 6, 60.0), ("H", 12, 1.09, 10, 109.5, 6, 180.0),
        ("H", 12, 1.09, 10, 109.5, 6, -60.0)])


def amide(kind, twist=25.0):
    """R-CO-NH2: `kind` is what R is."""
    rows = [("C",), ("O", 0, 1.22), ("N", 0, 1.37, 1, 123.0),
            ("H", 2, 1.01, 0, 119.0, 1, twist), ("H", 2, 1.01, 0, 118.0, 1, 180.0 - twist)]
    rows += {
        "formamide": [("H", 0, 1.10, 1, 122.0, 2, 180.0)],
        "urea": [("N", 0, 1.38, 1, 122.0, 2, 180.0), ("H", 5, 1.01, 0, 117.0, 1, -15.0),
                 ("H", 5, 1.01, 0, 117.0, 1, 150.0)],
        "acetamide": [("C", 0, 1.51, 1, 121.0, 2, 180.0), ("H", 5, 1.09, 0, 109.5, 1, 10.0),
                      ("H", 5, 1.09, 0, 109.5, 1, 130.0), ("H", 5, 1.09, 0, 109.5, 1, -110.0)],
        "carbamate": [("O", 0, 1.36, 1, 123.0, 2, 180.0), ("H", 5, 0.97, 0, 108.0, 1, 5.0)],
    }[kind]
    return place(rows)


def reordered(atoms, order):
    return [atoms[i] for i in order]


NMA40 = methylacetamide(140.0)
NO_HYDROGEN = NMA40[:4] + [("F", *NMA40[4][1:])] + NMA40[5:]
SULPHUR = NMA40[:2] + [("S", *[a + (b - a) * 1.35 for a, b in zip(NMA40[1][1:], NMA40[2][1:])])] \
    + NMA40[3:]
UREA = amide("urea")

MOLECULES = [
    ("nma_trans", methylacetamide(180.0)),
    ("nma_twisted_20", methylacetamide(160.0)),
    ("nma_twisted_40", NMA40),
    ("nma_perpendicular", methylacetamide(90.0)),
    ("nma_cis_pyramidal", methylacetamide(12.0, 25.0)),
    ("formamide", amide("formamide")),
    ("acetamide", amide("acetamide")),
    ("urea", UREA),
    ("urea_other_nitrogen_first", reordered(UREA, [5, 0, 1, 2, 3, 4, 6, 7])),
    ("carbamic_acid", amide("carbamate")),
    ("dipeptide_helix", dipeptide(-60.0, -45.0, 172.0, -170.0)),
    ("dipeptide_strand", dipeptide(-130.0, 130.0, -165.0, 160.0)),
    ("fluoro_amide_without_nh", NO_HYDROGEN),
    ("thioamide", SULPHUR),
]


def main():
    lines = ["\t".join(["name", "geometry", "hof_nomm_kcal", "hof_kcal", "gradient_difference"])]
    tmp = Path(tempfile.mkdtemp(prefix="pm6rs_mm_"))
    for name, atoms in MOLECULES:
        xyz = tmp / f"{name}.xyz"
        # Rounded first, so that the table holds exactly what MOPAC was given.
        atoms = [(s, *[round(x, 6) for x in p]) for s, *p in atoms]
        body = "".join(f"{s} {x:.6f} {y:.6f} {z:.6f}\n" for s, x, y, z in atoms)
        xyz.write_text(f"{len(atoms)}\n{name}\n{body}", encoding="utf-8")
        got = [run_mopac.run(str(xyz), mode="gradient", workdir=str(tmp / f"{name}{i}"),
                             extra_keywords=kw) for i, kw in enumerate([("NOMM",), ()])]
        off, on = got
        diff = [b - a for a, b in zip(off["gradients_kcal_mol_ang"], on["gradients_kcal_mol_ang"])]
        lines.append("\t".join([
            name, "|".join(body.splitlines()), f"{off['heat_of_formation_kcal']:.8f}",
            f"{on['heat_of_formation_kcal']:.8f}", ",".join(f"{d:.4f}" for d in diff)]))
        print(f"{name:28s} NOMM {off['heat_of_formation_kcal']:12.6f}  "
              f"{on['heat_of_formation_kcal'] - off['heat_of_formation_kcal']:+.6f}  "
              f"max gradient difference {max(map(abs, diff)):.4f}")
    OUT.write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
