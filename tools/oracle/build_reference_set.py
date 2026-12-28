#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-or-later
"""Build the 100-molecule MOPAC PM6 reference set that `tests/mopac_oracle.rs` checks against.

Runs MOPAC v23.2.5 on every molecule below and writes what it reports to
``tests/data/mopac_pm6_reference.tsv``. Nothing in that file is written by hand: the geometry
column is what was sent to MOPAC and the value columns are what MOPAC sent back, so the test
compares pm6-rs against the oracle rather than against a number somebody once transcribed.

Usage::

    python tools/oracle/fetch_mopac.py          # once, if MOPAC is not already present
    python tools/oracle/build_reference_set.py  # regenerates the TSV
    python tools/oracle/build_reference_set.py --check   # fails if the TSV is stale

Why the geometries are built rather than typed
----------------------------------------------

A hundred hand-typed coordinate blocks cannot be reviewed. These come from a handful of
parameterised builders — linear, bent, pyramidal, tetrahedral, trigonal planar and bipyramidal,
octahedral, a benzene ring — driven by bond lengths and angles that are visible in one place and
close to experiment. What is being tested is agreement between two programs at *the same*
geometry, so the geometry needs to be reasonable and reproducible, not to be a minimum.

Coverage is deliberate rather than incidental: every row carries a `why` note, and
`report_coverage()` prints the element and property histogram the set achieves.
"""

from __future__ import annotations

import argparse
import math
import os
import re
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import run_mopac  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent.parent
OUT = ROOT / "tests" / "data" / "mopac_pm6_reference.tsv"

# --- geometry builders ----------------------------------------------------------------
#
# Each returns [(symbol, x, y, z), ...] in Angstrom.


def linear(*pairs):
    """`linear("O", ("C", 1.16), ("O", 1.16))` — atoms strung along z at cumulative offsets."""
    atoms = [(pairs[0], 0.0, 0.0, 0.0)]
    z = 0.0
    for sym, d in pairs[1:]:
        z += d
        atoms.append((sym, 0.0, 0.0, z))
    return atoms


def bent(a, b, c, r1, r2, angle_deg):
    """`b` at the origin, `a` along z, `c` at `angle` from it in the xz plane."""
    t = math.radians(angle_deg)
    return [
        (b, 0.0, 0.0, 0.0),
        (a, 0.0, 0.0, r1),
        (c, r2 * math.sin(t), 0.0, r2 * math.cos(t)),
    ]


def pyramidal(center, sub, r, angle_deg):
    """`center` with three `sub` at `angle` from the `+z` axis (NH3 at 107.8 deg)."""
    t = math.radians(angle_deg)
    atoms = [(center, 0.0, 0.0, 0.0)]
    for k in range(3):
        p = 2 * math.pi * k / 3
        atoms.append((sub,
                      r * math.sin(t) * math.cos(p),
                      r * math.sin(t) * math.sin(p),
                      r * math.cos(t)))
    return atoms


def tetrahedral(center, sub, r, subs=None):
    """Four substituents on the cube diagonals.

    `subs` replaces them one by one as `(symbol, bond_length)` pairs — a bare symbol keeps `r`.
    The length has to travel with the symbol: substituting Cl for H at H's bond length puts the
    chlorines 0.7 Å too close and produces a molecule 1300 kcal/mol above its own reference,
    which is what the first draft of this file did to chloroform.
    """
    unit = [(+1, +1, +1), (-1, -1, +1), (-1, +1, -1), (+1, -1, -1)]
    names = subs if subs is not None else [sub] * 4
    out = [(center, 0.0, 0.0, 0.0)]
    for name, u in zip(names, unit):
        sym, length = (name, r) if isinstance(name, str) else name
        d = length / math.sqrt(3.0)
        out.append((sym, u[0] * d, u[1] * d, u[2] * d))
    return out


def trigonal_planar(center, sub, r):
    atoms = [(center, 0.0, 0.0, 0.0)]
    for k in range(3):
        p = 2 * math.pi * k / 3
        atoms.append((sub, r * math.cos(p), r * math.sin(p), 0.0))
    return atoms


def octahedral(center, sub, r):
    return [(center, 0.0, 0.0, 0.0)] + [
        (sub, *v) for v in
        [(r, 0, 0), (-r, 0, 0), (0, r, 0), (0, -r, 0), (0, 0, r), (0, 0, -r)]
    ]


def bipyramidal(center, sub, r_ax, r_eq):
    atoms = [(center, 0.0, 0.0, 0.0), (sub, 0.0, 0.0, r_ax), (sub, 0.0, 0.0, -r_ax)]
    for k in range(3):
        p = 2 * math.pi * k / 3
        atoms.append((sub, r_eq * math.cos(p), r_eq * math.sin(p), 0.0))
    return atoms


def ring(n, r, sym, sub=None, r_sub=1.08):
    """Planar `n`-ring of `sym` at radius `r`, optionally with one `sub` on each vertex."""
    atoms = []
    outer = []
    for k in range(n):
        p = 2 * math.pi * k / n
        atoms.append((sym, r * math.cos(p), r * math.sin(p), 0.0))
        if sub:
            q = r + r_sub
            outer.append((sub, q * math.cos(p), q * math.sin(p), 0.0))
    return atoms + outer


def methyl(attach_z, direction=1.0, r_ch=1.09, tilt=110.0):
    """Three H forming a methyl whose C sits at `(0, 0, attach_z)`."""
    t = math.radians(180.0 - tilt)
    out = []
    for k in range(3):
        p = 2 * math.pi * k / 3
        out.append(("H",
                    r_ch * math.sin(t) * math.cos(p),
                    r_ch * math.sin(t) * math.sin(p),
                    attach_z + direction * r_ch * math.cos(t)))
    return out


def chain_ch3_x(x_sym, r_cx, r_ch=1.09):
    """CH3-X along z: C at the origin, X below, three H above."""
    return [("C", 0.0, 0.0, 0.0), (x_sym, 0.0, 0.0, -r_cx)] + methyl(0.0, +1.0, r_ch)


# --- coordination geometries ------------------------------------------------------------
#
# Unit direction sets, so a ligand builder only has to know how far out to put things.

TETRAHEDRON = [(1, 1, 1), (-1, -1, 1), (-1, 1, -1), (1, -1, -1)]
OCTAHEDRON = [(1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0), (0, 0, 1), (0, 0, -1)]
SQUARE = [(1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0)]
TRIGONAL_BIPYRAMID = [(0, 0, 1), (0, 0, -1),
                      (1, 0, 0), (-0.5, 0.8660254, 0), (-0.5, -0.8660254, 0)]


def _unit(v):
    n = math.sqrt(sum(c * c for c in v))
    return tuple(c / n for c in v)


def carbonyls(metal, directions, r_mc, r_co=1.145):
    """`M(CO)n`: each CO linear along its own `M–C` axis, which is what makes it a carbonyl."""
    out = [(metal, 0.0, 0.0, 0.0)]
    for d in directions:
        u = _unit(d)
        out.append(("C", *[r_mc * c for c in u]))
        out.append(("O", *[(r_mc + r_co) * c for c in u]))
    return out


def halide_complex(metal, halide, directions, r):
    out = [(metal, 0.0, 0.0, 0.0)]
    for d in directions:
        u = _unit(d)
        out.append((halide, *[r * c for c in u]))
    return out


def ammine(metal, directions, r_mn, r_nh=1.02):
    """`M(NH3)n`: each nitrogen on its axis with three H splayed away from the metal."""
    out = [(metal, 0.0, 0.0, 0.0)]
    for d in directions:
        u = _unit(d)
        n_pos = [r_mn * c for c in u]
        out.append(("N", *n_pos))
        # A frame with `u` as its z axis.
        tmp = (0.0, 0.0, 1.0) if abs(u[2]) < 0.9 else (1.0, 0.0, 0.0)
        e1 = _unit((u[1] * tmp[2] - u[2] * tmp[1],
                    u[2] * tmp[0] - u[0] * tmp[2],
                    u[0] * tmp[1] - u[1] * tmp[0]))
        e2 = _unit((u[1] * e1[2] - u[2] * e1[1],
                    u[2] * e1[0] - u[0] * e1[2],
                    u[0] * e1[1] - u[1] * e1[0]))
        t = math.radians(70.0)
        for k in range(3):
            p = 2 * math.pi * k / 3
            out.append(("H", *[
                n_pos[i]
                + r_nh * (math.sin(t) * (math.cos(p) * e1[i] + math.sin(p) * e2[i])
                          + math.cos(t) * u[i])
                for i in range(3)
            ]))
    return out


def sandwich(metal, r_axis, r_ring=1.21, r_ch=1.08, stagger_deg=36.0):
    """A metallocene: two parallel C5H5 rings at `±r_axis` along z, staggered."""
    out = [(metal, 0.0, 0.0, 0.0)]
    for sign, phase in ((+1.0, 0.0), (-1.0, math.radians(stagger_deg))):
        for k in range(5):
            p = phase + 2 * math.pi * k / 5
            out.append(("C", r_ring * math.cos(p), r_ring * math.sin(p), sign * r_axis))
        for k in range(5):
            p = phase + 2 * math.pi * k / 5
            q = r_ring + r_ch
            out.append(("H", q * math.cos(p), q * math.sin(p), sign * (r_axis + 0.02)))
    return out


def metal_alkyls(metal, n, r_mc, directions=None):
    """`M(CH3)n` with the methyls pointing away from the metal."""
    dirs = directions or {2: [(0, 0, 1), (0, 0, -1)],
                          3: [(1, 0, 0), (-0.5, 0.8660254, 0), (-0.5, -0.8660254, 0)],
                          4: TETRAHEDRON}[n]
    out = [(metal, 0.0, 0.0, 0.0)]
    for d in dirs:
        u = _unit(d)
        c = [r_mc * ui for ui in u]
        out.append(("C", *c))
        tmp = (0.0, 0.0, 1.0) if abs(u[2]) < 0.9 else (1.0, 0.0, 0.0)
        e1 = _unit((u[1] * tmp[2] - u[2] * tmp[1],
                    u[2] * tmp[0] - u[0] * tmp[2],
                    u[0] * tmp[1] - u[1] * tmp[0]))
        e2 = _unit((u[1] * e1[2] - u[2] * e1[1],
                    u[2] * e1[0] - u[0] * e1[2],
                    u[0] * e1[1] - u[1] * e1[0]))
        t = math.radians(70.0)
        for k in range(3):
            p = 2 * math.pi * k / 3
            out.append(("H", *[
                c[i] + 1.09 * (math.sin(t) * (math.cos(p) * e1[i] + math.sin(p) * e2[i])
                               + math.cos(t) * u[i])
                for i in range(3)
            ]))
    return out


# --- the set ---------------------------------------------------------------------------
#
# (name, charge, multiplicity, atoms, why)

M = []


def add(name, atoms, why, charge=0, mult=1):
    M.append((name, charge, mult, atoms, why))


# -- diatomics: the cheapest way to reach a lot of elements ---------------------------
DIATOMIC = [
    ("h2", "H", "H", 0.741, 0, 1, "the smallest closed shell"),
    ("n2", "N", "N", 1.098, 0, 1, "triple bond, second row"),
    ("o2", "O", "O", 1.208, 0, 3, "ground-state triplet: an open shell that is not a radical"),
    ("f2", "F", "F", 1.412, 0, 1, "the most electronegative pair"),
    ("cl2", "Cl", "Cl", 1.988, 0, 1, "third row, d-bearing in PM6"),
    ("br2", "Br", "Br", 2.281, 0, 1, "fourth row halogen"),
    ("i2", "I", "I", 2.666, 0, 1, "fifth row halogen"),
    ("co", "C", "O", 1.128, 0, 1, "polar triple bond"),
    ("no", "N", "O", 1.151, 0, 2, "doublet radical"),
    ("hf", "H", "F", 0.917, 0, 1, "largest dipole per bond in the second row"),
    ("hcl", "H", "Cl", 1.275, 0, 1, "H on a d-bearing partner"),
    ("hbr", "H", "Br", 1.414, 0, 1, "heavier halide"),
    ("hi", "H", "I", 1.609, 0, 1, "heaviest halide"),
    ("lih", "Li", "H", 1.595, 0, 1, "alkali hydride, very ionic"),
    ("lif", "Li", "F", 1.564, 0, 1, "the textbook ionic bond"),
    ("nah", "Na", "H", 1.887, 0, 1, "third-row alkali"),
    ("nacl", "Na", "Cl", 2.361, 0, 1, "the rocksalt pair as a molecule"),
    ("kcl", "K", "Cl", 2.667, 0, 1, "fourth-row alkali"),
    ("mgo", "Mg", "O", 1.749, 0, 1, "alkaline earth oxide"),
    ("cao", "Ca", "O", 1.822, 0, 1, "heavier alkaline earth"),
    ("sio", "Si", "O", 1.510, 0, 1, "silicon, d-bearing"),
    ("cs_mol", "C", "S", 1.535, 0, 1, "sulfur, d-bearing"),
    ("pn", "P", "N", 1.491, 0, 1, "phosphorus, d-bearing"),
    ("so", "S", "O", 1.481, 0, 3, "open-shell sulfur oxide"),
    ("clf", "Cl", "F", 1.628, 0, 1, "interhalogen"),
    ("brcl", "Br", "Cl", 2.136, 0, 1, "interhalogen, both heavy"),
    ("icl", "I", "Cl", 2.321, 0, 1, "interhalogen, largest pair"),
    ("bh", "B", "H", 1.232, 0, 1, "boron"),
    ("alh", "Al", "H", 1.648, 0, 1, "aluminium"),
    ("beh", "Be", "H", 1.343, 0, 2, "beryllium, doublet"),
    ("oh_rad", "O", "H", 0.970, 0, 2, "hydroxyl radical"),
    ("sh_rad", "S", "H", 1.341, 0, 2, "thiyl radical, d-bearing and open shell"),
    ("cn_rad", "C", "N", 1.172, 0, 2, "cyanide radical"),
    ("p2", "P", "P", 1.893, 0, 1, "phosphorus dimer"),
    ("zno_mol", "Zn", "O", 1.719, 0, 1, "transition metal, filled d shell"),
]
for nm, a, b, r, q, mu, why in DIATOMIC:
    add(nm, linear(a, (b, r)), why, q, mu)

# -- small polyatomics -----------------------------------------------------------------
add("water", bent("H", "O", "H", 0.958, 0.958, 104.5), "the reference case for everything")
add("h2s", bent("H", "S", "H", 1.336, 1.336, 92.1), "d-bearing centre, bent")
add("so2", bent("O", "S", "O", 1.432, 1.432, 119.3), "hypervalent-looking sulfur")
add("o3", bent("O", "O", "O", 1.278, 1.278, 116.8), "strained, hard for any SCF")
add("h2o2", [("O", 0.0, 0.0, 0.734), ("O", 0.0, 0.0, -0.734),
             ("H", 0.839, 0.400, 0.965), ("H", -0.839, -0.400, -0.965)],
    "a torsion, so the answer depends on more than bond lengths")
add("n2h4", [("N", 0.0, 0.0, 0.725), ("N", 0.0, 0.0, -0.725),
             ("H", 0.930, 0.310, 1.045), ("H", -0.560, 0.810, 1.045),
             ("H", -0.930, -0.310, -1.045), ("H", 0.560, -0.810, -1.045)],
    "two lone pairs facing each other")
add("co2", linear("O", ("C", 1.160), ("O", 1.160)), "linear, no dipole")
add("n2o", linear("N", ("N", 1.128), ("O", 1.184)), "linear, asymmetric")
add("hcn", linear("H", ("C", 1.064), ("N", 1.156)), "linear with an acidic H")
add("cs2", linear("S", ("C", 1.553), ("S", 1.553)), "two d-bearing partners, linear")
add("ammonia", pyramidal("N", "H", 1.012, 107.8), "the pyramidal reference")
add("ph3", pyramidal("P", "H", 1.420, 93.5), "d-bearing pyramid, tight angle")
add("ash3", pyramidal("As", "H", 1.519, 92.1), "fourth-row pyramid")
add("methane", tetrahedral("C", "H", 1.087), "the tetrahedral reference")
add("silane", tetrahedral("Si", "H", 1.480), "d-bearing tetrahedron")
add("ccl4", tetrahedral("C", "Cl", 1.767), "four heavy halogens on one centre")
add("cf4", tetrahedral("C", "F", 1.323), "the most electronegative substitution")
add("chcl3", tetrahedral("C", "H", 1.10, subs=["H", ("Cl", 1.767), ("Cl", 1.767), ("Cl", 1.767)]),
    "mixed substitution, so the frame is not symmetric")
add("ch3f", tetrahedral("C", "H", 1.09, subs=[("F", 1.383), "H", "H", "H"]), "C-F")
add("ch3cl", tetrahedral("C", "H", 1.09, subs=[("Cl", 1.785), "H", "H", "H"]), "C-Cl")
add("ch3br", tetrahedral("C", "H", 1.09, subs=[("Br", 1.933), "H", "H", "H"]), "C-Br")
add("ch3i", tetrahedral("C", "H", 1.09, subs=[("I", 2.132), "H", "H", "H"]), "C-I")
add("bf3", trigonal_planar("B", "F", 1.313), "planar, electron deficient")
add("bcl3", trigonal_planar("B", "Cl", 1.742), "planar with heavy halogens")
add("sf6", octahedral("S", "F", 1.564), "hypervalent octahedron, d shell doing work")
add("pf5", bipyramidal("P", "F", 1.577, 1.534), "trigonal bipyramid, two bond types")
add("sif4", tetrahedral("Si", "F", 1.552), "d-bearing centre, four halogens")
add("ticl4", tetrahedral("Ti", "Cl", 2.170), "transition metal, formally d0")
add("znch3_2", [("Zn", 0.0, 0.0, 0.0), ("C", 0.0, 0.0, 1.930), ("C", 0.0, 0.0, -1.930)]
    + methyl(1.930, +1.0) + methyl(-1.930, -1.0),
    "an organometallic: two Zn-C sigma bonds")

# -- organics --------------------------------------------------------------------------
add("ethane", [("C", 0.0, 0.0, 0.767), ("C", 0.0, 0.0, -0.767)]
    + methyl(0.767, +1.0) + methyl(-0.767, -1.0), "a C-C single bond and a torsion")
add("ethene", [("C", 0.0, 0.0, 0.668), ("C", 0.0, 0.0, -0.668),
               ("H", 0.923, 0.0, 1.232), ("H", -0.923, 0.0, 1.232),
               ("H", 0.923, 0.0, -1.232), ("H", -0.923, 0.0, -1.232)], "a planar double bond")
add("ethyne", linear("H", ("C", 1.061), ("C", 1.203), ("H", 1.061)), "a linear triple bond")
add("propane", [("C", 0.0, 0.0, 0.0), ("C", 1.260, 0.0, 0.870), ("C", -1.260, 0.0, 0.870),
                ("H", 0.0, 0.88, -0.63), ("H", 0.0, -0.88, -0.63),
                ("H", 1.30, 0.88, 1.50), ("H", 1.30, -0.88, 1.50), ("H", 2.16, 0.0, 0.26),
                ("H", -1.30, 0.88, 1.50), ("H", -1.30, -0.88, 1.50), ("H", -2.16, 0.0, 0.26)],
    "a three-carbon chain: the first case with two distinct carbons")
add("benzene", ring(6, 1.397, "C", "H", 1.084), "aromatic, the classic delocalised case")
add("pyridine", [("N", 0.0, 1.338, 0.0), ("C", 1.140, 0.706, 0.0), ("C", 1.199, -0.685, 0.0),
                 ("C", 0.0, -1.383, 0.0), ("C", -1.199, -0.685, 0.0), ("C", -1.140, 0.706, 0.0),
                 ("H", 2.049, 1.300, 0.0), ("H", 2.154, -1.198, 0.0), ("H", 0.0, -2.468, 0.0),
                 ("H", -2.154, -1.198, 0.0), ("H", -2.049, 1.300, 0.0)],
    "aromatic with a lone pair in the plane")
add("furan", [("O", 0.0, 1.163, 0.0), ("C", 1.092, 0.331, 0.0), ("C", 0.713, -0.968, 0.0),
              ("C", -0.713, -0.968, 0.0), ("C", -1.092, 0.331, 0.0),
              ("H", 2.061, 0.803, 0.0), ("H", 1.371, -1.824, 0.0),
              ("H", -1.371, -1.824, 0.0), ("H", -2.061, 0.803, 0.0)],
    "a five-ring with oxygen")
add("thiophene", [("S", 0.0, 1.190, 0.0), ("C", 1.234, -0.001, 0.0), ("C", 0.714, -1.234, 0.0),
                  ("C", -0.714, -1.234, 0.0), ("C", -1.234, -0.001, 0.0),
                  ("H", 2.280, 0.259, 0.0), ("H", 1.323, -2.128, 0.0),
                  ("H", -1.323, -2.128, 0.0), ("H", -2.280, 0.259, 0.0)],
    "the same ring with a d-bearing heteroatom")
add("methanol", [("C", 0.0, 0.0, 0.0), ("O", 0.0, 0.0, 1.425), ("H", 0.0, 0.890, 1.680)]
    + methyl(0.0, -1.0), "the smallest alcohol")
add("ethanol", [("C", 0.0, 0.0, 0.0), ("C", 1.512, 0.0, 0.0), ("O", -0.640, 1.220, 0.0),
                ("H", -1.600, 1.150, 0.0),
                ("H", -0.35, -0.55, 0.88), ("H", -0.35, -0.55, -0.88),
                ("H", 1.90, 1.02, 0.0), ("H", 1.90, -0.51, 0.89), ("H", 1.90, -0.51, -0.89)],
    "an alcohol with a chain")
add("dimethyl_ether", [("O", 0.0, 0.0, 0.0), ("C", 1.166, 0.0, 0.760),
                       ("C", -1.166, 0.0, 0.760),
                       ("H", 2.00, 0.0, 0.05), ("H", 1.22, 0.89, 1.40),
                       ("H", 1.22, -0.89, 1.40),
                       ("H", -2.00, 0.0, 0.05), ("H", -1.22, 0.89, 1.40),
                       ("H", -1.22, -0.89, 1.40)],
    "two C-O bonds on one oxygen")
add("dimethyl_sulfide", [("S", 0.0, 0.0, 0.0), ("C", 1.510, 0.0, 0.960),
                         ("C", -1.510, 0.0, 0.960),
                         ("H", 2.30, 0.0, 0.21), ("H", 1.57, 0.89, 1.59),
                         ("H", 1.57, -0.89, 1.59),
                         ("H", -2.30, 0.0, 0.21), ("H", -1.57, 0.89, 1.59),
                         ("H", -1.57, -0.89, 1.59)],
    "the same with a d-bearing centre")
add("formaldehyde", [("C", 0.0, 0.0, -0.529), ("O", 0.0, 0.0, 0.674),
                     ("H", 0.0, 0.939, -1.117), ("H", 0.0, -0.939, -1.117)],
    "the smallest carbonyl")
add("acetaldehyde", [("C", 0.0, 0.0, 0.0), ("O", 0.0, 1.216, 0.0), ("H", 0.0, -0.58, 0.94),
                     ("C", -1.20, -0.83, -0.42), ("H", -2.09, -0.21, -0.52),
                     ("H", -1.03, -1.33, -1.37), ("H", -1.39, -1.58, 0.34)],
    "a carbonyl with a methyl")
add("acetone", [("C", 0.0, 0.35, 0.0), ("O", 0.0, 1.57, 0.0),
                ("C", 1.29, -0.44, 0.0), ("C", -1.29, -0.44, 0.0),
                ("H", 2.13, 0.25, 0.0), ("H", 1.33, -1.08, 0.88), ("H", 1.33, -1.08, -0.88),
                ("H", -2.13, 0.25, 0.0), ("H", -1.33, -1.08, 0.88), ("H", -1.33, -1.08, -0.88)],
    "a symmetric ketone")
add("formic_acid", [("C", 0.0, 0.40, 0.0), ("O", 1.10, 0.99, 0.0), ("O", -1.05, 1.10, 0.0),
                    ("H", 0.0, -0.68, 0.0), ("H", -1.80, 0.49, 0.0)],
    "both C-O bond orders at once")
add("acetic_acid", [("C", 0.0, 0.0, 0.0), ("O", 1.20, 0.36, 0.0), ("O", -0.95, 0.95, 0.0),
                    ("H", -1.75, 0.45, 0.0), ("C", -0.45, -1.42, 0.0),
                    ("H", -1.53, -1.47, 0.0), ("H", -0.06, -1.93, 0.88),
                    ("H", -0.06, -1.93, -0.88)],
    "a carboxylic acid with a methyl")
add("acetonitrile", linear("N", ("C", 1.157), ("C", 1.458)) + methyl(2.615, +1.0),
    "a nitrile: a triple bond next to sp3")
add("nitromethane", [("N", 0.0, 0.0, 0.0), ("O", 1.10, 0.53, 0.0), ("O", -1.10, 0.53, 0.0),
                     ("C", 0.0, -1.49, 0.0), ("H", 0.0, -1.87, 1.02),
                     ("H", 0.89, -1.87, -0.51), ("H", -0.89, -1.87, -0.51)],
    "formally charge-separated, so the charges are the interesting part")
add("urea", [("C", 0.0, 0.0, 0.0), ("O", 0.0, 1.26, 0.0),
             ("N", 1.16, -0.70, 0.0), ("N", -1.16, -0.70, 0.0),
             ("H", 1.16, -1.71, 0.0), ("H", 2.02, -0.20, 0.0),
             ("H", -1.16, -1.71, 0.0), ("H", -2.02, -0.20, 0.0)],
    "two amides sharing a carbonyl")
add("formamide", [("C", 0.0, 0.0, 0.0), ("O", 0.0, 1.22, 0.0), ("N", 1.15, -0.70, 0.0),
                  ("H", -0.95, -0.55, 0.0), ("H", 1.15, -1.71, 0.0), ("H", 2.01, -0.20, 0.0)],
    "the amide bond")
add("twisted_amide", [("C", 0.0, 0.0, 0.0), ("O", 0.0, 1.23, 0.0), ("N", 1.16, -0.69, 0.0),
                      ("C", -1.30, -0.76, 0.0), ("H", 1.16, -1.70, 0.0),
                      ("C", 2.40, -0.05, 0.60),
                      ("H", -1.20, -1.84, 0.0), ("H", -1.86, -0.47, 0.89),
                      ("H", -1.86, -0.47, -0.89),
                      ("H", 2.35, 1.00, 0.35), ("H", 3.28, -0.45, 0.11),
                      ("H", 2.45, -0.16, 1.68)],
    "N-methylacetamide with the amide twisted: where MOPAC's default MMOK correction is "
    "non-zero (0.511 kcal/mol) and this reference, taken with NOMM, is not")
add("glycine", [("N", -1.45, 0.55, 0.0), ("C", -0.55, -0.58, 0.0), ("C", 0.90, -0.17, 0.0),
                ("O", 1.25, 0.99, 0.0), ("O", 1.75, -1.20, 0.0),
                ("H", 2.66, -0.88, 0.0), ("H", -0.75, -1.19, 0.88),
                ("H", -0.75, -1.19, -0.88), ("H", -1.30, 1.12, 0.82),
                ("H", -2.41, 0.24, 0.0)],
    "an amino acid: the smallest thing with both functional groups")
add("phenol", ring(6, 1.397, "C") + [
    ("O", 1.397 + 1.364, 0.0, 0.0), ("H", 1.397 + 1.364 + 0.30, 0.90, 0.0)] + [
    ("H", (1.397 + 1.084) * math.cos(2 * math.pi * k / 6),
     (1.397 + 1.084) * math.sin(2 * math.pi * k / 6), 0.0) for k in range(1, 6)],
    "aromatic with a substituent")
add("aniline", ring(6, 1.397, "C") + [
    ("N", 1.397 + 1.400, 0.0, 0.0),
    ("H", 1.397 + 1.75, 0.85, 0.30), ("H", 1.397 + 1.75, -0.85, 0.30)] + [
    ("H", (1.397 + 1.084) * math.cos(2 * math.pi * k / 6),
     (1.397 + 1.084) * math.sin(2 * math.pi * k / 6), 0.0) for k in range(1, 6)],
    "aromatic with a donor substituent")
add("imidazole", [("N", -1.09, 0.35, 0.0), ("C", -0.72, -0.94, 0.0), ("N", 0.60, -1.13, 0.0),
                  ("C", 1.10, 0.10, 0.0), ("C", 0.06, 1.02, 0.0),
                  ("H", -2.02, 0.74, 0.0), ("H", -1.42, -1.76, 0.0),
                  ("H", 2.15, 0.29, 0.0), ("H", 0.11, 2.10, 0.0)],
    "two chemically different nitrogens in one ring")
add("toluene", ring(6, 1.397, "C") + [("C", 1.397 + 1.510, 0.0, 0.0)]
    + methyl(0.0, 1.0)[:0]
    + [("H", 1.397 + 1.87, 0.51, 0.89), ("H", 1.397 + 1.87, 0.51, -0.89),
       ("H", 1.397 + 1.87, -1.02, 0.0)]
    + [("H", (1.397 + 1.084) * math.cos(2 * math.pi * k / 6),
        (1.397 + 1.084) * math.sin(2 * math.pi * k / 6), 0.0) for k in range(1, 6)],
    "an sp3 carbon on an aromatic ring")

# -- ions ------------------------------------------------------------------------------
add("ammonium", tetrahedral("N", "H", 1.021), "a closed-shell cation", charge=1)
add("hydroxide", linear("O", ("H", 0.964)), "a closed-shell anion", charge=-1)
add("hydronium", pyramidal("O", "H", 0.976, 112.0), "a protonated solvent cation", charge=1)
add("cyanide", linear("C", ("N", 1.177)), "a small anion with a triple bond", charge=-1)
add("acetate", [("C", 0.0, 0.0, 0.0), ("O", 1.10, 0.72, 0.0), ("O", -1.10, 0.72, 0.0),
                ("C", 0.0, -1.52, 0.0), ("H", 0.0, -1.90, 1.02),
                ("H", 0.89, -1.90, -0.51), ("H", -0.89, -1.90, -0.51)],
    "a delocalised anion: the two C-O bonds must come out equal", charge=-1)
add("nitrate", trigonal_planar("N", "O", 1.240), "a planar anion", charge=-1)
add("carbonate", trigonal_planar("C", "O", 1.290), "a dianion, the hardest charge state",
    charge=-2)
add("sulfate", tetrahedral("S", "O", 1.480), "a dianion on a d-bearing centre", charge=-2)
add("phosphate", tetrahedral("P", "O", 1.540), "a trianion", charge=-3)
add("methylammonium", [("N", 0.0, 0.0, 0.0), ("C", 0.0, 0.0, 1.499)]
    + [("H", 0.94, 0.0, -0.33), ("H", -0.47, 0.82, -0.33), ("H", -0.47, -0.82, -0.33)]
    + methyl(1.499, +1.0), "an organic cation", charge=1)
add("chloride", [("Cl", 0.0, 0.0, 0.0)], "a bare anion: no bonds at all", charge=-1)
add("sodium_cation", [("Na", 0.0, 0.0, 0.0)], "a bare cation", charge=1)

# -- radicals and open shells ----------------------------------------------------------
add("methyl_radical", [("C", 0.0, 0.0, 0.0), ("H", 0.0, 1.078, 0.0),
                       ("H", 0.934, -0.539, 0.0), ("H", -0.934, -0.539, 0.0)],
    "the planar carbon radical", mult=2)
add("nh2_radical", bent("H", "N", "H", 1.024, 1.024, 103.4), "an aminyl radical", mult=2)
add("ethyl_radical", [("C", 0.0, 0.0, 0.0), ("C", 1.490, 0.0, 0.0),
                      ("H", -0.55, 0.93, 0.0), ("H", -0.55, -0.93, 0.0),
                      ("H", 1.90, 1.02, 0.0), ("H", 1.90, -0.51, 0.89),
                      ("H", 1.90, -0.51, -0.89)],
    "a radical with a beta methyl", mult=2)
add("no2_radical", bent("O", "N", "O", 1.193, 1.193, 134.3), "a bent open-shell oxide", mult=2)
add("triplet_methylene", bent("H", "C", "H", 1.078, 1.078, 133.9),
    "a carbene ground-state triplet", mult=3)
add("oxygen_cation", linear("O", ("O", 1.116)), "an open-shell cation", charge=1, mult=2)

# -- a few larger / stiffer cases ------------------------------------------------------
add("water_dimer", [("O", 0.0, 0.0, 0.0), ("H", 0.0, 0.0, 0.958),
                    ("H", 0.927, 0.0, -0.240),
                    ("O", -0.20, 0.0, 2.850), ("H", -0.60, 0.76, 3.28),
                    ("H", -0.60, -0.76, 3.28)],
    "a hydrogen bond: the case the D3/H4 corrections exist for")
add("methane_dimer", tetrahedral("C", "H", 1.087)
    + [(s, x, y, z + 4.0) for (s, x, y, z) in tetrahedral("C", "H", 1.087)],
    "a pure dispersion contact")
add("naphthalene", [("C", 0.0, 0.714, 0.0), ("C", 0.0, -0.714, 0.0),
                    ("C", 1.243, 1.404, 0.0), ("C", 2.430, 0.708, 0.0),
                    ("C", 2.430, -0.708, 0.0), ("C", 1.243, -1.404, 0.0),
                    ("C", -1.243, 1.404, 0.0), ("C", -2.430, 0.708, 0.0),
                    ("C", -2.430, -0.708, 0.0), ("C", -1.243, -1.404, 0.0),
                    ("H", 1.243, 2.489, 0.0), ("H", 3.367, 1.252, 0.0),
                    ("H", 3.367, -1.252, 0.0), ("H", 1.243, -2.489, 0.0),
                    ("H", -1.243, 2.489, 0.0), ("H", -3.367, 1.252, 0.0),
                    ("H", -3.367, -1.252, 0.0), ("H", -1.243, -2.489, 0.0)],
    "two fused rings: the largest pi system in the set")


# -- organometallics and coordination complexes ----------------------------------------
#
# PM6's element coverage is the widest of any semiempirical Hamiltonian in common use — 70
# elements, transition metals and lanthanides included — and almost none of it was reachable
# from the oracle before 0.2.6. These are the structural motifs that coverage exists for.
add("ni_co_4", carbonyls("Ni", TETRAHEDRON, 1.838),
    "a tetrahedral carbonyl: the classic 18-electron complex")
add("fe_co_5", carbonyls("Fe", TRIGONAL_BIPYRAMID, 1.820),
    "trigonal bipyramidal, two inequivalent M-C distances by symmetry")
add("cr_co_6", carbonyls("Cr", OCTAHEDRON, 1.913), "an octahedral carbonyl")
add("mo_co_6", carbonyls("Mo", OCTAHEDRON, 2.063), "the same, second transition row")
add("w_co_6", carbonyls("W", OCTAHEDRON, 2.058), "the same, third transition row")
add("ferrocene", sandwich("Fe", 1.660),
    "a sandwich complex: eta-5 coordination, which no pairwise picture describes")
add("nickelocene", sandwich("Ni", 1.820),
    "the same sandwich with two more d electrons", mult=3)
add("zn_me2", metal_alkyls("Zn", 2, 1.930), "a linear main-group organometallic")
add("cd_me2", metal_alkyls("Cd", 2, 2.112), "the same, one row down")
add("hg_me2", metal_alkyls("Hg", 2, 2.083), "the same, mercury")
add("al_me3", metal_alkyls("Al", 3, 1.957), "a trigonal planar alkyl, electron deficient")
add("ga_me3", metal_alkyls("Ga", 3, 1.967), "the same, gallium")
add("sn_me4", metal_alkyls("Sn", 4, 2.144), "a tetrahedral tetraalkyl")
add("pb_me4", metal_alkyls("Pb", 4, 2.238), "the heaviest alkyl in the set")
add("ti_cl4_oct", halide_complex("Ti", "Cl", OCTAHEDRON, 2.310),
    "a formally hypervalent metal halide", charge=-2)
add("cisplatin", [("Pt", 0.0, 0.0, 0.0), ("Cl", 2.330, 0.0, 0.0), ("Cl", -2.330, 0.0, 0.0)]
    + ammine("Pt", [(0, 1, 0), (0, -1, 0)], 2.010)[1:],
    "square planar with two ligand types: a real coordination compound")
add("co_nh3_6", ammine("Co", OCTAHEDRON, 1.960),
    "a classic Werner complex, tripositive", charge=3)
add("cu_h2o_4", [("Cu", 0.0, 0.0, 0.0)] + [
    a for d in SQUARE for a in [
        ("O", *[1.95 * c for c in _unit(d)]),
        ("H", *[1.95 * c + 0.6 for c in _unit(d)]),
        ("H", *[1.95 * c - 0.3 for c in _unit(d)])]],
    "an aqua complex on an open-shell d9 metal", charge=2, mult=2)
add("permanganate", tetrahedral("Mn", "O", 1.629), "a d0 oxo anion", charge=-1)
add("chromate", tetrahedral("Cr", "O", 1.660), "a d0 oxo dianion", charge=-2)
add("gdf3", trigonal_planar("Gd", "F", 2.100),
    "a lanthanide: PM6 treats these as sparkles, a path with no other oracle coverage")
add("eucl3", trigonal_planar("Eu", "Cl", 2.550), "a second lanthanide sparkle")
add("ch3mgcl", [("Mg", 0.0, 0.0, 0.0), ("Cl", 0.0, 0.0, -2.180), ("C", 0.0, 0.0, 2.100)]
    + methyl(2.100, +1.0), "a Grignard reagent: a polar metal-carbon bond")
add("bh3_nh3", [("B", 0.0, 0.0, 0.0), ("N", 0.0, 0.0, 1.658)]
    + [("H", 1.03 * math.cos(2 * math.pi * k / 3), 1.03 * math.sin(2 * math.pi * k / 3), -0.40)
       for k in range(3)]
    + [("H", 0.95 * math.cos(2 * math.pi * k / 3 + 0.5),
        0.95 * math.sin(2 * math.pi * k / 3 + 0.5), 2.03) for k in range(3)],
    "a dative bond, which a bond-order picture cannot assign")

# -- more open shells -------------------------------------------------------------------
#
# Doublets, triplets, a quartet and a quintet, on main-group and transition-metal centres.
# The unrestricted path had four oracle cases before 0.2.6, all of them doublet radicals on
# second-row atoms.
add("clo2_radical", bent("O", "Cl", "O", 1.470, 1.470, 117.6),
    "a doublet on a d-bearing centre", mult=2)
add("methoxy_radical", [("O", 0.0, 0.0, 0.0), ("C", 0.0, 0.0, 1.376)] + methyl(1.376, +1.0),
    "an oxygen-centred radical next to sp3 carbon", mult=2)
add("allyl_radical", [("C", 0.0, 0.0, 0.0), ("C", 1.220, 0.700, 0.0), ("C", -1.220, 0.700, 0.0),
                      ("H", 0.0, -1.08, 0.0),
                      ("H", 2.16, 0.16, 0.0), ("H", 1.25, 1.79, 0.0),
                      ("H", -2.16, 0.16, 0.0), ("H", -1.25, 1.79, 0.0)],
    "a delocalised radical: the spin must not localise on one end", mult=2)
add("benzyl_radical", ring(6, 1.397, "C") + [("C", 1.397 + 1.430, 0.0, 0.0),
                                             ("H", 1.397 + 2.00, 0.93, 0.0),
                                             ("H", 1.397 + 2.00, -0.93, 0.0)]
    + [("H", (1.397 + 1.084) * math.cos(2 * math.pi * k / 6),
        (1.397 + 1.084) * math.sin(2 * math.pi * k / 6), 0.0) for k in range(1, 6)],
    "a radical conjugated into a ring", mult=2)
add("phenoxyl_radical", ring(6, 1.397, "C") + [("O", 1.397 + 1.250, 0.0, 0.0)]
    + [("H", (1.397 + 1.084) * math.cos(2 * math.pi * k / 6),
        (1.397 + 1.084) * math.sin(2 * math.pi * k / 6), 0.0) for k in range(1, 6)],
    "an oxygen radical on an aromatic ring", mult=2)
add("nitrene_hn", linear("H", ("N", 1.036)), "a triplet nitrene", mult=3)
add("carbene_ch2_singlet", bent("H", "C", "H", 1.111, 1.111, 102.4),
    "the singlet carbene, for contrast with the triplet above")
add("o2_singlet", linear("O", ("O", 1.216)),
    "singlet dioxygen: the same geometry as the triplet, a different state")
add("s2_triplet", linear("S", ("S", 1.889)), "a triplet on d-bearing atoms", mult=3)
add("nf2_radical", bent("F", "N", "F", 1.363, 1.363, 103.2), "a halogenated doublet", mult=2)
add("methyl_cation", trigonal_planar("C", "H", 1.087), "a planar carbocation", charge=1)
add("methyl_anion", pyramidal("C", "H", 1.094, 108.0), "a pyramidal carbanion", charge=-1)
add("benzene_cation", ring(6, 1.397, "C", "H", 1.084),
    "an aromatic radical cation", charge=1, mult=2)
add("benzene_anion", ring(6, 1.397, "C", "H", 1.084),
    "an aromatic radical anion", charge=-1, mult=2)
add("quartet_nitrogen", [("N", 0.0, 0.0, 0.0)], "an atom in its quartet ground state", mult=4)
add("quintet_iron", [("Fe", 0.0, 0.0, 0.0)], "a high-spin transition-metal atom", mult=5)
add("triplet_oxygen_atom", [("O", 0.0, 0.0, 0.0)], "an atom in its triplet ground state",
    mult=3)
add("fecl3", trigonal_planar("Fe", "Cl", 2.140),
    "a high-spin metal halide: five unpaired electrons", mult=6)
add("mncl2", linear("Cl", ("Mn", 2.202), ("Cl", 2.202)),
    "a linear high-spin dihalide", mult=6)


# -- every remaining parameterised element -----------------------------------------------
#
# PM6 is parameterised for ~70 elements and the hand-written entries above reach fewer than
# half of them. Rather than inventing a chemistry for each of the rest, every element that is
# not yet covered gets the simplest molecule that exercises its parameters: a hydride at the sum
# of the two covalent radii, or — for the lanthanide sparkles, which have no orbitals of their
# own and cannot bond to hydrogen in this model — a trifluoride.
#
# Driven from the crate's own tables, so "every element" means every element pm6-rs claims,
# and `every_parameterised_element_is_covered` in the test asserts the two agree.

DATA = ROOT / "src" / "data"


def read_csv(path):
    rows = []
    with open(path, encoding="utf-8") as fh:
        header = None
        for line in fh:
            if line.startswith("#") or not line.strip():
                continue
            fields = line.rstrip("\n").split(",")
            if header is None:
                header = fields
                continue
            rows.append(dict(zip(header, fields)))
    return rows


def coverage_sweep(existing):
    params = read_csv(DATA / "pm6_parameters.csv")
    sparkles = read_csv(DATA / "pm6_sparkles.csv")
    elements = read_csv(DATA / "element_data.csv")
    radii = {int(r["z"]): float(r["rcov"]) for r in read_csv(DATA / "d3_radii.csv")}
    tore = {r["sym"]: float(r["tore"]) for r in elements}

    sparkle_syms = {r["sym"] for r in sparkles}
    # `uss = betas = 0` is a placeholder row, not a parameterisation: PM6 has no At or Fr, and
    # MOPAC refuses them. Skipping them here is what lets the coverage assertion in
    # `tests/mopac_oracle.rs` be "every element that is actually parameterised".
    want = [
        (int(r["z"]), r["sym"])
        for r in params
        if float(r["uss"]) != 0.0 or float(r["betas"]) != 0.0
    ]
    want += [(int(r["z"]), r["sym"]) for r in sparkles if r["sym"] not in {s for _, s in want}]
    # MOPAC declines thorium with "MISSING VAN DER WAALS RADIUS FOR TH" — a COSMO table it
    # consults unconditionally, not a PM6 parameter. There is no reference to be had, so the
    # element is excluded here and named in the test's exception list rather than silently
    # producing a row that failed.
    want = [(z, s) for z, s in want if s != "Th"]

    r_h = radii.get(1, 0.32)
    r_f = radii.get(9, 0.57)
    added = []
    for z, sym in sorted(want):
        if sym in existing:
            continue
        rc = radii.get(z)
        if rc is None:
            continue
        if sym in sparkle_syms:
            # A sparkle is a +3 point charge with no valence orbitals: give it three fluorides,
            # which is the coordination its parameters were fitted for.
            atoms = trigonal_planar(sym, "F", rc + r_f)
            n_elec = tore.get(sym, 3.0) + 3 * tore.get("F", 7.0)
            why = f"lanthanide sparkle {sym}: the only path with no other oracle coverage"
        else:
            atoms = linear(sym, ("H", rc + r_h))
            n_elec = tore.get(sym, 0.0) + tore.get("H", 1.0)
            why = f"parameter coverage for {sym}"
        mult = 1 if round(n_elec) % 2 == 0 else 2
        add(f"cover_{sym.lower()}", atoms, why, mult=mult)
        added.append(sym)
    return added


_COVERED = {a[0] for _, _, _, atoms, _ in M for a in atoms}
_ADDED = coverage_sweep(_COVERED)


# -- the same physics away from the axes, and the states an SCF is most likely to get wrong --
#
# Everything above lies along or across a coordinate axis. These are turned by a fixed rotation,
# so that a wrong rotation matrix shows, and they are chosen for what went wrong before 1.0.0:
# metals whose first SCF solution is not the ground state, noble gases (whose p shell is one
# above their s shell), ions, triple bonds beside other groups, and nitrogen flat and not flat.


def turned(atoms):
    """`atoms` after a rotation by 1 rad about (1, 2, 3)."""
    x, y, z = _unit((1.0, 2.0, 3.0))
    c, s = math.cos(1.0), math.sin(1.0)
    d = 1.0 - c
    r = ((c + x * x * d, x * y * d - z * s, x * z * d + y * s),
         (y * x * d + z * s, c + y * y * d, y * z * d - x * s),
         (z * x * d - y * s, z * y * d + x * s, c + z * z * d))
    return [(a[0], *[sum(row[k] * a[k + 1] for k in range(3)) for row in r]) for a in atoms]


def dimethylamide(metal, r):
    """M-N(CH3)2, flat at nitrogen."""
    carbon = [(0.75, side * 1.25, 0.0) for side in (1, -1)]
    hydrogen = [(0.2, 2.18, 0.0), (1.38, 1.35, 0.9), (1.38, 1.35, -0.9)]
    return ([("N", 0.0, 0.0, 0.0), (metal, -r, 0.0, 0.0)] + [("C", *c) for c in carbon]
            + [("H", x, side * y, z) for side in (1, -1) for x, y, z in hydrogen])


def around(centre, directions, *shells):
    """`centre` with, along each direction, the atoms `(symbol, distance)` of `shells`."""
    return [(centre, 0.0, 0.0, 0.0)] + [
        (sym, *[r * c for c in _unit(u)]) for u in directions for sym, r in shells]


PLANE3 = [(1, 0, 0), (-0.5, 0.8660254, 0), (-0.5, -0.8660254, 0)]
AXIS2 = [(0, 0, 1), (0, 0, -1)]
TRI5 = PLANE3 + AXIS2
OCTA6 = [(1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0), (0, 0, 1), (0, 0, -1)]
SQUARE4 = OCTA6[:4]
WATER_ON_Z = [("O", 0.0, 0.0, 0.0), ("H", 0.77, 0.0, 0.58), ("H", -0.77, 0.0, 0.58)]

TURNED = [
    ("scf3", around("Sc", PLANE3, ("F", 1.85)), 0, 1, "d0 halide"),
    ("ycl3", around("Y", PLANE3, ("Cl", 2.45)), 0, 1, "d0 halide, fifth row"),
    ("laf3", around("La", PLANE3, ("F", 2.2)), 0, 1, "lanthanum with its full d shell"),
    ("lucl3", around("Lu", PLANE3, ("Cl", 2.4)), 0, 1, "lutetium with its full d shell"),
    ("zrcl4", around("Zr", TETRAHEDRON, ("Cl", 2.33)), 0, 1, "d0 tetrahedron, fifth row"),
    ("hfcl4", around("Hf", TETRAHEDRON, ("Cl", 2.32)), 0, 1, "d0 tetrahedron, sixth row"),
    ("vf5", around("V", TRI5, ("F", 1.72)), 0, 1, "d0 bipyramid"),
    ("wf6", around("W", OCTA6, ("F", 1.83)), 0, 1, "d0 octahedron"),
    ("oso4", around("Os", TETRAHEDRON, ("O", 1.71)), 0, 1, "d0 oxide"),
    ("ticl3", around("Ti", PLANE3, ("Cl", 2.2)), 0, 2, "d1"),
    ("vcl3", around("V", PLANE3, ("Cl", 2.2)), 0, 3, "d2"),
    ("crf3", around("Cr", PLANE3, ("F", 1.75)), 0, 4, "d3"),
    ("fecl2", around("Fe", AXIS2, ("Cl", 2.15)), 0, 5, "high-spin d6"),
    ("cocl2", around("Co", AXIS2, ("Cl", 2.1)), 0, 4, "high-spin d7"),
    ("nicl2", around("Ni", AXIS2, ("Cl", 2.1)), 0, 3, "high-spin d8"),
    ("ptcl4_dianion", around("Pt", SQUARE4, ("Cl", 2.33)), -2, 1, "square-planar d8"),
    ("aucl4_anion", around("Au", SQUARE4, ("Cl", 2.29)), -1, 1, "square-planar d8"),
    ("co_cn_6", around("Co", OCTA6, ("C", 1.9), ("N", 3.06)), -3, 1, "low-spin d6 cyanide"),
    ("hgcl2", around("Hg", AXIS2, ("Cl", 2.3)), 0, 1, "d10"),
    ("sbf5", around("Sb", TRI5, ("F", 1.88)), 0, 1, "main-group bipyramid, fifth row"),
    ("hehp", linear("He", ("H", 0.8)), 1, 1, "helium, and the smallest cation"),
    ("nef_anion", linear("Ne", ("F", 1.84)), -1, 1, "neon"),
    ("arhp", linear("Ar", ("H", 1.25)), 1, 1, "argon"),
    ("krf2", around("Kr", AXIS2, ("F", 1.89)), 0, 1, "krypton"),
    ("xef4", around("Xe", SQUARE4, ("F", 1.95)), 0, 1, "xenon"),
    ("ar_water", [("Ar", 0.0, 0.0, -3.4)] + WATER_ON_Z, 0, 1, "a noble gas beside a molecule"),
    ("nitrosyl_cation", linear("N", ("O", 1.06)), 1, 1, "a linear cation"),
    ("nitronium", linear("O", ("N", 1.15), ("O", 1.15)), 1, 1, "a linear cation"),
    ("phosphonium", around("P", TETRAHEDRON, ("H", 1.39)), 1, 1, "a d-bearing cation"),
    ("li_water", [("Li", 0.0, 0.0, -1.85)] + WATER_ON_Z, 1, 1, "an alkali cation, bound"),
    ("mg_water", [("Mg", 0.0, 0.0, -1.95)] + WATER_ON_Z, 2, 1, "a dication, bound"),
    ("ca_water", [("Ca", 0.0, 0.0, -2.25)] + WATER_ON_Z, 2, 1, "a dication with no p shell filled"),
    ("zn_water", [("Zn", 0.0, 0.0, -1.9)] + WATER_ON_Z, 2, 1, "a transition-metal dication"),
    ("alcl4_anion", around("Al", TETRAHEDRON, ("Cl", 2.15)), -1, 1, "a d-bearing anion"),
    ("propyne", linear("H", ("C", 1.06), ("C", 1.207), ("C", 1.46)) + methyl(3.727, +1.0),
     0, 1, "a triple bond that is not on a symmetry centre"),
    ("butadiyne", linear("H", ("C", 1.06), ("C", 1.21), ("C", 1.38), ("C", 1.21), ("H", 1.06)),
     0, 1, "two triple bonds"),
    ("c2_stretched", linear("H", ("C", 1.06), ("C", 1.30), ("H", 1.06)), 0, 1,
     "a triple bond where MOPAC's correction to it is part way off"),
    ("nme3", [("N", 0.0, 0.0, 0.0), ("C", 1.40, 0.0, 0.40), ("C", -0.70, 1.2124, 0.40),
              ("C", -0.70, -1.2124, 0.40)]
     + [("H", 1.9, 0.0, -0.57), ("H", 1.6, 0.9, 0.98), ("H", 1.6, -0.9, 0.98)]
     + [("H", -0.95, 1.6454, -0.57), ("H", -1.5794, 0.9356, 0.98), ("H", -0.0206, 1.8356, 0.98)]
     + [("H", -0.95, -1.6454, -0.57), ("H", -0.0206, -1.8356, 0.98),
        ("H", -1.5794, -0.9356, 0.98)],
     0, 1, "a pyramidal nitrogen with three heavy neighbours"),
    ("csno3", [("N", 0.0, 0.0, 0.0), ("O", 1.25, 0.0, 0.0), ("O", -0.625, 1.0825, 0.0),
               ("O", -0.625, -1.0825, 0.0), ("Cs", -3.05, 0.0, 0.0)],
     0, 1, "a planar nitrogen beside a metal that MOPAC bonds to nothing"),
    ("li_nme2", dimethylamide("Li", 1.75), 0, 1, "lithium is no ligand of nitrogen"),
    ("mg_nme2_cation", dimethylamide("Mg", 1.95), 1, 1, "nor is magnesium"),
    ("hzn_nme2", dimethylamide("Zn", 1.85) + [("H", -3.4, 0.0, 0.0)], 0, 1, "but zinc is"),
    ("tl_anion", [("Tl", 0.0, 0.0, 0.0)], -1, 1, "thallium with its 6s electrons in the 6p shell"),
    ("tlcl2", bent("Cl", "Tl", "Cl", 2.35, 2.35, 120.0), 0, 2, "the same in a radical"),
    ("tlcn_triplet", linear("Tl", ("C", 2.25), ("N", 1.16)), 0, 3, "and in a triplet"),
    ("tlcl3_anion", [("Tl", 0.0, 0.0, 0.0), ("Cl", 2.5, 0.0, 0.3), ("Cl", -1.25, 2.1, 0.3),
                     ("Cl", -1.25, -2.1, 0.3)], -1, 2, "and with three chlorides"),
]
for nm, atoms, q, mu, why in TURNED:
    add(nm, turned(atoms), why, charge=q, mult=mu)


def geometry_field(atoms):
    return "|".join(f"{s} {x:.6f} {y:.6f} {z:.6f}" for s, x, y, z in atoms)


COLUMNS = [
    "name", "charge", "multiplicity", "n_atoms", "geometry",
    "hof_kcal", "ionization_potential_ev", "homo_ev", "lumo_ev",
    "dipole_debye", "charges", "why",
]


IP_LINE = re.compile(r"^\s*IONIZATION POTENTIAL\s*=\s*(-?\d+\.\d+)\s*EV", re.M)
FRONTIER_LINE = re.compile(r"^\s*HOMO LUMO ENERGIES \(EV\)\s*=\s*(.+)$", re.M)
FLOAT = re.compile(r"-?\d+\.\d+")


def parse_out(path):
    """The frontier orbitals, which MOPAC prints but does not put in the AUX file for `1SCF`.

    Worth having beside the heat of formation because they are a different kind of quantity: an
    energy can be right while the orbitals it came from are wrong, and the heat of formation is
    a single number that a compensating error can hide in.

    The energy partition (electronic / core-core / total) is **not** here — MOPAC does not print
    it under `1SCF` and does not put it in the AUX file either, so an earlier draft of this
    function silently produced empty columns and a test that made zero comparisons while
    reporting success. It would need `ENPART`, which is what `tests/debug_partition.rs` uses.

    `HOMO LUMO ENERGIES` is parsed only when the line yields exactly two well-formed floats:
    MOPAC prints them with no separator when both are wide (`-3.869107.997` for chloride), and a
    lenient pattern reads that as one number.
    """
    try:
        text = Path(path).read_text(encoding="utf-8", errors="replace")
    except OSError:
        return {}
    out = {}
    if m := IP_LINE.search(text):
        out["ionization_potential_ev"] = float(m.group(1))
    if m := FRONTIER_LINE.search(text):
        vals = FLOAT.findall(m.group(1))
        if len(vals) == 2:
            out["homo_ev"] = float(vals[0])
            out["lumo_ev"] = float(vals[1])
    return out


def compute():
    rows, failures = [], []
    tmp = Path(tempfile.mkdtemp(prefix="pm6rs_refset_"))
    for i, (name, charge, mult, atoms, why) in enumerate(M, 1):
        xyz = tmp / f"{name}.xyz"
        with open(xyz, "w", encoding="utf-8") as fh:
            fh.write(f"{len(atoms)}\n{name}\n")
            for s, x, y, z in atoms:
                fh.write(f"{s} {x:.8f} {y:.8f} {z:.8f}\n")
        work = tmp / name
        try:
            # `NOMM` disables MMOK, MOPAC's **molecular-mechanics correction to the amide
            # rotation barrier**, which it applies by default.
            #
            # MMOK is not part of the PM6 Hamiltonian; it is a classical patch on top of it, and
            # pm6-rs does not implement it. Leaving it on would make the reference a different
            # model from the one under test, and the difference is not hypothetical: on a
            # twisted N-methylacetamide it is **0.511 kcal/mol**. It happens to be exactly zero
            # for every molecule in this set — the amides here are planar, which is where the
            # barrier correction vanishes — so this flag changes none of the numbers today. It
            # is here so that adding a twisted amide later measures the Hamiltonian rather than
            # silently reporting MMOK as a 0.5 kcal/mol defect in pm6-rs.
            r = run_mopac.run(str(xyz), method="PM6", charge=charge, mult=mult, mode="1scf",
                              workdir=str(work), extra_keywords=("NOMM",))
            r.update(parse_out(work / f"{name}.out"))
        except Exception as exc:                                  # noqa: BLE001
            failures.append((name, str(exc).splitlines()[0][:100]))
            print(f"[{i:3d}/{len(M)}] {name:22s} FAILED")
            continue
        hof = r["heat_of_formation_kcal"]
        if hof is None:
            failures.append((name, "MOPAC produced no heat of formation"))
            print(f"[{i:3d}/{len(M)}] {name:22s} no HoF")
            continue
        # An empty cell means "MOPAC did not report this for this molecule" — a monatomic ion
        # has no nuclear repulsion and no dipole to report — and the test skips those cells
        # rather than comparing against a fabricated zero.
        def num(key, prec):
            v = r.get(key)
            return "" if v is None else f"{v:.{prec}f}"

        dip = r["dipole_debye"]
        dip_total = math.sqrt(sum(c * c for c in dip[:3])) if dip else None
        charges = r["charges"] or []
        rows.append({
            "name": name,
            "charge": f"{charge}",
            "multiplicity": f"{mult}",
            "n_atoms": f"{len(atoms)}",
            "geometry": geometry_field(atoms),
            "hof_kcal": f"{hof:.10f}",
            "ionization_potential_ev": num("ionization_potential_ev", 6),
            "homo_ev": num("homo_ev", 4),
            "lumo_ev": num("lumo_ev", 4),
            "dipole_debye": "" if dip_total is None else f"{dip_total:.6f}",
            "charges": ",".join(f"{c:.6f}" for c in charges),
            "why": why,
        })
        print(f"[{i:3d}/{len(M)}] {name:22s} HoF {hof:14.6f} kcal/mol")
    return rows, failures


def render(rows):
    out = ["\t".join(COLUMNS)]
    for r in rows:
        out.append("\t".join(r[c] for c in COLUMNS))
    return "\n".join(out) + "\n"


def report_coverage(rows):
    elements, charges, mults = set(), set(), set()
    for r in rows:
        for atom in r["geometry"].split("|"):
            elements.add(atom.split()[0])
        charges.add(int(r["charge"]))
        mults.add(int(r["multiplicity"]))
    print(f"\n{len(rows)} molecules")
    print(f"  elements      {len(elements)}: {' '.join(sorted(elements))}")
    print(f"  charges       {sorted(charges)}")
    print(f"  multiplicities{sorted(mults)}")
    print(f"  quantities    heat of formation, ionization potential, HOMO, LUMO, "
          f"dipole, {sum(len(r['charges'].split(',')) for r in rows)} atomic charges")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--check", action="store_true",
                    help="exit non-zero if the committed TSV is not what would be generated")
    args = ap.parse_args()

    print(f"{len(M)} molecules defined")
    rows, failures = compute()
    text = render(rows)
    if failures:
        print(f"\n{len(failures)} did not produce a reference:")
        for name, why in failures:
            print(f"  {name:22s} {why}")

    if args.check:
        if not OUT.exists() or OUT.read_text(encoding="utf-8") != text:
            print(f"\n{OUT.relative_to(ROOT)} is stale; run this script without --check")
            return 1
        print(f"\n{OUT.relative_to(ROOT)} is current")
        return 0

    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(text, encoding="utf-8", newline="\n")
    report_coverage(rows)
    print(f"\nwrote {OUT.relative_to(ROOT)} ({len(text):,} bytes)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
