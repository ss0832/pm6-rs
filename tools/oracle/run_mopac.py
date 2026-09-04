# SPDX-License-Identifier: GPL-3.0-or-later
"""Run MOPAC v23.2.5 on a geometry and parse the .aux/.out results.

Oracle harness for pm6-rs validation. The MOPAC binary is not committed; fetch
it with ``tools/oracle/fetch_mopac.py`` or unpack the official release
yourself. :func:`find_mopac` searches, in order:

1. ``$PM6_RS_MOPAC`` (full path to the executable),
2. ``tools/oracle/mopac/bin/`` (flattened layout written by fetch_mopac.py),
3. ``tools/oracle/mopac/mopac-23.2.5-win/bin/`` (raw-unzip layout),
4. ``mopac`` on ``PATH`` (a system-wide install).

Usage:
    python run_mopac.py <xyz-file> [--method PM6|PM6-D3|PM6-D3H4|PM6-D3H4X]
        [--charge Q] [--mult M] [--mode 1scf|gradient|force] [--keep]

Prints a JSON dict with heat_of_formation_kcal, energies, charges, dipole,
gradients (kcal/mol/Å) and frequencies (cm-1) when available.
"""

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
_EXE = ".exe" if os.name == "nt" else ""


def find_mopac(name="mopac"):
    """Locate a MOPAC executable, or raise with the ways to provide one.

    ``name`` selects which binary of the distribution to find: ``mopac`` for the
    main program, ``mopac-bz`` for the band-structure tool, or ``mopac-makpol``
    for the supercell builder (both used by the periodic oracle).
    """
    env = os.environ.get("PM6_RS_MOPAC")
    if env and name == "mopac":
        if os.path.isfile(env):
            return env
        raise FileNotFoundError(f"PM6_RS_MOPAC is set but not a file: {env}")
    roots = [
        os.path.join(HERE, "mopac", "bin"),
        os.path.join(HERE, "mopac", "mopac-23.2.5-win", "bin"),
    ]
    if env:
        # Sibling binaries live next to the main executable.
        roots.insert(0, os.path.dirname(env))
    for root in roots:
        cand = os.path.join(root, name + _EXE)
        if os.path.isfile(cand):
            return cand
    on_path = shutil.which(name)
    if on_path:
        return on_path
    raise FileNotFoundError(
        f"MOPAC executable {name!r} not found. Run tools/oracle/fetch_mopac.py, "
        f"or set PM6_RS_MOPAC to the mopac executable. Searched: {roots}"
    )


def _mopac_exe():
    return find_mopac("mopac")


def read_xyz(path):
    # Explicit encoding: text-mode open() defaults to the *locale* codepage on Windows,
    # so a cp932 or cp1252 machine would decode a UTF-8 file wrongly. `utf-8-sig` also
    # eats the BOM that Windows editors add.
    with open(path, encoding="utf-8-sig") as fh:
        lines = fh.read().splitlines()
    nat = int(lines[0].split()[0])
    atoms = []
    for line in lines[2 : 2 + nat]:
        parts = line.split()
        atoms.append((parts[0], float(parts[1]), float(parts[2]), float(parts[3])))
    return atoms


def write_mop(path, atoms, method="PM6", charge=0, mult=1, mode="1scf", extra_keywords=()):
    keywords = [method, "PRECISE", f"CHARGE={charge}", "AUX(PRECISION=9)"]
    if mode == "1scf":
        keywords.append("1SCF")
    elif mode == "gradient":
        keywords += ["1SCF", "GRADIENTS"]
    elif mode == "force":
        keywords += ["FORCE", "LET"]
    elif mode != "optimize":
        raise ValueError("mode must be 1scf, gradient, force, or optimize")
    if mult > 1:
        keywords.append({2: "DOUBLET", 3: "TRIPLET", 4: "QUARTET", 5: "QUINTET"}.get(mult, f"MS={(mult-1)/2}"))
        keywords.append("UHF")
    keywords.extend(extra_keywords)
    with open(path, "w", encoding="utf-8", newline="") as fh:
        fh.write(" ".join(keywords) + "\n")
        fh.write("pm6-rs oracle reference\n\n")
        for sym, x, y, z in atoms:
            fh.write(f"{sym:3s} {x:15.8f} 1 {y:15.8f} 1 {z:15.8f} 1\n")


AUX_VEC = re.compile(r"([A-Z_.0-9]+):([A-Z0-9/().-]*)\[(\d+)\]=\s*(.*)", re.S)


def parse_aux(path):
    """Parse MOPAC .aux into {key: float|list-of-floats}."""
    # MOPAC writes ASCII here, but decoding it with whatever codepage the machine
    # happens to have rather than a stated one is how that stops being true silently.
    with open(path, encoding="utf-8", errors="replace") as fh:
        text = fh.read()
    out = {}
    # Scalar entries: KEY:UNITS=value  or KEY=value
    for m in re.finditer(r"^ ([A-Z_.0-9]+)(?::([A-Z0-9/().^-]*))?=(.+)$", text, re.M):
        key, _units, val = m.group(1), m.group(2), m.group(3).strip()
        try:
            out[key] = float(val.replace("D", "E"))
        except ValueError:
            out[key] = val
    # Vector entries: KEY:UNITS[n]= v1 v2 ... (block until next KEY)
    for m in re.finditer(
        r"^ ([A-Z_.0-9]+)(?::([A-Z0-9/().^-]*))?\[(\d+)\]=\s*\n?((?:[^\n=]*\n)*?)(?=^ [A-Z#])",
        text,
        re.M,
    ):
        key, _units, _n, block = m.groups()
        vals = []
        ok = True
        for tok in block.split():
            try:
                vals.append(float(tok.replace("D", "E")))
            except ValueError:
                ok = False
                break
        if ok and vals:
            out[key] = vals
    return out


def run(
    xyz,
    method="PM6",
    charge=0,
    mult=1,
    mode="1scf",
    keep=False,
    workdir=None,
    extra_keywords=(),
    displacements=(),
):
    atoms = read_xyz(xyz)
    for atom_index, axis, delta in displacements:
        if not 0 <= atom_index < len(atoms):
            raise ValueError(f"atom index {atom_index + 1} is outside the XYZ geometry")
        if axis not in (0, 1, 2):
            raise ValueError(f"axis {axis} is invalid")
        sym, x, y, z = atoms[atom_index]
        coord = [x, y, z]
        coord[axis] += delta
        atoms[atom_index] = (sym, *coord)
    tmp = workdir or tempfile.mkdtemp(prefix="pm6rs_oracle_")
    os.makedirs(tmp, exist_ok=True)
    name = os.path.splitext(os.path.basename(xyz))[0]
    mop = os.path.join(tmp, name + ".mop")
    write_mop(mop, atoms, method, charge, mult, mode, extra_keywords)
    subprocess.run([_mopac_exe(), mop], check=True, capture_output=True, cwd=tmp)
    aux = parse_aux(os.path.join(tmp, name + ".aux"))
    result = {
        "method": method,
        "mode": mode,
        "heat_of_formation_kcal": aux.get("HEAT_OF_FORMATION"),
        "energy_electronic_ev": aux.get("ENERGY_ELECTRONIC"),
        "energy_nuclear_ev": aux.get("ENERGY_NUCLEAR"),
        "total_energy_ev": aux.get("TOTAL_ENERGY"),
        "dipole_debye": aux.get("DIP_VEC"),
        "charges": aux.get("ATOM_CHARGES"),
        "gradients_kcal_mol_ang": aux.get("GRADIENTS"),
        "frequencies_cm": aux.get("VIB._FREQ"),
        "spin_sz": aux.get("SPIN_COMPONENT"),
        "aux_keys": sorted(aux.keys()),
    }
    if not keep and workdir is None:
        shutil.rmtree(tmp, ignore_errors=True)
    else:
        result["workdir"] = tmp
    return result


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("xyz")
    ap.add_argument("--method", default="PM6")
    ap.add_argument("--charge", type=int, default=0)
    ap.add_argument("--mult", type=int, default=1)
    ap.add_argument("--mode", default="1scf", choices=["1scf", "gradient", "force", "optimize"])
    ap.add_argument("--keyword", action="append", default=[], help="additional MOPAC keyword (repeatable)")
    ap.add_argument(
        "--displace",
        action="append",
        nargs=3,
        metavar=("ATOM", "AXIS", "DELTA_ANG"),
        default=[],
        help="displace one XYZ atom before the run (atom is 1-based; axis is x/y/z)",
    )
    ap.add_argument("--keep", action="store_true")
    args = ap.parse_args()
    axis = {"x": 0, "y": 1, "z": 2}
    displacements = []
    for atom, direction, delta in args.displace:
        direction = direction.lower()
        if direction not in axis:
            ap.error(f"invalid displacement axis {direction!r}; use x, y, or z")
        if int(atom) < 1:
            ap.error("displacement atom indices are 1-based")
        displacements.append((int(atom) - 1, axis[direction], float(delta)))
    result = run(
        args.xyz,
        args.method,
        args.charge,
        args.mult,
        args.mode,
        args.keep,
        extra_keywords=args.keyword,
        displacements=displacements,
    )
    json.dump(result, sys.stdout, indent=1)


if __name__ == "__main__":
    main()
