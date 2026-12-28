# SPDX-License-Identifier: GPL-3.0-or-later
"""Command line for pm6-rs, installed as ``pm6-rs`` by pip.

The Rust crate builds its own binary, but that binary is not what a wheel ships
— a wheel ships the extension module. So this exists to give ``pip install
pm6-rs-python`` a working command on every platform the wheels target, calling
the same native functions the Python API does.

Coordinates in XYZ input and output are Ångström. Energies are eV, gradients
eV/Å (ASE's convention, since anything reading this output is far more likely to
be an ASE workflow than a Bohr-native one), and stress eV/Å³ in Voigt order.

Run ``pm6-rs --help`` for the full option list.
"""

from __future__ import annotations

import argparse
import math
import os
import re
import sys
from typing import Sequence

from . import native

_SYMBOLS = (
    "X H He Li Be B C N O F Ne Na Mg Al Si P S Cl Ar K Ca Sc Ti V Cr Mn Fe Co Ni "
    "Cu Zn Ga Ge As Se Br Kr Rb Sr Y Zr Nb Mo Tc Ru Rh Pd Ag Cd In Sn Sb Te I Xe "
    "Cs Ba La Ce Pr Nd Pm Sm Eu Gd Tb Dy Ho Er Tm Yb Lu Hf Ta W Re Os Ir Pt Au Hg "
    "Tl Pb Bi Po At Rn"
).split()
_Z = {s.lower(): i for i, s in enumerate(_SYMBOLS)}


def _parse_numbers(text: str) -> list[float]:
    out = []
    for token in text.replace(",", " ").split():
        out.append(float(token))
    return out


def _parse_points(text: str) -> list[list[float]]:
    points = []
    for chunk in text.split(";"):
        v = _parse_numbers(chunk)
        if not v:
            continue
        if len(v) != 3:
            raise ValueError(f"each point needs three fractional components, got {len(v)}")
        points.append(v)
    return points


def _parse_supercell(text: str) -> tuple:
    v = _parse_numbers(text)
    if len(v) != 3 or any(x < 1 or x != int(x) for x in v):
        raise ValueError(f"--supercell takes three positive integers, got {text!r}")
    return tuple(int(x) for x in v)


def _parse_cell(text: str) -> list[list[float]]:
    v = _parse_numbers(text)
    if len(v) == 3:
        return [[v[0], 0.0, 0.0], [0.0, v[1], 0.0], [0.0, 0.0, v[2]]]
    if len(v) == 9:
        return [v[0:3], v[3:6], v[6:9]]
    raise ValueError(
        f"--cell takes three edge lengths or nine lattice components, got {len(v)}"
    )


_TRUE = {"t", "true", "1", "y", "yes", "on"}
_FALSE = {"f", "false", "0", "n", "no", "off"}


def _print_sanity(result, requested: bool) -> None:
    """The physical-validity report, which is computed on every call and was never shown.

    Printed on request, and also whenever it has something to say -- a suspicion the caller
    did not ask about is still worth one line, because the alternative is a plausible number
    with nothing beside it.
    """
    findings = result.get("sanity")
    if not findings:
        if requested:
            print("Sanity:                no findings")
        return
    print(f"# sanity: {len(findings)} finding(s)")
    for f in findings:
        print(f"  {f['check']} ({f['severity']}): {f['detail']}")


def _fmt(value, unit: str = "eV") -> str:
    """A number, or the word for its absence. Several reported quantities are genuinely
    optional -- a filled minimal basis has no LUMO -- and formatting None as a float is a
    TypeError rather than a missing value."""
    return "none" if value is None else f"{value:.8f} {unit}"


def _parse_bool(text: str, what: str) -> bool:
    v = text.strip().lower()
    if v in _TRUE:
        return True
    if v in _FALSE:
        return False
    raise SystemExit(f"{what} takes true/false (or t/f, 1/0, yes/no), got {text!r}")


def parse_pbc(text: str) -> tuple:
    """Which axes are periodic, from any of the spellings people actually type.

    ``TFF``, ``T F F``, ``T,F,F``, ``110``; or by axis name, ``z`` / ``xy`` / ``xyz``;
    or ``none`` for an isolated system. The flag form is compact and easy to miscount,
    and the axis-name form says what it means -- ``--pbc z`` for a polymer.
    """
    v = text.strip().lower()
    if v in ("none", "-", "f", "false"):
        return (False, False, False)
    if v and set(v) <= set("xyz") and len(set(v)) == len(v):
        return tuple(axis in v for axis in "xyz")
    tokens = [t for t in v.replace(",", " ").split() if t]
    if len(tokens) == 1 and len(tokens[0]) == 3:
        tokens = list(tokens[0])
    if len(tokens) != 3:
        raise SystemExit(
            "--pbc takes three flags (TFF, 'T F F', T,F,F) or axis names (z, xy, xyz), "
            f"got {text!r}"
        )
    return tuple(_parse_bool(t, "--pbc") for t in tokens)


def parse_kpts(text: str, pbc) -> list:
    """A Monkhorst-Pack mesh: ``4,4,4``, or a single ``4`` meaning ``4`` per periodic axis.

    A non-periodic axis is forced to one point whatever is asked for -- a direction with no
    lattice vector has no Brillouin zone to sample, so any other number there is a
    misunderstanding rather than a finer calculation.
    """
    v = _parse_numbers(text)
    if any(x != int(x) for x in v):
        raise SystemExit(f"--kpts takes whole numbers, got {text!r}")
    v = [int(x) for x in v]
    if len(v) == 1:
        v = [v[0], v[0], v[0]]
    if len(v) != 3:
        raise SystemExit(f"--kpts takes one or three integers, got {text!r}")
    if any(n < 1 for n in v):
        raise SystemExit(f"--kpts must be positive, got {text!r}")
    return [n if periodic else 1 for n, periodic in zip(v, pbc)]


def _comment_value(comment: str, key: str, path: str):
    """``key="value"`` or ``key=value`` in an extended-XYZ comment, or None without the key."""
    found = re.search(
        rf'(?:^|\s){key}\s*=\s*(?:"([^"]*)"|([^\s"]+)(?=\s|$))', comment, re.IGNORECASE
    )
    if found:
        return found[1] if found[1] is not None else found[2]
    if re.search(rf"(?:^|\s){key}\s*=", comment, re.IGNORECASE):
        raise ValueError(f"{path}: cannot read {key}= in the comment line {comment!r}")
    return None


def _columns(properties, path: str):
    """Where the element and the coordinates are in an atom line: column 0 and columns 1 to 3
    unless a ``Properties=species:S:1:pos:R:3`` says otherwise."""
    if properties is None:
        return 0, 1
    fields = properties.split(":")
    starts, column = {}, 0
    try:
        for i in range(0, len(fields), 3):
            name, _, width = fields[i : i + 3]
            starts[name.lower()] = column
            column += int(width)
        element = starts["species"] if "species" in starts else starts["z"]
        return element, starts["pos"]
    except (KeyError, ValueError):
        raise ValueError(f"{path}: cannot read Properties={properties}") from None


def _output_path(xyz: str, suffix: str) -> str:
    """The input's name with its extension, if it has one, replaced."""
    return os.path.splitext(xyz)[0] + suffix


def read_xyz(path: str):
    """Read an XYZ file, picking up an extended-XYZ ``Lattice="..."`` if present.

    Extended XYZ carries the cell in the file, which is how ASE and most
    trajectory tools write it, so a periodic run should not need the cell
    repeated on the command line.
    """
    # "utf-8-sig" rather than "utf-8": Windows editors and PowerShell write a
    # UTF-8 BOM by default, and it lands on the atom count, where it turns a
    # perfectly good file into "invalid literal for int()".
    with open(path, "r", encoding="utf-8-sig") as fh:
        lines = fh.read().splitlines()
    try:
        count = int(lines[0].split()[0])
    except (IndexError, ValueError):
        raise ValueError(f"{path}: not an XYZ file (no atom count on the first line)") from None
    if count < 1 or len(lines) < 2 + count:
        raise ValueError(
            f"{path}: the first line announces {count} atoms and {max(0, len(lines) - 2)} "
            "lines follow the comment"
        )
    comment = lines[1]

    cell = pbc = None
    lattice = _comment_value(comment, "Lattice", path)
    if lattice is not None:
        cell = _parse_cell(lattice)
    flags = _comment_value(comment, "pbc", path)
    if flags is not None:
        pbc = parse_pbc(flags)
    species, xyz = _columns(_comment_value(comment, "Properties", path), path)

    numbers, positions = [], []
    for line in lines[2 : 2 + count]:
        parts = line.split()
        if len(parts) < max(species + 1, xyz + 3):
            raise ValueError(f"{path}: malformed atom line {line!r}")
        token = parts[species]
        z = _Z.get(token.lower())
        if z is None:
            if not token.isdigit():
                raise ValueError(f"{path}: unknown element {token!r} in the line {line!r}")
            z = int(token)
        numbers.append(z)
        positions.append([float(v) for v in parts[xyz : xyz + 3]])
    return numbers, positions, cell, pbc


def write_xyz(path: str, numbers: Sequence[int], positions, cell=None, pbc=None) -> None:
    """Write an XYZ file, extended with the lattice when there is one.

    A relaxed cell that came back without its lattice would be unreadable by the very
    command that produced it, so a periodic result is written as extended XYZ -- the same
    ``Lattice=`` / ``pbc=`` comment :func:`read_xyz` parses.
    """
    comment = "pm6-rs optimized geometry; coordinates in Angstrom"
    if cell is not None:
        flat = " ".join(f"{v:.10f}" for row in cell for v in row)
        flags = " ".join("T" if p else "F" for p in (pbc or (True, True, True)))
        comment = (
            f'Lattice="{flat}" Properties=species:S:1:pos:R:3 pbc="{flags}" ; {comment}'
        )
    lines = [str(len(numbers)), comment]
    for z, p in zip(numbers, positions):
        symbol = _SYMBOLS[z] if 0 < z < len(_SYMBOLS) else "X"
        lines.append(f"{symbol:2} {p[0]:+.10f} {p[1]:+.10f} {p[2]:+.10f}")
    with open(path, "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines) + "\n")


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="pm6-rs",
        description="PM6 semiempirical calculations on an XYZ geometry (Angstrom).",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "Periodic runs read the cell from --cell or from an extended-XYZ\n"
            'Lattice=\"...\" comment. Note that omitting --kpts does NOT mean Gamma:\n'
            "a mesh is chosen from the cell, because at one k-point the real-space\n"
            "density matrix cannot decay and a small cell would be wrong by eV."
        ),
    )
    p.add_argument(
        "command",
        choices=[
            "energy",
            "gradient",
            "forces",
            "charges",
            "optimize",
            "saddle",
            "frequencies",
            "hessian",
            "orbitals",
            "molden",
            "ir",
            "stress",
            "phonons",
            "phonons-dfpt",
            "bands",
            # Native functions that had no command at all before 0.2.6, so `pip install
            # pm6-rs-python` shipped them and gave no way to reach them from a shell.
            "response",
            "dipole-derivatives",
            "orbital-response",
        ],
    )
    p.add_argument("xyz", help="input geometry (XYZ or extended XYZ)")
    p.add_argument("--charge", type=float, default=0.0,
                   help="net charge; per cell for a periodic system")
    p.add_argument("--multiplicity", type=int, default=1, help="2S+1 (default 1)")
    p.add_argument("--reference", default="auto", choices=["auto", "rhf", "uhf"])
    p.add_argument("--method", default="pm6",
                   help="pm6 | pm6-d3 | pm6-d3h4 | pm6-d3h4x")
    p.add_argument(
        "--field",
        metavar="FX,FY,FZ",
        help=(
            "uniform external electric field in V/Angstrom, e.g. 0.01,0,0. "
            "Molecular only. NOTE: MOPAC's FIELD= keyword is the NEGATIVE of this "
            "vector, so negate a triple copied from a MOPAC input."
        ),
    )

    g = p.add_argument_group("periodic")
    g.add_argument("--cell", help='"a b c" edges, or nine lattice components (Angstrom)')
    g.add_argument(
        "--pbc",
        help="which axes are periodic. Accepts flags (TFF, 'T F T', T,F,T) or axis names "
             "(z, xy, xyz); 'none' for an isolated system",
    )
    # Per-axis flags, because "--pbc TFF" is compact and easy to miscount, and because a
    # script that sets one axis should not have to restate the other two.
    for axis in "xyz":
        g.add_argument(
            f"--pbc-{axis}",
            metavar="BOOL",
            help=f"whether the {axis} axis is periodic (true/false/t/f/1/0/yes/no); "
                 f"overrides --pbc for this axis",
        )
    g.add_argument(
        "--kpts",
        help="Monkhorst-Pack mesh: 4,4,4 for a full mesh, or a single integer N for N,N,N "
             "on every periodic axis. Omitting it picks a mesh from the cell, which is not "
             "the same as Gamma",
    )
    g.add_argument("--smearing", choices=["none", "fermi-dirac", "gaussian"])
    g.add_argument("--smearing-width", type=float, metavar="EV",
                   help="default 0.01")
    g.add_argument("--charged-cell", default="background",
                   choices=["background", "makov-payne", "none"])
    # The documented escape hatch from the Gamma-only refusal. It existed in the Python API
    # and in the ASE calculator, and in neither command line -- so a user who hit the refusal
    # from a shell had no way to override it.
    g.add_argument(
        "--allow-undersampled-cell",
        action="store_true",
        help="proceed even when the k-mesh is Gamma-only on a cell whose nearest image lies "
             "inside the integral cutoff (the answer is then a different one, not a worse one)",
    )
    p.add_argument(
        "--all-modes",
        action="store_true",
        help="`frequencies` prints all 3N modes, including the translations and rotations "
             "at exactly zero, rather than the vibrations alone",
    )
    p.add_argument(
        "--molden-out",
        metavar="FILE",
        help="where `molden` writes (default: <input>.molden)",
    )
    p.add_argument(
        "--molden-vibrations",
        action="store_true",
        help="include normal modes in the molden file (costs an analytic Hessian)",
    )
    p.add_argument(
        "--molden-basis",
        choices=["gto", "sto"],
        default="gto",
        help="gto (default) writes an STO-nG expansion of PM6's Slater functions, which is "
             "what Jmol/Avogadro/VMD read and the only form that can carry a d shell; sto "
             "writes the exact Slater primitives, which Molden reads and which cannot "
             "represent d",
    )
    p.add_argument(
        "--molden-primitives",
        type=int,
        default=6,
        metavar="N",
        help="STO-NG order for --molden-basis gto (default 6)",
    )
    p.add_argument(
        "--molden-raw-coefficients",
        action="store_true",
        help="write NDDO's own coefficients rather than S^-1/2 C; they will not match the "
             "basis the file declares",
    )
    p.add_argument(
        "--coefficients",
        action="store_true",
        help="`orbitals` also prints the MO coefficient matrix, labelled by basis function",
    )
    p.add_argument(
        "--window",
        type=int,
        metavar="N",
        help="`orbitals` prints only the N orbitals either side of the HOMO-LUMO gap",
    )
    g.add_argument("--supercell", default="2,2,2", help="phonon supercell, e.g. 2,2,2")
    g.add_argument(
        "--qpoints",
        help='fractional q points, for `phonons` and `phonons-dfpt`: "0,0,0; 0.5,0,0". '
             "Semicolons separate points, commas or spaces separate components. "
             "`phonons-dfpt` requires every component of q*kpts to be an integer",
    )
    g.add_argument("--path", help='fractional k points for bands: "x y z; ..."')
    g.add_argument(
        "--relax",
        choices=["ions", "cell", "all"],
        default="ions",
        help="`optimize` on a periodic cell: relax the ions (default), the lattice, or both",
    )
    g.add_argument(
        "--cell-mask",
        metavar="XX,YY,ZZ,YZ,XZ,XY",
        help="which Voigt strain components may move, e.g. 0,0,1,0,0,0 for the c axis alone. "
             "A non-periodic axis is held regardless",
    )

    g.add_argument(
        "--properties",
        help="what `response` computes: any of born, polarizability, dielectric "
             "(comma separated; default born,dielectric). Each costs its own set of "
             "coupled-perturbed solves",
    )
    g.add_argument(
        "--long-range",
        choices=["auto", "require", "off"],
        default="auto",
        help="the long-range monopole term of D(q) in `phonons-dfpt`. auto includes it wherever "
             "it can be computed, require fails where it cannot, and off leaves it out, which is "
             "how its size gets measured rather than argued. At q = 0 it has no direction and "
             "so no LO-TO splitting",
    )

    s = p.add_argument_group(
        "SCF controls",
        "The scf={...} dict every native function accepts, which no command line reached "
        "before 0.2.6.",
    )
    s.add_argument("--max-scf", type=int, metavar="N", help="iteration cap")
    s.add_argument("--e-tol", type=float, metavar="EV", help="energy convergence tolerance")
    s.add_argument("--p-tol", type=float, help="density convergence tolerance")
    s.add_argument(
        "--no-stability-check",
        action="store_true",
        help="accept the first self-consistent solution found, minimum or saddle, instead of "
             "looking for a lower one. Molecular only; quicker",
    )
    s.add_argument(
        "--mm-correction",
        action="store_true",
        help="add MOPAC's molecular-mechanics correction to the rotation about CO-NH bonds. "
             "Without it the results are those of MOPAC with the keyword NOMM",
    )
    s.add_argument("--no-diis", action="store_true", help="turn off DIIS acceleration")
    s.add_argument(
        "--level-shift",
        type=float,
        metavar="EV",
        help="Saunders-Hillier level shift; raises the virtual space to help a difficult SCF "
             "settle. Does not move the reported orbital energies",
    )
    s.add_argument(
        "--damping",
        type=float,
        metavar="LAMBDA",
        help="density damping in [0, 1): shorter steps. The periodic paths use it as the "
             "mixer's linear weight",
    )
    s.add_argument(
        "--h4-smoothing",
        choices=["mopac", "c2"],
        help="mopac (default) is bit-exact with MOPAC and has a jump discontinuity at the "
             "covalent gate; c2 tapers it, giving a differentiable surface for optimization, "
             "MD, Hessians and phonons",
    )
    s.add_argument(
        "--projected",
        action="store_true",
        help="`hessian` returns the form with translations and rotations projected out. The "
             "default is the raw Cartesian second-derivative matrix, which is what an "
             "external optimizer expects",
    )
    s.add_argument(
        "--strict",
        action="store_true",
        help="escalate the physical-validity 'suspicions' from a report to an error",
    )
    s.add_argument(
        "--sanity",
        action="store_true",
        help="print the physical-validity report, which is computed on every call and was "
             "never shown",
    )

    d = p.add_argument_group(
        "divide and conquer",
        "Linear-scaling subsystem SCF. Worth it above roughly 400 atoms for a chain and a few "
        "thousand for a bulk solid; below that the dense path is both faster and exact.",
    )
    # An explicit pair rather than one flag: `--dc-core-size` and `--dc-buffer` used to imply
    # `--dc`, so there was no way to write a script that passes tuning parameters and leaves
    # the choice of engine to a separate switch.
    d.add_argument(
        "--dc",
        dest="dc",
        action="store_true",
        default=None,
        help="use divide-and-conquer",
    )
    d.add_argument(
        "--no-dc",
        dest="dc",
        action="store_false",
        help="use the dense path (the default), even if --dc-core-size or --dc-buffer are set",
    )
    d.add_argument("--dc-core-size", type=int, help="atoms per subsystem core")
    d.add_argument("--dc-buffer", type=float, metavar="BOHR", help="buffer radius")

    p.add_argument("--version", action="version",
                   version=f"pm6-rs {_version()}")
    return p


def _version() -> str:
    try:
        from importlib.metadata import version

        return version("pm6-rs-python")
    except Exception:  # pragma: no cover - metadata missing in a source checkout
        return "unknown"


# Options whose value may start with a minus sign, which argparse takes for another option
# unless the whole value is one number.
_SIGNED = {"--field", "--cell", "--qpoints", "--path"}


def _join_signed(argv: Sequence[str]) -> list:
    """``--field -0.1,0,0`` as ``--field=-0.1,0,0``."""
    out: list = []
    for token in argv:
        if out and out[-1] in _SIGNED and re.match(r"-[\d.]", token):
            out[-1] += "=" + token
        else:
            out.append(token)
    return out


# Options that only some commands read.
_ONLY_FOR = {
    "all-modes": ("frequencies",),
    "projected": ("hessian",),
    "window": ("orbitals",),
    "coefficients": ("orbitals",),
    "molden-out": ("molden",),
    "molden-vibrations": ("molden",),
    "molden-basis": ("molden",),
    "molden-primitives": ("molden",),
    "molden-raw-coefficients": ("molden",),
    "relax": ("optimize",),
    "cell-mask": ("optimize",),
    "supercell": ("phonons",),
    "qpoints": ("phonons", "phonons-dfpt"),
    "long-range": ("phonons-dfpt",),
    "properties": ("response",),
    "path": ("bands",),
}


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(_join_signed(sys.argv[1:] if argv is None else argv))
    numbers, positions, file_cell, file_pbc = read_xyz(args.xyz)

    if not args.method.strip():
        raise SystemExit("--method is empty")
    cell = _parse_cell(args.cell) if args.cell is not None else file_cell
    if args.pbc is not None:
        pbc = parse_pbc(args.pbc)
    elif file_pbc is not None:
        pbc = file_pbc
    else:
        pbc = (True, True, True)
    # Per-axis overrides, applied on top of whatever set the baseline.
    per_axis = [args.pbc_x, args.pbc_y, args.pbc_z]
    if any(v is not None for v in per_axis):
        pbc = tuple(
            _parse_bool(v, f"--pbc-{axis}") if v is not None else base
            for axis, v, base in zip("xyz", per_axis, pbc)
        )
        if cell is None:
            raise SystemExit(
                "--pbc-x/--pbc-y/--pbc-z say which axes of a lattice are periodic, and there "
                'is no lattice: pass --cell, or use an extended-XYZ Lattice="..." comment'
            )
    if args.pbc is not None and cell is None:
        raise SystemExit(
            "--pbc says which axes of a lattice are periodic, and there is no lattice: pass "
            '--cell, or use an extended-XYZ Lattice="..." comment'
        )

    if args.window is not None and args.window < 0:
        raise SystemExit("--window takes a number of orbitals")
    if cell is None and (args.relax != "ions" or args.cell_mask):
        raise SystemExit(
            "--relax and --cell-mask are for a crystal, and there is no lattice: pass --cell, or "
            'use an extended-XYZ Lattice="..." comment'
        )
    if cell is None and (args.kpts or args.smearing):
        raise SystemExit(
            "--kpts and --smearing are for a crystal, and there is no lattice: pass --cell, or "
            'use an extended-XYZ Lattice="..." comment'
        )
    if not any(pbc):
        # A lattice with no periodic axis is a box drawn round a molecule.
        cell = None

    if args.command in ("stress", "phonons", "phonons-dfpt", "bands", "response") and cell is None:
        raise SystemExit(
            f"`{args.command}` needs a periodic cell: pass --cell, or use an "
            'extended-XYZ file with a Lattice="..." comment line'
        )

    # An option the command cannot honour is an error, not something to leave out.
    points = ("energy", "charges", "gradient", "forces", "stress")
    defaults = build_parser().parse_args([args.command, args.xyz])
    for option, commands in _ONLY_FOR.items():
        name = option.replace("-", "_")
        if args.command not in commands and getattr(args, name) != getattr(defaults, name):
            raise SystemExit(f"--{option} is for {' and '.join(commands)}, not `{args.command}`")
    if args.cell_mask is not None and args.relax == "ions":
        raise SystemExit("--cell-mask needs --relax cell or --relax all")
    if args.smearing_width is not None and not args.smearing:
        raise SystemExit("--smearing-width needs --smearing")
    if args.dc is None and not (args.dc_core_size is None and args.dc_buffer is None):
        raise SystemExit("--dc-core-size and --dc-buffer tune --dc, which is not given")
    if args.dc and args.command not in points and (args.command != "optimize" or cell is not None):
        raise SystemExit(
            f"`{args.command}`{' on a periodic cell' if cell is not None else ''} has no "
            "divide-and-conquer form; drop --dc"
        )
    if args.projected and cell is not None:
        raise SystemExit("--projected is for molecules: the rotations of a cell are not free")
    if (args.strict or args.sanity) and args.command not in points:
        raise SystemExit(
            f"`{args.command}` makes no physical-validity report; --strict and --sanity work "
            f"with {', '.join(points)}"
        )

    # `--dc` decides; the tuning flags only tune. They used to imply `--dc`, which meant a
    # script could not set them and leave the engine choice to a switch.
    dc = None
    if args.dc:
        dc = {}
        if args.dc_core_size is not None:
            dc["core_size"] = args.dc_core_size
        if args.dc_buffer is not None:
            dc["buffer_radius"] = args.dc_buffer

    field = None
    if args.field is not None:
        field = [float(v) for v in _parse_numbers(args.field)]
        if len(field) != 3:
            raise SystemExit("--field takes three components, e.g. --field 0.01,0,0")
        if cell is not None:
            raise SystemExit(
                "an external electric field is molecular-only: a uniform potential is not "
                "lattice-periodic, so it has no meaning for a periodic cell"
            )
    # The scf={...} dict, assembled from only the flags actually given so an unset one keeps
    # the library default rather than restating it here (where it would drift).
    scf = {}
    for flag, key in (
        ("max_scf", "max_scf"),
        ("e_tol", "e_tol"),
        ("p_tol", "p_tol"),
        ("level_shift", "level_shift_ev"),
        ("damping", "damping"),
        ("h4_smoothing", "h4_smoothing"),
    ):
        value = getattr(args, flag, None)
        if value is not None:
            scf[key] = value
    if args.no_diis:
        scf["use_diis"] = False
    if args.no_stability_check:
        scf["check_stability"] = False
    if args.mm_correction:
        scf["mm_correction"] = True

    common = dict(
        charge=args.charge,
        multiplicity=args.multiplicity,
        reference=args.reference,
        method=args.method,
    )
    common["scf"] = scf or None
    # Separate from `common` because the periodic entry points take no field at all.
    molecular = dict(common)
    if field is not None:
        molecular["electric_field"] = field
    periodic = dict(
        cell=cell,
        pbc=pbc,
        kpts=None if args.kpts is None else parse_kpts(args.kpts, pbc),
        smearing=args.smearing,
        smearing_width_ev=0.01 if args.smearing_width is None else args.smearing_width,
        charged_cell=args.charged_cell,
        allow_undersampled_cell=args.allow_undersampled_cell,
    )
    # Everything a periodic native call takes besides the geometry and the cell.
    crystal = {**common, **{k: v for k, v in periodic.items() if k != "cell"}}

    if args.command in ("energy", "charges"):
        r = native.calculate(
            numbers, positions, forces=False, dc=dc, strict=args.strict,
            **molecular, **periodic
        )
        print(f"Engine:                {r['engine']}")
        print(f"Total energy:          {r['energy_ev']:.12f} eV")
        for key, label in (
            ("energy_per_atom_ev", "Energy per atom"),
            ("band_gap_ev", "Band gap"),
            ("fermi_ev", "Fermi level"),
        ):
            if r.get(key) is not None:
                print(f"{label + ':':<22} {r[key]:.12f} eV")
        if r.get("heat_of_formation_kcal") is not None:
            print(f"Heat of formation:     {r['heat_of_formation_kcal']:.8f} kcal/mol")
        else:
            # Referenced to isolated atoms, so it has no per-cell meaning.
            print("Heat of formation:     not defined for a periodic cell")
        print(f"SCF iterations:        {r['iterations']}")
        if args.command == "charges" or cell is not None:
            print("# atom  element    net charge (e)")
            for i, (z, q) in enumerate(zip(numbers, r["charges"]), start=1):
                symbol = _SYMBOLS[z] if 0 < z < len(_SYMBOLS) else "X"
                print(f"{i:>5} {symbol:>4} {q:>20.10f}")
        # The Rust CLI's `charges` prints the dipole; this one used not to, despite the two
        # being documented as the same interface. It is None for a periodic cell, where the
        # dipole depends on the surface termination.
        if args.command == "charges" and r.get("dipole_debye") is not None:
            d = r["dipole_debye"]
            norm = sum(v * v for v in d) ** 0.5
            print(
                f"Dipole: {d[0]:.8f} {d[1]:.8f} {d[2]:.8f} D; |mu| = {norm:.8f} D"
            )
        _print_sanity(r, args.sanity)
        return 0

    if args.command in ("gradient", "forces", "stress"):
        r = native.calculate(
            numbers, positions, forces=True, dc=dc, strict=args.strict,
            **molecular, **periodic
        )
        print(f"Total energy:          {r['energy_ev']:.12f} eV")
        key = "forces_ev_per_angstrom" if args.command == "forces" else "gradient_ev_per_angstrom"
        label = "F" if args.command == "forces" else "dE/d"
        print(f"# atom      {label}x                 {label}y                 {label}z        (eV/A)")
        for i, v in enumerate(r[key], start=1):
            print(f"{i:>5} {v[0]:>18.10e} {v[1]:>18.10e} {v[2]:>18.10e}")
        if "stress_voigt_ev_per_angstrom3" in r:
            print("# stress, Voigt order xx yy zz yz xz xy (eV/A^3)")
            for name, v in zip(
                ["xx", "yy", "zz", "yz", "xz", "xy"], r["stress_voigt_ev_per_angstrom3"]
            ):
                print(f"{name:>5} {v:>18.10e}")
        _print_sanity(r, args.sanity)
        return 0

    if args.command in ("optimize", "saddle"):
        if cell is not None and args.command == "saddle":
            # A periodic saddle search would need a P-RFO over the same coordinates the
            # relaxation uses plus a periodic Hessian at every step. It does not exist, and
            # refusing beats returning a molecular answer to a periodic question.
            raise SystemExit(
                "a transition-state search is molecular only; there is no periodic P-RFO. "
                "`optimize` does relax a cell"
            )
        if cell is not None:
            mask = None
            if args.cell_mask is not None:
                v = _parse_numbers(args.cell_mask)
                if len(v) != 6:
                    raise SystemExit(
                        "--cell-mask takes six flags, in Voigt order xx,yy,zz,yz,xz,xy"
                    )
                mask = [bool(x) for x in v]
            r = native.relax_cell(
                numbers,
                positions,
                cell,
                relax=args.relax,
                cell_mask=mask,
                **crystal,
            )
            out = _output_path(args.xyz, ".pm6opt.xyz")
            write_xyz(out, numbers, r["positions_angstrom"], cell=r["cell_angstrom"], pbc=pbc)
            print(f"Relaxed:               {args.relax}")
            print(f"Converged:             {r['converged']} after {r['iterations']} steps")
            print(f"Final energy:          {r['energy_ev']:.12f} eV")
            print(f"Energy per atom:       {r['energy_per_atom_ev']:.12f} eV")
            print(f"Max force:             {r['max_force_ev_per_angstrom']:.8e} eV/A")
            print(f"Max stress:            {r['max_stress_ev_per_angstrom3']:.8e} eV/A^3"
                  f"{' (not relaxed)' if args.relax == 'ions' else ''}")
            print("# cell (Angstrom)")
            for row in r["cell_angstrom"]:
                print(f"  {row[0]:>16.10f} {row[1]:>16.10f} {row[2]:>16.10f}")
            if r["cutoff_shell_crossed"]:
                # Not cosmetic: the energy has a step in it where this happens, so a stalled
                # relaxation here has stalled on the step rather than at a minimum.
                print(
                    "NOTE: a shell of periodic images crossed the integral cutoff during this\n"
                    "      relaxation, so the energy surface it walked over has a step in it\n"
                    "      (0.517 eV on cubic SrTiO3, measured in 0.2.5). If the stress did not\n"
                    "      converge, that is the likely reason rather than the optimizer."
                )
            if r["kpts_needed"] is not None:
                print(
                    "NOTE: the cell has shrunk until the k-mesh is too coarse for it. Start again "
                    f"from the\n      optimized geometry with --kpts "
                    f"{','.join(str(k) for k in r['kpts_needed'])} or denser."
                )
            print(f"Optimized geometry:    {out}")
            return 0
        if args.command == "optimize":
            # `--dc` reaches the optimizer as of 0.2.6. It used to be accepted and ignored
            # here, so a caller who asked for divide-and-conquer got the dense relaxation.
            r = native.optimize(numbers, positions, dc=dc, **molecular)
            suffix = ".pm6opt.xyz"
        else:
            r = native.optimize_transition_state(numbers, positions, **molecular)
            suffix = ".pm6ts.xyz"
        out = _output_path(args.xyz, suffix)
        write_xyz(out, numbers, r["positions_angstrom"])
        if r.get("engine"):
            print(f"Engine:                {r['engine']}")
        print(f"Converged:             {r['converged']} after {r['iterations']} steps")
        print(f"Final energy:          {r['energy_ev']:.12f} eV")
        if r.get("heat_of_formation_kcal") is not None:
            print(f"Heat of formation:     {r['heat_of_formation_kcal']:.8f} kcal/mol")
        if r.get("max_gradient_ev_per_bohr") is not None:
            print(f"Max gradient:          {r['max_gradient_ev_per_bohr']:.8e} eV/Bohr")
        if "n_negative" in r:
            # Exactly one imaginary mode is what makes a stationary point a transition state.
            print(f"Imaginary modes:       {r['n_negative']} (1 = transition state)")
        print(f"Optimized geometry:    {out}")
        return 0

    if args.command == "frequencies":
        if cell is not None:
            raise SystemExit(
                "a periodic cell has phonon branches, not molecular frequencies; "
                "use `phonons`"
            )
        r = native.frequencies(numbers, positions, **molecular)
        # The genuine vibrations, not the 3N list. Six of those entries are the overall
        # translations and rotations, and printing them as `0.00000000` alongside the real
        # modes made the caller pick them out again. `--all-modes` keeps the old listing.
        freqs = r["frequencies_cm"] if args.all_modes else r["vibrational_frequencies_cm"]
        print(
            f"# {len(r['vibrational_frequencies_cm'])} vibrational modes; "
            f"{r['n_imaginary']} imaginary; "
            f"{r['n_zero_modes']} translations/rotations removed"
        )
        if r["is_transition_state"]:
            print("# exactly one imaginary mode: this is a first-order saddle point")
        print("# mode  frequency (cm^-1)")
        for i, f in enumerate(freqs, start=1):
            print(f"{i:>5} {f:>20.8f}")
        return 0

    if args.command == "hessian":
        if cell is not None:
            # The periodic Hessian at q = 0, through the same binding the ASE calculator
            # already uses. This used to refuse with "not exposed through this command yet";
            # `native.periodic_hessian` had been exported, stubbed and in use for a release.
            r = native.periodic_hessian(
                numbers,
                positions,
                cell,
                **crystal,
            )
            print("# Cartesian Hessian at q = 0 (Hartree/Bohr^2)")
        else:
            r = native.hessian(numbers, positions, projected=args.projected, **molecular)
            print(
                "# Cartesian Hessian with translations/rotations projected out "
                "(Hartree/Bohr^2)"
                if args.projected
                else "# Cartesian Hessian, raw (Hartree/Bohr^2)"
            )
        for row in r["hessian_hartree_per_bohr2"]:
            print(" ".join(f"{v:.10e}" for v in row))
        return 0

    if args.command == "orbitals":
        if cell is not None:
            raise SystemExit(
                "a periodic cell has bands, not molecular orbitals; use `bands`"
            )
        r = native.orbitals(numbers, positions, **molecular)
        # All three are Optional on the Rust side: a system whose minimal basis is completely
        # filled has no LUMO, and one with no electrons has no HOMO. Formatting None with
        # `:.8f` is a TypeError, which is how this used to fail.
        for label, key in (
            ("HOMO", "homo_ev"),
            ("LUMO", "lumo_ev"),
            ("HOMO-LUMO gap", "homo_lumo_gap_ev"),
        ):
            value = r.get(key)
            shown = "none" if value is None else f"{value:.8f} eV"
            print(f"{label + ':':<22} {shown}")
        print(f"Unrestricted:          {r['unrestricted']}")
        labels = r.get("ao_labels")
        for prefix, label in (("", "alpha"), ("beta_", "beta")):
            key = f"{prefix}mo_energies_ev"
            if key not in r:
                continue
            energies = r[key]
            occ = r[f"{prefix}n_occupied"]
            # --window N: the N orbitals either side of the gap, which is where the chemistry
            # is and what a caller reading a table of 400 numbers was looking for.
            lo, hi = 0, len(energies)
            if args.window:
                lo = max(0, occ - args.window)
                hi = min(len(energies), occ + args.window)
            if prefix:
                print(f"# {label} HOMO {_fmt(r.get('homo_beta_ev'))}  "
                      f"LUMO {_fmt(r.get('lumo_beta_ev'))}")
            print(f"# {label} orbital energies (eV); {occ} occupied of {len(energies)}"
                  + (f"; showing {lo + 1}..{hi}" if (lo, hi) != (0, len(energies)) else ""))
            for i in range(lo, hi):
                mark = "occ" if i < occ else "vir"
                frontier = " <- HOMO" if i == occ - 1 else (" <- LUMO" if i == occ else "")
                print(f"{i + 1:>5} {energies[i]:>20.8f}  {mark}{frontier}")
            if args.coefficients:
                c = r[f"{prefix}mo_coefficients"]
                print(f"# {label} MO coefficients, rows = basis functions, "
                      "columns = the orbitals above")
                width = 15
                head = "".join(f"{i + 1:>{width}}" for i in range(lo, hi))
                print(f"{'':>14}{head}")
                for mu, row in enumerate(c):
                    name = labels[mu] if labels else str(mu + 1)
                    body = "".join(f"{row[i]:>{width}.6f}" for i in range(lo, hi))
                    print(f"{name:>14}{body}")
        return 0

    if args.command == "molden":
        if cell is not None:
            raise SystemExit(
                "molden describes a molecular wavefunction; a periodic cell has no [MO] block"
            )
        text = native.molden(
            numbers,
            positions,
            vibrations=args.molden_vibrations,
            basis=args.molden_basis,
            primitives=args.molden_primitives,
            raw_coefficients=args.molden_raw_coefficients,
            **molecular,
        )
        out = args.molden_out or _output_path(args.xyz, ".molden")
        with open(out, "w", encoding="utf-8", newline="\n") as fh:
            fh.write(text)
        print(f"Wrote:                 {out}")
        print(f"Basis block:           {args.molden_basis.upper()}"
              + (f" (STO-{args.molden_primitives}G)" if args.molden_basis == "gto" else ""))
        print(f"Coefficients:          "
              + ("NDDO's own (do not match the listed basis)"
                 if args.molden_raw_coefficients else "S^-1/2 C, matching the listed basis"))
        print(f"Vibrations included:   {bool(args.molden_vibrations)}")
        return 0

    if args.command == "ir":
        if cell is not None:
            raise SystemExit(
                "an infrared spectrum needs molecular normal modes; use `phonons` for a cell"
            )
        r = native.ir_spectrum(numbers, positions, **molecular)
        print("# mode  frequency (cm^-1)   intensity (km/mol)")
        for i, (f, a) in enumerate(
            zip(r["vibrational_frequencies_cm"], r["vibrational_intensities_km_per_mol"]),
            start=1,
        ):
            print(f"{i:>5} {f:>18.6f} {a:>20.6f}")
        return 0

    if args.command == "phonons-dfpt":
        if not args.qpoints:
            raise SystemExit(
                "`phonons-dfpt` needs --qpoints: perturbation theory computes D(q) at the q "
                "you ask for, it does not build a mesh of its own"
            )
        r = native.phonons_dfpt(
            numbers,
            positions,
            cell,
            _parse_points(args.qpoints),
            long_range=args.long_range,
            **crystal,
        )
        print(f"Engine:                {r['engine']}")
        print(f"Long-range term:       {args.long_range}")
        print(f"Converged:             {r['converged']}  (residual {r['residual']:.2e})")
        for mode in r["modes"]:
            q = mode["q"]
            print(f"# q = [{q[0]:.4f}, {q[1]:.4f}, {q[2]:.4f}]  "
                  f"({mode['iterations']} iterations)")
            for i, f in enumerate(mode["frequencies_cm"], 1):
                print(f"  {i:3d}  {f:16.6f} cm^-1")
        return 0

    if args.command == "phonons":
        r = native.phonons(
            numbers,
            positions,
            cell,
            supercell=_parse_supercell(args.supercell),
            qpoints=_parse_points(args.qpoints) if args.qpoints else None,
            **crystal,
        )
        # `qmesh` is the q-mesh the thermodynamic sums run over, which is not --supercell.
        print(f"Thermodynamic q-mesh:  {r['qmesh']}")
        if r["decay_ratio"] is not None:
            print(f"Force-constant decay:  {r['decay_ratio']:.3e} at the supercell boundary")
        print(f"Acoustic residual:     {r['acoustic_residual_cm']:.6f} cm^-1 at Gamma")
        print(f"Zero-point energy:     {r['zero_point_energy_ev']:.8f} eV")
        print(
            f"Vibrational free E:    {r['vibrational_free_energy_ev']:.8f} eV "
            f"at {r['temperature_k']:.2f} K"
        )
        if r["n_imaginary_skipped"]:
            print(
                f"Imaginary modes:       {r['n_imaginary_skipped']} on the q-mesh, down to "
                f"{r['lowest_imaginary_cm']:.2f} cm^-1, are in neither energy: the structure is "
                "no minimum"
            )
        for q, freqs in zip(r["qpoints"], r["frequencies_cm"]):
            print(f"# q = {q}")
            for i, f in enumerate(freqs, start=1):
                print(f"{i:>5} {f:>20.6f} cm^-1")
        return 0

    if args.command == "dipole-derivatives":
        if cell is not None:
            raise SystemExit(
                "the atomic polar tensor is molecular; a periodic cell has Born effective "
                "charges instead, which `response` computes"
            )
        r = native.dipole_derivatives(numbers, positions, **molecular)
        print(f"Charge sum rule:       {r['charge_sum_rule_residual_e']:.3e} e")
        print("# dof   d(mu_x)/dR        d(mu_y)/dR        d(mu_z)/dR      (e)")
        for i, row in enumerate(r["dipole_derivatives_e"]):
            print(f"{i // 3 + 1:>4} {'xyz'[i % 3]}  "
                  f"{row[0]:>17.10e} {row[1]:>17.10e} {row[2]:>17.10e}")
        return 0

    if args.command == "orbital-response":
        if cell is not None:
            raise SystemExit("the orbital response is molecular only")
        r = native.orbital_response(numbers, positions, **molecular)
        print(f"Occupied / virtual:    {r['n_occupied']} / {r['n_virtual']}")
        print(f"Perturbations:         {len(r['u'])} nuclear coordinates")
        print("# U^b, one n_virtual x n_occupied block per coordinate")
        for b, u in enumerate(r["u"]):
            print(f"# coordinate {b // 3 + 1} {'xyz'[b % 3]}")
            for row in u:
                print("  " + " ".join(f"{v:.10e}" for v in row))
        return 0

    if args.command == "response":
        props = (
            [t.strip() for t in args.properties.replace(",", " ").split()]
            if args.properties
            else None
        )
        r = native.response_properties(
            numbers,
            positions,
            cell,
            properties=props,
            **crystal,
        )
        print(f"Engine:                {r.get('engine', 'response')}")
        if "born_charges" in r:
            print("# Born effective charges Z*[atom][alpha][beta] (e)")
            for a, z in enumerate(r["born_charges"], start=1):
                for row in z:
                    print(f"{a:>4}  " + " ".join(f"{v:>16.10f}" for v in row))
            if r.get("born_charge_sum_rule_e") is not None:
                print(f"Born sum rule:         {r['born_charge_sum_rule_e']:.3e} e")
        if "polarizability_bohr3" in r:
            print("# clamped-ion polarizability (Bohr^3)")
            for row in r["polarizability_bohr3"]:
                print("  " + " ".join(f"{v:>16.10f}" for v in row))
            if r.get("polarizability_asymmetry_bohr3") is not None:
                print("Asymmetry before symmetrisation: "
                      f"{r['polarizability_asymmetry_bohr3']:.3e} Bohr^3")
        if "dielectric_tensor" in r:
            print("# high-frequency dielectric tensor")
            for row in r["dielectric_tensor"]:
                print("  " + " ".join(f"{v:>16.10f}" for v in row))
        if r.get("origin_sensitivity") is not None:
            print(f"Origin sensitivity:    {r['origin_sensitivity']:.3e}")
        return 0

    if args.command == "bands":
        if not args.path or not _parse_points(args.path):
            raise SystemExit('`bands` needs --path "x y z; x y z; ..."')
        r = native.band_structure(
            numbers,
            positions,
            cell,
            _parse_points(args.path),
            **crystal,
        )
        print(f"Fermi level:           {r['fermi_ev']:.8f} eV")
        if r.get("band_gap_ev") is not None:
            print(f"Band gap along path:   {r['band_gap_ev']:.8f} eV")
        beta = r.get("bands_beta_ev")
        for n, (k, bands) in enumerate(zip(r["path"], r["bands_ev"])):
            print(f"# k = {k}" + ("" if beta is None else "   alpha, beta"))
            for i, e in enumerate(bands):
                second = "" if beta is None else f" {beta[n][i]:>20.8f}"
                print(f"{i + 1:>5} {e:>20.8f}{second} eV")
        return 0

    raise SystemExit(f"unhandled command {args.command}")  # pragma: no cover


def _entry() -> None:
    try:
        sys.exit(main())
    except (ValueError, OverflowError, OSError) as exc:
        sys.exit(f"pm6-rs: {exc}")
    except KeyboardInterrupt:
        print("pm6-rs: interrupted", file=sys.stderr)
        sys.exit(130)
    except (KeyError, TypeError) as exc:
        # A key the native layer did not set, or an Optional formatted as a float. Both are
        # defects in this program rather than in the user's input, and both used to reach the
        # user as a raw traceback *after* the calculation had already succeeded --
        # `pm6-rs optimize` did exactly that. Still a failure, but a legible one that says
        # where to report it.
        sys.exit(
            f"pm6-rs: internal error: {exc!r} while reporting the result. The calculation "
            "itself may have completed. Please report this at "
            "https://github.com/ss0832/pm6-rs/issues"
        )


if __name__ == "__main__":  # pragma: no cover
    _entry()
