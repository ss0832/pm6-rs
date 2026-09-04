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


def _parse_cell(text: str) -> list[list[float]]:
    v = _parse_numbers(text)
    if len(v) == 3:
        return [[v[0], 0.0, 0.0], [0.0, v[1], 0.0], [0.0, 0.0, v[2]]]
    if len(v) == 9:
        return [v[0:3], v[3:6], v[6:9]]
    raise ValueError(
        f"--cell takes three edge lengths or nine lattice components, got {len(v)}"
    )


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
    if len(lines) < 2:
        raise ValueError(f"{path}: not an XYZ file")
    count = int(lines[0].split()[0])
    comment = lines[1]

    cell = None
    if 'Lattice="' in comment:
        start = comment.index('Lattice="') + len('Lattice="')
        cell = _parse_cell(comment[start : comment.index('"', start)])
    pbc = None
    if 'pbc="' in comment:
        start = comment.index('pbc="') + len('pbc="')
        flags = comment[start : comment.index('"', start)].split()
        pbc = tuple(f.upper().startswith("T") for f in flags)

    numbers, positions = [], []
    for line in lines[2 : 2 + count]:
        parts = line.split()
        if len(parts) < 4:
            raise ValueError(f"{path}: malformed atom line {line!r}")
        token = parts[0]
        z = _Z.get(token.lower())
        if z is None:
            z = int(token)
        numbers.append(z)
        positions.append([float(parts[1]), float(parts[2]), float(parts[3])])
    return numbers, positions, cell, pbc


def write_xyz(path: str, numbers: Sequence[int], positions) -> None:
    lines = [str(len(numbers)), "pm6-rs optimized geometry; coordinates in Angstrom"]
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
        ],
    )
    p.add_argument("xyz", help="input geometry (XYZ or extended XYZ)")
    p.add_argument("--charge", type=float, default=0.0,
                   help="net charge; per cell for a periodic system")
    p.add_argument("--multiplicity", type=int, default=1)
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
    g.add_argument("--pbc", help="which axes are periodic, e.g. TFF")
    g.add_argument("--kpts", help="Monkhorst-Pack mesh, e.g. 4,4,4")
    g.add_argument("--smearing", choices=["none", "fermi-dirac", "gaussian"])
    g.add_argument("--smearing-width", type=float, default=0.01, metavar="EV")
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
        "--molden-out",
        metavar="FILE",
        help="where `molden` writes (default: <input>.molden)",
    )
    p.add_argument(
        "--molden-vibrations",
        action="store_true",
        help="include normal modes in the molden file (costs an analytic Hessian)",
    )
    g.add_argument("--supercell", default="2,2,2", help="phonon supercell, e.g. 2,2,2")
    g.add_argument("--qpoints", help='fractional q points: "x y z; x y z; ..."')
    g.add_argument("--path", help='fractional k points for bands: "x y z; ..."')

    d = p.add_argument_group("divide and conquer")
    d.add_argument("--dc", action="store_true", help="enable, with default settings")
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


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    numbers, positions, file_cell, file_pbc = read_xyz(args.xyz)

    cell = _parse_cell(args.cell) if args.cell else file_cell
    if args.pbc:
        flags = args.pbc.upper()
        if len(flags) != 3:
            raise SystemExit("--pbc takes three flags, e.g. TFF")
        pbc = tuple(c in "T1Y" for c in flags)
    elif file_pbc is not None:
        pbc = file_pbc
    else:
        pbc = (True, True, True)

    if args.command in ("stress", "phonons", "phonons-dfpt", "bands") and cell is None:
        raise SystemExit(
            f"`{args.command}` needs a periodic cell: pass --cell, or use an "
            'extended-XYZ file with a Lattice="..." comment line'
        )

    dc = None
    if args.dc or args.dc_core_size is not None or args.dc_buffer is not None:
        dc = {}
        if args.dc_core_size is not None:
            dc["core_size"] = args.dc_core_size
        if args.dc_buffer is not None:
            dc["buffer_radius"] = args.dc_buffer

    field = None
    if args.field:
        field = [float(v) for v in _parse_numbers(args.field)]
        if len(field) != 3:
            raise SystemExit("--field takes three components, e.g. --field 0.01,0,0")
        if cell is not None:
            raise SystemExit(
                "an external electric field is molecular-only: a uniform potential is not "
                "lattice-periodic, so it has no meaning for a periodic cell"
            )
    common = dict(
        charge=args.charge,
        multiplicity=args.multiplicity,
        reference=args.reference,
        method=args.method,
    )
    # Separate from `common` because the periodic entry points take no field at all.
    molecular = dict(common)
    if field is not None:
        molecular["electric_field"] = field
    periodic = dict(
        cell=cell,
        pbc=pbc,
        kpts=None if args.kpts is None else [int(v) for v in _parse_numbers(args.kpts)],
        smearing=args.smearing,
        smearing_width_ev=args.smearing_width,
        charged_cell=args.charged_cell,
        allow_undersampled_cell=args.allow_undersampled_cell,
    )

    if args.command in ("energy", "charges"):
        r = native.calculate(
            numbers, positions, forces=False, dc=dc, **molecular, **periodic
        )
        print(f"Engine:                {r['engine']}")
        print(f"Total energy:          {r['energy_ev']:.12f} eV")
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
        return 0

    if args.command in ("gradient", "forces", "stress"):
        r = native.calculate(
            numbers, positions, forces=True, dc=dc, **molecular, **periodic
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
        elif args.command == "stress":
            raise SystemExit("no stress available: this is not a periodic system")
        return 0

    if args.command in ("optimize", "saddle"):
        # This used to ignore --cell and quietly return a molecular optimization, which is the
        # worst of the options: the caller asked for a periodic relaxation and got a number that
        # looks like one. The Rust CLI errors here, so this one does too.
        if cell is not None:
            raise SystemExit(
                "periodic geometry optimization is not exposed through this command; "
                "use ASE's FrechetCellFilter or StrainFilter with the PM6 calculator"
            )
        if args.command == "optimize":
            r = native.optimize(numbers, positions, **molecular)
            suffix = ".pm6opt.xyz"
        else:
            r = native.optimize_transition_state(numbers, positions, **molecular)
            suffix = ".pm6ts.xyz"
        out = args.xyz.rsplit(".", 1)[0] + suffix
        write_xyz(out, numbers, r["positions_angstrom"])
        print(f"Converged:             {r['converged']} after {r['iterations']} steps")
        print(f"Final energy:          {r['energy_ev']:.12f} eV")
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
        print("# mode  frequency (cm^-1)")
        for i, f in enumerate(r["frequencies_cm"], start=1):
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
                pbc=pbc,
                kpts=periodic["kpts"],
                charge=args.charge,
                multiplicity=args.multiplicity,
                reference=args.reference,
                method=args.method,
                smearing=args.smearing,
                smearing_width_ev=args.smearing_width,
                charged_cell=args.charged_cell,
                allow_undersampled_cell=args.allow_undersampled_cell,
            )
            print("# Cartesian Hessian at q = 0 (Hartree/Bohr^2)")
        else:
            r = native.hessian(numbers, positions, **molecular)
            print("# Cartesian Hessian (Hartree/Bohr^2)")
        for row in r["hessian_hartree_per_bohr2"]:
            print(" ".join(f"{v:.10e}" for v in row))
        return 0

    if args.command == "orbitals":
        if cell is not None:
            raise SystemExit(
                "a periodic cell has bands, not molecular orbitals; use `bands`"
            )
        r = native.orbitals(numbers, positions, **molecular)
        print(f"HOMO:                  {r['homo_ev']:.8f} eV")
        print(f"LUMO:                  {r['lumo_ev']:.8f} eV")
        print(f"HOMO-LUMO gap:         {r['homo_lumo_gap_ev']:.8f} eV")
        print(f"Unrestricted:          {r['unrestricted']}")
        for prefix, label in (("", "alpha"), ("beta_", "beta")):
            key = f"{prefix}mo_energies_ev"
            if key not in r:
                continue
            occ = r[f"{prefix}n_occupied"]
            print(f"# {label} orbital energies (eV); {occ} occupied")
            for i, e in enumerate(r[key], start=1):
                mark = "occ" if i <= occ else "vir"
                print(f"{i:>5} {e:>20.8f}  {mark}")
        return 0

    if args.command == "molden":
        if cell is not None:
            raise SystemExit(
                "molden describes a molecular wavefunction; a periodic cell has no [MO] block"
            )
        text = native.molden(
            numbers, positions, vibrations=args.molden_vibrations, **molecular
        )
        out = args.molden_out or (args.xyz.rsplit(".", 1)[0] + ".molden")
        with open(out, "w", encoding="utf-8", newline="\n") as fh:
            fh.write(text)
        print(f"Wrote:                 {out}")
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
            pbc=pbc,
            kpts=periodic["kpts"],
            charge=args.charge,
            multiplicity=args.multiplicity,
            reference=args.reference,
            method=args.method,
            smearing=periodic["smearing"],
            smearing_width_ev=periodic["smearing_width_ev"],
            charged_cell=periodic["charged_cell"],
            allow_undersampled_cell=periodic["allow_undersampled_cell"],
        )
        print(f"Engine:                {r['engine']}")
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
            pbc=pbc,
            supercell=tuple(int(v) for v in _parse_numbers(args.supercell)),
            qpoints=_parse_points(args.qpoints) if args.qpoints else None,
            charge=args.charge,
            multiplicity=args.multiplicity,
            reference=args.reference,
            method=args.method,
            kpts=periodic["kpts"],
            allow_undersampled_cell=periodic["allow_undersampled_cell"],
        )
        print(f"Supercell:             {r['qmesh']} q-mesh for thermodynamics")
        print(f"Force-constant decay:  {r['decay_ratio']:.3e} at the supercell boundary")
        print(f"Acoustic residual:     {r['acoustic_residual_cm']:.6f} cm^-1 at Gamma")
        print(f"Zero-point energy:     {r['zero_point_energy_ev']:.8f} eV")
        print(
            f"Vibrational free E:    {r['vibrational_free_energy_ev']:.8f} eV "
            f"at {r['temperature_k']:.2f} K"
        )
        for q, freqs in zip(r["qpoints"], r["frequencies_cm"]):
            print(f"# q = {q}")
            for i, f in enumerate(freqs, start=1):
                print(f"{i:>5} {f:>20.6f} cm^-1")
        return 0

    if args.command == "bands":
        if not args.path:
            raise SystemExit('`bands` needs --path "x y z; x y z; ..."')
        r = native.band_structure(
            numbers,
            positions,
            cell,
            _parse_points(args.path),
            pbc=pbc,
            charge=args.charge,
            multiplicity=args.multiplicity,
            reference=args.reference,
            method=args.method,
            kpts=periodic["kpts"],
            smearing=args.smearing,
            smearing_width_ev=args.smearing_width,
            charged_cell=args.charged_cell,
            allow_undersampled_cell=periodic["allow_undersampled_cell"],
        )
        print(f"Fermi level:           {r['fermi_ev']:.8f} eV")
        if r.get("band_gap_ev") is not None:
            print(f"Band gap along path:   {r['band_gap_ev']:.8f} eV")
        for k, bands in zip(r["path"], r["bands_ev"]):
            print(f"# k = {k}")
            for i, e in enumerate(bands, start=1):
                print(f"{i:>5} {e:>20.8f} eV")
        return 0

    raise SystemExit(f"unhandled command {args.command}")  # pragma: no cover


def _entry() -> None:
    try:
        sys.exit(main())
    except (ValueError, OSError) as exc:
        sys.exit(f"pm6-rs: {exc}")


if __name__ == "__main__":  # pragma: no cover
    _entry()
