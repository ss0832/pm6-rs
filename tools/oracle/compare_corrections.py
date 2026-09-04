# SPDX-License-Identifier: GPL-3.0-or-later
"""Compare pm6-rs against the MOPAC oracle for the correction variants.

Reports the heat of formation for each method and, more usefully, the
*correction contribution* (method minus plain PM6) from each code. Differencing
against plain PM6 cancels the SCF part, so a discrepancy is attributable to the
D3/H4/X terms rather than to the Hamiltonian.

    python tools/oracle/compare_corrections.py examples/ethanol.xyz ...
"""

import argparse
import os
import subprocess
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import run_mopac  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
CLI = os.path.join(ROOT, "target", "release", "pm6_rs_cli.exe")
if not os.path.exists(CLI):
    CLI = os.path.join(ROOT, "target", "release", "pm6_rs_cli")

METHODS = ["PM6", "PM6-D3", "PM6-D3H4", "PM6-D3H4X"]


def pm6rs_hof(xyz, method, charge=0, mult=1):
    out = subprocess.run(
        [CLI, "energy", xyz, "--method", method, "--charge", str(charge),
         "--multiplicity", str(mult)],
        capture_output=True, text=True, check=True,
    ).stdout
    for line in out.splitlines():
        if "Heat of formation" in line or "heat_of_formation" in line:
            return float(line.split(":")[-1].split()[0])
    raise SystemExit(f"could not parse pm6-rs output:\n{out}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("xyz", nargs="+")
    ap.add_argument("--charge", type=int, default=0)
    ap.add_argument("--mult", type=int, default=1)
    args = ap.parse_args()

    hdr = f"{'molecule':<22} {'method':<11} {'pm6-rs':>13} {'MOPAC':>13} {'diff':>11} {'corr diff':>11}"
    print(hdr)
    print("-" * len(hdr))
    worst = {}
    for xyz in args.xyz:
        name = os.path.basename(xyz)
        base_rs = base_mo = None
        for m in METHODS:
            rs = pm6rs_hof(xyz, m, args.charge, args.mult)
            mo = run_mopac.run(xyz, m, args.charge, args.mult, "1scf")["heat_of_formation_kcal"]
            if m == "PM6":
                base_rs, base_mo = rs, mo
                corr = ""
            else:
                # Correction contribution as each code sees it.
                cd = (rs - base_rs) - (mo - base_mo)
                corr = f"{cd:11.6f}"
                worst[m] = max(worst.get(m, 0.0), abs(cd))
            print(f"{name:<22} {m:<11} {rs:13.6f} {mo:13.6f} {rs - mo:11.6f} {corr:>11}")
    print()
    print("worst |correction difference| vs MOPAC (kcal/mol):")
    for m, v in sorted(worst.items()):
        print(f"  {m:<11} {v:.6f}")


if __name__ == "__main__":
    main()
