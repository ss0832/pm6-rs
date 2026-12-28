# SPDX-License-Identifier: GPL-3.0-or-later
"""The optional ``CO-NH`` correction through the Python, ASE and command-line surfaces.

What it is worth against MOPAC is tested in ``tests/mm_correction.rs``. Here: that every entry
point takes it, that crystals have it, and that nothing changes where it is not asked for.
"""

from __future__ import annotations

import pathlib
import subprocess
import sys

import numpy as np
import pytest

import pm6_rs

ON = {"mm_correction": True}
SYMBOLS = {"H": 1, "C": 6, "N": 7, "O": 8, "F": 9, "S": 16}
KCAL = 23.0605478


def _case(name):
    table = pathlib.Path(__file__).parent / "data" / "mopac_mm_correction.tsv"
    for line in table.read_text(encoding="utf-8").splitlines()[1:]:
        cells = line.split("\t")
        if cells[0] == name:
            rows = [atom.split() for atom in cells[1].split("|")]
            z = [SYMBOLS[r[0]] for r in rows]
            x = np.array([[float(v) for v in r[1:]] for r in rows])
            return z, x, (float(cells[3]) - float(cells[2])) / KCAL
    raise KeyError(name)


Z, X, WORTH = _case("nma_twisted_40")
# Cut by the cell boundary, so that every one of the angles reaches across it.
CELL = np.diag([19.0, 19.0, 19.0])
WRAPPED = X - np.floor((X - X[3] + 0.05) / 19.0) * 19.0


def test_single_points_gain_what_mopac_adds():
    off = pm6_rs.single_point(Z, X)["energy_ev"]
    assert pm6_rs.single_point(Z, X, scf={"mm_correction": False})["energy_ev"] == off
    on = pm6_rs.single_point(Z, X, scf=ON)["energy_ev"]
    assert on - off == pytest.approx(WORTH, abs=1e-8)
    assert pm6_rs.calculate(Z, X, scf=ON)["energy_ev"] == pytest.approx(on, abs=1e-9)
    dc = [pm6_rs.calculate(Z, X, dc={}, scf=s)["energy_ev"] for s in (ON, None)]
    assert dc[0] - dc[1] == pytest.approx(WORTH, abs=1e-8)


def test_geometry_optimization_and_frequencies_follow_it():
    off = pm6_rs.optimize(Z, X, gtol=1e-4, max_iter=1000)
    on = pm6_rs.optimize(Z, X, gtol=1e-4, max_iter=1000, scf=ON)
    assert on["converged"] and off["converged"]
    # The minimum with the correction is lower with it than the other geometry is.
    there = pm6_rs.single_point(Z, on["positions_angstrom"], scf=ON)["energy_ev"]
    assert there <= pm6_rs.single_point(Z, off["positions_angstrom"], scf=ON)["energy_ev"] + 1e-7
    soft = [pm6_rs.frequencies(Z, on["positions_angstrom"], scf=s) for s in (ON, None)]
    waves = [np.sort(r["vibrational_frequencies_cm"]) for r in soft]
    assert np.abs(waves[0] - waves[1]).max() > 5.0


def test_crystals_have_it():
    kw = dict(cell=CELL, forces=True)
    whole = pm6_rs.calculate(Z, X, scf=ON, **kw)
    cut = pm6_rs.calculate(Z, WRAPPED, scf=ON, **kw)
    off = pm6_rs.calculate(Z, X, **kw)
    assert np.abs(X - WRAPPED).max() > 10.0, "nothing was moved across the boundary"
    assert cut["energy_ev"] == pytest.approx(whole["energy_ev"], abs=1e-7)
    assert whole["energy_ev"] - off["energy_ev"] == pytest.approx(WORTH, abs=1e-8)
    molecule = [np.array(pm6_rs.forces(Z, X, scf=s)["forces_ev_per_angstrom"]) for s in (ON, None)]
    for crystal in (whole, cut):
        added = np.array(crystal["forces_ev_per_angstrom"]) - off["forces_ev_per_angstrom"]
        assert np.abs(added - (molecule[0] - molecule[1])).max() < 1e-6


def test_crystal_second_derivatives_have_it():
    z, x, _ = _case("formamide")
    n = 3 * len(z)
    wrapped = x - np.floor((x - x[2] + 0.05) / 19.0) * 19.0
    assert np.abs(x - wrapped).max() > 10.0

    # The term alone: with it less without it, where the electrons cancel.
    def added(f):
        return f(ON) - f(None)

    molecular = added(
        lambda s: np.array(pm6_rs.hessian(z, x, scf=s)["hessian_hartree_per_bohr2"]).reshape(n, n)
        * 27.211386245988
    )
    crystal = added(
        lambda s: np.array(
            pm6_rs.periodic_hessian(z, wrapped, CELL, scf=s)["hessian_ev_per_bohr2"]
        ).reshape(n, n)
    )
    assert np.abs(crystal).max() > 1e-2
    assert np.abs(crystal - molecular).max() < 1e-5


def test_phonons_have_it():
    z, x, _ = _case("formamide")
    q = [[0.0, 0.0, 0.0], [0.5, 0.0, 0.0]]
    cell = np.diag([5.0, 25.0, 25.0])
    kw = dict(kpts=(8, 1, 1), pbc=(True, False, False))
    for s in (ON, None):
        response = pm6_rs.phonons_dfpt(z, x, cell, qpoints=q, scf=s, **kw)
        moved = pm6_rs.phonons(
            z, x, cell, supercell=(2, 1, 1), qpoints=q, scf=s, **{**kw, "kpts": (4, 1, 1)}
        )
        for mode, waves in zip(response["modes"], moved["frequencies_cm"]):
            assert np.abs(np.sort(mode["frequencies_cm"]) - np.sort(waves)).max() < 1.0
        if s is ON:
            with_it = np.sort(response["modes"][1]["frequencies_cm"])
        else:
            assert np.abs(with_it - np.sort(response["modes"][1]["frequencies_cm"])).max() > 5.0


def test_ase_calculator_and_command_line(tmp_path):
    ase = pytest.importorskip("ase")
    import ase.io
    from pm6_rs.ase import PM6

    atoms = ase.Atoms(numbers=Z, positions=X)
    atoms.calc = PM6()
    off = atoms.get_potential_energy()
    atoms.calc.set(mm_correction=True)
    on = atoms.get_potential_energy()
    assert on - off == pytest.approx(WORTH, abs=1e-8)
    atoms.calc = PM6(scf=ON)
    assert atoms.get_potential_energy() == pytest.approx(on, abs=1e-10)
    want = -np.array(pm6_rs.gradient(Z, X, scf=ON)["gradient_ev_per_angstrom"])
    assert np.abs(atoms.get_forces() - want).max() < 1e-6

    path = tmp_path / "nma.xyz"
    ase.io.write(path, ase.Atoms(numbers=Z, positions=X), format="xyz", fmt="%.8f")

    def energy(*flags):
        out = subprocess.run(
            [sys.executable, "-m", "pm6_rs.cli", "energy", str(path), *flags],
            capture_output=True, text=True, check=True,
        ).stdout
        return float(out.split("Total energy:")[1].split()[0])

    assert energy("--mm-correction") - energy() == pytest.approx(WORTH, abs=1e-6)
