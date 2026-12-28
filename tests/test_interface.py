# SPDX-License-Identifier: GPL-3.0-or-later
"""What the Python interface refuses, and how it behaves as a guest in a process."""

from __future__ import annotations

import multiprocessing
import signal
import subprocess
import sys
import threading
import time

import numpy as np
import pytest

import pm6_rs

Z = [8, 1, 1]
X = np.array([[0.0, 0.0, 0.0], [0.9584, 0.0, 0.0], [-0.24, 0.9278, 0.0]])
METHYL = ([6, 1, 1, 1], [[0, 0, 0], [1.08, 0, 0], [-0.54, 0.935, 0], [-0.54, -0.935, 0]])
HYDRONIUM = ([8, 1, 1, 1], np.vstack([X, [[-0.3, -0.5, 0.8]]]))


@pytest.mark.skipif(sys.platform == "win32", reason="there is no fork on Windows")
@pytest.mark.filterwarnings("ignore:.*fork.*:DeprecationWarning")
def test_a_forked_child_can_calculate():
    """The child has the memory of the parent's thread pool and none of its threads."""
    here = pm6_rs.gradient(Z, X)["energy_ev"]
    with multiprocessing.get_context("fork").Pool(2) as pool:
        jobs = [pool.apply_async(pm6_rs.gradient, (Z, X)) for _ in range(4)]
        assert [job.get(timeout=60)["energy_ev"] for job in jobs] == [here] * 4


@pytest.mark.skipif(sys.platform == "win32", reason="SIGINT cannot be sent to one process")
def test_ctrl_c_stops_a_calculation():
    # A shell that starts the tests in the background has them, and their children, ignore SIGINT.
    script = """
import signal
import numpy as np
import pm6_rs
signal.signal(signal.SIGINT, signal.default_int_handler)
water = np.array([[0, 0, 0], [0.9584, 0, 0], [-0.24, 0.9278, 0]])
x = np.concatenate([water + [3.2 * i, 3.2 * j, 3.2 * k]
                    for i in range(5) for j in range(4) for k in range(3)])
print("started", flush=True)
try:
    pm6_rs.hessian([8, 1, 1] * 60, x)
except KeyboardInterrupt:
    print("interrupted", flush=True)
"""
    child = subprocess.Popen([sys.executable, "-c", script], stdout=subprocess.PIPE, text=True)
    try:
        assert child.stdout.readline() == "started\n"
        time.sleep(1.0)
        start = time.monotonic()
        child.send_signal(signal.SIGINT)
        assert child.stdout.readline() == "interrupted\n"
        assert time.monotonic() - start < 20.0
    finally:
        child.kill()


def test_other_threads_run_meanwhile():
    ticks = []
    done = threading.Event()

    def tick():
        while not done.wait(0.005):
            ticks.append(1)

    thread = threading.Thread(target=tick)
    thread.start()
    start = time.monotonic()
    while time.monotonic() - start < 1.0:
        pm6_rs.frequencies(Z * 4, np.vstack([X + [3.0 * i, 0, 0] for i in range(4)]))
    done.set()
    thread.join()
    assert len(ticks) > 20


CELL = np.diag([6.0, 25.0, 25.0])


@pytest.mark.parametrize(
    "call, message",
    [
        (lambda: pm6_rs.single_point([8.7, 1, 1], X), "atomic number"),
        (lambda: pm6_rs.single_point(Z, X, multiplicity=1.9), "multiplicity"),
        (lambda: pm6_rs.single_point(Z, X, multiplicity=-1), "multiplicity"),
        (lambda: pm6_rs.single_point(Z, X.T[:, :2]), "positions"),
        (lambda: pm6_rs.calculate(Z, X, cell=CELL, pbc="TFF"), "pbc"),
        (lambda: pm6_rs.calculate(Z, X, cell=CELL, kpts=(8.9, 1, 1)), "kpts"),
        (lambda: pm6_rs.phonons(Z, X, CELL, supercell=(0, 1, 1)), "supercell"),
        (lambda: pm6_rs.phonons(Z, X, CELL, displacement_bohr=0.0), "displacement"),
        (lambda: pm6_rs.phonons(Z, X, CELL, temperature_k=-1.0), "temperature"),
        (lambda: pm6_rs.optimize_transition_state(Z, X, follow_mode=50), "follow_mode"),
        (lambda: pm6_rs.calculate(Z, X, dc={"fermi_width_ev": 0.0}), "Fermi width"),
    ],
)
def test_what_has_no_meaning_is_refused(call, message):
    with pytest.raises(ValueError, match=message):
        call()


@pytest.mark.parametrize("choice, message", [("none", "net charge"), ("makov-payne", "three axes")])
def test_a_charged_chain_with_a_correction_it_cannot_have(choice, message):
    z, x = HYDRONIUM
    with pytest.raises(ValueError, match=message):
        pm6_rs.calculate(z, x, charge=1, cell=CELL, pbc=(True, False, False), charged_cell=choice)
    # A neutral cell has nothing to correct.
    pm6_rs.calculate(Z, X, cell=CELL, pbc=(True, False, False), charged_cell=choice)


@pytest.mark.parametrize(
    "z, x, mult", [([8, 1], [[0, 0, 0], [0, 0, 0.97]], 2), ([7, 8], [[0, 0, 0], [0, 0, 1.15]], 2),
                   ([8], [[0, 0, 0]], 3)]
)
def test_divide_and_conquer_refuses_a_partly_filled_level(z, x, mult):
    """It used to give OH 2.2 eV too much energy, and say nothing. Alone it is the full SCF."""
    full = pm6_rs.calculate(z, x, multiplicity=mult)
    alone = pm6_rs.calculate(z, x, multiplicity=mult, dc={})
    assert alone["energy_ev"] == pytest.approx(full["energy_ev"], abs=1e-6)
    helium = [[30.0, 0.0, 0.0]]
    with pytest.raises(ValueError, match="partly filled"):
        pm6_rs.calculate([*z, 2], [*x, *helium], multiplicity=mult, dc={"core_size": 1})


def test_divide_and_conquer_of_a_radical_with_a_gap():
    full = pm6_rs.calculate(*METHYL, multiplicity=2)
    parts = pm6_rs.calculate(*METHYL, multiplicity=2, dc={})
    assert parts["energy_ev"] == pytest.approx(full["energy_ev"], abs=1e-5)
    assert full["spin_squared_exact"] == 0.75
    assert full["spin_contamination"] == pytest.approx(full["spin_squared"] - 0.75)


def test_divide_and_conquer_of_a_crystal_has_no_band_edges():
    kw = dict(cell=np.diag([3.0, 25, 25]), pbc=(True, False, False))
    r = pm6_rs.calculate([9, 1], [[0, 0, 0], [0.95, 0, 0]], dc={"buffer_radius": 20.0}, **kw)
    assert r["homo_ev"] is None and r["lumo_ev"] is None and r["band_gap_ev"] is None


@pytest.mark.parametrize("every", [1, 1000])
def test_the_stability_of_an_optimization_is_always_reported(every):
    r = pm6_rs.optimize(Z, X, stability_every=every)
    assert r["stability_stable"] and r["stability_unstable_checks"] == 0


def test_the_calculator_knows_the_atoms_it_has_optimized():
    ase = pytest.importorskip("ase")
    from pm6_rs.ase import PM6

    atoms = ase.Atoms("CNH", positions=[(0, 0, 0), (1.18, 0, 0), (0.55, 1.0, 0)])
    atoms.calc = PM6()
    assert atoms.calc.optimize_transition_state(atoms, gtol=1e-4)["n_negative"] == 1
    assert atoms.calc.get_vibrations()["is_transition_state"]
    water = ase.Atoms(Z, positions=X)
    water.calc = PM6()
    energy = water.calc.optimize(water)["energy_ev"]
    assert water.get_potential_energy() == pytest.approx(energy, abs=1e-6)
    assert water.calc.get_vibrations()["n_imaginary"] == 0
    with pytest.raises(ValueError, match="contradict"):
        water.calc = PM6(mm_correction=True, scf={"mm_correction": False})
        water.get_potential_energy()


def test_a_partly_filled_level_in_a_crystal_is_refused_without_being_asked_for_no_smearing():
    chain = ([8, 1], [[0, 0, 0], [0, 0, 0.97]], [[15.0, 0, 0], [0, 15.0, 0], [0, 0, 6.0]])
    kw = dict(pbc=(False, False, True), multiplicity=2, dc={})
    with pytest.raises(ValueError, match="partly filled"):
        pm6_rs.calculate(chain[0], chain[1], cell=chain[2], **kw)
    with pytest.raises(ValueError, match="Fermi-Dirac"):
        pm6_rs.calculate(
            chain[0], chain[1], cell=chain[2], smearing="gaussian", smearing_width_ev=0.5, **kw
        )


@pytest.mark.parametrize("pbc", ["FFT", [0, 0, 2]])
def test_three_flags_are_three_flags_everywhere(pbc):
    chain = ([9, 1], [[0, 0, 0], [0.3, 0.1, 0.9]], [[9.0, 0, 0], [0, 9.0, 0], [0, 0, 2.5]])
    with pytest.raises(ValueError, match="booleans"):
        pm6_rs.response_properties(*chain, pbc=pbc)
    with pytest.raises(ValueError, match="booleans"):
        pm6_rs.phonons_dfpt(*chain, [[0, 0, 0]], pbc=pbc)


def test_a_direct_calculate_leaves_no_results_of_other_atoms():
    ase = pytest.importorskip("ase")
    from ase.build import molecule
    from ase.calculators.calculator import all_changes
    from pm6_rs.ase import PM6

    one = molecule("H2O")
    two = one.copy()
    two.rattle(0.1, seed=1)
    calc = PM6()
    calc.get_forces(one)
    calc.calculate(two, ["energy"], all_changes)
    assert np.allclose(calc.get_forces(two), PM6().get_forces(two), atol=1e-6)
    assert "energy" in calc.export_properties()
    with pytest.raises(ValueError, match="no atoms"):
        PM6().get_hessian()
    assert ase


def test_the_orbitals_that_the_orbital_response_refers_to():
    """Their signs are those of the run, so they come with it."""
    z, x = [8, 1, 1], np.array([[0, 0, 0], [0.96, 0, 0], [-0.24, 0.93, 0]])
    r = pm6_rs.orbital_response(z, x)
    c, n = np.array(r["mo_coefficients"]), r["n_occupied"]
    moved = 2 * c[:, n:] @ np.array(r["u"][3]) @ c[:, :n].T
    moved = moved + moved.T
    tight = {"e_tol": 1e-12, "p_tol": 1e-11, "max_scf": 500}
    h, ps = 1e-3 * 0.529177210903, []
    for s in (h, -h):
        y = x.copy()
        y[1, 0] += s
        o = pm6_rs.orbitals(z, y, scf=tight)
        k = np.array(o["mo_coefficients"])[:, : o["n_occupied"]]
        ps.append(2 * k @ k.T)
    assert np.allclose(moved, (ps[0] - ps[1]) / 2e-3, atol=1e-4)


@pytest.mark.parametrize("options", [dict(kpts=(2, 2, 2)), dict(smearing="gaussian"), dict(charged_cell="none")])
def test_what_a_molecule_cannot_have(options):
    with pytest.raises(ValueError, match="give a cell"):
        pm6_rs.calculate([1, 1], [[0, 0, 0], [0, 0, 0.74]], **options)


def test_input_that_is_no_geometry():
    cell = np.eye(3) * 20.0
    with pytest.raises(ValueError, match="finite"):
        pm6_rs.stress([1, 1], [[0, 0, 0], [0, 0, np.nan]], cell, dc={})
    with pytest.raises(ValueError, match="wrap them"):
        pm6_rs.calculate([2, 2], [[0, 0, 0], [1e6, 1e6, 1e6]], cell=cell)
    with pytest.raises(ValueError, match="hessian_cutoff"):
        pm6_rs.hessian([1, 1], [[0, 0, 0], [0, 0, 0.74]], scf={"hessian_cutoff": float("nan")})
    with pytest.raises(ValueError, match="set `smearing` too"):
        pm6_rs.calculate([2], [[0, 0, 0]], cell=cell, smearing_width_ev=0.5)


def test_masses_set_on_the_atoms_are_not_ignored():
    pytest.importorskip("ase")
    from ase.build import molecule
    from pm6_rs.ase import PM6

    heavy = molecule("H2O")
    heavy.set_masses([15.999, 2.014, 2.014])
    with pytest.raises(NotImplementedError, match="standard masses"):
        PM6().get_frequencies(heavy)
    plain = molecule("H2O")
    plain.set_masses(plain.get_masses())
    assert len(PM6().get_frequencies(plain)) > 0
    with pytest.raises(ValueError, match="no atoms"):
        PM6().get_potential_energy()
    # One calculator for a crystal and a molecule: the settings of the crystal wait.
    assert PM6(kpts=(2, 2, 2)).get_potential_energy(plain) < 0


def test_periodic_divide_and_conquer_names_its_parts():
    kw = dict(cell=np.diag([25, 25, 3.0]), pbc=(False, False, True), dc={"buffer_radius": 20.0})
    for forces in (True, False):
        r = pm6_rs.calculate([9, 1], [[0, 0, 0], [0, 0, 0.95]], forces=forces, **kw)
        assert r["subsystems"] == 1


def test_atoms_in_one_place_are_named():
    same = [[0, 0, 0], [0, 0, 0.74], [0, 0, 0]]
    for call in (pm6_rs.single_point, pm6_rs.gradient, pm6_rs.calculate, pm6_rs.hessian):
        with pytest.raises(ValueError, match="atoms 1 and 3 are in the same place"):
            call([1, 1, 1], same, multiplicity=2)
    with pytest.raises(ValueError, match="atoms 1 and 3 are in the same place"):
        pm6_rs.calculate([1, 1, 1], same, cell=np.eye(3) * 20, multiplicity=2)


def test_a_count_is_a_whole_number():
    with pytest.raises(ValueError, match="max_iter"):
        pm6_rs.optimize(Z, X, max_iter=2.9)
    with pytest.raises(ValueError, match="max_iter"):
        pm6_rs.relax_cell(Z, X, np.eye(3) * 20, max_iter=2.7)
    with pytest.raises(ValueError, match="follow_mode"):
        pm6_rs.optimize_transition_state(Z, X, follow_mode=-1)
    with pytest.raises(ValueError, match="cphf_tolerance"):
        pm6_rs.hessian(Z, X, scf={"cphf_tolerance": -1.0})


def test_the_calculator_checks_its_settings():
    pytest.importorskip("ase")
    from ase.build import molecule
    from pm6_rs.ase import PM6

    for bad in ({"smearing": "foo"}, {"charged_cell": "foo"}, {"kpts": (0, 0, 0)}, {"kpts": (1.5, 1, 1)}):
        with pytest.raises(ValueError):
            PM6(**bad)
    water = molecule("H2O")
    calc = PM6()
    plain = calc.get_potential_energy(water)
    calc.electric_field = np.array([0.0, 0.0, 0.5])
    assert calc.get_potential_energy(water) != pytest.approx(plain, abs=1e-4)
    assert calc.get_potential_energy(water) == PM6(electric_field=[0, 0, 0.5]).get_potential_energy(water)
    heavy = molecule("H2O")
    heavy.set_masses([15.999, 2.014, 2.014])
    with pytest.raises(NotImplementedError, match="standard masses"):
        PM6().get_molden(heavy, vibrations=True)
    assert "[MO]" in PM6().get_molden(heavy)


@pytest.mark.parametrize("extra", [["--supercell", "3,3,3"], ["--window", "3"], ["--smearing-width", "0.1"],
                                   ["--dc-buffer", "12"], ["--molden-basis", "sto"], ["--projected"]])
def test_an_option_the_command_does_not_read_is_an_error(tmp_path, extra):
    from pm6_rs.cli import main

    xyz = tmp_path / "w.xyz"
    xyz.write_text("3\n\nO 0 0 0\nH 0.96 0 0\nH -0.24 0.93 0\n")
    with pytest.raises(SystemExit) as stop:
        main(["energy", str(xyz), *extra])
    assert stop.value.code not in (0, None)


def test_an_ion_in_a_field_has_no_minimum():
    """The optimizer followed the net force to -1e102 eV."""
    for call in (pm6_rs.optimize, pm6_rs.optimize_transition_state):
        with pytest.raises(ValueError, match="ion in a uniform electric field"):
            call(Z, X, charge=1, multiplicity=2, electric_field=[0, 0, 0.1])
    with pytest.raises(ValueError, match="electric field is not a finite number"):
        pm6_rs.single_point(Z, X, electric_field=[float("nan"), 0, 0])
    with pytest.raises(ValueError, match="cell_mask"):
        pm6_rs.relax_cell(Z, X, np.eye(3) * 20, cell_mask=[1, 1, 1, 0, 0, 0])


def test_the_ase_calculator_says_what_the_checks_noticed():
    ase = pytest.importorskip("ase")
    from pm6_rs.ase import PM6

    nitric_oxide = ase.Atoms("NO", positions=[[0, 0, 0], [0, 0, 1.15]], cell=[15] * 3, pbc=True)
    nitric_oxide.calc = PM6()
    with pytest.warns(UserWarning, match="odd_electrons"):
        nitric_oxide.get_potential_energy()
    assert [f["check"] for f in nitric_oxide.calc.sanity] == ["odd_electrons"]


def test_a_relaxation_of_the_ions_leaves_the_cell_of_the_atoms_alone():
    ase = pytest.importorskip("ase")
    from pm6_rs.ase import PM6

    chain = ase.Atoms("HF", positions=[[0, 0, 0], [0.95, 0, 0]], cell=[[7, 0, 0], [0] * 3, [0] * 3],
                      pbc=(True, False, False))
    before = chain.cell.array.copy()
    PM6().optimize(chain)
    assert np.array_equal(chain.cell.array, before)


@pytest.mark.parametrize("extra", ["--field=", "--cell=", "--pbc=", "--method="])
def test_an_empty_value_is_no_default(tmp_path, extra):
    from pm6_rs.cli import main

    xyz = tmp_path / "w.xyz"
    xyz.write_text("3\n\nO 0 0 0\nH 0.96 0 0\nH -0.24 0.93 0\n")
    with pytest.raises((SystemExit, ValueError)) as stop:
        main(["energy", str(xyz), extra])
    assert getattr(stop.value, "code", 1) not in (0, None)


def test_a_width_needs_a_smearing():
    with pytest.raises(ValueError, match="smearing"):
        pm6_rs.phonons([1, 1], [[0, 0, 0], [0, 0, 0.8]], np.eye(3) * 20, supercell=(1, 1, 1),
                       smearing_width_ev=3.0)
