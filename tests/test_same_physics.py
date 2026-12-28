# SPDX-License-Identifier: GPL-3.0-or-later
"""The same molecule or crystal, written down differently, is the same.

Turned, moved, given with another image of an atom, another lattice basis or a larger cell: none
of it may change a result. Nor may the derivatives disagree with the energy. Each case here came
out wrong at some point before 1.0.0.
"""

from __future__ import annotations

import itertools

import numpy as np
import pytest

import pm6_rs

TIGHT = {"e_tol": 1e-10, "p_tol": 1e-9}
WATER = [8, 1, 1]
X = np.array([[0.0, 0.0, 0.0], [0.9584, 0.0, 0.0], [-0.24, 0.9278, 0.0]])
HYDRONIUM = np.vstack([X, [[-0.3, -0.5, 0.8]]])


def turn(seed):
    q, _ = np.linalg.qr(np.random.default_rng(seed).normal(size=(3, 3)))
    return q if np.linalg.det(q) > 0 else -q


def calc(z, x, cell, **kw):
    kw.setdefault("scf", TIGHT)
    return pm6_rs.calculate(z, np.asarray(x, float), cell=np.asarray(cell, float), **kw)


def repeated(z, x, cell, n):
    cell = np.asarray(cell, float)
    shifts = [np.array(t) @ cell for t in itertools.product(*map(range, n))]
    return list(z) * len(shifts), np.vstack([x + s for s in shifts]), cell * np.array(n)[:, None]


# --- molecules -----------------------------------------------------------------------------


@pytest.mark.parametrize("z, bond", [((8, 17), 1.70), ((15, 7), 1.50), ((22, 17), 2.2), ((47, 17), 2.3)])
def test_a_bond_along_an_axis_is_nothing_special(z, bond):
    """d elements within 1e-9 of the z axis, where the rotation matrix changes its formula."""
    x = np.array([[0.0, 0.0, 0.0], [0.0, 0.0, bond], [1.1, 0.4, -0.7]])
    numbers = [*z, 1 if sum(z) % 2 else 9]
    mult = 2 if numbers[-1] == 1 and z == (8, 17) else 1
    kw = dict(charge=0, multiplicity=mult, scf=TIGHT)
    try:
        r = pm6_rs.gradient(numbers, x, **kw)
    except ValueError:
        kw["multiplicity"] = 3 - mult
        r = pm6_rs.gradient(numbers, x, **kw)
    g = np.array(r["gradient_ev_per_angstrom"])
    for eps in (1e-10, 1e-7, 1e-4):
        t = np.array([[1, 0, eps], [0, 1, 0], [-eps, 0, 1]])
        s = pm6_rs.gradient(numbers, x @ t.T, **kw)
        assert np.abs(np.array(s["gradient_ev_per_angstrom"]) - g @ t.T).max() < 1e-5
    r_ = turn(3)
    s = pm6_rs.gradient(numbers, x @ r_.T, **kw)
    assert np.abs(np.array(s["gradient_ev_per_angstrom"]) - g @ r_.T).max() < 1e-5


@pytest.mark.parametrize("apart", [20.0, 199.0, 1000.0])
def test_molecules_far_apart_are_two_molecules(apart):
    one = pm6_rs.single_point(WATER, X)["energy_ev"]
    both = pm6_rs.single_point(WATER * 2, np.vstack([X, X + [apart, 0, 0]]))["energy_ev"]
    assert both == pytest.approx(2 * one, abs=2.0 / apart**3 + 1e-6)


def test_the_dipole_of_an_ion_does_not_depend_on_where_it_is():
    """About the centre of mass. MOPAC 23.2.5: 2.112759 D for this hydronium in its test table."""
    kw = dict(charge=1)
    here = pm6_rs.single_point([8, 1, 1, 1], HYDRONIUM, **kw)["dipole_debye"]
    there = pm6_rs.single_point([8, 1, 1, 1], HYDRONIUM + [5.0, -3.0, 9.0], **kw)["dipole_debye"]
    assert np.abs(np.array(here) - there).max() < 1e-6


def test_a_molecule_that_is_linear_but_for_rounding_keeps_both_bends():
    x = pm6_rs.optimize([8, 6, 8], [[0, 0, -1.17], [0, 0, 0], [0, 0, 1.17]], gtol=1e-6)
    x = np.array(x["positions_angstrom"]) @ turn(7).T
    straight = np.array(pm6_rs.frequencies([8, 6, 8], x)["vibrational_frequencies_cm"])
    assert len(straight) == 4
    for digits in (5, 4, 3):
        rounded = pm6_rs.frequencies([8, 6, 8], np.round(x, digits))
        waves = np.array(rounded["vibrational_frequencies_cm"])
        assert len(waves) == 4, digits
        assert np.abs(waves - straight).max() < 10.0, digits


def test_an_atom_that_has_no_electron_of_one_spin():
    for smearing in (None, "none", "fermi-dirac", "gaussian"):
        r = calc([1], [[0, 0, 0]], np.eye(3) * 20, multiplicity=2, smearing=smearing,
                 smearing_width_ev=0.5 if smearing else 0.01)
        assert r["electronic_free_energy_ev"] == pytest.approx(-11.246958, abs=1e-6)
        assert abs(r["charges"][0]) < 1e-9


# --- crystals ------------------------------------------------------------------------------

BOXES = {
    "crystal": (np.diag([5.5, 5.0, 6.0]), (True, True, True), (4, 4, 4)),
    "slab": (np.diag([5.5, 5.0, 25.0]), (True, True, False), (4, 4, 1)),
    "wire": (np.diag([5.5, 25.0, 25.0]), (True, False, False), (4, 1, 1)),
}


@pytest.mark.parametrize("box", BOXES)
@pytest.mark.parametrize("charge", [0, 1])
def test_any_image_of_an_atom_will_do(box, charge):
    cell, pbc, kpts = BOXES[box]
    z, x = (WATER, X) if charge == 0 else ([8, 1, 1, 1], HYDRONIUM)
    kw = dict(pbc=pbc, kpts=kpts, forces=True, charge=charge)
    r = calc(z, x, cell, **kw)
    moved = x.copy()
    moved[1] += 3 * cell[0]
    moved[2] -= (cell[1] if pbc[1] else 2 * cell[0])
    turned = turn(5)
    for y, c, back in ((moved, cell, np.eye(3)), (x @ turned.T, cell @ turned.T, turned)):
        s = calc(z, y, c, **kw)
        assert s["energy_ev"] == pytest.approx(r["energy_ev"], abs=1e-6)
        f = np.array(s["forces_ev_per_angstrom"]) @ back
        assert np.abs(f - r["forces_ev_per_angstrom"]).max() < 2e-5


def test_any_basis_of_the_lattice_will_do():
    cell, pbc, kpts = BOXES["crystal"]
    r = calc(WATER, X, cell, kpts=kpts, forces=True)
    for change in ([[1, 0, 0], [3, 1, 0], [0, 0, 1]], [[1, 0, 0], [1, 1, 0], [-2, 1, 1]]):
        s = calc(WATER, X, np.array(change) @ cell, kpts=kpts, forces=True,
                 allow_undersampled_cell=True)
        assert s["energy_ev"] == pytest.approx(r["energy_ev"], abs=1e-6)
        assert np.abs(np.array(s["stress_voigt_ev_per_angstrom3"]) - r["stress_voigt_ev_per_angstrom3"]).max() < 1e-6


@pytest.mark.parametrize("smearing", ["fermi-dirac", "gaussian"])
def test_forces_and_stress_are_the_slopes_of_the_free_energy(smearing):
    """A chain with levels at the Fermi energy; the Gaussian entropy was wrong."""
    cell = np.diag([2.6, 25.0, 25.0])
    x = np.array([[0.0, 0.0, 0.0], [1.35, 0.1, 0.0]])
    kw = dict(pbc=(True, False, False), kpts=(13, 1, 1), smearing=smearing,
              smearing_width_ev=1.5, forces=True)
    r = calc([6, 6], x, cell, **kw)
    assert r["electronic_entropy_ev"] != 0.0
    h = 1e-3

    def free(dx=0.0, strain=0.0):
        y = x.copy()
        y[1, 0] += dx
        s = np.diag([1.0 + strain, 1.0, 1.0])
        return calc([6, 6], y @ s, cell @ s, **kw)["electronic_free_energy_ev"]

    force = -(free(h) - free(-h)) / (2 * h)
    assert r["forces_ev_per_angstrom"][1][0] == pytest.approx(force, abs=1e-3)
    slope = (free(strain=h / 5) - free(strain=-h / 5)) / (2 * h / 5)
    volume = abs(np.linalg.det(cell))
    assert r["stress_voigt_ev_per_angstrom3"][0] * volume == pytest.approx(slope, abs=2e-3)


def test_a_mesh_has_to_clear_the_integrals_and_a_bond():
    methane = np.array([[0, 0, 0], [1, 1, 1], [-1, -1, 1], [-1, 1, -1], [1, -1, -1]]) * 0.63
    # The images of an atom are 16.0 A away, past the integrals; the far ends of a bond are not.
    with pytest.raises(ValueError, match="undersamples"):
        calc([6, 1, 1, 1, 1], methane, np.eye(3) * 8.0, kpts=(2, 2, 2))
    r = calc([6, 1, 1, 1, 1], methane, np.eye(3) * 8.0)
    alone = pm6_rs.single_point([6, 1, 1, 1, 1], methane)["energy_ev"]
    assert r["energy_ev"] == pytest.approx(alone, abs=3e-3)


def test_a_metal_has_no_gap():
    r = calc([1], [[0, 0, 0]], np.diag([1.5, 25, 25]), pbc=(True, False, False), kpts=(16, 1, 1),
             smearing="fermi-dirac", smearing_width_ev=0.3)
    assert r["band_gap_ev"] is None


@pytest.mark.parametrize("name", ["water", "rocksalt"])
def test_dielectric_tensor_and_born_charges(name):
    if name == "water":
        z, x = WATER, X
        cell, kpts = np.array([[5.0, 0, 0], [0.8, 5.0, 0], [0.3, -0.4, 5.2]]), (4, 4, 4)
    else:
        z, x = [11, 9], np.array([[0.0] * 3, [2.31] * 3])
        cell, kpts = 2.31 * np.array([[0, 1, 1.0], [1, 0, 1], [1, 1, 0]]), (2, 2, 2)
    kw = dict(allow_undersampled_cell=True, scf=TIGHT)
    r = pm6_rs.response_properties(z, x, cell, kpts=kpts, **kw)
    eps, born = np.array(r["dielectric_tensor"]), np.array(r["born_charges"])
    assert r["born_charge_sum_rule_e"] < 1e-6
    # Another image of one atom.
    y = x.copy()
    y[1] -= cell[0]
    s = pm6_rs.response_properties(z, y, cell, kpts=kpts, **kw)
    assert np.abs(np.array(s["dielectric_tensor"]) - eps).max() < 1e-6
    assert np.abs(np.array(s["born_charges"]) - born).max() < 1e-6
    # Twice the cell.
    zz, xx, big = repeated(z, x, cell, (2, 1, 1))
    s = pm6_rs.response_properties(zz, xx, big, kpts=(kpts[0] // 2, *kpts[1:]), **kw)
    assert np.abs(np.array(s["dielectric_tensor"]) - eps).max() < 1e-6
    assert np.abs(np.array(s["born_charges"])[: len(z)] - born).max() < 1e-6
    if name == "rocksalt":
        assert np.abs(eps - eps[0, 0] * np.eye(3)).max() < 1e-6
        assert np.abs(born[0] - born[0, 0, 0] * np.eye(3)).max() < 1e-6


def test_the_lattice_of_a_turned_slab_relaxes_as_the_other():
    cell, x = np.array([[3.2, 0, 0], [0.4, 3.1, 0], [0, 0, 25.0]]), np.array([[0.0, 0, 0], [0, 0, 0.95]])
    kw = dict(pbc=(True, True, False), kpts=(6, 6, 1), max_iter=60)
    a = pm6_rs.relax_cell([9, 1], x, cell, **kw)
    r = turn(11)
    b = pm6_rs.relax_cell([9, 1], x @ r.T, cell @ r.T, **kw)
    assert a["converged"] and b["converged"]
    assert b["energy_ev"] == pytest.approx(a["energy_ev"], abs=2e-4)
    sizes = [np.linalg.norm(np.array(s["cell_angstrom"]), axis=1) for s in (a, b)]
    assert np.abs(sizes[0] - sizes[1]).max() < 2e-2
    assert np.abs(sizes[0][2] - 25.0) < 1e-9, "the vacuum is not relaxed"


def test_the_mesh_that_is_chosen_is_dense_enough():
    """The two oxygens of CO2 share a density; with 0.16 eV less it was one point too coarse."""
    x = np.array([[0.0, 0, 0], [1.18, 0, 0], [-1.18, 0, 0]])
    alone = pm6_rs.single_point([6, 8, 8], x)["energy_ev"]
    for edge in (8.6, 9.0, 18.0):
        r = calc([6, 8, 8], x, np.diag([edge, 25, 25]), pbc=(True, False, False))
        dense = calc([6, 8, 8], x, np.diag([edge, 25, 25]), pbc=(True, False, False), kpts=(8, 1, 1))
        assert r["energy_ev"] == pytest.approx(dense["energy_ev"], abs=1e-3)
        assert r["energy_ev"] == pytest.approx(alone, abs=0.01)
    with pytest.raises(ValueError, match="undersamples"):
        calc([6, 8, 8], x, np.eye(3) * 18.0, kpts=(1, 1, 1))


def test_phonons_of_a_chain_through_which_charge_flows():
    """At q = 1/2 the potential of a wave of charge in a chain needs its closed form."""
    cell, pbc = np.diag([2.6, 25, 25]), (True, False, False)
    z, x = [9, 1], np.array([[0.0, 0.0, 0.0], [0.95, 0.12, 0.0]])
    kw = dict(pbc=pbc, scf=TIGHT)
    one = pm6_rs.phonons_dfpt(z, x, cell, [[0, 0, 0], [0.5, 0, 0]], kpts=(12, 1, 1), **kw)
    zz, xx, big = repeated(z, x, cell, (2, 1, 1))
    two = pm6_rs.phonons_dfpt(zz, xx, big, [[0, 0, 0]], kpts=(6, 1, 1), **kw)
    folded = np.sort(np.concatenate([m["frequencies_cm"] for m in one["modes"]]))
    assert np.abs(folded - np.sort(two["modes"][0]["frequencies_cm"])).max() < 0.02


def test_the_mm_correction_does_not_depend_on_the_size_of_the_cell():
    """In [-NH-CO-]n the second carbon at the nitrogen is an image of the first."""
    z = [7, 1, 6, 8]
    x = np.array([[0.0, 0.0, 0.0], [-0.3, -0.95, 0.15], [1.25, 0.55, 0.1], [1.35, 1.75, -0.1]])
    cell = np.diag([2.5, 25.0, 25.0])

    def term(z, x, cell, n):
        kw = dict(pbc=(True, False, False), kpts=(n, 1, 1), forces=False)
        on = calc(z, x, cell, scf={**TIGHT, "mm_correction": True}, **kw)["energy_ev"]
        return on - calc(z, x, cell, **kw)["energy_ev"]

    one = term(z, x, cell, 12)
    assert one > 1e-3
    assert term(*repeated(z, x, cell, (2, 1, 1)), 6) == pytest.approx(2 * one, abs=1e-7)


def test_hydrogen_bonds_through_the_boundary_are_counted_once():
    """A translation reached through the partner atom need not have the bits of the direct one."""
    z = WATER * 2
    x = np.vstack([X, X @ turn(4) + [2.6, 0.9, 1.4]])
    cell = np.array([[4.9, 0.0, 0.3], [0.8, 5.1, 0.0], [0.2, -0.6, 4.7]])
    kw = dict(method="pm6-d3h4", kpts=(5, 5, 5), forces=True)
    one = calc(z, x, cell, **kw)
    for seed in (5, 6):
        q = turn(seed)
        other = calc(z, x @ q, cell @ q, **kw)
        assert other["energy_ev"] == pytest.approx(one["energy_ev"], abs=1e-6)
        assert np.allclose(
            np.array(other["forces_ev_per_angstrom"]) @ q.T, one["forces_ev_per_angstrom"], atol=1e-6
        )


def test_a_pair_that_leaves_the_cutoff_during_a_displacement():
    """The step it makes in the forces is no force constant: 89 cm^-1 on this crystal once."""
    z, x = [1, 9], [[0.1, 0.2, 0.95], [0.0, 0.0, 0.0]]
    cell = [[3.6, 0.0, 0.0], [0.9, 4.0, 0.0], [0.3, -0.4, 4.4]]
    one = pm6_rs.phonons(z, x, cell, supercell=(1, 1, 1), qpoints=[[0, 0, 0]], kpts=(6, 6, 6), scf=TIGHT)
    two = pm6_rs.phonons_dfpt(z, x, cell, [[0, 0, 0]], kpts=(6, 6, 6), scf=TIGHT)
    assert np.allclose(one["frequencies_cm"][0], two["modes"][0]["frequencies_cm"], atol=0.5)


def test_the_length_of_the_vacuum_vectors_of_a_charged_chain_does_not_matter():
    """The reference of a charged wire is its cross-section, which a tilt along it leaves alone."""
    z, x = [8, 1], [[0.0, 0.0, 0.0], [0.3, 0.1, 0.95]]
    kw = dict(pbc=(False, False, True), charge=-1, kpts=(1, 1, 8), scf={})
    a = calc(z, x, [[12.0, 0, 0], [0, 12.0, 0], [0, 0, 3.0]], **kw)
    b = calc(z, x, [[12.0, 0, 2.1], [0, 12.0, 0], [0, 0, 3.0]], **kw)
    assert b["energy_ev"] == pytest.approx(a["energy_ev"], abs=1e-6)


@pytest.mark.parametrize("sites, mult", [(([8, 8], [[0, 0, 0], [0.9, 0.8, 0.2]]), 3),
                                         (([7, 1, 1], [[0, 0, 0], [0.8, 0.6, 0], [-0.8, 0.65, 0.05]]), 2)])
def test_divide_and_conquer_of_an_open_shell_chain_has_the_forces_of_the_full_scf(sites, mult):
    kw = dict(pbc=(False, False, True), multiplicity=mult, kpts=(1, 1, 5), forces=True)
    cell = [[15.0, 0, 0], [0, 15.0, 0], [0, 0, 8.0]]
    full, dc = calc(*sites, cell, **kw), calc(*sites, cell, dc={"buffer_radius": 30}, **kw)
    assert dc["energy_ev"] == pytest.approx(full["energy_ev"], abs=1e-6)
    for key in ("forces_ev_per_angstrom", "stress_voigt_ev_per_angstrom3"):
        assert np.allclose(dc[key], full[key], atol=1e-5)


def test_divide_and_conquer_of_one_region_finds_the_ground_state():
    """58 kcal/mol above it, once: the search of the full SCF was not there."""
    x = [[0, 0, -0.1157], [1.0252, 0, 0.8677], [-1.0252, 0, 0.8677]]
    full = pm6_rs.calculate([15, 1, 1], x, multiplicity=2)
    dc = pm6_rs.calculate([15, 1, 1], x, multiplicity=2, dc={})
    assert dc["heat_of_formation_kcal"] == pytest.approx(full["heat_of_formation_kcal"], abs=1e-3)
    assert dc["sanity"] == []


def test_a_nitrogen_between_two_opposite_ligands():
    """The rounded cosine of 180 degrees was below -1, and everything after it not a number."""
    x = [[0.000529177210903, 0, 0], [1.38, 0, 0], [-1.38, 0, 0], [0, 1.38, 0]]
    r = pm6_rs.gradient([7, 9, 9, 9], x, scf={"check_stability": False})
    assert r["heat_of_formation_kcal"] == pytest.approx(93.5626, abs=1e-3)  # MOPAC
    assert np.isfinite(r["gradient_ev_per_angstrom"]).all()


def test_the_differences_behind_a_hessian_stay_on_one_state():
    """CH3SH+ has two states of one energy; displaced geometries hopped between them."""
    from ase.build import molecule

    atoms = molecule("CH3SH")
    h = np.array(
        pm6_rs.hessian(atoms.numbers.tolist(), atoms.positions, charge=1, multiplicity=2)[
            "hessian_hartree_per_bohr2"
        ]
    )
    assert np.abs(h.reshape(18, 6, 3).sum(1)).max() < 1e-4


def test_a_metal_does_not_answer_a_uniform_field():
    for n in (16, 17):
        with pytest.raises(ValueError, match="needs a gap"):
            pm6_rs.response_properties(
                [3], [[0, 0, 0]], [[15.0, 0, 0], [0, 15.0, 0], [0, 0, 2.8]],
                pbc=(False, False, True), kpts=(1, 1, n), properties=["polarizability"],
            )


def test_the_hessian_of_a_crystal_with_every_orbital_filled():
    z = [63, 9, 9, 9]
    x = [[0, 0, 0], [2.0, 0, 0.1], [-1.0, 1.75, 0], [-1.0, -1.75, -0.1]]
    system = (z, x, [[16.0, 0, 0], [0, 16.0, 0], [0, 0, 7.0]])
    kw = dict(pbc=(False, False, True), kpts=(1, 1, 5), scf=TIGHT)
    h = np.array(pm6_rs.periodic_hessian(*system, **kw)["hessian_hartree_per_bohr2"])
    w = pm6_rs.phonons_dfpt(*system, [[0, 0, 0]], **kw)["modes"][0]["frequencies_cm"]
    from ase.data import atomic_masses

    m = np.repeat(atomic_masses[z], 3)
    e = np.linalg.eigvalsh(h / np.sqrt(np.outer(m, m)))
    assert np.allclose(np.sign(e) * np.sqrt(np.abs(e)) * 5140.487, w, atol=1.0)


@pytest.mark.parametrize("z, x, mult", [([8, 1], [[0, 0, 0], [0, 0, 0.98]], 2), ([9], [[0, 0, 0]], 2),
                                        ([8, 8], [[0, 0, 0], [0, 0, 1.2]], 1)])
@pytest.mark.parametrize("smearing", [None, "none"])
def test_a_radical_in_a_box_is_the_radical(z, x, mult, smearing):
    """Half an electron in each of two degenerate levels was 2 to 5 eV too high."""
    alone = pm6_rs.single_point(z, x, multiplicity=mult)["energy_ev"]
    boxed = calc(z, x, np.eye(3) * 25.0, multiplicity=mult, smearing=smearing)
    assert boxed["energy_ev"] == pytest.approx(alone, abs=1e-3)
    assert boxed["electronic_entropy_ev"] == pytest.approx(0.0, abs=1e-9)
    assert boxed["sanity"] == []


def test_a_molecular_crystal_relaxes_past_the_cutoff_of_its_pairs():
    """One pair of atoms at 30 Bohr made a step of 2 meV, and the line search ended before it."""
    r = pm6_rs.relax_cell([6, 1, 7], np.array([[1.0, 1.0, 0.5], [1.05, 0.95, -0.55], [0.97, 1.04, 1.7]]),
                          np.diag([3.8, 3.9, 4.6]), max_iter=100)
    assert r["converged"]
    assert r["max_force_ev_per_angstrom"] < 2e-3


def test_one_cell_along_an_axis_has_no_acoustic_vibrations():
    """Rounding errors of 1e-6 cm^-1 went into the free energy as if they were frequencies."""
    x = [[0.0, 0.0, 0.0], [0.0, 0.0, 0.956]]
    r = pm6_rs.phonons([9, 1], x, np.eye(3) * 18.0, supercell=(1, 1, 1), scf=TIGHT)
    hot = r["frequencies_cm"][0][-1]
    kt = 8.617333262e-5 * r["temperature_k"]
    soft = [f for f in r["frequencies_cm"][0] if 0.01 < f < 100]
    expected = 0.5 * hot * 1.239841984e-4 + sum(
        0.5 * f * 1.239841984e-4 + kt * np.log(1 - np.exp(-f * 1.239841984e-4 / kt)) for f in soft
    )
    assert r["vibrational_free_energy_ev"] == pytest.approx(expected, abs=2e-3)


def test_divide_and_conquer_says_what_it_cannot_know():
    """C2F4 stretched by 10 % beside water: 4.3 eV too high, though a closed shell with a gap."""
    from ase.build import molecule

    atoms = molecule("C2F4")
    atoms.positions *= 1.1
    x = [atoms.positions]
    z = atoms.numbers.tolist()
    edge = atoms.positions[:, 0].max() + 3.5
    for i in range(3):
        z += [8, 1, 1]
        x.append(X + [edge + 3.2 * i, 0.2 * i, 0.3])
    r = pm6_rs.calculate(z, np.vstack(x), dc={})
    assert r["subsystems"] > 1
    assert "divided_state" in [s["check"] for s in r["sanity"]]


@pytest.mark.parametrize("z, r, charge, mult", [([3, 1], 1.6, 1, 2), ([4, 1], 1.4, 0, 4),
                                                ([9, 1], 1.2, 0, 3)])
def test_one_empty_spin_leaves_the_response_of_the_other(z, r, charge, mult):
    """With no beta electron, or no empty alpha orbital, only the static charges came back."""
    x = np.array([[0.0, 0.0, 0.0], [0.0, 0.0, r]])
    kw = dict(charge=charge, multiplicity=mult, scf=TIGHT)
    apt = np.array(pm6_rs.dipole_derivatives(z, x, **kw)["dipole_derivatives_e"]).reshape(6, 3)
    f = 1e-3
    for axis in (0, 2):
        field = [0.0, 0.0, 0.0]
        field[axis] = f
        up = pm6_rs.gradient(z, x, electric_field=field, **kw)["gradient_ev_per_angstrom"]
        down = pm6_rs.gradient(z, x, electric_field=[-v for v in field], **kw)[
            "gradient_ev_per_angstrom"]
        assert np.allclose(apt[:, axis], -(np.ravel(up) - np.ravel(down)) / (2 * f), atol=2e-4)


@pytest.mark.parametrize("edge, kpts", [(30.0, None), (15.0, (2, 2, 2)), (30.0, (1, 1, 1))])
def test_an_image_exactly_at_the_cutoff_is_no_neighbour_left_out(edge, kpts):
    """At 30 Bohr to the last digit the mesh passed and argon was 16 eV too low."""
    alone = pm6_rs.single_point([18], [[0, 0, 0]])["energy_ev"]
    cell = np.eye(3) * edge * 0.529177210903
    if kpts is None:
        assert calc([18], [[0, 0, 0]], cell)["energy_ev"] == pytest.approx(alone, abs=1e-4)
    else:
        with pytest.raises(ValueError, match="undersamples"):
            calc([18], [[0, 0, 0]], cell, kpts=kpts)


@pytest.mark.parametrize("z, x, mult, c, kpts", [
    ([8, 1], [[0, 0, 0], [0.9, 0, 0.1]], 2, 4.5, None),
    ([8, 1], [[0, 0, 0], [0.9, 0, 0.1]], 2, 4.5, (1, 1, 9)),
    ([7, 8], [[0, 0, 0], [1.12, 0, 0.1]], 2, 4.5, None),
    ([8], [[0, 0, 0]], 3, 4.5, None),
    ([17], [[0, 0, 0]], 2, 3.5, None),
])
def test_a_chain_of_radicals_is_near_the_radicals(z, x, mult, c, kpts):
    """Different orbitals of one level filled at different k-points: 1 to 2 eV too high."""
    alone = pm6_rs.single_point(z, x, multiplicity=mult)["energy_ev"]
    kw = dict(pbc=(False, False, True), multiplicity=mult, kpts=kpts)
    chain = calc(z, x, np.diag([15.0, 15.0, c]), **kw)["energy_ev"]
    assert chain == pytest.approx(alone, abs=0.1)
    moved = np.array(x, float) + [0.0, 0.0, c - 0.05]
    moved[:, 2] %= c
    # The half-filled orbital can point in two directions, some meV apart.
    assert calc(z, moved, np.diag([15.0, 15.0, c]), **kw)["energy_ev"] == pytest.approx(chain, abs=1e-2)


HF_CHAIN = ([9, 1, 9, 1], np.array([[0, 0, 0], [0.6, 0, 0.75], [1.2, 0, 2.2], [0.6, 0, 2.9]]))


@pytest.mark.parametrize("box", [15.0, 40.0])
def test_a_soft_chain_relaxes_whatever_the_vacuum(box):
    """The stress counts the vacuum: in a wide box any length passed for relaxed."""
    z, x = HF_CHAIN
    r = pm6_rs.relax_cell(z, x * [1, 1, 4.8 / 4.5], np.diag([box, box, 4.8]), relax="all",
                          pbc=(False, False, True), kpts=(1, 1, 6))
    assert r["converged"]
    assert r["energy_ev"] == pytest.approx(-970.5822, abs=5e-4)
    assert r["cell_angstrom"][2][2] == pytest.approx(3.81, abs=0.02)


def test_a_relaxing_cell_is_not_flattened_by_one_step():
    """One trial step took this layer to 0.3 % of its area, and the images filled the memory."""
    cell = [[4.4, 0, 0], [1.0, 4.3, 0], [0, 0, 18.0]]
    r = pm6_rs.relax_cell(WATER, X, cell, pbc=(True, True, False), relax="all", kpts=(5, 5, 1),
                          method="pm6-d3h4", max_iter=30)
    areas = [np.linalg.norm(np.cross(*np.array(s)[:2])) for s in [cell, r["cell_angstrom"]]]
    assert 0.2 < areas[1] / areas[0] < 1.0


def test_a_relaxation_of_ions_reports_the_stress():
    z, x = HF_CHAIN
    r = pm6_rs.relax_cell(z, x, np.diag([15.0, 15.0, 4.5]), pbc=(False, False, True), kpts=(1, 1, 6))
    assert r["max_stress_ev_per_angstrom3"] >= max(map(abs, r["stress_voigt_ev_per_angstrom3"])) > 0


def test_divide_and_conquer_refuses_a_metal_it_can_tell():
    """A piece of a metal has a gap, and sodium came out 0.1 eV per atom too low."""
    with pytest.raises(ValueError, match="needs a system with a gap"):
        calc([11], [[0, 0, 0]], np.diag([15, 15, 3.6]), pbc=(False, False, True),
             dc={"buffer_radius": 10.0})
    chain = calc([9, 1], [[0, 0, 0], [0, 0, 0.95]], np.diag([15, 15, 3.0]), pbc=(False, False, True),
                 dc={"buffer_radius": 10.0})
    assert "divided_state" in [s["check"] for s in chain["sanity"]]


def test_the_fermi_level_of_an_insulator_is_the_middle_of_its_gap():
    """It was any level in the gap, 10 eV apart for two meshes."""
    levels = [calc(WATER, X, np.eye(3) * 8.0, kpts=(n, n, n)) for n in (3, 4)]
    for r in levels:
        assert r["fermi_ev"] == pytest.approx(0.5 * (r["homo_ev"] + r["lumo_ev"]), abs=1e-6)


def test_an_odd_electron_in_a_box_is_pointed_out():
    cell = np.diag([15.0, 15.0, 9.0])
    x = [[0, 0, 0], [1.1, 0, 0.5], [-1.1, 0, 0.5]]
    r = calc([7, 8, 8], x, cell, pbc=(False, False, True))
    assert "odd_electrons" in [s["check"] for s in r["sanity"]]
    sodium = calc([11], [[0, 0, 0]], np.diag([15.0, 15.0, 3.6]), pbc=(False, False, True))
    assert "odd_electrons" not in [s["check"] for s in sodium["sanity"]]


def test_a_lower_state_that_was_found_is_not_dropped():
    """The run from the molecules had no time to converge, and 2.6 eV more came back as converged."""
    z, x = [7, 8, 7, 8], [[0, 0, 0], [0, 0, 1.15], [4, 0, 0], [4, 0, 1.15]]
    alone = pm6_rs.calculate(z, x, multiplicity=3)["energy_ev"]
    layer = pm6_rs.calculate(z, x, multiplicity=3, cell=np.diag([8.0, 4.4, 15.0]), pbc=(True, True, False))
    assert layer["energy_ev"] == pytest.approx(alone, abs=0.1)
    with pytest.raises(ValueError, match="eV below the one that did converge"):
        pm6_rs.calculate([22], [[0, 0, 0]], multiplicity=3, cell=np.diag([9.0, 18.0, 18.0]),
                         pbc=(True, False, False))


@pytest.mark.parametrize("z, x", [([1, 1], [[0, 0, 0], [1.2, 0, 0]]), ([1, 1], [[0, 0, 0], [2.4, 0, 0]])])
def test_a_stretched_bond_does_not_meet_its_image(z, x):
    """Longer than a bond, the pair did not count for the mesh: 0.5 eV too low in a box of 17 A."""
    alone = pm6_rs.single_point(z, x, reference="rhf", scf={"check_stability": False})["energy_ev"]
    cell = np.eye(3) * 17.0
    assert calc(z, x, cell)["energy_ev"] == pytest.approx(alone, abs=1e-3)
    with pytest.raises(ValueError, match="stretched bond"):
        calc(z, x, cell, kpts=(1, 1, 1))
    forced = calc(z, x, cell, kpts=(1, 1, 1), allow_undersampled_cell=True)
    assert forced["energy_ev"] < alone - 0.4


def test_a_level_shared_by_closed_shells_is_pointed_out():
    kw = dict(pbc=(False, False, True), kpts=(1, 1, 7), scf={})
    r = calc([8, 8], [[0, 0, 0], [0, 0, 1.21]], np.diag([15.0, 15.0, 5.0]), **kw)
    assert r["energy_ev"] > -576
    assert "shared_level" in [s["check"] for s in r["sanity"]]
    r = calc(WATER, X, np.diag([15.0, 15.0, 5.0]), **kw)
    assert r["sanity"] == []


def test_a_cell_that_outgrows_its_mesh_stops_there():
    """The missing sampling pulled the chain to 1.7 A and -998 eV."""
    z, x = HF_CHAIN
    r = pm6_rs.relax_cell(z, x * [1, 1, 5.0 / 4.5], np.diag([15.0, 15.0, 5.0]), relax="all",
                          pbc=(False, False, True), kpts=(1, 1, 4))
    assert not r["converged"] and r["kpts_needed"] is not None
    assert r["energy_ev"] > -972 and r["cell_angstrom"][2][2] > 3.3


def test_an_unfinished_relaxation_says_that_its_pairs_have_changed():
    cell = np.diag([4.0, 4.3, 4.6])
    r = pm6_rs.relax_cell(WATER, X, cell, max_iter=3)
    fresh = pm6_rs.calculate(WATER, r["positions_angstrom"], cell=cell)["energy_ev"]
    assert r["cutoff_shell_crossed"] == (abs(fresh - r["energy_ev"]) > 1e-6)


def test_a_conjugated_molecule_does_not_meet_its_image():
    """Its bond orders reach further than three bonds: C10H2 was 0.1 eV too low in a box of 20 A."""
    z = [6] * 10 + [1, 1]
    x = [[1.3 * i, 0, 0] for i in range(10)] + [[-1.06, 0, 0], [12.76, 0, 0]]
    alone = pm6_rs.single_point(z, x)["energy_ev"]
    assert calc(z, x, np.eye(3) * 20.0)["energy_ev"] == pytest.approx(alone, abs=6e-3)
    with pytest.raises(ValueError, match="conjugated"):
        calc(z, x, np.eye(3) * 20.0, kpts=(1, 1, 1))


def test_what_a_mesh_lets_through_does_not_depend_on_the_other_atoms():
    z, x = [1, 1], [[0, 0, 0], [4.5, 0, 0]]
    for i in range(6):
        z = z + WATER
        x = x + (X + [3.0 * i, 6.0, 0.0]).tolist()
    with pytest.raises(ValueError, match="undersamples"):
        calc(z, x, np.eye(3) * 19.5, kpts=(1, 1, 1))


def test_a_relaxation_checks_the_images_as_a_calculation_does():
    square = [[0, 0, 0], [1.8, 0, 0], [1.8, 1.8, 0], [0, 1.8, 0]]
    with pytest.raises(ValueError, match="undersamples"):
        pm6_rs.relax_cell([1] * 4, square, np.eye(3) * 17.0, kpts=(1, 1, 1))


def test_a_cell_relaxes_with_atoms_outside_it():
    """The test of the mesh stretched the cell and left the atoms: a contact became a bond."""
    c = 19.0
    results = []
    for shift in (0.0, c):
        x = [[0, 0, 0], [0, 0, 1.98], [0, 0, 5.18 + shift], [0, 0, 7.16 + shift]]
        r = pm6_rs.relax_cell([17] * 4, x, np.diag([18.0, 18.0, c]), pbc=(False, False, True), relax="all")
        assert r["converged"]
        results.append(r["energy_ev"])
    assert results[1] == pytest.approx(results[0], abs=2e-4)


def test_a_partner_halfway_to_its_own_image():
    """It has up to eight images that are equally near, and the mesh gives each the same density."""
    a = 17.0
    w = np.array([[0, 0, 0.119], [0, 0.763, -0.477], [0, -0.763, -0.477]])
    kw = dict(charge=1, multiplicity=2, scf={})
    dense = calc(WATER * 2, np.vstack([w, w + 0.49 * a]), np.eye(3) * a, kpts=(2, 2, 2), **kw)
    half = calc(WATER * 2, np.vstack([w, w + 0.5 * a]), np.eye(3) * a, **kw)
    assert half["energy_ev"] == pytest.approx(dense["energy_ev"], abs=2e-3)
    with pytest.raises(ValueError, match="undersamples"):
        calc([1, 1], [[0, 0, 0], [8.5] * 3], np.eye(3) * a, kpts=(1, 1, 1))


@pytest.mark.parametrize("spacing", [1.6, 2.0, 5.0])
def test_the_automatic_mesh_becomes_denser_where_it_has_to(spacing):
    got = calc([1], [[0, 0, 0]], np.diag([18, 18, spacing]), pbc=(False, False, True), forces=True)
    assert got["converged"] and got["fermi_ev"] is not None


def test_a_metal_with_whole_electrons_at_each_k_point_has_no_insulating_hessian():
    cell = [[4, 0, 0], [0, 15, 0], [0, 0, 15]]
    kw = dict(pbc=(True, False, False), kpts=(8, 1, 1))
    x = [[0, 0, 0], [1.92, 0.2, 0.1]]
    with pytest.raises(ValueError, match="metal"):
        pm6_rs.periodic_hessian([50, 50], x, cell, **kw)
    assert pm6_rs.phonons_dfpt([50, 50], x, cell, [[0, 0, 0]], **kw)["modes"][0]["converged"]


def test_the_phonons_of_a_supercell_check_the_images_too():
    with pytest.raises(ValueError, match="undersamples"):
        pm6_rs.phonons([1, 1], [[0, 0, 0], [0, 0, 3.0]], np.eye(3) * 17.5, supercell=(1, 1, 1))


def test_a_neutral_crystal_is_no_charged_cell():
    x = [[0, 0, 0], [2.82, 0, 0], [2.82, 2.82, 0], [0, 2.82, 0],
         [0, 2.82, 2.82], [2.82] * 3, [2.82, 0, 2.82], [0, 0, 2.82]]
    one, other = (calc([11, 17] * 4, x, np.eye(3) * 5.64, charged_cell=how, forces=False, scf={})
                  for how in ("none", "background"))
    assert one["energy_ev"] == pytest.approx(other["energy_ev"], abs=1e-6)


def test_a_charge_that_is_whole_but_for_rounding():
    got = calc(WATER, X, np.eye(3) * 18, charge=1e-9)
    assert got["sanity"] == []


def test_divide_and_conquer_reads_the_damping_of_the_scf():
    z = WATER * 8
    x = np.vstack([np.array(X) + [3.0 * i, 0, 0] for i in range(8)])
    n = [pm6_rs.calculate(z, x, dc={}, scf=scf)["iterations"] for scf in ({}, {"damping": 0.9})]
    assert n[1] > n[0]


def test_the_settings_of_the_response_reach_the_crystal():
    z, x = [9, 1], [[0, 0, 0], [0, 0, 0.95]]
    kw = dict(cell=np.diag([15, 15, 2.5]), pbc=(False, False, True), kpts=(1, 1, 8))
    kw["properties"] = ["polarizability"]
    assert pm6_rs.response_properties(z, x, **kw)["polarizability_bohr3"]
    with pytest.raises(ValueError, match="converge"):
        pm6_rs.response_properties(z, x, scf={"cphf_max_iterations": 1}, **kw)
