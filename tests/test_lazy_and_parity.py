# SPDX-License-Identifier: GPL-3.0-or-later
"""The expensive products are lazy, and every one of them is reachable from both surfaces.

Two claims that are easy to state in a docstring and easy to break in code, so they are
enforced here instead.

**Laziness.** A Hessian, an IR spectrum, a dipole-derivative tensor and a phonon
dispersion are each many times the cost of the energy they sit on. If any of them were
computed during a plain ``get_potential_energy()`` cycle, every geometry-optimizer and
MD step would silently pay for it — and it would not show up as a wrong number, only as
a calculator that is inexplicably slow. Reading the source is not enough to be sure: the
check here replaces each expensive entry point with something that raises, then runs a
full energy + forces + stress cycle. Anything that reaches for one of them fails loudly.

**Reachability.** ``pm6_rs.native`` and the ASE calculator are meant to expose the same
capabilities, differing only in units. That is a property of the pair, so it is tested on
the pair rather than assumed on each.
"""
import math

import numpy as np
import pytest
from ase import Atoms

from pm6_rs import native
from pm6_rs.ase import PM6

WATER = Atoms(
    "OH2",
    positions=[(0.0, 0.0, 0.1173), (0.0, 0.7572, -0.4692), (0.0, -0.7572, -0.4692)],
)

# The entry points that must never be touched by an energy/forces cycle, and what each
# would cost if it were: an analytic Hessian, three coupled-perturbed field solves, or a
# self-consistent response per q-point.
EXPENSIVE = (
    "hessian",
    "periodic_hessian",
    "frequencies",
    "ir_spectrum",
    "dipole_derivatives",
    "orbital_response",
    "phonons",
    "phonons_dfpt",
    "molden",
    "optimize",
    "optimize_transition_state",
)


@pytest.fixture
def tripwires(monkeypatch):
    """Make every expensive entry point explode, so touching one cannot pass silently."""
    touched = []

    def make(name):
        def boom(*args, **kwargs):
            touched.append(name)
            raise AssertionError(
                f"native.{name} was called during what should be a cheap cycle"
            )

        return boom

    for name in EXPENSIVE:
        monkeypatch.setattr(native, name, make(name), raising=True)
    return touched


def _periodic_water():
    a = WATER.copy()
    # Past the 30 Bohr integral cutoff, so a Gamma mesh is legitimate here.
    a.set_cell([18.0, 18.0, 18.0])
    a.set_pbc(True)
    return a


def test_an_energy_cycle_touches_nothing_expensive(tripwires):
    atoms = WATER.copy()
    atoms.calc = PM6()
    energy = atoms.get_potential_energy()
    assert math.isfinite(energy)


def test_a_forces_cycle_touches_nothing_expensive(tripwires):
    atoms = WATER.copy()
    atoms.calc = PM6()
    forces = atoms.get_forces()
    assert forces.shape == (3, 3)
    assert np.all(np.isfinite(forces))


def test_charges_and_dipole_come_free_with_the_energy(tripwires):
    """The dipole is an SCF byproduct, not a second calculation.

    It used to cost a whole extra SCF: ``calculate`` ran, then ``single_point`` ran again
    purely to fetch the dipole, doubling every optimizer and MD step. The tripwires here
    would not catch that regression — ``single_point`` is cheap-ish — so the point is
    pinned separately in ``test_ase_matches_native``; what this asserts is that neither
    quantity reaches for anything expensive.
    """
    atoms = WATER.copy()
    atoms.calc = PM6()
    charges = atoms.get_charges()
    dipole = atoms.get_dipole_moment()
    assert charges.shape == (3,)
    assert np.all(np.isfinite(dipole))
    assert abs(charges.sum()) < 1e-8


def test_a_periodic_energy_and_stress_cycle_touches_nothing_expensive(tripwires):
    atoms = _periodic_water()
    atoms.calc = PM6(kpts=(1, 1, 1))
    energy = atoms.get_potential_energy()
    stress = atoms.get_stress()
    assert math.isfinite(energy)
    assert stress.shape == (6,)


@pytest.mark.parametrize(
    "name",
    ["get_hessian", "get_frequencies", "get_ir_spectrum", "get_dipole_derivatives"],
)
def test_the_expensive_accessors_exist_and_are_opt_in(name):
    """Each is reachable, and only by being asked for by name."""
    atoms = WATER.copy()
    atoms.calc = PM6()
    assert hasattr(atoms.calc, name), f"PM6 calculator is missing {name}"
    # Not in the eagerly-computed set: asking for the energy must not populate it.
    atoms.get_potential_energy()
    assert "hessian" not in atoms.calc.results


# --------------------------------------------------------------------------- caching


@pytest.fixture
def counter(monkeypatch):
    """Count calls into the native layer, per entry point."""
    counts: dict[str, int] = {}

    def wrap(name):
        original = getattr(native, name)

        def counted(*args, **kwargs):
            counts[name] = counts.get(name, 0) + 1
            return original(*args, **kwargs)

        monkeypatch.setattr(native, name, counted, raising=True)

    for name in (
        "hessian",
        "frequencies",
        "ir_spectrum",
        "dipole_derivatives",
        "orbital_response",
        "orbitals",
        "molden",
        "phonons_dfpt",
    ):
        wrap(name)
    return counts


def test_a_derived_product_is_computed_once(counter):
    """Lazy is not the same guarantee as cached, and both are wanted.

    Only ``hessian`` used to reach ASE's ``results``; every other derived getter called
    straight through on each invocation, so asking twice cost twice. Nothing about that
    shows up as a wrong number — only as a calculator that is mysteriously slow.
    """
    atoms = WATER.copy()
    atoms.calc = PM6()
    for _ in range(3):
        atoms.calc.get_ir_spectrum(atoms)
        atoms.calc.get_dipole_derivatives(atoms)
        atoms.calc.get_orbitals(atoms)
        atoms.calc.get_molden(atoms)
    for name in ("ir_spectrum", "dipole_derivatives", "orbitals", "molden"):
        assert counter.get(name) == 1, (
            f"native.{name} ran {counter.get(name)} times for three identical requests"
        )


def test_frequencies_ride_on_a_cached_ir_spectrum(counter):
    """Both build the same analytic Hessian, so the second one must be free.

    ``ir_spectrum`` reports every key ``frequencies`` does — it used to discard
    ``eigenvalues``, ``n_imaginary`` and ``is_transition_state`` on the way out, which is
    the only reason the frequency list could not be served from it.
    """
    atoms = WATER.copy()
    atoms.calc = PM6()
    ir = atoms.calc.get_ir_spectrum(atoms)
    freqs = atoms.calc.get_frequencies(atoms)
    vib = atoms.calc.get_vibrations(atoms)

    assert counter.get("ir_spectrum") == 1
    assert counter.get("frequencies") is None, (
        "the frequency list should have come from the cached IR spectrum, but "
        f"native.frequencies ran {counter.get('frequencies')} times"
    )
    # And it is the same analysis, not merely a cheap one.
    assert np.allclose(freqs, np.asarray(ir["vibrational_frequencies_cm"]))
    for key in ("eigenvalues", "n_imaginary", "n_zero_modes", "is_transition_state"):
        assert key in vib, f"the shared vibrational analysis is missing {key}"


def test_the_cache_is_invalidated_when_the_system_moves(counter):
    """A stale cache is worse than none: it returns the previous geometry's answer.

    The key is the system's *contents* rather than ASE's ``system_changes``, because these
    getters accept an explicit ``atoms`` that need not be the one ASE last ran — so there
    is no invalidation signal to listen to.
    """
    atoms = WATER.copy()
    atoms.calc = PM6()
    first = atoms.calc.get_dipole_derivatives(atoms)
    moved = WATER.copy()
    moved.positions[1, 1] += 0.05
    second = atoms.calc.get_dipole_derivatives(moved)

    assert counter.get("dipole_derivatives") == 2, "a moved atom must invalidate the cache"
    assert not np.allclose(
        first["dipole_derivatives_e"], second["dipole_derivatives_e"]
    ), "the two geometries returned the same tensor, so the cache was not invalidated"


def test_the_cache_is_invalidated_by_a_settings_change(counter):
    """Same geometry, different calculator settings, different answer."""
    atoms = WATER.copy()
    calc = PM6()
    atoms.calc = calc
    calc.get_orbitals(atoms)
    calc.charge = 1
    calc.multiplicity = 2
    calc.get_orbitals(atoms)
    assert counter.get("orbitals") == 2, "a settings change must invalidate the cache"


def test_a_cached_result_cannot_be_corrupted_by_its_caller(counter):
    """Handing out the stored object would let one caller edit the next caller's answer."""
    atoms = WATER.copy()
    atoms.calc = PM6()
    first = atoms.calc.get_dipole_derivatives(atoms)
    first["dipole_derivatives_e"][:] = 12345.0
    second = atoms.calc.get_dipole_derivatives(atoms)
    assert counter.get("dipole_derivatives") == 1, "the second call should have been cached"
    assert not np.allclose(second["dipole_derivatives_e"], 12345.0), (
        "mutating a returned array corrupted the cache"
    )


# --------------------------------------------------------------------------- parity


def test_dipole_is_reachable_from_both():
    """Native reports it in Debye; ASE converts to e·Å. Same physical vector."""
    r = native.single_point([8, 1, 1], WATER.get_positions())
    assert "dipole_debye" in r

    atoms = WATER.copy()
    atoms.calc = PM6()
    ase_dipole = atoms.get_dipole_moment()  # e·Å

    debye_to_e_angstrom = 0.2081943
    expected = np.asarray(r["dipole_debye"]) * debye_to_e_angstrom
    assert np.allclose(ase_dipole, expected, atol=1e-9), (
        f"ASE dipole {ase_dipole} disagrees with native {expected}"
    )


def test_ir_spectrum_is_reachable_from_both():
    r = native.ir_spectrum([8, 1, 1], WATER.get_positions())
    atoms = WATER.copy()
    atoms.calc = PM6()
    a = atoms.calc.get_ir_spectrum(atoms)

    for key in ("frequencies_cm", "intensities_km_per_mol", "dipole_derivatives_e"):
        assert key in r, f"native.ir_spectrum is missing {key}"
        assert key in a, f"ASE get_ir_spectrum is missing {key}"

    assert np.allclose(
        np.asarray(r["frequencies_cm"]), np.asarray(a["frequencies_cm"]), atol=1e-6
    )
    assert np.allclose(
        np.asarray(r["intensities_km_per_mol"]),
        np.asarray(a["intensities_km_per_mol"]),
        atol=1e-6,
    )
    # Water has three modes, all IR active, and the intensities are not all zero.
    assert np.asarray(a["intensities_km_per_mol"]).max() > 1.0


def test_dipole_derivatives_are_reachable_from_both():
    r = native.dipole_derivatives([8, 1, 1], WATER.get_positions())
    atoms = WATER.copy()
    atoms.calc = PM6()
    a = atoms.calc.get_dipole_derivatives(atoms)
    assert np.allclose(
        np.asarray(r["dipole_derivatives_e"]),
        np.asarray(a["dipole_derivatives_e"]),
        atol=1e-9,
    )
    # The charge sum rule: rows of the atomic polar tensor sum to the total charge.
    apt = np.asarray(a["dipole_derivatives_e"]).reshape(3, 3, 3)
    total = apt.sum(axis=0)
    assert np.allclose(total, np.zeros((3, 3)), atol=1e-4), (
        f"the APT charge sum rule is broken: {total}"
    )


def test_molden_is_reachable_from_both():
    text = native.molden([8, 1, 1], WATER.get_positions())
    atoms = WATER.copy()
    atoms.calc = PM6()
    same = atoms.calc.get_molden(atoms)
    assert text == same
    # `[GTO]`, not `[STO]`: 0.2.6 made the STO-nG expansion of PM6's own Slater functions the
    # default block, because `[STO]` is read by Molden and ignored by Jmol and Avogadro, which
    # then show the geometry and no orbitals. `[STO]` is still reachable as `basis="sto"` and
    # is checked by `tests/molden_export.rs`.
    for section in ("[Atoms]", "[GTO]", "[MO]"):
        assert section in same, f"molden output is missing {section}"
    assert "[STO]" in native.molden(
        [8, 1, 1], WATER.get_positions(), basis="sto"
    ), "the compatibility basis is no longer reachable"


def test_molden_with_vibrations_is_reachable_from_both():
    atoms = WATER.copy()
    atoms.calc = PM6()
    text = atoms.calc.get_molden(atoms, vibrations=True)
    for section in ("[FREQ]", "[FR-NORM-COORD]"):
        assert section in text, f"molden vibrations output is missing {section}"


def test_dfpt_phonons_are_reachable_from_both():
    numbers = [1, 1]
    positions = [[0.0, 0.0, 0.0], [0.74, 0.0, 0.0]]
    cell = [[20.0, 0, 0], [0, 20.0, 0], [0, 0, 20.0]]
    qpoints = [[0.0, 0.0, 0.0], [0.5, 0.0, 0.0]]

    r = native.phonons_dfpt(
        numbers, positions, cell, qpoints, pbc=(True, False, False), kpts=[2, 1, 1]
    )

    atoms = Atoms("H2", positions=positions, cell=cell, pbc=(True, False, False))
    atoms.calc = PM6(kpts=(2, 1, 1))
    a = atoms.calc.get_phonons_dfpt(qpoints, atoms)

    assert len(r["modes"]) == len(a["modes"]) == 2
    for m, n in zip(r["modes"], a["modes"]):
        assert np.allclose(
            np.asarray(m["frequencies_cm"]), np.asarray(n["frequencies_cm"]), atol=1e-6
        )
        assert n["converged"], f"q = {n['q']} did not converge"


def test_the_sanity_report_reaches_python():
    """The guardrail layer is only useful if the surface most people use runs it."""
    r = native.single_point([8, 1, 1], WATER.get_positions())
    assert "sanity" in r, "single_point does not report the physical validity checks"
    assert r["sanity"] == [], f"a healthy water molecule raised {r['sanity']}"


def test_a_broken_geometry_is_reported_not_silently_solved():
    """Two atoms on top of each other is a suspicion, and `strict` makes it fatal."""
    positions = [(0.0, 0.0, 0.0), (0.0, 0.0, 0.0), (0.0, 0.0, 1.0)]

    # Coincident atoms make the two-centre integrals diverge, so the SCF itself fails. The
    # point is that the failure now says *why*, instead of reporting `error=NaN` and leaving
    # the caller to guess.
    with pytest.raises(ValueError, match="atoms 0 and 1"):
        native.single_point([1, 1, 1], positions, charge=1.0)

    # A merely close pair still solves, and is reported rather than refused.
    close = [(0.0, 0.0, 0.0), (0.0, 0.0, 0.2), (0.0, 0.0, 1.4)]
    r = native.single_point([1, 1, 1], close, charge=1.0)
    checks = [f["check"] for f in r["sanity"]]
    assert "atom_separation" in checks, f"expected a separation finding, got {r['sanity']}"
    with pytest.raises(ValueError):
        native.single_point([1, 1, 1], close, charge=1.0, strict=True)


def test_the_undersampling_override_is_reachable_from_both():
    """A guard with no escape hatch on the surface people use is one they patch around.

    ``allow_undersampled_cell`` existed on ``PeriodicOptions`` since 0.2.0 and on
    ``KpointOptions`` from this release, and neither was reachable from Python at all.
    """
    fh = Atoms("FH", positions=[(0, 0, 0), (0.95, 0, 0)], cell=[3.0, 3.0, 3.0], pbc=True)

    # The wording generalised in 0.2.6: the Gamma-only special case became "any mesh whose
    # Born-von Karman supercell fails to clear the integral cutoff", which is the same rule
    # stated for every mesh rather than only the coarsest one.
    with pytest.raises(ValueError, match="undersamples"):
        native.calculate(
            fh.get_atomic_numbers(),
            fh.get_positions(),
            cell=fh.get_cell().tolist(),
            pbc=(True, True, True),
            kpts=[1, 1, 1],
            smearing="fermi-dirac",
            smearing_width_ev=0.2,
        )

    forced = native.calculate(
        fh.get_atomic_numbers(),
        fh.get_positions(),
        cell=fh.get_cell().tolist(),
        pbc=(True, True, True),
        kpts=[1, 1, 1],
        smearing="fermi-dirac",
        smearing_width_ev=0.2,
        allow_undersampled_cell=True,
    )
    assert math.isfinite(forced["energy_ev"])

    # And through ASE, where it is a constructor argument.
    a = fh.copy()
    a.calc = PM6(kpts=(1, 1, 1), smearing="fermi-dirac", smearing_width_ev=0.2)
    # The wording generalised in 0.2.6: the Gamma-only special case became "any mesh whose
    # Born-von Karman supercell fails to clear the integral cutoff", which is the same rule
    # stated for every mesh rather than only the coarsest one.
    with pytest.raises(ValueError, match="undersamples"):
        a.get_potential_energy()

    b = fh.copy()
    b.calc = PM6(
        kpts=(1, 1, 1),
        smearing="fermi-dirac",
        smearing_width_ev=0.2,
        allow_undersampled_cell=True,
    )
    assert math.isfinite(b.get_potential_energy())


def test_orbitals_and_orbital_response_are_reachable_from_both():
    atoms = WATER.copy()
    atoms.calc = PM6()
    assert "mo_energies_ev" in atoms.calc.get_orbitals(atoms)
    assert "mo_energies_ev" in native.orbitals([8, 1, 1], WATER.get_positions())
    # The first-order orbital response is the expensive lazy one.
    r = native.orbital_response([8, 1, 1], WATER.get_positions())
    for key in ("u", "n_occupied", "n_virtual", "mo_energies_ev"):
        assert key in r, f"native.orbital_response is missing {key}"
