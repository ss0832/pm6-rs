# SPDX-License-Identifier: GPL-3.0-or-later
"""The stability analysis, through the Python surface.

The physics is tested on the Rust side (``tests/stability.rs`` and the finite-difference
checks in ``src/hessian.rs``). What is left for here is the part only Python can get wrong:
that the arguments reach the native call, that the keys exist and carry the values the Rust
tests measured, and that nothing runs the analysis unless asked.
"""

import pytest

pm6_rs = pytest.importorskip("pm6_rs")

# Square H4: the plain iteration converges to a saddle, which the search that a calculation
# makes by default leaves. Numbers below are the Rust-side values.
PLAIN = {"check_stability": False}
H4 = ([1, 1, 1, 1], [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [1.0, 1.0, 0.0], [0.0, 1.0, 0.0]])
WATER = ([8, 1, 1], [[0.0, 0.0, 0.0], [0.9584, 0.0, 0.0], [-0.24, 0.9278, 0.0]])
METHYL = (
    [6, 1, 1, 1],
    [[0.0, 0.0, 0.0], [0.0, 1.078, 0.0], [0.9336, -0.539, 0.0], [-0.9336, -0.539, 0.0]],
)

KEYS = {
    "curvature_ev",
    "stable",
    "converged",
    "iterations",
    "follows",
    "lowered_ev",
    "energy_ev",
    "heat_of_formation_kcal",
    "charges",
    "unrestricted",
}


def test_a_minimum_is_reported_as_stable():
    r = pm6_rs.stability(*WATER)
    assert KEYS <= set(r)
    assert r["stable"] is True
    assert r["converged"] is True
    assert r["curvature_ev"] > 0.0
    assert r["follows"] == 0
    assert r["lowered_ev"] == 0.0


def test_a_saddle_is_reported_as_one():
    r = pm6_rs.stability(*H4, scf=PLAIN)
    assert r["stable"] is False
    assert r["curvature_ev"] < 0.0
    # The Rust test measures -4.636197 eV at this geometry.
    assert r["curvature_ev"] == pytest.approx(-4.636197, abs=1e-4)


def test_the_default_calculation_leaves_the_saddle_by_itself():
    r = pm6_rs.stability(*H4)
    assert r["stable"] is True
    lower = pm6_rs.stability(*H4, scf=PLAIN, follow=True)
    assert r["energy_ev"] <= lower["energy_ev"] + 1e-6
    assert pm6_rs.single_point(*H4)["energy_ev"] == pytest.approx(r["energy_ev"], abs=1e-9)
    assert pm6_rs.single_point(*H4)["stable"] is True


def test_following_the_instability_finds_a_lower_stable_solution():
    plain = pm6_rs.stability(*H4, scf=PLAIN)
    fixed = pm6_rs.stability(*H4, scf=PLAIN, follow=True)

    assert fixed["follows"] >= 1
    assert fixed["stable"] is True
    assert fixed["curvature_ev"] > 0.0
    assert fixed["energy_ev"] < plain["energy_ev"]
    assert fixed["lowered_ev"] == pytest.approx(
        plain["energy_ev"] - fixed["energy_ev"], abs=1e-9
    )


def test_an_open_shell_goes_through_the_unrestricted_operator():
    r = pm6_rs.stability(*METHYL, multiplicity=2)
    assert r["unrestricted"] is True
    assert r["stable"] is True


def test_the_settings_reach_the_solver():
    """A threshold above the curvature must flip the verdict.

    If ``negative_threshold`` were dropped on the way through, this would still come back
    stable and the test would pass for the wrong reason -- so it is asserted against a value
    chosen to straddle water's curvature.
    """
    curvature = pm6_rs.stability(*WATER)["curvature_ev"]
    loose = pm6_rs.stability(*WATER, negative_threshold=-(curvature + 1.0))
    assert loose["stable"] is False, "negative_threshold did not reach the solver"


H2_STRETCHED = ([1, 1], [[0.0, 0.0, 0.0], [0.0, 0.0, 2.4]])


def test_the_external_channel_is_not_run_unless_asked():
    r = pm6_rs.stability(*H2_STRETCHED)
    assert "triplet_curvature_ev" not in r
    assert r["switched_to_uhf"] is False


def test_a_stretched_bond_is_triplet_unstable_but_singlet_stable():
    r = pm6_rs.stability(*H2_STRETCHED, external=True)
    assert r["stable"] is True, "there is no lower closed-shell solution here"
    assert r["triplet_stable"] is False
    assert r["triplet_curvature_ev"] < 0.0


def test_the_external_follow_switches_to_uhf_and_warns():
    plain = pm6_rs.stability(*H2_STRETCHED)
    r = pm6_rs.stability(*H2_STRETCHED, follow=True, external=True)

    assert r["switched_to_uhf"] is True
    assert r["unrestricted"] is True
    assert r["energy_ev"] < plain["energy_ev"]
    assert any("unrestricted" in w for w in r["warnings"]), r["warnings"]
    # A broken-symmetry singlet is contaminated by construction; that is the point of it.
    assert r["spin_squared"] > 0.1
    assert r["spin_squared_exact"] == 0.0
    assert r["spin_contamination"] == pytest.approx(r["spin_squared"], abs=1e-12)


def test_spin_squared_is_reported_for_an_open_shell_only():
    radical = pm6_rs.single_point(*METHYL, multiplicity=2)
    assert radical["spin_squared"] == pytest.approx(0.75, abs=0.05)
    assert radical["spin_squared_exact"] == pytest.approx(0.75, abs=1e-12)

    closed = pm6_rs.single_point(*WATER)
    assert "spin_squared" not in closed, "a closed shell has no contamination to report"


def test_the_ase_calculator_exposes_the_analysis():
    ase = pytest.importorskip("ase")
    from pm6_rs.ase import PM6

    atoms = ase.Atoms("H4", positions=H4[1])
    atoms.calc = PM6(scf=PLAIN)
    assert atoms.calc.get_stability(atoms)["stable"] is False
    fixed = atoms.calc.get_stability(atoms, follow=True)
    assert fixed["stable"] is True
    assert fixed["follows"] >= 1


def test_the_ase_calculator_refuses_a_periodic_cell():
    ase = pytest.importorskip("ase")
    from pm6_rs.ase import PM6

    atoms = ase.Atoms("H2", positions=[[0, 0, 0], [0, 0, 1.0]], cell=[6, 6, 6], pbc=True)
    atoms.calc = PM6()
    with pytest.raises(NotImplementedError):
        atoms.calc.get_stability(atoms)


def test_the_optimizer_runs_no_checks_by_default():
    r = pm6_rs.optimize(*WATER)
    assert "stability_stable" not in r
    assert "stability_curvature_ev" not in r


def test_the_optimizer_reports_when_asked():
    r = pm6_rs.optimize(*WATER, stability_every=2)
    assert r["converged"] is True
    assert r["stability_stable"] is True
    assert r["stability_curvature_ev"] > 0.0
    assert r["stability_unstable_checks"] == 0
