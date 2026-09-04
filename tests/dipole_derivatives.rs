// SPDX-License-Identifier: GPL-3.0-or-later
//! The atomic polar tensor, checked three independent ways.
//!
//! `∂µ/∂R` is a mixed second derivative, so it can be reached from either side. The analytic
//! route differentiates the *gradient* with respect to the field (three coupled-perturbed solves);
//! the two finite-difference routes differentiate the *dipole* with respect to the nuclei, and
//! the *gradient* with respect to the field, numerically. All three must agree, and they exercise
//! completely different code: the first the response solver, the second the SCF and the dipole
//! expression, the third the SCF and the analytic gradient.
//!
//! On top of that sits the charge sum rule, which holds for reasons independent of any of them.

use pm6_rs::constants::AU_DIPOLE_TO_DEBYE;
use pm6_rs::gradient::closed_form_gradient;
use pm6_rs::math::Vec3;
use pm6_rs::params::Pm6Parameters;
use pm6_rs::response::dipole_derivatives;
use pm6_rs::scf::{run_pm6, Pm6Options};
use pm6_rs::system::Molecule;

const WATER: &str = "3\nwater\nO 0.0 0.0 0.0\nH 0.9584 0.0 0.0\nH -0.24 0.9278 0.0\n";
const FORMALDEHYDE: &str =
    "4\nformaldehyde\nC 0.0 0.0 -0.529\nO 0.0 0.0 0.674\nH 0.0 0.9387 -1.117\nH 0.0 -0.9387 -1.117\n";

fn mol(xyz: &str) -> Molecule {
    Molecule::from_xyz_str(xyz, 0.0).unwrap()
}

/// The dipole in e·Bohr at a geometry displaced by `delta` Bohr along one coordinate.
fn dipole_at(base: &Molecule, params: &Pm6Parameters, dof: usize, delta: f64) -> Vec3 {
    let mut m = base.clone();
    let (atom, axis) = (dof / 3, dof % 3);
    match axis {
        0 => m.atoms[atom].position.x += delta,
        1 => m.atoms[atom].position.y += delta,
        _ => m.atoms[atom].position.z += delta,
    }
    let r = run_pm6(&m, params, &Pm6Options::default()).unwrap();
    r.dipole_debye * (1.0 / AU_DIPOLE_TO_DEBYE)
}

/// Route 1: against a central difference of the dipole over the nuclei.
#[test]
fn the_polar_tensor_matches_a_finite_difference_of_the_dipole() {
    for xyz in [WATER, FORMALDEHYDE] {
        let m = mol(xyz);
        let params = Pm6Parameters::standard().unwrap();
        let apt = dipole_derivatives(&m, &params, &Pm6Options::default()).unwrap();

        let h = 2.0e-3; // Bohr
        let mut worst = 0.0f64;
        for dof in 0..3 * m.atoms.len() {
            let plus = dipole_at(&m, &params, dof, h);
            let minus = dipole_at(&m, &params, dof, -h);
            let fd = (plus - minus) * (1.0 / (2.0 * h));
            for (alpha, fdv) in [fd.x, fd.y, fd.z].into_iter().enumerate() {
                worst = worst.max((apt.apt[dof][alpha] - fdv).abs());
            }
        }
        assert!(
            worst < 2.0e-5,
            "worst APT deviation vs FD dipole: {worst} e"
        );
    }
}

/// The **open-shell** tensor, against a finite difference of the dipole.
///
/// The unrestricted response is the coupled α/β one — the two channels talk through the Coulomb
/// term — and its relaxation weight is `2 Σ_σ` rather than the closed shell's `4`. Both are easy
/// to get wrong in a way that still produces a plausible tensor, so this checks against a route
/// that shares none of that machinery.
#[test]
fn the_open_shell_polar_tensor_matches_a_finite_difference() {
    const CH3: &str =
        "4\nmethyl radical\nC 0.0 0.0 0.0\nH 0.0 1.078 0.0\nH 0.9336 -0.539 0.0\nH -0.9336 -0.539 0.0\n";
    let m = Molecule::from_xyz_str(CH3, 0.0)
        .unwrap()
        .with_multiplicity(2);
    let params = Pm6Parameters::standard().unwrap();
    // The finite-difference reference must be converged far tighter than the difference it is
    // being asked to resolve; an open-shell SCF at the default threshold is not.
    let opts = Pm6Options {
        multiplicity: 2,
        e_tol: 1.0e-12,
        p_tol: 1.0e-11,
        ..Pm6Options::default()
    };
    let apt = dipole_derivatives(&m, &params, &opts).unwrap();

    let dipole_at = |dof: usize, delta: f64| -> Vec3 {
        let mut mol = m.clone();
        let (atom, axis) = (dof / 3, dof % 3);
        match axis {
            0 => mol.atoms[atom].position.x += delta,
            1 => mol.atoms[atom].position.y += delta,
            _ => mol.atoms[atom].position.z += delta,
        }
        let r = run_pm6(&mol, &params, &opts).unwrap();
        r.dipole_debye * (1.0 / AU_DIPOLE_TO_DEBYE)
    };

    let h = 2.0e-3;
    let mut worst = 0.0f64;
    for dof in 0..3 * m.atoms.len() {
        let fd = (dipole_at(dof, h) - dipole_at(dof, -h)) * (1.0 / (2.0 * h));
        for (alpha, v) in [fd.x, fd.y, fd.z].into_iter().enumerate() {
            worst = worst.max((apt.apt[dof][alpha] - v).abs());
        }
    }
    assert!(worst < 5.0e-5, "worst open-shell APT deviation: {worst} e");

    // And the sum rule, which a wrong spin weight would break.
    let residual = apt.charge_sum_rule_residual(0.0);
    assert!(
        residual < 1.0e-6,
        "open-shell charge sum rule residual {residual} e"
    );
}

/// Route 2: against a central difference of the **analytic gradient** in the field.
///
/// `∂µ_α/∂R_b = −∂²E/∂F_α∂R_b = −∂(dE/dR_b)/∂F_α`. This never evaluates a dipole at all, so a
/// sign or factor error shared between the dipole expression and the field operator — the one
/// class of mistake route 1 could not see, since both sides use the same operator — shows up here.
#[test]
fn the_polar_tensor_matches_a_field_derivative_of_the_gradient() {
    let m = mol(WATER);
    let params = Pm6Parameters::standard().unwrap();
    let apt = dipole_derivatives(&m, &params, &Pm6Options::default()).unwrap();

    // Two decades of step, printed rather than asserted at one value: an SCF-limited finite
    // difference has a noise floor that *rises* as the step shrinks, so a single step proves
    // nothing about which side of the balance it sits on.
    let mut best = f64::INFINITY;
    for h in [1.0e-3, 1.0e-2, 5.0e-2] {
        let mut worst = 0.0f64;
        for alpha in 0..3 {
            let field = |sign: f64| {
                let mut f = Vec3::zero();
                match alpha {
                    0 => f.x = sign * h,
                    1 => f.y = sign * h,
                    _ => f.z = sign * h,
                }
                Pm6Options {
                    // The gradient is differenced, so it must be converged far tighter than the
                    // difference it is being asked to resolve.
                    e_tol: 1.0e-12,
                    p_tol: 1.0e-11,
                    electric_field: Some(f),
                    ..Pm6Options::default()
                }
            };
            let gp = closed_form_gradient(&m, &params, &field(1.0))
                .unwrap()
                .gradient;
            let gm = closed_form_gradient(&m, &params, &field(-1.0))
                .unwrap()
                .gradient;
            for dof in 0..3 * m.atoms.len() {
                let (atom, axis) = (dof / 3, dof % 3);
                let dg = ([gp[atom].x, gp[atom].y, gp[atom].z][axis]
                    - [gm[atom].x, gm[atom].y, gm[atom].z][axis])
                    / (2.0 * h);
                worst = worst.max((apt.apt[dof][alpha] - (-dg)).abs());
            }
        }
        eprintln!("  field step {h:>8.0e} V/Bohr: worst APT deviation {worst:.3e} e");
        best = best.min(worst);
    }
    // Assert on the best step rather than a fixed one. The two error sources pull in opposite
    // directions — SCF noise divided by `h`, and O(h²) truncation from the hyperpolarizability —
    // so there is a minimum in between, and which step sits at it is a property of the SCF
    // threshold rather than of the physics being tested.
    assert!(best < 2.0e-5, "best-step APT deviation vs dG/dF: {best} e");
}

/// The charge sum rule `Σ_a APT_a = q_total · 1`.
///
/// Free, origin-independent, and true for reasons unrelated to how the tensor was assembled:
/// translating a neutral molecule rigidly cannot change its dipole. It catches a misplaced atom
/// index or a dropped relaxation term that both finite-difference routes might match if they
/// shared the same mistake.
#[test]
fn the_polar_tensor_obeys_the_charge_sum_rule() {
    for (xyz, charge) in [(WATER, 0.0), (FORMALDEHYDE, 0.0)] {
        let m = mol(xyz);
        let params = Pm6Parameters::standard().unwrap();
        let apt = dipole_derivatives(&m, &params, &Pm6Options::default()).unwrap();
        let residual = apt.charge_sum_rule_residual(charge);
        assert!(
            residual < 1.0e-6,
            "charge sum rule residual {residual} e for charge {charge}"
        );
    }
}

/// The relaxation term must be a large part of the answer.
///
/// Without it the tensor collapses to the static point charges, which is a different (and much
/// worse) physical model — and one that would still pass a sum-rule check. This asserts the
/// coupled-perturbed contribution is not quietly zero.
#[test]
fn orbital_relaxation_dominates_the_static_charge_model() {
    let m = mol(WATER);
    let params = Pm6Parameters::standard().unwrap();
    let apt = dipole_derivatives(&m, &params, &Pm6Options::default()).unwrap();

    let mut worst_relax = 0.0f64;
    for a in 0..m.atoms.len() {
        for beta in 0..3 {
            for alpha in 0..3 {
                let stat = if alpha == beta { apt.charges[a] } else { 0.0 };
                worst_relax = worst_relax.max((apt.apt[3 * a + beta][alpha] - stat).abs());
            }
        }
    }
    assert!(
        worst_relax > 0.05,
        "orbital relaxation contributes only {worst_relax} e; is the response term zero?"
    );
}
