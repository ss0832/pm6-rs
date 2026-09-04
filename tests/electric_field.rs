// SPDX-License-Identifier: GPL-3.0-or-later
//! The uniform external electric field: energy, gradient, and the identity they rest on.
//!
//! # The MOPAC sign convention
//!
//! MOPAC's `FIELD=(a,b,c)` (V/Å) is the **negative** of the physical field. Measured on this
//! water geometry, `dE/dF_mopac = +µ` to six significant figures, while the physical convention
//! `φ(r) = −F·r` gives `dE/dF = −µ`. Every reference value below is therefore quoted with the
//! MOPAC triple that was actually run *and* the physical field it corresponds to.
//!
//! A comparison that passed the same numbers to both codes would still agree on `|ΔE|` for a
//! symmetric scan and on the polarizability, and would disagree only in the sign of the linear
//! term — which is exactly the kind of error a one-sided test does not see. Hence the two-sided
//! reference pair below.

use pm6_rs::constants::{ANGSTROM_TO_BOHR, BOHR_TO_ANGSTROM};
use pm6_rs::dc::{run_pm6_dc, DcOptions};
use pm6_rs::dipole;
use pm6_rs::gradient::{closed_form_gradient, numerical_gradient};
use pm6_rs::hessian::{analytic_hessian, numerical_hessian};
use pm6_rs::math::Vec3;
use pm6_rs::params::Pm6Parameters;
use pm6_rs::pbc::kscf::{run_pm6_kpoints, KpointOptions};
use pm6_rs::pbc::{Cell, KMesh};
use pm6_rs::scf::{run_pm6, Pm6Options};
use pm6_rs::system::Molecule;

const WATER: &str = "3\nwater\nO 0.0 0.0 0.0\nH 0.9584 0.0 0.0\nH -0.24 0.9278 0.0\n";
const CH3: &str =
    "4\nmethyl radical\nC 0.0 0.0 0.0\nH 0.0 1.078 0.0\nH 0.9336 -0.539 0.0\nH -0.9336 -0.539 0.0\n";

/// A field given in V/Å, in the internal V/Bohr.
fn field_v_per_bohr(v_per_angstrom: [f64; 3]) -> Vec3 {
    Vec3::new(v_per_angstrom[0], v_per_angstrom[1], v_per_angstrom[2]) * BOHR_TO_ANGSTROM
}

fn opts(field: Option<[f64; 3]>) -> Pm6Options {
    Pm6Options {
        electric_field: field.map(field_v_per_bohr),
        ..Pm6Options::default()
    }
}

fn water() -> Molecule {
    Molecule::from_xyz_str(WATER, 0.0).unwrap()
}

/// Heats of formation from MOPAC v23.2.5, `PM6 PRECISE 1SCF FIELD=(...)`.
///
/// `mopac_triple` is what was passed to MOPAC; `physical` is the field in this crate's
/// convention, i.e. the negation.
const MOPAC_FIELD_REFERENCE: [([f64; 3], [f64; 3], f64); 5] = [
    ([-0.02, 0.0, 0.0], [0.02, 0.0, 0.0], -54.3261005579),
    ([-0.01, 0.0, 0.0], [0.01, 0.0, 0.0], -54.2636944069),
    ([0.0, 0.0, 0.0], [0.0, 0.0, 0.0], -54.2013890600),
    ([0.01, 0.0, 0.0], [-0.01, 0.0, 0.0], -54.1391845850),
    ([0.02, 0.0, 0.0], [-0.02, 0.0, 0.0], -54.0770810498),
];

/// The field energy against MOPAC, on both sides of zero.
///
/// Both signs matter: with only one, a reversed convention would still look like agreement to
/// within the tolerance on `|ΔE|`.
#[test]
fn the_field_energy_matches_mopac() {
    let mol = water();
    let params = Pm6Parameters::standard().unwrap();
    for (mopac_triple, physical, reference) in MOPAC_FIELD_REFERENCE {
        let r = run_pm6(&mol, &params, &opts(Some(physical))).unwrap();
        assert!(r.converged);
        assert!(
            (r.heat_of_formation_kcal - reference).abs() < 5e-3,
            "MOPAC FIELD={mopac_triple:?} (physical {physical:?}): \
             pm6-rs {} vs MOPAC {reference} kcal/mol",
            r.heat_of_formation_kcal
        );
    }
}

/// `dE/dF = −µ`, by central difference against the analytic dipole.
///
/// This is the finite-difference half of the pair: it is limited by the SCF threshold and the
/// step, unlike the algebraic transpose identity checked in `dipole`'s own unit tests. Both are
/// needed — the transpose identity says the operator is right, this says it is *wired in* right,
/// including the nuclear term and its opposite sign.
#[test]
fn the_energy_derivative_in_the_field_is_minus_the_dipole() {
    let mol = water();
    let params = Pm6Parameters::standard().unwrap();
    let base = run_pm6(&mol, &params, &opts(None)).unwrap();
    let basis = pm6_rs::basis::Basis::build(&mol, &params).unwrap();
    let charges = dipole::net_charges(&mol, &params, &basis, &base.density).unwrap();
    let mu = dipole::dipole_au(&mol, &params, &basis, &base.density, &charges).unwrap();
    let mu = [mu.x, mu.y, mu.z];

    // Halving the step must quarter the error: the central difference is O(h²), and the
    // remaining term is the hyperpolarizability rather than a mistake. A single step could not
    // distinguish "converging to the right answer" from "close by luck".
    // Steps large enough that O(h²) truncation dominates: below ~2e-3 V/Å the error flattens on
    // the SCF convergence floor (~1.4e-7 at the default tolerance) and says nothing about the
    // derivative. The SCF is tightened here so that floor sits well below the smallest step.
    let tight = |f: [f64; 3]| Pm6Options {
        e_tol: 1.0e-13,
        p_tol: 1.0e-11,
        ..opts(Some(f))
    };
    let mut previous: Option<(f64, f64)> = None;
    let mut last = f64::INFINITY;
    for h in [8.0e-2, 4.0e-2, 2.0e-2] {
        let mut worst = 0.0f64;
        for axis in 0..3 {
            let mut plus = [0.0; 3];
            let mut minus = [0.0; 3];
            plus[axis] = h;
            minus[axis] = -h;
            let ep = run_pm6(&mol, &params, &tight(plus)).unwrap().total_ev;
            let em = run_pm6(&mol, &params, &tight(minus)).unwrap().total_ev;
            // eV per (V/Å) -> eV per (V/Bohr) is the same factor the field conversion uses.
            let de_df = (ep - em) / (2.0 * h) / BOHR_TO_ANGSTROM;
            worst = worst.max((de_df + mu[axis]).abs());
        }
        if let Some((prev_h, prev_err)) = previous {
            // Only meaningful while the truncation error dominates the SCF noise floor.
            if prev_err > 1.0e-8 {
                let ratio = prev_err / worst.max(f64::MIN_POSITIVE);
                let expected = (prev_h / h) * (prev_h / h);
                assert!(
                    ratio > 0.5 * expected,
                    "halving the step from {prev_h} to {h} cut the error by {ratio}x, \
                     not the ~{expected}x an O(h^2) central difference must give: \
                     {prev_err} -> {worst}"
                );
            }
        }
        previous = Some((h, worst));
        eprintln!("  field step {h:>8.0e} V/A: worst deviation {worst:.3e} e.Bohr");
        last = worst;
    }
    // The smallest step must also be accurate in absolute terms, not merely converging.
    assert!(
        last < 5.0e-5,
        "smallest-step deviation {last} e.Bohr between dE/dF and -mu"
    );
}

/// The analytic gradient in a field, against a full-SCF central difference.
///
/// `numerical_gradient` re-runs the SCF at each displaced geometry, so it carries the field
/// through the density as well as through the operator — which is what makes it an independent
/// check on `−q_A F` being the whole story.
#[test]
fn the_analytic_gradient_in_a_field_matches_finite_differences() {
    let mol = water();
    let params = Pm6Parameters::standard().unwrap();
    let o = opts(Some([0.5, -0.3, 0.2]));
    let analytic = closed_form_gradient(&mol, &params, &o).unwrap();
    let numeric = numerical_gradient(&mol, &params, &o, 1.0e-4).unwrap();
    let worst = analytic
        .gradient
        .iter()
        .zip(&numeric.gradient)
        .flat_map(|(a, b)| [(a.x - b.x).abs(), (a.y - b.y).abs(), (a.z - b.z).abs()])
        .fold(0.0_f64, f64::max);
    assert!(worst < 1.0e-5, "worst gradient deviation {worst} eV/Bohr");

    // And the field must actually matter: a test that passed with the field ignored would be
    // testing nothing. The field-free gradient differs by ~|q·F|, orders above the tolerance.
    let free = closed_form_gradient(&mol, &params, &opts(None)).unwrap();
    let shift = analytic
        .gradient
        .iter()
        .zip(&free.gradient)
        .flat_map(|(a, b)| [(a.x - b.x).abs(), (a.y - b.y).abs(), (a.z - b.z).abs()])
        .fold(0.0_f64, f64::max);
    assert!(
        shift > 1.0e-3,
        "the field changed the gradient by only {shift}"
    );
}

/// The analytic Hessian in a field, against a full-SCF finite difference.
///
/// This is the test that catches a dropped derivative-Fock term. The field's *fixed-density*
/// second derivative is identically zero, so an implementation that only put the field into
/// `h_core` — and forgot `∂h/∂R` in the CPHF right-hand side — still produces a Hessian, still
/// symmetric, still plausible, and wrong by the entire orbital-response contribution.
#[test]
fn the_analytic_hessian_in_a_field_matches_finite_differences() {
    let mol = water();
    let params = Pm6Parameters::standard().unwrap();
    // Large enough that the response term is well clear of the finite-difference noise floor.
    let o = opts(Some([1.0, -0.6, 0.4]));
    let analytic = analytic_hessian(&mol, &params, &o, 1.0e-3).unwrap();
    let numeric = numerical_hessian(&mol, &params, &o, 1.0e-3).unwrap();

    let n = analytic.rows;
    let worst = (0..n)
        .flat_map(|i| (0..n).map(move |j| (i, j)))
        .map(|(i, j)| (analytic[(i, j)] - numeric[(i, j)]).abs())
        .fold(0.0_f64, f64::max);
    assert!(worst < 5.0e-4, "worst Hessian deviation {worst} eV/Bohr^2");

    // The field must move the Hessian by far more than that tolerance, or the comparison above
    // would be satisfied by an implementation that ignored it.
    let free = analytic_hessian(&mol, &params, &opts(None), 1.0e-3).unwrap();
    let shift = (0..n)
        .flat_map(|i| (0..n).map(move |j| (i, j)))
        .map(|(i, j)| (analytic[(i, j)] - free[(i, j)]).abs())
        .fold(0.0_f64, f64::max);
    assert!(
        shift > 100.0 * worst,
        "the field changed the Hessian by {shift}, only {} x the agreement tolerance",
        shift / worst.max(f64::MIN_POSITIVE)
    );
}

/// The field's **fixed-density** energy is exactly linear in the nuclear coordinates.
///
/// That is the whole reason the field contributes nothing to the skeleton Hessian and reaches it
/// only through the CPHF right-hand side. At fixed `P` the field energy is
/// `−Σ_A q_A (F·R_A)` — linear in every `R_A` — so a second difference along any displacement
/// must vanish identically, not merely to a tolerance.
///
/// Stated directly rather than inferred from the Hessian agreeing with finite differences: that
/// agreement would also hold if the skeleton term were non-zero and the response term were wrong
/// by the opposite amount.
#[test]
fn the_fixed_density_field_energy_is_linear_in_the_nuclei() {
    use pm6_rs::basis::Basis;
    use pm6_rs::dipole::{add_field_to_core, field_core_energy};
    use pm6_rs::linalg::Matrix;

    let mol = water();
    let params = Pm6Parameters::standard().unwrap();
    let basis = Basis::build(&mol, &params).unwrap();
    // One frozen density, used at every displaced geometry — this is the *skeleton*.
    let density = run_pm6(&mol, &params, &opts(None)).unwrap().density;
    let field = field_v_per_bohr([1.0, -0.6, 0.4]);

    // The fixed-density field energy at a displaced geometry.
    let energy = |displaced: &Molecule| -> f64 {
        let mut h = Matrix::zeros(basis.nao, basis.nao);
        add_field_to_core(&mut h, displaced, &params, &basis, field).unwrap();
        let mut electronic = 0.0;
        for i in 0..basis.nao {
            for j in 0..basis.nao {
                electronic += density[(i, j)] * h[(i, j)];
            }
        }
        electronic + field_core_energy(displaced, &params, field).unwrap()
    };

    let shifted = |dof: usize, delta: f64| {
        let mut m = mol.clone();
        let (atom, axis) = (dof / 3, dof % 3);
        match axis {
            0 => m.atoms[atom].position.x += delta,
            1 => m.atoms[atom].position.y += delta,
            _ => m.atoms[atom].position.z += delta,
        }
        m
    };

    let e0 = energy(&mol);
    let h = 0.05; // Bohr — deliberately large; a linear function does not care.
    let mut worst = 0.0f64;
    for dof in 0..3 * mol.atoms.len() {
        let second = energy(&shifted(dof, h)) - 2.0 * e0 + energy(&shifted(dof, -h));
        worst = worst.max(second.abs());
    }
    // Round-off on a sum of ~10 eV terms, not a tolerance on physics.
    assert!(
        worst < 1.0e-12,
        "the fixed-density field energy curves by {worst} eV; it must be exactly linear"
    );
}

/// The same, open shell: the field reaches both spin channels' derivative Fock.
#[test]
fn the_uhf_hessian_in_a_field_matches_finite_differences() {
    let mol = Molecule::from_xyz_str(CH3, 0.0)
        .unwrap()
        .with_multiplicity(2);
    let params = Pm6Parameters::standard().unwrap();
    let o = Pm6Options {
        multiplicity: 2,
        ..opts(Some([1.0, 0.0, -0.5]))
    };
    let analytic = analytic_hessian(&mol, &params, &o, 1.0e-3).unwrap();
    let numeric = numerical_hessian(&mol, &params, &o, 1.0e-3).unwrap();
    let n = analytic.rows;
    let worst = (0..n)
        .flat_map(|i| (0..n).map(move |j| (i, j)))
        .map(|(i, j)| (analytic[(i, j)] - numeric[(i, j)]).abs())
        .fold(0.0_f64, f64::max);
    assert!(
        worst < 5.0e-4,
        "worst UHF Hessian deviation {worst} eV/Bohr^2"
    );
}

/// `electric_field: None` must take the untouched path.
///
/// Bit-identical, not merely close: the 0.1.2 acceptance criterion depends on the field being a
/// true opt-in, and an explicit zero field is the case most likely to add `0.0` somewhere and
/// perturb the last bit.
#[test]
fn no_field_is_bit_identical_to_a_zero_field() {
    let mol = water();
    let params = Pm6Parameters::standard().unwrap();
    let none = run_pm6(&mol, &params, &opts(None)).unwrap();
    let zero = run_pm6(&mol, &params, &opts(Some([0.0, 0.0, 0.0]))).unwrap();
    assert_eq!(none.total_ev, zero.total_ev);
    assert_eq!(none.heat_of_formation_kcal, zero.heat_of_formation_kcal);
    assert_eq!(none.dipole_debye.x, zero.dipole_debye.x);
}

/// Divide-and-conquer carries the field too, and by the same amount as the dense path.
///
/// Comparing the *field-induced shift* rather than the absolute energy isolates the new term
/// from divide-and-conquer's own truncation error, which is what makes a tight tolerance
/// meaningful here.
#[test]
fn divide_and_conquer_carries_the_field() {
    let mol = water();
    let params = Pm6Parameters::standard().unwrap();
    let dc = DcOptions::default();
    let field = Some([0.6, -0.2, 0.1]);

    let dense_shift = run_pm6(&mol, &params, &opts(field)).unwrap().total_ev
        - run_pm6(&mol, &params, &opts(None)).unwrap().total_ev;
    let dc_shift = run_pm6_dc(&mol, &params, &opts(field), &dc)
        .unwrap()
        .total_ev
        - run_pm6_dc(&mol, &params, &opts(None), &dc)
            .unwrap()
            .total_ev;

    assert!(
        dense_shift.abs() > 1.0e-3,
        "the field did nothing: {dense_shift}"
    );
    assert!(
        (dense_shift - dc_shift).abs() < 1.0e-6,
        "field shift: dense {dense_shift} vs divide-and-conquer {dc_shift} eV"
    );
}

/// A field on a periodic cell is refused, not ignored.
///
/// `E = −µ·F` has no periodic meaning — `µ` depends on the surface termination and `−F·r` is not
/// lattice-periodic — so the only honest answers are an error or the modern theory of
/// polarization. Returning a plausible number for a calculation nobody performed is the failure
/// mode this test exists to prevent.
#[test]
fn a_field_on_a_periodic_cell_is_refused() {
    let mol = water();
    let params = Pm6Parameters::standard().unwrap();
    // Past the 30 Bohr integral cutoff, so a Γ mesh is legitimate sampling here and the control
    // case below tests the field guard rather than the undersampling one.
    let cell = Cell::cubic(20.0 * ANGSTROM_TO_BOHR);
    let mut kopts = KpointOptions::new(KMesh::gamma());
    kopts.scf = opts(Some([0.5, 0.0, 0.0]));
    let err = run_pm6_kpoints(&mol, &params, &cell, &kopts).unwrap_err();
    let msg = err.to_string();
    assert!(
        msg.contains("molecular-only"),
        "expected a field refusal, got: {msg}"
    );

    // And without the field the same call must still work, so the guard is not just rejecting
    // everything.
    kopts.scf = opts(None);
    assert!(run_pm6_kpoints(&mol, &params, &cell, &kopts).is_ok());
}

/// A charged system's field energy is origin-dependent — physics, not a defect.
///
/// Documented rather than worked around, because "fixing" it by recentring would silently change
/// what the number means. The neutral molecule, by contrast, must be invariant.
#[test]
fn the_field_energy_is_origin_invariant_only_when_neutral() {
    let params = Pm6Parameters::standard().unwrap();
    // Translate by 3 Å along the field. Done on the parsed geometry rather than through an XYZ
    // round trip, so the shift is exact rather than however many digits were printed.
    const SHIFT_ANGSTROM: f64 = 3.0;
    let shifted = |charge: f64| {
        let mut mol = Molecule::from_xyz_str(WATER, charge).unwrap();
        for a in mol.atoms.iter_mut() {
            a.position += Vec3::new(SHIFT_ANGSTROM, 0.0, 0.0) * ANGSTROM_TO_BOHR;
        }
        mol
    };
    let field = Some([0.4, 0.0, 0.0]);

    let neutral_here = run_pm6(&water(), &params, &opts(field)).unwrap().total_ev;
    let neutral_there = run_pm6(&shifted(0.0), &params, &opts(field))
        .unwrap()
        .total_ev;
    assert!(
        (neutral_here - neutral_there).abs() < 1.0e-8,
        "a neutral molecule must not care where the origin is: {neutral_here} vs {neutral_there}"
    );

    // The cation shifts by exactly −q·F·Δx — the textbook origin dependence.
    let cation = |mol: &Molecule| {
        run_pm6(
            mol,
            &params,
            &Pm6Options {
                charge: 1.0,
                multiplicity: 2,
                ..opts(field)
            },
        )
        .unwrap()
        .total_ev
    };
    let cation_here = cation(
        &Molecule::from_xyz_str(WATER, 1.0)
            .unwrap()
            .with_multiplicity(2),
    );
    let cation_there = cation(&shifted(1.0).with_multiplicity(2));
    // −q·F·Δx with q = +1, in eV (V/Å × Å).
    let predicted = -(0.4 * SHIFT_ANGSTROM);
    assert!(
        (cation_there - cation_here - predicted).abs() < 1.0e-6,
        "cation origin shift {} vs predicted {predicted} eV",
        cation_there - cation_here
    );
}
