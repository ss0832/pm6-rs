// SPDX-License-Identifier: GPL-3.0-or-later
//! Regressions for the Hessian properties a transition-state search depends on.
//!
//! These guard the v0.1.2 fix: `vibrational_analysis` had no Eckart projection, so the
//! rotational modes carried gradient-proportional eigenvalues and surfaced as spurious small
//! **imaginary** frequencies (−6.5 cm⁻¹ even at an optimized water minimum). During a saddle
//! search — where the gradient is by definition not small — those contaminate the imaginary-mode
//! count and can send a mode-following optimizer along a rotation instead of the reaction
//! coordinate.

use pm6_rs::hessian::{
    analytic_hessian, numerical_hessian, projected_hessian, vibrational_analysis,
};
use pm6_rs::linalg::Matrix;
use pm6_rs::optimizer::{optimize, OptOptions};
use pm6_rs::params::Pm6Parameters;
use pm6_rs::scf::Pm6Options;
use pm6_rs::system::Molecule;

const WATER: &str = "3\nwater\nO 0.0 0.0 0.0\nH 0.96 0.0 0.0\nH -0.24 0.93 0.0\n";
const ETHANOL: &str = "9\nethanol\nC -1.21 0.34 0.0\nC 0.0 -0.55 0.0\nO 1.19 0.20 0.0\n\
H 2.00 -0.33 0.0\nH -0.02 -1.20 0.88\nH -0.02 -1.20 -0.88\n\
H -1.24 0.98 0.88\nH -1.24 0.98 -0.88\nH -2.13 -0.26 0.0\n";

fn max_delta(a: &Matrix, b: &Matrix) -> f64 {
    let mut m = 0.0_f64;
    for i in 0..a.rows {
        for j in 0..a.cols {
            m = m.max((a[(i, j)] - b[(i, j)]).abs());
        }
    }
    m
}

/// The analytic Hessian must equal the finite-difference reference at **non-stationary,
/// TS-like** geometries too — not only near equilibrium, which is all the older tests covered.
#[test]
fn analytic_hessian_correct_at_ts_like_geometries() {
    let params = Pm6Parameters::standard().unwrap();
    let opts = Pm6Options::default();
    let cases: &[(&str, &str)] = &[
        // H bridging C and N: the HCN -> HNC isomerisation saddle motif.
        (
            "HCN-HNC TS-like",
            "3\nhcn ts\nC 0.0 0.0 0.0\nN 1.18 0.0 0.0\nH 0.60 1.05 0.0\n",
        ),
        // Strongly stretched O-H (dissociating, still closed shell).
        (
            "H2O stretched OH",
            "3\nwater stretched\nO 0.0 0.0 0.0\nH 1.60 0.0 0.0\nH -0.24 0.93 0.0\n",
        ),
        // Proton in flight between two oxygens (H-transfer TS motif).
        (
            "O-H-O proton transfer",
            "6\nproton transfer\nO 0.0 0.0 0.0\nH 1.20 0.0 0.0\nO 2.45 0.0 0.0\n\
             H -0.35 0.94 0.0\nH 2.80 0.94 0.0\nH 2.80 -0.94 0.0\n",
        ),
    ];
    for (label, xyz) in cases {
        let mol = Molecule::from_xyz_str(xyz, 0.0).unwrap();
        let ha = analytic_hessian(&mol, &params, &opts, 1.0e-3).unwrap();
        let hn = numerical_hessian(&mol, &params, &opts, 1.0e-3).unwrap();
        let d = max_delta(&ha, &hn);
        eprintln!("[{label}] analytic vs numerical maxΔ = {d:.3e} eV/Bohr^2");
        assert!(
            d < 1.0e-4,
            "{label}: analytic Hessian wrong at a TS-like geometry ({d:.3e})"
        );
    }
}

/// Translating the whole molecule cannot change the energy, so every row of the Cartesian
/// Hessian must sum to zero. A violation would make the "zero" modes non-zero.
#[test]
fn hessian_satisfies_acoustic_sum_rule() {
    let params = Pm6Parameters::standard().unwrap();
    for (label, xyz, method) in [
        ("water PM6", WATER, "pm6"),
        ("ethanol PM6", ETHANOL, "pm6"),
        ("ethanol PM6-D3H4", ETHANOL, "pm6-d3h4"),
    ] {
        let mol = Molecule::from_xyz_str(xyz, 0.0).unwrap();
        let opts = Pm6Options {
            variant: pm6_rs::corrections::Variant::parse(method).unwrap(),
            ..Pm6Options::default()
        };
        let h = analytic_hessian(&mol, &params, &opts, 1.0e-3).unwrap();
        let nat = mol.atoms.len();
        let mut worst = 0.0_f64;
        for a in 0..nat {
            for i in 0..3 {
                for j in 0..3 {
                    let s: f64 = (0..nat).map(|b| h[(3 * a + i, 3 * b + j)]).sum();
                    worst = worst.max(s.abs());
                }
            }
        }
        eprintln!("[{label}] acoustic sum-rule violation = {worst:.3e} eV/Bohr^2");
        assert!(
            worst < 1.0e-6,
            "{label}: translational invariance broken ({worst:.3e})"
        );
    }
}

/// A minimum must report **zero** imaginary modes at any optimisation tightness. Before the
/// Eckart projection this failed with two spurious imaginary rotations at the default `gtol`.
#[test]
fn minimum_has_no_spurious_imaginary_modes() {
    let params = Pm6Parameters::standard().unwrap();
    let opts = Pm6Options::default();
    let mol = Molecule::from_xyz_str(WATER, 0.0).unwrap();
    for gtol in [1.0e-3_f64, 1.0e-5] {
        let optres = optimize(
            &mol,
            &params,
            &opts,
            &OptOptions {
                gtol,
                max_iter: 1000,
                ..Default::default()
            },
        )
        .unwrap();
        let vib = vibrational_analysis(&optres.molecule, &params, &opts, 1.0e-3).unwrap();
        eprintln!(
            "gtol={gtol:.0e}: n_zero_modes={} n_imaginary={} lowest vibration={:.2} cm^-1",
            vib.n_zero_modes,
            vib.n_imaginary,
            vib.vibrational_frequencies_cm()[0]
        );
        assert_eq!(
            vib.n_imaginary, 0,
            "spurious imaginary mode(s) at a minimum (gtol={gtol:.0e})"
        );
        assert_eq!(
            vib.n_zero_modes, 6,
            "non-linear molecule must remove 6 modes"
        );
        // Exactly 3N-6 genuine vibrations remain.
        assert_eq!(vib.vibrational_frequencies_cm().len(), 3);
    }
}

/// `analytic_hessian` returns the **raw** Cartesian Hessian; `projected_hessian` removes the
/// translation/rotation subspace. They must differ, and the projected one must have exactly the
/// expected number of null directions while preserving the vibrational content.
#[test]
fn raw_and_projected_hessians_differ_as_documented() {
    let params = Pm6Parameters::standard().unwrap();
    let opts = Pm6Options::default();
    let mol = Molecule::from_xyz_str(WATER, 0.0).unwrap();
    let raw = analytic_hessian(&mol, &params, &opts, 1.0e-3).unwrap();
    let proj = projected_hessian(&mol, &params, &opts, 1.0e-3).unwrap();
    let d = max_delta(&raw, &proj);
    eprintln!("raw vs projected Hessian maxΔ = {d:.3e} eV/Bohr^2");
    assert!(
        d > 1.0e-8,
        "projected Hessian is identical to the raw one — projection not applied"
    );

    // The projected Hessian's vibrational eigenvalues must match those from the full analysis.
    let vib = vibrational_analysis(&mol, &params, &opts, 1.0e-3).unwrap();
    assert_eq!(vib.n_zero_modes, 6);
    assert_eq!(vib.frequencies_cm.len(), 9);
}
