// SPDX-License-Identifier: GPL-3.0-or-later
//! Transition-state (P-RFO) search validation.
//!
//! A converged first-order saddle point must have exactly **one** imaginary vibrational mode
//! after the Eckart projection, and its gradient must vanish. Both are checked against the
//! independent [`vibrational_analysis`] path.

use pm6_rs::gradient::closed_form_gradient;
use pm6_rs::hessian::vibrational_analysis;
use pm6_rs::params::Pm6Parameters;
use pm6_rs::saddle::{optimize_saddle, SaddleOptions};
use pm6_rs::scf::Pm6Options;
use pm6_rs::system::Molecule;

/// HCN → HNC isomerisation: the hydrogen migrates across the C≡N bond. The saddle point has the
/// H bridging C and N, and is the textbook 3-atom transition state.
const HCN_TS_GUESS: &str = "3\nhcn-hnc ts guess\nC 0.0 0.0 0.0\nN 1.18 0.0 0.0\nH 0.55 1.00 0.0\n";

#[test]
fn hcn_isomerisation_transition_state() {
    let params = Pm6Parameters::standard().unwrap();
    let opts = Pm6Options::default();
    let mol = Molecule::from_xyz_str(HCN_TS_GUESS, 0.0).unwrap();

    let sopt = SaddleOptions {
        max_iter: 200,
        gtol: 1.0e-4,
        ..SaddleOptions::default()
    };
    let res = optimize_saddle(&mol, &params, &opts, &sopt).unwrap();
    eprintln!(
        "P-RFO: converged={} iterations={} n_negative={} ΔHf={:.4} kcal/mol",
        res.converged, res.iterations, res.n_negative, res.scf.heat_of_formation_kcal
    );

    assert!(
        res.converged,
        "P-RFO did not converge in {} steps",
        res.iterations
    );

    // Gradient must actually vanish at the located structure.
    let g = closed_form_gradient(&res.molecule, &params, &opts).unwrap();
    eprintln!("residual |g|max = {:.3e} eV/Bohr", g.max_gradient);
    assert!(
        g.max_gradient < 5.0e-4,
        "not a stationary point: |g|max = {:.3e}",
        g.max_gradient
    );

    // Independent confirmation via the projected vibrational analysis.
    let vib = vibrational_analysis(&res.molecule, &params, &opts, 1.0e-3).unwrap();
    eprintln!(
        "frequencies (cm^-1): {:?}\n  n_zero_modes={} n_imaginary={}",
        vib.frequencies_cm
            .iter()
            .map(|f| format!("{f:.1}"))
            .collect::<Vec<_>>(),
        vib.n_zero_modes,
        vib.n_imaginary
    );
    assert_eq!(
        vib.n_imaginary, 1,
        "a transition state must have exactly one imaginary mode, got {}",
        vib.n_imaginary
    );
    assert!(vib.is_transition_state());
    // HCN is bent at this saddle, so all 6 translation/rotation modes are removed.
    assert_eq!(vib.n_zero_modes, 6);
}

#[test]
fn minimum_has_no_imaginary_modes() {
    // Control: the HCN minimum must report zero imaginary modes through the same machinery.
    let params = Pm6Parameters::standard().unwrap();
    let opts = Pm6Options::default();
    let mol = Molecule::from_xyz_str(
        "3\nhcn\nH 0.0 0.0 0.0\nC 1.07 0.0 0.0\nN 2.23 0.0 0.0\n",
        0.0,
    )
    .unwrap();
    let optres = pm6_rs::optimizer::optimize(
        &mol,
        &params,
        &opts,
        &pm6_rs::optimizer::OptOptions {
            gtol: 1.0e-5,
            max_iter: 500,
            ..Default::default()
        },
    )
    .unwrap();
    let vib = vibrational_analysis(&optres.molecule, &params, &opts, 1.0e-3).unwrap();
    eprintln!(
        "HCN minimum: n_zero_modes={} n_imaginary={} freqs={:?}",
        vib.n_zero_modes,
        vib.n_imaginary,
        vib.frequencies_cm
            .iter()
            .map(|f| format!("{f:.1}"))
            .collect::<Vec<_>>()
    );
    assert_eq!(vib.n_imaginary, 0, "a minimum must have no imaginary modes");
    // Linear HCN: only 5 translation/rotation modes exist.
    assert_eq!(vib.n_zero_modes, 5, "linear molecule must remove 5 modes");
}
