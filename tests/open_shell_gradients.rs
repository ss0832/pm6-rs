// SPDX-License-Identifier: GPL-3.0-or-later
//! Every periodic gradient is the derivative of the energy it reports — open shell included.
//!
//! # The bug this exists to keep out
//!
//! The NDDO exchange energy is `−Σ_σ P^σ·P^σ`. For a closed shell that collapses to `−½ P·P`
//! with the *total* density, and every periodic gradient in 0.2.0 was written in that closed-shell
//! form: [`pbc::gradient`], [`pbc::kgradient`], and through the latter the divide-and-conquer
//! path. Nothing gated it on the reference, so an unrestricted cell silently contracted the total
//! density where it needed the two spin channels.
//!
//! It fails *quietly*. The energy is right, the SCF converges, the gradient is smooth, the forces
//! point in sensible directions, and the geometry optimiser walks downhill. Measured on a doublet
//! H chain the analytic gradient sat 2.9e-5 eV/Bohr from the finite difference of its own energy
//! — against 6.9e-8 for the same test closed shell — and finite-differencing it again to build
//! phonons moved a soft mode by 7 cm⁻¹.
//!
//! # Why a finite difference is the right check here
//!
//! Comparing one analytic gradient against another shares whatever assumption both were written
//! under, which is exactly how this survived. Differencing the *energy* does not: the energy path
//! and the gradient path have no code in common past the density.
//!
//! The tolerance is set by the central-difference truncation and the SCF threshold, not by the
//! physics, so RHF and UHF are held to the *same* number — if one is genuinely harder than the
//! other, that is the finding.

use pm6_rs::math::Vec3;
use pm6_rs::params::Pm6Parameters;
use pm6_rs::pbc::Cell;
use pm6_rs::scf::{Pm6Options, Reference};
use pm6_rs::system::Molecule;

/// Four hydrogens, closed shell.
const CLOSED: &str =
    "4\nh4\nH 0.00 0.00 0.00\nH 0.74 0.00 0.00\nH 0.35 2.60 0.40\nH 0.95 2.90 0.10\n";
/// Three hydrogens: H₂ plus a radical, so `M_s = ½` and the spin channels genuinely differ.
const OPEN: &str = "3\nh3\nH 0.00 0.00 0.00\nH 0.74 0.00 0.00\nH 0.35 2.60 0.40\n";

/// A box past the 30 Bohr integral cutoff, so Γ-only sampling is valid on its own terms.
fn box_40() -> Cell {
    Cell::orthorhombic(40.0, 40.0, 40.0)
}

fn options(multiplicity: usize, reference: Reference) -> Pm6Options {
    let mut s = Pm6Options {
        multiplicity,
        reference,
        ..Default::default()
    };
    // Tight, so the finite difference is limited by truncation rather than by SCF noise.
    s.e_tol = 1.0e-13;
    s.max_scf = 500;
    s
}

/// Central difference of `energy` along x of atom 0, against the analytic value.
fn check(label: &str, mol: &Molecule, analytic: Vec3, energy: impl Fn(&Molecule) -> f64) {
    let h = 1.0e-4;
    let shift = |dx: f64| {
        let mut m = mol.clone();
        m.atoms[0].position.x += dx;
        energy(&m)
    };
    let fd = (shift(h) - shift(-h)) / (2.0 * h);
    let diff = (analytic.x - fd).abs();
    eprintln!(
        "{label:<34}: analytic {:.9}  FD {fd:.9}  diff {diff:.3e}",
        analytic.x
    );
    assert!(
        diff < 5.0e-7,
        "{label}: the analytic gradient is not the derivative of the energy \
         ({diff:.3e} eV/Bohr; analytic {:.9}, finite difference {fd:.9})",
        analytic.x
    );
}

/// The **molecular** gradient, both references.
///
/// The one derivative path that predates 0.2.0 and is validated against MOPAC, so it is the
/// control: if it also drifted for UHF the fault would be somewhere shared rather than in the
/// periodic layer. It does not.
///
/// closed_form_gradient, not nalytic_gradient — the latter is the finite-difference
/// *reference* path, which differences a fixed-density energy with an explicit step and adds no
/// classical corrections. Checking it against a finite difference would mostly measure its own
/// truncation, and for a corrected variant it would compare two different energies.
#[test]
fn the_molecular_gradient_differentiates_its_own_energy() {
    let params = Pm6Parameters::standard().unwrap();
    for (label, xyz, mult, reference) in [
        ("molecular RHF", CLOSED, 1, Reference::Rhf),
        ("molecular UHF (doublet)", OPEN, 2, Reference::Uhf),
    ] {
        let mol = Molecule::from_xyz_str(xyz, 0.0).unwrap();
        let o = options(mult, reference);
        let g = pm6_rs::gradient::closed_form_gradient(&mol, &params, &o).unwrap();
        check(label, &mol, g.gradient[0], |m| {
            pm6_rs::scf::run_pm6(m, &params, &o).unwrap().total_ev
        });
    }
}

/// Every correction variant, open shell.
///
/// The classical corrections are added on top of the SCF and have their own gradient path. A
/// closed-shell assumption there would be invisible in the PM6 tests above.
#[test]
fn the_corrected_gradients_differentiate_their_own_energy() {
    use pm6_rs::corrections::Variant;
    let params = Pm6Parameters::standard().unwrap();
    for variant in [Variant::Pm6D3, Variant::Pm6D3H4, Variant::Pm6D3H4X] {
        for (label, xyz, mult, reference) in [
            ("RHF", CLOSED, 1, Reference::Rhf),
            ("UHF (doublet)", OPEN, 2, Reference::Uhf),
        ] {
            let mol = Molecule::from_xyz_str(xyz, 0.0).unwrap();
            let mut o = options(mult, reference);
            o.variant = variant;
            let g = pm6_rs::gradient::closed_form_gradient(&mol, &params, &o).unwrap();
            check(&format!("{variant:?} {label}"), &mol, g.gradient[0], |m| {
                pm6_rs::scf::run_pm6(m, &params, &o).unwrap().total_ev
            });
        }
    }
}

/// The k-point sampled gradient, both references.
#[test]
fn the_kpoint_gradient_differentiates_its_own_energy() {
    use pm6_rs::pbc::kgradient::kpoint_gradient;
    use pm6_rs::pbc::kpoints::KMesh;
    use pm6_rs::pbc::kscf::{run_pm6_kpoints, KpointOptions};

    let params = Pm6Parameters::standard().unwrap();
    let cell = box_40();
    for (label, xyz, mult, reference) in [
        ("k-point RHF", CLOSED, 1, Reference::Rhf),
        ("k-point UHF (doublet)", OPEN, 2, Reference::Uhf),
    ] {
        let mol = Molecule::from_xyz_str(xyz, 0.0).unwrap();
        let mut o = KpointOptions::new(KMesh::monkhorst_pack(&cell, [1, 1, 1], true));
        o.scf = options(mult, reference);
        let g = kpoint_gradient(&mol, &params, &cell, &o).unwrap();
        check(label, &mol, g.gradient[0], |m| {
            run_pm6_kpoints(m, &params, &cell, &o).unwrap().total_ev
        });
    }
}

/// The Γ-point periodic gradient, both references.
#[test]
fn the_gamma_periodic_gradient_differentiates_its_own_energy() {
    use pm6_rs::pbc::gradient::periodic_gradient;
    use pm6_rs::pbc::scf::{run_pm6_periodic, PeriodicOptions};

    let params = Pm6Parameters::standard().unwrap();
    let cell = box_40();
    for (label, xyz, mult, reference) in [
        ("Gamma RHF", CLOSED, 1, Reference::Rhf),
        ("Gamma UHF (doublet)", OPEN, 2, Reference::Uhf),
    ] {
        let mol = Molecule::from_xyz_str(xyz, 0.0).unwrap();
        let o = PeriodicOptions {
            scf: options(mult, reference),
            ..Default::default()
        };
        let g = periodic_gradient(&mol, &params, &cell, &o).unwrap();
        check(label, &mol, g.gradient[0], |m| {
            run_pm6_periodic(m, &params, &cell, &o).unwrap().total_ev
        });
    }
}

/// The molecular divide-and-conquer gradient, both references.
///
/// It reuses the periodic pair gradient, so it inherited the same closed-shell exchange.
#[test]
fn the_divide_and_conquer_gradient_differentiates_its_own_energy() {
    use pm6_rs::dc::gradient::dc_gradient;
    use pm6_rs::dc::{run_pm6_dc, DcOptions};

    let params = Pm6Parameters::standard().unwrap();
    for (label, xyz, mult, reference) in [
        ("divide-and-conquer RHF", CLOSED, 1, Reference::Rhf),
        ("divide-and-conquer UHF (doublet)", OPEN, 2, Reference::Uhf),
    ] {
        let mol = Molecule::from_xyz_str(xyz, 0.0).unwrap();
        let dc = DcOptions::default();
        let scf = options(mult, reference);
        let g = dc_gradient(&mol, &params, &scf, &dc).unwrap();
        check(label, &mol, g.gradient[0], |m| {
            run_pm6_dc(m, &params, &scf, &dc).unwrap().total_ev
        });
    }
}
