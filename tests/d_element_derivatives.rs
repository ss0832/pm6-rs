// SPDX-License-Identifier: GPL-3.0-or-later
//! Analytic derivatives for elements that carry a d shell, against finite differences.
//!
//! PM6 gives d orbitals to Si, P, S, Cl, Br, I, Zn, Cd, Hg and the transition metals — a large
//! part of the periodic table and most of the interesting crystals. The derivative code for
//! them was covered by the oracle (energies, gradients, dipoles) and by nothing that
//! differentiates *twice*, which is how 0.2.6 came to find a disagreement in the perturbation
//! theory's `bare_perturbation` on a d element and had to ask how far it reached.
//!
//! These tests answer that. The reference is a central difference of the analytic gradient,
//! which is itself pinned against MOPAC — so the differentiated quantity is validated and only
//! the outer derivative is numerical.

use pm6_rs::{analytic_hessian, closed_form_gradient, scf::Pm6Options, Molecule};

/// Central differences of the analytic gradient, `3N × 3N`, in eV/Bohr².
fn numerical_hessian(mol: &Molecule, options: &Pm6Options, step: f64) -> Vec<Vec<f64>> {
    let params = pm6_rs::params::Pm6Parameters::standard().unwrap();
    let nat = mol.atoms.len();
    let ndof = 3 * nat;
    let mut h = vec![vec![0.0; ndof]; ndof];
    for c in 0..nat {
        for axis in 0..3 {
            let mut sides = Vec::with_capacity(2);
            for sign in [1.0_f64, -1.0] {
                let mut m = mol.clone();
                let p = &mut m.atoms[c].position;
                match axis {
                    0 => p.x += sign * step,
                    1 => p.y += sign * step,
                    _ => p.z += sign * step,
                }
                sides.push(closed_form_gradient(&m, &params, options).unwrap().gradient);
            }
            for d in 0..nat {
                let diff = (sides[0][d] - sides[1][d]) * (1.0 / (2.0 * step));
                h[3 * d][3 * c + axis] = diff.x;
                h[3 * d + 1][3 * c + axis] = diff.y;
                h[3 * d + 2][3 * c + axis] = diff.z;
            }
        }
    }
    h
}

fn check(name: &str, xyz: &str) {
    let params = pm6_rs::params::Pm6Parameters::standard().unwrap();
    let mol = Molecule::from_xyz_str(xyz, 0.0).unwrap();
    // The same tightening `analytic_hessian` applies internally, so the finite difference is
    // taken on the density the analytic side actually used rather than a looser one.
    let mut options = Pm6Options::default();
    options.e_tol = options.e_tol.min(1.0e-12);
    options.p_tol = options.p_tol.min(1.0e-11);
    let analytic = analytic_hessian(&mol, &params, &options, 1.0e-4).unwrap();
    let numeric = numerical_hessian(&mol, &options, 1.0e-4);

    let n = 3 * mol.atoms.len();
    let (mut worst, mut scale, mut at) = (0.0_f64, 0.0_f64, (0usize, 0usize));
    for i in 0..n {
        for j in 0..n {
            scale = scale.max(numeric[i][j].abs());
            let d = (analytic[(i, j)] - numeric[i][j]).abs();
            if d > worst {
                worst = d;
                at = (i, j);
            }
        }
    }
    eprintln!(
        "{name}: analytic vs finite-difference Hessian {worst:.3e} of {scale:.3e} eV/Bohr², \
         worst at ({}, {})",
        at.0, at.1
    );
    assert!(
        scale > 1.0,
        "{name}: the reference Hessian is only {scale:.3e} eV/Bohr², too small to test against"
    );
    // A 1e-4 central difference of an SCF gradient carries roughly 1e-6 relative noise.
    assert!(
        worst < 1.0e-4 * scale,
        "{name}: the analytic Hessian differs from finite differences of the analytic gradient \
         by {worst:.3e} eV/Bohr² (element {}, {}) on a matrix of size {scale:.3e}",
        at.0,
        at.1
    );
}

#[test]
fn a_second_row_molecule_without_a_d_shell_is_the_control() {
    check(
        "H2O ",
        "3\nwater\nO 0.0 0.0 0.0\nH 0.9584 0.0 0.0\nH -0.24 0.9278 0.0\n",
    );
}

#[test]
fn the_analytic_hessian_of_a_sulfur_molecule_matches_finite_differences() {
    check(
        "H2S ",
        "3\nh2s\nS 0.0 0.0 0.103\nH 0.0 0.974 -0.823\nH 0.0 -0.974 -0.823\n",
    );
}

#[test]
fn the_analytic_hessian_of_a_chlorine_molecule_matches_finite_differences() {
    check(
        "CH3Cl",
        "5\nchloromethane\nC 0.0 0.0 0.0\nCl 0.0 0.0 1.78\n\
         H 1.03 0.0 -0.36\nH -0.51 0.89 -0.36\nH -0.51 -0.89 -0.36\n",
    );
}

/// A transition metal, off the `z` axis so the generic-frame rotation is not the thing tested.
#[test]
fn the_analytic_hessian_of_a_zinc_molecule_matches_finite_differences() {
    check(
        "ZnCl2",
        "3\nzncl2 bent\nZn 0.0 0.0 0.0\nCl 2.07 0.0 0.3\nCl -2.07 0.0 0.3\n",
    );
}
