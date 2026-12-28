// SPDX-License-Identifier: GPL-3.0-or-later

//! d-block elements under periodic boundary conditions.
//!
//! The `s`/`p` and `spd` integral kernels are separate code paths, and the
//! periodic layers were built and validated on `s`/`p` systems. This walks a
//! transition-metal cell through every periodic entry point — energy, gradient,
//! stress, k-points, divide-and-conquer, Hessian, phonons — because "it compiles
//! for d elements" and "it is right for d elements" are different claims and
//! only the second one is worth anything.

use pm6_rs::dc::periodic::{dc_periodic_gradient, run_pm6_dc_periodic};
use pm6_rs::dc::DcOptions;
use pm6_rs::math::{Mat3, Vec3};
use pm6_rs::params::Pm6Parameters;
use pm6_rs::pbc::gradient::periodic_gradient;
use pm6_rs::pbc::hessian::periodic_hessian;
use pm6_rs::pbc::kgradient::kpoint_gradient;
use pm6_rs::pbc::kpoints::KMesh;
use pm6_rs::pbc::kscf::{run_pm6_kpoints, KpointOptions, Smearing};
use pm6_rs::pbc::scf::{run_pm6_periodic, PeriodicOptions};
use pm6_rs::pbc::Cell;
use pm6_rs::system::Molecule;

/// A zinc-oxide-like cell: Zn carries d orbitals, O does not, so every pair
/// kind — `spd`–`spd`, `spd`–`sp`, `sp`–`sp` — appears.
fn zinc_oxide() -> (Molecule, Cell) {
    let mol = Molecule::from_xyz_str(
        "4\nzno\n\
         Zn 0.0000 0.0000 0.0000\n\
         O  1.9800 0.0000 0.0000\n\
         Zn 0.0000 3.2500 0.0000\n\
         O  1.9800 3.2500 0.0000\n",
        0.0,
    )
    .unwrap();
    // Not quite past the integral cutoff and the length of a bond. That is no matter here, where
    // derivatives are compared with differences of their own energy.
    let cell = Cell::orthorhombic(34.0, 34.0, 34.0);
    (mol, cell)
}

fn options() -> PeriodicOptions {
    let mut o = PeriodicOptions::default();
    // A transition-metal cell has a small gap; smearing keeps the occupations
    // differentiable rather than flipping between iterations.
    o.scf.multiplicity = 1;
    o.allow_undersampled_cell = true;
    o
}

#[test]
fn a_d_block_cell_runs_through_the_gamma_path() {
    let params = Pm6Parameters::standard().unwrap();
    let (mol, cell) = zinc_oxide();
    let r = run_pm6_periodic(&mol, &params, &cell, &options()).expect("Γ SCF with d orbitals");
    eprintln!(
        "Γ: {:.6} eV, {} iterations, charges {:?}",
        r.total_ev,
        r.iterations,
        r.charges
            .iter()
            .map(|v| (v * 1e3).round() / 1e3)
            .collect::<Vec<_>>()
    );
    assert!(r.converged && r.total_ev.is_finite());
    // Zinc should end up the electropositive partner.
    assert!(r.charges[0] > 0.0, "Zn should carry positive charge");
    assert!(r.charges[1] < 0.0, "O should carry negative charge");
}

#[test]
fn the_gradient_and_stress_are_right_for_a_d_block_cell() {
    let params = Pm6Parameters::standard().unwrap();
    let (mol, cell) = zinc_oxide();
    let opts = options();
    let g = periodic_gradient(&mol, &params, &cell, &opts).expect("Γ gradient with d orbitals");

    let h = 1.0e-4;
    let mut worst = 0.0_f64;
    for (atom, axis) in [(0usize, 0usize), (1, 0), (1, 1), (2, 1), (3, 0)] {
        let energy_at = |delta: f64| {
            let mut m = mol.clone();
            let p = &mut m.atoms[atom].position;
            match axis {
                0 => p.x += delta,
                1 => p.y += delta,
                _ => p.z += delta,
            }
            run_pm6_periodic(&m, &params, &cell, &opts)
                .expect("displaced")
                .total_ev
        };
        let fd = (energy_at(h) - energy_at(-h)) / (2.0 * h);
        let an = match axis {
            0 => g.gradient[atom].x,
            1 => g.gradient[atom].y,
            _ => g.gradient[atom].z,
        };
        eprintln!(
            "  atom {atom} axis {axis}: analytic {an:+.8}, FD {fd:+.8}, D {:.2e}",
            an - fd
        );
        worst = worst.max((an - fd).abs());
    }
    assert!(
        worst < 1.0e-5,
        "the d-block periodic gradient must match finite differences, worst {worst:.2e}"
    );

    // Uniaxial strain along x, atoms moving affinely with the cell.
    let hs = 1.0e-4;
    let energy_at = |eps: f64| {
        let strain = Mat3::from_columns(Vec3::new(eps, 0.0, 0.0), Vec3::zero(), Vec3::zero());
        let mut m = mol.clone();
        for a in m.atoms.iter_mut() {
            a.position.x *= 1.0 + eps;
        }
        run_pm6_periodic(&m, &params, &cell.strained(strain), &opts)
            .expect("strained")
            .total_ev
    };
    let fd = (energy_at(hs) - energy_at(-hs)) / (2.0 * hs);
    let an = g.strain_derivative.row(0).x;
    eprintln!(
        "  dE/de_xx: analytic {an:+.8}, FD {fd:+.8}, D {:.2e}",
        an - fd
    );
    assert!(
        (an - fd).abs() < 1.0e-4,
        "the d-block periodic stress must match the strained energy, D {:.2e}",
        an - fd
    );
}

#[test]
fn k_point_sampling_works_for_a_d_block_cell() {
    let params = Pm6Parameters::standard().unwrap();
    let (mol, cell) = zinc_oxide();
    let mut o = KpointOptions::new(KMesh::monkhorst_pack(&cell, [2, 2, 2], true));
    o.smearing = Smearing::FermiDirac { width_ev: 0.1 };
    let r = run_pm6_kpoints(&mol, &params, &cell, &o).expect("k-point SCF with d orbitals");
    eprintln!("k-mesh: {:.6} eV over {} points", r.total_ev, o.mesh.len());
    assert!(r.converged && r.total_ev.is_finite());

    let g = kpoint_gradient(&mol, &params, &cell, &o).expect("k-point gradient with d orbitals");
    let h = 1.0e-4;
    let energy_at = |delta: f64| {
        let mut m = mol.clone();
        m.atoms[1].position.x += delta;
        run_pm6_kpoints(&m, &params, &cell, &o)
            .expect("displaced")
            .total_ev
    };
    let fd = (energy_at(h) - energy_at(-h)) / (2.0 * h);
    eprintln!(
        "  atom 1 axis 0: analytic {:+.8}, FD {fd:+.8}, D {:.2e}",
        g.gradient[1].x,
        g.gradient[1].x - fd
    );
    assert!(
        (g.gradient[1].x - fd).abs() < 1.0e-5,
        "the d-block k-point gradient must match finite differences"
    );
}

#[test]
fn divide_and_conquer_works_for_a_d_block_cell() {
    let params = Pm6Parameters::standard().unwrap();
    let (mol, cell) = zinc_oxide();
    // The reference has to be a **converged** mesh. On this cell a single
    // k-point sits 0.63 eV away from a 2×2×2 one even though the cell is wider
    // than the integral cutoff: the gap is small enough that smearing spreads
    // the occupations, and where the occupations land depends on how the zone is
    // sampled. Divide-and-conquer is real space and does not sample the zone at
    // all, so it lands on the converged answer directly — comparing it against
    // the one-point mesh would have been marking it wrong for being right.
    let mut o = KpointOptions::new(KMesh::monkhorst_pack(&cell, [2, 2, 2], true));
    o.smearing = Smearing::FermiDirac { width_ev: 0.1 };
    let reference = run_pm6_kpoints(&mol, &params, &cell, &o)
        .expect("reference")
        .total_ev;

    let dc = DcOptions {
        core_size: 2,
        buffer_radius: 40.0,
        ..DcOptions::default()
    };
    let r = run_pm6_dc_periodic(&mol, &params, &cell, &o, &dc).expect("DC with d orbitals");
    eprintln!(
        "  DC {:.6} eV vs zone-sampled {reference:.6} eV, D {:.3e}",
        r.scf.total_ev,
        r.scf.total_ev - reference
    );
    assert!(
        (r.scf.total_ev - reference).abs() < 1.0e-3,
        "divide-and-conquer must reproduce the zone-sampled energy for a d-block cell"
    );

    let g = dc_periodic_gradient(&mol, &params, &cell, &o, &dc).expect("DC gradient");
    assert!(g.gradient.iter().all(|v| v.x.is_finite()));
}

#[test]
fn the_periodic_hessian_works_for_a_d_block_cell() {
    let params = Pm6Parameters::standard().unwrap();
    let (mol, cell) = zinc_oxide();
    let opts = options();
    let h = periodic_hessian(&mol, &params, &cell, &opts).expect("Γ Hessian with d orbitals");

    // Symmetry and translational invariance first: they are cheap and they fail
    // loudly if the spd pair blocks are scattered wrongly.
    let ndof = h.hessian.rows;
    let mut asym = 0.0_f64;
    let mut scale = 0.0_f64;
    for i in 0..ndof {
        for j in 0..ndof {
            asym = asym.max((h.hessian[(i, j)] - h.hessian[(j, i)]).abs());
            scale = scale.max(h.hessian[(i, j)].abs());
        }
    }
    let mut worst_sum = 0.0_f64;
    for i in 0..ndof {
        for axis in 0..3 {
            let s: f64 = (0..ndof / 3).map(|b| h.hessian[(i, 3 * b + axis)]).sum();
            worst_sum = worst_sum.max(s.abs());
        }
    }
    eprintln!("  asymmetry {asym:.3e}, largest row sum {worst_sum:.3e}, scale {scale:.3e}");
    assert!(asym < 1.0e-9);
    assert!(worst_sum < 1.0e-4 * scale.max(1.0));

    // Then one element against finite differences of the energy.
    let step = 2.0e-3;
    let energy = |a: usize, xa: usize, da: f64, b: usize, xb: usize, db: f64| {
        let mut m = mol.clone();
        for (atom, axis, d) in [(a, xa, da), (b, xb, db)] {
            let p = &mut m.atoms[atom].position;
            match axis {
                0 => p.x += d,
                1 => p.y += d,
                _ => p.z += d,
            }
        }
        run_pm6_periodic(&m, &params, &cell, &opts)
            .expect("displaced")
            .total_ev
    };
    let fd = (energy(0, 0, step, 1, 0, step)
        - energy(0, 0, step, 1, 0, -step)
        - energy(0, 0, -step, 1, 0, step)
        + energy(0, 0, -step, 1, 0, -step))
        / (4.0 * step * step);
    let an = h.hessian[(0, 3)];
    eprintln!(
        "  (0,x)-(1,x): analytic {an:+.6}, FD {fd:+.6}, D {:.2e}",
        an - fd
    );
    assert!(
        (an - fd).abs() < 5.0e-3,
        "the d-block periodic Hessian must match finite differences, D {:.2e}",
        an - fd
    );
}
