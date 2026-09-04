// SPDX-License-Identifier: GPL-3.0-or-later

//! The periodic analytic Hessian, against finite differences of the periodic
//! energy.
//!
//! A Hessian has two halves and they fail differently. The **skeleton** — the
//! fixed-density second derivative of the integrals — is wrong in a way that
//! shows up everywhere at once. The **response** — the coupled-perturbed term
//! that lets the orbitals relax — is wrong in a way that shows up only where the
//! density actually moves, so a test on a rigid, symmetric system can miss it
//! entirely. Both are checked here, and the response is checked by the size of
//! the correction it makes rather than only by the total.

use pm6_rs::math::Vec3;
use pm6_rs::params::Pm6Parameters;
use pm6_rs::pbc::hessian::periodic_hessian;
use pm6_rs::pbc::scf::{run_pm6_periodic, PeriodicOptions};
use pm6_rs::pbc::Cell;
use pm6_rs::system::{Atom, Molecule};

const ANG: f64 = 1.0 / 0.529_177_210_903;

/// A chain of hydrogen fluoride units along `x`, in a cell long enough that no
/// image lies inside the integral cutoff — which is what makes Γ-only sampling
/// valid rather than merely convenient.
fn hf_chain(n: usize, spacing: f64) -> (Molecule, Cell) {
    let mut atoms = Vec::new();
    for i in 0..n {
        let x = i as f64 * spacing * ANG;
        atoms.push(Atom {
            z: 9,
            position: Vec3::new(x, 0.0, 0.0),
        });
        atoms.push(Atom {
            z: 1,
            position: Vec3::new(x + 0.95 * ANG, 0.0, 0.0),
        });
    }
    let cell =
        Cell::orthorhombic(n as f64 * spacing * ANG, 400.0, 400.0).with_pbc([true, false, false]);
    (Molecule::new(atoms), cell)
}

/// A water molecule in a 3D cell — polar, low symmetry, and with every atom free
/// to relax, so the orbital response is not incidental.
fn water_crystal() -> (Molecule, Cell) {
    let mol = Molecule::from_xyz_str(
        "3\nwater\nO 0.0000 0.0000 0.0000\nH 0.9584 0.0000 0.0000\nH -0.2400 0.9273 0.0000\n",
        0.0,
    )
    .unwrap();
    // 34 Bohr on a side: past the 30 Bohr integral cutoff, so no image lies
    // inside it and Gamma-only sampling is valid rather than merely cheap.
    (mol, Cell::orthorhombic(34.0, 34.0, 34.0))
}

/// Numerical Hessian by central differences of the periodic **energy**.
///
/// Deliberately not of the analytic gradient: differencing the gradient would
/// share the gradient's machinery with the quantity under test, so a shared
/// mistake would cancel. Differencing the energy shares nothing but the SCF.
fn numerical_hessian(
    mol: &Molecule,
    params: &Pm6Parameters,
    cell: &Cell,
    opts: &PeriodicOptions,
    step: f64,
    dofs: &[(usize, usize)],
) -> Vec<Vec<f64>> {
    let energy = |shifts: &[(usize, usize, f64)]| -> f64 {
        let mut m = mol.clone();
        for (atom, axis, delta) in shifts {
            let p = &mut m.atoms[*atom].position;
            match axis {
                0 => p.x += delta,
                1 => p.y += delta,
                _ => p.z += delta,
            }
        }
        run_pm6_periodic(&m, params, cell, opts)
            .expect("displaced periodic SCF")
            .total_ev
    };

    let mut out = vec![vec![0.0; dofs.len()]; dofs.len()];
    for (i, &(ai, xi)) in dofs.iter().enumerate() {
        for (j, &(aj, xj)) in dofs.iter().enumerate() {
            if j < i {
                out[i][j] = out[j][i];
                continue;
            }
            let pp = energy(&[(ai, xi, step), (aj, xj, step)]);
            let pm = energy(&[(ai, xi, step), (aj, xj, -step)]);
            let mp = energy(&[(ai, xi, -step), (aj, xj, step)]);
            let mm = energy(&[(ai, xi, -step), (aj, xj, -step)]);
            out[i][j] = (pp - pm - mp + mm) / (4.0 * step * step);
        }
    }
    out
}

/// The analytic periodic Hessian must reproduce a finite-difference Hessian of
/// the periodic energy.
#[test]
fn periodic_hessian_matches_finite_differences_on_a_chain() {
    let params = Pm6Parameters::standard().unwrap();
    let (mol, cell) = hf_chain(6, 3.0);
    let opts = PeriodicOptions::default();

    let h = periodic_hessian(&mol, &params, &cell, &opts).expect("analytic periodic Hessian");

    // A spread of degrees of freedom: along the chain, across it, and on both
    // species. The full 18 x 18 finite-difference Hessian would need 1300 SCFs.
    let dofs = [(0usize, 0usize), (1, 0), (2, 0), (1, 1), (3, 2)];
    // Two step sizes. A four-point mixed second difference amplifies whatever
    // noise the SCF leaves by 1/(4h^2), which at h = 2e-3 is 6e4 -- so on the
    // small intermolecular elements the reference is the uncertain side of the
    // comparison, and the way to tell is whether it moves with the step.
    let fd = numerical_hessian(&mol, &params, &cell, &opts, 2.0e-3, &dofs);
    let fd_coarse = numerical_hessian(&mol, &params, &cell, &opts, 8.0e-3, &dofs);
    for (i, &(ai, xi)) in dofs.iter().enumerate() {
        for (j, &(aj, xj)) in dofs.iter().enumerate() {
            let spread = (fd_coarse[i][j] - fd[i][j]).abs();
            if spread > 1.0e-3 {
                eprintln!(
                    "  ({ai},{xi})-({aj},{xj}) FD moves {spread:.2e} between h = 2e-3 \
                     and h = 8e-3: {:+.6} vs {:+.6} (the coarse step is the \
                     less accurate one; the fine step is the reference)",
                    fd[i][j], fd_coarse[i][j]
                );
            }
        }
    }

    let mut worst = 0.0_f64;
    for (i, &(ai, xi)) in dofs.iter().enumerate() {
        for (j, &(aj, xj)) in dofs.iter().enumerate() {
            let an = h.hessian[(3 * ai + xi, 3 * aj + xj)];
            let num = fd[i][j];
            let d = (an - num).abs();
            if d > worst {
                worst = d;
            }
            eprintln!("  ({ai},{xi})-({aj},{xj}): analytic {an:+.6}, FD {num:+.6}, D {d:.2e}");
        }
    }
    assert!(
        worst < 5.0e-4,
        "the periodic Hessian must match finite differences of the periodic \
         energy, worst {worst:.3e} eV/Bohr²"
    );
}

/// The same, for a 3D cell with a polar molecule — where the orbital response is
/// large enough that omitting it would be obvious.
#[test]
fn periodic_hessian_matches_finite_differences_in_three_dimensions() {
    let params = Pm6Parameters::standard().unwrap();
    let (mol, cell) = water_crystal();
    let opts = PeriodicOptions::default();

    let h = periodic_hessian(&mol, &params, &cell, &opts).expect("analytic periodic Hessian");
    let dofs = [(0usize, 0usize), (1, 0), (1, 1), (2, 1)];
    let step = 2.0e-3;
    let fd = numerical_hessian(&mol, &params, &cell, &opts, step, &dofs);

    let mut worst = 0.0_f64;
    for (i, &(ai, xi)) in dofs.iter().enumerate() {
        for (j, &(aj, xj)) in dofs.iter().enumerate() {
            let an = h.hessian[(3 * ai + xi, 3 * aj + xj)];
            let d = (an - fd[i][j]).abs();
            worst = worst.max(d);
            eprintln!(
                "  ({ai},{xi})-({aj},{xj}): analytic {an:+.6}, FD {:+.6}, D {d:.2e}",
                fd[i][j]
            );
        }
    }
    assert!(
        worst < 5.0e-3,
        "the 3D periodic Hessian must match finite differences, worst {worst:.3e}"
    );
}

/// The Hessian must be symmetric and translationally invariant.
///
/// Translational invariance — every `3 × 3` row-block summing to zero — is the
/// statement that moving the whole cell costs nothing. It holds term by term for
/// the skeleton because each pair scatters `+H` and `−H` in equal measure, so a
/// failure here points at the response or the long-range part, not the
/// integrals.
#[test]
fn the_periodic_hessian_is_symmetric_and_translationally_invariant() {
    let params = Pm6Parameters::standard().unwrap();
    let (mol, cell) = hf_chain(6, 3.0);
    let opts = PeriodicOptions::default();
    let h = periodic_hessian(&mol, &params, &cell, &opts).expect("analytic periodic Hessian");
    let ndof = h.hessian.rows;

    let mut asym = 0.0_f64;
    for i in 0..ndof {
        for j in 0..ndof {
            asym = asym.max((h.hessian[(i, j)] - h.hessian[(j, i)]).abs());
        }
    }
    eprintln!("largest asymmetry: {asym:.3e}");
    assert!(asym < 1.0e-9, "the Hessian must be symmetric, {asym:.3e}");

    let mut worst_sum = 0.0_f64;
    let mut scale = 0.0_f64;
    for i in 0..ndof {
        for axis in 0..3 {
            let s: f64 = (0..ndof / 3).map(|b| h.hessian[(i, 3 * b + axis)]).sum();
            worst_sum = worst_sum.max(s.abs());
        }
        for j in 0..ndof {
            scale = scale.max(h.hessian[(i, j)].abs());
        }
    }
    eprintln!("largest row sum: {worst_sum:.3e} against a scale of {scale:.3e}");
    assert!(
        worst_sum < 1.0e-4 * scale.max(1.0),
        "translating the whole cell must cost nothing; largest row sum \
         {worst_sum:.3e} against a Hessian scale of {scale:.3e}"
    );
}

/// The k-point sampled Hessian at `q = 0`, against finite differences of the
/// k-point energy.
///
/// This is a different problem from the Γ one, not the same problem with more
/// points: the orbitals at each `k` are complex, and the coupled-perturbed
/// equations at different `k` are coupled to each other through a real-space
/// response. If that coupling were dropped — solving each `k` alone — the result
/// would still be a symmetric, translationally invariant Hessian, and it would
/// be wrong. Only a comparison against the energy catches that.
#[test]
fn the_open_shell_k_point_hessian_matches_finite_differences() {
    use pm6_rs::pbc::hessian::kpoint_hessian;
    use pm6_rs::pbc::kpoints::KMesh;
    use pm6_rs::pbc::kscf::{run_pm6_kpoints, KpointOptions, Smearing};

    // `kpoint_hessian` refused an unrestricted cell outright until 0.2.4. It now routes that
    // case to DFPT at `q = 0`, whose response has been spin-resolved since 0.2.1 — but the
    // routing itself was new code with nothing exercising it, which is what this closes.
    //
    // Finite differences of the **open-shell periodic energy** are the check, not agreement
    // with `dynamical_matrix_dfpt`: the delegation makes that one an identity, and an identity
    // cannot catch a wrong hand-off.
    let params = Pm6Parameters::standard().unwrap();
    // An H₂ + isolated-H chain: three electrons per cell, so `M_s = ½` and the two spin
    // channels genuinely differ. An even-electron cell forced into UHF collapses onto RHF and
    // would exercise nothing.
    let mut atoms = Vec::new();
    for (z, x) in [(1u8, 0.0), (1, 0.74), (1, 3.2)] {
        atoms.push(Atom {
            z,
            position: Vec3::new(x * ANG, 0.0, 0.0),
        });
    }
    let mol = Molecule {
        atoms,
        charge: 0.0,
        multiplicity: 2,
    };
    let cell = Cell::orthorhombic(6.0 * ANG, 400.0, 400.0).with_pbc([true, false, false]);
    let mut opts = KpointOptions::new(KMesh::monkhorst_pack(&cell, [4, 1, 1], true));
    opts.smearing = Smearing::None;
    opts.scf.multiplicity = 2;
    opts.scf.reference = pm6_rs::scf::Reference::Uhf;

    let h = kpoint_hessian(&mol, &params, &cell, &opts).expect("open-shell k-point Hessian");
    assert!(
        h.scf.unrestricted,
        "the fixture converged to a restricted solution, so this tests the wrong path"
    );

    let step = 3.0e-3;
    let energy = |shifts: &[(usize, usize, f64)]| -> f64 {
        let mut m = mol.clone();
        for (atom, axis, delta) in shifts {
            let p = &mut m.atoms[*atom].position;
            match axis {
                0 => p.x += delta,
                1 => p.y += delta,
                _ => p.z += delta,
            }
        }
        run_pm6_kpoints(&m, &params, &cell, &opts)
            .expect("displaced open-shell k-point SCF")
            .total_ev
    };

    let mut worst = 0.0_f64;
    for (ai, xi, aj, xj) in [
        (0usize, 0usize, 0usize, 0usize),
        (0, 0, 1, 0),
        (1, 0, 1, 0),
        (0, 0, 2, 0),
        (2, 0, 2, 0),
    ] {
        let fd = (energy(&[(ai, xi, step), (aj, xj, step)])
            - energy(&[(ai, xi, step), (aj, xj, -step)])
            - energy(&[(ai, xi, -step), (aj, xj, step)])
            + energy(&[(ai, xi, -step), (aj, xj, -step)]))
            / (4.0 * step * step);
        let an = h.hessian[(3 * ai + xi, 3 * aj + xj)];
        eprintln!(
            "  UHF ({ai},{xi})-({aj},{xj}): analytic {an:+.6}, FD {fd:+.6}, D {:.2e}",
            an - fd
        );
        worst = worst.max((an - fd).abs());
    }
    assert!(
        worst < 1.0e-2,
        "the open-shell k-point Hessian must match finite differences of the open-shell \
         k-point energy, worst {worst:.3e} eV/Bohr²"
    );

    // Translational invariance: displacing every atom together costs nothing, so every row
    // sums to zero. It holds for any geometry, converged or not, and a wrong hand-off between
    // the two routines would break it.
    let ndof = h.hessian.rows;
    let mut worst_sum = 0.0_f64;
    for i in 0..ndof {
        for axis in 0..3 {
            let s: f64 = (0..ndof / 3).map(|b| h.hessian[(i, 3 * b + axis)]).sum();
            worst_sum = worst_sum.max(s.abs());
        }
    }
    eprintln!("  UHF acoustic sum rule residual: {worst_sum:.3e} eV/Bohr²");
    assert!(
        worst_sum < 1.0e-3,
        "the open-shell k-point Hessian violates translational invariance by \
         {worst_sum:.3e} eV/Bohr²"
    );
}

#[test]
fn the_k_point_hessian_matches_finite_differences() {
    use pm6_rs::pbc::hessian::kpoint_hessian;
    use pm6_rs::pbc::kpoints::KMesh;
    use pm6_rs::pbc::kscf::{run_pm6_kpoints, KpointOptions, Smearing};

    let params = Pm6Parameters::standard().unwrap();
    // A short chain in a small cell, so the mesh genuinely samples the zone
    // rather than being Γ under another name.
    let (mol, _) = hf_chain(2, 3.0);
    let cell = Cell::orthorhombic(2.0 * 3.0 * ANG, 400.0, 400.0).with_pbc([true, false, false]);
    let mut opts = KpointOptions::new(KMesh::monkhorst_pack(&cell, [4, 1, 1], true));
    opts.smearing = Smearing::None;

    let h = kpoint_hessian(&mol, &params, &cell, &opts).expect("k-point Hessian");

    let step = 2.0e-3;
    let energy = |shifts: &[(usize, usize, f64)]| -> f64 {
        let mut m = mol.clone();
        for (atom, axis, delta) in shifts {
            let p = &mut m.atoms[*atom].position;
            match axis {
                0 => p.x += delta,
                1 => p.y += delta,
                _ => p.z += delta,
            }
        }
        run_pm6_kpoints(&m, &params, &cell, &opts)
            .expect("displaced k-point SCF")
            .total_ev
    };

    let mut worst = 0.0_f64;
    for (ai, xi, aj, xj) in [
        (0usize, 0usize, 0usize, 0usize),
        (0, 0, 1, 0),
        (1, 0, 1, 0),
        (0, 0, 2, 0),
        (1, 1, 1, 1),
    ] {
        let fd = (energy(&[(ai, xi, step), (aj, xj, step)])
            - energy(&[(ai, xi, step), (aj, xj, -step)])
            - energy(&[(ai, xi, -step), (aj, xj, step)])
            + energy(&[(ai, xi, -step), (aj, xj, -step)]))
            / (4.0 * step * step);
        let an = h.hessian[(3 * ai + xi, 3 * aj + xj)];
        eprintln!(
            "  ({ai},{xi})-({aj},{xj}): analytic {an:+.6}, FD {fd:+.6}, D {:.2e}",
            an - fd
        );
        worst = worst.max((an - fd).abs());
    }
    assert!(
        worst < 5.0e-3,
        "the k-point Hessian must match finite differences of the k-point energy, \
         worst {worst:.3e} eV/Bohr²"
    );

    // Symmetry and translational invariance, as for the Γ path.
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
    assert!(worst_sum < 1.0e-3 * scale.max(1.0));
}

/// The coupled-perturbed response has to be doing something.
///
/// A Hessian that agreed with finite differences only because the response
/// happened to be negligible would pass every test above while being wrong for
/// any system where it is not. This measures the response directly, by comparing
/// against the same Hessian with the CPHF term suppressed.
#[test]
fn the_orbital_response_is_a_large_part_of_the_hessian() {
    use pm6_rs::pbc::hessian::skeleton_only_hessian_for_test;

    let params = Pm6Parameters::standard().unwrap();
    let (mol, cell) = water_crystal();
    let opts = PeriodicOptions::default();

    let full = periodic_hessian(&mol, &params, &cell, &opts)
        .unwrap()
        .hessian;
    let skeleton = skeleton_only_hessian_for_test(&mol, &params, &cell, &opts).unwrap();

    let mut worst = 0.0_f64;
    let mut scale = 0.0_f64;
    for i in 0..full.rows {
        for j in 0..full.rows {
            worst = worst.max((full[(i, j)] - skeleton[(i, j)]).abs());
            scale = scale.max(full[(i, j)].abs());
        }
    }
    eprintln!(
        "orbital response changes the Hessian by up to {worst:.4} eV/Bohr², \
         against a largest element of {scale:.4}"
    );
    assert!(
        worst > 0.05 * scale,
        "the CPHF response should be a substantial part of the Hessian; it \
         changed it by only {worst:.3e} against a scale of {scale:.3e}, which \
         means this test cannot tell whether the response is right"
    );
}

/// The k-point Hessian must count the classical correction exactly once.
///
/// `kpoint_hessian` builds its skeleton by central-differencing `kpoint_gradient_from_scf`,
/// and that gradient already carries the D3/H4/X contribution (`pbc::kgradient` adds it). The
/// analytic `correction_hessian_opts` was then added on top, so every `pm6-d3*` periodic
/// k-point Hessian -- and every phonon computed through it -- carried **twice** the classical
/// correction.
///
/// It survived because every test of this routine used plain PM6, where the correction is
/// identically zero and the doubling is invisible. The fix keeps the analytic copy and drops
/// the finite-differenced one, which is also the more accurate of the two.
#[test]
fn the_kpoint_hessian_counts_the_correction_once() {
    let params = Pm6Parameters::standard().unwrap();
    let mol = Molecule::from_xyz_str(
        "4\nchain\n\
         H 0.00 0.00 0.00\n\
         H 0.74 0.00 0.00\n\
         H 0.30 2.90 0.50\n\
         H 0.88 3.25 0.90\n",
        0.0,
    )
    .unwrap();
    let ang = 1.0 / pm6_rs::constants::PM6_A0;
    let cell = Cell::orthorhombic(8.0 * ang, 400.0, 400.0).with_pbc([true, false, false]);

    use pm6_rs::pbc::kpoints::KMesh;
    use pm6_rs::pbc::kscf::KpointOptions;
    let hessian_for = |variant| {
        let mut opts = KpointOptions::new(KMesh::monkhorst_pack(&cell, [4, 1, 1], true));
        opts.scf.variant = variant;
        pm6_rs::pbc::hessian::kpoint_hessian(&mol, &params, &cell, &opts)
            .unwrap()
            .hessian
    };
    let plain = hessian_for(pm6_rs::corrections::Variant::Pm6);
    let corrected = hessian_for(pm6_rs::corrections::Variant::Pm6D3H4X);

    let mut corr_opts =
        pm6_rs::corrections::CorrectionOptions::new(pm6_rs::corrections::Variant::Pm6D3H4X);
    corr_opts.cell = Some(cell);
    let analytic = pm6_rs::hessian::correction_hessian_opts(&mol, corr_opts);

    let scale = analytic
        .as_slice()
        .iter()
        .fold(0.0_f64, |m, x| m.max(x.abs()));
    assert!(scale > 1.0e-6, "the fixture has no correction to count");

    let mut worst = 0.0_f64;
    for i in 0..corrected.rows {
        for j in 0..corrected.cols {
            let observed = corrected[(i, j)] - plain[(i, j)];
            worst = worst.max((observed - analytic[(i, j)]).abs());
        }
    }
    eprintln!(
        "correction reaching the k-point Hessian: off by {worst:.3e} of {scale:.3e} eV/Bohr^2"
    );
    assert!(
        worst < 1.0e-6 * scale.max(1.0),
        "the k-point Hessian's correction is off by {worst:.3e} against an analytic {scale:.3e}; \
         a factor of two here means it is being added twice"
    );
}
