// SPDX-License-Identifier: GPL-3.0-or-later

//! The zone-boundary defect: DFPT does not reproduce its own supercell at `q ≠ 0`.
//!
//! `src/pbc/dfpt.rs` has a test, `at_a_commensurate_wavevector_it_reproduces_the_supercell`,
//! which asserts exactly the identity this file measures failing. That test passes. Its
//! fixture is an H₂ chain: two atoms per cell, one bond, no symmetry beyond inversion, on a
//! `[2, 1, 1]` mesh. The identity holds there and does not hold on a cell with a glide.
//!
//! What makes the failure unambiguous is that it needs no second route. A `2×` cell at `q = 0`
//! carries exactly the primitive cell's `q = 0` and `q = ½` modes, and DFPT at `q = 0` is
//! independently verified — it reproduces the analytic k-point Hessian to `9e-9` relative and
//! the isolated-molecule limit to a fraction of a wavenumber. So
//!
//! ```text
//! true q = ½ spectrum  =  DFPT(2× cell, q = 0)  minus  DFPT(1× cell, q = 0)
//! ```
//!
//! is DFPT's own answer, obtained at the `q` where DFPT is trusted, and comparing it against
//! `DFPT(1× cell, q = ½)` isolates the `q`-dependence and nothing else. Measured on
//! polyethylene: the primitive `q = 0` modes sit inside the `2×` spectrum to **1e-4 cm⁻¹**, so
//! the folding is exact; the true `q = ½` spectrum is **nine exact degenerate pairs**, which
//! the glide requires; and `DFPT(1× cell, q = ½)` returns **eighteen distinct values**, every
//! one of them **too high**, by up to **128 cm⁻¹**.
//!
//! Two facts constrain the cause. Uniformly too stiff is a *missing negative* contribution —
//! the response screens, so under-screening raises every frequency. And breaking all nine
//! degeneracies at once is a symmetry loss rather than a magnitude error.
//!
//! Ruled out so far:
//!
//! * **Time-reversal reduction of the k-mesh.** `DfptContext::band_pairs` rebuilds the *full*
//!   mesh (`full_mesh(...)`, `src/pbc/dfpt.rs`), so the reduction never reaches the response;
//!   and an HF chain long enough for a 2-point mesh to be valid gives identical answers on
//!   meshes of 2, 4, 6 and 8, where only the first folds nothing.
//! * **The long-range term.** The disagreement is the same size with `LongRange::Off`.
//! * **k-mesh convergence.** Identical at 16, 24 and 32 points along the periodic axis.
//!
//! `the_skeleton_alone_folds_onto_the_supercell` is the bisection, and it **answers the
//! question**: the fixed-density skeleton folds onto its own supercell at `q = ½` to
//! **0.000 cm⁻¹**, with all nine degenerate pairs intact. So the bare perturbation, every
//! phase in it, the pair enumeration and the mass weighting are all correct at the zone
//! boundary, and the whole defect is in the **self-consistent response**.
//!
//! The response is not merely too small — it is the wrong shape. On the first branch the
//! skeleton gives a degenerate pair at 552.67 cm⁻¹, the true answer is a degenerate pair at
//! 268.97, and the response takes it to **272.28 and 365.55**: most of the screening arrives,
//! and it arrives asymmetrically. Whatever is wrong is in the `q`-dependent bookkeeping
//! between `ΔP(k+q, k)`, its back-transform to `Δp(T)`, and the kernel that reads that back at
//! `k` — the three places where a phase convention has to agree with itself and where `q = 0`
//! makes any disagreement invisible.
//!
//! Both tests are `#[ignore]`d. They report a defect rather than confirm its absence, which is
//! the same status `report_the_lattice_cutoff_discontinuity` has in `crystal_derivatives.rs`.
//! Run with `cargo test --release --test dfpt_zone_boundary -- --ignored --nocapture`.

use pm6_rs::basis::Basis;
use pm6_rs::linalg::Matrix;
use pm6_rs::params::Pm6Parameters;
use pm6_rs::pbc::dfpt::{dynamical_matrix_dfpt, skeleton_q, DfptOptions, LongRange};
use pm6_rs::pbc::hamiltonian::PeriodicPairs;
use pm6_rs::pbc::kscf::{run_pm6_kpoints, KpointOptions};
use pm6_rs::pbc::phonon::{atomic_masses, eigenvalue_to_cm};
use pm6_rs::pbc::{Cell, KMesh};
use pm6_rs::system::Molecule;

/// One C₂H₄ unit per cell, periodic along `z` only. The glide — the second CH₂ sits half a
/// repeat along and rotated 90° — is what makes every zone-boundary branch two-fold, and so
/// what makes a symmetry loss visible as a splitting rather than as a shift.
fn polyethylene(units: usize) -> (Molecule, Cell) {
    let c = 2.55;
    let base: [(&str, [f64; 3]); 6] = [
        ("C", [0.000, 0.635, 0.000]),
        ("C", [0.000, -0.635, 1.275]),
        ("H", [0.876, 1.235, 0.000]),
        ("H", [-0.876, 1.235, 0.000]),
        ("H", [0.876, -1.235, 1.275]),
        ("H", [-0.876, -1.235, 1.275]),
    ];
    let mut xyz = format!("{}\npolyethylene\n", 6 * units);
    for u in 0..units {
        for (sym, p) in &base {
            xyz.push_str(&format!(
                "{sym} {:.6} {:.6} {:.6}\n",
                p[0],
                p[1],
                p[2] + c * u as f64
            ));
        }
    }
    let ang = 1.0 / pm6_rs::constants::PM6_A0;
    let cell = Cell::orthorhombic(20.0 * ang, 20.0 * ang, c * units as f64 * ang)
        .with_pbc([false, false, true]);
    (Molecule::from_xyz_str(&xyz, 0.0).unwrap(), cell)
}

fn options(cell: &Cell, nk: usize) -> KpointOptions {
    let mut o = KpointOptions::new(KMesh::monkhorst_pack(cell, [1, 1, nk], true));
    // What `tighten_scf_for_hessian` does, which is crate-private: a second derivative needs
    // the density converged well past what an energy asks for.
    o.scf = pm6_rs::scf::Pm6Options {
        e_tol: 1.0e-12,
        p_tol: 1.0e-11,
        max_scf: 500,
        ..pm6_rs::scf::Pm6Options::default()
    };
    o
}

/// Mass-weight a complex Hermitian force-constant matrix and return its spectrum in cm⁻¹.
fn spectrum(get: impl Fn(usize, usize) -> (f64, f64), n: usize, masses: &[f64]) -> Vec<f64> {
    let mut re = Matrix::zeros(n, n);
    let mut im = Matrix::zeros(n, n);
    for i in 0..n {
        for j in 0..n {
            let w = 1.0 / (masses[i / 3] * masses[j / 3]).sqrt();
            let (r, m) = get(i, j);
            re[(i, j)] = r * w;
            im[(i, j)] = m * w;
        }
    }
    let (vals, _, _) = pm6_rs::linalg::hermitian_eigen(&re, &im).unwrap();
    let mut out: Vec<f64> = vals.into_iter().map(eigenvalue_to_cm).collect();
    out.sort_by(f64::total_cmp);
    out
}

/// Remove `subset` from `whole` by nearest match, returning the remainder and the worst
/// mismatch of the removal — which is itself the check that the folding is exact.
fn strip(whole: &[f64], subset: &[f64]) -> (Vec<f64>, f64) {
    let mut rest: Vec<f64> = whole.to_vec();
    let mut worst = 0.0_f64;
    for f in subset {
        let (j, d) = rest
            .iter()
            .enumerate()
            .map(|(j, r)| (j, (r - f).abs()))
            .fold((0, f64::INFINITY), |a, b| if b.1 < a.1 { b } else { a });
        worst = worst.max(d);
        rest.remove(j);
    }
    rest.sort_by(f64::total_cmp);
    (rest, worst)
}

/// How many of the `n/2` adjacent pairs agree to `tol` — the degeneracy the glide requires.
fn degenerate_pairs(v: &[f64], tol: f64) -> usize {
    v.chunks(2).filter(|c| (c[0] - c[1]).abs() < tol).count()
}

/// Perturbation theory at `q = ½` reproduces its own `2×` supercell, response and all.
///
/// A `2×` cell at `q = 0` carries exactly the primitive cell's `q = 0` and `q = ½` modes, so
/// removing the `q = 0` half from the supercell spectrum leaves the true `q = ½` spectrum —
/// obtained from DFPT at the `q` where DFPT is independently pinned against the analytic
/// k-point Hessian. No second method, no finite differences.
///
/// This was `..._does_not_fold_...` in an earlier 0.2.6 draft, and was `#[ignore]`d because it
/// reported a defect instead of confirming its absence: DFPT returned **eighteen distinct
/// values where the glide requires nine degenerate pairs**, every one too high, by up to
/// **128.1 cm⁻¹**. The cause was the `−T` exchange block of the response kernel, which was
/// written as the complex conjugate of the `+T` block where the symmetry of `ΔF` calls for
/// `e^{−iq·T}` times it — the two coincide at `q = 0` and nowhere else, which is exactly the
/// footprint the bisection found. It now folds to `0.000 cm⁻¹` with 9 of 9 pairs, and runs by
/// default rather than on request.
#[test]
fn the_full_response_folds_onto_the_supercell() {
    let params = Pm6Parameters::standard().unwrap();
    let dfpt = DfptOptions {
        // Off, so the zone-centre long-range question cannot be confused with this one.
        long_range: LongRange::Off,
        ..DfptOptions::default()
    };

    let (mol1, cell1) = polyethylene(1);
    let (mol2, cell2) = polyethylene(2);
    let o1 = options(&cell1, 16);
    let o2 = options(&cell2, 8);

    let m1 = atomic_masses(&params, &mol1.atoms.iter().map(|a| a.z).collect::<Vec<_>>()).unwrap();
    let m2 = atomic_masses(&params, &mol2.atoms.iter().map(|a| a.z).collect::<Vec<_>>()).unwrap();

    let f = |mol: &Molecule, cell: &Cell, o: &KpointOptions, q: [f64; 3], m: &[f64]| {
        let r = dynamical_matrix_dfpt(mol, &params, cell, o, q, &dfpt).unwrap();
        assert!(r.converged, "q = {q:?}: the response did not converge");
        let n = r.force_constants.n;
        spectrum(|i, j| r.force_constants.get(i, j), n, m)
    };

    let prim0 = f(&mol1, &cell1, &o1, [0.0, 0.0, 0.0], &m1);
    let sup0 = f(&mol2, &cell2, &o2, [0.0, 0.0, 0.0], &m2);
    let prim_half = f(&mol1, &cell1, &o1, [0.0, 0.0, 0.5], &m1);

    let (true_half, fold) = strip(&sup0, &prim0);
    let worst = true_half
        .iter()
        .zip(&prim_half)
        .fold(0.0_f64, |a, (x, y)| a.max((x - y).abs()));

    eprintln!("  folding of the q = 0 half into the 2x spectrum: {fold:.2e} cm^-1");
    eprintln!("  true q = 1/2 : {:?}", rounded(&true_half));
    eprintln!("  DFPT q = 1/2 : {:?}", rounded(&prim_half));
    eprintln!(
        "  worst |dnu| {worst:.3} cm^-1; degenerate pairs {} of {} required, DFPT has {}",
        degenerate_pairs(&true_half, 0.05),
        true_half.len() / 2,
        degenerate_pairs(&prim_half, 0.05),
    );

    assert!(
        fold < 1.0e-2,
        "the q = 0 half does not even fold cleanly ({fold:.2e} cm^-1); the premise of this \
         comparison is broken and the numbers below mean nothing"
    );
    assert!(
        worst < 1.0,
        "DFPT at q = 1/2 is {worst:.1} cm^-1 from its own supercell"
    );
    // The degeneracies separately, because a spectrum can be close on average and still have
    // lost the symmetry: the failure this test was written for split every pair while moving
    // the mean by less than the worst single mode.
    let required = true_half.len() / 2;
    assert_eq!(
        degenerate_pairs(&prim_half, 0.05),
        required,
        "the glide requires {required} degenerate pairs at q = 1/2 and DFPT returned {}",
        degenerate_pairs(&prim_half, 0.05)
    );
}

/// The fixed-density skeleton folds too — which is how the defect above was localised.
///
/// Kept, and no longer `#[ignore]`d, because it is the half of the bisection that stayed
/// correct throughout: it folded to `0.000 cm⁻¹` with all nine degeneracies while the full
/// response did not, which said the bare perturbation, its phases, the pair enumeration and the
/// mass weighting were all right at the zone boundary and put the search in the kernel.
#[test]
fn the_skeleton_alone_folds_onto_the_supercell() {
    let params = Pm6Parameters::standard().unwrap();

    let skeleton = |mol: &Molecule, cell: &Cell, o: &KpointOptions, q: [f64; 3], m: &[f64]| {
        let basis = Basis::build(mol, &params).unwrap();
        let pairs = PeriodicPairs::build(mol, &params, Some(cell), o.integral_cutoff).unwrap();
        let scf = run_pm6_kpoints(mol, &params, cell, o).unwrap();
        let s = skeleton_q(
            mol,
            &params,
            &basis,
            cell,
            &pairs,
            &scf.density_blocks,
            &[&scf.density_blocks],
            0.5,
            q,
            o.integral_cutoff,
        )
        .unwrap();
        let n = s.n;
        spectrum(|i, j| s.get(i, j), n, m)
    };

    let (mol1, cell1) = polyethylene(1);
    let (mol2, cell2) = polyethylene(2);
    let o1 = options(&cell1, 16);
    let o2 = options(&cell2, 8);
    let m1 = atomic_masses(&params, &mol1.atoms.iter().map(|a| a.z).collect::<Vec<_>>()).unwrap();
    let m2 = atomic_masses(&params, &mol2.atoms.iter().map(|a| a.z).collect::<Vec<_>>()).unwrap();

    let prim0 = skeleton(&mol1, &cell1, &o1, [0.0, 0.0, 0.0], &m1);
    let sup0 = skeleton(&mol2, &cell2, &o2, [0.0, 0.0, 0.0], &m2);
    let prim_half = skeleton(&mol1, &cell1, &o1, [0.0, 0.0, 0.5], &m1);

    let (true_half, fold) = strip(&sup0, &prim0);
    let worst = true_half
        .iter()
        .zip(&prim_half)
        .fold(0.0_f64, |a, (x, y)| a.max((x - y).abs()));

    eprintln!("  SKELETON ONLY (no self-consistent response)");
    eprintln!("  folding of the q = 0 half: {fold:.2e} cm^-1");
    eprintln!("  true q = 1/2 : {:?}", rounded(&true_half));
    eprintln!("  skel q = 1/2 : {:?}", rounded(&prim_half));
    eprintln!(
        "  worst |dnu| {worst:.3} cm^-1; degenerate pairs {} of {} required, skeleton has {}",
        degenerate_pairs(&true_half, 0.05),
        true_half.len() / 2,
        degenerate_pairs(&prim_half, 0.05),
    );
    eprintln!(
        "  => the cause is in the {}",
        if worst < 1.0 {
            "self-consistent RESPONSE; the bare perturbation's phases fold correctly"
        } else {
            "BARE PERTURBATION; the phases are already wrong before any response is solved"
        }
    );

    assert!(
        fold < 1.0e-2,
        "the skeleton's q = 0 half does not fold cleanly"
    );
    assert!(
        worst < 1.0,
        "the skeleton at q = 1/2 is {worst:.1} cm^-1 out"
    );
}

fn rounded(v: &[f64]) -> Vec<f64> {
    v.iter().map(|x| (x * 100.0).round() / 100.0).collect()
}
