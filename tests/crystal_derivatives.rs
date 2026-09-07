// SPDX-License-Identifier: GPL-3.0-or-later

//! Analytic periodic derivatives against finite differences, on **dense crystals**.
//!
//! The periodic gradient, stress and Hessian have had finite-difference tests since 0.2.0, but
//! every fixture was a sparse one: hydrogen-fluoride chains, a molecular water crystal, cells
//! whose atoms barely see their own images. The three-crystal sweep in 0.2.5 ran the same code
//! on diamond, rocksalt NaCl and cubic SrTiO₃ and found things none of those fixtures could —
//! a `NaN` in the D3 gradient that needed high coordination numbers to trigger, and a hard
//! cutoff discontinuity that needs a lattice sum deep enough to have shells in it.
//!
//! So this file is the same checks in the regime that found the bugs: short bonds, many
//! neighbours, real coordination numbers, all three of covalent, ionic and polar bonding.
//!
//! The meshes here are deliberately coarse. A finite-difference test compares an analytic
//! derivative against **its own** energy, so it is a statement about differentiation and not
//! about zone convergence; a coarse mesh tests exactly the same identity and costs a fraction
//! as much.

use pm6_rs::math::Vec3;
use pm6_rs::params::Pm6Parameters;
use pm6_rs::pbc::hessian::kpoint_hessian;
use pm6_rs::pbc::kgradient::kpoint_gradient;
use pm6_rs::pbc::kpoints::KMesh;
use pm6_rs::pbc::kscf::{run_pm6_kpoints, KpointOptions, Smearing};
use pm6_rs::pbc::Cell;
use pm6_rs::system::{Atom, Molecule};

const ANG: f64 = 1.0 / 0.529_177_210_903;

/// A crystal, already displaced off its symmetric positions.
///
/// The displacement is the point. At the ideal sites every force vanishes by symmetry and a
/// finite-difference check compares zero against zero — it passes on a gradient routine that
/// returns nothing at all. Breaking the symmetry is what gives the test something to be wrong
/// about.
fn crystal(which: &str, n_k: usize) -> (Molecule, Cell, [usize; 3]) {
    let (numbers, frac, a, cubic): (Vec<u8>, Vec<[f64; 3]>, f64, bool) = match which {
        // Diamond: the covalent case, and the one with the high coordination numbers.
        "diamond" => (
            vec![6, 6],
            vec![[0.0, 0.0, 0.0], [0.25, 0.25, 0.25]],
            3.567,
            false,
        ),
        // Rocksalt: the ionic case, with charges of ±0.77 e driving the electrostatics.
        "nacl" => (
            vec![11, 17],
            vec![[0.0, 0.0, 0.0], [0.5, 0.0, 0.0]],
            5.64,
            false,
        ),
        // Perovskite: five atoms, a d-block metal, and a polar network.
        "srtio3" => (
            vec![22, 38, 8, 8, 8],
            vec![
                [0.0, 0.0, 0.0],
                [0.5, 0.5, 0.5],
                [0.5, 0.0, 0.0],
                [0.0, 0.5, 0.0],
                [0.0, 0.0, 0.5],
            ],
            3.905,
            true,
        ),
        other => panic!("unknown crystal {other}"),
    };

    let h = 0.5 * a * ANG;
    let cell = if cubic {
        Cell::orthorhombic(a * ANG, a * ANG, a * ANG)
    } else {
        Cell::new(
            Vec3::new(0.0, h, h),
            Vec3::new(h, 0.0, h),
            Vec3::new(h, h, 0.0),
        )
    };

    // A fixed, irrational-looking shake so no residual symmetry survives.
    const SHAKE: [[f64; 3]; 5] = [
        [0.037, -0.021, 0.014],
        [-0.019, 0.032, -0.027],
        [0.024, 0.017, -0.031],
        [-0.033, -0.015, 0.022],
        [0.011, -0.029, 0.036],
    ];
    let atoms = numbers
        .iter()
        .zip(&frac)
        .enumerate()
        .map(|(k, (z, f))| Atom {
            z: *z,
            position: Vec3::new(
                (a * f[0] + SHAKE[k % 5][0]) * ANG,
                (a * f[1] + SHAKE[k % 5][1]) * ANG,
                (a * f[2] + SHAKE[k % 5][2]) * ANG,
            ),
        })
        .collect();

    let mol = Molecule {
        atoms,
        charge: 0.0,
        multiplicity: 1,
    };
    (mol, cell, [n_k, n_k, n_k])
}

fn options(grid: [usize; 3], cell: &Cell, method: pm6_rs::corrections::Variant) -> KpointOptions {
    let mut o = KpointOptions::new(KMesh::monkhorst_pack(cell, grid, true));
    // Sharp filling: these are wide-gap insulators, and a smeared occupation would put a
    // temperature into a derivative that is supposed to be at fixed occupation.
    o.smearing = Smearing::None;
    // The meshes here are deliberately coarse -- see the module note. A finite-difference test
    // compares an analytic derivative against **its own** energy, so it is a statement about
    // differentiation and not about zone convergence, and 0.2.6's undersampling refusal would
    // otherwise turn a valid test into an error. This is the case that flag exists for, and
    // saying so here is the point of its being a flag rather than a tolerance.
    o.allow_undersampled_cell = true;
    o.scf.variant = method;
    // Tight, because a finite difference of the energy is only as good as the energy: at a
    // 1e-3 Bohr step a loose SCF shows up as noise in the reference rather than as an error in
    // the derivative.
    o.scf.e_tol = 1.0e-11;
    o.scf.p_tol = 1.0e-10;
    // Convergence aids, not physics. A shaken ionic crystal on a dense mesh sloshes charge
    // between the sublattices; rocksalt NaCl stops at 975x its tolerance after 200 iterations
    // without them. A level shift and damping change the path to the fixed point, never the
    // fixed point itself, so the derivative under test is unaffected.
    o.scf.max_scf = 500;
    o.scf.level_shift_ev = 2.0;
    o.scf.damping = 0.2;
    o
}

fn energy(mol: &Molecule, params: &Pm6Parameters, cell: &Cell, o: &KpointOptions) -> f64 {
    run_pm6_kpoints(mol, params, cell, o)
        .expect("displaced crystal SCF")
        .total_ev
}

/// A finite difference that **checks its own reference**, returning `(refined, coarse)`.
///
/// A finite difference is only a valid reference across an interval where the energy is
/// smooth, and on a dense crystal it often is not: the periodic Hamiltonian truncates its
/// lattice sums at a fixed radius, so the energy steps whenever a shell of images crosses the
/// cutoff, and a short primitive cell has those shells packed close together. Straddling one
/// makes the difference quotient diverge as the step shrinks, which is the opposite of what a
/// derivative does.
///
/// So the step is halved until two successive estimates agree. Agreement means no jump lies in
/// the window and the estimate is a derivative; persistent disagreement means the interval
/// cannot be cleared, and `None` says the **reference** is unusable rather than blaming the
/// analytic routine, which is what a plain comparison would have done. Diamond's `(1, z)`
/// component looked like a 9e-3 eV/Bohr error in the gradient at a fixed 2e-3 Bohr step; once
/// the reference settles the two agree to the last digit printed.
fn stable_difference<F: Fn(f64) -> f64>(f: F) -> Option<(f64, f64)> {
    let mut h = 4.0e-3;
    let mut coarse = f(h);
    for _ in 0..5 {
        let fine = f(0.5 * h);
        let scale = coarse.abs().max(fine.abs()).max(1.0);
        if (fine - coarse).abs() < 1.0e-4 * scale {
            return Some((fine, coarse));
        }
        coarse = fine;
        h *= 0.5;
    }
    None
}

/// [`stable_difference`] for a second derivative.
///
/// A looser settling bound than the first-order one, and necessarily: a second difference
/// divides by `h²`, so it carries roughly the square of the first order's cancellation error
/// and cannot be refined as far before rounding takes over.
fn stable_second_difference<F: Fn(f64) -> f64>(f: F) -> Option<(f64, f64)> {
    let mut h = 8.0e-3;
    let mut coarse = f(h);
    for _ in 0..4 {
        let fine = f(0.5 * h);
        let scale = coarse.abs().max(fine.abs()).max(1.0);
        if (fine - coarse).abs() < 5.0e-3 * scale {
            return Some((fine, coarse));
        }
        coarse = fine;
        h *= 0.5;
    }
    None
}

fn displaced(mol: &Molecule, atom: usize, axis: usize, delta: f64) -> Molecule {
    let mut m = mol.clone();
    let p = &mut m.atoms[atom].position;
    match axis {
        0 => p.x += delta,
        1 => p.y += delta,
        _ => p.z += delta,
    }
    m
}

/// The analytic k-point gradient differentiates the k-point energy, on all three crystals and
/// with the classical corrections on.
///
/// `pm6-d3h4` is included deliberately: the D3 `C6` interpolation returned `NaN` derivatives
/// for exactly these coordination numbers until 0.2.5, with a perfectly finite energy. A
/// gradient test that never left a sparse fixture could not see it, and an energy test could
/// not see it at all.
#[test]
fn the_kpoint_gradient_differentiates_a_dense_crystal() {
    use pm6_rs::corrections::Variant;

    let params = Pm6Parameters::standard().unwrap();
    // A component whose reference cannot be established is skipped, so count what was actually
    // compared — otherwise a run where every reference failed would pass vacuously.
    let mut checked = 0usize;
    for which in ["diamond", "nacl", "srtio3"] {
        for variant in [Variant::Pm6, Variant::Pm6D3H4] {
            let (mol, cell, grid) = crystal(which, 3);
            let o = options(grid, &cell, variant);
            let g = kpoint_gradient(&mol, &params, &cell, &o).expect("analytic k-point gradient");

            assert!(
                g.gradient
                    .iter()
                    .all(|v| v.to_array().iter().all(|c| c.is_finite())),
                "{which} {variant:?}: the analytic gradient is not finite: {:?}",
                g.gradient
            );

            // Two atoms and two axes is enough to catch a wrong sign, a wrong index or a
            // dropped term, and keeps a five-atom cell affordable.
            for (atom, axis) in [(0usize, 0usize), (1, 2)] {
                let central = |h: f64| -> f64 {
                    let plus = energy(&displaced(&mol, atom, axis, h), &params, &cell, &o);
                    let minus = energy(&displaced(&mol, atom, axis, -h), &params, &cell, &o);
                    (plus - minus) / (2.0 * h)
                };
                let an = g.gradient[atom].to_array()[axis];
                let Some((fd, coarse)) = stable_difference(central) else {
                    eprintln!(
                        "  {which} {variant:?} ({atom},{axis}): SKIPPED — no valid finite-\
                         difference reference over any step (the cutoff discontinuity)"
                    );
                    continue;
                };
                checked += 1;
                eprintln!(
                    "  {which} {variant:?} ({atom},{axis}): analytic {an:+.6}, FD {fd:+.6} \
                     (coarse {coarse:+.6})"
                );
                let scale = an.abs().max(fd.abs()).max(1.0);
                assert!(
                    (an - fd).abs() < 2.0e-3 * scale,
                    "{which} {variant:?} ({atom},{axis}): the analytic gradient disagrees with \
                     finite differences of its own energy by {:.3e} eV/Bohr",
                    (an - fd).abs()
                );
            }
        }
    }
    assert!(
        checked >= 8,
        "only {checked} of 12 gradient components had a usable finite-difference reference; \
         the test is no longer checking enough to mean anything"
    );
}

/// The analytic k-point Hessian differentiates the k-point energy, on all three crystals.
///
/// Second differences of the energy rather than first differences of the gradient: the gradient
/// is the quantity under test one level down, and differencing it would let a shared error
/// cancel.
#[test]
fn the_kpoint_hessian_differentiates_a_dense_crystal() {
    use pm6_rs::corrections::Variant;

    let params = Pm6Parameters::standard().unwrap();
    let mut checked = 0usize;
    let mut refused = 0usize;
    for which in ["diamond", "nacl", "srtio3"] {
        // A denser mesh than the gradient test uses, because the coupled-perturbed solve is far
        // more sensitive to sampling than the energy is. On a `[3,3,3]` mesh the NaCl response
        // **stalls** — a residual of 1.3e-2 after 200 iterations rather than converging —
        // because the Born–von Kármán supercell (22.6 Bohr) does not clear the 30 Bohr integral
        // cutoff, and the response operator inherits that. `[4,4,4]` clears it at 30.2 Bohr.
        let (mol, cell, grid) = crystal(which, 4);
        let o = options(grid, &cell, Variant::Pm6);

        // A refusal is an acceptable outcome and a **required** one: returning an
        // unconverged response would be a plausible-looking wrong Hessian, which is the whole
        // reason `CphfNotConverged` exists. Shaken rocksalt NaCl currently lands here — its
        // coupled-perturbed solve stalls at a residual of 8e-2 rather than converging — so
        // this records that the refusal happens rather than hiding the case.
        let h = match kpoint_hessian(&mol, &params, &cell, &o) {
            Ok(h) => h,
            Err(e) => {
                eprintln!("  {which}: REFUSED rather than returning a wrong Hessian — {e}");
                refused += 1;
                continue;
            }
        };

        let ndof = h.hessian.rows;
        assert!(
            (0..ndof).all(|i| (0..ndof).all(|j| h.hessian[(i, j)].is_finite())),
            "{which}: the analytic Hessian is not finite"
        );

        for (ai, xi, aj, xj) in [(0usize, 0usize, 0usize, 0usize), (0, 0, 1, 1)] {
            let second = |step: f64| -> f64 {
                let e = |da: f64, db: f64| -> f64 {
                    let m = displaced(&mol, ai, xi, da);
                    let m = displaced(&m, aj, xj, db);
                    energy(&m, &params, &cell, &o)
                };
                (e(step, step) - e(step, -step) - e(-step, step) + e(-step, -step))
                    / (4.0 * step * step)
            };
            let an = h.hessian[(3 * ai + xi, 3 * aj + xj)];
            let Some((fd, coarse)) = stable_second_difference(second) else {
                eprintln!(
                    "  {which} ({ai},{xi})-({aj},{xj}): SKIPPED — no valid second-difference \
                     reference over any step (the cutoff discontinuity)"
                );
                continue;
            };
            checked += 1;
            eprintln!(
                "  {which} ({ai},{xi})-({aj},{xj}): analytic {an:+.5}, FD {fd:+.5} \
                 (coarse {coarse:+.5})"
            );
            let scale = an.abs().max(fd.abs()).max(1.0);
            assert!(
                (an - fd).abs() < 2.0e-2 * scale,
                "{which} ({ai},{xi})-({aj},{xj}): the analytic Hessian disagrees with second \
                 differences of its own energy by {:.3e} eV/Bohr²",
                (an - fd).abs()
            );
        }

        // Translational invariance holds for any geometry, converged or not, and is the
        // cheapest thing that catches a mis-scattered block.
        let mut worst_sum = 0.0_f64;
        for i in 0..ndof {
            for axis in 0..3 {
                let s: f64 = (0..ndof / 3).map(|b| h.hessian[(i, 3 * b + axis)]).sum();
                worst_sum = worst_sum.max(s.abs());
            }
        }
        eprintln!("  {which}: acoustic sum rule {worst_sum:.3e} eV/Bohr²");
        assert!(
            worst_sum < 1.0e-3,
            "{which}: the Hessian violates translational invariance by {worst_sum:.3e}"
        );
    }
    eprintln!("  {checked} Hessian components compared, {refused} crystals refused");
    assert!(
        checked >= 2,
        "only {checked} Hessian components had a usable second-difference reference; the test \
         is no longer checking enough to mean anything"
    );
    assert!(
        refused <= 1,
        "{refused} of 3 crystals could not produce a Hessian at all; the response solver has \
         regressed beyond the one known stall"
    );
}

/// **Diagnostic, not a pass/fail check**: how large a step the hard integral cutoff puts into
/// the energy as the lattice parameter changes.
///
/// The periodic Hamiltonian truncates its lattice sums at a fixed radius, so the energy is
/// **discontinuous** in the cell parameters: it jumps whenever a shell of images crosses the
/// cutoff. Measured on cubic SrTiO₃ this is a single **0.52 eV** step between scale factors
/// 1.0008 and 1.0010, with the slope identical on both sides and the iteration count unchanged
/// — a shell crossing, not an SCF basin change.
///
/// The consequences are real: a cell optimisation cannot converge across one, an equation of
/// state is not smooth, and a numerical `dE/dV` that straddles one disagrees with the analytic
/// stress by a factor of 27 while the analytic stress is the correct derivative of the smooth
/// branch either side.
///
/// Ignored because it currently reports a defect rather than confirming its absence. The fix is
/// a tapered cutoff — `repulsion::screening_switch` is already written and tested for exactly
/// this — but applying it across the periodic Hamiltonian changes every periodic number in the
/// library and needs the whole oracle set re-validated, which is a release of its own.
#[test]
#[ignore = "diagnostic: reports the size of a known defect, does not gate on it"]
fn report_the_lattice_cutoff_discontinuity() {
    use pm6_rs::corrections::Variant;

    let params = Pm6Parameters::standard().unwrap();
    let (mol, _, grid) = crystal("srtio3", 3);
    let a = 3.905;

    let mut prev: Option<(f64, f64)> = None;
    let mut biggest = (0.0_f64, 0.0_f64);
    for k in 0..=20 {
        let s = 0.999 + k as f64 * 0.0002;
        let cell = Cell::orthorhombic(a * s * ANG, a * s * ANG, a * s * ANG);
        let mut scaled = mol.clone();
        for atom in &mut scaled.atoms {
            atom.position = atom.position * s;
        }
        let o = options(grid, &cell, Variant::Pm6);
        let e = energy(&scaled, &params, &cell, &o);
        if let Some((ps, pe)) = prev {
            let jump = (e - pe).abs();
            if jump > biggest.1 {
                biggest = (0.5 * (s + ps), jump);
            }
        }
        eprintln!("  scale {s:.4}  E {e:+.5}");
        prev = Some((s, e));
    }
    eprintln!(
        "  largest step: {:.4} eV, near scale {:.4}",
        biggest.1, biggest.0
    );
}
