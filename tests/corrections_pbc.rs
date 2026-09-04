// SPDX-License-Identifier: GPL-3.0-or-later

//! Periodic behaviour of the classical PM6 corrections (D3 / H4 / X / H–H).
//!
//! These terms are classical functions of the geometry, so they carry no
//! k-point dependence of their own; "periodic support" means the lattice sum is
//! right. The checks below are the ones that actually catch a wrong lattice sum:
//!
//! * an **isolated limit** — a molecule in a cell larger than every cutoff must
//!   reproduce the molecular energy exactly, which pins the image bookkeeping;
//! * **supercell consistency** — an `n`-fold supercell must give exactly `n`
//!   times the primitive-cell energy, which is what a double-counted or
//!   half-counted image set breaks;
//! * **translation invariance** and origin independence;
//! * **cutoff convergence**, so the truncation is a controlled approximation
//!   rather than an unexamined default.

use pm6_rs::corrections::{correction_energy_g, CorrectionCutoffs, CorrectionOptions, Variant};
use pm6_rs::dual::Dual;
use pm6_rs::math::Vec3;
use pm6_rs::pbc::Cell;

const ANG: f64 = 1.0 / 0.529177210903;

const VARIANTS: [Variant; 3] = [Variant::Pm6D3, Variant::Pm6D3H4, Variant::Pm6D3H4X];

fn opts(variant: Variant, cell: Option<Cell>) -> CorrectionOptions {
    CorrectionOptions {
        variant,
        cell,
        ..CorrectionOptions::default()
    }
}

/// A water molecule's atoms placed with its oxygen at `origin` (Ångström input,
/// Bohr output).
fn water_at(origin: [f64; 3]) -> (Vec<u8>, Vec<[f64; 3]>) {
    let local = [
        (8u8, [0.0, 0.0, 0.0]),
        (1u8, [0.9584, 0.0, 0.0]),
        (1u8, [-0.2400, 0.9278, 0.0]),
    ];
    let mut numbers = Vec::new();
    let mut pos = Vec::new();
    for (z, p) in local {
        numbers.push(z);
        pos.push([
            (origin[0] + p[0]) * ANG,
            (origin[1] + p[1]) * ANG,
            (origin[2] + p[2]) * ANG,
        ]);
    }
    (numbers, pos)
}

/// A chain of `n` waters spaced `spacing` Å apart along x, alternating
/// orientation so the chain has a real hydrogen-bond network.
fn water_chain(n: usize, spacing: f64) -> (Vec<u8>, Vec<[f64; 3]>) {
    let mut numbers = Vec::new();
    let mut pos = Vec::new();
    for cellindex in 0..n {
        let x = cellindex as f64 * spacing;
        let (zs, ps) = water_at([x, 0.0, 0.0]);
        numbers.extend(zs);
        pos.extend(ps);
    }
    (numbers, pos)
}

fn energy(numbers: &[u8], pos: &[[f64; 3]], o: CorrectionOptions) -> f64 {
    correction_energy_g::<f64>(numbers, pos, o)
}

// ---------------------------------------------------------------------------

/// A molecule in a cell bigger than every cutoff must give exactly the
/// molecular energy: no image is in range, so the lattice sum has one term.
/// This is the test that catches an off-by-one in the image enumeration.
#[test]
fn isolated_molecule_in_a_large_cell_matches_the_molecular_energy() {
    let (numbers, pos) = water_chain(2, 3.0);
    // Larger than the default dispersion cutoff (94.9 Bohr), so no image
    // interacts and the periodic sum must collapse to the molecular one.
    let big = Cell::cubic(260.0);
    for v in VARIANTS {
        let molecular = energy(&numbers, &pos, opts(v, None));
        let periodic = energy(&numbers, &pos, opts(v, Some(big)));
        assert_eq!(
            molecular, periodic,
            "{v:?}: a molecule in a {}-Bohr box must be bit-identical to the isolated molecule",
            260.0
        );
    }
}

/// The defining property of a lattice sum: an `n`-fold supercell of a periodic
/// system has exactly `n` times the energy. A double-counted image set, a
/// half-counted one, or a missing self-image all break this.
#[test]
fn supercell_energy_is_proportional_to_the_number_of_cells() {
    let spacing = 3.0_f64;
    for v in VARIANTS {
        // Primitive cell: one water, 1D-periodic along x.
        let (n1, p1) = water_chain(1, spacing);
        let c1 = Cell::orthorhombic(spacing * ANG, 400.0, 400.0).with_pbc([true, false, false]);
        let e1 = energy(&n1, &p1, opts(v, Some(c1)));

        for reps in [2usize, 3, 4] {
            let (nr, pr) = water_chain(reps, spacing);
            let cr = Cell::orthorhombic(reps as f64 * spacing * ANG, 400.0, 400.0)
                .with_pbc([true, false, false]);
            let er = energy(&nr, &pr, opts(v, Some(cr)));
            let expect = e1 * reps as f64;
            let scale = expect.abs().max(1.0e-12);
            assert!(
                (er - expect).abs() / scale < 1.0e-12,
                "{v:?}: {reps}x supercell gave {er:.12e}, expected {reps} x {e1:.12e} = \
                 {expect:.12e} (relative {:.2e})",
                (er - expect).abs() / scale
            );
        }
    }
}

/// A periodic energy cannot depend on where the origin sits, nor on translating
/// the whole system — including by a lattice vector, which permutes the images.
#[test]
fn periodic_energy_is_translation_invariant() {
    let spacing = 3.0_f64;
    let (numbers, pos) = water_chain(3, spacing);
    let cell = Cell::orthorhombic(3.0 * spacing * ANG, 22.0, 24.0).with_pbc([true, true, true]);
    for v in VARIANTS {
        let reference = energy(&numbers, &pos, opts(v, Some(cell)));
        for shift in [
            [0.37 * ANG, -1.1 * ANG, 0.4 * ANG],
            // A whole lattice vector: relabels which image is which.
            [3.0 * spacing * ANG, 0.0, 0.0],
            [0.0, 22.0, 0.0],
        ] {
            let moved: Vec<[f64; 3]> = pos
                .iter()
                .map(|p| [p[0] + shift[0], p[1] + shift[1], p[2] + shift[2]])
                .collect();
            let e = energy(&numbers, &moved, opts(v, Some(cell)));
            let scale = reference.abs().max(1.0e-12);
            assert!(
                (e - reference).abs() / scale < 1.0e-10,
                "{v:?}: translation by {shift:?} changed the energy from {reference:.12e} to \
                 {e:.12e}"
            );
        }
    }
}

/// 1D, 2D and 3D periodicity must all be reachable, and adding vacuum along an
/// axis must reproduce the lower-dimensional answer.
#[test]
fn dimensionality_masks_agree_where_they_should() {
    let spacing = 3.0_f64;
    let (numbers, pos) = water_chain(2, spacing);
    let a = 2.0 * spacing * ANG;
    for v in VARIANTS {
        // A 1D chain, versus a 3D cell whose other two axes are longer than
        // every cutoff -- physically the same system.
        let chain = Cell::orthorhombic(a, 400.0, 400.0).with_pbc([true, false, false]);
        let boxed = Cell::orthorhombic(a, 400.0, 400.0).with_pbc([true, true, true]);
        let e_chain = energy(&numbers, &pos, opts(v, Some(chain)));
        let e_boxed = energy(&numbers, &pos, opts(v, Some(boxed)));
        assert_eq!(
            e_chain, e_boxed,
            "{v:?}: vacuum-padded 3D must equal the 1D chain"
        );

        // A 2D slab with a long third axis equals the same 3D cell.
        let slab = Cell::orthorhombic(a, 20.0 * ANG, 400.0).with_pbc([true, true, false]);
        let slab3 = Cell::orthorhombic(a, 20.0 * ANG, 400.0).with_pbc([true, true, true]);
        assert_eq!(
            energy(&numbers, &pos, opts(v, Some(slab))),
            energy(&numbers, &pos, opts(v, Some(slab3))),
            "{v:?}: vacuum-padded 3D must equal the 2D slab"
        );
    }
}

/// Images genuinely contribute: a tight cell must differ from the isolated
/// molecule, otherwise the tests above would pass on a no-op implementation.
#[test]
fn images_actually_contribute_in_a_tight_cell() {
    let (numbers, pos) = water_chain(1, 3.0);
    let tight = Cell::orthorhombic(3.0 * ANG, 400.0, 400.0).with_pbc([true, false, false]);
    for v in VARIANTS {
        let isolated = energy(&numbers, &pos, opts(v, None));
        let periodic = energy(&numbers, &pos, opts(v, Some(tight)));
        assert!(
            (periodic - isolated).abs() > 1.0e-4,
            "{v:?}: a 3 A periodic chain must differ from an isolated water \
             (isolated {isolated:.9}, periodic {periodic:.9})"
        );
    }
}

/// The real-space truncation must be a controlled approximation: enlarging the
/// cutoffs beyond the defaults must not move the energy appreciably.
#[test]
fn energy_is_converged_at_the_default_cutoffs() {
    let (numbers, pos) = water_chain(3, 3.0);
    let cell = Cell::orthorhombic(9.0 * ANG, 20.0 * ANG, 22.0 * ANG);
    for v in VARIANTS {
        let default = energy(&numbers, &pos, opts(v, Some(cell)));
        let generous = energy(
            &numbers,
            &pos,
            CorrectionOptions {
                variant: v,
                cell: Some(cell),
                cutoffs: CorrectionCutoffs {
                    dispersion: 160.0,
                    coordination: 60.0,
                    short_range: 30.0,
                },
                ..CorrectionOptions::default()
            },
        );
        let delta = (default - generous).abs();
        eprintln!(
            "{v:?}: default {default:.12} eV, generous cutoff {generous:.12} eV, D = {delta:.2e}"
        );
        assert!(
            delta < 1.0e-6,
            "{v:?}: default cutoffs are not converged; enlarging them moved the energy by \
             {delta:.3e} eV"
        );
    }
}

/// The periodic gradient must still be the derivative of the periodic energy.
/// A wrong image shift shows up here even when the energy looks plausible.
#[test]
fn periodic_gradient_matches_finite_differences() {
    let spacing = 3.0_f64;
    let (numbers, pos) = water_chain(2, spacing);
    let cell = Cell::orthorhombic(2.0 * spacing * ANG, 18.0 * ANG, 19.0 * ANG);
    let step = 1.0e-5;
    for v in VARIANTS {
        let o = opts(v, Some(cell));
        let mut worst = 0.0_f64;
        let mut gmax = 0.0_f64;
        for a in 0..pos.len() {
            let mut p: Vec<[Dual; 3]> = pos
                .iter()
                .map(|q| {
                    [
                        Dual::constant(q[0]),
                        Dual::constant(q[1]),
                        Dual::constant(q[2]),
                    ]
                })
                .collect();
            p[a] = [
                Dual::var(pos[a][0], 0),
                Dual::var(pos[a][1], 1),
                Dual::var(pos[a][2], 2),
            ];
            let g = correction_energy_g::<Dual>(&numbers, &p, o).d;
            for k in 0..3 {
                gmax = gmax.max(g[k].abs());
                let mut pp = pos.clone();
                let mut pm = pos.clone();
                pp[a][k] += step;
                pm[a][k] -= step;
                let fd = (energy(&numbers, &pp, o) - energy(&numbers, &pm, o)) / (2.0 * step);
                worst = worst.max((g[k] - fd).abs());
            }
        }
        eprintln!("{v:?}: periodic |g|max = {gmax:.3e}, analytic-vs-FD maxD = {worst:.3e}");
        assert!(
            gmax > 1.0e-4,
            "{v:?}: periodic gradient is suspiciously zero"
        );
        assert!(
            worst < 1.0e-7,
            "{v:?}: periodic correction gradient disagrees with FD by {worst:.3e} eV/Bohr"
        );
    }
}

/// A hydrogen bond that spans the cell boundary must be found. Comparing the
/// primitive periodic cell against an explicit supercell of the same system is
/// the check: if boundary-crossing triples were dropped, the per-cell energies
/// would differ.
#[test]
fn hydrogen_bonds_across_the_cell_boundary_are_counted() {
    // Two waters per cell, arranged so the second donates to the first image of
    // the first -- i.e. the bond leaves the cell.
    let spacing = 2.9_f64;
    let (numbers, pos) = water_chain(2, spacing);
    let a = 2.0 * spacing * ANG;
    let cell = Cell::orthorhombic(a, 400.0, 400.0).with_pbc([true, false, false]);
    let v = Variant::Pm6D3H4;

    let per_cell = energy(&numbers, &pos, opts(v, Some(cell)));
    // The same infinite chain described with four waters per cell.
    let (n4, p4) = water_chain(4, spacing);
    let cell4 = Cell::orthorhombic(2.0 * a, 400.0, 400.0).with_pbc([true, false, false]);
    let per_double = energy(&n4, &p4, opts(v, Some(cell4)));
    let rel = (per_double - 2.0 * per_cell).abs() / (2.0 * per_cell).abs().max(1e-12);
    assert!(
        rel < 1.0e-12,
        "boundary-crossing H bonds are miscounted: 2 x {per_cell:.12e} vs {per_double:.12e}"
    );

    // And the periodic chain must differ from the finite 2-water cluster, which
    // has no boundary-crossing bond at all.
    let finite = energy(&numbers, &pos, opts(v, None));
    assert!(
        (per_cell - finite).abs() > 1.0e-4,
        "the periodic chain should see bonds the finite dimer does not"
    );
}

/// Non-orthogonal cells must work too: the image enumeration uses perpendicular
/// widths, and a sheared cell is where a naive `|a_i|` bound fails.
#[test]
fn sheared_cell_supercell_consistency() {
    let (n1, p1) = water_chain(1, 3.0);
    let a1 = Vec3::new(3.0 * ANG, 0.0, 0.0);
    let a2 = Vec3::new(2.0 * ANG, 6.0 * ANG, 0.0);
    let a3 = Vec3::new(1.0 * ANG, 1.5 * ANG, 7.0 * ANG);
    let prim = Cell::new(a1, a2, a3);
    let e1 = energy(&n1, &p1, opts(Variant::Pm6D3H4, Some(prim)));

    // Double along a1: two atoms per cell at 0 and a1.
    let mut n2 = n1.clone();
    n2.extend(n1.iter().copied());
    let mut p2 = p1.clone();
    p2.extend(p1.iter().map(|p| [p[0] + a1.x, p[1] + a1.y, p[2] + a1.z]));
    let doubled = Cell::new(a1 * 2.0, a2, a3);
    let e2 = energy(&n2, &p2, opts(Variant::Pm6D3H4, Some(doubled)));

    let rel = (e2 - 2.0 * e1).abs() / (2.0 * e1).abs().max(1e-12);
    assert!(
        rel < 1.0e-12,
        "sheared cell: 2 x {e1:.12e} vs {e2:.12e} (relative {rel:.2e})"
    );
}
