// SPDX-License-Identifier: GPL-3.0-or-later
//! The D3 dispersion Hessian in closed form, against automatic differentiation of the same energy.
//!
//! # Why AD is the right reference here
//!
//! A finite difference would confound two things: whether the chain rule was expanded correctly,
//! and how much truncation the step contributed. Forward-mode AD has neither problem — it
//! evaluates the *same* energy function and differentiates it exactly — so any disagreement is a
//! statement about the derivation and nothing else.
//!
//! That is also why the AD path is kept rather than deleted once this one works.
//!
//! # What can go wrong, and therefore what is checked
//!
//! The coordination-number chain rule couples atoms that share no dispersion pair: displacing `a`
//! changes `CN_i`, which changes `C6_ij`, which changes a pair `a` is not in. So the tests below
//! deliberately use geometries where that coupling is large — atoms close enough for `w′(r)` to be
//! substantial — rather than a well-separated cluster where every cross term is numerically zero
//! and a wrong expansion would pass.

use pm6_rs::corrections::d3::D3Params;
use pm6_rs::corrections::d3_hessian::dispersion_hessian;
use pm6_rs::corrections::{CorrectionCutoffs, CorrectionNeighbors};
use pm6_rs::dual2::Dual2;
use pm6_rs::linalg::Matrix;

/// The same quantity by automatic differentiation, one element at a time.
#[allow(clippy::too_many_arguments)] // a Hessian element is (a, k, b, l) by nature
fn ad_element(
    numbers: &[u8],
    pos: &[[f64; 3]],
    params: &D3Params,
    nb: &CorrectionNeighbors,
    a: usize,
    k: usize,
    b: usize,
    l: usize,
) -> f64 {
    let mut p: Vec<[Dual2; 3]> = pos
        .iter()
        .map(|q| {
            [
                Dual2::constant(q[0]),
                Dual2::constant(q[1]),
                Dual2::constant(q[2]),
            ]
        })
        .collect();
    if a == b && k == l {
        p[a][k] = Dual2::var(pos[a][k], 0);
        return pm6_rs::corrections::d3::d3_energy_g::<Dual2>(numbers, &p, params, nb).h[0][0];
    }
    p[a][k] = Dual2::var(pos[a][k], 0);
    p[b][l] = Dual2::var(pos[b][l], 1);
    pm6_rs::corrections::d3::d3_energy_g::<Dual2>(numbers, &p, params, nb).h[0][1]
}

fn neighbours(pos: &[[f64; 3]]) -> CorrectionNeighbors {
    CorrectionNeighbors::from_triples(pos, None, CorrectionCutoffs::default())
}

/// Every element of the analytic Hessian equals the AD one.
fn check(label: &str, numbers: &[u8], pos: &[[f64; 3]], params: &D3Params, tol: f64) -> Matrix {
    let nb = neighbours(pos);
    let h = dispersion_hessian(numbers, pos, params, &nb.dispersion, &nb.coordination);
    let n = numbers.len();
    assert_eq!(h.rows, 3 * n);

    let mut worst = 0.0f64;
    let mut scale = 0.0f64;
    let mut worst_at = (0, 0);
    for a in 0..n {
        for b in 0..n {
            for k in 0..3 {
                for l in 0..3 {
                    let got = h[(3 * a + k, 3 * b + l)];
                    let want = ad_element(numbers, pos, params, &nb, a, k, b, l);
                    let d = (got - want).abs();
                    if d > worst {
                        worst = d;
                        worst_at = (3 * a + k, 3 * b + l);
                    }
                    scale = scale.max(want.abs());
                }
            }
        }
    }
    eprintln!(
        "{label:<28}: worst |Δ| {worst:.3e} eV/Bohr² at {worst_at:?}, largest element {scale:.3e}"
    );
    assert!(
        worst < tol,
        "{label}: the closed-form dispersion Hessian differs from automatic differentiation of \
         the same energy by {worst:.3e} eV/Bohr² at element {worst_at:?} (largest element \
         {scale:.3e}). AD has no step size, so this is the chain rule being wrong, not noise."
    );
    h
}

/// A compact cluster, where the coordination coupling is strong.
#[test]
fn the_closed_form_matches_automatic_differentiation_on_a_compact_cluster() {
    // Deliberately tight: `w'(r)` is largest near the covalent-radius sum, so this is where the
    // CN chain rule actually carries weight. A loose cluster would pass with the cross terms
    // set to zero.
    let numbers = vec![6u8, 1, 1, 8, 1, 7];
    let pos = vec![
        [0.00, 0.00, 0.00],
        [2.05, 0.10, -0.20],
        [-0.70, 1.90, 0.30],
        [2.70, -1.80, 0.40],
        [4.10, -1.60, 1.30],
        [-2.40, -1.10, 1.70],
    ];
    for (name, params) in [
        ("PM6-D3", D3Params::pm6_d3()),
        ("PM6-D3H4", D3Params::pm6_d3h4()),
    ] {
        check(name, &numbers, &pos, &params, 1.0e-9);
    }
}

/// A heavier, denser set: more reference C6 tuples, so the interpolation's second derivatives
/// are exercised rather than sitting near a single dominant Gaussian.
#[test]
fn the_closed_form_matches_automatic_differentiation_for_heavy_elements() {
    let numbers = vec![16u8, 17, 6, 1, 8, 14];
    let pos = vec![
        [0.00, 0.00, 0.00],
        [3.60, 0.20, 0.10],
        [-1.40, 3.10, -0.50],
        [-2.90, 3.60, 1.10],
        [1.20, -3.40, 2.20],
        [4.20, -3.00, -1.80],
    ];
    check(
        "heavy PM6-D3H4",
        &numbers,
        &pos,
        &D3Params::pm6_d3h4(),
        1.0e-9,
    );
}

/// The Hessian is symmetric.
///
/// Not automatic here: terms (2) and (3) of the expansion are assembled from *different*
/// index loops for `(a, b)` and `(b, a)`, so a mistake in either lands asymmetrically. It is
/// the cheapest check that the two non-local terms were written out correctly.
#[test]
fn the_closed_form_hessian_is_symmetric() {
    let numbers = vec![6u8, 1, 1, 8, 1, 7, 16, 17];
    let pos = vec![
        [0.00, 0.00, 0.00],
        [2.05, 0.10, -0.20],
        [-0.70, 1.90, 0.30],
        [2.70, -1.80, 0.40],
        [4.10, -1.60, 1.30],
        [-2.40, -1.10, 1.70],
        [5.90, 1.40, -2.10],
        [-4.20, 2.80, -1.60],
    ];
    let nb = neighbours(&pos);
    let h = dispersion_hessian(
        &numbers,
        &pos,
        &D3Params::pm6_d3h4(),
        &nb.dispersion,
        &nb.coordination,
    );
    let mut worst = 0.0f64;
    for i in 0..h.rows {
        for j in 0..h.rows {
            worst = worst.max((h[(i, j)] - h[(j, i)]).abs());
        }
    }
    eprintln!("symmetry error {worst:.3e} eV/Bohr²");
    assert!(worst < 1.0e-12, "asymmetric by {worst:.3e} eV/Bohr²");
}

/// Translating the whole system changes nothing, so every row block sums to zero.
///
/// The dispersion energy depends only on interatomic distances, so this is exact — and it is the
/// one check that does not need a reference implementation at all. A chain-rule term attached to
/// the wrong atom breaks it immediately, which the AD comparison would also catch but only if the
/// test geometry happened to expose that pair.
#[test]
fn the_closed_form_hessian_obeys_translational_invariance() {
    let numbers = vec![6u8, 1, 1, 8, 1, 7];
    let pos = vec![
        [0.00, 0.00, 0.00],
        [2.05, 0.10, -0.20],
        [-0.70, 1.90, 0.30],
        [2.70, -1.80, 0.40],
        [4.10, -1.60, 1.30],
        [-2.40, -1.10, 1.70],
    ];
    let nb = neighbours(&pos);
    let h = dispersion_hessian(
        &numbers,
        &pos,
        &D3Params::pm6_d3h4(),
        &nb.dispersion,
        &nb.coordination,
    );
    let n = numbers.len();
    let mut worst = 0.0f64;
    for a in 0..n {
        for k in 0..3 {
            for l in 0..3 {
                let s: f64 = (0..n).map(|b| h[(3 * a + k, 3 * b + l)]).sum();
                worst = worst.max(s.abs());
            }
        }
    }
    eprintln!("acoustic sum rule {worst:.3e} eV/Bohr²");
    assert!(
        worst < 1.0e-12,
        "translational invariance is broken by {worst:.3e} eV/Bohr², so a chain-rule term is \
         attached to the wrong atom"
    );
}
