// SPDX-License-Identifier: GPL-3.0-or-later

//! The D3 dispersion Hessian in closed form, coordination-number chain rule and all.
//!
//! # What is being differentiated
//!
//! The D3 energy is a sum over pairs of a coefficient times a damped power law,
//!
//! ```text
//! E = −Σ_P C6_P(CN_i, CN_j) · g_P(r_P)
//! g_P(r) = [ s6·f6(r)/r⁶ + s8·k_P·f8(r)/r⁸ ] · Hartree→eV
//! ```
//!
//! and the whole difficulty is that `C6` depends on the geometry **twice**: directly through
//! nothing, and indirectly through both coordination numbers, each of which is itself a sum over
//! all of that atom's neighbours,
//!
//! ```text
//! CN_i = Σ_k w(r_ik),   w(r) = 1 / (1 + exp(−k₁(r_cov,ik/r − 1)))
//! ```
//!
//! So a displacement of atom `a` reaches a pair `P` that does not contain `a` at all, whenever
//! `a` is a coordination neighbour of `i` or `j`. That is the coupling the chain rule has to
//! carry, and the reason a naive implementation reaches for automatic differentiation instead.
//!
//! # The expansion
//!
//! Writing `∂_a` for `∂/∂R_aα` and `∂_b` for `∂/∂R_bβ`, and summing over pairs `P` and over the
//! two members `m, n ∈ {i, j}` of each pair:
//!
//! ```text
//! −∂_a∂_b E =   C6_P [ g″_P (∂_a r_P)(∂_b r_P) + g′_P ∂_a∂_b r_P ]                    (1)
//!             + g′_P Σ_m C6_P^m [ (∂_a r_P)(∂_b CN_m) + (∂_b r_P)(∂_a CN_m) ]         (2)
//!             + g_P  Σ_mn C6_P^mn (∂_a CN_m)(∂_b CN_n)                                (3)
//!             + g_P  Σ_m C6_P^m ∂_a∂_b CN_m                                           (4)
//! ```
//!
//! with `C6^m = ∂C6/∂CN_m` and `C6^mn = ∂²C6/∂CN_m∂CN_n`.
//!
//! Terms (1) and (4) are *local*: (1) touches only `{i, j}`, and (4) only the pairs of the
//! coordination list, so both are scattered as `3 × 3` blocks the way `skeleton_hessian` scatters
//! its own. Term (4) is folded first — `Σ_P g_P C6_P^m` is accumulated **per atom**, so the
//! coordination Hessian is walked once rather than once per dispersion pair.
//!
//! Terms (2) and (3) are the genuinely non-local ones, and they are what an implementation gets
//! wrong: they connect an atom in the pair to an atom that is merely a *neighbour* of the pair,
//! and (3) connects two such neighbours to each other. Both are built from the sparse per-atom
//! `∂CN_m/∂R` vectors rather than from a dense `3N` object.
//!
//! # Where the derivatives come from
//!
//! Every piece is written out rather than differentiated numerically or by AD:
//!
//! * `w′` and `w″` for the coordination weight — a logistic in `1/r`, so the chain rule through
//!   `r_cov/r` has to be carried explicitly and is the easiest place to drop a factor.
//! * `f6`, `f8` and their two derivatives — the zero-damping form `1/(1 + 6(s·r₀/r)^α)`.
//! * `C6` and its two derivatives in `(CN_i, CN_j)` — a Gaussian-weighted ratio
//!   `Σ c·L / Σ L`, so the quotient rule appears at both orders.
//!
//! # Why the reference is the automatic-differentiation path
//!
//! The AD path evaluates the *same* energy function, so agreement between the two is a statement
//! about the differentiation and nothing else — no step size, no truncation, no separate
//! implementation of the physics that could be wrong in the same way. That is a stronger check
//! than a finite difference, and it is why the AD path is kept rather than deleted.

use super::d3::{d3_hessian_pieces, D3Params};
use crate::linalg::Matrix;
use crate::math::Vec3;
use crate::neighbors::{NeighborList, PairImage};

/// `∂²E_disp/∂R∂R` in eV/Bohr², `3N × 3N`.
///
/// `positions` is the Bohr geometry; the neighbour lists carry the periodic images, so this is
/// the lattice sum for a periodic cell and the plain sum for a molecule.
pub fn dispersion_hessian(
    numbers: &[u8],
    positions: &[[f64; 3]],
    params: &D3Params,
    dispersion: &NeighborList,
    coordination: &NeighborList,
) -> Matrix {
    let n = numbers.len();
    let mut h = Matrix::zeros(3 * n, 3 * n);
    let pieces = d3_hessian_pieces(numbers, positions, params, dispersion, coordination);

    // ---- the coordination-number gradient, as a matrix -------------------------------------
    //
    // `g[m, 3a+α] = ∂CN_m/∂R_aα`. Dense in `N × 3N`, which is a third of the Hessian being
    // built, so it is never the binding constraint — and holding it as a matrix is what lets the
    // two non-local terms below be triple products instead of quadruple loops.
    let mut gmat = Matrix::zeros(n, 3 * n);
    for cw in &pieces.coordination {
        let (i, k) = (cw.i, cw.k);
        // One list entry is one physical interaction, added to **both** partners —
        // `coordination_numbers_g` does exactly that, self-images included.
        //
        // For a self-image (`i == k`) the two writes below cancel, which is right: the
        // separation is a lattice vector, so displacing the atom moves it and its image
        // together and its coordination number does not change.
        for m in [i, k] {
            for al in 0..3 {
                gmat[(m, 3 * i + al)] -= cw.dw * cw.unit[al];
                gmat[(m, 3 * k + al)] += cw.dw * cw.unit[al];
            }
        }
    }

    // ---- term (1): the direct radial dependence --------------------------------------------
    for p in &pieces.pairs {
        let (i, j) = (p.i, p.j);
        let e = p.unit;
        let outer = outer_product(e, e);
        let mut block = [[0.0f64; 3]; 3];
        for a in 0..3 {
            for b in 0..3 {
                let delta = if a == b { 1.0 } else { 0.0 };
                block[a][b] = -(p.c6 * (p.g2 * outer[a][b] + p.g1 * (delta - outer[a][b]) / p.r));
            }
        }
        scatter_pair(&mut h, i, j, &block);
    }

    // ---- term (4): the coordination Hessian, folded per atom -------------------------------
    //
    // `λ_m = Σ_{P ∋ m} g_P ∂C6_P/∂CN_m`, accumulated per atom so the coordination list is walked
    // once rather than once per dispersion pair.
    let mut lambda = vec![0.0f64; n];
    for p in &pieces.pairs {
        lambda[p.i] -= p.g0 * p.dc6_di;
        lambda[p.j] -= p.g0 * p.dc6_dj;
    }
    for cw in &pieces.coordination {
        let (i, k) = (cw.i, cw.k);
        // Both partners, for the same reason as above; a self-image counts twice.
        let weight = lambda[i] + lambda[k];
        if weight == 0.0 {
            continue;
        }
        let outer = outer_product(cw.unit, cw.unit);
        let mut block = [[0.0f64; 3]; 3];
        for a in 0..3 {
            for b in 0..3 {
                let delta = if a == b { 1.0 } else { 0.0 };
                block[a][b] =
                    weight * (cw.d2w * outer[a][b] + cw.dw * (delta - outer[a][b]) / cw.r);
            }
        }
        scatter_pair(&mut h, i, k, &block);
    }

    // ---- term (3): CN × CN, as −Gᵀ K G ------------------------------------------------------
    //
    // `K[m, n] = Σ_P g_P ∂²C6_P/∂CN_m∂CN_n`. The diagonal entries fold over every pair the atom
    // belongs to; the off-diagonal ones are the genuinely pair-specific coupling, and they are
    // the reason this cannot be reduced to a per-atom quantity — but it *can* be reduced to a
    // matrix.
    let mut kmat = Matrix::zeros(n, n);
    for p in &pieces.pairs {
        let (i, j) = (p.i, p.j);
        kmat[(i, i)] -= p.g0 * p.d2c6_dii;
        kmat[(j, j)] -= p.g0 * p.d2c6_djj;
        kmat[(i, j)] -= p.g0 * p.d2c6_dij;
        kmat[(j, i)] -= p.g0 * p.d2c6_dij;
    }

    // ---- term (2): r × CN, as −(Sᵀ G + Gᵀ S) ------------------------------------------------
    //
    // `S[m, aα] = Σ_P g′_P (∂C6_P/∂CN_m)(∂r_P/∂R_aα)`, with `∂r_P/∂R_i = −e` and `∂r_P/∂R_j = +e`.
    let mut smat = Matrix::zeros(n, 3 * n);
    for p in &pieces.pairs {
        let (i, j) = (p.i, p.j);
        for (m, dc6_dm) in [(i, p.dc6_di), (j, p.dc6_dj)] {
            if dc6_dm == 0.0 {
                continue;
            }
            let w = -(p.g1 * dc6_dm);
            for al in 0..3 {
                smat[(m, 3 * i + al)] -= w * p.unit[al];
                smat[(m, 3 * j + al)] += w * p.unit[al];
            }
        }
    }

    // `Gᵀ (K G) + Sᵀ G + Gᵀ S`, all in one pass over the two products.
    let kg = kmat.matmul(&gmat);
    let term3 = gmat.transpose_matmul_seq(&kg);
    let sg = smat.transpose_matmul_seq(&gmat);
    for a in 0..3 * n {
        for b in 0..3 * n {
            h[(a, b)] += term3[(a, b)] + sg[(a, b)] + sg[(b, a)];
        }
    }

    h
}

/// The D3 dispersion gradient in closed form, `dE/dR_a` in eV/Bohr, added into `gradient`.
///
/// # Why this is not automatic differentiation
///
/// The dispersion energy is `E = −Σ_P C6_P(CN_i, CN_j) g_P(r_ij)`, and every atom's
/// coordination number depends on every neighbour, so it is **not** a few-body term that
/// [`super::term_hessian::scatter_term_gradient`] could handle. Seeding one atom at a time
/// through the whole energy costs `O(N)` evaluations of an `O(N_pairs)` expression, which on a
/// compact system is `O(N³)` — and that is what the correction gradient used to do, on every
/// step of every optimisation and every step of every MD trajectory.
///
/// The chain rule closes it in one pass instead:
///
/// ```text
/// dE/dR_a = −Σ_P C6_P g′_P (∂r_P/∂R_a)  +  Σ_m λ_m (∂CN_m/∂R_a)
/// λ_m     = −Σ_{P ∋ m} g_P (∂C6_P/∂CN_m)
/// ```
///
/// `λ` is folded per atom first, so the coordination list is walked once rather than once per
/// dispersion pair. Both sums are linear in the list lengths, so the whole thing is `O(N²)` on
/// a compact system and `O(N)` on an extended one.
///
/// The pieces, the sign convention and `λ` are all shared with [`dispersion_hessian`] — the
/// same `d3_hessian_pieces` call, the same `−` in front of `C6 g`, the same "both partners"
/// rule for a coordination entry. That sharing is the point: a separately derived first
/// derivative would be a second place for the sign of the coordination term to be wrong.
pub fn dispersion_gradient(
    numbers: &[u8],
    positions: &[[f64; 3]],
    params: &D3Params,
    dispersion: &NeighborList,
    coordination: &NeighborList,
    gradient: &mut [Vec3],
) {
    let n = numbers.len();
    let pieces = d3_hessian_pieces(numbers, positions, params, dispersion, coordination);

    // ---- the direct radial dependence ----
    // `∂r_P/∂R_i = −e`, `∂r_P/∂R_j = +e`, and `E ⊃ −C6 g`, so the signs land the other way.
    for p in &pieces.pairs {
        let step = Vec3::new(p.unit[0], p.unit[1], p.unit[2]) * (p.c6 * p.g1);
        gradient[p.i] += step;
        gradient[p.j] -= step;
    }

    // ---- the coordination-number dependence ----
    let mut lambda = vec![0.0f64; n];
    for p in &pieces.pairs {
        lambda[p.i] -= p.g0 * p.dc6_di;
        lambda[p.j] -= p.g0 * p.dc6_dj;
    }
    for cw in &pieces.coordination {
        let (i, k) = (cw.i, cw.k);
        // One list entry is one physical interaction, added to **both** partners, exactly as
        // `coordination_numbers_g` does. For a self-image (`i == k`) the two writes cancel:
        // the separation is a lattice vector, so the atom and its image move together and the
        // coordination number does not change.
        let weight = lambda[i] + lambda[k];
        if weight == 0.0 {
            continue;
        }
        let step = Vec3::new(cw.unit[0], cw.unit[1], cw.unit[2]) * (weight * cw.dw);
        gradient[i] -= step;
        gradient[k] += step;
    }
}

// ----------------------------------------------------------------------------------------
// small helpers
// ----------------------------------------------------------------------------------------

fn outer_product(a: [f64; 3], b: [f64; 3]) -> [[f64; 3]; 3] {
    let mut out = [[0.0; 3]; 3];
    for (i, row) in out.iter_mut().enumerate() {
        for (j, v) in row.iter_mut().enumerate() {
            *v = a[i] * b[j];
        }
    }
    out
}

/// Scatter a `3 × 3` pair block with the `(+,−;−,+)` pattern a two-centre term has.
fn scatter_pair(h: &mut Matrix, i: usize, j: usize, block: &[[f64; 3]; 3]) {
    for (a, row) in block.iter().enumerate() {
        for (b, &v) in row.iter().enumerate() {
            h[(3 * i + a, 3 * i + b)] += v;
            h[(3 * j + a, 3 * j + b)] += v;
            h[(3 * i + a, 3 * j + b)] -= v;
            h[(3 * j + a, 3 * i + b)] -= v;
        }
    }
}

/// One dispersion pair, with everything the Hessian needs already differentiated.
pub struct PairPiece {
    pub i: usize,
    pub j: usize,
    pub r: f64,
    /// Unit vector from `i` to `j` (including the image shift).
    pub unit: [f64; 3],
    /// The lattice shift (Bohr) placing `j` in the image this entry describes.
    ///
    /// The magnitude is already folded into `r` and `unit`; the shift is kept because the
    /// *phase* a phonon puts on this pair depends on which image it is, and that cannot be
    /// recovered from a distance.
    pub shift: [f64; 3],
    pub c6: f64,
    /// `g`, `g′`, `g″` — the damped power law and its two radial derivatives, in eV.
    pub g0: f64,
    pub g1: f64,
    pub g2: f64,
    pub dc6_di: f64,
    pub dc6_dj: f64,
    pub d2c6_dii: f64,
    pub d2c6_dij: f64,
    pub d2c6_djj: f64,
}

/// One coordination-list entry, with the weight function differentiated twice.
pub struct CoordPiece {
    pub i: usize,
    pub k: usize,
    pub r: f64,
    pub unit: [f64; 3],
    /// The lattice shift (Bohr) placing `k` in the image this entry describes. See
    /// [`PairPiece::shift`].
    pub shift: [f64; 3],
    pub dw: f64,
    pub d2w: f64,
}

pub struct HessianPieces {
    pub pairs: Vec<PairPiece>,
    pub coordination: Vec<CoordPiece>,
}

/// Unit vector and distance for a neighbour-list entry.
pub(crate) fn pair_geometry(positions: &[[f64; 3]], p: &PairImage) -> (f64, [f64; 3]) {
    let d = [
        positions[p.j][0] + p.shift[0] - positions[p.i][0],
        positions[p.j][1] + p.shift[1] - positions[p.i][1],
        positions[p.j][2] + p.shift[2] - positions[p.i][2],
    ];
    let r = (d[0] * d[0] + d[1] * d[1] + d[2] * d[2]).sqrt();
    if r < 1.0e-12 {
        return (r, [0.0, 0.0, 0.0]);
    }
    (r, [d[0] / r, d[1] / r, d[2] / r])
}

// ----------------------------------------------------------------------------------------
// The same expansion at a wavevector
// ----------------------------------------------------------------------------------------

/// `a + scale * b`, element-wise.
fn axpy_into(mut a: Matrix, scale: f64, b: &Matrix) -> Matrix {
    for (x, y) in a.as_mut_slice().iter_mut().zip(b.as_slice()) {
        *x += scale * y;
    }
    a
}

/// Complex `(n x n) * (n x 3n)`.
fn cmul(a: (&Matrix, &Matrix), b: (&Matrix, &Matrix)) -> (Matrix, Matrix) {
    (
        axpy_into(a.0.matmul(b.0), -1.0, &a.1.matmul(b.1)),
        axpy_into(a.0.matmul(b.1), 1.0, &a.1.matmul(b.0)),
    )
}

/// Complex `A^dagger B` for two `n x 3n` matrices, giving `3n x 3n`.
fn cadjoint_mul(a: (&Matrix, &Matrix), b: (&Matrix, &Matrix)) -> (Matrix, Matrix) {
    (
        axpy_into(
            a.0.transpose_matmul_seq(b.0),
            1.0,
            &a.1.transpose_matmul_seq(b.1),
        ),
        axpy_into(
            a.0.transpose_matmul_seq(b.1),
            -1.0,
            &a.1.transpose_matmul_seq(b.0),
        ),
    )
}

/// `Phi_disp(q)`, the dispersion contribution to the dynamical matrix, `3N x 3N` Hermitian,
/// returned as `(real, imaginary)` in eV/Bohr².
///
/// # Why this is not the `q = 0` matrix with a phase bolted on
///
/// Every contribution to the Hessian is a second derivative with respect to two *instances* —
/// an atom in a definite periodic image — and lands in the home block of those two atoms
/// carrying `e^{iq·(T_n − T_m)}`, the same four-case rule
/// [`bare_perturbation`](crate::pbc::dfpt::bare_perturbation) documents for the electronic
/// part. For terms (1) and (4) that is a phased `3 × 3` scatter and nothing more.
///
/// Terms (2) and (3) are products of gradients, and there the phase does not distribute over
/// the product: it *factorises*. Writing `X(q)[m, a] = Σ_T e^{iq·(T_a − T_m)} X[m, a]` for each
/// of the three intermediates, the two non-local terms become `G(q)† K(q) G(q)` and
/// `S(q)† G(q) + G(q)† S(q)` — the same triple products the `q = 0` routine forms, over complex
/// matrices built with the same four-case rule. Every phase is `1` at `q = 0`, so this reduces
/// to [`dispersion_hessian`] exactly, which is what
/// `the_phased_dispersion_reduces_to_the_gamma_hessian` checks rather than assumes.
///
/// # The self-image entry stops cancelling
///
/// At `q = 0` a coordination entry with `i == k` contributes nothing: displacing an atom moves
/// it and its own image together, so the separation — and therefore the coordination number —
/// does not change. At `q ≠ 0` the two carry different phases, the separation *does* change,
/// and the entry contributes. The phased form gets this right by construction; it is the case
/// a "multiply the `q = 0` matrix by a phase" shortcut would silently lose.
///
/// `phase_of` maps a lattice shift (Bohr) to `e^{iq·T}` as `[cos, sin]`.
#[allow(clippy::too_many_arguments)]
pub fn dispersion_hessian_q<P>(
    numbers: &[u8],
    positions: &[[f64; 3]],
    params: &D3Params,
    dispersion: &NeighborList,
    coordination: &NeighborList,
    phase_of: P,
) -> (Matrix, Matrix)
where
    P: Fn([f64; 3]) -> [f64; 2],
{
    let pieces = d3_hessian_pieces(numbers, positions, params, dispersion, coordination);
    dispersion_hessian_q_from_pieces(&pieces, numbers.len(), phase_of)
}

/// [`dispersion_hessian_q`] over pieces that have already been differentiated.
///
/// The pieces depend only on the geometry, so a phonon dispersion computes them **once** and
/// assembles at each `q` — which is what keeps this off the per-`q` critical path. Everything
/// expensive (the `C6` interpolation and its two coordination derivatives, the damping
/// function and its two radial derivatives) lives in the pieces; what remains here is the
/// phased bookkeeping and three matrix products.
pub fn dispersion_hessian_q_from_pieces<P>(
    pieces: &HessianPieces,
    n: usize,
    phase_of: P,
) -> (Matrix, Matrix)
where
    P: Fn([f64; 3]) -> [f64; 2],
{
    let mut hr = Matrix::zeros(3 * n, 3 * n);
    let mut hi = Matrix::zeros(3 * n, 3 * n);

    // ---- the phased coordination-number gradient -------------------------------------------
    let mut g_re = Matrix::zeros(n, 3 * n);
    let mut g_im = Matrix::zeros(n, 3 * n);
    for cw in &pieces.coordination {
        let (i, k) = (cw.i, cw.k);
        let ph = phase_of(cw.shift);
        let conj = [ph[0], -ph[1]];
        // One list entry is one physical interaction, added to **both** partners, exactly as
        // `coordination_numbers_g` does. The phases are measured from the cell of the atom
        // whose coordination number this row is: `i` sits at 0 and `k` at `T`.
        for (m, from_k) in [(i, false), (k, true)] {
            let (p_i, p_k) = if from_k {
                (conj, [1.0, 0.0])
            } else {
                ([1.0, 0.0], ph)
            };
            for al in 0..3 {
                let v = cw.dw * cw.unit[al];
                g_re[(m, 3 * i + al)] -= v * p_i[0];
                g_im[(m, 3 * i + al)] -= v * p_i[1];
                g_re[(m, 3 * k + al)] += v * p_k[0];
                g_im[(m, 3 * k + al)] += v * p_k[1];
            }
        }
    }

    // ---- term (1): the direct radial dependence --------------------------------------------
    for p in &pieces.pairs {
        let e = p.unit;
        let outer = outer_product(e, e);
        let mut block = [[0.0f64; 3]; 3];
        for a in 0..3 {
            for b in 0..3 {
                let delta = if a == b { 1.0 } else { 0.0 };
                block[a][b] = -(p.c6 * (p.g2 * outer[a][b] + p.g1 * (delta - outer[a][b]) / p.r));
            }
        }
        scatter_pair_q(&mut hr, &mut hi, p.i, p.j, phase_of(p.shift), &block);
    }

    // ---- term (4): the coordination Hessian, folded per atom -------------------------------
    let mut lambda = vec![0.0f64; n];
    for p in &pieces.pairs {
        lambda[p.i] -= p.g0 * p.dc6_di;
        lambda[p.j] -= p.g0 * p.dc6_dj;
    }
    for cw in &pieces.coordination {
        let weight = lambda[cw.i] + lambda[cw.k];
        if weight == 0.0 {
            continue;
        }
        let outer = outer_product(cw.unit, cw.unit);
        let mut block = [[0.0f64; 3]; 3];
        for a in 0..3 {
            for b in 0..3 {
                let delta = if a == b { 1.0 } else { 0.0 };
                block[a][b] =
                    weight * (cw.d2w * outer[a][b] + cw.dw * (delta - outer[a][b]) / cw.r);
            }
        }
        scatter_pair_q(&mut hr, &mut hi, cw.i, cw.k, phase_of(cw.shift), &block);
    }

    // ---- term (3): CN x CN, as G(q)^dagger K(q) G(q) ---------------------------------------
    let mut k_re = Matrix::zeros(n, n);
    let mut k_im = Matrix::zeros(n, n);
    for p in &pieces.pairs {
        let (i, j) = (p.i, p.j);
        let ph = phase_of(p.shift);
        k_re[(i, i)] -= p.g0 * p.d2c6_dii;
        k_re[(j, j)] -= p.g0 * p.d2c6_djj;
        let off = p.g0 * p.d2c6_dij;
        k_re[(i, j)] -= off * ph[0];
        k_im[(i, j)] -= off * ph[1];
        k_re[(j, i)] -= off * ph[0];
        k_im[(j, i)] += off * ph[1];
    }

    // ---- term (2): r x CN, as S(q)^dagger G(q) + G(q)^dagger S(q) ---------------------------
    let mut s_re = Matrix::zeros(n, 3 * n);
    let mut s_im = Matrix::zeros(n, 3 * n);
    for p in &pieces.pairs {
        let (i, j) = (p.i, p.j);
        let ph = phase_of(p.shift);
        let conj = [ph[0], -ph[1]];
        for (m, dc6_dm, from_j) in [(i, p.dc6_di, false), (j, p.dc6_dj, true)] {
            if dc6_dm == 0.0 {
                continue;
            }
            let w = -(p.g1 * dc6_dm);
            let (p_i, p_j) = if from_j {
                (conj, [1.0, 0.0])
            } else {
                ([1.0, 0.0], ph)
            };
            for al in 0..3 {
                let v = w * p.unit[al];
                s_re[(m, 3 * i + al)] -= v * p_i[0];
                s_im[(m, 3 * i + al)] -= v * p_i[1];
                s_re[(m, 3 * j + al)] += v * p_j[0];
                s_im[(m, 3 * j + al)] += v * p_j[1];
            }
        }
    }

    let kg = cmul((&k_re, &k_im), (&g_re, &g_im));
    let term3 = cadjoint_mul((&g_re, &g_im), (&kg.0, &kg.1));
    let sg = cadjoint_mul((&s_re, &s_im), (&g_re, &g_im));
    let gs = cadjoint_mul((&g_re, &g_im), (&s_re, &s_im));
    for a in 0..3 * n {
        for b in 0..3 * n {
            hr[(a, b)] += term3.0[(a, b)] + sg.0[(a, b)] + gs.0[(a, b)];
            hi[(a, b)] += term3.1[(a, b)] + sg.1[(a, b)] + gs.1[(a, b)];
        }
    }

    (hr, hi)
}

/// [`scatter_pair`] at a wavevector.
///
/// The diagonal blocks join an instance to itself, so they carry no phase; the off-diagonal
/// ones join cell `0` to cell `T` and carry `e^{±iq·T}`.
fn scatter_pair_q(
    hr: &mut Matrix,
    hi: &mut Matrix,
    i: usize,
    j: usize,
    phase: [f64; 2],
    block: &[[f64; 3]; 3],
) {
    for (a, row) in block.iter().enumerate() {
        for (b, &v) in row.iter().enumerate() {
            hr[(3 * i + a, 3 * i + b)] += v;
            hr[(3 * j + a, 3 * j + b)] += v;
            hr[(3 * i + a, 3 * j + b)] -= v * phase[0];
            hi[(3 * i + a, 3 * j + b)] -= v * phase[1];
            hr[(3 * j + a, 3 * i + b)] -= v * phase[0];
            hi[(3 * j + a, 3 * i + b)] += v * phase[1];
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::corrections::{dispersion_params, CorrectionCutoffs, CorrectionNeighbors, Variant};
    use crate::pbc::Cell;

    /// A water chain, so the dispersion and coordination lists genuinely reach across the cell
    /// boundary and the phases have something to act on.
    fn water_chain() -> (Vec<u8>, Vec<[f64; 3]>, Cell) {
        let ang = 1.0 / crate::constants::BOHR_TO_ANGSTROM;
        let numbers = vec![8, 1, 1, 8, 1, 1];
        let positions: Vec<[f64; 3]> = [
            [0.000, 0.000, 0.000],
            [0.958, 0.000, 0.000],
            [-0.240, 0.927, 0.000],
            [2.800, 0.300, 0.000],
            [3.758, 0.300, 0.000],
            [2.560, 1.227, 0.000],
        ]
        .iter()
        .map(|p| [p[0] * ang, p[1] * ang, p[2] * ang])
        .collect();
        (
            numbers,
            positions,
            Cell::orthorhombic(5.6 * ang, 12.0 * ang, 12.0 * ang),
        )
    }

    fn setup() -> (Vec<u8>, Vec<[f64; 3]>, Cell, CorrectionNeighbors) {
        let (numbers, positions, cell) = water_chain();
        let nb = CorrectionNeighbors::from_triples(
            &positions,
            Some(&cell),
            CorrectionCutoffs::default(),
        );
        (numbers, positions, cell, nb)
    }

    /// At `q = 0` every phase is one, so the phased expansion must return the matrix the
    /// `q = 0` routine returns — and no imaginary part.
    ///
    /// This is the whole check on the phased algebra. The two routines share `d3_hessian_pieces`
    /// and nothing else: the gradient matrix, the `K` and `S` intermediates and the triple
    /// products are all written a second time over complex arithmetic, so agreement here says
    /// the rewrite carries the same expansion.
    #[test]
    fn the_phased_dispersion_reduces_to_the_gamma_hessian() {
        let (numbers, positions, _cell, nb) = setup();
        let params = dispersion_params(Variant::Pm6D3).expect("D3 parameters");
        let want = dispersion_hessian(
            &numbers,
            &positions,
            &params,
            &nb.dispersion,
            &nb.coordination,
        );
        let (re, im) = dispersion_hessian_q(
            &numbers,
            &positions,
            &params,
            &nb.dispersion,
            &nb.coordination,
            |_| [1.0, 0.0],
        );
        let worst_re = want
            .as_slice()
            .iter()
            .zip(re.as_slice())
            .fold(0.0_f64, |w, (x, y)| w.max((x - y).abs()));
        let worst_im = im.as_slice().iter().fold(0.0_f64, |w, x| w.max(x.abs()));
        let scale = want.as_slice().iter().fold(0.0_f64, |w, x| w.max(x.abs()));
        assert!(
            scale > 1.0e-8,
            "the fixture has no dispersion Hessian to compare"
        );
        assert!(
            worst_re < 1.0e-10 * scale.max(1.0),
            "phased dispersion differs from the Gamma one by {worst_re:.3e} (scale {scale:.3e})"
        );
        assert!(worst_im < 1.0e-12, "q = 0 must be real, saw {worst_im:.3e}");
    }

    /// Away from the zone centre the result must still be Hermitian, and `D(-q)` must be the
    /// conjugate of `D(q)`. Both are properties of the phase bookkeeping rather than of the
    /// physics, which is exactly why a wrong sign somewhere would show up here and nowhere in
    /// the frequencies.
    #[test]
    fn the_phased_dispersion_is_hermitian_and_conjugate_symmetric() {
        let (numbers, positions, cell, nb) = setup();
        let params = dispersion_params(Variant::Pm6D3).expect("D3 parameters");
        let phase_for = |q: f64| {
            move |shift: [f64; 3]| {
                let t = crate::pbc::dfpt::pair_translation(shift, &cell);
                let a = crate::pbc::dfpt::q_phase([q, 0.0, 0.0], t);
                [a.cos(), a.sin()]
            }
        };
        for q in [0.25_f64, 0.5, -0.37] {
            let (re, im) = dispersion_hessian_q(
                &numbers,
                &positions,
                &params,
                &nb.dispersion,
                &nb.coordination,
                phase_for(q),
            );
            let n = re.rows;
            let mut worst = 0.0_f64;
            for a in 0..n {
                for b in 0..n {
                    worst = worst.max((re[(a, b)] - re[(b, a)]).abs());
                    worst = worst.max((im[(a, b)] + im[(b, a)]).abs());
                }
            }
            assert!(worst < 1.0e-9, "q = {q}: not Hermitian, off by {worst:.3e}");

            let (re_m, im_m) = dispersion_hessian_q(
                &numbers,
                &positions,
                &params,
                &nb.dispersion,
                &nb.coordination,
                phase_for(-q),
            );
            let mut conj = 0.0_f64;
            for a in 0..n {
                for b in 0..n {
                    conj = conj.max((re[(a, b)] - re_m[(a, b)]).abs());
                    conj = conj.max((im[(a, b)] + im_m[(a, b)]).abs());
                }
            }
            assert!(
                conj < 1.0e-9,
                "q = {q}: D(-q) != conj(D(q)), off by {conj:.3e}"
            );
        }
    }

    /// The phase must actually change the answer, or the two tests above would pass on a
    /// routine that ignored `q` entirely.
    #[test]
    fn the_phase_changes_the_dispersion_hessian() {
        let (numbers, positions, cell, nb) = setup();
        let params = dispersion_params(Variant::Pm6D3).expect("D3 parameters");
        let (re0, _) = dispersion_hessian_q(
            &numbers,
            &positions,
            &params,
            &nb.dispersion,
            &nb.coordination,
            |_| [1.0, 0.0],
        );
        let (re_h, im_h) = dispersion_hessian_q(
            &numbers,
            &positions,
            &params,
            &nb.dispersion,
            &nb.coordination,
            |shift| {
                let t = crate::pbc::dfpt::pair_translation(shift, &cell);
                let a = crate::pbc::dfpt::q_phase([0.5, 0.0, 0.0], t);
                [a.cos(), a.sin()]
            },
        );
        let moved = re0
            .as_slice()
            .iter()
            .zip(re_h.as_slice())
            .fold(0.0_f64, |w, (x, y)| w.max((x - y).abs()));
        let imag = im_h.as_slice().iter().fold(0.0_f64, |w, x| w.max(x.abs()));
        eprintln!("q = 1/2 moves the dispersion Hessian by {moved:.3e} eV/Bohr^2");
        assert!(
            moved > 1.0e-6,
            "the zone-boundary dispersion Hessian is indistinguishable from the Gamma one"
        );
        // At q = 1/2 every phase is real (+-1), so the imaginary part vanishes -- which is a
        // statement about that particular q, not about the implementation.
        assert!(imag < 1.0e-12, "q = 1/2 phases are real, saw {imag:.3e}");
    }
}
