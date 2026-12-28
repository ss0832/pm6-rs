// SPDX-License-Identifier: GPL-3.0-or-later

//! Dense linear algebra: a row-major `Matrix` wrapper plus the solvers the SCF needs.
//!
//! The heavy O(n³) work — the symmetric eigendecomposition
//! and the LU solve — is delegated to **faer** (pure Rust; no LAPACK/BLAS). Only a tiny
//! pivot-guarded Gaussian elimination for the DIIS coefficient system lives in `scf.rs`,
//! where faer's non-erroring behaviour on the near-singular DIIS matrix is undesirable.

use crate::error::{Pm6Error, Result};

/// Row-major dense matrix.
#[derive(Clone, Debug, PartialEq)]
pub struct Matrix {
    pub rows: usize,
    pub cols: usize,
    data: Vec<f64>,
}

impl Matrix {
    pub fn zeros(rows: usize, cols: usize) -> Self {
        Self {
            rows,
            cols,
            data: vec![0.0; rows * cols],
        }
    }

    pub fn identity(n: usize) -> Self {
        let mut m = Self::zeros(n, n);
        for i in 0..n {
            m[(i, i)] = 1.0;
        }
        m
    }

    pub fn from_row_major(rows: usize, cols: usize, data: Vec<f64>) -> Self {
        assert_eq!(rows * cols, data.len(), "matrix data length mismatch");
        Self { rows, cols, data }
    }

    #[inline]
    pub fn as_slice(&self) -> &[f64] {
        &self.data
    }
    #[inline]
    pub fn as_mut_slice(&mut self) -> &mut [f64] {
        &mut self.data
    }

    pub fn transpose(&self) -> Matrix {
        let mut out = Matrix::zeros(self.cols, self.rows);
        for i in 0..self.rows {
            for j in 0..self.cols {
                out[(j, i)] = self[(i, j)];
            }
        }
        out
    }

    /// Standard `self · other` via faer's blocked/SIMD kernel operating on
    /// **borrowed views** of the row-major data (no per-call copy/conversion), at
    /// the global parallelism. This is the dominant large-N SCF cost (commutator
    /// `FP−PF`, density build).
    pub fn matmul(&self, other: &Matrix) -> Matrix {
        self.matmul_par(other, faer::get_global_parallelism())
    }

    /// Sequential matmul (faer kernel, `Par::Seq`) on borrowed views. Use inside an
    /// already-parallel loop (e.g. the per-perturbation CPHF solve): the outer loop
    /// supplies the parallelism, so each matmul must stay single-threaded — and the
    /// view-based path avoids faer's `Mat::from_fn` copy overhead that dominates
    /// when many small–medium matmuls run in a hot loop.
    pub fn matmul_seq(&self, other: &Matrix) -> Matrix {
        self.matmul_par(other, faer::Par::Seq)
    }

    /// `self^T · other`, at the global parallelism.
    pub fn transpose_matmul(&self, other: &Matrix) -> Matrix {
        self.matmul_with_transposes(other, true, false, faer::get_global_parallelism())
    }

    /// `self · other^T`, at the global parallelism.
    pub fn matmul_transpose(&self, other: &Matrix) -> Matrix {
        self.matmul_with_transposes(other, false, true, faer::get_global_parallelism())
    }

    /// Compute `self^T · other` without materializing `self^T`.
    pub fn transpose_matmul_seq(&self, other: &Matrix) -> Matrix {
        self.matmul_with_transposes(other, true, false, faer::Par::Seq)
    }

    /// Compute `self · other^T` without materializing `other^T`.
    pub fn matmul_transpose_seq(&self, other: &Matrix) -> Matrix {
        self.matmul_with_transposes(other, false, true, faer::Par::Seq)
    }

    fn matmul_par(&self, other: &Matrix, par: faer::Par) -> Matrix {
        self.matmul_with_transposes(other, false, false, par)
    }

    fn matmul_with_transposes(
        &self,
        other: &Matrix,
        transpose_self: bool,
        transpose_other: bool,
        par: faer::Par,
    ) -> Matrix {
        let (m, k_left) = if transpose_self {
            (self.cols, self.rows)
        } else {
            (self.rows, self.cols)
        };
        let (k_right, n) = if transpose_other {
            (other.cols, other.rows)
        } else {
            (other.rows, other.cols)
        };
        assert_eq!(k_left, k_right, "matmul dimension mismatch");
        let k = k_left;
        let mut out = Matrix::zeros(m, n);
        if m == 0 || n == 0 || k == 0 {
            return out;
        }
        let a = faer::MatRef::from_row_major_slice(&self.data, self.rows, self.cols);
        let b = faer::MatRef::from_row_major_slice(&other.data, other.rows, other.cols);
        let a = if transpose_self { a.transpose() } else { a };
        let b = if transpose_other { b.transpose() } else { b };
        let c = faer::MatMut::from_row_major_slice_mut(out.data.as_mut_slice(), m, n);
        faer::linalg::matmul::matmul(c, faer::Accum::Replace, a, b, 1.0, par);
        out
    }

    /// Return `scale · C C^T`, where `C` is the leading `count` columns.
    ///
    /// The occupied-orbital block is a borrowed strided faer view, avoiding the
    /// two dense temporary matrices previously created on every SCF iteration.
    pub fn leading_columns_gram(&self, count: usize, scale: f64) -> Matrix {
        assert!(count <= self.cols, "leading column count out of bounds");
        let mut out = Matrix::zeros(self.rows, self.rows);
        if self.rows == 0 || count == 0 {
            return out;
        }
        let full = faer::MatRef::from_row_major_slice(&self.data, self.rows, self.cols);
        let columns = full.subcols(0, count);
        let target =
            faer::MatMut::from_row_major_slice_mut(out.data.as_mut_slice(), self.rows, self.rows);
        faer::linalg::matmul::matmul(
            target,
            faer::Accum::Replace,
            columns,
            columns.transpose(),
            scale,
            faer::get_global_parallelism(),
        );
        out
    }

    /// Frobenius inner product `Σ_ij A_ij B_ij` (used for energies `½Σ P(H+F)`).
    pub fn frobenius_dot(&self, other: &Matrix) -> f64 {
        debug_assert_eq!(self.data.len(), other.data.len());
        self.data.iter().zip(&other.data).map(|(a, b)| a * b).sum()
    }
}

impl std::ops::Index<(usize, usize)> for Matrix {
    type Output = f64;
    #[inline]
    fn index(&self, (i, j): (usize, usize)) -> &f64 {
        &self.data[i * self.cols + j]
    }
}
impl std::ops::IndexMut<(usize, usize)> for Matrix {
    #[inline]
    fn index_mut(&mut self, (i, j): (usize, usize)) -> &mut f64 {
        &mut self.data[i * self.cols + j]
    }
}

/// Symmetric eigendecomposition (faer, pure-Rust — no LAPACK/BLAS).
///
/// Returns `(eigenvalues, eigenvectors)` with eigenvalues in **ascending** order and
/// the eigenvectors as the **columns** of the returned matrix, so `A = V diag(λ) Vᵀ`.
pub fn symmetric_eigen(a: &Matrix) -> Result<(Vec<f64>, Matrix)> {
    let n = a.rows;
    if a.cols != n {
        return Err(Pm6Error::LinearAlgebra(
            "symmetric_eigen requires a square matrix".to_string(),
        ));
    }
    if n == 0 {
        return Ok((Vec::new(), Matrix::zeros(0, 0)));
    }
    let fa = faer::MatRef::from_row_major_slice(a.as_slice(), n, n);
    let eigen = fa
        .self_adjoint_eigen(faer::Side::Lower)
        .map_err(|e| Pm6Error::LinearAlgebra(format!("faer eigendecomposition failed: {e:?}")))?;
    let s = eigen.S();
    let u = eigen.U();
    // Sort eigenpairs into ascending order (the SCF aufbau occupies the lowest orbitals;
    // faer's ordering is not guaranteed ascending, so enforce it here).
    let mut order: Vec<usize> = (0..n).collect();
    order.sort_by(|&i, &j| s[i].partial_cmp(&s[j]).unwrap_or(std::cmp::Ordering::Equal));
    let values: Vec<f64> = order.iter().map(|&k| s[k]).collect();
    let mut vectors = Matrix::zeros(n, n);
    for (new_col, &old_col) in order.iter().enumerate() {
        for i in 0..n {
            vectors[(i, new_col)] = u[(i, old_col)];
        }
    }
    Ok((values, vectors))
}

/// Eigendecomposition of a **complex Hermitian** matrix `A = A_re + i·A_im`.
///
/// Returns `(eigenvalues ascending, Re V, Im V)` with the eigenvectors as
/// columns, so `A V = V diag(λ)`.
///
/// # Method
///
/// A Hermitian `N × N` problem is solved by embedding it in the **real
/// symmetric** `2N × 2N` matrix
///
/// ```text
/// M = [  A_re  −A_im ]
///     [  A_im   A_re ]
/// ```
///
/// whose eigenvalues are those of `A`, each appearing exactly twice, and whose
/// real eigenvector `(u; v)` corresponds to the complex eigenvector `u + i v`.
/// (If `(u; v)` is an eigenvector then so is `(−v; u)`, which is the same
/// complex vector multiplied by `i` — that is the source of the doubling, and
/// why taking every second eigenvalue recovers the spectrum.)
///
/// That embedding is what this used to do, and it cost roughly 4–8× a native
/// complex solver. faer's `c64` `self_adjoint_eigen` turns out to be available
/// in the pinned version, so the embedding is gone and the problem is solved
/// natively; [`hermitian_eigen_embedded`] keeps the old path as the reference a
/// test checks the fast one against.
pub fn hermitian_eigen(a_re: &Matrix, a_im: &Matrix) -> Result<(Vec<f64>, Matrix, Matrix)> {
    let n = a_re.rows;
    if a_re.cols != n || a_im.rows != n || a_im.cols != n {
        return Err(Pm6Error::LinearAlgebra(
            "hermitian_eigen requires two square matrices of equal size".to_string(),
        ));
    }
    if n == 0 {
        return Ok((Vec::new(), Matrix::zeros(0, 0), Matrix::zeros(0, 0)));
    }
    let fa =
        faer::Mat::<faer::c64>::from_fn(n, n, |i, j| faer::c64::new(a_re[(i, j)], a_im[(i, j)]));
    let eigen = fa
        .self_adjoint_eigen(faer::Side::Lower)
        .map_err(|e| Pm6Error::LinearAlgebra(format!("faer Hermitian eigen failed: {e:?}")))?;
    let s = eigen.S();
    let u = eigen.U();
    // faer does not promise ascending order, and every caller here fills bands
    // by index.
    let mut order: Vec<usize> = (0..n).collect();
    order.sort_by(|&i, &j| {
        s[i].re
            .partial_cmp(&s[j].re)
            .unwrap_or(std::cmp::Ordering::Equal)
    });
    let values: Vec<f64> = order.iter().map(|&k| s[k].re).collect();
    let mut re = Matrix::zeros(n, n);
    let mut im = Matrix::zeros(n, n);
    for (k, &src) in order.iter().enumerate() {
        for i in 0..n {
            let v = u[(i, src)];
            re[(i, k)] = v.re;
            im[(i, k)] = v.im;
        }
    }
    Ok((values, re, im))
}

/// The real `2N × 2N` embedding described on [`hermitian_eigen`].
///
/// Superseded by the native complex solver and kept only as an independent
/// second implementation: `the_native_and_embedded_hermitian_solvers_agree`
/// checks the fast path against it, which is a check the fast path cannot
/// perform on itself.
pub fn hermitian_eigen_embedded(
    a_re: &Matrix,
    a_im: &Matrix,
) -> Result<(Vec<f64>, Matrix, Matrix)> {
    let n = a_re.rows;
    if a_re.cols != n || a_im.rows != n || a_im.cols != n {
        return Err(Pm6Error::LinearAlgebra(
            "hermitian_eigen requires two square matrices of equal size".to_string(),
        ));
    }
    if n == 0 {
        return Ok((Vec::new(), Matrix::zeros(0, 0), Matrix::zeros(0, 0)));
    }
    let mut m = Matrix::zeros(2 * n, 2 * n);
    for i in 0..n {
        for j in 0..n {
            m[(i, j)] = a_re[(i, j)];
            m[(i + n, j + n)] = a_re[(i, j)];
            m[(i, j + n)] = -a_im[(i, j)];
            m[(i + n, j)] = a_im[(i, j)];
        }
    }
    let (vals, vecs) = symmetric_eigen(&m)?;
    // Each eigenvalue appears twice; take every second one.
    let mut values = Vec::with_capacity(n);
    let mut re = Matrix::zeros(n, n);
    let mut im = Matrix::zeros(n, n);
    for k in 0..n {
        let src = 2 * k;
        values.push(vals[src]);
        for i in 0..n {
            re[(i, k)] = vecs[(i, src)];
            im[(i, k)] = vecs[(i + n, src)];
        }
        // Renormalise: the 2N-space vector has unit norm, and its two halves
        // together carry the complex vector's norm, so it is already unit —
        // but a degenerate pair can mix, so normalise defensively.
        let norm: f64 = (0..n)
            .map(|i| re[(i, k)].powi(2) + im[(i, k)].powi(2))
            .sum();
        if norm > 0.0 {
            let s = 1.0 / norm.sqrt();
            for i in 0..n {
                re[(i, k)] *= s;
                im[(i, k)] *= s;
            }
        }
    }
    Ok((values, re, im))
}

/// Solve `A x = b` via faer's partial-pivot LU (pure-Rust — no LAPACK/BLAS).
pub fn solve_linear(a: &Matrix, b: &[f64]) -> Result<Vec<f64>> {
    let n = a.rows;
    if a.cols != n || b.len() != n {
        return Err(Pm6Error::LinearAlgebra(
            "solve_linear dimension mismatch".to_string(),
        ));
    }
    if n == 0 {
        return Ok(Vec::new());
    }
    use faer::linalg::solvers::Solve;
    let fa = faer::MatRef::from_row_major_slice(a.as_slice(), n, n);
    let rhs = faer::Mat::<f64>::from_fn(n, 1, |i, _| b[i]);
    let lu = fa.partial_piv_lu();
    let x = lu.solve(&rhs);
    let sol: Vec<f64> = (0..n).map(|i| x[(i, 0)]).collect();
    // faer's LU does not error on a singular/near-singular system (it returns a huge,
    // low-residual solution). The old Gaussian-elimination path returned `Err` on a tiny
    // pivot so DIIS callers using `.ok()` fell back. Reproduce that: reject non-finite or
    // unreasonably large solutions (for a well-posed DIIS system the coefficients are O(1)).
    let bmax = b.iter().fold(0.0_f64, |m, v| m.max(v.abs())).max(1.0);
    if sol.iter().any(|v| !v.is_finite()) || sol.iter().any(|v| v.abs() > 1.0e8 * bmax) {
        return Err(Pm6Error::LinearAlgebra(
            "singular or ill-conditioned linear solve".to_string(),
        ));
    }
    Ok(sol)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn jacobi_diagonalizes_known_matrix() {
        // [[2,1],[1,2]] -> eigenvalues 1, 3.
        let a = Matrix::from_row_major(2, 2, vec![2.0, 1.0, 1.0, 2.0]);
        let (vals, vecs) = symmetric_eigen(&a).unwrap();
        assert!((vals[0] - 1.0).abs() < 1e-10);
        assert!((vals[1] - 3.0).abs() < 1e-10);
        // Reconstruct A = V Λ Vᵀ.
        let mut lam = Matrix::zeros(2, 2);
        lam[(0, 0)] = vals[0];
        lam[(1, 1)] = vals[1];
        let recon = vecs.matmul(&lam).matmul(&vecs.transpose());
        for i in 0..2 {
            for j in 0..2 {
                assert!((recon[(i, j)] - a[(i, j)]).abs() < 1e-10);
            }
        }
    }

    #[test]
    fn eigen_reconstructs_asymmetric_eigenvectors() {
        // Distinct eigenvalues -> eigenvector matrix is NOT symmetric; catches transpose bugs.
        let a = Matrix::from_row_major(3, 3, vec![4.0, 1.0, 2.0, 1.0, 3.0, 0.0, 2.0, 0.0, 1.0]);
        let (vals, vecs) = symmetric_eigen(&a).unwrap();
        // ascending
        assert!(vals[0] <= vals[1] && vals[1] <= vals[2]);
        let mut lam = Matrix::zeros(3, 3);
        for i in 0..3 {
            lam[(i, i)] = vals[i];
        }
        let recon = vecs.matmul(&lam).matmul(&vecs.transpose());
        for i in 0..3 {
            for j in 0..3 {
                assert!((recon[(i, j)] - a[(i, j)]).abs() < 1e-9, "recon[{i}][{j}]");
            }
        }
        // Columns orthonormal.
        for j in 0..3 {
            let nj: f64 = (0..3).map(|i| vecs[(i, j)] * vecs[(i, j)]).sum();
            assert!((nj - 1.0).abs() < 1e-9);
        }
    }

    /// A real symmetric matrix is a Hermitian matrix with zero imaginary part,
    /// so the two solvers must agree exactly on it.
    #[test]
    fn hermitian_eigen_reduces_to_the_real_case() {
        let n = 5;
        let mut a = Matrix::zeros(n, n);
        for i in 0..n {
            for j in 0..=i {
                let v = ((i * 7 + j * 3) as f64).sin() + if i == j { 2.0 } else { 0.0 };
                a[(i, j)] = v;
                a[(j, i)] = v;
            }
        }
        let (real_vals, real_vecs) = symmetric_eigen(&a).unwrap();
        let (herm_vals, vr, vi) = hermitian_eigen(&a, &Matrix::zeros(n, n)).unwrap();
        for (r, h) in real_vals.iter().zip(&herm_vals) {
            assert!((r - h).abs() < 1.0e-10, "{r} vs {h}");
        }
        // The eigenvectors need not come back purely real: a complex eigenvector
        // is defined only up to a phase, and `(0; u)` is `i·(u; 0)`. Compare the
        // phase-invariant quantity instead — |v_ik|, up to an overall sign that
        // the real solver is also free to choose.
        for k in 0..n {
            for i in 0..n {
                let mag = (vr[(i, k)].powi(2) + vi[(i, k)].powi(2)).sqrt();
                assert!(
                    (mag - real_vecs[(i, k)].abs()).abs() < 1.0e-8,
                    "component ({i},{k}): |complex| {mag} vs |real| {}",
                    real_vecs[(i, k)].abs()
                );
            }
        }
    }

    /// `A V = V diag(λ)` in complex arithmetic, for a genuinely complex
    /// Hermitian matrix.
    #[test]
    fn hermitian_eigen_reconstructs_the_matrix() {
        let n = 4;
        let mut re = Matrix::zeros(n, n);
        let mut im = Matrix::zeros(n, n);
        for i in 0..n {
            for j in 0..=i {
                let r = ((i * 5 + j * 2) as f64).cos() + if i == j { 3.0 } else { 0.0 };
                re[(i, j)] = r;
                re[(j, i)] = r;
                // Hermitian: the imaginary part is antisymmetric, zero diagonal.
                let x = if i == j {
                    0.0
                } else {
                    ((i * 3 + j) as f64).sin()
                };
                im[(i, j)] = x;
                im[(j, i)] = -x;
            }
        }
        let (vals, vr, vi) = hermitian_eigen(&re, &im).unwrap();
        assert_eq!(vals.len(), n);
        assert!(vals.windows(2).all(|w| w[0] <= w[1] + 1e-12), "ascending");
        // Check A v_k = lambda_k v_k for each column, in complex arithmetic.
        let mut worst = 0.0_f64;
        for k in 0..n {
            for i in 0..n {
                let (mut ar, mut ai) = (0.0, 0.0);
                for j in 0..n {
                    // (re + i im)(vr + i vi)
                    ar += re[(i, j)] * vr[(j, k)] - im[(i, j)] * vi[(j, k)];
                    ai += re[(i, j)] * vi[(j, k)] + im[(i, j)] * vr[(j, k)];
                }
                worst = worst.max((ar - vals[k] * vr[(i, k)]).abs());
                worst = worst.max((ai - vals[k] * vi[(i, k)]).abs());
            }
        }
        assert!(worst < 1.0e-9, "A v != lambda v, residual {worst:.3e}");
        // Columns must be normalised in the complex sense.
        for k in 0..n {
            let norm: f64 = (0..n)
                .map(|i| vr[(i, k)].powi(2) + vi[(i, k)].powi(2))
                .sum();
            assert!((norm - 1.0).abs() < 1.0e-9, "column {k} norm {norm}");
        }
    }

    #[test]
    fn solve_linear_basic() {
        let a = Matrix::from_row_major(2, 2, vec![3.0, 2.0, 1.0, 2.0]);
        let x = solve_linear(&a, &[7.0, 5.0]).unwrap();
        // 3x+2y=7, x+2y=5 -> x=1, y=2.
        assert!((x[0] - 1.0).abs() < 1e-12);
        assert!((x[1] - 2.0).abs() < 1e-12);
    }

    #[test]
    fn solve_diis_saddle_point() {
        // DIIS-like bordered system: B = [[1,0.5,-1],[0.5,1,-1],[-1,-1,0]], rhs=[0,0,-1].
        // Known solution: c0 = c1 = 0.5, lambda = 0.75.
        let a = Matrix::from_row_major(3, 3, vec![1.0, 0.5, -1.0, 0.5, 1.0, -1.0, -1.0, -1.0, 0.0]);
        let x = solve_linear(&a, &[0.0, 0.0, -1.0]).unwrap();
        eprintln!("DIIS solve: {x:?}");
        assert!((x[0] - 0.5).abs() < 1e-9, "c0={}", x[0]);
        assert!((x[1] - 0.5).abs() < 1e-9, "c1={}", x[1]);
    }

    /// A deterministic Hermitian matrix with a non-trivial imaginary part.
    fn hermitian_sample(n: usize) -> (Matrix, Matrix) {
        let mut re = Matrix::zeros(n, n);
        let mut im = Matrix::zeros(n, n);
        for i in 0..n {
            for j in i..n {
                let r = ((i * 7 + j * 13) % 11) as f64 - 5.0;
                let m = if i == j {
                    0.0
                } else {
                    ((i * 3 + j * 5) % 7) as f64 - 3.0
                };
                re[(i, j)] = r;
                re[(j, i)] = r;
                im[(i, j)] = m;
                im[(j, i)] = -m;
            }
        }
        (re, im)
    }

    /// The native complex solver must agree with the real `2N × 2N` embedding it
    /// replaced.
    ///
    /// The embedding is slow but was validated by everything built on it, so it
    /// is the reference here. Eigenvectors are compared through the matrix they
    /// reconstruct rather than element by element: a degenerate pair can be
    /// rotated arbitrarily within its subspace, and both answers are correct.
    #[test]
    fn the_native_and_embedded_hermitian_solvers_agree() {
        for n in [1usize, 2, 5, 9, 16] {
            let (re, im) = hermitian_sample(n);
            let (fast_vals, fast_re, fast_im) = hermitian_eigen(&re, &im).unwrap();
            let (slow_vals, _, _) = hermitian_eigen_embedded(&re, &im).unwrap();
            for (a, b) in fast_vals.iter().zip(&slow_vals) {
                assert!((a - b).abs() < 1e-9, "n={n}: eigenvalue {a} vs {b}");
            }
            // U diag(λ) U† must rebuild the original matrix.
            for i in 0..n {
                for j in 0..n {
                    let (mut r, mut m) = (0.0, 0.0);
                    for (k, &lam) in fast_vals.iter().enumerate() {
                        let (ar, ai) = (fast_re[(i, k)], fast_im[(i, k)]);
                        let (br, bi) = (fast_re[(j, k)], fast_im[(j, k)]);
                        r += lam * (ar * br + ai * bi);
                        m += lam * (ai * br - ar * bi);
                    }
                    assert!(
                        (r - re[(i, j)]).abs() < 1e-9 && (m - im[(i, j)]).abs() < 1e-9,
                        "n={n} ({i},{j}): rebuilt ({r}, {m}) vs ({}, {})",
                        re[(i, j)],
                        im[(i, j)]
                    );
                }
            }
        }
    }

    /// What the native complex solver saves over the `2N × 2N` embedding.
    ///
    /// A timing measurement, not a correctness check — the agreement is pinned
    /// by `the_native_and_embedded_hermitian_solvers_agree`.
    ///
    /// ```text
    /// cargo test --release --lib hermitian_eigen_cost -- --ignored --nocapture
    /// ```
    #[test]
    #[ignore = "timing measurement"]
    fn hermitian_eigen_cost() {
        use std::time::Instant;
        println!(
            "{:>6} {:>12} {:>12} {:>8}",
            "N", "native ms", "embedded ms", "speedup"
        );
        for n in [32usize, 64, 128, 256] {
            let (re, im) = hermitian_sample(n);
            let reps = if n <= 64 { 20 } else { 5 };
            let t = Instant::now();
            for _ in 0..reps {
                hermitian_eigen(&re, &im).unwrap();
            }
            let fast = t.elapsed().as_secs_f64() / reps as f64 * 1000.0;
            let t = Instant::now();
            for _ in 0..reps {
                hermitian_eigen_embedded(&re, &im).unwrap();
            }
            let slow = t.elapsed().as_secs_f64() / reps as f64 * 1000.0;
            println!("{n:6} {fast:12.3} {slow:12.3} {:8.2}x", slow / fast);
        }
    }

    /// With no imaginary part the Hermitian solver must reproduce the real
    /// symmetric one — that identity is what makes the Γ point of the k-point
    /// path agree with the real Γ code.
    #[test]
    fn a_real_matrix_gives_the_real_symmetric_eigenvalues() {
        let n = 7;
        let (re, _) = hermitian_sample(n);
        let zero = Matrix::zeros(n, n);
        let (cv, _, _) = hermitian_eigen(&re, &zero).unwrap();
        let (rv, _) = symmetric_eigen(&re).unwrap();
        for (a, b) in cv.iter().zip(&rv) {
            assert!((a - b).abs() < 1e-10, "complex {a} vs real {b}");
        }
    }
}
