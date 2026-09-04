// SPDX-License-Identifier: GPL-3.0-or-later

//! Pulay (DIIS) density mixing for the divide-and-conquer SCF.
//!
//! # Why divide-and-conquer needs its own mixer
//!
//! The molecular SCF accelerates on the `[F, P]` commutator, which is the right
//! error vector when one diagonalisation produces one density that commutes with
//! its own Fock matrix at convergence. Divide-and-conquer produces a density
//! assembled from many *separate* local diagonalisations with partition weights,
//! and that assembled density does not commute with the global Fock matrix even
//! at the divide-and-conquer fixed point — so the commutator never goes to zero
//! and is not the residual to extrapolate on.
//!
//! What *does* go to zero is the difference between the input density and the one
//! the subsystems produce from it. That is the residual of the fixed-point map
//! the method actually iterates, so it is the one to use.
//!
//! Measured on water clusters, this takes the iteration count from 28–57 down to
//! roughly what the dense path needs. Plain damping was costing a factor of three
//! to five in total time — invisible in a per-iteration cost measurement, and the
//! whole difference in wall clock.
//!
//! # Shape independence
//!
//! The mixer works on a flat `Vec<f64>`, so the molecular path (one density
//! matrix) and the periodic path (a home block plus one block per lattice
//! translation) use the same code by concatenating whatever they have.

/// Pulay mixer over flattened density vectors.
pub struct PulayMixer {
    /// Trial vectors.
    x: Vec<Vec<f64>>,
    /// Residuals `f(x) − x`.
    r: Vec<Vec<f64>>,
    /// How many past iterations to keep.
    depth: usize,
    /// Fraction of the residual mixed in alongside the extrapolation. Also the
    /// plain damping used before there is any history.
    beta: f64,
}

impl PulayMixer {
    pub fn new(depth: usize, beta: f64) -> Self {
        Self {
            x: Vec::new(),
            r: Vec::new(),
            depth: depth.max(1),
            beta: beta.clamp(0.01, 1.0),
        }
    }

    /// Root-mean-square of the most recent residual, or infinity before the
    /// first step.
    pub fn residual_norm(&self) -> f64 {
        match self.r.last() {
            Some(r) if !r.is_empty() => {
                (r.iter().map(|v| v * v).sum::<f64>() / r.len() as f64).sqrt()
            }
            _ => f64::INFINITY,
        }
    }

    /// Given the input density `x_in` and what the subsystems produced from it,
    /// return the next input density.
    pub fn next(&mut self, x_in: &[f64], x_out: &[f64]) -> Vec<f64> {
        let residual: Vec<f64> = x_out.iter().zip(x_in).map(|(o, i)| *o - *i).collect();
        self.x.push(x_in.to_vec());
        self.r.push(residual);
        if self.x.len() > self.depth {
            self.x.remove(0);
            self.r.remove(0);
        }

        match self.coefficients() {
            Some((start, c)) => {
                let n = x_in.len();
                let mut out = vec![0.0; n];
                for (ci, (xi, ri)) in c.iter().zip(self.x[start..].iter().zip(&self.r[start..])) {
                    for k in 0..n {
                        out[k] += ci * (xi[k] + self.beta * ri[k]);
                    }
                }
                out
            }
            // Not enough history, or a singular fit: fall back to plain damping,
            // which always makes progress even if slowly.
            None => x_in
                .iter()
                .zip(&self.r[self.r.len() - 1])
                .map(|(x, r)| x + self.beta * r)
                .collect(),
        }
    }

    /// Solve the Pulay system, dropping the oldest vectors until it is
    /// well conditioned. Returns `(first vector used, coefficients)`.
    ///
    /// Dropping rather than giving up is the whole difference between a mixer
    /// that helps and one that quietly does nothing. As the SCF converges, the
    /// residuals of successive iterations become nearly parallel — the fast
    /// directions have already died and only the slow one is left — so the fit
    /// matrix goes singular precisely when the extrapolation is most valuable.
    /// Falling back to damping there gives an SCF that accelerates for two
    /// iterations and then crawls, which looks like a working mixer right up
    /// until someone counts the iterations.
    fn coefficients(&self) -> Option<(usize, Vec<f64>)> {
        for start in 0..self.r.len().saturating_sub(1) {
            if let Some(c) = self.solve_from(start) {
                return Some((start, c));
            }
        }
        None
    }

    /// Solve the Pulay system using history from `start` onwards.
    fn solve_from(&self, start: usize) -> Option<Vec<f64>> {
        let r = &self.r[start..];
        let n = r.len();
        if n < 2 {
            return None;
        }
        // The bordered system
        //   [ B  −1 ] [ c ]   [ 0 ]
        //   [ −1  0 ] [ λ ] = [ −1 ]
        // with B_ij = <r_i, r_j>.
        let dim = n + 1;
        let mut a = vec![0.0; dim * dim];
        let mut b = vec![0.0; dim];
        // Scale by the largest diagonal element. The residuals shrink by orders
        // of magnitude as the SCF converges, and an unscaled B becomes numerically
        // singular long before the iteration is finished — at which point the
        // solve silently returns nonsense rather than failing.
        let scale = (0..n)
            .map(|i| dot(&r[i], &r[i]))
            .fold(0.0_f64, f64::max)
            .max(1.0e-300);
        for i in 0..n {
            for j in 0..n {
                a[i * dim + j] = dot(&r[i], &r[j]) / scale;
            }
            a[i * dim + n] = -1.0;
            a[n * dim + i] = -1.0;
        }
        a[n * dim + n] = 0.0;
        b[n] = -1.0;

        let sol = solve_in_place(&mut a, &mut b, dim)?;
        let c = &sol[..n];
        if c.iter().any(|v| !v.is_finite()) {
            return None;
        }
        // Guard against a fit that has blown up, not against a merely large one.
        // Large coefficients are the point: extrapolating a slowly converging
        // direction with eigenvalue `λ` needs coefficients of order `1/(1 − λ)`,
        // which for the stiff directions that make an SCF slow is in the tens or
        // hundreds. A cap tight enough to look prudent rejects exactly the steps
        // worth taking and quietly degrades the mixer to plain damping.
        if c.iter().map(|v| v.abs()).sum::<f64>() > 1.0e3 {
            return None;
        }
        Some(c.to_vec())
    }
}

#[inline]
fn dot(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

/// Gaussian elimination with partial pivoting. Returns `None` on a singular
/// system rather than producing an answer built from a near-zero pivot.
fn solve_in_place(a: &mut [f64], b: &mut [f64], n: usize) -> Option<Vec<f64>> {
    for col in 0..n {
        let (mut best, mut best_val) = (col, a[col * n + col].abs());
        for row in col + 1..n {
            let v = a[row * n + col].abs();
            if v > best_val {
                best = row;
                best_val = v;
            }
        }
        if best_val < 1.0e-10 {
            return None;
        }
        if best != col {
            for k in 0..n {
                a.swap(col * n + k, best * n + k);
            }
            b.swap(col, best);
        }
        let pivot = a[col * n + col];
        for row in col + 1..n {
            let factor = a[row * n + col] / pivot;
            if factor == 0.0 {
                continue;
            }
            for k in col..n {
                a[row * n + k] -= factor * a[col * n + k];
            }
            b[row] -= factor * b[col];
        }
    }
    let mut x = vec![0.0; n];
    for row in (0..n).rev() {
        let mut acc = b[row];
        for k in row + 1..n {
            acc -= a[row * n + k] * x[k];
        }
        x[row] = acc / a[row * n + row];
    }
    Some(x)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// On a linear fixed-point map the mixer must converge, and must do so
    /// faster than the plain damping it falls back to. A mixer that is merely
    /// *stable* is not worth having.
    #[test]
    fn pulay_beats_plain_damping_on_a_stiff_linear_map() {
        // x -> A x + c, with eigenvalues close to 1 in one direction: the case
        // where damping crawls.
        let a = [0.97_f64, 0.0, 0.0, 0.30];
        let c = [0.10_f64, 0.20];
        let apply = |x: &[f64]| vec![a[0] * x[0] + c[0], a[3] * x[1] + c[1]];
        let fixed = [c[0] / (1.0 - a[0]), c[1] / (1.0 - a[3])];

        let converge = |use_pulay: bool| -> usize {
            let mut x = vec![0.0, 0.0];
            let mut m = PulayMixer::new(if use_pulay { 8 } else { 1 }, 0.3);
            for it in 1..=500 {
                let out = apply(&x);
                if (out[0] - fixed[0]).abs() + (out[1] - fixed[1]).abs() < 1.0e-10 {
                    return it;
                }
                x = if use_pulay {
                    m.next(&x, &out)
                } else {
                    x.iter().zip(&out).map(|(a, b)| a + 0.3 * (b - a)).collect()
                };
            }
            usize::MAX
        };

        let with = converge(true);
        let without = converge(false);
        eprintln!("Pulay: {with} iterations, plain damping: {without}");
        assert!(with < usize::MAX, "the mixer must converge at all");
        assert!(
            with * 3 < without,
            "Pulay ({with}) should be several times faster than damping ({without})"
        );
    }

    /// A singular or degenerate history must fall back to damping rather than
    /// producing garbage — repeated identical inputs are the easy way to make
    /// the fit singular.
    #[test]
    fn degenerate_history_falls_back_safely() {
        let mut m = PulayMixer::new(8, 0.3);
        let x = vec![1.0, 2.0, 3.0];
        let out = vec![1.5, 2.5, 3.5];
        let mut next = x.clone();
        for _ in 0..10 {
            next = m.next(&next, &out);
            assert!(
                next.iter().all(|v| v.is_finite()),
                "the mixer must never produce non-finite values"
            );
        }
        // With a constant target the fixed point is that target.
        for (n, o) in next.iter().zip(&out) {
            assert!(
                (n - o).abs() < 1.0e-6,
                "should converge to the constant output"
            );
        }
    }
}
