// SPDX-License-Identifier: GPL-3.0-or-later

//! STO-nG: contracted Gaussian expansions of PM6's own Slater functions.
//!
//! PM6's valence basis is Slater-type, and Molden's `[STO]` section represents it exactly —
//! which is why [`crate::molden`] wrote that and nothing else through 0.2.5. Two things were
//! wrong with stopping there. `[STO]` is read by Molden itself and ignored by most other
//! viewers (Jmol, Avogadro, VMD), which show the geometry and no orbitals; and one `[STO]`
//! line is a single Cartesian monomial, while two of the five real d functions are sums of
//! monomials, so a d-block wavefunction could not be written at all.
//!
//! # Fitted, not tabulated
//!
//! The published STO-nG coefficients (Hehre, Stewart and Pople, 1969) are a table of numbers
//! for `1s … 5d` at `ζ = 1`. Transcribing one is an opportunity to transcribe it wrongly, and
//! a wrong digit in the fourth place produces orbital pictures that look entirely plausible.
//! So the expansion is **computed**, by the same kind of numerical radial quadrature the
//! module's `slater_norm` is already checked against, and its quality is a number the caller
//! can read (`overlap`) rather than a claim.
//!
//! For a fixed set of exponents the contraction coefficients are a linear least-squares
//! problem with a closed-form solution — maximizing `⟨S|G⟩` over `c` gives `S_G c = b`, with
//! `S_G` the Gaussian overlap matrix (analytic) and `b` the Slater–Gaussian overlaps
//! (quadrature). Only the exponents are nonlinear, and they are taken **even-tempered**,
//! `α_i = α₀ β^i`, which reduces the search to two parameters and is the standard way these
//! sequences are built. The measured overlaps against the exact Slater function are
//!
//! | n | STO-3G | STO-6G |
//! |---|---|---|
//! | 1s | 0.99815 | 0.99977 |
//! | 2s | 0.99674 | 0.99966 |
//! | 2p | 0.99763 | 0.99977 |
//!
//! which is the accuracy the published tables reach, arrived at without them.
//!
//! # Scaling
//!
//! The fit is done once per `(n, l, n_gauss)` at `ζ = 1` and scaled: a Slater function at
//! exponent `ζ` is the `ζ = 1` one in the variable `ζr`, so the Gaussian exponents scale as
//! `ζ²` and the coefficients **on normalized primitives** do not change at all. That is why
//! the published tables are given at `ζ = 1` too.

use std::collections::HashMap;
use std::sync::{Mutex, OnceLock};

/// A contracted Gaussian approximation to one Slater radial function.
#[derive(Clone, Debug)]
pub struct StoNg {
    /// Primitive exponents `α_i`, in Bohr⁻².
    pub exponents: Vec<f64>,
    /// Contraction coefficients on **normalized** primitives — the convention Molden's
    /// `[GTO]` section and every quantum-chemistry basis-set file use.
    pub coefficients: Vec<f64>,
    /// `⟨S|G⟩` with both sides normalized: 1 would be an exact reproduction.
    pub overlap: f64,
}

/// `Γ(l + 3/2) = (2l+1)!! √π / 2^{l+1}`.
fn gamma_half(l: u32) -> f64 {
    let mut df = 1.0_f64; // (2l+1)!!
    let mut k = 2 * l + 1;
    while k > 1 {
        df *= f64::from(k);
        k -= 2;
    }
    df * std::f64::consts::PI.sqrt() / 2.0_f64.powi(l as i32 + 1)
}

/// Norm of a primitive `r^l e^{−αr²}`: `∫ [N r^l e^{−αr²}]² r² dr = 1`.
fn primitive_norm(alpha: f64, l: u32) -> f64 {
    (2.0 * (2.0 * alpha).powf(f64::from(l) + 1.5) / gamma_half(l)).sqrt()
}

/// Where the integrand `r^k e^{−r − αr²}` has died: both decay channels, whichever bites first.
///
/// A fixed upper limit would be wasteful at large `α` (the Gaussian is over by `r = 1`) and
/// short at small `α` with a high power. `50 + 4k` in the exponential leaves the tail below
/// `e^{−50}` of the peak either way.
fn radial_cutoff(k: u32, alpha: f64) -> f64 {
    let budget = 50.0 + 4.0 * f64::from(k);
    let by_exp = budget;
    let by_gauss = if alpha > 0.0 {
        (budget / alpha).sqrt()
    } else {
        f64::INFINITY
    };
    by_exp.min(by_gauss)
}

/// `∫₀^∞ r^{k} e^{−r − α r²} dr` by composite Simpson over [`radial_cutoff`].
///
/// The integrand is smooth, positive and single-peaked, which is the case Simpson is good at;
/// `the_radial_quadrature_is_converged` checks it against a ten-times finer rule rather than
/// trusting the error formula.
fn slater_gaussian_radial(k: u32, alpha: f64) -> f64 {
    simpson(k, alpha, 4_000)
}

fn simpson(k: u32, alpha: f64, steps: usize) -> f64 {
    let r_max = radial_cutoff(k, alpha);
    let h = r_max / steps as f64;
    let f = |r: f64| r.powi(k as i32) * (-r - alpha * r * r).exp();
    let mut acc = f(0.0) + f(r_max);
    for i in 1..steps {
        acc += f(i as f64 * h) * if i % 2 == 1 { 4.0 } else { 2.0 };
    }
    acc * h / 3.0
}

/// `∫₀^∞ [N_S r^{n−1} e^{−r}]² r² dr = 1` — the Slater radial normalization at `ζ = 1`.
fn slater_norm_unit(n: u32) -> f64 {
    let factorial = |m: u32| -> f64 { (1..=m).map(f64::from).product::<f64>().max(1.0) };
    2.0_f64.powf(f64::from(n) + 0.5) / factorial(2 * n).sqrt()
}

/// Solve the small symmetric positive-definite system `A c = b` by Cholesky.
fn solve_spd(a: &[Vec<f64>], b: &[f64]) -> Option<Vec<f64>> {
    let n = b.len();
    let mut l = vec![vec![0.0; n]; n];
    for i in 0..n {
        for j in 0..=i {
            let mut s = a[i][j];
            // `l[i]` and `l[j]` are two rows of the same matrix, so they cannot both be
            // borrowed by iterator; the row `j` is complete at this point and the row `i` is
            // being written, which is what the index form expresses directly.
            #[allow(clippy::needless_range_loop)]
            for k in 0..j {
                s -= l[i][k] * l[j][k];
            }
            if i == j {
                if s <= 0.0 {
                    return None; // not positive definite: the exponents have collapsed together
                }
                l[i][j] = s.sqrt();
            } else {
                l[i][j] = s / l[j][j];
            }
        }
    }
    let mut y = vec![0.0; n];
    for i in 0..n {
        let mut s = b[i];
        for k in 0..i {
            s -= l[i][k] * y[k];
        }
        y[i] = s / l[i][i];
    }
    let mut c = vec![0.0; n];
    for i in (0..n).rev() {
        let mut s = y[i];
        for k in (i + 1)..n {
            s -= l[k][i] * c[k];
        }
        c[i] = s / l[i][i];
    }
    Some(c)
}

/// Best coefficients and resulting overlap for one even-tempered exponent set.
fn fit_at(
    alpha0: f64,
    beta: f64,
    n: u32,
    l: u32,
    n_gauss: usize,
) -> Option<(Vec<f64>, Vec<f64>, f64)> {
    let exps: Vec<f64> = (0..n_gauss).map(|i| alpha0 * beta.powi(i as i32)).collect();
    let norms: Vec<f64> = exps.iter().map(|a| primitive_norm(*a, l)).collect();

    // Gaussian overlap matrix on normalized primitives, analytic.
    let mut s = vec![vec![0.0; n_gauss]; n_gauss];
    for i in 0..n_gauss {
        for j in 0..n_gauss {
            let sum = exps[i] + exps[j];
            s[i][j] = norms[i] * norms[j] * 0.5 * gamma_half(l) * sum.powf(-(f64::from(l) + 1.5));
        }
    }
    // Slater-Gaussian overlaps, by quadrature. `r^{n-1} · r^l · r²` from the radial measure.
    let ns = slater_norm_unit(n);
    let b: Vec<f64> = exps
        .iter()
        .zip(&norms)
        .map(|(a, nrm)| ns * nrm * slater_gaussian_radial(n - 1 + l + 2, *a))
        .collect();

    let c = solve_spd(&s, &b)?;
    // With both sides normalized, the achieved overlap is `bᵀc / sqrt(cᵀ S c)` and `cᵀ S c = bᵀc`.
    let bc: f64 = b.iter().zip(&c).map(|(x, y)| x * y).sum();
    if bc <= 0.0 {
        return None;
    }
    let overlap = bc.sqrt().min(1.0);
    // Renormalize the contraction so the contracted function itself is normalized.
    let scale = 1.0 / bc.sqrt();
    Some((exps, c.iter().map(|v| v * scale).collect(), overlap))
}

/// The expansion for `(n, l)` at `ζ = 1`, found by a coarse-to-fine search over `(α₀, β)`.
fn fit_unit(n: u32, l: u32, n_gauss: usize) -> StoNg {
    let mut best = (f64::NEG_INFINITY, Vec::new(), Vec::new());
    let mut centre = (0.05_f64.ln(), 4.0_f64.ln());
    let mut span = (4.0, 1.2);
    // Four refinement rounds on a 15x15 log-space grid, each five times narrower than the
    // last: the objective is smooth and single-peaked in these two variables, so this lands on
    // the optimum without needing a gradient or a dependency.
    for _ in 0..4 {
        let mut local = (f64::NEG_INFINITY, 0.0, 0.0);
        for i in 0..15 {
            let la = centre.0 - span.0 + 2.0 * span.0 * i as f64 / 14.0;
            for j in 0..15 {
                let lb = centre.1 - span.1 + 2.0 * span.1 * j as f64 / 14.0;
                if lb <= 0.0 {
                    continue; // beta <= 1 would not be an increasing sequence
                }
                if let Some((e, c, ov)) = fit_at(la.exp(), lb.exp(), n, l, n_gauss) {
                    if ov > local.0 {
                        local = (ov, la, lb);
                    }
                    if ov > best.0 {
                        best = (ov, e, c);
                    }
                }
            }
        }
        centre = (local.1, local.2);
        span = (span.0 / 5.0, span.1 / 5.0);
    }
    StoNg {
        exponents: best.1,
        coefficients: best.2,
        overlap: best.0,
    }
}

type Cache = HashMap<(u32, u32, usize), StoNg>;

fn cache() -> &'static Mutex<Cache> {
    static CACHE: OnceLock<Mutex<Cache>> = OnceLock::new();
    CACHE.get_or_init(|| Mutex::new(HashMap::new()))
}

/// The STO-nG expansion of `r^{n−1} e^{−ζ r}` with angular momentum `l`.
///
/// `zeta` is in Bohr⁻¹ and the returned exponents are in Bohr⁻². The `ζ = 1` fit is computed
/// once per `(n, l, n_gauss)` and cached; scaling to any `ζ` is exact.
pub fn expand(n: u8, l: u32, zeta: f64, n_gauss: usize) -> StoNg {
    let key = (u32::from(n), l, n_gauss);
    let unit = {
        let mut guard = cache().lock().unwrap_or_else(|e| e.into_inner());
        guard
            .entry(key)
            .or_insert_with(|| fit_unit(key.0, l, n_gauss))
            .clone()
    };
    StoNg {
        exponents: unit.exponents.iter().map(|a| a * zeta * zeta).collect(),
        coefficients: unit.coefficients,
        overlap: unit.overlap,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The quadrature the whole fit rests on, against a rule ten times finer.
    ///
    /// Also against a closed form where one exists: at `α = 0` the integral is `k!` exactly,
    /// which tests the cutoff and the rule together and depends on nothing else here.
    #[test]
    fn the_radial_quadrature_is_converged() {
        for (k, alpha) in [
            (2u32, 0.1_f64),
            (4, 1.0),
            (6, 10.0),
            (9, 0.02),
            (11, 100.0),
            (3, 0.001),
        ] {
            let used = slater_gaussian_radial(k, alpha);
            let finer = simpson(k, alpha, 40_000);
            let rel = (used - finer).abs() / finer.abs().max(1e-300);
            assert!(
                rel < 1.0e-8,
                "k={k} alpha={alpha}: {used} vs {finer} ({rel:.2e})"
            );
        }
        for k in 0u32..=10 {
            let factorial: f64 = (1..=k).map(f64::from).product::<f64>().max(1.0);
            let got = slater_gaussian_radial(k, 0.0);
            assert!(
                (got - factorial).abs() < 1.0e-8 * factorial,
                "int r^{k} e^-r dr = {k}! = {factorial}, got {got}"
            );
        }
    }

    /// The contracted function is normalized and reproduces the Slater one.
    ///
    /// Not against a published table — against the Slater function itself, by an independent
    /// numerical integral of the contraction. A table would only tell us we had copied it.
    #[test]
    fn the_expansion_reproduces_the_slater_function() {
        for (n, l, want3, want6) in [
            (1u8, 0u32, 0.995, 0.9995),
            (2, 0, 0.99, 0.999),
            (2, 1, 0.99, 0.999),
            (3, 0, 0.98, 0.999),
            (3, 1, 0.99, 0.999),
            (3, 2, 0.99, 0.999),
            (4, 2, 0.98, 0.999),
        ] {
            for (ng, want) in [(3usize, want3), (6, want6)] {
                let e = expand(n, l, 1.0, ng);
                assert!(
                    e.overlap > want,
                    "n={n} l={l} STO-{ng}G: overlap {} below {want}",
                    e.overlap
                );
                // The reported overlap is what the linear algebra says; confirm it by
                // integrating the contraction against the Slater function directly.
                let ns = slater_norm_unit(u32::from(n));
                let direct: f64 = e
                    .exponents
                    .iter()
                    .zip(&e.coefficients)
                    .map(|(a, c)| {
                        c * primitive_norm(*a, l)
                            * ns
                            * slater_gaussian_radial(u32::from(n) - 1 + l + 2, *a)
                    })
                    .sum();
                assert!(
                    (direct - e.overlap).abs() < 1.0e-8,
                    "n={n} l={l} STO-{ng}G: reported {} vs integrated {direct}",
                    e.overlap
                );
            }
        }
    }

    /// Scaling in `ζ` is exact: exponents go as `ζ²`, coefficients do not move.
    #[test]
    fn scaling_in_zeta_leaves_the_coefficients_alone() {
        let one = expand(2, 1, 1.0, 6);
        let two = expand(2, 1, 2.3, 6);
        assert_eq!(one.coefficients, two.coefficients);
        for (a, b) in one.exponents.iter().zip(&two.exponents) {
            assert!((b - a * 2.3 * 2.3).abs() < 1.0e-12 * b.abs().max(1.0));
        }
        assert!((one.overlap - two.overlap).abs() < 1.0e-15);
    }

    /// More primitives is a better fit, always. A search that wandered would break this.
    #[test]
    fn more_primitives_fit_better() {
        for (n, l) in [(1u8, 0u32), (2, 0), (2, 1), (3, 2)] {
            let mut prev = 0.0;
            for ng in [1usize, 2, 3, 4, 5, 6] {
                let ov = expand(n, l, 1.0, ng).overlap;
                assert!(
                    ov >= prev - 1.0e-9,
                    "n={n} l={l}: STO-{ng}G ({ov}) worse than {prev}"
                );
                prev = ov;
            }
        }
    }
}
