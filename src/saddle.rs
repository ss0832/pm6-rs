// SPDX-License-Identifier: GPL-3.0-or-later

//! Transition-state (first-order saddle point) optimization by **partitioned rational function
//! optimization** (P-RFO / eigenvector following), driven by the analytic PM6 Hessian.
//!
//! A minimizer walks downhill in every direction; a transition state is a maximum along exactly
//! one direction and a minimum along all others. P-RFO achieves that by diagonalizing the
//! (mass-independent, Eckart-projected) Cartesian Hessian and taking a step that **ascends** the
//! selected mode while **descending** the remaining ones, each through a rational-function
//! (shifted-Newton) formula that stays well behaved even when an eigenvalue has the "wrong" sign.
//!
//! The translation/rotation subspace is projected out of both the gradient and the Hessian at
//! every step ([`crate::hessian`]): without that, the near-zero rotational eigenvalues acquire
//! gradient-proportional (often negative) values away from a stationary point and the search
//! follows a rotation instead of the reaction coordinate.
//!
//! Positions are Bohr, energies eV, gradients eV/Bohr — the crate-internal convention.

use crate::error::{Pm6Error, Result};
use crate::gradient::closed_form_gradient;
use crate::hessian::analytic_hessian;
use crate::linalg::{symmetric_eigen, Matrix};
use crate::math::Vec3;
use crate::params::Pm6Parameters;
use crate::scf::{run_pm6, Pm6Options, Pm6Result};
use crate::system::Molecule;

#[derive(Clone, Debug)]
pub struct SaddleOptions {
    pub max_iter: usize,
    /// Convergence on the max gradient component (eV/Bohr).
    pub gtol: f64,
    /// Initial/maximum trust radius (Bohr).
    pub trust_radius: f64,
    pub max_trust_radius: f64,
    pub min_trust_radius: f64,
    /// Index (0-based, ascending eigenvalue order) of the Hessian mode to maximize along.
    /// `0` — the lowest mode — is the usual reaction coordinate.
    pub follow_mode: usize,
    /// Recompute the analytic Hessian every `hessian_every` steps (`1` = every step, the most
    /// robust and the default; larger values reuse the previous Hessian to save time).
    pub hessian_every: usize,
}

impl Default for SaddleOptions {
    fn default() -> Self {
        Self {
            max_iter: 100,
            gtol: 1.0e-3,
            trust_radius: 0.15,
            max_trust_radius: 0.5,
            min_trust_radius: 0.01,
            follow_mode: 0,
            hessian_every: 1,
        }
    }
}

#[derive(Clone, Debug)]
pub struct SaddleStep {
    pub energy_ev: f64,
    pub heat_of_formation_kcal: f64,
    pub max_gradient: f64,
    /// Number of negative Hessian eigenvalues in the projected (vibrational) subspace.
    pub n_negative: usize,
    pub positions: Vec<Vec3>,
}

#[derive(Clone, Debug)]
pub struct SaddleResult {
    pub molecule: Molecule,
    pub scf: Pm6Result,
    pub converged: bool,
    pub iterations: usize,
    /// Negative eigenvalue count at the final geometry; a genuine transition state has `1`.
    pub n_negative: usize,
    pub trajectory: Vec<SaddleStep>,
}

/// Orthonormal translation/rotation basis in **plain Cartesian** coordinates (no mass weighting):
/// the P-RFO step is taken in Cartesians, so the subspace to remove is the unweighted one.
fn trans_rot_basis(positions: &[Vec3]) -> Vec<Vec<f64>> {
    let nat = positions.len();
    let ndof = 3 * nat;
    let mut centroid = Vec3::zero();
    for p in positions {
        centroid += *p;
    }
    if nat > 0 {
        centroid = centroid / nat as f64;
    }
    let mut raw: Vec<Vec<f64>> = Vec::with_capacity(6);
    for alpha in 0..3 {
        let mut v = vec![0.0; ndof];
        for a in 0..nat {
            v[3 * a + alpha] = 1.0;
        }
        raw.push(v);
    }
    for alpha in 0..3 {
        let mut v = vec![0.0; ndof];
        for a in 0..nat {
            let d = positions[a] - centroid;
            let c = match alpha {
                0 => Vec3::new(0.0, -d.z, d.y),
                1 => Vec3::new(d.z, 0.0, -d.x),
                _ => Vec3::new(-d.y, d.x, 0.0),
            };
            v[3 * a] = c.x;
            v[3 * a + 1] = c.y;
            v[3 * a + 2] = c.z;
        }
        raw.push(v);
    }
    // Modified Gram–Schmidt; drop numerically dependent vectors (linear molecules, single atoms).
    let mut ortho: Vec<Vec<f64>> = Vec::with_capacity(6);
    for mut v in raw {
        for u in &ortho {
            let dot: f64 = v.iter().zip(u).map(|(a, b)| a * b).sum();
            for (vi, ui) in v.iter_mut().zip(u) {
                *vi -= dot * ui;
            }
        }
        let norm: f64 = v.iter().map(|x| x * x).sum::<f64>().sqrt();
        if norm > 1.0e-6 {
            for vi in v.iter_mut() {
                *vi /= norm;
            }
            ortho.push(v);
        }
    }
    ortho
}

/// Remove the span of `basis` from a vector.
fn project_vec(v: &mut [f64], basis: &[Vec<f64>]) {
    for u in basis {
        let dot: f64 = v.iter().zip(u).map(|(a, b)| a * b).sum();
        for (vi, ui) in v.iter_mut().zip(u) {
            *vi -= dot * ui;
        }
    }
}

/// Push the translation/rotation subspace of a Hessian to a large positive eigenvalue so those
/// modes can never be selected as the ascent direction nor produce huge steps: `H ← P H P + σ Σ v vᵀ`.
fn project_hessian(h: &Matrix, basis: &[Vec<f64>], shift: f64) -> Matrix {
    let n = h.rows;
    let mut out = h.clone();
    for v in basis {
        let mut w = vec![0.0; n];
        for i in 0..n {
            let mut s = 0.0;
            for j in 0..n {
                s += out[(i, j)] * v[j];
            }
            w[i] = s;
        }
        let vhv: f64 = w.iter().zip(v).map(|(a, b)| a * b).sum();
        for i in 0..n {
            for j in 0..n {
                out[(i, j)] += -w[i] * v[j] - v[i] * w[j] + vhv * v[i] * v[j];
            }
        }
    }
    // Lift the (now null) subspace well above the chemical spectrum.
    for v in basis {
        for i in 0..n {
            for j in 0..n {
                out[(i, j)] += shift * v[i] * v[j];
            }
        }
    }
    out
}

/// Optimize to a first-order saddle point (transition state) with P-RFO.
///
/// The starting geometry must already be a reasonable guess for the transition state — P-RFO is a
/// *local* saddle-point search, not a reaction-path finder. Convergence is on the max gradient
/// component; the returned [`SaddleResult::n_negative`] should be `1` for a genuine transition
/// state (verify with [`crate::hessian::vibrational_analysis`], whose `n_imaginary` applies the
/// same projection).
pub fn optimize_saddle(
    molecule: &Molecule,
    params: &Pm6Parameters,
    scf_options: &Pm6Options,
    opt: &SaddleOptions,
) -> Result<SaddleResult> {
    let nat = molecule.atoms.len();
    let ndof = 3 * nat;
    if nat < 3 {
        return Err(Pm6Error::InvalidInput(
            "saddle-point optimization needs at least 3 atoms".to_owned(),
        ));
    }
    let mut mol = molecule.clone();
    let mut trust = opt
        .trust_radius
        .clamp(opt.min_trust_radius, opt.max_trust_radius);
    let mut trajectory: Vec<SaddleStep> = Vec::new();
    let mut hessian: Option<Matrix> = None;
    let mut prev_energy: Option<f64> = None;
    let mut prev_predicted: f64 = 0.0;
    let mut converged = false;
    let mut iterations = 0;
    let mut n_negative = 0;

    for iter in 0..opt.max_iter {
        iterations = iter;
        let grad_res = closed_form_gradient(&mol, params, scf_options)?;
        let energy = grad_res.energy_ev;

        // Trust-radius update from the previous step's prediction quality.
        if let Some(e_prev) = prev_energy {
            let actual = energy - e_prev;
            if prev_predicted.abs() > 1.0e-12 {
                let ratio = actual / prev_predicted;
                // Near 1 the quadratic model is good; far from it, shrink.
                if ratio > 0.75 && ratio < 1.5 {
                    trust = (trust * 1.3).min(opt.max_trust_radius);
                } else if !(0.25..=2.0).contains(&ratio) {
                    trust = (trust * 0.5).max(opt.min_trust_radius);
                }
            }
        }

        // Flatten and project the gradient.
        let mut g: Vec<f64> = Vec::with_capacity(ndof);
        for v in &grad_res.gradient {
            g.push(v.x);
            g.push(v.y);
            g.push(v.z);
        }
        let positions: Vec<Vec3> = mol.atoms.iter().map(|a| a.position).collect();
        let basis = trans_rot_basis(&positions);
        project_vec(&mut g, &basis);
        let max_grad = g.iter().fold(0.0_f64, |m, v| m.max(v.abs()));

        // Analytic Hessian (recomputed on the requested cadence).
        if hessian.is_none() || opt.hessian_every <= 1 || iter % opt.hessian_every == 0 {
            hessian = Some(analytic_hessian(&mol, params, scf_options, 1.0e-3)?);
        }
        let h_raw = hessian.as_ref().expect("hessian present");
        // Lift trans/rot far above the vibrational spectrum (eV/Bohr²).
        let h = project_hessian(h_raw, &basis, 1.0e3);
        let (eigs, vecs) = symmetric_eigen(&h)?;
        // Count negatives among the genuine (non-lifted) modes.
        n_negative = eigs.iter().filter(|&&l| l < -1.0e-8).count();

        trajectory.push(SaddleStep {
            energy_ev: energy,
            heat_of_formation_kcal: grad_res.scf.heat_of_formation_kcal,
            max_gradient: max_grad,
            n_negative,
            positions: positions.clone(),
        });

        if max_grad < opt.gtol {
            converged = true;
            break;
        }

        // Gradient in the Hessian eigenbasis: F_k = v_kᵀ g.
        let fcomp: Vec<f64> = (0..ndof)
            .map(|k| (0..ndof).map(|i| vecs[(i, k)] * g[i]).sum::<f64>())
            .collect();

        let t = opt.follow_mode.min(ndof.saturating_sub(1));

        // P-RFO: maximize along mode `t` via the 2×2 RFO root, minimize along the rest via the
        // (n−1) RFO root. Both are shifted-Newton steps, `x_k = −F_k / (λ_k − ν)`.
        let lam_t = eigs[t];
        let f_t = fcomp[t];
        // Ascent root of the 2×2 augmented Hessian: ν+ = (λ + √(λ² + 4F²)) / 2.
        let nu_max = 0.5 * (lam_t + (lam_t * lam_t + 4.0 * f_t * f_t).sqrt());
        // Descent root for the remaining modes. The RFO augmented eigenproblem
        // `[[H, g], [gᵀ, 0]] (x, 1)ᵀ = ν (x, 1)ᵀ` gives `x_k = −F_k/(λ_k − ν)` together with the
        // secular equation `gᵀx = ν`, i.e. **`Σ F²/(λ−ν) + ν = 0`**. We need its lowest root,
        // which lies below `min(0, λ_min)`; there `f` increases from −∞ to +∞, so bisect.
        let nu_min = {
            let lam_min = (0..ndof)
                .filter(|&k| k != t)
                .map(|k| eigs[k])
                .fold(f64::INFINITY, f64::min);
            let f_of = |nu: f64| -> f64 {
                let s: f64 = (0..ndof)
                    .filter(|&k| k != t)
                    .map(|k| {
                        let d = eigs[k] - nu;
                        if d.abs() < 1.0e-12 {
                            0.0
                        } else {
                            fcomp[k] * fcomp[k] / d
                        }
                    })
                    .sum();
                s + nu
            };
            let hi = lam_min.min(0.0) - 1.0e-10;
            let mut lo = hi - 1.0;
            // Walk `lo` down until f(lo) < 0 (f → −∞ as ν → −∞).
            let mut guard = 0;
            while f_of(lo) >= 0.0 && guard < 200 {
                lo = hi - (hi - lo) * 2.0;
                guard += 1;
            }
            let (mut a, mut b) = (lo, hi);
            for _ in 0..200 {
                let m = 0.5 * (a + b);
                if f_of(m) > 0.0 {
                    b = m;
                } else {
                    a = m;
                }
            }
            0.5 * (a + b)
        };

        // Assemble the step in the eigenbasis, then transform back.
        let mut step_eig = vec![0.0; ndof];
        for k in 0..ndof {
            let nu = if k == t { nu_max } else { nu_min };
            let d = eigs[k] - nu;
            step_eig[k] = if d.abs() < 1.0e-12 {
                0.0
            } else {
                -fcomp[k] / d
            };
        }
        let mut step: Vec<f64> = (0..ndof)
            .map(|i| (0..ndof).map(|k| vecs[(i, k)] * step_eig[k]).sum::<f64>())
            .collect();
        // Keep the step inside the trans/rot-free subspace and the trust radius.
        project_vec(&mut step, &basis);
        let norm: f64 = step.iter().map(|x| x * x).sum::<f64>().sqrt();
        if norm > trust && norm > 0.0 {
            let scale = trust / norm;
            for s in step.iter_mut() {
                *s *= scale;
            }
        }

        // Predicted energy change for the next trust-radius update: gᵀs + ½ sᵀHs.
        let gs: f64 = g.iter().zip(&step).map(|(a, b)| a * b).sum();
        let mut hs = vec![0.0; ndof];
        for i in 0..ndof {
            let mut acc = 0.0;
            for j in 0..ndof {
                acc += h[(i, j)] * step[j];
            }
            hs[i] = acc;
        }
        let shs: f64 = step.iter().zip(&hs).map(|(a, b)| a * b).sum();
        prev_predicted = gs + 0.5 * shs;
        prev_energy = Some(energy);

        for (a, atom) in mol.atoms.iter_mut().enumerate() {
            atom.position.x += step[3 * a];
            atom.position.y += step[3 * a + 1];
            atom.position.z += step[3 * a + 2];
        }
    }

    let scf = run_pm6(&mol, params, scf_options)?;
    Ok(SaddleResult {
        molecule: mol,
        scf,
        converged,
        iterations,
        n_negative,
        trajectory,
    })
}
