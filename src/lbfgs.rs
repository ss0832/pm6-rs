// SPDX-License-Identifier: GPL-3.0-or-later

//! Limited-memory BFGS with an Armijo backtracking line search, over a plain coordinate
//! vector.
//!
//! Lifted out of [`crate::optimizer`] unchanged so that the periodic relaxation in
//! [`crate::pbc::relax`] runs the same optimizer rather than a second one written to look
//! like it. Nothing here knows what the coordinates *are*: the molecular path passes `3N`
//! Cartesian components, the periodic one passes fractional coordinates followed by six
//! strain components, and the difference lives entirely in the closure that evaluates them.
//!
//! The two-loop recursion, the uphill-direction guard, the `sy > 1e-10` curvature filter and
//! the `c1 = 1e-4` Armijo constant are the ones the molecular optimizer has used since 0.1.2;
//! `tests/molecules.rs` still pins its result against MOPAC's minimum.

use crate::error::Result;

/// What the caller knows about a point: its value, its gradient, and whatever else it wants
/// to carry back out (the converged SCF, say).
pub struct Evaluation<T> {
    pub value: f64,
    pub gradient: Vec<f64>,
    /// The caller's own criterion is met here, for one that `gtol` cannot express.
    pub done: bool,
    pub extra: T,
}

/// Controls shared by every L-BFGS caller.
#[derive(Clone, Debug)]
pub struct LbfgsOptions {
    pub max_iter: usize,
    /// Convergence on the largest gradient component, in the caller's units.
    pub gtol: f64,
    /// How many `(s, y)` pairs to remember.
    pub history: usize,
}

/// One accepted step, for a caller that wants a trajectory.
pub struct Accepted<T> {
    pub x: Vec<f64>,
    pub value: f64,
    pub max_gradient: f64,
    pub extra: T,
}

pub struct LbfgsResult<T> {
    pub x: Vec<f64>,
    pub value: f64,
    pub max_gradient: f64,
    pub extra: T,
    pub converged: bool,
    pub iterations: usize,
    /// The starting point followed by every accepted step.
    pub trajectory: Vec<Accepted<T>>,
}

/// Minimize `evaluate` from `x0`.
///
/// `evaluate` returns the value **and** the gradient at a point: the line search asks for
/// both, and the accepted trial's gradient is the one the L-BFGS update uses. Evaluating the
/// gradient at a trial that is then rejected costs a little; re-solving an SCF at an accepted
/// point to get the gradient the line search could have returned costs twice as much, which
/// is what the molecular optimizer did until 0.2.6.
///
/// An evaluation that fails is treated as a rejected trial rather than as an error, so a line
/// search that walks into a geometry the SCF cannot solve backtracks out of it.
pub fn minimize<T: Clone>(
    x0: Vec<f64>,
    opt: &LbfgsOptions,
    evaluate: impl FnMut(&[f64]) -> Result<Evaluation<T>>,
) -> Result<LbfgsResult<T>> {
    minimize_within(x0, opt, |_, _| 1.0, evaluate)
}

/// [`minimize`], where `longest(x, d)` is the largest fraction of the step `d` from `x` that may
/// be tried.
pub(crate) fn minimize_within<T: Clone>(
    x0: Vec<f64>,
    opt: &LbfgsOptions,
    longest: impl Fn(&[f64], &[f64]) -> f64,
    mut evaluate: impl FnMut(&[f64]) -> Result<Evaluation<T>>,
) -> Result<LbfgsResult<T>> {
    let n = x0.len();
    let mut x = x0;
    let first = evaluate(&x)?;
    let mut g = first.gradient;
    let mut value = first.value;
    let mut extra = first.extra;
    let mut max_grad = max_abs(&g);

    let mut trajectory = vec![Accepted {
        x: x.clone(),
        value,
        max_gradient: max_grad,
        extra: extra.clone(),
    }];

    let mut s_hist: Vec<Vec<f64>> = Vec::new();
    let mut y_hist: Vec<Vec<f64>> = Vec::new();
    let mut rho_hist: Vec<f64> = Vec::new();

    let mut converged = first.done || max_grad < opt.gtol;
    let mut iterations = 0;

    for iter in 0..opt.max_iter {
        iterations = iter + 1;
        if converged {
            iterations = iter;
            break;
        }

        // Two-loop recursion -> search direction d = -H g.
        let mut q = g.clone();
        let m = s_hist.len();
        let mut alpha = vec![0.0; m];
        for i in (0..m).rev() {
            let a = rho_hist[i] * dot(&s_hist[i], &q);
            alpha[i] = a;
            axpy(&mut q, -a, &y_hist[i]);
        }
        let gamma = if m > 0 {
            let sy = dot(&s_hist[m - 1], &y_hist[m - 1]);
            let yy = dot(&y_hist[m - 1], &y_hist[m - 1]);
            if yy > 0.0 {
                sy / yy
            } else {
                1.0
            }
        } else {
            // Cautious first step.
            0.1 / max_grad.max(1.0e-6)
        };
        for v in q.iter_mut() {
            *v *= gamma;
        }
        for i in 0..m {
            let beta = rho_hist[i] * dot(&y_hist[i], &q);
            axpy(&mut q, alpha[i] - beta, &s_hist[i]);
        }
        let mut d: Vec<f64> = q.iter().map(|v| -v).collect();
        if dot(&d, &g) > 0.0 {
            d = g.iter().map(|v| -v).collect();
        }

        let g_dot_d = dot(&g, &d);
        let c1 = 1.0e-4;
        let mut step = longest(&x, &d);
        let mut accepted = None;
        loop {
            let mut trial = x.clone();
            axpy(&mut trial, step, &d);
            if let Ok(e) = evaluate(&trial) {
                if e.value <= value + c1 * step * g_dot_d {
                    accepted = Some((trial, e));
                    break;
                }
            }
            step *= 0.5;
            if step < 1.0e-8 {
                break;
            }
        }
        let Some((x_new, e_new)) = accepted else {
            // No downhill step of any length; stop where we are rather than report progress.
            break;
        };

        let s: Vec<f64> = (0..n).map(|i| x_new[i] - x[i]).collect();
        let y: Vec<f64> = (0..n).map(|i| e_new.gradient[i] - g[i]).collect();
        let sy = dot(&s, &y);
        // Relative, so that a soft variable near its minimum still teaches the model something.
        if sy > 1.0e-10 * (dot(&s, &s) * dot(&y, &y)).sqrt() {
            s_hist.push(s);
            y_hist.push(y);
            rho_hist.push(1.0 / sy);
            if s_hist.len() > opt.history {
                s_hist.remove(0);
                y_hist.remove(0);
                rho_hist.remove(0);
            }
        }

        x = x_new;
        g = e_new.gradient;
        value = e_new.value;
        extra = e_new.extra;
        max_grad = max_abs(&g);
        converged = e_new.done || max_grad < opt.gtol;

        trajectory.push(Accepted {
            x: x.clone(),
            value,
            max_gradient: max_grad,
            extra: extra.clone(),
        });
    }

    Ok(LbfgsResult {
        x,
        value,
        max_gradient: max_grad,
        extra,
        converged,
        iterations,
        trajectory,
    })
}

fn max_abs(v: &[f64]) -> f64 {
    v.iter().fold(0.0_f64, |m, x| m.max(x.abs()))
}

pub(crate) fn dot(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

pub(crate) fn axpy(y: &mut [f64], a: f64, x: &[f64]) {
    for (yi, xi) in y.iter_mut().zip(x) {
        *yi += a * xi;
    }
}
