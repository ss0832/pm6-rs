// SPDX-License-Identifier: GPL-3.0-or-later

//! L-BFGS geometry optimization on the PM6 energy surface (Rust-native), driven by the
//! Hellmann-Feynman nuclear gradient from [`crate::gradient`]. Positions are Bohr
//! internally; gradients are eV/Bohr. For first-order saddle points (transition states)
//! see [`crate::saddle`]; for a periodic cell see [`crate::pbc::relax`].
//!
//! The optimizer itself lives in [`crate::lbfgs`], which knows nothing about molecules. This
//! module is the molecular coordinate system and the energy evaluation; the periodic one
//! supplies fractional coordinates and strain to the same routine, so the two cannot drift.

use crate::error::Result;
use crate::gradient::closed_form_gradient_from;
use crate::lbfgs::{self, Evaluation, LbfgsOptions};
use crate::math::Vec3;
use crate::params::Pm6Parameters;
use crate::scf::{Pm6Options, Pm6Result};
use crate::system::Molecule;

#[derive(Clone, Debug)]
pub struct OptOptions {
    pub max_iter: usize,
    /// Convergence on the max gradient component (eV/Bohr).
    pub gtol: f64,
    /// L-BFGS history length.
    pub history: usize,
    /// Run an SCF stability analysis every `n` energy evaluations. `0` disables it (the default).
    ///
    /// # Why this reports rather than repairs
    ///
    /// A geometry optimization is a search on one energy surface, and which SCF solution the
    /// wavefunction sits in *defines* that surface. Swapping to a lower solution part-way
    /// through moves the surface discontinuously: the L-BFGS curvature history was built on the
    /// old one, the line search's Armijo condition compares energies across the jump, and the
    /// step that follows is taken on a mixture of the two. The optimizer would still converge to
    /// something, and there would be no way to tell from the output that it had.
    ///
    /// So the check runs and the verdict is carried out in [`OptResult::stability`]. A geometry
    /// relaxed on a saddle wavefunction is worth knowing about, and the repair —
    /// [`crate::stability::run_pm6_stable`] — belongs before the optimization, not inside it.
    pub stability_every: usize,
    /// Settings for those checks. Ignored when `stability_every == 0`.
    pub stability: crate::stability::StabilityOptions,
}

impl Default for OptOptions {
    fn default() -> Self {
        Self {
            max_iter: 200,
            gtol: 1.0e-3,
            history: 8,
            stability_every: 0,
            stability: crate::stability::StabilityOptions::default(),
        }
    }
}

impl OptOptions {
    fn lbfgs(&self) -> LbfgsOptions {
        LbfgsOptions {
            max_iter: self.max_iter,
            gtol: self.gtol,
            history: self.history,
        }
    }
}

#[derive(Clone, Debug)]
pub struct OptStep {
    pub energy_ev: f64,
    pub heat_of_formation_kcal: f64,
    pub max_gradient: f64,
    pub positions: Vec<Vec3>,
}

/// What each accepted step carries back out.
///
/// The dense and divide-and-conquer paths converge to the same kind of answer through
/// different result types, and the optimizer needs only what they have in common — plus the
/// dense `Pm6Result` itself, when there is one, because callers have always been able to read
/// it off `OptResult`.
#[derive(Clone, Debug)]
struct StepState {
    scf: Option<Pm6Result>,
    heat_of_formation_kcal: f64,
}

impl StepState {
    fn from_dense(scf: Pm6Result) -> Self {
        Self {
            heat_of_formation_kcal: scf.heat_of_formation_kcal,
            scf: Some(scf),
        }
    }
    fn from_dc(scf: crate::dc::DcResult) -> Self {
        Self {
            scf: None,
            heat_of_formation_kcal: scf.heat_of_formation_kcal,
        }
    }
}

#[derive(Clone, Debug)]
pub struct OptResult {
    pub molecule: Molecule,
    /// The converged dense SCF at the final geometry, or `None` for a divide-and-conquer
    /// relaxation, which does not produce one.
    pub scf: Option<Pm6Result>,
    /// Total energy (eV) at the final geometry, from whichever path ran.
    pub energy_ev: f64,
    pub heat_of_formation_kcal: f64,
    pub converged: bool,
    pub iterations: usize,
    pub trajectory: Vec<OptStep>,
    /// SCF stability at the last checked geometry, when [`OptOptions::stability_every`] asked
    /// for the checks. `None` means none were run, not that the solution is stable.
    pub stability: Option<crate::stability::Stability>,
    /// How many of the checks found the wavefunction to be a saddle.
    ///
    /// Non-zero means part of the relaxation ran on a solution that is not a minimum — the
    /// geometry it reached is the minimum *of that solution*, which may not be the one wanted.
    /// See [`OptOptions::stability_every`] for why this is reported rather than repaired.
    pub stability_unstable_checks: usize,
}

impl OptResult {
    /// Max gradient component (eV/Bohr) at the returned geometry — the quantity `gtol` is
    /// compared against, so a caller can see how close a non-converged run got.
    pub fn max_gradient(&self) -> f64 {
        self.trajectory
            .last()
            .map(|s| s.max_gradient)
            .unwrap_or(f64::NAN)
    }
}

pub fn optimize(
    molecule: &Molecule,
    params: &Pm6Parameters,
    scf_options: &Pm6Options,
    opt: &OptOptions,
) -> Result<OptResult> {
    optimize_with_dc(molecule, params, scf_options, opt, None)
}

/// [`optimize`], optionally through the divide-and-conquer path.
///
/// `dc = Some(..)` relaxes on the divide-and-conquer energy and its analytic gradient rather
/// than the dense ones. It exists because a system large enough to need divide-and-conquer is
/// exactly a system one wants to relax, and until 0.2.6 the two features could not be used
/// together at any level: the optimizer called `closed_form_gradient` unconditionally, so
/// `--dc` was silently ignored by `optimize` and the dense `O(N²)` path ran anyway.
///
/// The **same** L-BFGS runs either way — only the closure that evaluates a point differs — so
/// the two cannot converge to different criteria or take different steps for the same
/// gradient.
pub fn optimize_with_dc(
    molecule: &Molecule,
    params: &Pm6Parameters,
    scf_options: &Pm6Options,
    opt: &OptOptions,
    dc: Option<&crate::dc::DcOptions>,
) -> Result<OptResult> {
    crate::scf::refuse_field_on_ion(molecule, scf_options)?;
    if dc.is_some() && opt.stability_every > 0 {
        return Err(crate::error::Pm6Error::InvalidInput(
            "stability_every has no divide-and-conquer form: the check needs the orbitals of the \
             whole molecule"
                .to_string(),
        ));
    }
    let mut mol = molecule.clone();

    // One SCF per trial point, and the accepted trial's gradient is the one L-BFGS updates
    // with. This used to run `run_pm6` for the line search and then `closed_form_gradient` —
    // which re-runs the same SCF — at the same accepted geometry, so every step solved the
    // identical SCF twice. NDDO's gradient is Hellmann–Feynman over the converged density, so
    // it costs a few percent on top of the SCF that produced it.
    // The stability checks. Kept outside the closure so what they find survives it.
    let mut evaluations = 0usize;
    let mut unstable_checks = 0usize;
    let mut last_stability: Option<crate::stability::Stability> = None;
    // The state followed from point to point. The lowest one is searched for at the first
    // geometry and at the last: the search takes many times as long as the rest of a step, and
    // changing states in the middle would put a jump into the surface being descended.
    let mut near: Option<Pm6Result> = None;

    let mut evaluate = |x: &[f64], mol: &mut Molecule, near: &mut Option<Pm6Result>| {
        set_positions(mol, x);
        match dc {
            None => {
                let g = closed_form_gradient_from(near.as_ref(), mol, params, scf_options)?;
                evaluations += 1;
                if opt.stability_every > 0 && (evaluations - 1).is_multiple_of(opt.stability_every)
                {
                    // On the SCF the gradient just used, so the verdict belongs to the geometry
                    // and wavefunction the optimizer is actually standing on.
                    let s = crate::stability::analyse(
                        mol,
                        params,
                        scf_options,
                        &g.scf,
                        &opt.stability,
                    )?;
                    if !s.stable {
                        unstable_checks += 1;
                    }
                    last_stability = Some(s);
                }
                if near.is_none() {
                    *near = Some(g.scf.clone());
                }
                Ok(Evaluation {
                    value: g.energy_ev,
                    gradient: flatten_grad(&g.gradient),
                    done: false,
                    extra: StepState::from_dense(g.scf),
                })
            }
            Some(d) => {
                let g = crate::dc::gradient::dc_gradient(mol, params, scf_options, d)?;
                Ok(Evaluation {
                    value: g.scf.total_ev,
                    gradient: flatten_grad(&g.gradient),
                    done: false,
                    extra: StepState::from_dc(g.scf),
                })
            }
        }
    };
    let mut settings = opt.lbfgs();
    let mut out = lbfgs::minimize(flatten(&mol), &settings, |x| {
        evaluate(x, &mut mol, &mut near)
    })?;
    // Another state may have come to lie below on the way: go on in that one. Each pass has to
    // end below the last by more than the SCF can blur, and shares the one step budget.
    while dc.is_none() && scf_options.check_stability && out.iterations > 0 {
        let mut fresh: Option<Pm6Result> = None;
        let lower = match evaluate(&out.x, &mut mol, &mut fresh) {
            Ok(e) if e.value < out.value - crate::scf_engine::SAME_STATE => e,
            _ => break,
        };
        near = fresh;
        settings.max_iter = opt.max_iter - out.iterations;
        let mut first = Some(lower);
        let next = lbfgs::minimize(out.x.clone(), &settings, |x| match first.take() {
            Some(e) => Ok(e),
            None => evaluate(x, &mut mol, &mut near),
        })?;
        let moved = next.iterations > 0;
        out.trajectory.pop();
        out.trajectory.extend(next.trajectory);
        out = lbfgs::LbfgsResult {
            trajectory: out.trajectory,
            iterations: out.iterations + next.iterations,
            ..next
        };
        if !moved {
            break;
        }
    }

    set_positions(&mut mol, &out.x);
    let trajectory = out
        .trajectory
        .iter()
        .map(|s| OptStep {
            energy_ev: s.value,
            heat_of_formation_kcal: s.extra.heat_of_formation_kcal,
            max_gradient: s.max_gradient,
            positions: unflatten(&s.x),
        })
        .collect();
    Ok(OptResult {
        molecule: mol,
        energy_ev: out.value,
        heat_of_formation_kcal: out.extra.heat_of_formation_kcal,
        scf: out.extra.scf,
        converged: out.converged,
        iterations: out.iterations,
        trajectory,
        stability: last_stability,
        stability_unstable_checks: unstable_checks,
    })
}

fn flatten(mol: &Molecule) -> Vec<f64> {
    let mut v = Vec::with_capacity(3 * mol.atoms.len());
    for a in &mol.atoms {
        v.push(a.position.x);
        v.push(a.position.y);
        v.push(a.position.z);
    }
    v
}
fn flatten_grad(g: &[Vec3]) -> Vec<f64> {
    let mut v = Vec::with_capacity(3 * g.len());
    for gi in g {
        v.push(gi.x);
        v.push(gi.y);
        v.push(gi.z);
    }
    v
}
fn unflatten(x: &[f64]) -> Vec<Vec3> {
    x.chunks(3).map(|c| Vec3::new(c[0], c[1], c[2])).collect()
}
fn set_positions(mol: &mut Molecule, x: &[f64]) {
    for (i, a) in mol.atoms.iter_mut().enumerate() {
        a.position = Vec3::new(x[3 * i], x[3 * i + 1], x[3 * i + 2]);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn optimizes_water() {
        // MOPAC v23.2.5 PM6 optimization of the same distorted water reaches
        // dHf = -54.30653 kcal/mol.
        let xyz = "3\nwater\nO 0.0 0.0 0.0\nH 1.05 0.0 0.0\nH -0.30 1.02 0.0\n";
        let mol = Molecule::from_xyz_str(xyz, 0.0).unwrap();
        let params = Pm6Parameters::standard().unwrap();
        let res = optimize(
            &mol,
            &params,
            &Pm6Options::default(),
            &OptOptions::default(),
        )
        .unwrap();
        eprintln!(
            "opt H2O: converged={} iters={} dHf={:.3} kcal/mol maxgrad={:.2e}",
            res.converged,
            res.iterations,
            res.heat_of_formation_kcal,
            res.max_gradient()
        );
        assert!(res.converged);
        assert!(res.scf.is_some(), "the dense path must return its SCF");
        assert!((res.heat_of_formation_kcal - (-54.30653)).abs() < 0.05);
        assert!(res.trajectory.last().unwrap().energy_ev < res.trajectory[0].energy_ev);
    }
}
