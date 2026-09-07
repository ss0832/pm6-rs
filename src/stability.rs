// SPDX-License-Identifier: GPL-3.0-or-later
//! SCF stability analysis: is the converged solution a minimum, or a saddle?
//!
//! # Why this exists
//!
//! An SCF iteration finds a *stationary* point of the energy with respect to occupied–virtual
//! orbital rotations. It does not find a minimum, and it has no way to tell the two apart. The
//! difference matters exactly where semiempirical methods are hardest: an open-shell transition
//! metal has several stationary points within a few eV, and which one an iteration lands in
//! depends on the guess, the mixer and the damping rather than on the physics.
//!
//! The 0.2.7 MOPAC oracle made that concrete. Over 200 molecules, pm6-rs and MOPAC agree to
//! `9.5e-4 kcal/mol` on 148 of them and disagree on the rest — and the disagreements are almost
//! all "the two programs converged to different solutions". On Ni(CO)₄ pm6-rs puts −3.02 e on
//! the nickel where MOPAC has −0.36. Comparing energies says which solution is *lower*; it does
//! not say whether either is a minimum. This does.
//!
//! # What is computed
//!
//! The lowest eigenvalue of the **orbital Hessian**
//!
//! ```text
//! A[U]_ai = (ε_a − ε_i) U_ai + [G(ΔP(U))]_ai
//! ```
//!
//! which is the second derivative of the energy with respect to real occupied–virtual rotations.
//! `λ_min > 0` means the solution is a minimum in that space; `λ_min < 0` means it is a saddle,
//! and the eigenvector is the rotation that goes downhill.
//!
//! For the two internal channels **this is the operator the coupled-perturbed solver already
//! applies**: `cphf_apply_a` and `ucphf_apply_a` are `A[U]`, a Hessian solves `A[U] = −G` with
//! them, and this diagonalises the same thing. The triplet channel needs its own operator
//! (`triplet_apply_a`) but reuses the same Fock builder. No new integrals and no new derivatives
//! anywhere — a handful of Fock builds, not a new theory.
//!
//! Every operator here is verified against finite differences of the energy under an orbital
//! rotation, in `crate::hessian`'s tests: the closed-shell, triplet and unrestricted forms each
//! reproduce `d²E/dt²` to a part in `10⁶`.
//!
//! # Nothing here runs unless asked
//!
//! [`analyse`], [`analyse_triplet`] and [`run_pm6_stable`] are opt-in, and
//! [`crate::scf::run_pm6`] is unchanged by their existence.
//! [`crate::optimizer::OptOptions::stability_every`] defaults to `0`, and
//! [`FollowOptions::external`] to `false`.
//!
//! # Scope, in Seeger–Pople terms
//!
//! This is the classification of Seeger and Pople, *J. Chem. Phys.* **66**, 3045 (1977) —
//! "Self-consistent molecular orbital methods. XVIII. Constraints and stability in Hartree–Fock
//! theory". In their notation the electronic Hessian splits into `A` and `B` (the TDHF/RPA
//! matrices), and a solution is stable when `A + B` is positive definite against real rotations
//! and `A − B` against complex ones.
//!
//! Three of their four channels are here:
//!
//! | channel | rotation | operator | entry point |
//! |---|---|---|---|
//! | singlet, real | RHF → RHF | `A + B`, full `G` | [`analyse`] on a closed shell |
//! | triplet, real | RHF → UHF (`κ_α = −κ_β`) | `A + B`, exchange only | [`analyse_triplet`] |
//! | UHF internal | UHF → UHF | `A + B`, both spin blocks | [`analyse`] on an open shell |
//! | real → complex | — | `A − B` | **not implemented** |
//!
//! What makes each of these `A + B` rather than `A` alone is that the response density is built
//! **symmetrically** (`C_v U C_oᵀ` *plus* its transpose). The unrestricted row is the
//! Čížek–Paldus extension of the same construction to coupled α/β rotations.
//!
//! The triplet row keeps only exchange because its rotation moves the spin channels oppositely:
//! the perturbation is then a pure spin density, `ΔP_total = 0`, and the Coulomb operator cannot
//! see it. That cancellation is why stretched H₂ is stable in the singlet channel — there is no
//! lower *closed-shell* solution — and unstable in the triplet one.
//!
//! Real→complex is not implemented: the orbitals here are real throughout.

use crate::error::Result;
use crate::linalg::Matrix;
use crate::params::Pm6Parameters;
use crate::sanity::{Finding, Severity};
use crate::scf::{Pm6Options, Pm6Result};
use crate::system::Molecule;

/// What a stability analysis found.
#[derive(Clone, Debug)]
pub struct Stability {
    /// Lowest curvature of the energy under a unit real occupied–virtual rotation, in eV.
    ///
    /// Positive: a minimum in that space. Negative: a saddle, and [`Self::direction`] is the way
    /// down.
    ///
    /// This is `d²E/dt²` along the softest rotation — the eigenvalue of the orbital Hessian
    /// scaled to the energy, which is `4λ` for a closed shell and `2λ` for an unrestricted one.
    /// Without that scaling the same physical curvature would report as two different numbers
    /// depending on the reference, and both are compared against one [`StabilityOptions::
    /// negative_threshold`].
    pub lowest_ev: f64,
    /// `lowest_ev > -tolerance`.
    pub stable: bool,
    /// The rotation that lowers the energy, `n_vir × n_occ`, or `None` when stable.
    ///
    /// Kept so a caller can follow it — [`run_pm6_stable`] rotates the orbitals along it and
    /// re-converges.
    pub direction: Option<Matrix>,
    /// Davidson iterations taken.
    pub iterations: usize,
    /// Whether the eigenvalue itself converged. A `false` here makes `lowest_ev` an estimate,
    /// which is reported rather than silently trusted.
    pub converged: bool,
}

/// How hard to look, and how negative counts as unstable.
#[derive(Clone, Copy, Debug)]
pub struct StabilityOptions {
    /// Residual norm at which the lowest eigenpair is accepted.
    pub tolerance: f64,
    /// Davidson iterations before giving up.
    pub max_iterations: usize,
    /// Largest subspace kept before collapsing back to the current best vector.
    pub max_subspace: usize,
    /// An eigenvalue above `-negative_threshold` counts as stable.
    ///
    /// Not zero: a converged SCF has a numerically zero mode wherever two orbitals are
    /// degenerate, and calling `-1e-9 eV` an instability would report every symmetric molecule
    /// as a saddle.
    pub negative_threshold: f64,
}

impl Default for StabilityOptions {
    fn default() -> Self {
        Self {
            tolerance: 1.0e-6,
            max_iterations: 60,
            max_subspace: 24,
            negative_threshold: 1.0e-4,
        }
    }
}

/// Lowest eigenvalue of the orbital Hessian at a converged SCF solution.
///
/// `scf` must be the result of running `options` on `molecule`: the analysis reads its orbitals
/// and orbital energies, and asking it about a different geometry would silently answer about
/// the wrong Hamiltonian.
pub fn analyse(
    molecule: &Molecule,
    params: &Pm6Parameters,
    options: &Pm6Options,
    scf: &Pm6Result,
    settings: &StabilityOptions,
) -> Result<Stability> {
    crate::hessian::orbital_hessian_lowest(molecule, params, options, scf, settings)
}

/// Seeger–Pople's **external** stability test: would breaking spin symmetry lower the energy?
///
/// Closed-shell input only; an unrestricted solution has already broken that symmetry, and asking
/// is an error rather than a number.
///
/// The operator is `³A + ³B = (ε_a − ε_i)δ − K[R]`. Only exchange survives because the rotation
/// under test moves the spin channels oppositely, making the perturbation a pure spin density
/// that the Coulomb term cannot see. A negative curvature here means a UHF solution exists below
/// this RHF one.
///
/// **A negative answer is not by itself a defect.** Every stretched bond has a triplet
/// instability — it is the well-known failure of restricted Hartree–Fock to dissociate correctly,
/// not a bug in the solution the SCF found. Which is why this is a separate call from [`analyse`]
/// rather than folded into it: the two answer different questions and warrant different
/// responses.
pub fn analyse_triplet(
    molecule: &Molecule,
    params: &Pm6Parameters,
    options: &Pm6Options,
    scf: &Pm6Result,
    settings: &StabilityOptions,
) -> Result<Stability> {
    crate::hessian::orbital_hessian_lowest_triplet(molecule, params, options, scf, settings)
}

/// The outcome of [`run_pm6_stable`]: a solution, and the record of how it was reached.
#[derive(Clone, Debug)]
pub struct StableScf {
    /// The final SCF solution.
    pub scf: Pm6Result,
    /// The analysis of that final solution. `stable == false` here means the search gave up
    /// with an instability still present — the result is reported, not hidden.
    pub stability: Stability,
    /// How many times an instability was found and followed.
    pub follows: usize,
    /// Total energy lowering achieved by following them, in eV. Zero when the first solution
    /// was already stable.
    pub lowered_ev: f64,
    /// The triplet (RHF→UHF) verdict, when [`FollowOptions::external`] asked for it and the
    /// reference was closed-shell. `None` means the test was not run.
    pub triplet: Option<Stability>,
    /// True when the returned solution is unrestricted although the caller asked for a
    /// closed-shell (or automatic) reference — i.e. the external test found a lower UHF solution
    /// and it was taken.
    ///
    /// A caller comparing this energy against a restricted one, or reading `charges` as though
    /// they came from the reference it requested, needs to know. See [`Self::warnings`].
    pub switched_to_uhf: bool,
    /// Anything the caller should know that is not an error.
    ///
    /// Uses the same [`Finding`] shape as [`crate::sanity`] so callers already filtering on
    /// `check` do not need a second mechanism.
    pub warnings: Vec<Finding>,
}

/// How hard to work at removing an instability.
#[derive(Clone, Copy, Debug)]
pub struct FollowOptions {
    /// Stability settings for each analysis.
    pub stability: StabilityOptions,
    /// How many instabilities to follow before giving up.
    pub max_follows: usize,
    /// Rotation angles tried along the downhill direction, in radians.
    ///
    /// The eigenvector gives a *direction*, not a distance: the quadratic model that produced it
    /// says nothing about how far the lower solution lies. So several step sizes are tried and
    /// the best converged result is kept. Too small a step falls back into the saddle; too large
    /// a one lands somewhere unrelated.
    pub angles: [f64; 3],
    /// Also run the triplet (RHF→UHF) test on a closed-shell solution, and take the UHF solution
    /// when it is lower. Default `false`.
    ///
    /// Off by default because a negative triplet curvature is *usual*, not exceptional: every
    /// stretched bond has one, and it is the textbook failure of restricted Hartree–Fock to
    /// dissociate rather than a defect in the solution the SCF found. Switching reference also
    /// changes what the answer *is* — an unrestricted energy is not comparable with a restricted
    /// one, and the spin density is no longer zero — so it happens only on request, and
    /// [`StableScf::warnings`] records it when it does.
    pub external: bool,
}

impl Default for FollowOptions {
    fn default() -> Self {
        Self {
            stability: StabilityOptions::default(),
            max_follows: 4,
            angles: [
                std::f64::consts::FRAC_PI_4,
                std::f64::consts::FRAC_PI_2,
                std::f64::consts::FRAC_PI_8,
            ],
            external: false,
        }
    }
}

/// Converge the SCF, then check that what it found is a minimum — and if it is not, follow the
/// instability down and converge again.
///
/// # Why the plain SCF is not enough
///
/// An SCF iteration finds a *stationary* point and cannot tell a minimum from a saddle. Where
/// several solutions exist within a few eV — an open-shell transition metal is the standard case
/// — which one it lands in is decided by the guess and the mixer. This runs the analysis, and
/// when the answer is "saddle" it rotates the orbitals along the downhill eigenvector, restarts
/// from that density, and repeats.
///
/// # What it guarantees
///
/// That the returned solution is a minimum with respect to **real occupied–virtual rotations
/// within the reference it ended up in**, to the extent the analysis converged —
/// [`StableScf::stability`] carries that verdict rather than it being assumed. It is not a search
/// for the global SCF solution.
///
/// A follow is only accepted when it lands somewhere **lower**, so this can never return a worse
/// solution than the plain SCF.
///
/// # The external channel
///
/// With [`FollowOptions::external`] set, a closed-shell result is also tested for the triplet
/// (RHF→UHF) instability, and an unrestricted solution is taken when it is lower. That changes
/// the *kind* of answer being returned, so it is opt-in and is recorded in
/// [`StableScf::switched_to_uhf`] and [`StableScf::warnings`] when it happens. Default is off.
pub fn run_pm6_stable(
    molecule: &Molecule,
    params: &Pm6Parameters,
    options: &Pm6Options,
    follow: &FollowOptions,
) -> Result<StableScf> {
    use crate::scf::{run_pm6, run_pm6_from};

    let mut scf = run_pm6(molecule, params, options)?;
    let first_energy = scf.total_ev;
    let mut stability = analyse(molecule, params, options, &scf, &follow.stability)?;
    let mut follows = 0usize;

    while !stability.stable && follows < follow.max_follows {
        let Some(direction) = stability.direction.clone() else {
            break;
        };

        // Try each step size and keep the best solution that is genuinely lower. The comparison
        // is against the *current* solution, so a follow that merely returns to where it started
        // is rejected rather than counted as progress.
        let mut best: Option<(Pm6Result, Stability)> = None;
        for angle in follow.angles {
            let guess = match rotated_guess(&scf, &direction, angle) {
                Some(g) => g,
                None => continue,
            };
            let Ok(candidate) = run_pm6_from(molecule, params, options, &guess) else {
                continue;
            };
            if !candidate.converged {
                continue;
            }
            // A genuine descent, not roundoff on the same solution.
            if candidate.total_ev >= scf.total_ev - 1.0e-8 {
                continue;
            }
            if best
                .as_ref()
                .is_some_and(|(b, _)| candidate.total_ev >= b.total_ev)
            {
                continue;
            }
            let s = analyse(molecule, params, options, &candidate, &follow.stability)?;
            best = Some((candidate, s));
        }

        let Some((next_scf, next_stability)) = best else {
            // The direction is real but no step along it reaches a lower solution. Reporting the
            // instability is the honest outcome; silently returning the saddle as though it were
            // a minimum is the failure this whole path exists to prevent.
            break;
        };
        scf = next_scf;
        stability = next_stability;
        follows += 1;
    }

    // The external (RHF→UHF) test, on request and only where it is defined.
    let mut triplet = None;
    let mut switched_to_uhf = false;
    let mut warnings: Vec<Finding> = Vec::new();
    if follow.external && scf.beta.is_none() {
        let t = analyse_triplet(molecule, params, options, &scf, &follow.stability)?;
        if !t.stable {
            warnings.push(Finding {
                check: "stability::triplet",
                severity: Severity::Suspicion,
                detail: format!(
                    "the closed-shell solution is unstable towards breaking spin symmetry \
                     (triplet curvature {:+.6} eV). This is ordinary for a stretched bond and \
                     is not by itself a defect.",
                    t.lowest_ev
                ),
            });
            // Re-converge unrestricted, from orbitals rotated **oppositely** in the two channels:
            // starting UHF from the restricted density would land back on the same solution,
            // since α = β is a stationary point of the unrestricted equations.
            if let Some(direction) = &t.direction {
                let mut uhf_options = options.clone();
                uhf_options.reference = crate::scf::Reference::Uhf;
                let mut best: Option<Pm6Result> = None;
                for angle in follow.angles {
                    let Some(guess) = broken_symmetry_guess(&scf, direction, angle) else {
                        continue;
                    };
                    let Ok(candidate) = run_pm6_from(molecule, params, &uhf_options, &guess) else {
                        continue;
                    };
                    if !candidate.converged || candidate.total_ev >= scf.total_ev - 1.0e-8 {
                        continue;
                    }
                    if best
                        .as_ref()
                        .is_some_and(|b| candidate.total_ev >= b.total_ev)
                    {
                        continue;
                    }
                    best = Some(candidate);
                }
                if let Some(uhf) = best {
                    warnings.push(Finding {
                        check: "stability::switched_to_uhf",
                        severity: Severity::Suspicion,
                        detail: format!(
                            "switched from a restricted to an unrestricted reference: the UHF \
                             solution is {:.6} eV lower. The returned energy, charges and \
                             orbitals are UHF ones and are not comparable with the restricted \
                             result; the spin density is no longer zero.",
                            scf.total_ev - uhf.total_ev
                        ),
                    });
                    scf = uhf;
                    switched_to_uhf = true;
                    // The verdict must describe what is being returned, so re-analyse: the UHF
                    // solution's internal stability is a different question from the RHF one's.
                    stability = analyse(molecule, params, options, &scf, &follow.stability)?;
                }
            }
        }
        triplet = Some(t);
    }

    Ok(StableScf {
        lowered_ev: first_energy - scf.total_ev,
        scf,
        stability,
        follows,
        triplet,
        switched_to_uhf,
        warnings,
    })
}

/// Orbitals for a broken-symmetry unrestricted guess: rotate α by `+angle` and β by `−angle`
/// along the triplet direction.
///
/// The opposite signs are the whole point. An unrestricted SCF started from a restricted density
/// has `α = β`, which is a stationary point of its own equations — it would converge straight
/// back to the closed-shell solution and report no improvement. Rotating the channels apart is
/// what puts the guess on the other side of that symmetry.
fn broken_symmetry_guess(
    scf: &Pm6Result,
    direction: &Matrix,
    angle: f64,
) -> Option<crate::scf::ScfGuess> {
    let nao = scf.mo_coeff.rows;
    let n_occ = scf.n_occ;
    let nvir = nao - n_occ;
    let ca = rotate(&scf.mo_coeff, direction.as_slice(), nvir, n_occ, angle)?;
    let cb = rotate(&scf.mo_coeff, direction.as_slice(), nvir, n_occ, -angle)?;
    Some(crate::scf::ScfGuess::Unrestricted(
        occupied_density(&ca, n_occ, 1.0),
        occupied_density(&cb, n_occ, 1.0),
    ))
}

/// Rotate the converged orbitals by `angle` along `direction` and return the resulting density.
///
/// `direction` is the flattened amplitude vector the analysis produced: `n_vir × n_occ` for a
/// closed shell, the α block followed by the β block for an unrestricted one. The rotation is
/// the exact `exp(κ)` for the two-dimensional subspace each amplitude spans, applied as a
/// sequence of Givens rotations — cheaper than a full matrix exponential and, for a single
/// dominant amplitude, the same thing.
fn rotated_guess(scf: &Pm6Result, direction: &Matrix, angle: f64) -> Option<crate::scf::ScfGuess> {
    use crate::scf::ScfGuess;
    let nao = scf.mo_coeff.rows;
    match &scf.beta {
        None => {
            let n_occ = scf.n_occ;
            let nvir = nao - n_occ;
            let c = rotate(&scf.mo_coeff, direction.as_slice(), nvir, n_occ, angle)?;
            Some(ScfGuess::Restricted(occupied_density(&c, n_occ, 2.0)))
        }
        Some(beta) => {
            let (n_a, n_b) = (scf.n_occ, beta.n_occ);
            let (nva, nvb) = (nao - n_a, nao - n_b);
            let (na, _nb) = (nva * n_a, nvb * n_b);
            let all = direction.as_slice();
            let ca = rotate(&scf.mo_coeff, &all[..na], nva, n_a, angle)?;
            let cb = rotate(&beta.mo_coeff, &all[na..], nvb, n_b, angle)?;
            Some(ScfGuess::Unrestricted(
                occupied_density(&ca, n_a, 1.0),
                occupied_density(&cb, n_b, 1.0),
            ))
        }
    }
}

/// Apply `exp(angle · κ)` to the orbitals, `κ` being the antisymmetric generator whose
/// virtual–occupied block is `amp` (normalised).
fn rotate(c: &Matrix, amp: &[f64], nvir: usize, n_occ: usize, angle: f64) -> Option<Matrix> {
    if nvir == 0 || n_occ == 0 || amp.len() < nvir * n_occ {
        return None;
    }
    let norm = amp.iter().map(|x| x * x).sum::<f64>().sqrt();
    if norm < 1.0e-12 {
        return None;
    }
    let mut out = c.clone();
    for a in 0..nvir {
        for i in 0..n_occ {
            let t = angle * amp[a * n_occ + i] / norm;
            if t.abs() < 1.0e-14 {
                continue;
            }
            let (cs, sn) = (t.cos(), t.sin());
            let (iv, io) = (n_occ + a, i);
            for row in 0..out.rows {
                let (x_o, x_v) = (out[(row, io)], out[(row, iv)]);
                out[(row, io)] = cs * x_o - sn * x_v;
                out[(row, iv)] = sn * x_o + cs * x_v;
            }
        }
    }
    Some(out)
}

fn occupied_density(c: &Matrix, n_occ: usize, weight: f64) -> Matrix {
    let mut p = Matrix::zeros(c.rows, c.rows);
    for mu in 0..c.rows {
        for nu in 0..c.rows {
            let mut s = 0.0;
            for i in 0..n_occ {
                s += c[(mu, i)] * c[(nu, i)];
            }
            p[(mu, nu)] = weight * s;
        }
    }
    p
}

/// Davidson for the lowest eigenpair of a symmetric operator given only its action.
///
/// Preconditioned by the orbital-energy gap, which is the operator's own diagonal in the limit
/// where the two-electron response is small — the same preconditioner the coupled-perturbed
/// conjugate gradient uses, for the same reason.
pub(crate) fn davidson_lowest<F>(
    gap: &Matrix,
    mask: &[bool],
    mut apply: F,
    settings: &StabilityOptions,
) -> Result<(f64, Matrix, usize, bool)>
where
    F: FnMut(&Matrix) -> Result<Matrix>,
{
    let (rows, cols) = (gap.rows, gap.cols);
    let n = rows * cols;
    let dot = |a: &Matrix, b: &Matrix| -> f64 {
        a.as_slice()
            .iter()
            .zip(b.as_slice())
            .map(|(x, y)| x * y)
            .sum()
    };
    let norm = |a: &Matrix| dot(a, a).sqrt();

    // Start from the softest amplitudes — the rotations most likely to be the unstable ones.
    //
    // **Several** of them, not one. A Davidson started from a single vector converges to the
    // lowest eigenvalue whose eigenvector that vector overlaps, and in a symmetric molecule one
    // amplitude can be orthogonal by symmetry to the very mode the analysis exists to find; it
    // would then report an interior eigenvalue as `lowest` and call a saddle a minimum. Seeding
    // the whole soft end costs a few extra operator applications and removes that failure mode.
    let mut order: Vec<usize> = (0..n).filter(|&i| mask[i]).collect();
    if order.is_empty() {
        // Nothing to rotate: no occupied or no virtual orbitals.
        return Ok((f64::INFINITY, Matrix::zeros(rows, cols), 0, true));
    }
    order.sort_by(|&i, &j| gap.as_slice()[i].total_cmp(&gap.as_slice()[j]));
    let n_start = order.len().min(settings.max_subspace.max(2) / 2).max(1);
    let mut basis: Vec<Matrix> = order[..n_start]
        .iter()
        .map(|&idx| {
            let mut v = Matrix::zeros(rows, cols);
            v.as_mut_slice()[idx] = 1.0;
            v
        })
        .collect();

    // One **dense** seed on top of the sparse ones, and it is not optional.
    //
    // Unit vectors can span a subspace the operator leaves invariant — the softest amplitudes all
    // belonging to one symmetry block is the ordinary case, not a contrived one. On such a
    // subspace the lowest Ritz vector has *exactly zero* residual, so the convergence test passes
    // and the solver returns that block's lowest eigenvalue having never applied the operator to
    // anything outside it. The answer is then an interior eigenvalue reported as the lowest, and
    // for this analysis that means a saddle reported as a minimum.
    //
    // A dense vector has generic overlap with every eigenvector, so no block can hide from the
    // subspace. The values come from a fixed hash rather than an RNG: the analysis must give the
    // same answer twice.
    //
    // Overlap alone is not enough, though — see the Krylov thread below.
    let dense_seed = {
        let mut dense = Matrix::zeros(rows, cols);
        for (idx, v) in dense.as_mut_slice().iter_mut().enumerate() {
            if mask[idx] {
                // Sin of a spread-out argument: deterministic, and without the periodicity that
                // makes a linear congruential pattern line up with a symmetry block.
                *v = ((idx as f64 + 1.0) * 12.9898).sin();
            }
        }
        for _ in 0..2 {
            for b in &basis {
                let c = dot(&dense, b);
                for (dst, src) in dense.as_mut_slice().iter_mut().zip(b.as_slice()) {
                    *dst -= c * src;
                }
            }
        }
        let dn = norm(&dense);
        (dn > 1.0e-10).then(|| {
            for v in dense.as_mut_slice() {
                *v /= dn;
            }
            basis.push(dense.clone());
            dense
        })
    };

    // The Krylov thread, and the reason the residual test alone cannot be trusted.
    //
    // A Davidson stops when the lowest Ritz vector's residual is small. That test is blind to a
    // lower eigenvalue living somewhere the subspace has not reached: if the Ritz vector happens
    // to be an exact eigenvector of the operator restricted to one symmetry block, its residual is
    // *exactly zero* while the true lowest eigenvalue sits in another block entirely. Having the
    // dense seed in the subspace does not help, because the preconditioned correction is computed
    // from that same residual and so keeps expanding inside the block it started in.
    //
    // So the subspace is grown along a second, independent path: the Krylov sequence
    // `v, Av, A²v, …` from the dense seed. Its extremal Ritz values converge to the extremes of
    // the *whole* spectrum from any generic starting vector, which is exactly the guarantee the
    // preconditioned thread lacks. The preconditioner still does the work of converging quickly;
    // this only stops the result from being confidently wrong.
    // Index in `basis` of the newest Krylov vector; its image is the next one in the sequence.
    let mut krylov_idx = dense_seed.as_ref().map(|_| basis.len() - 1);

    // Convergence is therefore not declared on the residual alone: the Krylov *sequence* must
    // also have been carried far enough to have reached the rest of the spectrum. Counting
    // operator applications would not do — a large seed satisfies that immediately without the
    // sequence having advanced a single step, which is the whole point.
    //
    // The budget is a fixed handful of steps, and it buys the difference between "this is the
    // lowest eigenvalue" and "this is *an* eigenvalue". Where the subspace exhausts the space
    // first, the sequence ends early and the answer is exact anyway.
    let min_krylov = n.min(12);
    let mut krylov_steps = 0usize;

    let mut images: Vec<Matrix> = Vec::new();
    let mut theta = gap.as_slice()[order[0]];
    let mut vector = basis[0].clone();

    for iteration in 0..settings.max_iterations {
        while images.len() < basis.len() {
            images.push(apply(&basis[images.len()])?);
        }
        // The subspace matrix, symmetrised: the operator is symmetric, so any asymmetry here is
        // roundoff and keeping it would give complex eigenvalues from a real problem.
        let m = basis.len();
        let mut small = Matrix::zeros(m, m);
        for i in 0..m {
            for j in 0..=i {
                let v = 0.5 * (dot(&basis[i], &images[j]) + dot(&basis[j], &images[i]));
                small[(i, j)] = v;
                small[(j, i)] = v;
            }
        }
        let (vals, vecs) = crate::linalg::symmetric_eigen(&small)?;
        theta = vals[0];

        // x = V y, Ax = W y, for the lowest eigenpair.
        let mut x = Matrix::zeros(rows, cols);
        let mut ax = Matrix::zeros(rows, cols);
        for (k, b) in basis.iter().enumerate() {
            let c = vecs[(k, 0)];
            for (dst, src) in x.as_mut_slice().iter_mut().zip(b.as_slice()) {
                *dst += c * src;
            }
            for (dst, src) in ax.as_mut_slice().iter_mut().zip(images[k].as_slice()) {
                *dst += c * src;
            }
        }
        vector = x.clone();

        let mut r = ax;
        for (dst, src) in r.as_mut_slice().iter_mut().zip(x.as_slice()) {
            *dst -= theta * src;
        }
        for (idx, v) in r.as_mut_slice().iter_mut().enumerate() {
            if !mask[idx] {
                *v = 0.0;
            }
        }
        let resid = norm(&r);
        if resid < settings.tolerance && (krylov_steps >= min_krylov || krylov_idx.is_none()) {
            return Ok((theta, vector, iteration + 1, true));
        }

        // Orthonormalise a candidate expansion vector against the current subspace.
        //
        // Twice-modified Gram–Schmidt: once is not enough near convergence, where the candidate
        // is almost entirely inside the subspace already and a single pass leaves a direction
        // dominated by the roundoff of the subtraction.
        let orthonormalise = |cand: &mut Matrix, basis: &[Matrix]| -> Option<f64> {
            for _ in 0..2 {
                for b in basis {
                    let c = dot(cand, b);
                    for (dst, src) in cand.as_mut_slice().iter_mut().zip(b.as_slice()) {
                        *dst -= c * src;
                    }
                }
            }
            for (idx, v) in cand.as_mut_slice().iter_mut().enumerate() {
                if !mask[idx] {
                    *v = 0.0;
                }
            }
            let cn = dot(cand, cand).sqrt();
            if cn < 1.0e-10 {
                return None;
            }
            for v in cand.as_mut_slice() {
                *v /= cn;
            }
            Some(cn)
        };

        // Preconditioned correction, with the denominator kept away from zero: at convergence
        // `gap - theta` is exactly the singularity the Davidson correction sits on.
        let mut t = r;
        for (idx, v) in t.as_mut_slice().iter_mut().enumerate() {
            let d = gap.as_slice()[idx] - theta;
            *v /= if d.abs() < 1.0e-6 {
                1.0e-6f64.copysign(d)
            } else {
                d
            };
        }
        let correction = orthonormalise(&mut t, &basis).map(|_| t);

        // The next Krylov vector is the image of the last one, which the subspace pass has already
        // computed — so carrying the sequence forward costs no extra operator application. Taken
        // now, because a collapse below is about to discard `images`.
        let krylov_source = krylov_idx
            .filter(|_| krylov_steps < min_krylov)
            .map(|i| images[i].clone());

        let collapse = basis.len() + 2 >= settings.max_subspace.max(4).min(n.max(4));
        if collapse {
            // Collapse and restart, which keeps the memory bounded without losing the progress
            // made: the best vector carries it. Both threads are re-seeded on top of that vector,
            // because a restart from a single vector is a fresh chance to sit on an invariant
            // subspace — the failure the Krylov thread exists to prevent.
            basis = vec![vector.clone()];
            images.clear();
        }

        // The two expansion vectors are added **one at a time**, each orthonormalised against the
        // basis as it stands after the previous one. Orthonormalising both against the same
        // earlier basis leaves them non-orthogonal to each other, and the subspace matrix below is
        // a Rayleigh quotient only for an orthonormal basis: a skewed one produces Ritz values
        // *below* the true lowest eigenvalue, which for this analysis means inventing an
        // instability that does not exist.
        let mut expanded = false;
        if let Some(mut c) = correction {
            // Already orthonormal against the pre-collapse basis; a collapse replaced it.
            if !collapse || orthonormalise(&mut c, &basis).is_some() {
                basis.push(c);
                expanded = true;
            }
        }
        // Cleared unconditionally: once the budget is spent, or the sequence can no longer leave
        // the subspace, `krylov_idx` staying `None` is what lets the residual test accept
        // convergence on its own.
        krylov_idx = None;
        if let Some(mut w) = krylov_source {
            if orthonormalise(&mut w, &basis).is_some() {
                basis.push(w);
                krylov_idx = Some(basis.len() - 1);
                krylov_steps += 1;
                expanded = true;
            }
        }

        if !expanded {
            // Neither thread can leave the current subspace: it is invariant, so its Ritz values
            // are exact eigenvalues of the operator and there is nothing further to find.
            return Ok((theta, vector, iteration + 1, true));
        }
    }
    Ok((theta, vector, settings.max_iterations, false))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A deterministic symmetric matrix with a controllable lowest eigenvalue.
    ///
    /// `shift` slides the whole spectrum, so the same generator produces a positive-definite
    /// operator and an indefinite one — the two cases the analysis has to tell apart.
    fn symmetric(n: usize, shift: f64) -> Matrix {
        let mut a = Matrix::zeros(n, n);
        for i in 0..n {
            for j in 0..=i {
                // A fixed pseudo-random pattern: reproducible without a dependency.
                let v = ((i * 37 + j * 17 + 11) % 23) as f64 / 23.0 - 0.5;
                a[(i, j)] = v;
                a[(j, i)] = v;
            }
            a[(i, i)] += (i + 1) as f64 + shift;
        }
        a
    }

    fn davidson_on(a: &Matrix, settings: &StabilityOptions) -> (f64, Matrix, bool) {
        let n = a.rows;
        let mut gap = Matrix::zeros(n, 1);
        for i in 0..n {
            gap.as_mut_slice()[i] = a[(i, i)];
        }
        let mask = vec![true; n];
        let (val, vec_, _, converged) = davidson_lowest(
            &gap,
            &mask,
            |u| {
                let mut out = Matrix::zeros(n, 1);
                for i in 0..n {
                    let mut s = 0.0;
                    for j in 0..n {
                        s += a[(i, j)] * u.as_slice()[j];
                    }
                    out.as_mut_slice()[i] = s;
                }
                Ok(out)
            },
            settings,
        )
        .unwrap();
        (val, vec_, converged)
    }

    /// The Davidson reproduces a dense diagonalisation, for a positive-definite operator and for
    /// an indefinite one.
    ///
    /// This is the check the integration tests cannot make: the operator is dense and small, so
    /// `symmetric_eigen` gives the exact answer to compare against.
    #[test]
    fn the_davidson_matches_a_dense_diagonalisation() {
        let settings = StabilityOptions {
            tolerance: 1.0e-10,
            max_iterations: 300,
            max_subspace: 30,
            ..StabilityOptions::default()
        };
        for &shift in &[0.0, -6.5] {
            for &n in &[6usize, 17, 40] {
                let a = symmetric(n, shift);
                let (vals, _) = crate::linalg::symmetric_eigen(&a).unwrap();
                let (val, vec_, converged) = davidson_on(&a, &settings);
                assert!(
                    converged,
                    "n={n} shift={shift}: the Davidson did not converge"
                );
                assert!(
                    (val - vals[0]).abs() < 1.0e-8,
                    "n={n} shift={shift}: Davidson {val:.12} vs dense {:.12}",
                    vals[0]
                );
                // The eigenvector is an eigenvector: `A x − λ x` is zero, not merely small in the
                // direction the solver happened to look.
                let mut r = 0.0f64;
                for i in 0..n {
                    let mut s = 0.0;
                    for j in 0..n {
                        s += a[(i, j)] * vec_.as_slice()[j];
                    }
                    r = r.max((s - val * vec_.as_slice()[i]).abs());
                }
                assert!(r < 1.0e-7, "n={n} shift={shift}: residual {r:.3e}");
            }
        }
    }

    /// A shifted spectrum flips the verdict, and the sign of the eigenvalue is what decides it.
    #[test]
    fn an_indefinite_operator_reports_a_negative_eigenvalue() {
        let settings = StabilityOptions {
            tolerance: 1.0e-10,
            max_iterations: 300,
            ..StabilityOptions::default()
        };
        let (positive, _, _) = davidson_on(&symmetric(12, 0.0), &settings);
        let (negative, _, _) = davidson_on(&symmetric(12, -6.5), &settings);
        assert!(positive > 0.0, "expected a minimum, got {positive:.6}");
        assert!(negative < 0.0, "expected a saddle, got {negative:.6}");
        assert!(
            (positive - negative - 6.5).abs() < 1.0e-8,
            "shifting the diagonal by −6.5 should move the eigenvalue by exactly that: \
             {positive:.9} vs {negative:.9}"
        );
    }

    /// Masked amplitudes stay out of the answer.
    ///
    /// The mask exists because a degenerate occupied–virtual pair has a zero denominator and its
    /// rotation is not a variational degree of freedom. If the solver leaked into a masked entry
    /// it would report that non-variational direction as an instability.
    #[test]
    fn masked_amplitudes_are_excluded_from_the_search() {
        let n = 10;
        let mut a = symmetric(n, 0.0);
        // Make entry 3 by far the softest, then forbid it.
        a[(3, 3)] = -50.0;
        let mut gap = Matrix::zeros(n, 1);
        for i in 0..n {
            gap.as_mut_slice()[i] = a[(i, i)];
        }
        let mut mask = vec![true; n];
        mask[3] = false;

        let settings = StabilityOptions {
            tolerance: 1.0e-10,
            max_iterations: 300,
            ..StabilityOptions::default()
        };
        let (val, vec_, _, converged) = davidson_lowest(
            &gap,
            &mask,
            |u| {
                let mut out = Matrix::zeros(n, 1);
                for i in 0..n {
                    if !mask[i] {
                        continue;
                    }
                    let mut s = 0.0;
                    for j in 0..n {
                        if mask[j] {
                            s += a[(i, j)] * u.as_slice()[j];
                        }
                    }
                    out.as_mut_slice()[i] = s;
                }
                Ok(out)
            },
            &settings,
        )
        .unwrap();
        assert!(converged);
        assert!(
            val > -1.0,
            "the masked −50 entry leaked into the search: got {val:.6}"
        );
        assert!(
            vec_.as_slice()[3].abs() < 1.0e-12,
            "the eigenvector has weight {:.3e} on a masked amplitude",
            vec_.as_slice()[3]
        );
    }

    /// The lowest eigenvalue is found even when it hides in a block the preconditioner avoids.
    ///
    /// This is the failure mode that matters most, because it turns a saddle into a reported
    /// minimum. The operator is block diagonal: block A has small diagonal entries and its
    /// eigenvalues are `1..=10`; block B has large diagonal entries (`20`) but strong internal
    /// coupling that puts its lowest eigenvalue at `−25`.
    ///
    /// Seeding by smallest diagonal picks block A exclusively — and block A is **invariant**, so
    /// the residual of its lowest Ritz vector is exactly zero and the solver "converges", to `1`,
    /// having never looked at the block that holds the instability. A seed with generic overlap
    /// finds `−25`.
    #[test]
    fn the_lowest_eigenvalue_is_found_when_it_hides_behind_a_large_diagonal() {
        // Block A is deliberately larger than the seed, so seeding by smallest diagonal cannot
        // reach block B by accident — the trap has to actually be sprung for the test to mean
        // anything.
        const NA: usize = 24;
        const N: usize = NA + 10;
        let mut a = Matrix::zeros(N, N);
        for i in 0..NA {
            a[(i, i)] = (i + 1) as f64;
        }
        for i in NA..N {
            for j in NA..N {
                a[(i, j)] = if i == j { 40.0 } else { -9.0 };
            }
        }
        // Block B's uniform vector: 40 + (−9)(9) = −41.
        let (vals, _) = crate::linalg::symmetric_eigen(&a).unwrap();
        assert!(
            (vals[0] + 41.0).abs() < 1.0e-9,
            "the fixture is wrong: dense lowest is {:.6}, expected −41",
            vals[0]
        );

        let settings = StabilityOptions {
            tolerance: 1.0e-10,
            max_iterations: 300,
            max_subspace: 30,
            ..StabilityOptions::default()
        };
        let (val, _, converged) = davidson_on(&a, &settings);
        assert!(converged, "the Davidson did not converge");
        assert!(
            (val + 41.0).abs() < 1.0e-7,
            "the solver reported {val:.6}; it stopped inside the small-diagonal block and never \
             saw the −41 eigenvalue that makes this operator indefinite"
        );
    }

    /// With no rotations to make, the analysis says so instead of dividing by zero.
    #[test]
    fn an_empty_rotation_space_is_reported_as_stable() {
        let gap = Matrix::zeros(0, 1);
        let (val, _, iterations, converged) = davidson_lowest(
            &gap,
            &[],
            |_| Ok(Matrix::zeros(0, 1)),
            &StabilityOptions::default(),
        )
        .unwrap();
        assert!(val.is_infinite() && val > 0.0);
        assert_eq!(iterations, 0);
        assert!(converged);
    }
}
