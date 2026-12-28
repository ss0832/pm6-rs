// SPDX-License-Identifier: GPL-3.0-or-later

// Cartesian/MO tensor loops are kept index-explicit to preserve their direct
// correspondence with the CPHF equations and atom-block scatter operations.
#![allow(clippy::needless_range_loop, clippy::type_complexity)]

//! Nuclear Hessian and harmonic vibrational analysis.
//!
//! [`analytic_hessian`] is the primary path: a **fully analytic** RHF Hessian combining a
//! closed-form skeleton second derivative (second-order forward-AD, [`crate::dual2::Dual2`],
//! of the two-center integral kernels) with the CPHF orbital-relaxation response — no finite
//! differences. [`numerical_hessian`] (central differences of the analytic gradient, `3N`
//! columns in parallel on rayon) is retained as the independent validation reference and as
//! the fallback for open-shell / heavy-element systems. Mass-weighting and diagonalization
//! (faer) give harmonic frequencies; overall translations and rotations appear as the ~`6`
//! (5 for linear molecules) near-zero modes.

use crate::dual::Scalar;
use crate::error::Result;
use crate::gradient::closed_form_gradient_from;
use crate::linalg::{symmetric_eigen, Matrix};
use crate::math::Vec3;
use crate::params::Pm6Parameters;
use crate::scf::Pm6Options;
use crate::system::Molecule;
use std::sync::atomic::{AtomicU64, Ordering};

// CPHF profiling accumulators (µs), printed by analytic_hessian when PM6_TIMING is set.
static T_TRANSFORM_US: AtomicU64 = AtomicU64::new(0);
static T_FOCK_US: AtomicU64 = AtomicU64::new(0);
static T_PROJ_US: AtomicU64 = AtomicU64::new(0);
static N_CPHF_ITER: AtomicU64 = AtomicU64::new(0);
static N_LOC_AOS: AtomicU64 = AtomicU64::new(0);

const MIB: usize = 1024 * 1024;

/// Convergence threshold on the molecular CPHF fixed-point residual, when the caller states none.
///
/// The residual here is scaled by `max(‖b‖, 1)`; the k-point solver in
/// [`crate::pbc::hessian`] measures a different one and has its own default. That is why
/// [`Pm6Options::cphf_tolerance`] is an `Option` rather than a number with one value.
const CPHF_TOL: f64 = 1.0e-9;

/// What a coupled-perturbed solve is allowed to spend, resolved from [`Pm6Options`].
///
/// Both numbers were compile-time constants until 0.2.6 — here and, separately, in
/// [`crate::pbc::hessian`] — so a stiff reference that needed more iterations had no way to ask
/// for them. They are threaded rather than read from a global because the response is solved
/// from several places, including inside `rayon` batches.
#[derive(Clone, Copy, Debug)]
pub(crate) struct CphfLimits {
    pub(crate) max_iterations: usize,
    pub(crate) tolerance: f64,
}

impl CphfLimits {
    /// The molecular defaults, overridden by whatever the caller set.
    pub(crate) fn molecular(options: &Pm6Options) -> Self {
        Self {
            max_iterations: options.cphf_max_iterations.max(1),
            tolerance: options.cphf_tolerance.unwrap_or(CPHF_TOL),
        }
    }
}

impl Default for CphfLimits {
    fn default() -> Self {
        Self::molecular(&Pm6Options::default())
    }
}

pub(crate) fn checked_workspace_bytes(items: &[usize]) -> usize {
    items
        .iter()
        .copied()
        .try_fold(1usize, usize::checked_mul)
        .unwrap_or(usize::MAX)
}

fn hessian_worker_count(options: &Pm6Options, jobs: usize, bytes_per_job: usize) -> usize {
    let available = rayon::current_num_threads().min(jobs.max(1));
    if options.hessian_memory_mb == 0 || bytes_per_job == 0 {
        return available.max(1);
    }
    let budget = options.hessian_memory_mb.saturating_mul(MIB);
    available.min((budget / bytes_per_job).max(1)).max(1)
}

pub(crate) fn cphf_chunk_size(
    options: &Pm6Options,
    operation: &'static str,
    ndof: usize,
    resident_bytes: usize,
    bytes_per_response: usize,
) -> Result<usize> {
    if options.hessian_memory_mb == 0 {
        return Ok(96.min(ndof).max(1));
    }
    let budget = options.hessian_memory_mb.saturating_mul(MIB);
    if resident_bytes >= budget {
        return Err(crate::error::Pm6Error::ResourceLimit {
            operation,
            required_mb: resident_bytes.saturating_add(MIB - 1) / MIB,
            limit_mb: options.hessian_memory_mb,
        });
    }
    let remaining = budget - resident_bytes;
    if bytes_per_response > remaining {
        return Err(crate::error::Pm6Error::ResourceLimit {
            operation,
            required_mb: resident_bytes
                .saturating_add(bytes_per_response)
                .saturating_add(MIB - 1)
                / MIB,
            limit_mb: options.hessian_memory_mb,
        });
    }
    Ok((remaining / bytes_per_response.max(1)).clamp(1, 96.min(ndof).max(1)))
}

fn symmetrize_average_in_place(matrix: &mut Matrix) {
    debug_assert_eq!(matrix.rows, matrix.cols);
    for i in 0..matrix.rows {
        for j in 0..i {
            let value = 0.5 * (matrix[(i, j)] + matrix[(j, i)]);
            matrix[(i, j)] = value;
            matrix[(j, i)] = value;
        }
    }
}

pub(crate) fn add_transpose_in_place(matrix: &mut Matrix) {
    debug_assert_eq!(matrix.rows, matrix.cols);
    for i in 0..matrix.rows {
        matrix[(i, i)] *= 2.0;
        for j in 0..i {
            let value = matrix[(i, j)] + matrix[(j, i)];
            matrix[(i, j)] = value;
            matrix[(j, i)] = value;
        }
    }
}

/// `sqrt(eV / (Å²·amu))` → cm⁻¹ (standard vibrational conversion; 1 unit = 521.47 cm⁻¹).
pub const SQRT_EV_PER_ANG2_AMU_TO_CM: f64 = 521.470_9;

#[derive(Clone, Debug)]
pub struct VibrationalModes {
    /// Cartesian Hessian (eV/Bohr²), symmetric, size `3N × 3N`.
    pub hessian: Matrix,
    /// Harmonic frequencies (cm⁻¹), ascending; negative = imaginary.
    ///
    /// All `3N` of them, so this array is indexed the same way the Cartesian Hessian is.
    /// Overall translations and rotations are removed by diagonalizing in the complement of
    /// the rigid-body (Eckart/Sayvetz) subspace, so they appear as exactly `0.0` — not as a
    /// small number rounded to zero, and never as spurious small imaginary modes.
    /// [`Self::vibrational_indices`] says which entries are which;
    /// [`Self::vibrational_frequencies_cm`] gives the vibrations alone.
    pub frequencies_cm: Vec<f64>,
    /// Mass-weighted eigenvalues (eV/(Å²·amu)), same ordering as [`Self::frequencies_cm`].
    pub eigenvalues: Vec<f64>,
    /// Normal-mode displacements in **Cartesian** coordinates, `mode_vectors[mode][3a + β]`,
    /// same ordering as [`Self::frequencies_cm`].
    ///
    /// `L = M^{−1/2} v` with `v` the orthonormal eigenvector of the mass-weighted Hessian, so
    /// the normalization is `Σ_i m_i |L_i|² = 1` and the units are `amu^{−1/2}`. That is the
    /// convention in which `∂µ/∂Q = APTᵀ · L` carries **no further mass factor** — applying one
    /// is the standard way to get infrared intensities wrong by `m`.
    ///
    /// The [`Self::n_zero_modes`] entries at zero frequency carry the Eckart rigid-body
    /// vectors themselves — the uniform translations and the rotations about the centre of
    /// mass — rather than whatever an eigensolver returned for a numerically degenerate
    /// null space.
    pub mode_vectors: Vec<Vec<f64>>,
    /// Number of genuinely imaginary **vibrational** modes (translations/rotations excluded).
    /// A minimum has `0`; a first-order saddle point (transition state) has exactly `1`.
    pub n_imaginary: usize,
    /// Number of projected-out translation/rotation modes: `6`, or `5` for a linear molecule
    /// (`3` for a single atom).
    pub n_zero_modes: usize,
    /// Which entries of [`Self::frequencies_cm`] (and of [`Self::mode_vectors`] and
    /// [`Self::eigenvalues`], which share its ordering) are genuine vibrations — `3N − 6`
    /// indices, or `3N − 5` for a linear molecule.
    ///
    /// This is recorded when the spectrum is assembled rather than recovered from it. The
    /// alternative — "the entries that are exactly `0.0`" — is a statement about values, and
    /// a vibration is allowed to be zero.
    pub vibrational_indices: Vec<usize>,
}

impl VibrationalModes {
    /// The genuine vibrational frequencies (cm⁻¹, ascending): `3N − 6` entries, `3N − 5` when
    /// linear. These come from diagonalizing the Hessian **in** the complement of the
    /// rigid-body subspace, so they are the vibrations by construction.
    pub fn vibrational_frequencies_cm(&self) -> Vec<f64> {
        self.vibrational_indices
            .iter()
            .map(|&i| self.frequencies_cm[i])
            .collect()
    }

    /// The Cartesian normal-mode displacements of the genuine vibrations, in the order of
    /// [`Self::vibrational_frequencies_cm`].
    pub fn vibrational_mode_vectors(&self) -> Vec<&[f64]> {
        self.vibrational_indices
            .iter()
            .map(|&i| self.mode_vectors[i].as_slice())
            .collect()
    }

    /// `true` when the geometry is a first-order saddle point — exactly one imaginary
    /// vibrational mode, the signature of a transition state.
    pub fn is_transition_state(&self) -> bool {
        self.n_imaginary == 1
    }
}

/// How far (Bohr) an atom of a linear molecule may lie from its axis: 0.02 Å. A bend of about one
/// degree.
const LINEAR_WITHIN: f64 = 0.04;

/// An orthonormal basis for the rigid-body motions, each atom's displacement scaled by the square
/// root of its weight: the masses for a mass-weighted Hessian (the Eckart conditions), ones for
/// plain Cartesians.
///
/// Three translations, and the rotations about the principal axes that leave the energy alone.
///
/// * An atom has none.
/// * A **linear** molecule has two: turning it about its own axis moves nothing. Linear is what no
///   atom strays from by more than [`LINEAR_WITHIN`]. It has to be a distance and it has to be
///   decided: dropping the axial rotation only where its norm vanishes, as until 0.2.7, is never
///   met by a file-rounded or optimized geometry, and what is projected out in its place is the
///   noise of the coordinates scaled up to a unit vector. In CO₂ that is a real bend.
/// * In a **uniform field** there is only the one about the field.
pub(crate) fn rigid_body_basis(
    positions: &[Vec3],
    weights: &[f64],
    field: Option<Vec3>,
) -> Vec<Vec<f64>> {
    let total: f64 = weights.iter().sum();
    let mut centre = Vec3::zero();
    for (p, m) in positions.iter().zip(weights) {
        centre += *p * (*m / total);
    }
    let arms: Vec<Vec3> = positions.iter().map(|p| *p - centre).collect();

    let mut axes: Vec<Vec3> = Vec::new();
    if let Some(f) = field.filter(|f| f.norm() > 0.0) {
        axes.push(f / f.norm());
    } else {
        // `Σ m r rᵀ`; its principal axes are the inertia tensor's.
        let mut spread = Matrix::zeros(3, 3);
        for (r, m) in arms.iter().zip(weights) {
            let r = r.to_array();
            for i in 0..3 {
                for j in 0..3 {
                    spread[(i, j)] += m * r[i] * r[j];
                }
            }
        }
        if let Ok((_, v)) = crate::linalg::symmetric_eigen(&spread) {
            axes.extend((0..3).map(|k| Vec3::new(v[(0, k)], v[(1, k)], v[(2, k)])));
        }
    }
    axes.retain(|u| arms.iter().any(|r| u.cross(*r).norm() > LINEAR_WITHIN));

    let units = [
        Vec3::new(1.0, 0.0, 0.0),
        Vec3::new(0.0, 1.0, 0.0),
        Vec3::new(0.0, 0.0, 1.0),
    ];
    let moves = units.iter().map(|e| vec![*e; positions.len()]).chain(
        axes.iter()
            .map(|u| arms.iter().map(|r| u.cross(*r)).collect()),
    );
    let mut basis: Vec<Vec<f64>> = Vec::with_capacity(6);
    for m in moves {
        let mut v: Vec<f64> = m
            .iter()
            .zip(weights)
            .flat_map(|(d, w)| (*d * w.sqrt()).to_array())
            .collect();
        // Twice, so that the second pass takes off what rounding left behind in the first.
        for _ in 0..2 {
            for b in &basis {
                let dot: f64 = v.iter().zip(b).map(|(x, y)| x * y).sum();
                for (x, y) in v.iter_mut().zip(b) {
                    *x -= dot * y;
                }
            }
        }
        let norm = v.iter().map(|x| x * x).sum::<f64>().sqrt();
        if norm > 0.0 {
            v.iter_mut().for_each(|x| *x /= norm);
            basis.push(v);
        }
    }
    basis
}

/// Orthonormal basis of the **complement** of `span(null)` in `R^ndof`, by Householder QR.
///
/// `null` must already be orthonormal (it comes from [`rigid_body_basis`]). Returns
/// `ndof − null.len()` vectors spanning everything the rigid-body motions do not.
///
/// This exists so that the vibrational analysis can *construct* the vibrational subspace
/// instead of identifying it after the fact. The previous code diagonalized the projected
/// `3N × 3N` matrix and then set the `n_zero_modes` eigenvalues of smallest magnitude to
/// zero — a rule that says "the smallest modes are the translations and rotations", which
/// is true of ordinary molecules and is not a fact about the mathematics. A genuine soft
/// mode below the numerical noise of the projection would have been swallowed by it, and
/// nothing in the output would have said so.
///
/// Householder rather than Gram–Schmidt because it needs no linear-dependence threshold:
/// the reflectors are built from the columns of `null` themselves, and the trailing
/// columns of the orthogonal factor span the complement exactly.
pub(crate) fn complement_basis(null: &[Vec<f64>], ndof: usize) -> Vec<Vec<f64>> {
    let n0 = null.len();
    debug_assert!(n0 <= ndof);
    // `columns[c][i]` — column `c`, row `i`. Reduced in place to upper-triangular form.
    let mut columns: Vec<Vec<f64>> = null.to_vec();
    let mut reflectors: Vec<Vec<f64>> = Vec::with_capacity(n0);
    for k in 0..n0 {
        let mut u = vec![0.0; ndof];
        let norm = (k..ndof)
            .map(|i| columns[k][i] * columns[k][i])
            .sum::<f64>()
            .sqrt();
        if norm > 0.0 {
            // Sign chosen away from `columns[k][k]` so the subtraction never cancels.
            let alpha = if columns[k][k] >= 0.0 { -norm } else { norm };
            u[k..ndof].copy_from_slice(&columns[k][k..ndof]);
            u[k] -= alpha;
            let un = u[k..ndof].iter().map(|x| x * x).sum::<f64>().sqrt();
            if un > 0.0 {
                for x in u[k..ndof].iter_mut() {
                    *x /= un;
                }
            } else {
                u = vec![0.0; ndof];
            }
        }
        for c in columns.iter_mut().skip(k + 1) {
            let d: f64 = (k..ndof).map(|i| u[i] * c[i]).sum();
            for i in k..ndof {
                c[i] -= 2.0 * d * u[i];
            }
        }
        reflectors.push(u);
    }
    // `Q = H_0 H_1 … H_{n0−1}`; its columns `n0..ndof` are the complement. Applying the
    // reflectors to `e_j` in reverse order gives column `j` without forming `Q`.
    (n0..ndof)
        .map(|j| {
            let mut v = vec![0.0; ndof];
            v[j] = 1.0;
            for (k, u) in reflectors.iter().enumerate().rev() {
                let d: f64 = (k..ndof).map(|i| u[i] * v[i]).sum();
                if d != 0.0 {
                    for i in k..ndof {
                        v[i] -= 2.0 * d * u[i];
                    }
                }
            }
            v
        })
        .collect()
}

/// Apply the Eckart projector `P = I − Σ v vᵀ` to a mass-weighted Hessian: `H ← P H P`.
fn project_out_null_space(mw: &mut Matrix, null: &[Vec<f64>]) {
    let n = mw.rows;
    // H P = H − Σ (H v) vᵀ  then  P (H P) = (H P) − Σ v (vᵀ H P).
    for v in null {
        // w = H v
        let mut w = vec![0.0; n];
        for i in 0..n {
            let mut s = 0.0;
            for j in 0..n {
                s += mw[(i, j)] * v[j];
            }
            w[i] = s;
        }
        // vᵀ H v
        let vhv: f64 = w.iter().zip(v).map(|(a, b)| a * b).sum();
        // H ← H − w vᵀ − v wᵀ + (vᵀHv) v vᵀ
        for i in 0..n {
            for j in 0..n {
                mw[(i, j)] += -w[i] * v[j] - v[i] * w[j] + vhv * v[i] * v[j];
            }
        }
    }
}

/// Cartesian Hessian (eV/Bohr²) by central differences of the analytic gradient.
/// The analytic and numerical Hessians both assume a tightly-converged **stationary** density
/// (Brillouin: the occupied–virtual Fock block vanishes). The energy/gradient default tolerances
/// converge the energy well but leave the density — and hence `F_ov` — looser than a *second*
/// derivative needs, most visibly for slowly-converging near-degenerate systems (linear
/// molecules' π shells). Converging the SCF tighter here removes that error (ZnCl₂ 1.8e-5 →
/// 2.5e-7) while leaving the public energy/gradient tolerances untouched.
pub(crate) fn tighten_scf_for_hessian(options: &Pm6Options) -> Pm6Options {
    let mut o = options.clone();
    o.e_tol = o.e_tol.min(1.0e-12);
    o.p_tol = o.p_tol.min(1.0e-11);
    o.max_scf = o.max_scf.max(500);
    o
}

/// **Analytic** second derivatives of the classical D3/H4/X correction energy (eV/Bohr²,
/// `3N × 3N`), by forward-mode automatic differentiation ([`crate::dual2::Dual2`]) of the
/// scalar-generic correction energy — the D3 coordination-number coupling included, since the
/// coordination numbers are computed in the same generic arithmetic. No finite differences and no
/// SCF; added on top of the CPHF Hessian for the correction variants. Zero for plain PM6.
///
/// Each Dual2 tracks a 3-vector, so the diagonal 3×3 atom blocks come from one evaluation per
/// atom (seed that atom's `x,y,z`), and each off-diagonal element from an evaluation seeding one
/// coordinate of atom `a` and one of atom `b` — exact, `O(N²)` cheap classical evaluations.
pub fn correction_hessian_opts(
    molecule: &Molecule,
    opts: crate::corrections::CorrectionOptions,
) -> Matrix {
    correction_hessian(molecule, opts)
}

fn correction_hessian(molecule: &Molecule, opts: crate::corrections::CorrectionOptions) -> Matrix {
    let nat = molecule.atoms.len();
    let ndof = 3 * nat;
    let mut h = Matrix::zeros(ndof, ndof);
    if opts.is_empty() {
        return h;
    }
    let (numbers, p0) = crate::corrections::geometry_f64(molecule);
    // Build the neighbour topology **once**. The geometry is fixed here — AD perturbs it only
    // infinitesimally — so rebuilding it per term would dominate everything else.
    let nb = crate::corrections::CorrectionNeighbors::for_options(&p0, &opts);

    // Two routes, and between them the whole correction Hessian — with **no distance screen**.
    //
    // This used to be a loop over `O(N²)` atom pairs, each differentiating the entire correction
    // energy five times, and it was the slowest path in the library. It also carried an
    // approximation: pairs beyond 40 Bohr were skipped, worth about `6e-10 eV/Bohr²`.
    //
    // The D3 dispersion goes through the closed-form chain rule, which is a lattice sum and so
    // cannot be localized to a few atoms. Everything else *is* few-body — the H–H repulsion and
    // the halogen term are pair terms, hbsimple is a three-atom term, and an H4 hydrogen bond
    // depends on its donor, acceptor and hydrogen plus their covalent neighbours — so each term
    // is differentiated over its own atoms and scattered, which is `O(N_terms)`.
    if let Some(d3p) = crate::corrections::dispersion_params(opts.variant) {
        let disp = crate::corrections::d3_hessian::dispersion_hessian(
            &numbers,
            &p0,
            &d3p,
            &nb.dispersion,
            &nb.coordination,
        );
        for i in 0..ndof {
            for j in 0..ndof {
                h[(i, j)] += disp[(i, j)];
            }
        }
    }

    let rest =
        crate::corrections::term_hessian::scattered_correction_hessian(&numbers, &p0, opts, &nb);
    for i in 0..ndof {
        for j in 0..ndof {
            h[(i, j)] += rest[(i, j)];
        }
    }
    h
}

/// Refuse a difference step that is zero, negative or no number.
pub(crate) fn check_step(step: f64) -> Result<()> {
    if step.is_finite() && step > 0.0 {
        return Ok(());
    }
    Err(crate::error::Pm6Error::InvalidInput(format!(
        "the step of a finite difference must be a positive length, not {step} Bohr"
    )))
}

pub fn numerical_hessian(
    molecule: &Molecule,
    params: &Pm6Parameters,
    options: &Pm6Options,
    step: f64,
) -> Result<Matrix> {
    check_step(step)?;
    difference_hessian(None, molecule, params, options, step)
}

/// Central differences of the gradient, of the state `near` where one is given: where two states
/// have the same energy, a search at each displaced geometry would hop between them.
fn difference_hessian(
    near: Option<&crate::scf::Pm6Result>,
    molecule: &Molecule,
    params: &Pm6Parameters,
    options: &Pm6Options,
    step: f64,
) -> Result<Matrix> {
    use rayon::prelude::*;
    let options = &tighten_scf_for_hessian(options);
    let nat = molecule.atoms.len();
    let ndof = 3 * nat;
    let nao = crate::basis::Basis::build(molecule, params)?.nao;
    // A gradient job holds an SCF DIIS history, Fock/density work matrices and
    // pair-integral storage. This conservative dense-matrix estimate limits the
    // number of simultaneous jobs; nested faer work shares the same local pool.
    let bytes_per_job = checked_workspace_bytes(&[48, nao, nao, std::mem::size_of::<f64>()]);
    let workers = hessian_worker_count(options, ndof, bytes_per_job);
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(workers)
        .build()
        .map_err(|e| crate::error::Pm6Error::InvalidInput(format!("rayon pool: {e}")))?;

    // Column j = (grad(+step·e_j) − grad(−step·e_j)) / (2·step); columns are independent.
    let columns: Vec<Result<Vec<f64>>> = pool.install(|| {
        (0..ndof)
            .into_par_iter()
            .map(|j| {
                let (atom, k) = (j / 3, j % 3);
                let mut plus = molecule.clone();
                let mut minus = molecule.clone();
                displace(&mut plus.atoms[atom].position, k, step);
                displace(&mut minus.atoms[atom].position, k, -step);
                let gp = closed_form_gradient_from(near, &plus, params, options)?;
                let gm = closed_form_gradient_from(near, &minus, params, options)?;
                let mut col = vec![0.0; ndof];
                for a in 0..nat {
                    for c in 0..3 {
                        let idx = 3 * a + c;
                        col[idx] = (component(&gp.gradient[a], c) - component(&gm.gradient[a], c))
                            / (2.0 * step);
                    }
                }
                Ok(col)
            })
            .collect()
    });

    let mut h = Matrix::zeros(ndof, ndof);
    for (j, col) in columns.into_iter().enumerate() {
        let col = col?;
        for (i, &v) in col.iter().enumerate() {
            h[(i, j)] = v;
        }
    }
    // Symmetrize in place, avoiding a third `ndof × ndof` allocation.
    symmetrize_average_in_place(&mut h);
    Ok(h)
}

/// Cartesian Hessian (eV/Bohr²) with the **translation/rotation subspace projected out**.
///
/// [`analytic_hessian`] returns the *raw* Cartesian second-derivative matrix — that is what an
/// external geometry/saddle optimizer expects, and what the ASE `hessian` property exposes. This
/// function is the explicit opt-in for the projected form: the Eckart conditions are imposed in
/// mass-weighted coordinates (where they are physically defined) and the result is transformed
/// back to Cartesians:
///
/// `H_proj = M^{1/2} · P · (M^{-1/2} H M^{-1/2}) · P · M^{1/2}`,  `P = I − Σ v vᵀ`.
///
/// Use it when you want a Hessian whose six (five, if linear) zero modes are exactly zero — for
/// example to feed a mode-following algorithm that must not see gradient-contaminated rotations.
/// The vibrational eigenvalues are identical to those from [`vibrational_analysis`].
pub fn projected_hessian(
    molecule: &Molecule,
    params: &Pm6Parameters,
    options: &Pm6Options,
    step: f64,
) -> Result<Matrix> {
    let nat = molecule.atoms.len();
    let ndof = 3 * nat;
    let hessian = analytic_hessian(molecule, params, options, step)?;
    let masses: Vec<f64> = molecule
        .atoms
        .iter()
        .map(|a| params.element(a.z).map(|e| e.mass))
        .collect::<Result<Vec<_>>>()?;
    let mass_of = |dof: usize| masses[dof / 3];

    // Mass-weight, project, un-weight. (The eV/Bohr² scale is preserved: the two mass factors
    // cancel exactly, so only the projection survives.)
    let mut mw = Matrix::zeros(ndof, ndof);
    for i in 0..ndof {
        for j in 0..ndof {
            mw[(i, j)] = hessian[(i, j)] / (mass_of(i) * mass_of(j)).sqrt();
        }
    }
    let positions: Vec<Vec3> = molecule.atoms.iter().map(|a| a.position).collect();
    let null = rigid_body_basis(&positions, &masses, options.electric_field);
    project_out_null_space(&mut mw, &null);
    let mut out = Matrix::zeros(ndof, ndof);
    for i in 0..ndof {
        for j in 0..ndof {
            out[(i, j)] = mw[(i, j)] * (mass_of(i) * mass_of(j)).sqrt();
        }
    }
    symmetrize_average_in_place(&mut out);
    Ok(out)
}

/// Harmonic vibrational analysis at the given geometry.
///
/// Overall translations and rotations are **projected out** of the mass-weighted Hessian
/// (Eckart/Sayvetz) before diagonalization. Without that projection the rotational modes pick up
/// eigenvalues proportional to the residual gradient, which at a non-stationary geometry — every
/// step of a transition-state search — show up as spurious small **imaginary** frequencies (e.g.
/// −6.5 cm⁻¹ at an optimized water minimum). They then corrupt the imaginary-mode count and can
/// send an eigenvector-following optimizer along a rotation instead of the reaction coordinate.
///
/// After the projection the removed modes are exactly `0.0`, and
/// [`VibrationalModes::n_imaginary`] is a reliable saddle-order indicator (`1` ⇒ transition
/// state). The geometry need not be a stationary point for the projection to be valid.
pub fn vibrational_analysis(
    molecule: &Molecule,
    params: &Pm6Parameters,
    options: &Pm6Options,
    step: f64,
) -> Result<VibrationalModes> {
    let nat = molecule.atoms.len();
    let ndof = 3 * nat;
    // CPHF analytic Hessian (no SCF re-runs); UHF falls back to finite differences internally.
    let hessian = analytic_hessian(molecule, params, options, step)?;

    // Mass-weight: H'_ij = H_ij / sqrt(m_i m_j), converting eV/Bohr² → eV/Å².
    let a0_sq = crate::constants::ANGSTROM_TO_BOHR * crate::constants::ANGSTROM_TO_BOHR;
    let masses: Vec<f64> = molecule
        .atoms
        .iter()
        .map(|a| params.element(a.z).map(|e| e.mass))
        .collect::<Result<Vec<_>>>()?;
    let mass_of = |dof: usize| masses[dof / 3];
    let mut mw = Matrix::zeros(ndof, ndof);
    for i in 0..ndof {
        for j in 0..ndof {
            let mij = (mass_of(i) * mass_of(j)).sqrt();
            mw[(i, j)] = hessian[(i, j)] * a0_sq / mij; // eV/(Å²·amu)
        }
    }

    // The rigid-body subspace, and the complement it leaves.
    let positions: Vec<Vec3> = molecule.atoms.iter().map(|a| a.position).collect();
    let null = rigid_body_basis(&positions, &masses, options.electric_field);
    let n_zero_modes = null.len();
    let q = complement_basis(&null, ndof);
    let m = q.len();

    // `H_r = Qᵀ H' Q`, the Hessian **in** the vibrational subspace. Its eigenvalues are the
    // vibrations by construction: there is nothing to project out afterwards and nothing to
    // identify by size. `P H P` is the same operator restricted to the same subspace, but it
    // is carried in the full `3N` space, where the rigid-body directions come back as
    // near-zero eigenvalues that then have to be told apart from real ones.
    let mut reduced = Matrix::zeros(m, m);
    if m > 0 {
        // `HQ = H' Q` once, then `Qᵀ (HQ)` — O(ndof²m + ndof m²) rather than a triple loop.
        let mut hq = vec![vec![0.0; m]; ndof];
        for i in 0..ndof {
            for (c, qc) in q.iter().enumerate() {
                let mut s = 0.0;
                for (j, qj) in qc.iter().enumerate() {
                    s += mw[(i, j)] * qj;
                }
                hq[i][c] = s;
            }
        }
        for (r, qr) in q.iter().enumerate() {
            for c in 0..m {
                let mut s = 0.0;
                for (i, qi) in qr.iter().enumerate() {
                    s += qi * hq[i][c];
                }
                reduced[(r, c)] = s;
            }
        }
        // The two triangles differ only by roundoff; the eigensolver wants them equal.
        symmetrize_average_in_place(&mut reduced);
    }

    let (vib_eigs, vib_vecs) = if m > 0 {
        symmetric_eigen(&reduced)?
    } else {
        // A single atom: three translations and no vibrations at all.
        (Vec::new(), Matrix::zeros(0, 0))
    };

    // A non-finite eigenvalue means the Hessian itself was poisoned upstream. Say so, rather
    // than sorting NaNs into an arbitrary position and reporting a frequency spectrum built
    // around them — `partial_cmp(..).unwrap()` used to panic here instead.
    if let Some(bad) = vib_eigs.iter().find(|l| !l.is_finite()) {
        return Err(crate::error::Pm6Error::InvalidInput(format!(
            "vibrational analysis: the mass-weighted Hessian has a non-finite eigenvalue ({bad}); \
             the Hessian is not usable"
        )));
    }

    // Assemble the full `3N` spectrum: the rigid-body directions at exactly zero, carrying
    // their own Eckart vectors, plus the vibrations lifted back with `Q v`. `is_vibration`
    // travels with each entry, so which is which survives the sort as a fact rather than as
    // something to be re-derived from the values.
    let mut entries: Vec<(f64, Vec<f64>, bool)> = Vec::with_capacity(ndof);
    for v in &null {
        entries.push((0.0, v.clone(), false));
    }
    for (k, &lam) in vib_eigs.iter().enumerate() {
        let full: Vec<f64> = (0..ndof)
            .map(|dof| {
                q.iter()
                    .enumerate()
                    .map(|(c, qc)| qc[dof] * vib_vecs[(c, k)])
                    .sum()
            })
            .collect();
        entries.push((lam, full, true));
    }
    // Stable, so the zero modes keep their Eckart order among themselves.
    entries.sort_by(|a, b| a.0.total_cmp(&b.0));

    let mut eigenvalues = Vec::with_capacity(ndof);
    let mut mode_vectors = Vec::with_capacity(ndof);
    let mut vibrational_indices = Vec::with_capacity(m);
    for (idx, (lam, vec_mw, is_vibration)) in entries.into_iter().enumerate() {
        eigenvalues.push(lam);
        // Mass-weighted eigenvector -> Cartesian displacement, `L = M^{-1/2} v`, so that
        // `Σ_i m_i |L_i|² = 1` and `∂µ/∂Q = APTᵀ · L` needs no further mass factor.
        mode_vectors.push(
            vec_mw
                .iter()
                .enumerate()
                .map(|(dof, x)| x / mass_of(dof).sqrt())
                .collect::<Vec<f64>>(),
        );
        if is_vibration {
            vibrational_indices.push(idx);
        }
    }

    let frequencies_cm: Vec<f64> = eigenvalues
        .iter()
        .map(|&lam| {
            if lam >= 0.0 {
                SQRT_EV_PER_ANG2_AMU_TO_CM * lam.sqrt()
            } else {
                -SQRT_EV_PER_ANG2_AMU_TO_CM * (-lam).sqrt()
            }
        })
        .collect();
    // Only the vibrational subspace can contribute one; the rigid-body entries are exactly 0
    // by construction rather than by rounding, so there is no sign to be confused by.
    let n_imaginary = vib_eigs.iter().filter(|&&l| l < 0.0).count();

    Ok(VibrationalModes {
        hessian,
        frequencies_cm,
        eigenvalues,
        mode_vectors,
        n_imaginary,
        n_zero_modes,
        vibrational_indices,
    })
}

/// **Analytic (CPHF) Cartesian Hessian** (eV/Bohr²), robust to axis-aligned d/sparkle geometries.
///
/// This is the **raw** Cartesian second-derivative matrix: overall translations and rotations are
/// *not* projected out, which is what an external geometry/saddle-point optimizer expects. For a
/// Hessian whose translation/rotation modes are exactly zero use [`projected_hessian`]; for
/// physical frequencies and the imaginary-mode count use [`vibrational_analysis`], which applies
/// the Eckart projection internally.
pub fn analytic_hessian(
    molecule: &Molecule,
    params: &Pm6Parameters,
    options: &Pm6Options,
    step: f64,
) -> Result<Matrix> {
    // A second derivative needs a tightly-converged stationary density (Brillouin F_ov ≈ 0);
    // the energy/gradient default tolerances are looser than that.
    let options = &tighten_scf_for_hessian(options);
    analytic_hessian_core(molecule, params, options, step)
}

/// **Analytic (CPHF) Cartesian Hessian** (eV/Bohr²).
///
/// `H_ab = E^(2,skel)_ab + Σ_μν F^a_μν (∂P/∂R_b)_μν`, where:
///
/// * the **skeleton** (fixed-density) second derivative `E^(2,skel)` is computed in **closed
///   form** by second-order forward-mode automatic differentiation ([`crate::dual2::Dual2`])
///   of the two-center integral kernels — resonance `β·S`, electron–core attraction, the
///   Dewar–Sabelli–Klopman two-electron integrals, and the PM6 core–core repulsion — with **no
///   finite differences**; and
/// * the density response `∂P/∂R_b` solves the coupled-perturbed (CPHF) equations, whose kernel
///   is the **orbital Hessian** (the same object a second-order SOSCF would use). This is done
///   entirely in the compact MO occupied–virtual subspace (`H_relax[a][b] = 4 G^a·U^b`), so the
///   working set is `O(ndof · n_occ · n_vir)` — no dense `ndof × nao²` derivative-Fock or
///   response intermediates are ever materialized (memory-lean and rayon-parallel over DOFs).
///
/// Fully analytic for both closed-shell RHF and open-shell UHF (the latter via [`analytic_hessian_uhf`]
/// with coupled α/β CPHF), across all valence shells (`n ≤ 3` analytic kernel, `n ≥ 4` via AD
/// through the numerical overlap quadrature). The exception is an open shell with d orbitals,
/// whose Hessian is a central difference of the analytic gradient.
fn analytic_hessian_core(
    molecule: &Molecule,
    params: &Pm6Parameters,
    options: &Pm6Options,
    step: f64,
) -> Result<Matrix> {
    use crate::dual2::Dual2;

    let scf = crate::scf::run_pm6(molecule, params, options)?;
    if scf.unrestricted {
        // The open-shell (UHF) skeleton/response is still s/p-only; d-containing
        // open-shell systems use the numerical Hessian (central differences of the
        // analytic gradient). Closed-shell d systems take the analytic path below.
        if crate::gradient::has_d_atom(molecule, params)? {
            return difference_hessian(Some(&scf), molecule, params, options, step.max(1.0e-3));
        }
        let _ = step; // UHF path is fully analytic (no finite-difference step)
        return analytic_hessian_uhf(molecule, params, options, &scf);
    }

    let nat = molecule.atoms.len();
    let ndof = 3 * nat;
    let basis = crate::basis::Basis::build(molecule, params)?;
    let core = crate::hamiltonian::build_core_with_field(
        molecule,
        &basis,
        params,
        options.electric_field,
    )?;
    let p = scf.density.clone();
    let c = scf.mo_coeff.clone();
    let eps = scf.mo_energies.clone();
    let n_occ = scf.n_occ;

    // 1) Skeleton (fixed-density) second derivative — fully analytic via second-order AD
    //    (Dual2) of each two-center pair's energy contribution E_pair(R_ab). Since E_pair
    //    depends only on the displacement R_ab = R_b − R_a, its 3×3 Hessian block scatters as
    //    +H onto the (a,a) and (b,b) diagonal blocks and −H onto the (a,b)/(b,a) blocks.
    let mut hess = Matrix::zeros(ndof, ndof);
    let pairs: Vec<(usize, usize)> = (0..nat)
        .flat_map(|u| ((u + 1)..nat).map(move |v| (u, v)))
        .collect();
    let stop = crate::interrupt::Token::current();
    let blocks: Vec<Result<(usize, usize, [[f64; 3]; 3])>> = {
        use crate::gradient::resonance_beta;
        use rayon::prelude::*;
        pairs
            .par_iter()
            .map(|&(u, v)| -> Result<(usize, usize, [[f64; 3]; 3])> {
                stop.check()?;
                let eu = params.element(molecule.atoms[u].z)?;
                let ev = params.element(molecule.atoms[v].z)?;
                // d-containing / sparkle pairs use the spd Dual2 path (a,b)=(u,v);
                // pure s/p pairs keep the fast sp path with the p-orientation swap.
                let d_pair = eu.has_d() || ev.has_d() || eu.n_orb == 0 || ev.n_orb == 0;
                let (a, b) = if d_pair || eu.has_p() || !ev.has_p() {
                    (u, v)
                } else {
                    (v, u)
                };
                let ea = params.element(molecule.atoms[a].z)?;
                let eb = params.element(molecule.atoms[b].z)?;
                let (pa, pb) = (molecule.atoms[a].position, molecule.atoms[b].position);
                let dvec = [
                    Dual2::var(pb.x - pa.x, 0),
                    Dual2::var(pb.y - pa.y, 1),
                    Dual2::var(pb.z - pa.z, 2),
                ];
                let (te, s): (crate::integrals::PairTwoElecG<Dual2>, [[Dual2; 9]; 9]) = if d_pair {
                    (
                        crate::integrals_d::pair_two_electron_spd::<Dual2>(ea, eb, dvec),
                        crate::overlap::diatom_overlap_spd::<Dual2>(ea, eb, dvec),
                    )
                } else {
                    (
                        crate::integrals::pair_two_electron_g::<Dual2>(ea, eb, dvec),
                        crate::overlap::embed4_g(crate::overlap::diatom_overlap_dual2(
                            ea, pa, eb, pb,
                        )?),
                    )
                };
                let (oa, ob) = (basis.atom_offset[a], basis.atom_offset[b]);
                let (na, nb) = (basis.atom_norb[a], basis.atom_norb[b]);

                let mut epair = Dual2::constant(0.0);
                // Resonance β·S energy (both μν and νμ orderings → factor (β_i+β_j)).
                for i in 0..na {
                    let bi = resonance_beta(ea, basis.aos[oa + i].orb);
                    for j in 0..nb {
                        let bj = resonance_beta(eb, basis.aos[ob + j].orb);
                        let coef = p[(oa + i, ob + j)] * (bi + bj);
                        epair = epair + s[i][j] * coef;
                    }
                }
                // Electron–core attraction.
                for i in 0..na {
                    for j in 0..na {
                        epair = epair + te.e1b(i, j) * p[(oa + i, oa + j)];
                    }
                }
                for k in 0..nb {
                    for l in 0..nb {
                        epair = epair + te.e2a(k, l) * p[(ob + k, ob + l)];
                    }
                }
                // Two-electron Coulomb (J) + exchange (K), fixed density.
                for mu in 0..na {
                    for nu in 0..na {
                        for la in 0..nb {
                            for si in 0..nb {
                                let coul = p[(oa + mu, oa + nu)] * p[(ob + la, ob + si)];
                                let exch = -0.5 * p[(oa + mu, ob + la)] * p[(oa + nu, ob + si)];
                                epair = epair + te.two_e(mu, nu, la, si) * (coul + exch);
                            }
                        }
                    }
                }
                // Core–core repulsion (function of |R_ab|).
                let r = (dvec[0] * dvec[0] + dvec[1] * dvec[1] + dvec[2] * dvec[2]).sqrt();
                epair = epair
                    + crate::repulsion::pair_core_energy_scalar::<Dual2>(
                        params,
                        ea,
                        eb,
                        molecule.atoms[a].z,
                        molecule.atoms[b].z,
                        r,
                    );
                Ok((a, b, epair.h))
            })
            .collect()
    };
    for blk in blocks {
        let (a, b, hb) = blk?;
        for i in 0..3 {
            for j in 0..3 {
                let val = hb[i][j];
                hess[(3 * a + i, 3 * a + j)] += val;
                hess[(3 * b + i, 3 * b + j)] += val;
                hess[(3 * a + i, 3 * b + j)] -= val;
                hess[(3 * b + i, 3 * a + j)] -= val;
            }
        }
    }

    // 2+3) Orbital-relaxation (CPHF) term in the compact MO occupied–virtual subspace:
    //   H_relax[a][b] = 4 Σ_{ov} G^a_{ov} U^b_{ov},
    // where G^t is the skeleton derivative Fock projected to the occ–virt block (n_vir × n_occ)
    // and U^b solves the coupled-perturbed equations against the orbital Hessian. Keeping
    // everything in the n_vir × n_occ block (never ndof × nao²) makes this both fast and
    // memory-lean: the response density is formed by matrix products (O(nao²·n_occ)), not the
    // O(n_occ·n_vir·nao²) outer-product loop, and no 3N full Fock/response matrices are stored.
    let nvir = basis.nao - n_occ;
    if nvir > 0 && n_occ > 0 {
        let cv = submatrix_cols(&c, n_occ, nvir); // virtual MOs, nao × n_vir
        let co = submatrix_cols(&c, 0, n_occ); // occupied MOs, nao × n_occ
        let denom = ov_denominators(&eps, n_occ, nvir); // ε_i − ε_a, n_vir × n_occ

        // Skeleton derivative Fock ov-blocks, built one atom at a time (peak memory O(nao²)).
        let t_gov = std::time::Instant::now();
        let gov = skeleton_fock_ov(molecule, params, options, &basis, &p, &cv, &co)?;
        if std::env::var("PM6_TIMING").is_ok() {
            eprintln!(
                "[timing]   skeleton gov: {:.2}s",
                t_gov.elapsed().as_secs_f64()
            );
        }

        // Optional perturbation-local CPHF cutoff (smooth switch; None = exact/full).
        let cutoff = options.hessian_cutoff.or_else(|| {
            std::env::var("PM6_HESS_CUTOFF")
                .ok()
                .and_then(|v| v.parse().ok())
        });
        let atom_pairs = cutoff.map(|_| build_atom_pairs(&core, molecule.atoms.len()));

        // CPHF response + relaxation Hessian, streamed in perturbation chunks so
        // the O(N³) set of 3N response ov-blocks `U^b` is never all resident at
        // once (OOM guard for large systems): solve a chunk in parallel, contract
        // `H_relax[a][b] = 4 G^a : U^b` against all `G^a`, then drop the chunk.
        use rayon::prelude::*;
        let ov = nvir.saturating_mul(n_occ);
        let resident_bytes = checked_workspace_bytes(&[ndof, ov, std::mem::size_of::<f64>()]);
        // One active CPHF solve holds AO response/Fock work matrices plus its
        // compact DIIS history; include both in the concurrency estimate.
        let per_response = checked_workspace_bytes(&[
            8usize,
            6usize
                .saturating_mul(basis.nao.saturating_mul(basis.nao))
                .saturating_add(20usize.saturating_mul(ov)),
        ]);
        let chunk = cphf_chunk_size(
            options,
            "RHF analytic Hessian",
            ndof,
            resident_bytes,
            per_response,
        )?;
        let limits = CphfLimits::molecular(options);
        let mut b0 = 0;
        while b0 < ndof {
            crate::interrupt::check()?;
            let b1 = (b0 + chunk).min(ndof);
            let uov_chunk: Vec<Matrix> = (b0..b1)
                .into_par_iter()
                .map(|b| match (cutoff, atom_pairs.as_ref()) {
                    (Some(r_off), Some(ap)) => cphf_ov_local(
                        b / 3,
                        &gov[b],
                        &denom,
                        &cv,
                        &co,
                        molecule,
                        params,
                        &basis,
                        &core,
                        ap,
                        r_off,
                        limits,
                    ),
                    _ => cphf_ov(
                        &gov[b], &denom, &cv, &co, molecule, params, &basis, &core, None, limits,
                    ),
                })
                .collect::<Result<Vec<_>>>()?;
            let block: Vec<Vec<f64>> = (0..ndof)
                .into_par_iter()
                .map(|a| {
                    uov_chunk
                        .iter()
                        .map(|ub| 4.0 * gov[a].frobenius_dot(ub))
                        .collect()
                })
                .collect();
            for (a, row) in block.into_iter().enumerate() {
                for (j, v) in row.into_iter().enumerate() {
                    hess[(a, b0 + j)] += v;
                }
            }
            b0 = b1;
        }
        if std::env::var("PM6_TIMING").is_ok() {
            eprintln!(
                "[timing] CPHF (summed/threads): transform={:.1}s fock={:.1}s proj={:.1}s iters={} n_loc_max={}",
                T_TRANSFORM_US.swap(0, Ordering::Relaxed) as f64 / 1e6,
                T_FOCK_US.swap(0, Ordering::Relaxed) as f64 / 1e6,
                T_PROJ_US.swap(0, Ordering::Relaxed) as f64 / 1e6,
                N_CPHF_ITER.swap(0, Ordering::Relaxed),
                N_LOC_AOS.swap(0, Ordering::Relaxed),
            );
        }
    }

    // Symmetrize in place to keep peak Hessian storage bounded.
    symmetrize_average_in_place(&mut hess);
    // Classical D3/H4/X correction second derivatives (variant-dependent; zero for plain PM6).
    let ch = correction_hessian(molecule, options.correction_options());
    for i in 0..ndof {
        for j in 0..ndof {
            hess[(i, j)] += ch[(i, j)];
        }
    }
    Ok(hess)
}

/// Copy `count` columns of `c` starting at `start` into a fresh `nao × count` matrix.
pub(crate) fn submatrix_cols(c: &Matrix, start: usize, count: usize) -> Matrix {
    let nao = c.rows;
    let mut m = Matrix::zeros(nao, count);
    for mu in 0..nao {
        for k in 0..count {
            m[(mu, k)] = c[(mu, start + k)];
        }
    }
    m
}

/// Orbital-energy denominators `ε_i − ε_a` (occupied `i`, virtual `a`), as an `n_vir × n_occ`
/// matrix — the diagonal of the uncoupled orbital Hessian.
pub(crate) fn ov_denominators(eps: &[f64], n_occ: usize, nvir: usize) -> Matrix {
    let mut d = Matrix::zeros(nvir, n_occ);
    for a in 0..nvir {
        for i in 0..n_occ {
            d[(a, i)] = eps[i] - eps[n_occ + a];
        }
    }
    d
}

/// Project an AO-basis matrix `f` onto the MO occupied–virtual block `Cvᵀ F Co` (n_vir × n_occ).
pub(crate) fn project_ov(f: &Matrix, cv: &Matrix, co: &Matrix) -> Matrix {
    // Sequential: called per-perturbation inside the parallel CPHF loop.
    let m = f.matmul_seq(co); // nao × n_occ
    cv.transpose_matmul_seq(&m) // n_vir × n_occ
}

/// Skeleton derivative Fock, projected to the MO occ–virt block, one entry per Cartesian DOF.
///
/// Built **one atom at a time**: for atom `c` its three axis-derivative Fock matrices are
/// accumulated from the pairs `{c, x}` and immediately projected to the compact `n_vir × n_occ`
/// block, so peak memory is `O(nao²)` (a few transient matrices per thread) rather than
/// `O(ndof · nao²)`. Each pair's dual integrals are evaluated twice overall (once per endpoint),
/// a negligible cost next to the CPHF solve.
pub(crate) fn skeleton_fock_ov(
    molecule: &Molecule,
    params: &Pm6Parameters,
    options: &Pm6Options,
    basis: &crate::basis::Basis,
    p: &Matrix,
    cv: &Matrix,
    co: &Matrix,
) -> Result<Vec<Matrix>> {
    use crate::gradient::{pair_dual, resonance_beta};
    use rayon::prelude::*;
    let nat = molecule.atoms.len();
    let nao = basis.nao;

    // Per atom: the three projected ov-blocks (x, y, z). Limit simultaneous
    // dense AO work matrices according to the Hessian memory budget.
    let bytes_per_atom = checked_workspace_bytes(&[3, nao, nao, std::mem::size_of::<f64>()]);
    let workers = hessian_worker_count(options, nat, bytes_per_atom);
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(workers)
        .build()
        .map_err(|e| crate::error::Pm6Error::InvalidInput(format!("rayon pool: {e}")))?;
    let stop = crate::interrupt::Token::current();
    let per_atom: Vec<Result<[Matrix; 3]>> = pool.install(|| {
        (0..nat)
            .into_par_iter()
            .map(|c| -> Result<[Matrix; 3]> {
                stop.check()?;
                let mut fmat = [
                    Matrix::zeros(nao, nao),
                    Matrix::zeros(nao, nao),
                    Matrix::zeros(nao, nao),
                ];
                for x in 0..nat {
                    if x == c {
                        continue;
                    }
                    let (u, v) = (c.min(x), c.max(x));
                    let (a, b, te, s) = pair_dual(molecule, params, u, v)?;
                    let ea = params.element(molecule.atoms[a].z)?;
                    let eb = params.element(molecule.atoms[b].z)?;
                    // E_pair depends on R_ab = R_b − R_a; ∂/∂R_c = +∂/∂R_ab if c==b, else −.
                    let sign = if c == b { 1.0 } else { -1.0 };
                    let (oa, ob) = (basis.atom_offset[a], basis.atom_offset[b]);
                    let (na, nb) = (basis.atom_norb[a], basis.atom_norb[b]);

                    for axis in 0..3 {
                        let fm = &mut fmat[axis];
                        // Resonance β·S.
                        for i in 0..na {
                            let bi = resonance_beta(ea, basis.aos[oa + i].orb);
                            for j in 0..nb {
                                let bj = resonance_beta(eb, basis.aos[ob + j].orb);
                                let val = sign * 0.5 * (bi + bj) * s[i][j].d[axis];
                                fm[(oa + i, ob + j)] += val;
                                fm[(ob + j, oa + i)] += val;
                            }
                        }
                        // Electron–core attraction.
                        for i in 0..na {
                            for j in 0..na {
                                fm[(oa + i, oa + j)] += sign * te.e1b(i, j).d[axis];
                            }
                        }
                        for k in 0..nb {
                            for l in 0..nb {
                                fm[(ob + k, ob + l)] += sign * te.e2a(k, l).d[axis];
                            }
                        }
                        // Two-electron Coulomb (J).
                        for mu in 0..na {
                            for nu in 0..na {
                                let mut acc = 0.0;
                                for la in 0..nb {
                                    for si in 0..nb {
                                        acc += p[(ob + la, ob + si)]
                                            * te.two_e(mu, nu, la, si).d[axis];
                                    }
                                }
                                fm[(oa + mu, oa + nu)] += sign * acc;
                            }
                        }
                        for la in 0..nb {
                            for si in 0..nb {
                                let mut acc = 0.0;
                                for mu in 0..na {
                                    for nu in 0..na {
                                        acc += p[(oa + mu, oa + nu)]
                                            * te.two_e(mu, nu, la, si).d[axis];
                                    }
                                }
                                fm[(ob + la, ob + si)] += sign * acc;
                            }
                        }
                        // Two-electron exchange (K).
                        for mu in 0..na {
                            for la in 0..nb {
                                let mut acc = 0.0;
                                for nu in 0..na {
                                    for si in 0..nb {
                                        acc += p[(oa + nu, ob + si)]
                                            * te.two_e(mu, nu, la, si).d[axis];
                                    }
                                }
                                let val = sign * (-0.5 * acc);
                                fm[(oa + mu, ob + la)] += val;
                                fm[(ob + la, oa + mu)] += val;
                            }
                        }
                    }
                }
                // External field. `h_field` puts `F·R_A` on atom `A`'s AO diagonal, so
                // `∂h/∂R_{c,axis}` is `F_axis` on atom `c`'s own diagonal and zero elsewhere —
                // a constant, but not a negligible one. It is only *here* that the field reaches
                // the Hessian: its fixed-density second derivative vanishes identically, because
                // `E_field` is linear in every coordinate at fixed `P`. Dropping this term leaves
                // an answer that looks plausible and is wrong by the whole response.
                if let Some(f) = options.electric_field {
                    let off = basis.atom_offset[c];
                    for (axis, fa) in [f.x, f.y, f.z].into_iter().enumerate() {
                        for mu in 0..basis.atom_norb[c] {
                            fmat[axis][(off + mu, off + mu)] += fa;
                        }
                    }
                }
                Ok([
                    project_ov(&fmat[0], cv, co),
                    project_ov(&fmat[1], cv, co),
                    project_ov(&fmat[2], cv, co),
                ])
            })
            .collect()
    });

    let mut gov: Vec<Matrix> = Vec::with_capacity(3 * nat);
    for res in per_atom {
        let [gx, gy, gz] = res?;
        gov.push(gx);
        gov.push(gy);
        gov.push(gz);
    }
    Ok(gov)
}

/// AO-basis first-order density response from the MO occ–virt response coefficients `u`
/// (n_vir × n_occ): `R = Cv (w·U) Coᵀ + Co (w·U)ᵀ Cvᵀ`, built by matrix products
/// (O(nao²·n_occ)). The occupation weight `w` is 2 for RHF (spin-summed) and 1 for a single UHF
/// spin channel.
fn ao_response_density_w(u: &Matrix, cv: &Matrix, co: &Matrix, weight: f64) -> Matrix {
    let mut uw = u.clone();
    for x in uw.as_mut_slice() {
        *x *= weight;
    }
    // Sequential: called per-perturbation inside the parallel CPHF loop.
    let a = cv.matmul_seq(&uw); // nao × n_occ
    let mut response = a.matmul_transpose_seq(co); // nao × nao
    add_transpose_in_place(&mut response);
    response
}

/// RHF response density (occupation weight 2).
fn ao_response_density(u: &Matrix, cv: &Matrix, co: &Matrix) -> Matrix {
    ao_response_density_w(u, cv, co, 2.0)
}

/// C² quintic switching function: `1` for `r ≤ r_on`, `0` for `r ≥ r_off`, smooth
/// (value + first + second derivative continuous) between — so the cutoff never
/// introduces a kink in the Hessian as atoms cross the boundary.
fn switch_fn(r: f64, r_on: f64, r_off: f64) -> f64 {
    if r <= r_on {
        1.0
    } else if r >= r_off {
        0.0
    } else {
        let x = (r - r_on) / (r_off - r_on);
        1.0 - (10.0 * x.powi(3) - 15.0 * x.powi(4) + 6.0 * x.powi(5))
    }
}

/// Lowest eigenvalue of the orbital Hessian at a converged solution — the stability analysis.
///
/// Lives here rather than in [`crate::stability`] because the operator does: `cphf_apply_a` and
/// `ucphf_apply_a` are `A[U]`, and this diagonalises the same thing the coupled-perturbed solver
/// inverts. See that module for what the number means.
///
/// The amplitudes are flattened to one column so a closed shell and an open shell take the same
/// code path — an unrestricted rotation is a pair `(U^α, U^β)` with different shapes, and
/// stacking them is what lets a single Davidson see the coupled operator rather than two
/// independent ones. Coupled is the point: the α and β blocks talk through the Coulomb kernel,
/// and diagonalising them separately would answer a question nobody asked.
pub(crate) fn orbital_hessian_lowest(
    molecule: &Molecule,
    params: &Pm6Parameters,
    options: &Pm6Options,
    scf: &crate::scf::Pm6Result,
    settings: &crate::stability::StabilityOptions,
) -> Result<crate::stability::Stability> {
    let basis = crate::basis::Basis::build(molecule, params)?;
    if scf.density.rows != basis.nao {
        return Err(crate::error::Pm6Error::InvalidInput(
            "the SCF result is not one of this molecule".to_string(),
        ));
    }
    let core = crate::hamiltonian::build_core_with_field(
        molecule,
        &basis,
        params,
        options.electric_field,
    )?;
    let nao = basis.nao;

    let flat = |m: &Matrix| -> Matrix {
        let mut out = Matrix::zeros(m.rows * m.cols, 1);
        out.as_mut_slice().copy_from_slice(m.as_slice());
        out
    };
    let unflat = |v: &[f64], rows: usize, cols: usize| -> Matrix {
        let mut out = Matrix::zeros(rows, cols);
        out.as_mut_slice().copy_from_slice(&v[..rows * cols]);
        out
    };

    // The eigenvalue is reported as the **energy curvature**, not as the raw eigenvalue of
    // `A`. The two differ by a factor that is not the same for the two references:
    //
    //   RHF:  d²E/dt² = 4 ⟨U, A[U]⟩        UHF:  d²E/dt² = 2 ⟨U, A[U]⟩
    //
    // because the closed-shell density carries occupation 2 where each unrestricted spin density
    // carries 1. Both factors are verified against finite differences of the energy in this
    // module's tests. Reporting the raw eigenvalue would make a closed-shell number and an
    // open-shell number differ by 2× for the same physical curvature — and they are compared
    // against one shared `negative_threshold`, so the threshold would mean two different things.
    let stable_from = |curvature: f64, vector: Matrix, iterations: usize, converged: bool| {
        let stable = curvature > -settings.negative_threshold;
        crate::stability::Stability {
            lowest_ev: curvature,
            stable,
            direction: (!stable).then_some(vector),
            iterations,
            converged,
        }
    };

    match &scf.beta {
        None => {
            let n_occ = scf.n_occ;
            let nvir = nao - n_occ;
            if n_occ == 0 || nvir == 0 {
                return Ok(stable_from(f64::INFINITY, Matrix::zeros(1, 1), 0, true));
            }
            let cv = submatrix_cols(&scf.mo_coeff, n_occ, nvir);
            let co = submatrix_cols(&scf.mo_coeff, 0, n_occ);
            let denom = ov_denominators(&scf.mo_energies, n_occ, nvir);
            let mask: Vec<bool> = denom
                .as_slice()
                .iter()
                .map(|d| d.abs() >= 1.0e-10)
                .collect();
            let gap = flat(&{
                let mut g = denom.clone();
                for v in g.as_mut_slice() {
                    *v = -*v;
                }
                g
            });
            let (lowest, vector, iterations, converged) = crate::stability::davidson_lowest(
                &gap,
                &mask,
                |u| {
                    let uu = unflat(u.as_slice(), nvir, n_occ);
                    let au = cphf_apply_a(
                        &uu, &denom, &mask, &cv, &co, molecule, params, &basis, &core, None, false,
                    )?;
                    Ok(flat(&au))
                },
                settings,
            )?;
            Ok(stable_from(4.0 * lowest, vector, iterations, converged))
        }
        Some(beta) => {
            let (n_a, n_b) = (scf.n_occ, beta.n_occ);
            let (nva, nvb) = (nao - n_a, nao - n_b);
            if (n_a == 0 || nva == 0) && (n_b == 0 || nvb == 0) {
                return Ok(stable_from(f64::INFINITY, Matrix::zeros(1, 1), 0, true));
            }
            let cva = submatrix_cols(&scf.mo_coeff, n_a, nva);
            let coa = submatrix_cols(&scf.mo_coeff, 0, n_a);
            let cvb = submatrix_cols(&beta.mo_coeff, n_b, nvb);
            let cob = submatrix_cols(&beta.mo_coeff, 0, n_b);
            let denom_a = ov_denominators(&scf.mo_energies, n_a, nva);
            let denom_b = ov_denominators(&beta.mo_energies, n_b, nvb);
            let mask_a: Vec<bool> = denom_a
                .as_slice()
                .iter()
                .map(|d| d.abs() >= 1.0e-10)
                .collect();
            let mask_b: Vec<bool> = denom_b
                .as_slice()
                .iter()
                .map(|d| d.abs() >= 1.0e-10)
                .collect();
            let (na, nb) = (nva * n_a, nvb * n_b);

            let mut gap = Matrix::zeros(na + nb, 1);
            for (i, d) in denom_a.as_slice().iter().enumerate() {
                gap.as_mut_slice()[i] = -d;
            }
            for (i, d) in denom_b.as_slice().iter().enumerate() {
                gap.as_mut_slice()[na + i] = -d;
            }
            let mut mask = Vec::with_capacity(na + nb);
            mask.extend_from_slice(&mask_a);
            mask.extend_from_slice(&mask_b);

            let (lowest, vector, iterations, converged) = crate::stability::davidson_lowest(
                &gap,
                &mask,
                |u| {
                    let s = u.as_slice();
                    let ua = unflat(&s[..na], nva, n_a);
                    let ub = unflat(&s[na..], nvb, n_b);
                    let (aa, ab) = ucphf_apply_a(
                        &ua, &ub, &denom_a, &denom_b, &mask_a, &mask_b, &cva, &coa, &cvb, &cob,
                        molecule, params, &basis, &core,
                    )?;
                    let mut out = Matrix::zeros(na + nb, 1);
                    out.as_mut_slice()[..na].copy_from_slice(aa.as_slice());
                    out.as_mut_slice()[na..].copy_from_slice(ab.as_slice());
                    Ok(out)
                },
                settings,
            )?;
            Ok(stable_from(2.0 * lowest, vector, iterations, converged))
        }
    }
}

/// Lowest curvature in the **triplet** channel: Seeger–Pople's external (RHF→UHF) test.
///
/// Closed-shell only. An unrestricted solution has already broken spin symmetry, so "would
/// breaking it lower the energy" is not a question about it — asking is a caller error and is
/// reported as one rather than answered with a number that would mean something else.
pub(crate) fn orbital_hessian_lowest_triplet(
    molecule: &Molecule,
    params: &Pm6Parameters,
    options: &Pm6Options,
    scf: &crate::scf::Pm6Result,
    settings: &crate::stability::StabilityOptions,
) -> Result<crate::stability::Stability> {
    if scf.beta.is_some() {
        return Err(crate::error::Pm6Error::InvalidInput(
            "the triplet (RHF→UHF) stability test applies to a closed-shell solution; this one \
             is unrestricted, and has already broken the symmetry the test asks about"
                .into(),
        ));
    }
    let basis = crate::basis::Basis::build(molecule, params)?;
    if scf.density.rows != basis.nao {
        return Err(crate::error::Pm6Error::InvalidInput(
            "the SCF result is not one of this molecule".to_string(),
        ));
    }
    let core = crate::hamiltonian::build_core_with_field(
        molecule,
        &basis,
        params,
        options.electric_field,
    )?;
    let nao = basis.nao;
    let n_occ = scf.n_occ;
    let nvir = nao - n_occ;

    let stable_from = |curvature: f64, vector: Matrix, iterations: usize, converged: bool| {
        let stable = curvature > -settings.negative_threshold;
        crate::stability::Stability {
            lowest_ev: curvature,
            stable,
            direction: (!stable).then_some(vector),
            iterations,
            converged,
        }
    };
    if n_occ == 0 || nvir == 0 {
        return Ok(stable_from(f64::INFINITY, Matrix::zeros(1, 1), 0, true));
    }

    let cv = submatrix_cols(&scf.mo_coeff, n_occ, nvir);
    let co = submatrix_cols(&scf.mo_coeff, 0, n_occ);
    let denom = ov_denominators(&scf.mo_energies, n_occ, nvir);
    let mask: Vec<bool> = denom
        .as_slice()
        .iter()
        .map(|d| d.abs() >= 1.0e-10)
        .collect();
    let mut gap = Matrix::zeros(nvir * n_occ, 1);
    for (i, d) in denom.as_slice().iter().enumerate() {
        gap.as_mut_slice()[i] = -d;
    }

    let (lowest, vector, iterations, converged) = crate::stability::davidson_lowest(
        &gap,
        &mask,
        |u| {
            let mut uu = Matrix::zeros(nvir, n_occ);
            uu.as_mut_slice()
                .copy_from_slice(&u.as_slice()[..nvir * n_occ]);
            let au = triplet_apply_a(
                &uu, &denom, &mask, &cv, &co, molecule, params, &basis, &core,
            )?;
            let mut out = Matrix::zeros(nvir * n_occ, 1);
            out.as_mut_slice().copy_from_slice(au.as_slice());
            Ok(out)
        },
        settings,
    )?;
    // Same factor 4 as the closed-shell singlet channel: the two spin densities each carry
    // occupation 1 and both contribute, which is verified against finite differences of the
    // energy under the opposed rotation `κ_α = +κ, κ_β = −κ`.
    Ok(stable_from(4.0 * lowest, vector, iterations, converged))
}

/// Apply the **triplet** orbital-Hessian operator to a closed-shell solution:
/// `³A[U] = U ⊙ gap − [K(∂P(U))]_ov`.
///
/// This is the operator behind Seeger–Pople's *external* (RHF→UHF) stability test, and it is a
/// different one from [`cphf_apply_a`] rather than a variant of it.
///
/// # Why only exchange appears
///
/// The rotation being tested moves the two spin channels **oppositely**: `κ_α = +κ`, `κ_β = −κ`.
/// The response densities are then `ΔP_α = +R` and `ΔP_β = −R`, so `ΔP_total = 0` — a pure spin
/// density. The Coulomb operator sees only the total, so `J[ΔP_total]` vanishes identically and
/// what remains is `G_α = −K[R]`. That cancellation *is* the triplet channel; it is why an RHF
/// solution can be a perfectly good minimum against singlet rotations and still sit on a hill
/// with respect to breaking spin symmetry.
///
/// Obtained from the same spin-resolved Fock builder the UHF loop uses, by handing it a zero
/// total density: `F = h + J[0] − K[R]`, minus `h_core`.
#[allow(clippy::too_many_arguments)]
fn triplet_apply_a(
    u: &Matrix,
    denom: &Matrix,
    mask: &[bool],
    cv: &Matrix,
    co: &Matrix,
    molecule: &Molecule,
    params: &Pm6Parameters,
    basis: &crate::basis::Basis,
    core: &crate::hamiltonian::CoreHamiltonian,
) -> Result<Matrix> {
    // Weight 1: one spin channel's worth of response density, the same convention the
    // unrestricted operator uses.
    let r = ao_response_density_w(u, cv, co, 1.0);
    let zero = Matrix::zeros(basis.nao, basis.nao);
    let mut k_resp = crate::fock::build_fock_spin(molecule, basis, params, core, &zero, &r)?;
    for (xv, hv) in k_resp.as_mut_slice().iter_mut().zip(core.h_core.as_slice()) {
        *xv -= *hv;
    }
    let mut out = project_ov(&k_resp, cv, co);
    for (idx, ov) in out.as_mut_slice().iter_mut().enumerate() {
        if mask[idx] {
            *ov += u.as_slice()[idx] * (-denom.as_slice()[idx]);
        } else {
            *ov = 0.0;
        }
    }
    Ok(out)
}

/// Apply the RHF orbital-Hessian operator `A[U] = U ⊙ gap + [G(∂P(U))]_ov` (SPD form), where
/// `gap_ai = ε_a − ε_i`. `mask` zeroes amplitudes whose orbital gap vanishes.
#[allow(clippy::too_many_arguments)]
fn cphf_apply_a(
    u: &Matrix,
    denom: &Matrix,
    mask: &[bool],
    cv: &Matrix,
    co: &Matrix,
    molecule: &Molecule,
    params: &Pm6Parameters,
    basis: &crate::basis::Basis,
    core: &crate::hamiltonian::CoreHamiltonian,
    pair_sw: Option<&[f64]>,
    prof: bool,
) -> Result<Matrix> {
    let t0 = std::time::Instant::now();
    let r = ao_response_density(u, cv, co);
    if prof {
        T_TRANSFORM_US.fetch_add(t0.elapsed().as_micros() as u64, Ordering::Relaxed);
    }
    let t1 = std::time::Instant::now();
    let g_resp_full = crate::fock::response_fock_rhf(molecule, basis, params, core, &r, pair_sw)?;
    if prof {
        T_FOCK_US.fetch_add(t1.elapsed().as_micros() as u64, Ordering::Relaxed);
    }
    let t2 = std::time::Instant::now();
    let mut out = project_ov(&g_resp_full, cv, co);
    if prof {
        T_PROJ_US.fetch_add(t2.elapsed().as_micros() as u64, Ordering::Relaxed);
    }
    // A[U] = U ⊙ (−denom) + G_resp(U), with frozen entries zeroed.
    for (idx, ov) in out.as_mut_slice().iter_mut().enumerate() {
        if mask[idx] {
            *ov += u.as_slice()[idx] * (-denom.as_slice()[idx]);
        } else {
            *ov = 0.0;
        }
    }
    Ok(out)
}

#[inline]
fn dot_slices(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

/// `PM6_CPHF_SOLVER=diis` forces the legacy DIIS fixed-point CPHF solver instead of the
/// preconditioned conjugate gradient (both converge to the same response; useful for comparison).
fn cphf_force_diis() -> bool {
    static FORCE: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *FORCE.get_or_init(|| {
        std::env::var("PM6_CPHF_SOLVER")
            .map(|v| v.eq_ignore_ascii_case("diis"))
            .unwrap_or(false)
    })
}

/// Preconditioned conjugate gradient for the CPHF equations. Returns `Ok(None)` when CG is not
/// applicable (breakdown / loss of positive definiteness), so the caller can fall back.
#[allow(clippy::too_many_arguments)]
fn cphf_pcg(
    g_ov: &Matrix,
    denom: &Matrix,
    cv: &Matrix,
    co: &Matrix,
    molecule: &Molecule,
    params: &Pm6Parameters,
    basis: &crate::basis::Basis,
    core: &crate::hamiltonian::CoreHamiltonian,
    pair_sw: Option<&[f64]>,
    prof: bool,
    limits: CphfLimits,
) -> Result<Option<Matrix>> {
    let n = g_ov.as_slice().len();
    let mask: Vec<bool> = denom
        .as_slice()
        .iter()
        .map(|d| d.abs() >= 1.0e-10)
        .collect();
    // gap = ε_a − ε_i > 0 for an aufbau reference; used as the diagonal preconditioner.
    let gap: Vec<f64> = denom.as_slice().iter().map(|d| -d).collect();
    if gap.iter().zip(&mask).any(|(g, &m)| m && *g <= 0.0) {
        // Non-aufbau / inverted gap: A is not SPD, CG is inappropriate.
        return Ok(None);
    }

    // Right-hand side b = −G_skel (so that A[U] = b reproduces the fixed point).
    let mut b = g_ov.clone();
    for (idx, v) in b.as_mut_slice().iter_mut().enumerate() {
        *v = if mask[idx] { -*v } else { 0.0 };
    }
    let bnorm = dot_slices(b.as_slice(), b.as_slice()).sqrt();
    if bnorm == 0.0 {
        return Ok(Some(Matrix::zeros(g_ov.rows, g_ov.cols)));
    }

    // Start from the uncoupled (preconditioner-only) solution: x0 = b / gap.
    let mut x = b.clone();
    for (idx, v) in x.as_mut_slice().iter_mut().enumerate() {
        *v = if mask[idx] { *v / gap[idx] } else { 0.0 };
    }
    let ax = cphf_apply_a(
        &x, denom, &mask, cv, co, molecule, params, basis, core, pair_sw, prof,
    )?;
    let mut r = b.clone();
    for (idx, v) in r.as_mut_slice().iter_mut().enumerate() {
        *v -= ax.as_slice()[idx];
    }
    let mut z = vec![0.0; n];
    for idx in 0..n {
        z[idx] = if mask[idx] {
            r.as_slice()[idx] / gap[idx]
        } else {
            0.0
        };
    }
    let mut p = Matrix::zeros(g_ov.rows, g_ov.cols);
    p.as_mut_slice().copy_from_slice(&z);
    let mut rz = dot_slices(r.as_slice(), &z);

    for _ in 0..limits.max_iterations {
        if prof {
            N_CPHF_ITER.fetch_add(1, Ordering::Relaxed);
        }
        // Convergence on the scaled residual, matching the fixed-point tolerance semantics.
        let rnorm = dot_slices(r.as_slice(), r.as_slice()).sqrt();
        if rnorm <= limits.tolerance * bnorm.max(1.0) {
            return Ok(Some(x));
        }
        let ap = cphf_apply_a(
            &p, denom, &mask, cv, co, molecule, params, basis, core, pair_sw, prof,
        )?;
        let pap = dot_slices(p.as_slice(), ap.as_slice());
        if !(pap.is_finite()) || pap <= 0.0 {
            // Negative curvature ⇒ A is not SPD here; hand back to the fixed-point solver.
            return Ok(None);
        }
        let alpha = rz / pap;
        for idx in 0..n {
            x.as_mut_slice()[idx] += alpha * p.as_slice()[idx];
            r.as_mut_slice()[idx] -= alpha * ap.as_slice()[idx];
        }
        for idx in 0..n {
            z[idx] = if mask[idx] {
                r.as_slice()[idx] / gap[idx]
            } else {
                0.0
            };
        }
        let rz_new = dot_slices(r.as_slice(), &z);
        let beta = rz_new / rz;
        rz = rz_new;
        for idx in 0..n {
            p.as_mut_slice()[idx] = z[idx] + beta * p.as_slice()[idx];
        }
        if !rz.is_finite() {
            return Ok(None);
        }
    }
    // Exhausted the iteration budget: let the caller's fixed-point path try (and report).
    Ok(None)
}

/// Solve the CPHF equations for one perturbation entirely in the MO occupied–virtual block.
///
/// The equations are **linear** in the response amplitudes,
/// `A[U] ≡ U ⊙ (ε_a − ε_i) + [G(∂P(U))]_ov = −G_skel`, and at a stable SCF solution the orbital
/// Hessian `A` is symmetric positive definite. The primary solver is therefore a **preconditioned
/// conjugate gradient** with the orbital-energy-gap preconditioner `M = ε_a − ε_i`: one operator
/// application per iteration (identical cost to the old fixed-point step) but monotone,
/// Krylov-optimal convergence instead of a damped fixed point that stalls whenever the gap is
/// small — precisely the stretched-bond regime a transition-state search explores.
///
/// If `A` is not positive definite (an SCF saddle rather than a minimum) CG can break down; that
/// is detected and the routine falls back to the DIIS-accelerated fixed-point iteration.
#[allow(clippy::too_many_arguments)]
pub(crate) fn cphf_ov(
    g_ov: &Matrix,
    denom: &Matrix,
    cv: &Matrix,
    co: &Matrix,
    molecule: &Molecule,
    params: &Pm6Parameters,
    basis: &crate::basis::Basis,
    core: &crate::hamiltonian::CoreHamiltonian,
    pair_sw: Option<&[f64]>,
    limits: CphfLimits,
) -> Result<Matrix> {
    // Uncoupled start: U0 = G / (ε_i − ε_a).
    let elem_div = |num: &Matrix| -> Matrix {
        let mut u = num.clone();
        for (uv, dv) in u.as_mut_slice().iter_mut().zip(denom.as_slice()) {
            *uv = if dv.abs() < 1.0e-10 { 0.0 } else { *uv / *dv };
        }
        u
    };
    let prof = std::env::var("PM6_TIMING").is_ok();

    // ---- Preconditioned conjugate gradient on A[U] = b ----
    // `denom = ε_i − ε_a` (negative); the SPD form uses `gap = ε_a − ε_i = −denom`.
    // Entries with a vanishing gap are frozen out (mask), matching `elem_div`.
    // `PM6_CPHF_SOLVER=diis` forces the legacy fixed-point path (debugging / comparison).
    if !cphf_force_diis() {
        if let Some(u) = cphf_pcg(
            g_ov, denom, cv, co, molecule, params, basis, core, pair_sw, prof, limits,
        )? {
            return Ok(u);
        }
    }

    let mut u = elem_div(g_ov);
    // DIIS (Pulay) acceleration of the fixed-point iteration — same converged
    // response, far fewer iterations (semiempirical CPHF is stiff otherwise).
    let mut hist_u: Vec<Matrix> = Vec::new();
    let mut hist_e: Vec<Matrix> = Vec::new();
    let max_diis = 8;
    // Returning an unconverged response would silently corrupt the Hessian, which is exactly
    // the regime (stretched bonds, small HOMO–LUMO gaps) a transition-state search explores.
    // Track the residual and fail loudly instead.
    let mut residual = f64::INFINITY;
    let mut converged = false;
    for _ in 0..limits.max_iterations {
        if prof {
            N_CPHF_ITER.fetch_add(1, Ordering::Relaxed);
        }
        let t0 = std::time::Instant::now();
        let r = ao_response_density(&u, cv, co);
        if prof {
            T_TRANSFORM_US.fetch_add(t0.elapsed().as_micros() as u64, Ordering::Relaxed);
        }
        let t1 = std::time::Instant::now();
        // Response two-electron operator G(∂P) = J(∂P) − K(½∂P), no H_core, with
        // the optional per-pair distance switch. pair_sw = None → exact.
        let g_resp_full =
            crate::fock::response_fock_rhf(molecule, basis, params, core, &r, pair_sw)?;
        if prof {
            T_FOCK_US.fetch_add(t1.elapsed().as_micros() as u64, Ordering::Relaxed);
        }
        let g_resp = project_ov(&g_resp_full, cv, co);
        let mut rhs = g_ov.clone();
        for (rv, gv) in rhs.as_mut_slice().iter_mut().zip(g_resp.as_slice()) {
            *rv += *gv;
        }
        let u_new = elem_div(&rhs);
        // Residual of the fixed-point map.
        let mut err = u_new.clone();
        let mut diff = 0.0;
        for (ev, ov) in err.as_mut_slice().iter_mut().zip(u.as_slice()) {
            *ev -= *ov;
            diff += *ev * *ev;
        }
        residual = diff.sqrt();
        if residual < limits.tolerance {
            u = u_new;
            converged = true;
            break;
        }
        // DIIS extrapolation: u ← Σ c_i u_new_i minimising Σ c_i e_i, Σ c_i = 1.
        hist_u.push(u_new.clone());
        hist_e.push(err);
        if hist_u.len() > max_diis {
            hist_u.remove(0);
            hist_e.remove(0);
        }
        u = cphf_diis(&hist_u, &hist_e).unwrap_or(u_new);
    }
    if !converged {
        return Err(crate::error::Pm6Error::CphfNotConverged {
            iterations: limits.max_iterations,
            residual,
            tolerance: limits.tolerance,
        });
    }
    Ok(u)
}

/// Pulay DIIS extrapolation for the CPHF fixed point: solve `B c = [0,−1]`
/// (`B_ij = ⟨e_i,e_j⟩`, normalised + ridge-regularised so the near-linearly-dependent
/// residuals of a stiff fixed point stay solvable) and return `Σ c_i u_i`.
fn cphf_diis(hist_u: &[Matrix], hist_e: &[Matrix]) -> Option<Matrix> {
    let m = hist_u.len();
    if m < 2 {
        return None;
    }
    // Normalise by the residual magnitudes (conditions B) then add a tiny ridge.
    let scale = (0..m)
        .map(|i| hist_e[i].frobenius_dot(&hist_e[i]).sqrt().max(1e-300))
        .collect::<Vec<_>>();
    let dim = m + 1;
    let mut b = crate::linalg::Matrix::zeros(dim, dim);
    for i in 0..m {
        for j in 0..m {
            let mut v = hist_e[i].frobenius_dot(&hist_e[j]) / (scale[i] * scale[j]);
            if i == j {
                v += 1e-10; // Tikhonov ridge against singularity
            }
            b[(i, j)] = v;
        }
        b[(i, m)] = -1.0;
        b[(m, i)] = -1.0;
    }
    let mut rhs = vec![0.0; dim];
    rhs[m] = -1.0;
    let cs = crate::linalg::solve_linear(&b, &rhs).ok()?;
    // Undo the normalisation and renormalise to Σ c = 1.
    let mut c: Vec<f64> = (0..m).map(|i| cs[i] / scale[i]).collect();
    let sum: f64 = c.iter().sum();
    if !sum.is_finite() || sum.abs() < 1e-300 {
        return None;
    }
    for ci in &mut c {
        *ci /= sum;
    }
    let mut out = crate::linalg::Matrix::zeros(hist_u[0].rows, hist_u[0].cols);
    for (ci, ui) in c.iter().zip(hist_u) {
        for (ov, uv) in out.as_mut_slice().iter_mut().zip(ui.as_slice()) {
            *ov += *ci * *uv;
        }
    }
    Some(out)
}

/// For each atom, the `(other_atom, core.pairs index)` of every two-center pair it
/// belongs to — lets the local CPHF gather an atom's neighbour pairs in O(1).
fn build_atom_pairs(
    core: &crate::hamiltonian::CoreHamiltonian,
    nat: usize,
) -> Vec<Vec<(usize, usize)>> {
    let mut ap = vec![Vec::new(); nat];
    for (idx, p) in core.pairs.iter().enumerate() {
        ap[p.a].push((p.b, idx));
        ap[p.b].push((p.a, idx));
    }
    ap
}

/// **Perturbation-LOCAL** two-electron response operator `G(∂P)` restricted to the
/// active atoms `S_P` (those within the cutoff of the perturbed atom), in the packed
/// local AO basis (`n_loc × n_loc`). Contracts `r_loc` over the one-center blocks and
/// the two-center pairs whose *both* atoms are active, neglecting the (screened, hence
/// negligible) coupling to distant atoms. With every atom active this equals the full
/// `response_fock_rhf`.
#[allow(clippy::too_many_arguments)]
fn local_fock(
    atoms: &[usize],
    loc_off: &[usize],
    atom_local: &[usize],
    n_loc: usize,
    r_loc: &Matrix,
    in_sp: &[bool],
    atom_pairs: &[Vec<(usize, usize)>],
    molecule: &Molecule,
    params: &Pm6Parameters,
    basis: &crate::basis::Basis,
    core: &crate::hamiltonian::CoreHamiltonian,
) -> Result<Matrix> {
    use crate::fock::oc_two_electron;
    let mut g = Matrix::zeros(n_loc, n_loc);
    for (li, &a) in atoms.iter().enumerate() {
        let elem = params.element(molecule.atoms[a].z)?;
        let n = basis.atom_norb[a];
        let lo = loc_off[li];
        let (gss, gsp, gpp, gp2, hsp) = (elem.g_ss, elem.g_sp, elem.g_pp, elem.g_p2, elem.h_sp);
        let oc = |i: usize, j: usize, k: usize, l: usize| -> f64 {
            if let Some(spd) = &elem.onecenter {
                spd.get(i, j, k, l)
            } else {
                oc_two_electron(i, j, k, l, gss, gsp, gpp, gp2, hsp)
            }
        };
        for mu in 0..n {
            for nu in 0..n {
                let mut acc = 0.0;
                for la in 0..n {
                    for si in 0..n {
                        acc += r_loc[(lo + la, lo + si)] * oc(mu, nu, la, si);
                        acc -= 0.5 * r_loc[(lo + la, lo + si)] * oc(mu, la, nu, si);
                    }
                }
                g[(lo + mu, lo + nu)] += acc;
            }
        }
    }
    for (li, &a) in atoms.iter().enumerate() {
        for &(b, idx) in &atom_pairs[a] {
            if !in_sp[b] {
                continue;
            }
            let pair = &core.pairs[idx];
            if a != pair.a {
                continue; // process each pair exactly once (from its `a` side)
            }
            let te = &pair.te;
            let (na, nb) = (te.norb_i, te.norb_j);
            let oa = loc_off[li];
            let ob = loc_off[atom_local[b]];
            for mu in 0..na {
                for nu in 0..na {
                    let mut acc = 0.0;
                    for la in 0..nb {
                        for si in 0..nb {
                            acc += r_loc[(ob + la, ob + si)] * te.two_e(mu, nu, la, si);
                        }
                    }
                    g[(oa + mu, oa + nu)] += acc;
                }
            }
            for la in 0..nb {
                for si in 0..nb {
                    let mut acc = 0.0;
                    for mu in 0..na {
                        for nu in 0..na {
                            acc += r_loc[(oa + mu, oa + nu)] * te.two_e(mu, nu, la, si);
                        }
                    }
                    g[(ob + la, ob + si)] += acc;
                }
            }
            for mu in 0..na {
                for la in 0..nb {
                    let mut acc = 0.0;
                    for nu in 0..na {
                        for si in 0..nb {
                            acc += 0.5 * r_loc[(oa + nu, ob + si)] * te.two_e(mu, nu, la, si);
                        }
                    }
                    let v = -acc;
                    g[(oa + mu, ob + la)] += v;
                    g[(ob + la, oa + mu)] = g[(oa + mu, ob + la)];
                }
            }
        }
    }
    Ok(g)
}

/// **Perturbation-local CPHF solve** for one perturbation (perturbed atom `p_atom`).
/// The whole AO round-trip (response density → response fock → project) is confined to
/// the active atoms within `r_off` of `p_atom` (a C² switch damps the boundary), so
/// each perturbation costs `O(neighbours·nvir·nocc)` rather than `O(nao²·nocc)` —
/// turning the Hessian from O(N⁴) toward O(N³). The MO occ–virt amplitude `u` stays
/// full. With `r_off` larger than the molecule it is bit-identical to [`cphf_ov`].
#[allow(clippy::too_many_arguments)]
fn cphf_ov_local(
    p_atom: usize,
    g_ov: &Matrix,
    denom: &Matrix,
    cv: &Matrix,
    co: &Matrix,
    molecule: &Molecule,
    params: &Pm6Parameters,
    basis: &crate::basis::Basis,
    core: &crate::hamiltonian::CoreHamiltonian,
    atom_pairs: &[Vec<(usize, usize)>],
    r_off: f64,
    limits: CphfLimits,
) -> Result<Matrix> {
    let nat = molecule.atoms.len();
    let r_on = (r_off - 2.0).max(0.0);
    let pos_p = molecule.atoms[p_atom].position;
    let mut atoms = Vec::new();
    let mut weight = Vec::new();
    let mut in_sp = vec![false; nat];
    let mut atom_local = vec![usize::MAX; nat];
    for a in 0..nat {
        let d = (molecule.atoms[a].position - pos_p).norm();
        let w = switch_fn(d, r_on, r_off);
        if w > 0.0 {
            atom_local[a] = atoms.len();
            in_sp[a] = true;
            atoms.push(a);
            weight.push(w);
        }
    }
    let mut loc_off = Vec::with_capacity(atoms.len());
    let mut global_aos = Vec::new();
    for &a in &atoms {
        loc_off.push(global_aos.len());
        let off = basis.atom_offset[a];
        for k in 0..basis.atom_norb[a] {
            global_aos.push(off + k);
        }
    }
    let n_loc = global_aos.len();
    let (nvir, nocc) = (cv.cols, co.cols);
    let mut cv_loc = Matrix::zeros(n_loc, nvir);
    let mut co_loc = Matrix::zeros(n_loc, nocc);
    for (li, &gao) in global_aos.iter().enumerate() {
        for a in 0..nvir {
            cv_loc[(li, a)] = cv[(gao, a)];
        }
        for i in 0..nocc {
            co_loc[(li, i)] = co[(gao, i)];
        }
    }
    // Per-local-AO switch weight (of its atom).
    let mut aow = vec![0.0; n_loc];
    for (li, _) in atoms.iter().enumerate() {
        let hi = if li + 1 < loc_off.len() {
            loc_off[li + 1]
        } else {
            n_loc
        };
        for k in loc_off[li]..hi {
            aow[k] = weight[li];
        }
    }

    let elem_div = |num: &Matrix| -> Matrix {
        let mut u = num.clone();
        for (uv, dv) in u.as_mut_slice().iter_mut().zip(denom.as_slice()) {
            *uv = if dv.abs() < 1.0e-10 { 0.0 } else { *uv / *dv };
        }
        u
    };
    let mut u = elem_div(g_ov);
    let mut hist_u: Vec<Matrix> = Vec::new();
    let mut hist_e: Vec<Matrix> = Vec::new();
    let max_diis = 8;
    let co_loc_t = co_loc.transpose();
    let cv_loc_t = cv_loc.transpose();
    let prof = std::env::var("PM6_TIMING").is_ok();
    let mut residual = f64::INFINITY;
    let mut converged = false;
    for _ in 0..limits.max_iterations {
        if prof {
            N_CPHF_ITER.fetch_add(1, Ordering::Relaxed);
            N_LOC_AOS.fetch_max(n_loc as u64, Ordering::Relaxed);
        }
        let t0 = std::time::Instant::now();
        let mut uw = u.clone();
        for x in uw.as_mut_slice() {
            *x *= 2.0;
        }
        let a_loc = cv_loc.matmul_seq(&uw); // n_loc × nocc
        let mut r_loc = a_loc.matmul_seq(&co_loc_t); // n_loc × n_loc
        add_transpose_in_place(&mut r_loc);
        for i in 0..n_loc {
            let wi = aow[i];
            for j in 0..n_loc {
                r_loc[(i, j)] *= wi * aow[j];
            }
        }
        if prof {
            T_TRANSFORM_US.fetch_add(t0.elapsed().as_micros() as u64, Ordering::Relaxed);
        }
        let t1 = std::time::Instant::now();
        let g_loc = local_fock(
            &atoms,
            &loc_off,
            &atom_local,
            n_loc,
            &r_loc,
            &in_sp,
            atom_pairs,
            molecule,
            params,
            basis,
            core,
        )?;
        if prof {
            T_FOCK_US.fetch_add(t1.elapsed().as_micros() as u64, Ordering::Relaxed);
        }
        let t2 = std::time::Instant::now();
        let m = g_loc.matmul_seq(&co_loc); // n_loc × nocc
        let g_resp = cv_loc_t.matmul_seq(&m); // nvir × nocc
        if prof {
            T_PROJ_US.fetch_add(t2.elapsed().as_micros() as u64, Ordering::Relaxed);
        }
        let mut rhs = g_ov.clone();
        for (rv, gv) in rhs.as_mut_slice().iter_mut().zip(g_resp.as_slice()) {
            *rv += *gv;
        }
        let u_new = elem_div(&rhs);
        let mut err = u_new.clone();
        let mut diff = 0.0;
        for (ev, ov) in err.as_mut_slice().iter_mut().zip(u.as_slice()) {
            *ev -= *ov;
            diff += *ev * *ev;
        }
        residual = diff.sqrt();
        if residual < limits.tolerance {
            u = u_new;
            converged = true;
            break;
        }
        hist_u.push(u_new.clone());
        hist_e.push(err);
        if hist_u.len() > max_diis {
            hist_u.remove(0);
            hist_e.remove(0);
        }
        u = cphf_diis(&hist_u, &hist_e).unwrap_or(u_new);
    }
    if !converged {
        return Err(crate::error::Pm6Error::CphfNotConverged {
            iterations: limits.max_iterations,
            residual,
            tolerance: limits.tolerance,
        });
    }
    Ok(u)
}

/// **Analytic open-shell (UHF) Cartesian Hessian** (eV/Bohr²). Same structure as the RHF path
/// but spin-resolved: the skeleton second derivative uses same-spin exchange
/// `−[Pα_μλ Pα_νσ + Pβ_μλ Pβ_νσ]`, and the response solves the **coupled** α/β CPHF equations
/// (the α and β responses are coupled through the total-density Coulomb term). Everything stays
/// in the per-spin MO occ–virt blocks — memory-lean, rayon-parallel. No finite differences.
fn analytic_hessian_uhf(
    molecule: &Molecule,
    params: &Pm6Parameters,
    options: &Pm6Options,
    scf: &crate::scf::Pm6Result,
) -> Result<Matrix> {
    use crate::dual2::Dual2;
    use crate::fock::build_fock_spin;
    let nat = molecule.atoms.len();
    let ndof = 3 * nat;
    let basis = crate::basis::Basis::build(molecule, params)?;
    let nao = basis.nao;
    let core = crate::hamiltonian::build_core_with_field(
        molecule,
        &basis,
        params,
        options.electric_field,
    )?;

    // Spin densities Pα = (P_tot + S)/2, Pβ = (P_tot − S)/2.
    let pt = scf.density.clone();
    let spin = scf.spin_density.as_ref().ok_or_else(|| {
        crate::error::Pm6Error::InvalidInput("UHF Hessian requires a spin density".into())
    })?;
    let mut pa = pt.clone();
    let mut pb = pt.clone();
    {
        let (pas, pbs) = (pa.as_mut_slice(), pb.as_mut_slice());
        let (pts, ss) = (pt.as_slice(), spin.as_slice());
        for i in 0..pts.len() {
            pas[i] = 0.5 * (pts[i] + ss[i]);
            pbs[i] = 0.5 * (pts[i] - ss[i]);
        }
    }
    // Recover both spin orbital sets by diagonalizing the converged spin Fock matrices.
    let fa = build_fock_spin(molecule, &basis, params, &core, &pt, &pa)?;
    let fb = build_fock_spin(molecule, &basis, params, &core, &pt, &pb)?;
    let (eps_a, ca) = symmetric_eigen(&fa)?;
    let (eps_b, cb) = symmetric_eigen(&fb)?;
    let n_alpha = scf.n_occ;
    let (_, multiplicity) = crate::scf::charge_and_multiplicity(molecule, options)?;
    let n_beta = scf.n_occ - (multiplicity - 1);

    // 1) Skeleton (fixed-density) second derivative — spin-resolved exchange.
    let mut hess = Matrix::zeros(ndof, ndof);
    let beta = |elem: &crate::params::Pm6Element, orb: u8| {
        if orb == 0 {
            elem.beta_s
        } else {
            elem.beta_p
        }
    };
    let pairs: Vec<(usize, usize)> = (0..nat)
        .flat_map(|u| ((u + 1)..nat).map(move |v| (u, v)))
        .collect();
    let stop = crate::interrupt::Token::current();
    let blocks: Vec<Result<(usize, usize, [[f64; 3]; 3])>> = {
        use rayon::prelude::*;
        pairs
            .par_iter()
            .map(|&(u, v)| -> Result<(usize, usize, [[f64; 3]; 3])> {
                stop.check()?;
                let eu = params.element(molecule.atoms[u].z)?;
                let ev = params.element(molecule.atoms[v].z)?;
                let (a, b) = if eu.has_p() || !ev.has_p() {
                    (u, v)
                } else {
                    (v, u)
                };
                let ea = params.element(molecule.atoms[a].z)?;
                let eb = params.element(molecule.atoms[b].z)?;
                let (posa, posb) = (molecule.atoms[a].position, molecule.atoms[b].position);
                let dvec = [
                    Dual2::var(posb.x - posa.x, 0),
                    Dual2::var(posb.y - posa.y, 1),
                    Dual2::var(posb.z - posa.z, 2),
                ];
                let te = crate::integrals::pair_two_electron_g::<Dual2>(ea, eb, dvec);
                let s = crate::overlap::diatom_overlap_dual2(ea, posa, eb, posb)?;
                let (oa, ob) = (basis.atom_offset[a], basis.atom_offset[b]);
                let (na, nb) = (basis.atom_norb[a], basis.atom_norb[b]);

                let mut epair = Dual2::constant(0.0);
                for i in 0..na {
                    let bi = beta(ea, basis.aos[oa + i].orb);
                    for j in 0..nb {
                        let bj = beta(eb, basis.aos[ob + j].orb);
                        let coef = pt[(oa + i, ob + j)] * (bi + bj);
                        epair = epair + s[i][j] * coef;
                    }
                }
                for i in 0..na {
                    for j in 0..na {
                        epair = epair + te.e1b(i, j) * pt[(oa + i, oa + j)];
                    }
                }
                for k in 0..nb {
                    for l in 0..nb {
                        epair = epair + te.e2a(k, l) * pt[(ob + k, ob + l)];
                    }
                }
                for mu in 0..na {
                    for nu in 0..na {
                        for la in 0..nb {
                            for si in 0..nb {
                                let coul = pt[(oa + mu, oa + nu)] * pt[(ob + la, ob + si)];
                                // Same-spin exchange: −(Pα_μλ Pα_νσ + Pβ_μλ Pβ_νσ).
                                let exch = -(pa[(oa + mu, ob + la)] * pa[(oa + nu, ob + si)]
                                    + pb[(oa + mu, ob + la)] * pb[(oa + nu, ob + si)]);
                                epair = epair + te.two_e(mu, nu, la, si) * (coul + exch);
                            }
                        }
                    }
                }
                let r = (dvec[0] * dvec[0] + dvec[1] * dvec[1] + dvec[2] * dvec[2]).sqrt();
                epair = epair
                    + crate::repulsion::pair_core_energy_scalar::<Dual2>(
                        params,
                        ea,
                        eb,
                        molecule.atoms[a].z,
                        molecule.atoms[b].z,
                        r,
                    );
                Ok((a, b, epair.h))
            })
            .collect()
    };
    for blk in blocks {
        let (a, b, hb) = blk?;
        for i in 0..3 {
            for j in 0..3 {
                let val = hb[i][j];
                hess[(3 * a + i, 3 * a + j)] += val;
                hess[(3 * b + i, 3 * b + j)] += val;
                hess[(3 * a + i, 3 * b + j)] -= val;
                hess[(3 * b + i, 3 * a + j)] -= val;
            }
        }
    }

    // 2+3) Coupled UCPHF relaxation term: H_relax[a][b] = 2 Σ_σ Gσ^a · Uσ^b.
    let nva = nao - n_alpha;
    let nvb = nao - n_beta;
    let have_a = nva > 0 && n_alpha > 0;
    let have_b = nvb > 0 && n_beta > 0;
    if have_a || have_b {
        let cva = submatrix_cols(&ca, n_alpha, nva);
        let coa = submatrix_cols(&ca, 0, n_alpha);
        let cvb = submatrix_cols(&cb, n_beta, nvb);
        let cob = submatrix_cols(&cb, 0, n_beta);
        let denom_a = ov_denominators(&eps_a, n_alpha, nva);
        let denom_b = ov_denominators(&eps_b, n_beta, nvb);

        let (gova, govb) = skeleton_fock_ov_spin(
            molecule, params, options, &basis, &pt, &pa, &pb, &cva, &coa, &cvb, &cob,
        )?;

        // Streamed in perturbation chunks (OOM guard): never hold all 3N coupled
        // α/β response ov-blocks at once.
        use rayon::prelude::*;
        let ov_total = nva
            .saturating_mul(n_alpha)
            .saturating_add(nvb.saturating_mul(n_beta));
        let resident_bytes = checked_workspace_bytes(&[ndof, ov_total, std::mem::size_of::<f64>()]);
        let per_response = checked_workspace_bytes(&[
            8usize,
            8usize
                .saturating_mul(nao.saturating_mul(nao))
                .saturating_add(20usize.saturating_mul(ov_total)),
        ]);
        let chunk = cphf_chunk_size(
            options,
            "UHF analytic Hessian",
            ndof,
            resident_bytes,
            per_response,
        )?;
        let limits = CphfLimits::molecular(options);
        let mut b0 = 0;
        while b0 < ndof {
            crate::interrupt::check()?;
            let b1 = (b0 + chunk).min(ndof);
            let uov_chunk: Vec<(Matrix, Matrix)> = (b0..b1)
                .into_par_iter()
                .map(|t| {
                    ucphf_ov(
                        &gova[t], &govb[t], &denom_a, &denom_b, &cva, &coa, &cvb, &cob, molecule,
                        params, &basis, &core, limits,
                    )
                })
                .collect::<Result<Vec<_>>>()?;
            let block: Vec<Vec<f64>> = (0..ndof)
                .into_par_iter()
                .map(|a| {
                    uov_chunk
                        .iter()
                        .map(|ub| {
                            2.0 * (gova[a].frobenius_dot(&ub.0) + govb[a].frobenius_dot(&ub.1))
                        })
                        .collect()
                })
                .collect();
            for (a, row) in block.into_iter().enumerate() {
                for (j, v) in row.into_iter().enumerate() {
                    hess[(a, b0 + j)] += v;
                }
            }
            b0 = b1;
        }
    }

    // Symmetrize in place to avoid a duplicate Hessian allocation.
    symmetrize_average_in_place(&mut hess);
    // Classical D3/H4/X correction second derivatives (variant-dependent; zero for plain PM6).
    let ch = correction_hessian(molecule, options.correction_options());
    for i in 0..ndof {
        for j in 0..ndof {
            hess[(i, j)] += ch[(i, j)];
        }
    }
    Ok(hess)
}

/// Spin-resolved skeleton derivative Fock ov-blocks: returns `(Gα, Gβ)` per DOF. The resonance,
/// electron–core, and Coulomb `J(P_tot)` parts are spin-independent (shared); the exchange
/// differs — `Kα(Pα)` into the α Fock, `Kβ(Pβ)` into the β Fock. Built one atom at a time and
/// projected to each spin's occ–virt block (peak memory `O(nao²)`).
#[allow(clippy::too_many_arguments)]
pub(crate) fn skeleton_fock_ov_spin(
    molecule: &Molecule,
    params: &Pm6Parameters,
    options: &Pm6Options,
    basis: &crate::basis::Basis,
    pt: &Matrix,
    pa: &Matrix,
    pb: &Matrix,
    cva: &Matrix,
    coa: &Matrix,
    cvb: &Matrix,
    cob: &Matrix,
) -> Result<(Vec<Matrix>, Vec<Matrix>)> {
    use crate::integrals::pair_two_electron_dual;
    use crate::overlap::diatom_overlap_dual;
    use rayon::prelude::*;
    let nat = molecule.atoms.len();
    let nao = basis.nao;
    let beta = |e: &crate::params::Pm6Element, orb: u8| if orb == 0 { e.beta_s } else { e.beta_p };

    let bytes_per_atom = checked_workspace_bytes(&[6, nao, nao, std::mem::size_of::<f64>()]);
    let workers = hessian_worker_count(options, nat, bytes_per_atom);
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(workers)
        .build()
        .map_err(|e| crate::error::Pm6Error::InvalidInput(format!("rayon pool: {e}")))?;
    let stop = crate::interrupt::Token::current();
    let per_atom: Vec<Result<[(Matrix, Matrix); 3]>> = pool.install(|| {
        (0..nat)
            .into_par_iter()
            .map(|c| -> Result<[(Matrix, Matrix); 3]> {
                stop.check()?;
                let mut fa = [
                    Matrix::zeros(nao, nao),
                    Matrix::zeros(nao, nao),
                    Matrix::zeros(nao, nao),
                ];
                let mut fb = [
                    Matrix::zeros(nao, nao),
                    Matrix::zeros(nao, nao),
                    Matrix::zeros(nao, nao),
                ];
                for x in 0..nat {
                    if x == c {
                        continue;
                    }
                    let (u, v) = (c.min(x), c.max(x));
                    let eu = params.element(molecule.atoms[u].z)?;
                    let ev = params.element(molecule.atoms[v].z)?;
                    let (a, b) = if eu.has_p() || !ev.has_p() {
                        (u, v)
                    } else {
                        (v, u)
                    };
                    let ea = params.element(molecule.atoms[a].z)?;
                    let eb = params.element(molecule.atoms[b].z)?;
                    let (posa, posb) = (molecule.atoms[a].position, molecule.atoms[b].position);
                    let sign = if c == b { 1.0 } else { -1.0 };
                    let te = pair_two_electron_dual(ea, eb, posb - posa);
                    let s = diatom_overlap_dual(ea, posa, eb, posb)?;
                    let (oa, ob) = (basis.atom_offset[a], basis.atom_offset[b]);
                    let (na, nb) = (basis.atom_norb[a], basis.atom_norb[b]);

                    for axis in 0..3 {
                        // Borrow both spin Fock matrices for this atom (distinct arrays fa/fb).
                        let fma = &mut fa[axis];
                        let fmb = &mut fb[axis];
                        // Shared (spin-independent): resonance, e-core, Coulomb J(P_tot) → into BOTH,
                        // per-pair (do NOT copy the running-accumulated matrix, which would
                        // re-add earlier neighbours' contributions).
                        for i in 0..na {
                            let bi = beta(ea, basis.aos[oa + i].orb);
                            for j in 0..nb {
                                let bj = beta(eb, basis.aos[ob + j].orb);
                                let val = sign * 0.5 * (bi + bj) * s[i][j].d[axis];
                                fma[(oa + i, ob + j)] += val;
                                fma[(ob + j, oa + i)] += val;
                                fmb[(oa + i, ob + j)] += val;
                                fmb[(ob + j, oa + i)] += val;
                            }
                        }
                        for i in 0..na {
                            for j in 0..na {
                                let val = sign * te.e1b(i, j).d[axis];
                                fma[(oa + i, oa + j)] += val;
                                fmb[(oa + i, oa + j)] += val;
                            }
                        }
                        for k in 0..nb {
                            for l in 0..nb {
                                let val = sign * te.e2a(k, l).d[axis];
                                fma[(ob + k, ob + l)] += val;
                                fmb[(ob + k, ob + l)] += val;
                            }
                        }
                        for mu in 0..na {
                            for nu in 0..na {
                                let mut acc = 0.0;
                                for la in 0..nb {
                                    for si in 0..nb {
                                        acc += pt[(ob + la, ob + si)]
                                            * te.two_e(mu, nu, la, si).d[axis];
                                    }
                                }
                                let val = sign * acc;
                                fma[(oa + mu, oa + nu)] += val;
                                fmb[(oa + mu, oa + nu)] += val;
                            }
                        }
                        for la in 0..nb {
                            for si in 0..nb {
                                let mut acc = 0.0;
                                for mu in 0..na {
                                    for nu in 0..na {
                                        acc += pt[(oa + mu, oa + nu)]
                                            * te.two_e(mu, nu, la, si).d[axis];
                                    }
                                }
                                let val = sign * acc;
                                fma[(ob + la, ob + si)] += val;
                                fmb[(ob + la, ob + si)] += val;
                            }
                        }
                        // Same-spin exchange Kσ (coefficient −1): Kα(Pα) → fa, Kβ(Pβ) → fb.
                        for mu in 0..na {
                            for la in 0..nb {
                                let mut acca = 0.0;
                                let mut accb = 0.0;
                                for nu in 0..na {
                                    for si in 0..nb {
                                        let dw = te.two_e(mu, nu, la, si).d[axis];
                                        acca += pa[(oa + nu, ob + si)] * dw;
                                        accb += pb[(oa + nu, ob + si)] * dw;
                                    }
                                }
                                let va = sign * (-acca);
                                let vb = sign * (-accb);
                                fma[(oa + mu, ob + la)] += va;
                                fma[(ob + la, oa + mu)] += va;
                                fmb[(oa + mu, ob + la)] += vb;
                                fmb[(ob + la, oa + mu)] += vb;
                            }
                        }
                    }
                }
                // External field, both spin channels: the one-electron term is spin-independent,
                // so each channel gets the same `F_axis` on atom `c`'s AO diagonal. See the RHF
                // path in `skeleton_fock_ov` for why this is the field's only route into the
                // Hessian.
                if let Some(f) = options.electric_field {
                    let off = basis.atom_offset[c];
                    for (axis, fv) in [f.x, f.y, f.z].into_iter().enumerate() {
                        for mu in 0..basis.atom_norb[c] {
                            fa[axis][(off + mu, off + mu)] += fv;
                            fb[axis][(off + mu, off + mu)] += fv;
                        }
                    }
                }
                Ok([
                    (project_ov(&fa[0], cva, coa), project_ov(&fb[0], cvb, cob)),
                    (project_ov(&fa[1], cva, coa), project_ov(&fb[1], cvb, cob)),
                    (project_ov(&fa[2], cva, coa), project_ov(&fb[2], cvb, cob)),
                ])
            })
            .collect()
    });

    let mut gova: Vec<Matrix> = Vec::with_capacity(3 * nat);
    let mut govb: Vec<Matrix> = Vec::with_capacity(3 * nat);
    for res in per_atom {
        let arr = res?;
        for (ga, gb) in arr {
            gova.push(ga);
            govb.push(gb);
        }
    }
    Ok((gova, govb))
}

/// Apply the UHF orbital-Hessian operator to a concatenated `(Uα, Uβ)` amplitude pair:
/// `Aσ[U] = Uσ ⊙ gapσ + [J(ΔP_tot) − Kσ(ΔPσ)]_ov`, `gapσ = εσ_a − εσ_i`. Symmetric on the
/// combined space, so the same preconditioned CG applies as in the closed-shell case.
#[allow(clippy::too_many_arguments)]
fn ucphf_apply_a(
    ua: &Matrix,
    ub: &Matrix,
    denom_a: &Matrix,
    denom_b: &Matrix,
    mask_a: &[bool],
    mask_b: &[bool],
    cva: &Matrix,
    coa: &Matrix,
    cvb: &Matrix,
    cob: &Matrix,
    molecule: &Molecule,
    params: &Pm6Parameters,
    basis: &crate::basis::Basis,
    core: &crate::hamiltonian::CoreHamiltonian,
) -> Result<(Matrix, Matrix)> {
    let dpa = ao_response_density_w(ua, cva, coa, 1.0);
    let dpb = ao_response_density_w(ub, cvb, cob, 1.0);
    let mut dpt = dpa.clone();
    for (t, x) in dpt.as_mut_slice().iter_mut().zip(dpb.as_slice()) {
        *t += *x;
    }
    let mut fa_r = crate::fock::build_fock_spin(molecule, basis, params, core, &dpt, &dpa)?;
    let mut fb_r = crate::fock::build_fock_spin(molecule, basis, params, core, &dpt, &dpb)?;
    for (xv, hv) in fa_r.as_mut_slice().iter_mut().zip(core.h_core.as_slice()) {
        *xv -= *hv;
    }
    for (xv, hv) in fb_r.as_mut_slice().iter_mut().zip(core.h_core.as_slice()) {
        *xv -= *hv;
    }
    let mut oa = project_ov(&fa_r, cva, coa);
    let mut ob = project_ov(&fb_r, cvb, cob);
    for (idx, v) in oa.as_mut_slice().iter_mut().enumerate() {
        if mask_a[idx] {
            *v += ua.as_slice()[idx] * (-denom_a.as_slice()[idx]);
        } else {
            *v = 0.0;
        }
    }
    for (idx, v) in ob.as_mut_slice().iter_mut().enumerate() {
        if mask_b[idx] {
            *v += ub.as_slice()[idx] * (-denom_b.as_slice()[idx]);
        } else {
            *v = 0.0;
        }
    }
    Ok((oa, ob))
}

/// Preconditioned CG for the coupled α/β CPHF equations. `Ok(None)` ⇒ not SPD / no convergence,
/// so the caller falls back to the fixed-point iteration.
#[allow(clippy::too_many_arguments)]
fn ucphf_pcg(
    ga: &Matrix,
    gb: &Matrix,
    denom_a: &Matrix,
    denom_b: &Matrix,
    cva: &Matrix,
    coa: &Matrix,
    cvb: &Matrix,
    cob: &Matrix,
    molecule: &Molecule,
    params: &Pm6Parameters,
    basis: &crate::basis::Basis,
    core: &crate::hamiltonian::CoreHamiltonian,
    limits: CphfLimits,
) -> Result<Option<(Matrix, Matrix)>> {
    let mask_a: Vec<bool> = denom_a
        .as_slice()
        .iter()
        .map(|d| d.abs() >= 1.0e-10)
        .collect();
    let mask_b: Vec<bool> = denom_b
        .as_slice()
        .iter()
        .map(|d| d.abs() >= 1.0e-10)
        .collect();
    let gap_a: Vec<f64> = denom_a.as_slice().iter().map(|d| -d).collect();
    let gap_b: Vec<f64> = denom_b.as_slice().iter().map(|d| -d).collect();
    if gap_a.iter().zip(&mask_a).any(|(g, &m)| m && *g <= 0.0)
        || gap_b.iter().zip(&mask_b).any(|(g, &m)| m && *g <= 0.0)
    {
        return Ok(None); // non-aufbau: A is not SPD
    }

    let neg_masked = |g: &Matrix, mask: &[bool]| -> Matrix {
        let mut b = g.clone();
        for (idx, v) in b.as_mut_slice().iter_mut().enumerate() {
            *v = if mask[idx] { -*v } else { 0.0 };
        }
        b
    };
    let ba = neg_masked(ga, &mask_a);
    let bb = neg_masked(gb, &mask_b);
    let bnorm = (dot_slices(ba.as_slice(), ba.as_slice())
        + dot_slices(bb.as_slice(), bb.as_slice()))
    .sqrt();
    if bnorm == 0.0 {
        return Ok(Some((
            Matrix::zeros(ga.rows, ga.cols),
            Matrix::zeros(gb.rows, gb.cols),
        )));
    }
    let precond = |r: &Matrix, gap: &[f64], mask: &[bool]| -> Matrix {
        let mut z = r.clone();
        for (idx, v) in z.as_mut_slice().iter_mut().enumerate() {
            *v = if mask[idx] { *v / gap[idx] } else { 0.0 };
        }
        z
    };

    let mut xa = precond(&ba, &gap_a, &mask_a);
    let mut xb = precond(&bb, &gap_b, &mask_b);
    let (axa, axb) = ucphf_apply_a(
        &xa, &xb, denom_a, denom_b, &mask_a, &mask_b, cva, coa, cvb, cob, molecule, params, basis,
        core,
    )?;
    let mut ra = ba.clone();
    let mut rb = bb.clone();
    for (idx, v) in ra.as_mut_slice().iter_mut().enumerate() {
        *v -= axa.as_slice()[idx];
    }
    for (idx, v) in rb.as_mut_slice().iter_mut().enumerate() {
        *v -= axb.as_slice()[idx];
    }
    let mut za = precond(&ra, &gap_a, &mask_a);
    let mut zb = precond(&rb, &gap_b, &mask_b);
    let mut pa = za.clone();
    let mut pb = zb.clone();
    let mut rz =
        dot_slices(ra.as_slice(), za.as_slice()) + dot_slices(rb.as_slice(), zb.as_slice());

    for _ in 0..limits.max_iterations {
        let rnorm = (dot_slices(ra.as_slice(), ra.as_slice())
            + dot_slices(rb.as_slice(), rb.as_slice()))
        .sqrt();
        if rnorm <= limits.tolerance * bnorm.max(1.0) {
            return Ok(Some((xa, xb)));
        }
        let (apa, apb) = ucphf_apply_a(
            &pa, &pb, denom_a, denom_b, &mask_a, &mask_b, cva, coa, cvb, cob, molecule, params,
            basis, core,
        )?;
        let pap =
            dot_slices(pa.as_slice(), apa.as_slice()) + dot_slices(pb.as_slice(), apb.as_slice());
        if !pap.is_finite() || pap <= 0.0 {
            return Ok(None);
        }
        let alpha = rz / pap;
        for idx in 0..xa.as_slice().len() {
            xa.as_mut_slice()[idx] += alpha * pa.as_slice()[idx];
            ra.as_mut_slice()[idx] -= alpha * apa.as_slice()[idx];
        }
        for idx in 0..xb.as_slice().len() {
            xb.as_mut_slice()[idx] += alpha * pb.as_slice()[idx];
            rb.as_mut_slice()[idx] -= alpha * apb.as_slice()[idx];
        }
        za = precond(&ra, &gap_a, &mask_a);
        zb = precond(&rb, &gap_b, &mask_b);
        let rz_new =
            dot_slices(ra.as_slice(), za.as_slice()) + dot_slices(rb.as_slice(), zb.as_slice());
        if !rz_new.is_finite() {
            return Ok(None);
        }
        let beta = rz_new / rz;
        rz = rz_new;
        for idx in 0..pa.as_slice().len() {
            pa.as_mut_slice()[idx] = za.as_slice()[idx] + beta * pa.as_slice()[idx];
        }
        for idx in 0..pb.as_slice().len() {
            pb.as_mut_slice()[idx] = zb.as_slice()[idx] + beta * pb.as_slice()[idx];
        }
    }
    Ok(None)
}

/// Coupled α/β CPHF solve for one perturbation (MO occ–virt blocks). Solved by preconditioned
/// conjugate gradient on the combined `(Uα, Uβ)` space (see [`cphf_ov`]), falling back to the
/// fixed-point iteration `Uσ = (Gσ_skel + [J(ΔP_tot) − Kσ(ΔPσ)]_ov) / (εσ_i − εσ_a)` if the
/// orbital Hessian is not positive definite. The α and β channels couple through the total
/// response density `ΔP_tot = ΔPα + ΔPβ` in the Coulomb term.
#[allow(clippy::too_many_arguments)]
pub(crate) fn ucphf_ov(
    ga: &Matrix,
    gb: &Matrix,
    denom_a: &Matrix,
    denom_b: &Matrix,
    cva: &Matrix,
    coa: &Matrix,
    cvb: &Matrix,
    cob: &Matrix,
    molecule: &Molecule,
    params: &Pm6Parameters,
    basis: &crate::basis::Basis,
    core: &crate::hamiltonian::CoreHamiltonian,
    limits: CphfLimits,
) -> Result<(Matrix, Matrix)> {
    let div = |num: &Matrix, denom: &Matrix| -> Matrix {
        let mut u = num.clone();
        for (uv, dv) in u.as_mut_slice().iter_mut().zip(denom.as_slice()) {
            *uv = if dv.abs() < 1.0e-10 { 0.0 } else { *uv / *dv };
        }
        u
    };
    if !cphf_force_diis() {
        if let Some(uab) = ucphf_pcg(
            ga, gb, denom_a, denom_b, cva, coa, cvb, cob, molecule, params, basis, core, limits,
        )? {
            return Ok(uab);
        }
    }
    let mut ua = div(ga, denom_a);
    let mut ub = div(gb, denom_b);
    let mut residual = f64::INFINITY;
    let mut converged = false;
    for _ in 0..limits.max_iterations {
        let dpa = ao_response_density_w(&ua, cva, coa, 1.0);
        let dpb = ao_response_density_w(&ub, cvb, cob, 1.0);
        let mut dpt = dpa.clone();
        for (t, x) in dpt.as_mut_slice().iter_mut().zip(dpb.as_slice()) {
            *t += *x;
        }
        // Response two-electron Focks Gσ(ΔP) = build_fock_spin(ΔP_tot, ΔPσ) − H_core.
        let mut fa_r = crate::fock::build_fock_spin(molecule, basis, params, core, &dpt, &dpa)?;
        let mut fb_r = crate::fock::build_fock_spin(molecule, basis, params, core, &dpt, &dpb)?;
        for (xv, hv) in fa_r.as_mut_slice().iter_mut().zip(core.h_core.as_slice()) {
            *xv -= *hv;
        }
        for (xv, hv) in fb_r.as_mut_slice().iter_mut().zip(core.h_core.as_slice()) {
            *xv -= *hv;
        }
        let ga_resp = project_ov(&fa_r, cva, coa);
        let gb_resp = project_ov(&fb_r, cvb, cob);
        let mut rhs_a = ga.clone();
        for (rv, gv) in rhs_a.as_mut_slice().iter_mut().zip(ga_resp.as_slice()) {
            *rv += *gv;
        }
        let mut rhs_b = gb.clone();
        for (rv, gv) in rhs_b.as_mut_slice().iter_mut().zip(gb_resp.as_slice()) {
            *rv += *gv;
        }
        let ua_new = div(&rhs_a, denom_a);
        let ub_new = div(&rhs_b, denom_b);
        let mut diff = 0.0;
        for (nv, ov) in ua_new.as_slice().iter().zip(ua.as_slice()) {
            diff += (nv - ov) * (nv - ov);
        }
        for (nv, ov) in ub_new.as_slice().iter().zip(ub.as_slice()) {
            diff += (nv - ov) * (nv - ov);
        }
        ua = ua_new;
        ub = ub_new;
        residual = diff.sqrt();
        if residual < limits.tolerance {
            converged = true;
            break;
        }
    }
    if !converged {
        return Err(crate::error::Pm6Error::CphfNotConverged {
            iterations: limits.max_iterations,
            residual,
            tolerance: limits.tolerance,
        });
    }
    Ok((ua, ub))
}

#[inline]
fn displace(p: &mut Vec3, k: usize, d: f64) {
    match k {
        0 => p.x += d,
        1 => p.y += d,
        _ => p.z += d,
    }
}
#[inline]
fn component(v: &Vec3, k: usize) -> f64 {
    match k {
        0 => v.x,
        1 => v.y,
        _ => v.z,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::optimizer::{optimize, OptOptions};

    #[test]
    fn cphf_batch_respects_memory_budget() {
        let opts = Pm6Options {
            hessian_memory_mb: 1,
            ..Pm6Options::default()
        };
        let chunk = cphf_chunk_size(&opts, "test", 100, MIB / 2, MIB / 8).unwrap();
        assert_eq!(chunk, 4);
        let err = cphf_chunk_size(&opts, "test", 100, MIB, MIB / 8).unwrap_err();
        assert!(matches!(err, crate::error::Pm6Error::ResourceLimit { .. }));
    }

    #[test]
    fn analytic_hessian_matches_numerical() {
        // The CPHF analytic Hessian must match the finite-difference Hessian (FD of the
        // full-SCF gradient) — the independent ground truth.
        let mol = Molecule::from_xyz_str(
            "3\nwater\nO 0.0 0.0 0.0\nH 0.97 0.02 0.0\nH -0.25 0.94 0.0\n",
            0.0,
        )
        .unwrap();
        let params = Pm6Parameters::standard().unwrap();
        let opts = Pm6Options::default();
        let ha = analytic_hessian(&mol, &params, &opts, 1.0e-3).unwrap();
        let hn = numerical_hessian(&mol, &params, &opts, 1.0e-3).unwrap();
        let ndof = ha.rows;
        let mut max_delta = 0.0_f64;
        for i in 0..ndof {
            for j in 0..ndof {
                max_delta = max_delta.max((ha[(i, j)] - hn[(i, j)]).abs());
            }
        }
        eprintln!("analytic-vs-numerical Hessian max delta = {max_delta:.2e} eV/Bohr^2");
        assert!(max_delta < 1.0e-3, "Hessian mismatch {max_delta:.3e}");
    }

    #[test]
    fn gradient_onaxis_dpair_is_correct() {
        // Regression: an on-axis d-pair in an ASYMMETRIC environment must NOT give a wrong
        // analytic gradient. Zn-Cl1 lies exactly on +z; Cl2 is off to the side (bent,
        // asymmetric density), so the transverse force on the on-axis pair is genuinely nonzero
        // — the singular-frame branch would drop it (≈0.2 eV/Bohr error) without the frame fix.
        let params = Pm6Parameters::standard().unwrap();
        let opts = Pm6Options::default();
        let mol = Molecule::from_xyz_str(
            "3\nZnCl2 bent, one bond on z\nZn 0 0 0\nCl 0 0 2.07\nCl 1.6 0.0 -0.9\n",
            0.0,
        )
        .unwrap();
        let ga = crate::gradient::closed_form_gradient(&mol, &params, &opts).unwrap();
        let gn = crate::gradient::numerical_gradient(&mol, &params, &opts, 5.0e-4).unwrap();
        let mut maxd = 0.0_f64;
        for a in 0..mol.atoms.len() {
            for k in 0..3 {
                maxd = maxd.max((ga.gradient[a].get(k) - gn.gradient[a].get(k)).abs());
            }
        }
        eprintln!("on-axis d-pair gradient: analytic vs FD-of-energy maxΔ = {maxd:.4e} eV/Bohr");
        assert!(
            maxd < 1e-5,
            "on-axis d-pair gradient wrong: {maxd:.3e} eV/Bohr"
        );
    }

    #[test]
    fn correction_variant_hessian_matches_numerical() {
        // The analytic Hessian must include the classical D3/H4/X second derivatives: for a
        // hydrogen-bonded water dimer under PM6-D3H4 it must still match the numerical Hessian
        // (which finite-differences the correction-inclusive gradient). A missing correction
        // Hessian would make the two disagree by the dispersion/H-bond curvature.
        let mol = Molecule::from_xyz_str(
            "6\nwater dimer\nO 0.0 0.0 0.0\nH 0.96 0.0 0.0\nH -0.24 0.93 0.0\n\
             O 0.0 0.0 2.9\nH 0.9 0.0 3.2\nH -0.24 0.0 2.0\n",
            0.0,
        )
        .unwrap();
        let params = Pm6Parameters::standard().unwrap();
        let opts = Pm6Options {
            variant: crate::corrections::Variant::Pm6D3H4,
            ..Pm6Options::default()
        };
        let ha = analytic_hessian(&mol, &params, &opts, 1.0e-3).unwrap();
        let hn = numerical_hessian(&mol, &params, &opts, 1.0e-3).unwrap();
        // Sanity: without the correction Hessian the two would differ; confirm the plain-PM6
        // analytic Hessian of the same geometry is *different* (i.e. corrections contribute).
        let opts_plain = Pm6Options::default();
        let ha_plain = analytic_hessian(&mol, &params, &opts_plain, 1.0e-3).unwrap();
        let mut maxd = 0.0_f64;
        let mut maxcorr = 0.0_f64;
        for i in 0..ha.rows {
            for j in 0..ha.rows {
                maxd = maxd.max((ha[(i, j)] - hn[(i, j)]).abs());
                maxcorr = maxcorr.max((ha[(i, j)] - ha_plain[(i, j)]).abs());
            }
        }
        eprintln!("D3H4 Hessian: analytic-vs-numerical maxΔ={maxd:.3e}  correction contribution maxΔ={maxcorr:.3e}");
        assert!(
            maxcorr > 1e-4,
            "correction Hessian is negligible — is it being added? {maxcorr:.2e}"
        );
        assert!(
            maxd < 5e-5,
            "D3H4 analytic vs numerical Hessian mismatch {maxd:.3e}"
        );
    }

    #[test]
    fn hessian_frame_rotation_is_exact() {
        // The frame-rotation back-transform must be exact: for a generic (non-degenerate)
        // d molecule, computing the Hessian in a rotated frame and rotating it back must
        // reproduce the directly-computed Hessian to round-off. Isolates the transform from
        // any electronic (degeneracy) effect.
        let params = Pm6Parameters::standard().unwrap();
        let opts = Pm6Options::default();
        let mol = Molecule::from_xyz_str(
            "3\nSCl2\nS 0.0 0.0 0.0\nCl 1.5 0.7 0.3\nCl -1.4 0.8 0.2\n",
            0.0,
        )
        .unwrap();
        let h_direct = analytic_hessian_core(&mol, &params, &opts, 1.0e-3).unwrap();
        let r0 = crate::frame::euler_rotation(0.6, 0.7, 0.9);
        let h_rot = analytic_hessian_core(
            &crate::frame::rotate_molecule(&mol, &r0),
            &params,
            &opts,
            1.0e-3,
        )
        .unwrap();
        let h_back = crate::frame::back_rotate_hessian(&h_rot, &r0);
        let mut maxd = 0.0_f64;
        for i in 0..h_direct.rows {
            for j in 0..h_direct.rows {
                maxd = maxd.max((h_direct[(i, j)] - h_back[(i, j)]).abs());
            }
        }
        eprintln!("frame-rotation round-trip maxΔ = {maxd:.3e}");
        assert!(
            maxd < 1e-8,
            "frame-rotation back-transform not exact: {maxd:.3e}"
        );
    }

    #[test]
    fn d_orbital_analytic_hessian_matches_numerical() {
        // Closed-shell d systems now take the analytic spd CPHF Hessian; it must
        // agree with the numerical (central-difference) Hessian. Test HBr (Br has a
        // PM6 valence d shell) and ZnCl2 (d on the metal and on Cl).
        let params = Pm6Parameters::standard().unwrap();
        let opts = Pm6Options::default();
        let mut fails: Vec<String> = Vec::new();
        for xyz in [
            "2\nHBr collinear\nH 0.0 0.0 0.0\nBr 0.0 0.0 1.48\n",
            "3\nZnCl2 collinear\nZn 0 0 0\nCl 0 0 2.07\nCl 0 0 -2.07\n",
            // Linear ZnCl2 along a generic axis (wrapper does NOT trigger) — isolates any
            // linear/triatomic issue from the z-axis singularity.
            "3\nZnCl2 genaxis\nZn 0 0 0\nCl 1.195 1.195 1.195\nCl -1.195 -1.195 -1.195\n",
            // Non-collinear (tetrahedral) — no bond lies on a coordinate axis.
            "5\nTiCl4\nTi 0 0 0\nCl 1.3 1.3 1.3\nCl -1.3 -1.3 1.3\nCl 1.3 -1.3 -1.3\nCl -1.3 1.3 -1.3\n",
            // Bent HBr-like (sp-d): displace off the z axis.
            "2\nHBr bent\nH 0.3 0.2 0.0\nBr 0.0 0.0 1.48\n",
            // d-d diatomic (Cl2, closed shell), generic off-axis orientation.
            "2\nCl2 offaxis\nCl 0.0 0.0 0.0\nCl 1.3 0.9 0.7\n",
            // d-d diatomic (ZnS, closed shell), generic off-axis orientation.
            "2\nZnS offaxis\nZn 0.0 0.0 0.0\nS 1.4 1.0 0.8\n",
        ] {
            let mol = Molecule::from_xyz_str(xyz, 0.0).unwrap();
            let ha = analytic_hessian(&mol, &params, &opts, 1.0e-3).unwrap();
            let hn = numerical_hessian(&mol, &params, &opts, 1.0e-3).unwrap();
            let n = ha.rows;
            let mut maxd = 0.0_f64;
            let mut maxasym = 0.0_f64;
            for i in 0..n {
                for j in 0..n {
                    assert!(ha[(i, j)].is_finite());
                    maxasym = maxasym.max((ha[(i, j)] - ha[(j, i)]).abs());
                    maxd = maxd.max((ha[(i, j)] - hn[(i, j)]).abs());
                }
            }
            let label = xyz.lines().nth(1).unwrap_or("");
            eprintln!("d-Hessian maxΔ = {maxd:.3e} (asym {maxasym:.1e}) for [{label}]");
            if maxasym >= 1e-6 || maxd >= 5e-6 {
                fails.push(format!("{label}: maxΔ={maxd:.3e} asym={maxasym:.1e}"));
            }
        }
        assert!(fails.is_empty(), "d-Hessian failures: {fails:?}");
    }

    #[test]
    fn d_hessian_fd_step_is_quadratic() {
        // The user's diagnostic, as a permanent check: a *correct* analytic Hessian differs from
        // the finite-difference Hessian only by FD truncation, which scales as h². We halve the
        // step twice and require the discrepancy to shrink by ≈4× each time (and be tiny). A
        // broken analytic Hessian would instead plateau at an h-independent error.
        let params = Pm6Parameters::standard().unwrap();
        let opts = Pm6Options::default();
        // Tetrahedral TiCl4: bonds on (1,1,1); all Cl-Cl bonds lie in coordinate planes — the
        // configuration that previously exposed the zero-valued-coefficient derivative drop.
        let mol = Molecule::from_xyz_str(
            "5\nTiCl4\nTi 0 0 0\nCl 1.3 1.3 1.3\nCl -1.3 -1.3 1.3\nCl 1.3 -1.3 -1.3\nCl -1.3 1.3 -1.3\n",
            0.0,
        )
        .unwrap();
        let ha = analytic_hessian(&mol, &params, &opts, 1.0e-3).unwrap();
        let dev = |h: f64| -> f64 {
            let hn = numerical_hessian(&mol, &params, &opts, h).unwrap();
            let mut m = 0.0_f64;
            for i in 0..ha.rows {
                for j in 0..ha.rows {
                    m = m.max((ha[(i, j)] - hn[(i, j)]).abs());
                }
            }
            m
        };
        let (d4, d2, d1) = (dev(4.0e-3), dev(2.0e-3), dev(1.0e-3));
        eprintln!("FD-step scaling: h=4e-3 {d4:.2e}  h=2e-3 {d2:.2e}  h=1e-3 {d1:.2e}");
        // Halving h must cut the discrepancy by ~4× (h²); allow slack for the FD noise floor.
        assert!(d1 < 5e-6, "analytic Hessian not converging to FD: {d1:.2e}");
        assert!(
            d4 / d2 > 2.5 && d2 / d1 > 2.5,
            "FD discrepancy not ~h² (analytic bug): {d4:.2e},{d2:.2e},{d1:.2e}"
        );
    }

    #[test]
    fn analytic_hessian_uhf_radical() {
        // Methyl radical (doublet, UHF): the coupled α/β CPHF (UCPHF) analytic Hessian must
        // match the finite-difference Hessian (FD of the analytic UHF gradient).
        let mol = Molecule::from_xyz_str(
            "4\nmethyl\nC 0.0 0.0 0.05\nH 1.09 0.0 0.0\nH -0.545 0.944 0.0\nH -0.545 -0.944 0.0\n",
            0.0,
        )
        .unwrap();
        let params = Pm6Parameters::standard().unwrap();
        let opts = Pm6Options {
            multiplicity: 2,
            ..Pm6Options::default()
        };
        let ha = analytic_hessian(&mol, &params, &opts, 1.0e-3).unwrap();
        let hn = numerical_hessian(&mol, &params, &opts, 1.0e-3).unwrap();
        let ndof = ha.rows;
        let mut max_delta = 0.0_f64;
        for i in 0..ndof {
            for j in 0..ndof {
                max_delta = max_delta.max((ha[(i, j)] - hn[(i, j)]).abs());
            }
        }
        eprintln!("UHF analytic-vs-numerical Hessian max delta = {max_delta:.2e}");
        assert!(max_delta < 2.0e-3, "UHF Hessian mismatch {max_delta:.3e}");
    }

    #[test]
    fn water_vibrations() {
        // Optimize water, then compute PM6 harmonic frequencies. The oracle
        // values below are MOPAC v23.2.5 `PM6 FORCE LET` at the pm6-rs
        // optimized geometry: one bend and two stretches, plus six near-rigid
        // translations/rotations.
        let mol = Molecule::from_xyz_str(
            "3\nwater\nO 0.0 0.0 0.0\nH 0.96 0.0 0.0\nH -0.24 0.93 0.0\n",
            0.0,
        )
        .unwrap();
        let params = Pm6Parameters::standard().unwrap();
        let opts = Pm6Options::default();
        let relaxed = optimize(&mol, &params, &opts, &OptOptions::default()).unwrap();
        let vib = vibrational_analysis(&relaxed.molecule, &params, &opts, 1.0e-3).unwrap();
        let freqs = &vib.frequencies_cm;
        eprintln!(
            "H2O frequencies (cm^-1): {:?}",
            freqs.iter().map(|f| f.round()).collect::<Vec<_>>()
        );
        // The three highest are the real vibrational modes.
        let n = freqs.len();
        let high = &freqs[n - 3..];
        let oracle = [1334.51, 2526.39, 2613.30];
        for (got, reference) in high.iter().zip(oracle) {
            assert!(
                (got - reference).abs() < 1.0,
                "PM6/MOPAC frequency mismatch: got {got}, expected {reference}"
            );
        }
        // The six lowest (trans/rot) should be small in magnitude.
        let six_low_max = freqs[..6].iter().map(|f| f.abs()).fold(0.0_f64, f64::max);
        assert!(
            six_low_max < 300.0,
            "trans/rot not near zero: {six_low_max}"
        );
    }

    // ---- The orbital Hessian against finite differences of the energy --------------------
    //
    // `cphf_apply_a` and `ucphf_apply_a` are the operator the coupled-perturbed solver inverts
    // and the stability analysis diagonalises. Everything downstream — response properties,
    // Hessians, the stability verdict — inherits any sign or factor error in them, and an error
    // of that kind does not announce itself: the CPHF still converges, to the wrong answer.
    //
    // So they are checked against the thing they are supposed to be the second derivative of.
    // Rotating the converged orbitals as `C → C exp(tκ)` with `κ_vo = U`, `κ_ov = −Uᵀ`, and
    // differentiating the energy twice by central differences gives
    //
    //   RHF:  d²E/dt² = 4 ⟨U, A[U]⟩        UHF:  d²E/dt² = 2 ⟨U, A[U]⟩
    //
    // The two factors differ because the closed-shell density carries the occupation 2 while
    // each unrestricted spin density carries 1. Both are derived, not fitted — a test that
    // solved for its own constant would confirm nothing.

    /// `C · exp(tκ)`, by Taylor series.
    ///
    /// `tκ` is tiny here (‖κ‖ = 1, `t` ≈ 1e-3), so twelve terms are exact to well past double
    /// precision and there is no need for scaling and squaring.
    fn rotate_orbitals(c: &Matrix, kappa: &Matrix, t: f64) -> Matrix {
        let n = kappa.rows;
        let mut expk = Matrix::zeros(n, n);
        let mut term = Matrix::zeros(n, n);
        for i in 0..n {
            expk[(i, i)] = 1.0;
            term[(i, i)] = 1.0;
        }
        let mut scaled = kappa.clone();
        for v in scaled.as_mut_slice() {
            *v *= t;
        }
        for k in 1..=12 {
            term = term.matmul_seq(&scaled);
            for v in term.as_mut_slice() {
                *v /= k as f64;
            }
            for (dst, src) in expk.as_mut_slice().iter_mut().zip(term.as_slice()) {
                *dst += *src;
            }
        }
        c.matmul_seq(&expk)
    }

    /// The antisymmetric generator with `U` in its virtual–occupied block.
    fn generator(u: &Matrix, n_occ: usize, nmo: usize) -> Matrix {
        let mut kappa = Matrix::zeros(nmo, nmo);
        for a in 0..u.rows {
            for i in 0..u.cols {
                kappa[(n_occ + a, i)] = u[(a, i)];
                kappa[(i, n_occ + a)] = -u[(a, i)];
            }
        }
        kappa
    }

    /// A deterministic unit-norm rotation, with masked amplitudes left at zero.
    fn probe_rotation(nvir: usize, n_occ: usize, mask: &[bool], seed: f64) -> Matrix {
        let mut u = Matrix::zeros(nvir, n_occ);
        let mut norm = 0.0;
        for (idx, v) in u.as_mut_slice().iter_mut().enumerate() {
            if mask[idx] {
                *v = ((idx as f64 + 1.0) * seed).sin();
                norm += *v * *v;
            }
        }
        let norm = norm.sqrt();
        for v in u.as_mut_slice() {
            *v /= norm;
        }
        u
    }

    /// `d²E/dt²` at `t = 0`, with the leading truncation term removed.
    ///
    /// A central second difference carries an `O(h²)` error from the fourth derivative. On a
    /// curvature of ~30 eV that is a part in `10⁶` at `h = 1e-3` — the same size as the
    /// agreement being asserted, so the test would be measuring its own step size rather than
    /// the operator. Richardson extrapolation over `h` and `h/2` cancels that term and leaves
    /// roundoff, which is orders of magnitude smaller here.
    fn second_derivative(energy: impl Fn(f64) -> f64, h: f64) -> f64 {
        let d = |s: f64| (energy(s) - 2.0 * energy(0.0) + energy(-s)) / (s * s);
        (4.0 * d(h / 2.0) - d(h)) / 3.0
    }

    fn density_from_occupied(c: &Matrix, n_occ: usize, weight: f64) -> Matrix {
        let co = submatrix_cols(c, 0, n_occ);
        let mut p = co.matmul_transpose_seq(&co);
        for v in p.as_mut_slice() {
            *v *= weight;
        }
        p
    }

    #[test]
    fn the_closed_shell_orbital_hessian_is_the_second_derivative_of_the_energy() {
        let params = Pm6Parameters::standard().unwrap();
        let options = Pm6Options {
            e_tol: 1.0e-12,
            p_tol: 1.0e-11,
            max_scf: 400,
            ..Pm6Options::default()
        };
        for xyz in [
            "3\nwater\nO 0.0 0.0 0.0\nH 0.9584 0.0 0.0\nH -0.24 0.9278 0.0\n",
            // A d-shell case, so the spd two-electron path is covered too.
            "3\nH2S\nS 0.0 0.0 0.0\nH 1.336 0.0 0.0\nH -0.32 1.297 0.0\n",
        ] {
            let mol = Molecule::from_xyz_str(xyz, 0.0).unwrap();
            let scf = crate::scf::run_pm6(&mol, &params, &options).unwrap();
            assert!(scf.converged && scf.beta.is_none());
            let basis = crate::basis::Basis::build(&mol, &params).unwrap();
            let core =
                crate::hamiltonian::build_core_with_field(&mol, &basis, &params, None).unwrap();

            let (nao, n_occ) = (basis.nao, scf.n_occ);
            let nvir = nao - n_occ;
            let cv = submatrix_cols(&scf.mo_coeff, n_occ, nvir);
            let co = submatrix_cols(&scf.mo_coeff, 0, n_occ);
            let denom = ov_denominators(&scf.mo_energies, n_occ, nvir);
            let mask: Vec<bool> = denom
                .as_slice()
                .iter()
                .map(|d| d.abs() >= 1.0e-10)
                .collect();

            let u = probe_rotation(nvir, n_occ, &mask, 7.31);
            let au = cphf_apply_a(
                &u, &denom, &mask, &cv, &co, &mol, &params, &basis, &core, None, false,
            )
            .unwrap();
            let analytic = 4.0 * dot_slices(u.as_slice(), au.as_slice());

            let kappa = generator(&u, n_occ, nao);
            let energy = |t: f64| -> f64 {
                let c = rotate_orbitals(&scf.mo_coeff, &kappa, t);
                let p = density_from_occupied(&c, n_occ, 2.0);
                let f = crate::fock::build_fock(&mol, &basis, &params, &core, &p).unwrap();
                0.5 * (p.frobenius_dot(&core.h_core) + p.frobenius_dot(&f))
            };
            let numeric = second_derivative(energy, 1.0e-3);

            let scale = analytic.abs().max(1.0);
            assert!(
                (analytic - numeric).abs() / scale < 1.0e-6,
                "closed-shell orbital Hessian disagrees with the energy it differentiates: \
                 analytic 4<U,A[U]> = {analytic:.9}, finite difference = {numeric:.9}"
            );
        }
    }

    /// The triplet operator against finite differences of the energy under the **opposed**
    /// rotation `κ_α = +tκ`, `κ_β = −tκ`.
    ///
    /// The rotation is what makes it the triplet channel, so the test has to apply that rotation
    /// rather than the singlet one — the same operator under a same-sign rotation would be a
    /// different quantity, and would agree with nothing.
    ///
    /// `d²E/dt² = 4 ⟨U, ³A[U]⟩`, derived the same way as the other two.
    #[test]
    fn the_triplet_orbital_hessian_is_the_second_derivative_of_the_energy() {
        let params = Pm6Parameters::standard().unwrap();
        let options = Pm6Options {
            e_tol: 1.0e-12,
            p_tol: 1.0e-11,
            max_scf: 400,
            ..Pm6Options::default()
        };
        for xyz in [
            "3\nwater\nO 0.0 0.0 0.0\nH 0.9584 0.0 0.0\nH -0.24 0.9278 0.0\n",
            // A stretched bond, where the triplet channel is the one that goes negative.
            "2\nH2 stretched\nH 0.0 0.0 0.0\nH 0.0 0.0 2.4\n",
        ] {
            let mol = Molecule::from_xyz_str(xyz, 0.0).unwrap();
            let scf = crate::scf::run_pm6(&mol, &params, &options).unwrap();
            assert!(scf.converged && scf.beta.is_none());
            let basis = crate::basis::Basis::build(&mol, &params).unwrap();
            let core =
                crate::hamiltonian::build_core_with_field(&mol, &basis, &params, None).unwrap();

            let (nao, n_occ) = (basis.nao, scf.n_occ);
            let nvir = nao - n_occ;
            let cv = submatrix_cols(&scf.mo_coeff, n_occ, nvir);
            let co = submatrix_cols(&scf.mo_coeff, 0, n_occ);
            let denom = ov_denominators(&scf.mo_energies, n_occ, nvir);
            let mask: Vec<bool> = denom
                .as_slice()
                .iter()
                .map(|d| d.abs() >= 1.0e-10)
                .collect();

            let u = probe_rotation(nvir, n_occ, &mask, 5.77);
            let au =
                triplet_apply_a(&u, &denom, &mask, &cv, &co, &mol, &params, &basis, &core).unwrap();
            let analytic = 4.0 * dot_slices(u.as_slice(), au.as_slice());

            let kappa = generator(&u, n_occ, nao);
            let energy = |t: f64| -> f64 {
                let ca = rotate_orbitals(&scf.mo_coeff, &kappa, t);
                let cb = rotate_orbitals(&scf.mo_coeff, &kappa, -t);
                let pa = density_from_occupied(&ca, n_occ, 1.0);
                let pb = density_from_occupied(&cb, n_occ, 1.0);
                let mut pt = pa.clone();
                for (dst, src) in pt.as_mut_slice().iter_mut().zip(pb.as_slice()) {
                    *dst += *src;
                }
                let fa =
                    crate::fock::build_fock_spin(&mol, &basis, &params, &core, &pt, &pa).unwrap();
                let fb =
                    crate::fock::build_fock_spin(&mol, &basis, &params, &core, &pt, &pb).unwrap();
                0.5 * (pt.frobenius_dot(&core.h_core)
                    + pa.frobenius_dot(&fa)
                    + pb.frobenius_dot(&fb))
            };
            let numeric = second_derivative(energy, 1.0e-3);

            let scale = analytic.abs().max(1.0);
            assert!(
                (analytic - numeric).abs() / scale < 1.0e-6,
                "triplet orbital Hessian disagrees with the energy it differentiates: \
                 analytic 4<U,³A[U]> = {analytic:.9}, finite difference = {numeric:.9}"
            );
        }
    }

    #[test]
    fn the_unrestricted_orbital_hessian_is_the_second_derivative_of_the_energy() {
        let params = Pm6Parameters::standard().unwrap();
        for (xyz, charge, mult) in [
            (
                "4\nmethyl radical\nC 0.0 0.0 0.0\nH 0.0 1.078 0.0\n\
                 H 0.9336 -0.539 0.0\nH -0.9336 -0.539 0.0\n",
                0.0,
                2,
            ),
            // A triplet, so the two channels differ by more than one electron.
            ("1\noxygen atom\nO 0.0 0.0 0.0\n", 0.0, 3),
        ] {
            let mol = Molecule::from_xyz_str(xyz, charge)
                .unwrap()
                .with_multiplicity(mult);
            let options = Pm6Options {
                charge,
                multiplicity: mult,
                e_tol: 1.0e-12,
                p_tol: 1.0e-11,
                max_scf: 400,
                ..Pm6Options::default()
            };
            let scf = crate::scf::run_pm6(&mol, &params, &options).unwrap();
            assert!(scf.converged);
            let beta = scf
                .beta
                .as_ref()
                .expect("an open shell must be unrestricted");
            let basis = crate::basis::Basis::build(&mol, &params).unwrap();
            let core =
                crate::hamiltonian::build_core_with_field(&mol, &basis, &params, None).unwrap();

            let nao = basis.nao;
            let (n_a, n_b) = (scf.n_occ, beta.n_occ);
            let (nva, nvb) = (nao - n_a, nao - n_b);
            let cva = submatrix_cols(&scf.mo_coeff, n_a, nva);
            let coa = submatrix_cols(&scf.mo_coeff, 0, n_a);
            let cvb = submatrix_cols(&beta.mo_coeff, n_b, nvb);
            let cob = submatrix_cols(&beta.mo_coeff, 0, n_b);
            let denom_a = ov_denominators(&scf.mo_energies, n_a, nva);
            let denom_b = ov_denominators(&beta.mo_energies, n_b, nvb);
            let mask_a: Vec<bool> = denom_a
                .as_slice()
                .iter()
                .map(|d| d.abs() >= 1.0e-10)
                .collect();
            let mask_b: Vec<bool> = denom_b
                .as_slice()
                .iter()
                .map(|d| d.abs() >= 1.0e-10)
                .collect();

            // Both channels are rotated at once: an α-only probe would never exercise the
            // Coulomb coupling between them, which is the part unique to the unrestricted
            // operator.
            let ua = probe_rotation(nva, n_a, &mask_a, 7.31);
            let ub = probe_rotation(nvb, n_b, &mask_b, 3.17);
            let (aa, ab) = ucphf_apply_a(
                &ua, &ub, &denom_a, &denom_b, &mask_a, &mask_b, &cva, &coa, &cvb, &cob, &mol,
                &params, &basis, &core,
            )
            .unwrap();
            let analytic = 2.0
                * (dot_slices(ua.as_slice(), aa.as_slice())
                    + dot_slices(ub.as_slice(), ab.as_slice()));

            let ka = generator(&ua, n_a, nao);
            let kb = generator(&ub, n_b, nao);
            let energy = |t: f64| -> f64 {
                let ca = rotate_orbitals(&scf.mo_coeff, &ka, t);
                let cb = rotate_orbitals(&beta.mo_coeff, &kb, t);
                let pa = density_from_occupied(&ca, n_a, 1.0);
                let pb = density_from_occupied(&cb, n_b, 1.0);
                let mut pt = pa.clone();
                for (dst, src) in pt.as_mut_slice().iter_mut().zip(pb.as_slice()) {
                    *dst += *src;
                }
                let fa =
                    crate::fock::build_fock_spin(&mol, &basis, &params, &core, &pt, &pa).unwrap();
                let fb =
                    crate::fock::build_fock_spin(&mol, &basis, &params, &core, &pt, &pb).unwrap();
                0.5 * (pt.frobenius_dot(&core.h_core)
                    + pa.frobenius_dot(&fa)
                    + pb.frobenius_dot(&fb))
            };
            let numeric = second_derivative(energy, 1.0e-3);

            let scale = analytic.abs().max(1.0);
            assert!(
                (analytic - numeric).abs() / scale < 1.0e-6,
                "unrestricted orbital Hessian disagrees with the energy it differentiates \
                 ({} electrons, multiplicity {mult}): analytic 2<U,A[U]> = {analytic:.9}, \
                 finite difference = {numeric:.9}",
                n_a + n_b
            );
        }
    }
}
