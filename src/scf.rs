// SPDX-License-Identifier: GPL-3.0-or-later

//! NDDO SCF driver — restricted (RHF) closed shell and unrestricted (UHF) open shell.
//!
//! Because NDDO assumes an orthonormal AO basis, the working equations are the plain
//! eigenproblem `F C = C ε` (no `S`); overlap enters only the resonance term of `H_core`.
//! The initial density is a **superposition of atomic densities** (`sad_density`) — the
//! exact free-atom density in a minimal valence basis, far better than the bare-core guess —
//! and charge convergence is accelerated with the A-DIIS→CDIIS hybrid on the `[F,P]` commutator.

use crate::basis::Basis;
use crate::constants::{AU_DIPOLE_TO_DEBYE, EV_TO_KCAL};
use crate::error::{Pm6Error, Result};
use crate::fock::add_two_electron;
use crate::hamiltonian::{build_core_with_field, CoreHamiltonian};
use crate::linalg::Matrix;
use crate::math::Vec3;
use crate::params::Pm6Parameters;
use crate::repulsion::core_core_energy;
use crate::scf_engine::{self, Controls, Problem};
use crate::scramble::Scrambler;
use crate::system::Molecule;

/// How far the worst of two convergence criteria is from its own tolerance, as a ratio.
///
/// An SCF that tests both an energy change and a density change has no single raw "error" —
/// the two are in different units and have different tolerances. Dividing each by the
/// tolerance it is tested against makes them comparable and makes the answer mean something
/// on its own: below 1 is converged, and `4.2e3` says the loop is still three orders out.
///
/// A zero or non-finite tolerance is treated as "not a criterion" rather than dividing by it,
/// so a caller who disables one does not get an infinity for the other.
///
/// If **every** tolerance is disabled there is no criterion left, and the honest answer is
/// that convergence cannot be established — so this returns infinity rather than zero. The
/// four periodic and divide-and-conquer loops test `ratio < 1.0` and pass `p_tol` as a literal
/// `0.0` because they have no density criterion; with `e_tol = 0.0` as well, the old zero made
/// `ratio < 1.0` true on the first iteration and every one of them reported a converged SCF
/// after a single pass. The molecular loop was immune only because it also tests
/// `de < e_tol` directly.
#[inline]
pub(crate) fn tolerance_ratio(de: f64, e_tol: f64, dp: f64, p_tol: f64) -> f64 {
    let active = |tol: f64| tol.is_finite() && tol > 0.0;
    if !active(e_tol) && !active(p_tol) {
        return f64::INFINITY;
    }
    let one = |value: f64, tol: f64| -> f64 {
        if active(tol) {
            value / tol
        } else {
            0.0
        }
    };
    one(de, e_tol).max(one(dp, p_tol))
}

/// Choice of SCF reference (restricted vs unrestricted), independent of the
/// spin multiplicity. `Auto` picks RHF for a closed shell and UHF for an open
/// shell; `Rhf`/`Uhf` force the reference even for a singlet (a UHF singlet can
/// break spin symmetry, e.g. stretched bonds or diradicals).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum Reference {
    #[default]
    Auto,
    Rhf,
    Uhf,
}

/// SCF charge-convergence accelerator.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ScfAccelerator {
    /// No extrapolation (plain iteration).
    None,
    /// Pulay CDIIS on the `[F,P]` commutator throughout.
    Cdiis,
    /// **A-DIIS** (Hu & Yang, *J. Chem. Phys.* **132**, 054109 (2010)) while far from
    /// convergence, switching to CDIIS once the commutator error drops below a threshold —
    /// the robust hybrid recommended for hard cases (radicals, small gaps, poor guesses).
    AdiisCdiis,
}

#[derive(Clone, Debug)]
pub struct Pm6Options {
    pub charge: f64,
    pub multiplicity: usize,
    pub max_scf: usize,
    pub e_tol: f64,
    pub p_tol: f64,
    /// Legacy flag: `false` forces [`ScfAccelerator::None`] regardless of `accelerator`.
    pub use_diis: bool,
    pub accelerator: ScfAccelerator,
    /// Commutator-error norm below which the ADIIS→CDIIS hybrid switches to CDIIS.
    pub adiis_switch: f64,
    /// Restricted/unrestricted reference. `Auto` (default) uses RHF for closed
    /// shells and UHF for open shells; `Uhf` forces the unrestricted path even
    /// for a singlet.
    pub reference: Reference,
    /// PM6 method variant: which post-SCF corrections (D3/H4/X) to add.
    pub variant: crate::corrections::Variant,
    /// Not a setting; see [`crate::corrections::CorrectionOptions::heat_terms`].
    #[doc(hidden)]
    pub heat_terms: bool,
    /// Add MOPAC's molecular-mechanics correction to the rotation about `CO–NH` bonds
    /// ([`crate::corrections::amide`]). `false`, the default, is MOPAC with the keyword `NOMM`;
    /// `true` is MOPAC without it.
    pub mm_correction: bool,
    /// How the H4 covalent selection gate is applied.
    ///
    /// [`H4Smoothing::Mopac`](crate::corrections::h4::H4Smoothing::Mopac) (the default) is
    /// bit-exact with MOPAC but leaves a
    /// genuine jump discontinuity in the surface at `rDH = 1.15 Å` — measured at
    /// 2.3–3.7 kcal/mol on ordinary systems, and present in MOPAC itself. The
    /// gradient and Hessian do not exist there. Switch to
    /// [`H4Smoothing::C2`](crate::corrections::h4::H4Smoothing::C2) for optimization, MD,
    /// Hessians or phonons; the
    /// deviation is confined to a narrow window below the gate.
    pub h4_smoothing: crate::corrections::h4::H4Smoothing,
    /// Real-space cutoffs for the classical correction sums. The defaults are
    /// the DFT-D3 reference values (truncation error below 1 µeV).
    pub correction_cutoffs: crate::corrections::CorrectionCutoffs,
    /// Periodic cell, or `None` for a molecule.
    ///
    /// Consumed here by the classical D3/H4/X corrections, which become lattice
    /// sums when it is set. Setting it does **not** by itself make this SCF
    /// periodic: the periodic Hamiltonian has its own entry points
    /// ([`crate::pbc::run_pm6_periodic`], [`crate::pbc::run_pm6_kpoints`]), and
    /// the Python/ASE layers route to them on the same field.
    pub cell: Option<crate::pbc::Cell>,
    /// Uniform external electric field in **V/Bohr**, or `None` for no field.
    ///
    /// `None` takes exactly the field-free path, byte for byte — which is what
    /// keeps molecular results bit-identical to 0.1.2.
    ///
    /// Molecular only. The convention is `E = −µ·F` with `µ` the NDDO dipole of
    /// [`crate::dipole`]; note that MOPAC's `FIELD=` keyword is the **negative**
    /// of this vector. Public APIs take V/Å and convert here.
    ///
    /// For a **charged** molecule the energy is origin-dependent — that is
    /// physics, not a defect — and the origin is the coordinate origin, as in
    /// MOPAC.
    pub electric_field: Option<crate::math::Vec3>,
    /// Level shift (eV) applied to the virtual space during diagonalization
    /// (Saunders–Hillier). It changes the SCF path/basin without changing the
    /// converged fixed point, preventing the variational collapse to
    /// unphysical charge-transfer states seen for open-shell transition metals.
    pub level_shift_ev: f64,
    /// Density damping factor `λ ∈ [0,1)`: the density fed to the next Fock is
    /// `(1−λ)·P_new + λ·P_old`. Slows early-iteration charge sloshing, which —
    /// together with the level shift — keeps the SCF in the physical basin.
    pub damping: f64,
    /// Look for the ground state (default `true`).
    ///
    /// An SCF iteration ends at a stationary point, which can be a saddle or an excited state far
    /// above the ground state, above all at symmetric geometries and for open shells. With this on,
    /// a state found unstable is followed downhill, and open shells and molecules with a small gap
    /// are also started from other densities (see `scf_engine`). That takes from a few to some
    /// hundred times as long as one SCF run. Off, the first stationary point is the answer, whatever it is,
    /// and [`Pm6Result::stable`] is `None`.
    pub check_stability: bool,
    /// Optional CPHF/Hessian interaction cutoff radius `r_off` (Bohr). When set,
    /// the coupled-perturbed response damps atom-pair contributions smoothly to
    /// zero between `r_off − 2` and `r_off` (a C² quintic switch), so distant
    /// pairs — whose response is negligible — are skipped. `None` (the default)
    /// computes the exact response and is **bit-identical** to the uncut result.
    pub hessian_cutoff: Option<f64>,
    /// Soft memory budget (MiB) for Hessian workspaces. It bounds concurrent
    /// finite-difference jobs and CPHF response batches, and rejects an analytic
    /// Hessian before allocation if its resident occupied-virtual blocks alone
    /// exceed the limit. Set to `0` to disable the guard.
    pub hessian_memory_mb: usize,
    /// Iteration cap for a coupled-perturbed (CPHF/UCPHF) response solve, molecular and
    /// periodic alike. Exceeding it is
    /// [`Pm6Error::CphfNotConverged`] rather than a silently wrong Hessian.
    ///
    /// Hard-coded at 200 in two separate places until 0.2.6, where a stiff reference — a small
    /// gap, a stretched bond, a transition-state search — could run out of iterations with no
    /// way to ask for more short of editing the source.
    pub cphf_max_iterations: usize,
    /// Convergence threshold on the CPHF residual, or `None` for each solver's own default.
    ///
    /// `None` rather than a number because the two solvers measure different residuals: the
    /// molecular one tests `‖r‖ ≤ tol · max(‖b‖, 1)` on the occupied–virtual amplitudes and
    /// defaults to `1e-9`, the k-point one tests `‖r‖ < tol · ‖g‖` over all `k` and defaults to
    /// `1e-10`. One number would mean two things; `None` keeps each at the value its own
    /// convergence history was measured with, and `Some` overrides both.
    pub cphf_tolerance: Option<f64>,
}

impl Default for Pm6Options {
    fn default() -> Self {
        Self {
            charge: 0.0,
            multiplicity: 1,
            max_scf: 200,
            e_tol: 1.0e-8,
            p_tol: 1.0e-7,
            use_diis: true,
            accelerator: ScfAccelerator::AdiisCdiis,
            adiis_switch: 0.1,
            reference: Reference::Auto,
            variant: crate::corrections::Variant::Pm6,
            heat_terms: true,
            mm_correction: false,
            h4_smoothing: crate::corrections::h4::H4Smoothing::Mopac,
            correction_cutoffs: crate::corrections::CorrectionCutoffs::default(),
            cell: None,
            electric_field: None,
            level_shift_ev: 0.0,
            damping: 0.0,
            check_stability: true,
            hessian_cutoff: None,
            hessian_memory_mb: 1024,
            cphf_max_iterations: DEFAULT_CPHF_MAX_ITERATIONS,
            cphf_tolerance: None,
        }
    }
}

/// Default iteration cap for every coupled-perturbed solve in the crate.
///
/// One constant rather than the two identical literals it replaced, so the molecular and
/// periodic caps cannot drift apart silently.
pub const DEFAULT_CPHF_MAX_ITERATIONS: usize = 200;

impl Pm6Options {
    /// The correction settings implied by these options.
    pub fn correction_options(&self) -> crate::corrections::CorrectionOptions {
        crate::corrections::CorrectionOptions {
            variant: self.variant,
            heat_terms: self.heat_terms,
            mm_correction: self.mm_correction,
            h4_smoothing: self.h4_smoothing,
            cutoffs: self.correction_cutoffs,
            cell: self.cell,
        }
    }
}

#[derive(Clone, Debug)]
pub struct Pm6Result {
    pub density: Matrix,
    /// Spin density `P_α − P_β` (open-shell UHF only; `None` for RHF).
    pub spin_density: Option<Matrix>,
    /// Alpha-spin (or, closed shell, the only) orbital energies in eV.
    pub mo_energies: Vec<f64>,
    /// Alpha-spin (or, closed shell, the only) MO coefficients, columns are orbitals.
    pub mo_coeff: Matrix,
    /// Number of occupied alpha (closed shell: doubly occupied) orbitals.
    pub n_occ: usize,
    /// Beta-spin orbitals; `None` for a closed shell, where they equal the alpha set.
    pub beta: Option<SpinOrbitals>,
    pub electronic_ev: f64,
    pub core_ev: f64,
    pub total_ev: f64,
    pub heat_of_formation_kcal: f64,
    pub charges: Vec<f64>,
    /// About the centre of mass, which matters for an ion alone.
    pub dipole_debye: Vec3,
    pub dipole_magnitude: f64,
    /// Highest occupied orbital energy over **both** spin channels (eV).
    ///
    /// For an open shell this is `max(HOMO_alpha, HOMO_beta)`. A singly-occupied orbital (SOMO)
    /// is the alpha HOMO, so it appears here; the per-spin fields below say which channel won.
    pub homo_ev: Option<f64>,
    /// Lowest unoccupied orbital energy over both spin channels: `min(LUMO_alpha, LUMO_beta)`.
    pub lumo_ev: Option<f64>,
    /// Alpha-channel frontier orbitals. Equal to [`Self::homo_ev`]/[`Self::lumo_ev`] for a
    /// closed shell.
    pub homo_alpha_ev: Option<f64>,
    pub lumo_alpha_ev: Option<f64>,
    /// Beta-channel frontier orbitals. `None` for a closed shell, where they equal the alpha
    /// pair rather than being absent — reported as `None` so "closed shell" is distinguishable
    /// from "open shell whose beta channel happens to match".
    pub homo_beta_ev: Option<f64>,
    pub lumo_beta_ev: Option<f64>,
    pub iterations: usize,
    pub converged: bool,
    /// True when the UHF (open-shell) path was used.
    pub unrestricted: bool,
    /// Whether the state is a minimum of the energy within its reference: `Some(false)` if the
    /// energy still falls along some rotation of the orbitals, `None` if that was not checked
    /// ([`Pm6Options::check_stability`] off). A minimum need not be the lowest one.
    pub stable: Option<bool>,
    /// `⟨S²⟩` for the unrestricted determinant; `None` for a closed shell, where it is exactly
    /// zero by construction.
    ///
    /// A UHF determinant is not an eigenfunction of `S²`. How far it is from one — the *spin
    /// contamination*, `⟨S²⟩ − S_z(S_z+1)` — is the standard measure of how much the answer
    /// should be trusted as describing the spin state that was asked for. A doublet should give
    /// `0.75`; `1.2` means the "doublet" is substantially quartet.
    ///
    /// It matters most exactly where a broken-symmetry solution has been taken deliberately (see
    /// [`crate::stability::run_pm6_stable`] with `external`), because there the contamination is
    /// the *point* rather than an accident, and reporting it is what keeps that visible.
    pub spin_squared: Option<f64>,
    /// The exact `S_z(S_z+1)` for the requested multiplicity, for comparison against
    /// [`Self::spin_squared`]. `None` for a closed shell.
    pub spin_squared_exact: Option<f64>,
}

pub struct Pm6Calculator {
    pub params: Pm6Parameters,
    pub options: Pm6Options,
}

impl Pm6Calculator {
    pub fn new(params: Pm6Parameters) -> Self {
        Self {
            params,
            options: Pm6Options::default(),
        }
    }
    pub fn with_options(params: Pm6Parameters, options: Pm6Options) -> Self {
        Self { params, options }
    }
    pub fn calculate(&self, molecule: &Molecule) -> Result<Pm6Result> {
        run_pm6(molecule, &self.params, &self.options)
    }
}

/// One spin channel's converged orbitals.
#[derive(Clone, Debug)]
pub struct SpinOrbitals {
    pub mo_energies: Vec<f64>,
    pub mo_coeff: Matrix,
    pub n_occ: usize,
}

struct ScfState {
    density: Matrix,
    spin_density: Option<Matrix>,
    mo_energies: Vec<f64>,
    mo_coeff: Matrix,
    n_occ: usize,
    /// Beta-spin orbitals, `None` for a closed shell.
    beta: Option<SpinOrbitals>,
    electronic_ev: f64,
    converged: bool,
    iterations: usize,
    /// How far the **worst** convergence criterion was from its own tolerance, as a ratio.
    ///
    /// The loop tests two things — the energy change against `e_tol` and the density RMS
    /// change against `p_tol` — so no single raw number says how close it got. A ratio does:
    /// below 1 on every criterion is convergence, and the value is how many times over the
    /// tolerance the worst one still sits.
    ///
    /// This field exists because [`crate::error::Pm6Error::ScfNotConverged`] used to be
    /// constructed with a hardcoded `f64::NAN` in all five places it is raised, so the field
    /// meant to say "by how much" never said anything.
    error: f64,
    unrestricted: bool,
    stable: Option<bool>,
}

/// Enable faer's multi-threaded (rayon) parallelism once per process. faer 0.24
/// defaults to sequential, leaving the O(N³) matmul/eigendecomposition in the
/// SCF single-threaded; on a many-core machine this is the single biggest
/// large-system speedup.
fn enable_faer_parallelism() {
    use std::sync::Once;
    static INIT: Once = Once::new();
    INIT.call_once(|| {
        faer::set_global_parallelism(faer::Par::rayon(0));
    });
}

/// Where the SCF starts from.
///
/// The default is [`ScfGuess::Sad`]. The other two exist so a caller can *re-converge from a
/// density it chose* — which is what following a stability instability requires: rotate the
/// converged orbitals along the downhill direction, and restart from there rather than from a
/// guess that would lead straight back to the saddle.
#[derive(Clone, Debug)]
pub enum ScfGuess {
    /// Superposition of atomic densities.
    Sad,
    /// A total density; the unrestricted loop splits it by the aufbau counts.
    Restricted(Matrix),
    /// Separate α and β densities.
    Unrestricted(Matrix, Matrix),
}

impl ScfGuess {
    /// The densities of a converged state, to follow it to a geometry nearby.
    pub(crate) fn near(state: Option<&Pm6Result>) -> Self {
        match state {
            None => Self::Sad,
            Some(s) => match &s.spin_density {
                None => Self::Restricted(s.density.clone()),
                Some(spin) => {
                    let half = |sign: f64| {
                        let mut m = s.density.clone();
                        for (v, d) in m.as_mut_slice().iter_mut().zip(spin.as_slice()) {
                            *v = 0.5 * (*v + sign * d);
                        }
                        m
                    };
                    Self::Unrestricted(half(1.0), half(-1.0))
                }
            },
        }
    }
}

pub fn run_pm6(
    molecule: &Molecule,
    params: &Pm6Parameters,
    options: &Pm6Options,
) -> Result<Pm6Result> {
    run_pm6_from(molecule, params, options, &ScfGuess::Sad)
}

/// [`run_pm6`] started from a caller-supplied density.
pub fn run_pm6_from(
    molecule: &Molecule,
    params: &Pm6Parameters,
    options: &Pm6Options,
    guess: &ScfGuess,
) -> Result<Pm6Result> {
    enable_faer_parallelism();
    let (charge, multiplicity) = charge_and_multiplicity(molecule, options)?;
    let timing = std::env::var("PM6_TIMING").is_ok();
    let t_all = std::time::Instant::now();
    let basis = Basis::build(molecule, params)?;
    let core = build_core_with_field(molecule, &basis, params, options.electric_field)?;
    if timing {
        eprintln!(
            "[timing] basis+core (integrals): {:.3}s  (nao={})",
            t_all.elapsed().as_secs_f64(),
            basis.nao
        );
    }

    let (n_alpha, n_beta) = count_electrons(molecule, params, basis.nao, charge, multiplicity)?;

    // Restricted vs unrestricted: honour an explicit request, else pick by shell.
    let use_uhf = match options.reference {
        Reference::Auto => n_alpha != n_beta,
        Reference::Uhf => true,
        Reference::Rhf => {
            if n_alpha != n_beta {
                return Err(Pm6Error::InvalidInput(format!(
                    "RHF requested for an open-shell system (n_alpha={n_alpha} != n_beta={n_beta}); use UHF or Auto"
                )));
            }
            false
        }
    };
    let counts = if use_uhf {
        vec![n_alpha, n_beta]
    } else {
        vec![n_alpha]
    };
    let state = solve(molecule, &basis, params, &core, counts, options, guess)?;
    if timing {
        eprintln!(
            "[timing] SCF ({} iters): {:.3}s",
            state.iterations,
            t_all.elapsed().as_secs_f64()
        );
    }

    // The cores' own energy in the field is the other half of `E = −µ·F`, and carries the
    // opposite sign to the electronic term already inside `electronic_ev` via `h_core`.
    let mut core_ev = core_core_energy(molecule, params)?;
    if let Some(f) = options.electric_field {
        core_ev += crate::dipole::field_core_energy(molecule, params, f)?;
    }
    // Post-SCF classical corrections (D3/H4/X) per the method variant.
    let correction_ev =
        crate::corrections::correction_energy_opts(molecule, options.correction_options());
    let total_ev = state.electronic_ev + core_ev + correction_ev;
    if !total_ev.is_finite() {
        return Err(Pm6Error::InvalidInput(format!(
            "the energy of this geometry is {total_ev}"
        )));
    }

    let mut e_isol_sum = 0.0;
    let mut eheat_sum = 0.0;
    for atom in &molecule.atoms {
        let e = params.element(atom.z)?;
        e_isol_sum += e.e_isol;
        eheat_sum += e.eheat_ev;
    }
    let heat_of_formation_kcal = (total_ev - e_isol_sum + eheat_sum) * EV_TO_KCAL;

    if !state.converged {
        return Err(Pm6Error::ScfNotConverged {
            iterations: state.iterations,
            error: state.error,
        });
    }

    // Charges and dipole come from `crate::dipole`, which also defines the external-field
    // perturbation. One definition, so the observable and the operator cannot drift apart.
    let charges = crate::dipole::net_charges(molecule, params, &basis, &state.density)?;
    let dip = crate::dipole::dipole_au(molecule, params, &basis, &state.density, &charges)?;
    let dipole_debye =
        crate::dipole::about_centre_of_mass(molecule, params, dip, &charges)? * AU_DIPOLE_TO_DEBYE;
    let dipole_magnitude = dipole_debye.norm();

    let nao = basis.nao;
    // Frontier orbitals over **both** spin channels. Reporting the alpha HOMO alone is wrong
    // whenever the beta frontier is the higher one, which is exactly what a radical anion does.
    let frontier = |eps: &[f64], occ: usize| {
        (
            (occ >= 1).then(|| eps[occ - 1]),
            (occ < nao).then(|| eps[occ]),
        )
    };
    let (homo_a, lumo_a) = frontier(&state.mo_energies, state.n_occ);
    let (homo_b, lumo_b) = match &state.beta {
        Some(b) => frontier(&b.mo_energies, b.n_occ),
        None => (homo_a, lumo_a),
    };
    let homo_ev = match (homo_a, homo_b) {
        (Some(a), Some(b)) => Some(a.max(b)),
        (a, b) => a.or(b),
    };
    let lumo_ev = match (lumo_a, lumo_b) {
        (Some(a), Some(b)) => Some(a.min(b)),
        (a, b) => a.or(b),
    };

    let is_open = state.beta.is_some();
    let (spin_sq, spin_sq_exact) = match &state.beta {
        Some(b) => {
            let sz = 0.5 * (state.n_occ as f64 - b.n_occ as f64);
            (
                Some(spin_squared(
                    &state.mo_coeff,
                    state.n_occ,
                    &b.mo_coeff,
                    b.n_occ,
                )),
                Some(sz * (sz + 1.0)),
            )
        }
        None => (None, None),
    };
    Ok(Pm6Result {
        density: state.density,
        spin_density: state.spin_density,
        mo_energies: state.mo_energies,
        mo_coeff: state.mo_coeff,
        beta: state.beta,
        n_occ: state.n_occ,
        electronic_ev: state.electronic_ev,
        core_ev,
        total_ev,
        heat_of_formation_kcal,
        charges,
        dipole_debye,
        dipole_magnitude,
        homo_ev,
        lumo_ev,
        homo_alpha_ev: homo_a,
        lumo_alpha_ev: lumo_a,
        homo_beta_ev: if is_open { homo_b } else { None },
        lumo_beta_ev: if is_open { lumo_b } else { None },
        iterations: state.iterations,
        converged: state.converged,
        unrestricted: state.unrestricted,
        stable: state.stable,
        spin_squared: spin_sq,
        spin_squared_exact: spin_sq_exact,
    })
}

/// `⟨S²⟩` for a UHF determinant.
///
/// ```text
/// ⟨S²⟩ = S_z(S_z + 1) + N_β − Σ_{i∈α occ} Σ_{j∈β occ} |⟨φ_i^α | φ_j^β⟩|²
/// ```
///
/// The double sum is the only part that needs the orbitals, and in NDDO it is unusually simple:
/// the working basis is **orthonormal** (that is what zero differential overlap means), so the
/// MO overlap is `C_αᵀ C_β` with no `S` in the middle. The same assumption is why the molden
/// writer has to put `S^{-1/2}` back in when it exports to a basis that is *not* orthonormal.
///
/// For a closed shell the two sets of orbitals are identical and the sum is exactly `N_β`,
/// giving zero — which is why the restricted path reports `None` rather than computing it.
fn spin_squared(alpha: &Matrix, n_alpha: usize, beta: &Matrix, n_beta: usize) -> f64 {
    let sz = 0.5 * (n_alpha as f64 - n_beta as f64);
    let mut overlap_sq = 0.0;
    for i in 0..n_alpha {
        for j in 0..n_beta {
            let mut s = 0.0;
            for mu in 0..alpha.rows {
                s += alpha[(mu, i)] * beta[(mu, j)];
            }
            overlap_sq += s * s;
        }
    }
    sz * (sz + 1.0) + n_beta as f64 - overlap_sq
}

/// **Superposition of Atomic Densities (SAD)** initial guess: a block-diagonal density built
/// from each atom's spherically-averaged neutral valence configuration `s^{min(2,Zv)} p^{…}`.
/// In a minimal valence NDDO basis a free atom's density *is* diagonal (spherical symmetry), so
/// this superposition is the exact isolated-atom density and a far better SCF start than the
/// bare core (zero-density) guess — fewer iterations, more robust for larger systems.
fn sad_density(molecule: &Molecule, basis: &Basis, params: &Pm6Parameters) -> Result<Matrix> {
    let nao = basis.nao;
    let mut p = Matrix::zeros(nao, nao);
    for (ia, atom) in molecule.atoms.iter().enumerate() {
        let elem = params.element(atom.z)?;
        let off = basis.atom_offset[ia];
        let n = basis.atom_norb[ia];
        if n == 0 {
            // A lanthanide sparkle: a core without orbitals.
            continue;
        }
        // MOPAC initial shell occupancies (ios/iop/iod), spherically averaged.
        p[(off, off)] = elem.occ_s;
        if n >= 4 {
            let per_p = elem.occ_p / 3.0;
            for k in 1..4 {
                p[(off + k, off + k)] = per_p;
            }
        }
        if n >= 9 {
            let per_d = elem.occ_d / 5.0;
            for k in 4..9 {
                p[(off + k, off + k)] = per_d;
            }
        }
    }
    Ok(p)
}

/// The α and β electrons of a system with this charge and multiplicity, which have to exist and to fit
/// into `nao` orbitals.
pub(crate) fn count_electrons(
    molecule: &Molecule,
    params: &Pm6Parameters,
    nao: usize,
    charge: f64,
    multiplicity: usize,
) -> Result<(usize, usize)> {
    let mut n_elec = -charge;
    for atom in &molecule.atoms {
        n_elec += params.element(atom.z)?.core_charge;
    }
    let rounded = n_elec.round();
    // Written so that a charge that is not a number fails too.
    let whole = (n_elec - rounded).abs() <= 1.0e-6 && rounded >= 0.0;
    if !whole {
        return Err(Pm6Error::InvalidInput(format!(
            "invalid electron count {n_elec} (total charge {charge})"
        )));
    }
    if rounded > 2.0 * nao as f64 {
        return Err(Pm6Error::InvalidInput(format!(
            "{rounded} electrons do not fit into {nao} orbitals (total charge {charge})"
        )));
    }
    let n = rounded as usize;
    let unpaired = multiplicity.saturating_sub(1);
    if unpaired > n || !(n - unpaired).is_multiple_of(2) {
        return Err(Pm6Error::InvalidInput(format!(
            "electron count {n} is incompatible with multiplicity {multiplicity} (need same parity)"
        )));
    }
    let (n_alpha, n_beta) = ((n + unpaired) / 2, (n - unpaired) / 2);
    if n_alpha > nao {
        return Err(Pm6Error::InvalidInput(format!(
            "multiplicity {multiplicity} puts {n_alpha} alpha electrons into {nao} orbitals"
        )));
    }
    Ok((n_alpha, n_beta))
}

/// The charge and the multiplicity of a calculation: those of the options, or of the molecule where
/// the options leave them at their defaults. Two different settings are an error.
pub(crate) fn charge_and_multiplicity(
    molecule: &Molecule,
    options: &Pm6Options,
) -> Result<(f64, usize)> {
    let charge =
        reconcile_scalar_metadata("charge", molecule.charge, options.charge, 0.0, 1.0e-12)?;
    let multiplicity = reconcile_usize_metadata(
        "multiplicity",
        molecule.multiplicity,
        options.multiplicity,
        1,
    )?;
    if multiplicity < 1 {
        return Err(Pm6Error::InvalidInput(
            "multiplicity must be >= 1".to_string(),
        ));
    }
    check_positions(molecule)?;
    let field = options.electric_field.unwrap_or_else(Vec3::zero);
    if field.to_array().iter().any(|x| !x.is_finite()) {
        return Err(Pm6Error::InvalidInput(
            "a component of the electric field is not a finite number".to_string(),
        ));
    }
    Ok((charge, multiplicity))
}

/// Refuse a coordinate that is no number, and two atoms in one place: without this the SCF fails for
/// no reason that it could name.
fn check_positions(molecule: &Molecule) -> Result<()> {
    let at: Vec<Vec3> = molecule.atoms.iter().map(|a| a.position).collect();
    if let Some(i) = at
        .iter()
        .position(|r| r.to_array().iter().any(|x| !x.is_finite()))
    {
        return Err(Pm6Error::InvalidInput(format!(
            "a coordinate of atom {} is not a finite number",
            i + 1
        )));
    }
    for (i, a) in at.iter().enumerate() {
        if let Some(j) = at[..i]
            .iter()
            .position(|b| (*a - *b).norm() < crate::neighbors::COINCIDENT)
        {
            return Err(Pm6Error::InvalidInput(format!(
                "atoms {} and {} are in the same place",
                j + 1,
                i + 1
            )));
        }
    }
    Ok(())
}

/// An ion in a uniform field is pulled along it for ever: it has no geometry of lowest energy.
pub(crate) fn refuse_field_on_ion(molecule: &Molecule, options: &Pm6Options) -> Result<()> {
    let (charge, _) = charge_and_multiplicity(molecule, options)?;
    let field = options.electric_field.map_or(0.0, |f| f.norm());
    if charge == 0.0 || field == 0.0 {
        return Ok(());
    }
    Err(Pm6Error::InvalidInput(
        "an ion in a uniform electric field has no stationary geometry: the field accelerates it. \
         Optimize without the field, or a neutral system"
            .to_string(),
    ))
}

fn reconcile_scalar_metadata(
    name: &str,
    molecule_value: f64,
    option_value: f64,
    default: f64,
    tolerance: f64,
) -> Result<f64> {
    let molecule_set = (molecule_value - default).abs() > tolerance;
    let option_set = (option_value - default).abs() > tolerance;
    if molecule_set && option_set && (molecule_value - option_value).abs() > tolerance {
        return Err(Pm6Error::InvalidInput(format!(
            "conflicting {name}: molecule={molecule_value}, options={option_value}"
        )));
    }
    Ok(if option_set {
        option_value
    } else {
        molecule_value
    })
}

fn reconcile_usize_metadata(
    name: &str,
    molecule_value: usize,
    option_value: usize,
    default: usize,
) -> Result<usize> {
    let molecule_set = molecule_value != default;
    let option_set = option_value != default;
    if molecule_set && option_set && molecule_value != option_value {
        return Err(Pm6Error::InvalidInput(format!(
            "conflicting {name}: molecule={molecule_value}, options={option_value}"
        )));
    }
    Ok(if option_set {
        option_value
    } else {
        molecule_value
    })
}

/// The ground state for `counts` occupied orbitals per channel (one channel: closed shell), or, from
/// a `guess` that is not [`ScfGuess::Sad`], the minimum next to it.
fn solve(
    molecule: &Molecule,
    basis: &Basis,
    params: &Pm6Parameters,
    core: &CoreHamiltonian,
    counts: Vec<usize>,
    options: &Pm6Options,
    guess: &ScfGuess,
) -> Result<ScfState> {
    let electrons = match counts[..] {
        [n] => 2 * n,
        _ => counts.iter().sum(),
    };
    // The superposition of neutral atoms, scaled to the electrons there are: a cation started with
    // those of the neutral atoms has an energy that A-DIIS never leaves again. It is split by the
    // numbers of the two spins.
    let sad = sad_density(molecule, basis, params)?;
    let present: f64 = (0..basis.nao).map(|i| sad[(i, i)]).sum();
    let split = |p: &Matrix, held: f64| -> Vec<Matrix> {
        let per_orbital = if counts.len() == 1 { 2.0 } else { 1.0 };
        counts
            .iter()
            .map(|&n| scaled(p, per_orbital * n as f64 / held.max(1.0e-12)))
            .collect()
    };
    let atoms = if present > 0.0 {
        split(&sad, present)
    } else {
        // Every atom gave its electrons away and some came back: spread them evenly.
        split(&Matrix::identity(basis.nao), basis.nao as f64)
    };
    let near = match guess {
        ScfGuess::Sad => None,
        ScfGuess::Restricted(p) => Some(split(p, electrons as f64)),
        ScfGuess::Unrestricted(a, b) if counts.len() == 1 => Some(vec![sum(a, b, 1.0)]),
        ScfGuess::Unrestricted(a, b) => Some(vec![a.clone(), b.clone()]),
    };
    let total = |p: &[Matrix]| match p {
        [a, b] => sum(a, b, 1.0),
        _ => p[0].clone(),
    };
    let two_electron = |p: &[Matrix], base: &Matrix| -> Result<Vec<Matrix>> {
        let total = total(p);
        let halved;
        let spins = if p.len() == 1 {
            halved = [scaled(&total, 0.5)];
            &halved[..]
        } else {
            p
        };
        spins
            .iter()
            .map(|spin| {
                let mut f = base.clone();
                add_two_electron(molecule, basis, params, core, &total, spin, &mut f)?;
                Ok(f)
            })
            .collect()
    };
    let nothing = Matrix::zeros(basis.nao, basis.nao);
    let scrambler = Scrambler::new(molecule, basis, params);
    let problem = Problem {
        scrambler: &scrambler,
        nao: basis.nao,
        n_occ: counts.clone(),
        weight: if counts.len() == 1 { 2.0 } else { 1.0 },
        h_core: &core.h_core,
        fock: &|p| two_electron(p, &core.h_core),
        response: &|p| two_electron(p, &nothing),
        energy_offset: &|_| Ok(0.0),
    };
    let controls = Controls {
        max_iter: options.max_scf,
        e_tol: options.e_tol,
        p_tol: options.p_tol,
        accelerator: if options.use_diis {
            options.accelerator
        } else {
            ScfAccelerator::None
        },
        adiis_switch: options.adiis_switch,
        level_shift: options.level_shift_ev,
        damping: options.damping,
        check_stability: options.check_stability,
    };
    let mut s = scf_engine::solve_near(&problem, near, atoms, &controls)?;
    let density = total(&s.densities);
    let spin_density = (counts.len() == 2).then(|| sum(&s.densities[0], &s.densities[1], -1.0));
    let beta = (counts.len() == 2).then(|| SpinOrbitals {
        mo_energies: s.energies.remove(1),
        mo_coeff: s.coeff.remove(1),
        n_occ: counts[1],
    });
    Ok(ScfState {
        density,
        spin_density,
        mo_energies: s.energies.remove(0),
        mo_coeff: s.coeff.remove(0),
        n_occ: counts[0],
        unrestricted: beta.is_some(),
        beta,
        electronic_ev: s.energy,
        converged: s.converged,
        iterations: s.iterations,
        error: s.ratio,
        stable: s.stable,
    })
}

fn scaled(p: &Matrix, factor: f64) -> Matrix {
    let mut out = p.clone();
    out.as_mut_slice().iter_mut().for_each(|v| *v *= factor);
    out
}

/// `a + sign · b`
fn sum(a: &Matrix, b: &Matrix, sign: f64) -> Matrix {
    let mut out = a.clone();
    for (x, y) in out.as_mut_slice().iter_mut().zip(b.as_slice()) {
        *x += sign * y;
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn run(xyz: &str, charge: f64) -> Pm6Result {
        let mol = Molecule::from_xyz_str(xyz, charge).unwrap();
        let params = Pm6Parameters::standard().unwrap();
        run_pm6(&mol, &params, &Pm6Options::default()).unwrap()
    }

    fn run_mult(xyz: &str, charge: f64, mult: usize) -> Pm6Result {
        let mol = Molecule::from_xyz_str(xyz, charge).unwrap();
        let params = Pm6Parameters::standard().unwrap();
        let opts = Pm6Options {
            charge,
            multiplicity: mult,
            ..Pm6Options::default()
        };
        run_pm6(&mol, &params, &opts).unwrap()
    }

    #[test]
    fn molecule_charge_and_multiplicity_are_honored() {
        let xyz = "2\nh2+\nH 0.0 0.0 0.0\nH 0.74 0.0 0.0\n";
        let params = Pm6Parameters::standard().unwrap();
        let molecule_metadata = Molecule::from_xyz_str(xyz, 1.0)
            .unwrap()
            .with_multiplicity(2);
        let from_molecule = run_pm6(&molecule_metadata, &params, &Pm6Options::default()).unwrap();

        let neutral_metadata = Molecule::from_xyz_str(xyz, 0.0).unwrap();
        let explicit = run_pm6(
            &neutral_metadata,
            &params,
            &Pm6Options {
                charge: 1.0,
                multiplicity: 2,
                ..Pm6Options::default()
            },
        )
        .unwrap();
        assert!(from_molecule.unrestricted);
        assert!((from_molecule.total_ev - explicit.total_ev).abs() < 1.0e-12);
        assert!((from_molecule.charges.iter().sum::<f64>() - 1.0).abs() < 1.0e-10);
    }

    #[test]
    fn conflicting_molecule_and_option_metadata_is_rejected() {
        let xyz = "2\nh2\nH 0.0 0.0 0.0\nH 0.74 0.0 0.0\n";
        let molecule = Molecule::from_xyz_str(xyz, 1.0).unwrap();
        let params = Pm6Parameters::standard().unwrap();
        let err = run_pm6(
            &molecule,
            &params,
            &Pm6Options {
                charge: -1.0,
                multiplicity: 1,
                ..Pm6Options::default()
            },
        )
        .unwrap_err();
        assert!(err.to_string().contains("conflicting charge"));
    }

    #[test]
    fn water_heat_of_formation() {
        let xyz =
            "3\nwater\nO 0.0000 0.0000 0.0000\nH 0.9584 0.0000 0.0000\nH -0.2400 0.9278 0.0000\n";
        let r = run(xyz, 0.0);
        eprintln!(
            "H2O: dHf={:.3} kcal/mol  elec={:.4} eV core={:.4} eV  dipole={:.3} D  charges={:?}  iters={}",
            r.heat_of_formation_kcal, r.electronic_ev, r.core_ev, r.dipole_magnitude, r.charges, r.iterations
        );
        assert!(r.converged);
        // MOPAC v23.2.5, PM6 1SCF, same geometry: -54.20138906 kcal/mol
        // and 2.11798548 D.
        assert!((r.heat_of_formation_kcal - (-54.20138906)).abs() < 0.05);
        assert!((r.dipole_magnitude - 2.11798548).abs() < 0.02);
        let qsum: f64 = r.charges.iter().sum();
        assert!(qsum.abs() < 1e-6);
        assert!(r.charges[0] < 0.0 && r.charges[1] > 0.0);
    }

    /// A refused SCF says **how far off** it was, rather than `NaN`.
    ///
    /// `Pm6Error::ScfNotConverged` carries an `error` field whose whole purpose is to answer
    /// "by how much". Through 0.2.3 it was constructed with a hardcoded `f64::NAN` at all five
    /// places the error is raised — molecular, periodic Γ, k-point, and both divide-and-conquer
    /// paths — so the answer was always the same non-answer. Two comments in the Python layer
    /// record that the message was "true and useless" and work around it with a separate
    /// geometry pre-check.
    ///
    /// Capping the iteration count at 1 is a reliable way to fail: no SCF converges from the
    /// atomic-density guess in a single step, and the assertion is only that what comes back is
    /// a finite number bigger than 1 — a real measurement in units of its own tolerance.
    #[test]
    fn a_refused_scf_reports_how_far_it_got() {
        let params = Pm6Parameters::standard().unwrap();
        let mol = Molecule::from_xyz_str(
            "3\nwater\nO 0.0 0.0 0.0\nH 1.02 0.0 0.0\nH -0.28 0.96 0.0\n",
            0.0,
        )
        .unwrap();
        for reference in [Reference::Rhf, Reference::Uhf] {
            let options = Pm6Options {
                max_scf: 1,
                reference,
                multiplicity: 1,
                ..Default::default()
            };
            let err = run_pm6(&mol, &params, &options).unwrap_err();
            let Pm6Error::ScfNotConverged { iterations, error } = err else {
                panic!("expected ScfNotConverged, got {err}");
            };
            eprintln!("  {reference:?}: {iterations} iterations, worst criterion {error:.3e}x");
            assert!(
                error.is_finite(),
                "{reference:?}: the error field came back as {error}, which is what this test \
                 exists to prevent"
            );
            assert!(
                error > 1.0,
                "{reference:?}: reported {error:.3e}x tolerance, but the run was refused as \
                 unconverged — the two statements disagree"
            );
        }
    }

    #[test]
    fn water_no_diis_debug() {
        let xyz =
            "3\nwater\nO 0.0000 0.0000 0.0000\nH 0.9584 0.0000 0.0000\nH -0.2400 0.9278 0.0000\n";
        let mol = Molecule::from_xyz_str(xyz, 0.0).unwrap();
        let params = Pm6Parameters::standard().unwrap();
        let opts = Pm6Options {
            use_diis: false,
            max_scf: 500,
            ..Pm6Options::default()
        };
        let r = run_pm6(&mol, &params, &opts).unwrap();
        eprintln!(
            "H2O(no-diis): dHf={:.3} conv={} iters={}",
            r.heat_of_formation_kcal, r.converged, r.iterations
        );
    }

    #[test]
    fn methane_heat_of_formation() {
        let xyz = "5\nmethane\nC 0.0000 0.0000 0.0000\nH 0.6276 0.6276 0.6276\nH -0.6276 -0.6276 0.6276\nH -0.6276 0.6276 -0.6276\nH 0.6276 -0.6276 -0.6276\n";
        let r = run(xyz, 0.0);
        eprintln!(
            "CH4: dHf={:.3} kcal/mol dipole={:.3} D iters={}",
            r.heat_of_formation_kcal, r.dipole_magnitude, r.iterations
        );
        assert!(r.converged);
    }

    #[test]
    fn accelerators_agree_on_energy() {
        // A-DIIS→CDIIS, plain CDIIS, and no acceleration must reach the same converged
        // energy (same SCF fixed point); the hybrid should not need more iterations.
        let xyz =
            "4\nformaldehyde\nC 0.0 0.0 0.0\nO 0.0 0.0 1.21\nH 0.94 0.0 -0.54\nH -0.94 0.0 -0.54\n";
        let mol = Molecule::from_xyz_str(xyz, 0.0).unwrap();
        let params = Pm6Parameters::standard().unwrap();
        let run = |acc: ScfAccelerator| {
            let opts = Pm6Options {
                accelerator: acc,
                ..Pm6Options::default()
            };
            run_pm6(&mol, &params, &opts).unwrap()
        };
        let hybrid = run(ScfAccelerator::AdiisCdiis);
        let cdiis = run(ScfAccelerator::Cdiis);
        let none = run(ScfAccelerator::None);
        eprintln!(
            "iters: hybrid={} cdiis={} none={}  E(hybrid)={:.6}",
            hybrid.iterations, cdiis.iterations, none.iterations, hybrid.total_ev
        );
        assert!((hybrid.total_ev - cdiis.total_ev).abs() < 1e-6);
        assert!((hybrid.total_ev - none.total_ev).abs() < 1e-6);
        // Both accelerated paths should be far faster than plain iteration.
        assert!(hybrid.iterations < none.iterations);
    }

    #[test]
    fn methyl_radical_uhf() {
        // Planar CH3 radical (doublet): UHF must converge, be open-shell, and carry net spin.
        let xyz = "4\nmethyl\nC 0.0 0.0 0.0\nH 1.079 0.0 0.0\nH -0.5395 0.9344 0.0\nH -0.5395 -0.9344 0.0\n";
        let r = run_mult(xyz, 0.0, 2);
        eprintln!(
            "CH3.: dHf={:.3} kcal/mol unrestricted={} iters={}",
            r.heat_of_formation_kcal, r.unrestricted, r.iterations
        );
        assert!(r.converged);
        assert!(r.unrestricted);
        // Total spin population (∫ P_α − P_β) should be ≈ 1 unpaired electron.
        let spin = r.spin_density.as_ref().unwrap();
        let n_spin: f64 = (0..spin.rows).map(|i| spin[(i, i)]).sum();
        assert!((n_spin - 1.0).abs() < 1e-6, "net spin {n_spin}");
        // MOPAC v23.2.5, PM6 UHF/DOUBLET, same geometry: +28.46986202 kcal/mol.
        assert!((r.heat_of_formation_kcal - 28.46986202).abs() < 0.05);
    }
}
