// SPDX-License-Identifier: GPL-3.0-or-later

//! First-order response properties: dipole derivatives and IR intensities.
//!
//! # Three solves, not `3N`
//!
//! The atomic polar tensor is the mixed second derivative
//!
//! ```text
//! APT[aβ][α] = ∂µ_α/∂R_aβ = −∂²E / ∂F_α ∂R_aβ
//! ```
//!
//! and a mixed derivative can be assembled from *either* perturbation's response. Differentiating
//! the dipole with respect to the nuclei needs `∂P/∂R` — `3N` coupled-perturbed solves, the
//! expensive ones the Hessian already struggles to keep in memory. Differentiating the gradient
//! with respect to the field needs `∂P/∂F` instead: **three** solves, independent of system size.
//! That is the interchange theorem, and it is why this module is cheap.
//!
//! Concretely, with `G^t` the skeleton derivative Fock projected to the occupied–virtual block and
//! `U^t` its coupled-perturbed response (exactly the objects
//! [`crate::hessian::analytic_hessian`] builds):
//!
//! ```text
//! ∂²E/∂F_α ∂R_aβ = −δ_αβ q_a  +  4 Σ_ov G^{R_aβ}_ov U^{F_α}_ov
//! ```
//!
//! so
//!
//! ```text
//! APT[aβ][α] = δ_αβ q_a  −  4 Σ_ov G^{R_aβ}_ov U^{F_α}_ov
//! ```
//!
//! The first term is the static point charge — the APT a rigid-ion model would predict — and the
//! second is the electronic relaxation that makes infrared intensities interesting at all.
//!
//! # The field's derivative Fock is the field operator itself
//!
//! `G^{F_α}` is `∂F/∂F_α` at fixed density, and the field enters the Fock matrix only through the
//! one-electron term, linearly. So the derivative *is* [`crate::dipole::add_field_to_core`]
//! evaluated at a unit field along `α` — the same function the SCF uses, not a re-derivation of
//! it. Getting the dipole operator right once therefore gets it right here too.
//!
//! # Units
//!
//! `APT` is in units of `e` (dimensionless): `µ` in e·Bohr differentiated by a length in Bohr.

use crate::error::{Pm6Error, Result};
use crate::hessian::{
    cphf_ov, ov_denominators, project_ov, skeleton_fock_ov, skeleton_fock_ov_spin, submatrix_cols,
    ucphf_ov,
};
use crate::linalg::Matrix;
use crate::math::Vec3;
use crate::params::Pm6Parameters;
use crate::scf::Pm6Options;
use crate::system::Molecule;

/// Dipole derivatives with respect to nuclear coordinates.
#[derive(Clone, Debug)]
pub struct DipoleDerivatives {
    /// `∂µ_α/∂R_aβ` in units of `e`, as `3N` rows of `[∂µ_x, ∂µ_y, ∂µ_z]`.
    ///
    /// Row `3a + β` is the derivative with respect to atom `a`'s `β` coordinate. This is the
    /// **dense raw tensor**: nothing is contracted with a vibrational mode, so it can be used for
    /// Born effective charges, IR intensities in any mode basis, or its own sum rules.
    pub apt: Vec<[f64; 3]>,
    /// Net atomic charges (e) the static part of the tensor was built from.
    pub charges: Vec<f64>,
}

impl DipoleDerivatives {
    /// The `3 × 3` atomic polar tensor of atom `a`, rows `β`, columns `α`.
    pub fn atom(&self, a: usize) -> [[f64; 3]; 3] {
        [self.apt[3 * a], self.apt[3 * a + 1], self.apt[3 * a + 2]]
    }

    /// Worst violation of the charge sum rule `Σ_a APT_a = q_total · 1`.
    ///
    /// Translating the whole molecule cannot change its dipole beyond what its net charge carries
    /// along, so summing the per-atom tensors must give `q_total` on the diagonal and zero off it.
    /// It holds independently of the origin and of any parameter, which makes it a genuine check
    /// on the assembly rather than a restatement of it.
    pub fn charge_sum_rule_residual(&self, total_charge: f64) -> f64 {
        let mut sum = [[0.0f64; 3]; 3];
        for (row, s) in self.apt.iter().zip((0..self.apt.len()).map(|i| i % 3)) {
            for (alpha, v) in row.iter().enumerate() {
                sum[s][alpha] += v;
            }
        }
        let mut worst = 0.0f64;
        for (beta, row) in sum.iter().enumerate() {
            for (alpha, v) in row.iter().enumerate() {
                let expect = if alpha == beta { total_charge } else { 0.0 };
                worst = worst.max((v - expect).abs());
            }
        }
        worst
    }
}

/// Infrared intensity per `(e·amu^{−1/2})²` of `∂µ/∂Q`, in km/mol.
///
/// `A = (N_A π / 3c²) |∂µ/∂Q|²`, derived here from the model constants rather than pasted in as a
/// literal, so it cannot drift from the units the rest of the crate uses. The two figures quoted
/// in the literature — `974.88` per `(e²/amu)` and `42.2561` per `(D²·Å⁻²·amu⁻¹)` — are the same
/// constant in different units, differing by `(e·Å→D)² = 4.803² = 23.07`;
/// `tests::the_infrared_conversion_matches_both_published_forms` checks that identity rather
/// than trusting either number.
pub fn ir_intensity_km_per_mol_per_au() -> f64 {
    // `A = N_A π |∂µ/∂Q|² / (3 · 4πε₀ · c²)`, i.e. `N_A |∂µ/∂Q|² / (12 ε₀ c²)` in SI.
    //
    // The `1/4πε₀` is the whole difference between the SI and Gaussian statements of this
    // formula, and dropping it is an error of `8.99e9` — large enough to be obvious, which is
    // why the dimensional check below is worth keeping: `(1/mol)(C²/kg) / ((C²s²/kg·m³)(m²/s²))`
    // reduces to `m/mol`, a length per mole, as an integrated absorption coefficient must.
    use crate::constants::{AMU_KG, AVOGADRO, C_M_PER_S, EPSILON_0, E_COULOMB};
    let dmu_dq_si = E_COULOMB / AMU_KG.sqrt(); // one (e·amu^{−1/2}) in C·kg^{−1/2}
    AVOGADRO * dmu_dq_si * dmu_dq_si / (12.0 * EPSILON_0 * C_M_PER_S * C_M_PER_S) / 1000.0
}

/// An infrared spectrum: intensities on the normal modes, and the raw tensor behind them.
#[derive(Clone, Debug)]
pub struct IrSpectrum {
    /// Harmonic frequencies (cm⁻¹), translations/rotations included as exact zeros.
    pub frequencies_cm: Vec<f64>,
    /// Integrated absorption intensity per mode, km/mol.
    pub intensities_km_per_mol: Vec<f64>,
    /// `∂µ/∂Q` per mode, `[µ_x, µ_y, µ_z]` in `e·amu^{−1/2}` — the direction of the transition
    /// dipole, which the scalar intensity throws away.
    pub transition_dipoles: Vec<[f64; 3]>,
    /// The uncontracted `∂µ/∂R`; see [`DipoleDerivatives::apt`].
    pub derivatives: DipoleDerivatives,
    /// Cartesian normal-mode displacements, as [`crate::hessian::VibrationalModes::mode_vectors`].
    pub mode_vectors: Vec<Vec<f64>>,
    /// Number of Eckart-projected translation/rotation modes (6, or 5 when linear).
    pub n_zero_modes: usize,
    /// Which entries are genuine vibrations; see
    /// [`crate::hessian::VibrationalModes::vibrational_indices`].
    pub vibrational_indices: Vec<usize>,
    /// Eigenvalues of the mass-weighted Hessian, in the order of [`Self::frequencies_cm`].
    ///
    /// Carried so that this type is a strict **superset** of what
    /// [`crate::hessian::vibrational_analysis`] reports. Both build the same analytic Hessian
    /// and run the same analysis; dropping these three fields meant a caller who wanted an IR
    /// spectrum *and* a frequency list paid for that Hessian twice.
    pub eigenvalues: Vec<f64>,
    /// Modes with an imaginary frequency, i.e. negative eigenvalues past the zero-mode set.
    pub n_imaginary: usize,
    /// Exactly one imaginary mode — the first-order saddle a transition state is.
    pub is_transition_state: bool,
}

impl IrSpectrum {
    /// `(frequency, intensity)` for the genuine vibrations, translations/rotations dropped.
    ///
    /// The zero modes carry no vibrational meaning, and their "intensities" are the atomic
    /// polar tensor's sum rules rather than absorptions; reporting them next to real bands
    /// would invite reading them as weak ones. Selected by
    /// [`Self::vibrational_indices`] — which mode is which is recorded when the spectrum is
    /// built, not inferred afterwards from a frequency being zero.
    pub fn vibrational_bands(&self) -> Vec<(f64, f64)> {
        self.vibrational_indices
            .iter()
            .map(|&i| (self.frequencies_cm[i], self.intensities_km_per_mol[i]))
            .collect()
    }
}

/// The infrared spectrum: normal-mode intensities and the dense `∂µ/∂R` tensor.
///
/// Expensive — it costs an analytic Hessian plus three coupled-perturbed field solves — so the
/// API layers expose it lazily and never as part of an energy or force evaluation.
pub fn ir_spectrum(
    molecule: &Molecule,
    params: &Pm6Parameters,
    options: &Pm6Options,
    step: f64,
) -> Result<IrSpectrum> {
    let derivatives = dipole_derivatives(molecule, params, options)?;
    let modes = crate::hessian::vibrational_analysis(molecule, params, options, step)?;

    // Read before the fields below are moved out of modes.
    let is_transition_state = modes.is_transition_state();
    let scale = ir_intensity_km_per_mol_per_au();
    let mut intensities = Vec::with_capacity(modes.frequencies_cm.len());
    let mut transition_dipoles = Vec::with_capacity(modes.frequencies_cm.len());
    for l in &modes.mode_vectors {
        // ∂µ_α/∂Q = Σ_dof (∂µ_α/∂R_dof) L_dof. `L` already carries M^{−1/2}; no further mass.
        let mut dmu = [0.0f64; 3];
        for (dof, weight) in l.iter().enumerate() {
            for (alpha, d) in dmu.iter_mut().enumerate() {
                *d += derivatives.apt[dof][alpha] * weight;
            }
        }
        intensities.push(scale * (dmu[0] * dmu[0] + dmu[1] * dmu[1] + dmu[2] * dmu[2]));
        transition_dipoles.push(dmu);
    }

    Ok(IrSpectrum {
        frequencies_cm: modes.frequencies_cm,
        intensities_km_per_mol: intensities,
        transition_dipoles,
        derivatives,
        mode_vectors: modes.mode_vectors,
        n_zero_modes: modes.n_zero_modes,
        vibrational_indices: modes.vibrational_indices,
        eigenvalues: modes.eigenvalues,
        n_imaginary: modes.n_imaginary,
        is_transition_state,
    })
}

/// First-order orbital response coefficients `U^b`, one per nuclear degree of freedom.
#[derive(Clone, Debug)]
pub struct OrbitalResponse {
    /// `U^b` for `b = 3a + β`, each `n_vir × n_occ` in the MO occupied–virtual block.
    ///
    /// These are the coupled-perturbed amplitudes the analytic Hessian contracts and then drops;
    /// `∂C_i/∂R_b = Σ_a C_a U^b_ai` to first order.
    pub u: Vec<Matrix>,
    pub n_occ: usize,
    pub n_vir: usize,
    /// Orbital energies (eV), so the caller can form denominators without a second SCF.
    pub mo_energies: Vec<f64>,
    /// The orbitals (one per column) that `u` refers to: their signs, and their mixture within a
    /// degenerate level, are those of this run.
    pub mo_coeff: Matrix,
}

/// Retain the CPHF response coefficients the Hessian normally discards.
///
/// **This is the expensive product, and it is expensive in memory rather than time**: the Hessian
/// deliberately streams `U^b` in chunks so the full `O(3N · n_occ · n_vir)` set is never resident
/// ([`crate::hessian`]'s `cphf_chunk_size` exists for exactly that). Asking for all of them
/// undoes that, so the size is checked against `options.hessian_memory_mb` up front and refused
/// rather than discovered by an allocator failure. Every API layer exposes this lazily.
pub fn nuclear_orbital_response(
    molecule: &Molecule,
    params: &Pm6Parameters,
    options: &Pm6Options,
) -> Result<OrbitalResponse> {
    let options = &crate::hessian::tighten_scf_for_hessian(options);
    let scf = crate::scf::run_pm6(molecule, params, options)?;
    if scf.unrestricted {
        return Err(Pm6Error::InvalidInput(
            "orbital response coefficients are closed-shell only; the open-shell response is a \
             coupled alpha/beta pair rather than one matrix"
                .to_string(),
        ));
    }
    let basis = crate::basis::Basis::build(molecule, params)?;
    let core = crate::hamiltonian::build_core_with_field(
        molecule,
        &basis,
        params,
        options.electric_field,
    )?;
    let n_occ = scf.n_occ;
    let nvir = basis.nao - n_occ;
    let ndof = 3 * molecule.atoms.len();

    if n_occ == 0 || nvir == 0 {
        return Ok(OrbitalResponse {
            u: vec![Matrix::zeros(nvir, n_occ); ndof],
            n_occ,
            n_vir: nvir,
            mo_energies: scf.mo_energies,
            mo_coeff: scf.mo_coeff,
        });
    }

    // Refuse before allocating, with the number that made it refuse.
    let bytes = (ndof as u128)
        .saturating_mul(nvir as u128)
        .saturating_mul(n_occ as u128)
        .saturating_mul(std::mem::size_of::<f64>() as u128);
    let budget = options.hessian_memory_mb;
    if budget > 0 && bytes > (budget as u128).saturating_mul(1024 * 1024) {
        return Err(Pm6Error::InvalidInput(format!(
            "retaining all {ndof} orbital-response matrices needs {:.1} MiB, over the \
             hessian_memory_mb budget of {budget} MiB; raise the budget or ask for the Hessian \
             instead, which never holds them all at once",
            bytes as f64 / (1024.0 * 1024.0)
        )));
    }

    let cv = submatrix_cols(&scf.mo_coeff, n_occ, nvir);
    let co = submatrix_cols(&scf.mo_coeff, 0, n_occ);
    let denom = ov_denominators(&scf.mo_energies, n_occ, nvir);
    let gov = skeleton_fock_ov(molecule, params, options, &basis, &scf.density, &cv, &co)?;

    use rayon::prelude::*;
    let u: Vec<Matrix> = gov
        .par_iter()
        .map(|g| {
            cphf_ov(
                g,
                &denom,
                &cv,
                &co,
                molecule,
                params,
                &basis,
                &core,
                None,
                crate::hessian::CphfLimits::molecular(options),
            )
        })
        .collect::<Result<Vec<_>>>()?;

    Ok(OrbitalResponse {
        u,
        n_occ,
        n_vir: nvir,
        mo_energies: scf.mo_energies,
        mo_coeff: scf.mo_coeff,
    })
}

/// [`dipole_derivatives`] for an open shell.
///
/// Same interchange theorem, but the response is the **coupled** α/β one: the two channels talk
/// to each other through the Coulomb term, so they are solved together
/// ([`crate::hessian`]'s `ucphf_ov`) rather than as two independent restricted problems.
///
/// The relaxation weight is `2 Σ_σ` rather than the closed shell's `4`, because each spin orbital
/// holds one electron instead of two — the same weight `analytic_hessian_uhf` uses for its own
/// relaxation term.
fn unrestricted_dipole_derivatives(
    molecule: &Molecule,
    params: &Pm6Parameters,
    options: &Pm6Options,
    scf: &crate::scf::Pm6Result,
) -> Result<DipoleDerivatives> {
    let beta = scf.beta.as_ref().ok_or_else(|| {
        Pm6Error::InvalidInput("an unrestricted result without beta orbitals".to_string())
    })?;
    if crate::gradient::has_d_atom(molecule, params)? {
        return Err(Pm6Error::InvalidInput(
            "open-shell dipole derivatives are s/p only: the unrestricted skeleton derivative \
             Fock does not carry d orbitals"
                .to_string(),
        ));
    }

    let basis = crate::basis::Basis::build(molecule, params)?;
    let core = crate::hamiltonian::build_core_with_field(
        molecule,
        &basis,
        params,
        options.electric_field,
    )?;
    let nao = basis.nao;
    let nat = molecule.atoms.len();
    let charges = crate::dipole::net_charges(molecule, params, &basis, &scf.density)?;

    let (n_occ_a, n_occ_b) = (scf.n_occ, beta.n_occ);
    let (nvir_a, nvir_b) = (nao - n_occ_a, nao - n_occ_b);
    // One spin alone may have nothing to respond with; the other still does.
    if (n_occ_a == 0 || nvir_a == 0) && (n_occ_b == 0 || nvir_b == 0) {
        let mut apt = vec![[0.0; 3]; 3 * nat];
        for (a, &q) in charges.iter().enumerate() {
            for b in 0..3 {
                apt[3 * a + b][b] = q;
            }
        }
        return Ok(DipoleDerivatives { apt, charges });
    }

    let cva = submatrix_cols(&scf.mo_coeff, n_occ_a, nvir_a);
    let coa = submatrix_cols(&scf.mo_coeff, 0, n_occ_a);
    let cvb = submatrix_cols(&beta.mo_coeff, n_occ_b, nvir_b);
    let cob = submatrix_cols(&beta.mo_coeff, 0, n_occ_b);
    let denom_a = ov_denominators(&scf.mo_energies, n_occ_a, nvir_a);
    let denom_b = ov_denominators(&beta.mo_energies, n_occ_b, nvir_b);

    // The spin densities the skeleton needs: Pα = ½(P + Ps), Pβ = ½(P − Ps).
    let spin = scf.spin_density.as_ref().ok_or_else(|| {
        Pm6Error::InvalidInput("an unrestricted result without a spin density".to_string())
    })?;
    let mut pa = scf.density.clone();
    let mut pb = scf.density.clone();
    for (i, s) in spin.as_slice().iter().enumerate() {
        pa.as_mut_slice()[i] = 0.5 * (pa.as_slice()[i] + s);
        pb.as_mut_slice()[i] = 0.5 * (pb.as_slice()[i] - s);
    }

    // Three field responses, coupled across spins.
    let mut u_field: Vec<(Matrix, Matrix)> = Vec::with_capacity(3);
    for alpha in 0..3 {
        let mut unit = Vec3::zero();
        match alpha {
            0 => unit.x = 1.0,
            1 => unit.y = 1.0,
            _ => unit.z = 1.0,
        }
        let mut h = Matrix::zeros(nao, nao);
        crate::dipole::add_field_to_core(&mut h, molecule, params, &basis, unit)?;
        // The field operator is spin-independent; only the projection differs.
        let ga = project_ov(&h, &cva, &coa);
        let gb = project_ov(&h, &cvb, &cob);
        u_field.push(ucphf_ov(
            &ga,
            &gb,
            &denom_a,
            &denom_b,
            &cva,
            &coa,
            &cvb,
            &cob,
            molecule,
            params,
            &basis,
            &core,
            crate::hessian::CphfLimits::molecular(options),
        )?);
    }

    let (gova, govb) = skeleton_fock_ov_spin(
        molecule,
        params,
        options,
        &basis,
        &scf.density,
        &pa,
        &pb,
        &cva,
        &coa,
        &cvb,
        &cob,
    )?;

    let mut apt = vec![[0.0; 3]; 3 * nat];
    for (a, &q) in charges.iter().enumerate() {
        for beta_axis in 0..3 {
            let row = 3 * a + beta_axis;
            for (alpha, u) in u_field.iter().enumerate() {
                let relax = 2.0 * (gova[row].frobenius_dot(&u.0) + govb[row].frobenius_dot(&u.1));
                let stat = if alpha == beta_axis { q } else { 0.0 };
                apt[row][alpha] = stat - relax;
            }
        }
    }
    Ok(DipoleDerivatives { apt, charges })
}

/// The atomic polar tensor `∂µ/∂R`, by coupled-perturbed theory in the field.
///
/// Closed **and** open shell. The unrestricted case solves the coupled α/β response
/// (`unrestricted_dipole_derivatives`); it is s/p only,
/// and says so rather than returning a restricted answer for an unrestricted system.
pub fn dipole_derivatives(
    molecule: &Molecule,
    params: &Pm6Parameters,
    options: &Pm6Options,
) -> Result<DipoleDerivatives> {
    let options = &crate::hessian::tighten_scf_for_hessian(options);
    let scf = crate::scf::run_pm6(molecule, params, options)?;
    if scf.unrestricted {
        return unrestricted_dipole_derivatives(molecule, params, options, &scf);
    }

    let basis = crate::basis::Basis::build(molecule, params)?;
    let core = crate::hamiltonian::build_core_with_field(
        molecule,
        &basis,
        params,
        options.electric_field,
    )?;
    let nao = basis.nao;
    let n_occ = scf.n_occ;
    let nvir = nao - n_occ;
    let nat = molecule.atoms.len();

    let charges = crate::dipole::net_charges(molecule, params, &basis, &scf.density)?;

    // No occupied or no virtual space: the response is identically zero and the tensor is the
    // static charge alone. A diatomic cation of two H atoms reaches this; so does any one-orbital
    // system. Returning early keeps the linear algebra below from having to special-case it.
    if n_occ == 0 || nvir == 0 {
        let mut apt = vec![[0.0; 3]; 3 * nat];
        for (a, &q) in charges.iter().enumerate() {
            for beta in 0..3 {
                apt[3 * a + beta][beta] = q;
            }
        }
        return Ok(DipoleDerivatives { apt, charges });
    }

    let cv = submatrix_cols(&scf.mo_coeff, n_occ, nvir);
    let co = submatrix_cols(&scf.mo_coeff, 0, n_occ);
    let denom = ov_denominators(&scf.mo_energies, n_occ, nvir);

    // The three field responses. `G^{F_α}` is the field operator at unit field along `α`,
    // which `add_field_to_core` produces directly.
    let mut u_field: Vec<Matrix> = Vec::with_capacity(3);
    for alpha in 0..3 {
        let mut unit = Vec3::zero();
        match alpha {
            0 => unit.x = 1.0,
            1 => unit.y = 1.0,
            _ => unit.z = 1.0,
        }
        let mut h = Matrix::zeros(nao, nao);
        crate::dipole::add_field_to_core(&mut h, molecule, params, &basis, unit)?;
        let g_ov = project_ov(&h, &cv, &co);
        u_field.push(cphf_ov(
            &g_ov,
            &denom,
            &cv,
            &co,
            molecule,
            params,
            &basis,
            &core,
            None,
            crate::hessian::CphfLimits::molecular(options),
        )?);
    }

    // The nuclear skeleton derivative Fock blocks — the same `3N` objects the Hessian builds,
    // and the reason this costs one Hessian's worth of `G` and three CPHF solves rather than
    // `3N` of them.
    let gov = skeleton_fock_ov(molecule, params, options, &basis, &scf.density, &cv, &co)?;

    let mut apt = vec![[0.0; 3]; 3 * nat];
    for (a, &q) in charges.iter().enumerate() {
        for beta in 0..3 {
            let row = 3 * a + beta;
            for (alpha, u) in u_field.iter().enumerate() {
                let relax = 4.0 * gov[row].frobenius_dot(u);
                let stat = if alpha == beta { q } else { 0.0 };
                apt[row][alpha] = stat - relax;
            }
        }
    }

    Ok(DipoleDerivatives { apt, charges })
}
