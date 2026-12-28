// SPDX-License-Identifier: GPL-3.0-or-later

//! Γ-point periodic SCF.
//!
//! The loop is the molecular one with two differences:
//!
//! * the core Hamiltonian and Fock matrix are built over lattice images
//!   ([`crate::pbc::hamiltonian`], [`crate::pbc::fock`]);
//! * the long-range monopole potential is recomputed from the current Mulliken
//!   charges every iteration, so the Madelung field of the images is part of the
//!   self-consistency rather than a post-hoc shift.
//!
//! RHF and UHF are on an equal footing: `Reference::Auto` picks by shell
//! occupancy exactly as in the molecular path, and the unrestricted branch
//! carries spin-resolved densities through the same image sums.
//!
//! Energies are **per cell**. A heat of formation is not defined for a periodic
//! system — the reference is a set of isolated atoms, which a crystal does not
//! decompose into within this model — so [`PeriodicResult`] reports the total and
//! per-atom energy instead.

use crate::basis::Basis;
use crate::constants::EV_TO_KCAL;
use crate::error::{Pm6Error, Result};
use crate::linalg::{symmetric_eigen, Matrix};
use crate::params::Pm6Parameters;
use crate::pbc::fock::{build_fock_spin_periodic, long_range_potential, net_atomic_charges};
use crate::pbc::hamiltonian::{
    core_of_pairs, PeriodicCore, PeriodicPairs, DEFAULT_INTEGRAL_CUTOFF,
};
use crate::pbc::Cell;
use crate::repulsion::{core_core_energy_periodic_at, PeriodicElectrostatics};
use crate::scf::{Pm6Options, Reference};
use crate::system::Molecule;

/// Options for a periodic calculation, on top of the molecular ones.
#[derive(Clone, Debug)]
pub struct PeriodicOptions {
    pub scf: Pm6Options,
    /// Range (Bohr) of the two-centre NDDO integrals.
    pub integral_cutoff: f64,
    pub electrostatics: PeriodicElectrostatics,
    /// Proceed even when the cell is too small for Γ-only sampling to be valid.
    ///
    /// Off by default, and that default is deliberate — see
    /// [`run_pm6_periodic`]. A cell that violates the criterion does not give a
    /// slightly worse answer; it gives a badly wrong one (hundreds of kcal/mol),
    /// so returning it silently would be a trap.
    pub allow_undersampled_cell: bool,
    /// Take the image pairs that are in range in this crystal, not in the one calculated.
    pub pairs_as_at: Option<std::sync::Arc<crate::neighbors::PairsOf>>,
}

impl Default for PeriodicOptions {
    fn default() -> Self {
        Self {
            scf: Pm6Options::default(),
            integral_cutoff: DEFAULT_INTEGRAL_CUTOFF,
            electrostatics: PeriodicElectrostatics::default(),
            allow_undersampled_cell: false,
            pairs_as_at: None,
        }
    }
}

/// Smallest perpendicular width (Bohr) over the periodic directions — the
/// distance to the nearest periodic image.
pub(crate) fn min_image_distance(cell: &Cell) -> f64 {
    (0..3)
        .filter(|i| cell.pbc[*i])
        .map(|i| cell.perpendicular_width(i))
        .fold(f64::INFINITY, f64::min)
}

/// Result of a Γ-point periodic SCF. All energies are **per cell**, in eV.
#[derive(Clone, Debug)]
pub struct PeriodicResult {
    pub density: Matrix,
    pub spin_density: Option<Matrix>,
    pub mo_energies: Vec<f64>,
    pub mo_coeff: Matrix,
    pub n_occ: usize,
    pub electronic_ev: f64,
    pub core_ev: f64,
    /// Long-range (Ewald) monopole contribution, reported separately because it
    /// carries the cell-size dependence of a charged cell.
    pub long_range_ev: f64,
    pub correction_ev: f64,
    pub total_ev: f64,
    /// Total energy per atom (eV) — the size-independent number to compare
    /// between cells of different size.
    pub energy_per_atom_ev: f64,
    pub charges: Vec<f64>,
    pub homo_ev: Option<f64>,
    pub lumo_ev: Option<f64>,
    pub iterations: usize,
    pub converged: bool,
    pub unrestricted: bool,
}

impl PeriodicResult {
    /// Total energy per cell in kcal/mol, for comparison with molecular output.
    pub fn total_kcal(&self) -> f64 {
        self.total_ev * EV_TO_KCAL
    }
}

/// Density matrix from occupied coefficients with a per-orbital `weight`
/// (2 for RHF, 1 per spin channel for UHF).
fn density_from_coeff(c: &Matrix, n_occ: usize, weight: f64) -> Matrix {
    let n = c.rows;
    let mut p = Matrix::zeros(n, n);
    for i in 0..n {
        for j in 0..n {
            let mut acc = 0.0;
            for k in 0..n_occ {
                acc += c[(i, k)] * c[(j, k)];
            }
            p[(i, j)] = weight * acc;
        }
    }
    p
}

/// Run a Γ-point periodic SCF.
///
/// # When Γ-only sampling is valid
///
/// With a single k-point the real-space density matrix satisfies `P^T = P^Γ`
/// for **every** lattice translation `T` — it does not decay with distance. An
/// atom therefore exchanges with its own periodic image using the full on-site
/// density block, which is a large spurious interaction whenever an image lies
/// close enough for the two-electron integrals to be appreciable.
///
/// Γ-only is valid when **no bonded atom meets its own image inside the integral
/// cutoff** ([`coarsest_mesh`](crate::pbc::kpoints::coarsest_mesh) is `[1, 1, 1]`). Measured on a water molecule in a cubic
/// cell with a 30 Bohr cutoff, `L = 40` Bohr reproduces the molecular energy to
/// 4e-4 eV, while `L = 30` — the first size at which images enter — is wrong by
/// 18 eV, and `L = 12` fails to converge at all.
///
/// The same criterion read the other way: a 6 Å water chain needs a 3-cell
/// supercell, and there it agrees with MOPAC's periodic PM6 to 0.01 kcal/mol
/// (−54.2728 vs −54.2630 kcal/mol per water), staying put through 4, 6 and 8
/// cells.
///
/// So an undersampled cell is rejected rather than silently answered. Use a
/// larger supercell, or k-point sampling, or set
/// [`allow_undersampled_cell`](PeriodicOptions::allow_undersampled_cell) if you
/// specifically want the Γ-only value anyway.
pub fn run_pm6_periodic(
    molecule: &Molecule,
    params: &Pm6Parameters,
    cell: &Cell,
    options: &PeriodicOptions,
) -> Result<PeriodicResult> {
    if cell.dimensionality() == 0 {
        return Err(Pm6Error::InvalidInput(
            "run_pm6_periodic needs at least one periodic direction; use run_pm6 for a molecule"
                .to_string(),
        ));
    }
    cell.check()?;
    cell.check_atoms(molecule)?;
    crate::pbc::kscf::check_cutoff(options.integral_cutoff)?;
    crate::pbc::kscf::reject_field(&options.scf)?;
    let (charge, multiplicity) = crate::scf::charge_and_multiplicity(molecule, &options.scf)?;
    crate::pbc::kscf::check_charge(cell, charge, &options.electrostatics)?;
    let needed = crate::pbc::kpoints::coarsest_mesh(molecule, cell, options.integral_cutoff);
    if !options.allow_undersampled_cell && needed != [1; 3] {
        return Err(Pm6Error::InvalidInput(format!(
            "Gamma-only sampling is invalid for this cell: its nearest periodic image is \
             {:.1} Bohr away and the integrals reach {:.1} Bohr, which it has to clear by the \
             extent of a bonded group. With one k-point the density \
             matrix does not decay between cells, so bonded atoms interact a second time with \
             their own images -- an error of order 10 eV, not a small one. Use k-point sampling \
             ({needed:?} or denser), or a supercell repeated that often, or set \
             allow_undersampled_cell to override.",
            min_image_distance(cell),
            options.integral_cutoff
        )));
    }
    let basis = Basis::build(molecule, params)?;
    let at = options.pairs_as_at.as_deref();
    let pairs = PeriodicPairs::build_at(at, molecule, params, Some(cell), options.integral_cutoff)?;
    let core = core_of_pairs(molecule, &basis, params, pairs)?;

    let (n_alpha, n_beta) =
        crate::scf::count_electrons(molecule, params, basis.nao, charge, multiplicity)?;
    let unrestricted = match options.scf.reference {
        Reference::Rhf if n_alpha != n_beta => {
            return Err(Pm6Error::InvalidInput(
                "RHF requested for an open-shell cell; use UHF or Auto".to_string(),
            ))
        }
        Reference::Rhf => false,
        Reference::Uhf => true,
        Reference::Auto => n_alpha != n_beta,
    };

    let (state, phi) = scf_loop(
        molecule,
        &basis,
        params,
        &core,
        cell,
        options,
        n_alpha,
        n_beta,
        unrestricted,
    )?;

    // Core-core repulsion: a plain image sum inside the integral cutoff. Its
    // long-range tail belongs to the net-charge Ewald below, not to a
    // core-charge Ewald here — see `core_core_energy_periodic`.
    let core_ev =
        core_core_energy_periodic_at(at, molecule, params, cell, options.integral_cutoff)?;

    // Classical corrections as a lattice sum.
    let mut corr_opts = options.scf.correction_options();
    corr_opts.cell = Some(*cell);
    let correction_ev = crate::corrections::correction_energy_opts(molecule, corr_opts);

    // Long-range monopole term, and the double-counting correction it needs.
    //
    // The Fock carries `-φ_A` on the diagonal, so `½Tr[P·F]` already contains
    // `-½ Σ_A n_A φ_A`. The energy actually wanted is
    // `ΔE = E_Ewald(q) − Σ_{pairs in cutoff} q_A q_B / r`, so the correction to
    // add on top of the SCF electronic energy is `ΔE + ½ Σ_A n_A φ_A`.
    let q = net_atomic_charges(molecule, &basis, params, &state.density)?;
    let long_range_ev =
        long_range_energy(molecule, &basis, params, &core, &q, &phi, cell, options)?;

    let total_ev = state.electronic_ev + core_ev + correction_ev + long_range_ev;
    let n_atoms = molecule.atoms.len().max(1) as f64;

    if !state.converged {
        return Err(Pm6Error::InvalidInput(format!(
            "periodic SCF did not converge after {} iterations (worst criterion {:.3e}x its \
             tolerance).\n{}",
            state.iterations, state.error, state.diagnosis
        )));
    }

    // A run that is a step away from another one leaves the check to that one.
    if !options.allow_undersampled_cell && options.pairs_as_at.is_none() {
        crate::pbc::kscf::refuse_shared_images(
            molecule,
            params,
            cell,
            [1; 3],
            None,
            options.integral_cutoff,
            |spin, _, i, j| {
                let sign = if spin == 0 { 0.5 } else { -0.5 };
                let polarized = state.spin_density.as_ref().map_or(0.0, |s| s[(i, j)]);
                0.5 * state.density[(i, j)] + sign * polarized
            },
        )?;
    }

    // Over both spins: the highest β level lies above the α one in a radical anion.
    let mut homo_ev: Option<f64> = None;
    let mut lumo_ev: Option<f64> = None;
    for (levels, n) in [
        (&state.mo_energies, n_alpha),
        (&state.mo_energies_beta, n_beta),
    ] {
        if n > 0 {
            homo_ev = Some(homo_ev.map_or(levels[n - 1], |h| h.max(levels[n - 1])));
        }
        if let Some(&e) = levels.get(n) {
            lumo_ev = Some(lumo_ev.map_or(e, |l| l.min(e)));
        }
    }

    Ok(PeriodicResult {
        density: state.density,
        spin_density: state.spin_density,
        mo_energies: state.mo_energies,
        mo_coeff: state.mo_coeff,
        n_occ: n_alpha,
        electronic_ev: state.electronic_ev,
        core_ev,
        long_range_ev,
        correction_ev,
        total_ev,
        energy_per_atom_ev: total_ev / n_atoms,
        charges: q,
        homo_ev,
        lumo_ev,
        iterations: state.iterations,
        converged: state.converged,
        unrestricted,
    })
}

/// The long-range monopole energy plus the correction for what `½Tr[P·F]`
/// already counted.
///
/// `ΔE = PM6_EV·[E_Ewald(q) − Σ_{pairs in cutoff} q_A q_B / r]` is the part of
/// the monopole electrostatics that the short-range integrals do not describe.
/// Because the Fock carries `−φ_A` on its diagonal, `½Tr[P·F]` has already
/// contributed `−½ Σ_A n_A φ_A`, where `n_A` is the Mulliken population; adding
/// it back leaves exactly `ΔE`.
#[allow(clippy::too_many_arguments)]
fn long_range_energy(
    molecule: &Molecule,
    basis: &Basis,
    params: &Pm6Parameters,
    core: &PeriodicCore,
    q: &[f64],
    phi: &[f64],
    cell: &Cell,
    options: &PeriodicOptions,
) -> Result<f64> {
    use crate::constants::PM6_EV;
    let positions: Vec<crate::math::Vec3> = molecule.atoms.iter().map(|a| a.position).collect();
    let ew = crate::pbc::ewald(
        &positions,
        q,
        cell,
        &options.electrostatics.ewald,
        options.electrostatics.charged,
    )
    .ok_or_else(|| {
        Pm6Error::InvalidInput(
            "periodic electrostatics unavailable for this cell (a charged 1D wire has no \
             finite energy per unit length)"
                .to_string(),
        )
    })?;
    let mut delta = PM6_EV * ew.energy;
    for pair in &core.pairs.pairs {
        if pair.r > 0.0 {
            delta -= PM6_EV * q[pair.a] * q[pair.b] / pair.r;
        }
    }
    // Mulliken populations n_A = Z_A - q_A.
    let mut double_counted = 0.0;
    for (ia, atom) in molecule.atoms.iter().enumerate() {
        let z = params.element(atom.z)?.core_charge;
        let _ = basis;
        double_counted += 0.5 * (z - q[ia]) * phi[ia];
    }
    Ok(delta + double_counted)
}

struct State {
    density: Matrix,
    spin_density: Option<Matrix>,
    mo_energies: Vec<f64>,
    mo_energies_beta: Vec<f64>,
    mo_coeff: Matrix,
    electronic_ev: f64,
    converged: bool,
    iterations: usize,
    /// How far the worst criterion still was from its tolerance, as a ratio. See
    /// [crate::error::Pm6Error::ScfNotConverged].
    error: f64,
    /// What the iteration was doing when it ran out — oscillating or stalling. Empty when it
    /// converged.
    diagnosis: String,
}

/// Name the failure mode of a non-converged Γ-point SCF from its own history.
///
/// The Γ loop has neither smearing nor fractional occupations, so it cannot suffer the
/// level-crossing instability the k-point path does — it fills by aufbau and the occupations
/// are integers. What it can do is oscillate (the density sloshing between two arrangements)
/// or stall, and those have different answers. The sign pattern of `ΔE` separates them
/// without a threshold on the size of anything.
fn diagnose_gamma(history: &[(f64, f64)], damping: f64) -> String {
    if history.len() < 6 {
        return "Too few iterations to say what it was doing.".to_string();
    }
    let tail = &history[history.len().saturating_sub(20)..];
    let deltas: Vec<f64> = tail.windows(2).map(|w| w[1].0 - w[0].0).collect();
    let sign_changes = deltas.windows(2).filter(|w| w[0] * w[1] < 0.0).count();
    let first = tail.first().map(|t| t.1).unwrap_or(0.0);
    let last = tail.last().map(|t| t.1).unwrap_or(0.0);
    let mut s = format!(
        "Over the last {} iterations the density residual went {first:.2e} -> {last:.2e}. ",
        tail.len()
    );
    if sign_changes * 2 > deltas.len() {
        s.push_str(&format!(
            "The energy changes sign on most steps, so the density is sloshing rather than \
             settling. The damping is {damping}; raise it (scf={{'damping': 0.7}}) to take \
             shorter steps. A cell with a small gap will do this at Gamma however long it \
             runs, because the aufbau filling here has no fractional occupations to absorb a \
             level crossing -- k-point sampling with smearing does, and is the right tool for \
             a metal."
        ));
    } else {
        s.push_str(
            "The energy is not oscillating, so this is stalling rather than diverging: the \
             fixed-point iteration has stopped making progress. Loosen e_tol/p_tol to what the \
             arithmetic can reach, or use the k-point path, which has a Pulay mixer where this \
             one has plain damping.",
        );
    }
    s
}

/// The SCF iteration. Deliberately simple (damped fixed point) rather than
/// sharing the molecular DIIS machinery: the periodic Fock has an extra
/// density-dependent term, and getting the convergence acceleration right for it
/// is a separate concern from getting the Hamiltonian right.
#[allow(clippy::too_many_arguments)]
fn scf_loop(
    molecule: &Molecule,
    basis: &Basis,
    params: &Pm6Parameters,
    core: &PeriodicCore,
    cell: &Cell,
    options: &PeriodicOptions,
    n_alpha: usize,
    n_beta: usize,
    unrestricted: bool,
) -> Result<(State, Vec<f64>)> {
    let nao = basis.nao;
    let mut p_tot = Matrix::zeros(nao, nao);
    let mut p_alpha = Matrix::zeros(nao, nao);
    let mut p_beta = Matrix::zeros(nao, nao);
    // Start from a neutral-atom guess: each AO gets its share of the atom's
    // valence electrons, which is the periodic analogue of the SAD guess.
    for (ia, atom) in molecule.atoms.iter().enumerate() {
        let elem = params.element(atom.z)?;
        let off = basis.atom_offset[ia];
        let n = basis.atom_norb[ia];
        if n == 0 {
            continue;
        }
        let per_orb = elem.core_charge / n as f64;
        for mu in 0..n {
            p_tot[(off + mu, off + mu)] = per_orb;
            p_alpha[(off + mu, off + mu)] = per_orb * 0.5;
            p_beta[(off + mu, off + mu)] = per_orb * 0.5;
        }
    }

    let damping = if options.scf.damping > 0.0 {
        options.scf.damping
    } else {
        0.3
    };
    let mut energy_prev = f64::INFINITY;
    let mut mo_energies = vec![0.0; nao];
    let mut mo_energies_beta: Vec<f64> = Vec::new();
    let mut mo_coeff = Matrix::zeros(nao, nao);
    let mut converged = false;
    let mut last_ratio = f64::INFINITY;
    let mut iterations = 0;
    let mut electronic_ev = 0.0;
    let mut phi = vec![0.0; molecule.atoms.len()];
    // `(energy, density residual)` per iteration, so a failure can say what it was doing.
    let mut residual_history: Vec<(f64, f64)> = Vec::with_capacity(options.scf.max_scf);
    let trace = std::env::var("PM6_SCF_TRACE").is_ok();

    for iter in 0..options.scf.max_scf {
        crate::interrupt::check()?;
        iterations = iter + 1;
        // Long-range monopole potential from the current charges.
        let q = net_atomic_charges(molecule, basis, params, &p_tot)?;
        phi = long_range_potential(molecule, &core.pairs, &q, cell, &options.electrostatics)
            .ok_or_else(|| {
                Pm6Error::InvalidInput(
                    "periodic electrostatics unavailable for this cell".to_string(),
                )
            })?;

        let (f_alpha, f_beta) = if unrestricted {
            (
                build_fock_spin_periodic(
                    molecule,
                    basis,
                    params,
                    core,
                    &p_tot,
                    &p_alpha,
                    Some(&phi),
                )?,
                build_fock_spin_periodic(
                    molecule,
                    basis,
                    params,
                    core,
                    &p_tot,
                    &p_beta,
                    Some(&phi),
                )?,
            )
        } else {
            let mut half = p_tot.clone();
            for v in half.as_mut_slice() {
                *v *= 0.5;
            }
            let f =
                build_fock_spin_periodic(molecule, basis, params, core, &p_tot, &half, Some(&phi))?;
            (f.clone(), f)
        };

        // Electronic energy: 1/2 Tr[P (H + F)] per spin channel.
        let e_new = if unrestricted {
            0.5 * (p_alpha.frobenius_dot(&core.h_core)
                + p_alpha.frobenius_dot(&f_alpha)
                + p_beta.frobenius_dot(&core.h_core)
                + p_beta.frobenius_dot(&f_beta))
        } else {
            let mut half = p_tot.clone();
            for v in half.as_mut_slice() {
                *v *= 0.5;
            }
            p_tot.frobenius_dot(&core.h_core) * 0.5 + p_tot.frobenius_dot(&f_alpha) * 0.5
        };

        let (eps_a, c_a) = symmetric_eigen(&f_alpha)?;
        let new_alpha = density_from_coeff(&c_a, n_alpha, 1.0);
        let (new_beta, eps_b) = if unrestricted {
            let (eps_b, c_b) = symmetric_eigen(&f_beta)?;
            (density_from_coeff(&c_b, n_beta, 1.0), eps_b)
        } else {
            (new_alpha.clone(), eps_a.clone())
        };
        mo_energies = eps_a;
        mo_energies_beta = eps_b;
        mo_coeff = c_a;

        // The SCF residual, `‖P_out − P_in‖`, measured before the update. This is the quantity
        // that is zero at a fixed point; the energy is not, and a density sloshing between two
        // arrangements of nearly equal energy passes an energy-only test. This loop passed
        // `p_tol` to `tolerance_ratio` as a literal `0.0` through 0.2.5, so it had no density
        // criterion at all.
        let mut dp = 0.0;
        for i in 0..nao {
            for j in 0..nao {
                let d = new_alpha[(i, j)] + new_beta[(i, j)] - p_tot[(i, j)];
                dp += d * d;
            }
        }
        dp = (dp / (nao * nao) as f64).sqrt();
        residual_history.push((e_new, dp));
        if trace {
            eprintln!(
                "[scf] gamma iter {:4}  E {:18.9}  dE {:11.3e}  dP {:11.3e}",
                iterations,
                e_new,
                (e_new - energy_prev).abs(),
                dp
            );
        }

        // Damped update.
        let lambda = damping;
        for i in 0..nao {
            for j in 0..nao {
                let tot = new_alpha[(i, j)] + new_beta[(i, j)];
                p_tot[(i, j)] = (1.0 - lambda) * tot + lambda * p_tot[(i, j)];
                p_alpha[(i, j)] = (1.0 - lambda) * new_alpha[(i, j)] + lambda * p_alpha[(i, j)];
                p_beta[(i, j)] = (1.0 - lambda) * new_beta[(i, j)] + lambda * p_beta[(i, j)];
            }
        }

        electronic_ev = e_new;
        // Recorded before the comparison, so what survives the loop is the last measurement.
        last_ratio = crate::scf::tolerance_ratio(
            (e_new - energy_prev).abs(),
            options.scf.e_tol,
            dp,
            options.scf.p_tol,
        );
        if iterations > 1 && last_ratio < 1.0 {
            converged = true;
            break;
        }
        energy_prev = e_new;
    }

    let spin_density = unrestricted.then(|| {
        let mut s = Matrix::zeros(nao, nao);
        for i in 0..nao {
            for j in 0..nao {
                s[(i, j)] = p_alpha[(i, j)] - p_beta[(i, j)];
            }
        }
        s
    });

    Ok((
        State {
            density: p_tot,
            spin_density,
            mo_energies,
            mo_energies_beta,
            mo_coeff,
            electronic_ev,
            converged,
            iterations,
            error: last_ratio,
            diagnosis: if converged {
                String::new()
            } else {
                diagnose_gamma(&residual_history, damping)
            },
        },
        phi,
    ))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn water() -> Molecule {
        Molecule::from_xyz_str(
            "3\nwater\nO 0.0 0.0 0.0\nH 0.9584 0.0 0.0\nH -0.24 0.9278 0.0\n",
            0.0,
        )
        .unwrap()
    }

    /// A periodic SCF must actually converge and give a finite, physical energy.
    /// The cell is comfortably larger than the integral cutoff, as Gamma-only
    /// sampling requires.
    #[test]
    fn periodic_scf_converges() {
        let params = Pm6Parameters::standard().unwrap();
        let mol = water();
        let cell = Cell::cubic(40.0);
        let r = run_pm6_periodic(&mol, &params, &cell, &PeriodicOptions::default())
            .expect("periodic SCF");
        assert!(r.converged);
        assert!(r.total_ev.is_finite());
        assert!(
            r.homo_ev.unwrap() < 0.0,
            "the HOMO of a closed-shell insulator should be bound, got {:?}",
            r.homo_ev
        );
    }

    /// A cell too small for Gamma-only sampling must be **rejected**, not
    /// answered. Measured: a 1-cell 6 A water chain returns -708.7 kcal/mol per
    /// water against a true value of -54.27, so a silent answer here would be a
    /// trap rather than an approximation.
    #[test]
    fn undersampled_cell_is_rejected() {
        let params = Pm6Parameters::standard().unwrap();
        let mol = water();
        let cell = Cell::cubic(12.0);
        let err = run_pm6_periodic(&mol, &params, &cell, &PeriodicOptions::default())
            .expect_err("a 12 Bohr cell must be rejected for Gamma-only sampling");
        let msg = err.to_string();
        assert!(
            msg.contains("Gamma-only") && msg.contains("k-point"),
            "the error should explain the sampling problem and the fix, got: {msg}"
        );
        // The override must still work, for callers who want the Gamma value.
        let opts = PeriodicOptions {
            allow_undersampled_cell: true,
            integral_cutoff: 10.0,
            ..PeriodicOptions::default()
        };
        assert!(run_pm6_periodic(&mol, &params, &cell, &opts).is_ok());
    }

    /// Once the supercell is large enough for Gamma-only sampling, the energy
    /// per cell must stop changing. This is the real size-consistency statement:
    /// not that any cell equals any other, but that the sequence converges.
    ///
    /// Measured for a 6 A water chain: 3, 4, 6 and 8 cells all give
    /// -54.272809 kcal/mol per water.
    #[test]
    fn supercell_energy_converges() {
        let params = Pm6Parameters::standard().unwrap();
        let ang = 1.0 / crate::constants::PM6_A0;
        let spacing = 6.0_f64;
        let chain = |n: usize| {
            let mut s = format!("{}\nchain\n", 3 * n);
            for k in 0..n {
                let x = k as f64 * spacing;
                s.push_str(&format!(
                    "O {:.6} 0.0 0.0\nH {:.6} 0.0 0.0\nH {:.6} 0.9278 0.0\n",
                    x,
                    x + 0.9584,
                    x - 0.24
                ));
            }
            Molecule::from_xyz_str(&s, 0.0).unwrap()
        };
        let mut previous: Option<f64> = None;
        for n in [3usize, 4, 6] {
            let mol = chain(n);
            let cell = Cell::orthorhombic(n as f64 * spacing * ang, 400.0, 400.0)
                .with_pbc([true, false, false]);
            let r = run_pm6_periodic(&mol, &params, &cell, &PeriodicOptions::default())
                .expect("periodic SCF");
            let per_water = r.total_ev / n as f64;
            if let Some(p) = previous {
                assert!(
                    (per_water - p).abs() < 1.0e-5,
                    "supercell energy per water drifted by {:.3e} eV at {n} cells",
                    per_water - p
                );
            }
            previous = Some(per_water);
        }
    }

    /// Parity with MOPAC's own periodic PM6. MOPAC v23.2.5 on the same 6 A water
    /// chain (one water per cell, Tv = 6 A) gives dHf = -54.26303 kcal/mol; the
    /// isolated molecule gives -54.20139, so the periodic shift is
    /// -0.0616 kcal/mol. A converged supercell here reproduces that shift.
    #[test]
    fn periodic_chain_matches_mopac() {
        let params = Pm6Parameters::standard().unwrap();
        let ang = 1.0 / crate::constants::PM6_A0;
        let spacing = 6.0_f64;
        let n = 4usize;
        let mut s = format!("{}\nchain\n", 3 * n);
        for k in 0..n {
            let x = k as f64 * spacing;
            s.push_str(&format!(
                "O {:.6} 0.0 0.0\nH {:.6} 0.0 0.0\nH {:.6} 0.9278 0.0\n",
                x,
                x + 0.9584,
                x - 0.24
            ));
        }
        let mol = Molecule::from_xyz_str(&s, 0.0).unwrap();
        let cell = Cell::orthorhombic(n as f64 * spacing * ang, 400.0, 400.0)
            .with_pbc([true, false, false]);
        let r = run_pm6_periodic(&mol, &params, &cell, &PeriodicOptions::default())
            .expect("periodic SCF");
        let mut e_isol = 0.0;
        let mut eheat = 0.0;
        for a in &mol.atoms {
            let e = params.element(a.z).unwrap();
            e_isol += e.e_isol;
            eheat += e.eheat_ev;
        }
        let dhf_per_water = (r.total_ev - e_isol + eheat) * crate::constants::EV_TO_KCAL / n as f64;
        let mopac = -54.263_03_f64;
        eprintln!(
            "periodic water chain: pm6-rs {dhf_per_water:.6} kcal/mol, MOPAC {mopac:.6}, \
             difference {:.4}",
            dhf_per_water - mopac
        );
        assert!(
            (dhf_per_water - mopac).abs() < 0.05,
            "periodic chain dHf {dhf_per_water:.6} vs MOPAC {mopac:.6} kcal/mol"
        );
    }
    /// A charged cell must run rather than fail, and its charges must sum to the
    /// requested cell charge.
    #[test]
    fn charged_cell_runs_and_conserves_charge() {
        let params = Pm6Parameters::standard().unwrap();
        let mol = water();
        let cell = Cell::cubic(40.0);
        let mut opts = PeriodicOptions::default();
        opts.scf.charge = 1.0;
        // Removing one electron from water leaves an odd count -> doublet.
        opts.scf.multiplicity = 2;
        let r = run_pm6_periodic(&mol, &params, &cell, &opts).expect("charged periodic SCF");
        let total: f64 = r.charges.iter().sum();
        assert!(
            (total - 1.0).abs() < 1.0e-6,
            "a +1 cell should carry net charge +1, got {total:.6}"
        );
        assert!(r.unrestricted, "an odd electron count must use UHF");
    }
}
