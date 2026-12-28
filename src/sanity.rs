// SPDX-License-Identifier: GPL-3.0-or-later

//! Physical validity checks, deliberately **outside** the solvers.
//!
//! # Why this is a separate layer
//!
//! A solver knows whether its own iteration converged. It does not know whether the fixed point
//! it converged to describes a real system, and those are different questions — a converged
//! answer to the wrong equations is still converged.
//!
//! This release supplied the demonstration. The k-point SCF used plain damped mixing, and on a
//! cell too small for its k-mesh it simply never settled, so the caller got an error. Giving it a
//! Pulay mixer made it converge — on a 3 Å FH cell, to **−3777.7 eV against a true −485.2 eV**.
//! An improvement to the *numerics* removed the only thing standing between a caller and a
//! meaningless number, because the check was a side effect of a failure rather than a check.
//!
//! Anything that lives inside a solver is at risk of that. So these checks take a finished result
//! as data and are run by the API boundary, not by the code that produced it.
//!
//! # Two tiers, with different epistemic status
//!
//! Conflating them would be the main way to make this layer useless — either by crying wolf on a
//! heuristic or by dismissing a real contradiction as a threshold that needs tuning.
//!
//! * [`Severity::Violation`] — an **exact identity** is broken. `tr(P)` must equal the electron
//!   count; the Mulliken charges must sum to the total charge; an atom's population must lie
//!   between zero and twice its orbital count. These cannot fail on a physically odd system.
//!   They fail when something is wrong with the code, and they carry no tunable threshold.
//! * [`Severity::Suspicion`] — a **bounded physical quantity** is far outside its plausible
//!   range. These have thresholds, so they are reported rather than fatal by default.
//!
//! The measured pathology above is instructive about which is which: in that FH cell `tr(P)` was
//! `8.000000`, the charges summed to `1e-15`, and every occupation was in `[0, 1]`. **Every exact
//! identity held.** What screamed was the band structure — the deepest level at `−864.9 eV`
//! against `−41.5 eV` converged. So the tier that catches this class of failure is the second
//! one, and pretending otherwise would leave the layer unable to catch the thing it exists for.
//!
//! # The one threshold, and where it comes from
//!
//! The orbital-energy window is **derived from the parameter set actually in use** rather than
//! written down. PM6 is a valence-only minimal-basis method: the one-centre energies `U_ss`,
//! `U_pp`, `U_dd` set the scale of every diagonal Fock element, and chemistry moves valence
//! levels by tens of eV, not hundreds. So the floor is
//!
//! ```text
//! min over elements present of U − margin
//! ```
//!
//! and the only free number is the margin, which is stated, generous, and configurable. For a
//! cell containing fluorine that puts the floor near `−290 eV`: far below any real PM6 orbital,
//! far above the `−865 eV` the pathology produced.
//!
//! # What this layer cannot do
//!
//! It cannot certify a result. A quantity inside its bounds has failed to be caught, which is not
//! the same as being right — the closed-shell exchange expression used for open-shell periodic
//! gradients in 0.2.0 produced energies, charges and orbital energies that are all perfectly
//! ordinary. For that class, [`verify_gradient_directional`] is the tool: it differences the
//! *energy*, which shares no code with the gradient past the density.

use crate::basis::Basis;
use crate::error::{Pm6Error, Result};
use crate::linalg::Matrix;
use crate::params::Pm6Parameters;
use crate::system::Molecule;

/// How much confidence a finding carries.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Severity {
    /// An exact identity is broken. There is no threshold to tune and no physically odd system
    /// that produces this: something is wrong with the code.
    Violation,
    /// A bounded physical quantity is far outside its plausible range. Carries a threshold, so it
    /// is reported rather than fatal unless the caller asks otherwise.
    Suspicion,
}

/// One thing the checks noticed.
#[derive(Clone, Debug)]
pub struct Finding {
    /// Stable identifier, so callers can filter without parsing prose.
    pub check: &'static str,
    pub severity: Severity,
    /// What was seen, with the numbers in it.
    pub detail: String,
}

/// The result of running the checks.
#[derive(Clone, Debug, Default)]
pub struct SanityReport {
    pub findings: Vec<Finding>,
}

impl SanityReport {
    /// What divide-and-conquer cannot tell of a system that it cut into parts.
    pub fn note_divided(&mut self) {
        self.push(
            "divided_state",
            Severity::Suspicion,
            "divide-and-conquer does not search for the ground state. Stretched bonds, radicals \
             and ions can end in a higher one, electron volts too high, and a metal can pass \
             for an insulator: check such a system against the full SCF"
                .to_string(),
        );
    }

    /// Whether the closed shells of a cell of separate molecules can be their state.
    pub fn check_shared_electrons(
        &mut self,
        molecule: &Molecule,
        params: &Pm6Parameters,
        cell: &crate::pbc::Cell,
        options: &crate::pbc::kscf::KpointOptions,
        result: &crate::pbc::kscf::KpointResult,
    ) -> Result<()> {
        // A partly filled band is what a metal has. In a cell of separate molecules it is a radical
        // without its multiplicity, or a level such as that of O2 that closed shells have to share.
        let electrons: f64 = molecule
            .atoms
            .iter()
            .map(|a| params.element(a.z).map(|e| e.core_charge))
            .sum::<Result<f64>>()?
            - crate::scf::charge_and_multiplicity(molecule, &options.scf)?.0;
        let separate = (options.smearing.width() <= 0.02
            && crate::pbc::kpoints::whole_molecules(molecule, cell).is_some())
        .then(|| (0.5 * electrons.round()).fract() > 0.25);
        match separate {
            Some(true) if !result.unrestricted => self.push(
                "odd_electrons",
                Severity::Suspicion,
                "no bonds lead from cell to cell, and the cell has an odd number of electrons in \
             closed shells. Unless it is a metal, it holds a radical, and this state is electron \
             volts too high: give the multiplicity, and compare the energies if in doubt"
                    .to_string(),
            ),
            Some(false)
                if !result.unrestricted
                    && !result.band_gap_ev.is_some_and(|gap| gap >= 1.0e-3)
                    && electrons > 0.0 =>
            {
                self.push(
                "shared_level",
                Severity::Suspicion,
                "the cell holds separate molecules in closed shells, and yet they share electrons \
                 between levels, as singlet O2 can: that is electron volts above the state of the \
                 molecules. Try a triplet, another k-mesh or a larger cell"
                    .to_string(),
            );
            }
            _ => {}
        }
        Ok(())
    }

    fn push(&mut self, check: &'static str, severity: Severity, detail: String) {
        self.findings.push(Finding {
            check,
            severity,
            detail,
        });
    }

    /// Nothing was noticed at all.
    pub fn is_clean(&self) -> bool {
        self.findings.is_empty()
    }

    /// Findings that break an exact identity.
    pub fn violations(&self) -> impl Iterator<Item = &Finding> {
        self.findings
            .iter()
            .filter(|f| f.severity == Severity::Violation)
    }

    /// Findings that only exceed a threshold.
    pub fn suspicions(&self) -> impl Iterator<Item = &Finding> {
        self.findings
            .iter()
            .filter(|f| f.severity == Severity::Suspicion)
    }

    /// `Err` if any exact identity is broken; suspicions pass.
    ///
    /// This is the default escalation, and the asymmetry is deliberate: a broken identity is a
    /// bug and should stop the caller, while a threshold is a judgement the caller may disagree
    /// with on a system we did not anticipate.
    pub fn into_result(self) -> Result<Self> {
        if self.violations().next().is_some() {
            return Err(Pm6Error::InvalidInput(format!(
                "the result breaks an exact identity, so it is wrong rather than unusual:\n{}",
                self.describe()
            )));
        }
        Ok(self)
    }

    /// `Err` on **any** finding, suspicions included — for a caller who would rather stop than
    /// look at a number that is probably meaningless.
    pub fn into_strict_result(self) -> Result<Self> {
        if !self.is_clean() {
            return Err(Pm6Error::InvalidInput(format!(
                "physical validity checks did not pass:\n{}",
                self.describe()
            )));
        }
        Ok(self)
    }

    /// Every finding, one per line.
    pub fn describe(&self) -> String {
        self.findings
            .iter()
            .map(|f| {
                let tag = match f.severity {
                    Severity::Violation => "violation",
                    Severity::Suspicion => "suspicion",
                };
                format!("  [{tag}] {}: {}", f.check, f.detail)
            })
            .collect::<Vec<_>>()
            .join("\n")
    }
}

/// Thresholds for the checks that have one.
#[derive(Clone, Copy, Debug)]
pub struct SanityLimits {
    /// How far below the deepest `U` parameter of the elements present an orbital energy may lie
    /// before it is reported (eV).
    ///
    /// Generous by any chemical standard: PM6 valence levels move by tens of eV under bonding,
    /// and this allows hundreds. It is here to catch a Hamiltonian that has lost its scale
    /// entirely, not to police chemistry.
    pub orbital_margin_ev: f64,
    /// Tolerance on the exact identities, in the units of whatever is being compared.
    ///
    /// Not zero, because these are floating-point sums over `O(N²)` terms; loose enough that
    /// round-off never trips it and tight enough that nothing real hides under it.
    pub identity_tolerance: f64,
    /// Below this separation (Bohr) two atoms are reported as effectively coincident.
    ///
    /// Set well under the shortest real bond — H₂ at 1.40 Bohr — so it fires on duplicated atoms
    /// and collapsed optimizer steps and not on chemistry.
    ///
    /// It deliberately does **not** try to catch a unit mix-up. Ångström read as Bohr shrinks
    /// every distance by only 1.89, so the H₂ bond would land at 0.74 Bohr; a threshold high
    /// enough to flag that is high enough to flag real short bonds, and the two cases are not
    /// separable by pair distance alone. A check that claimed otherwise would be worse than none.
    pub min_separation_bohr: f64,
}

impl Default for SanityLimits {
    fn default() -> Self {
        Self {
            orbital_margin_ev: 150.0,
            identity_tolerance: 1.0e-6,
            min_separation_bohr: 0.4,
        }
    }
}

/// The orbital-energy window implied by the elements present, in eV.
///
/// Returns `(floor, ceiling)`. Derived rather than declared: `U_ss`, `U_pp` and `U_dd` are the
/// one-centre energies that set the scale of every diagonal Fock element in a valence-only
/// minimal basis, so an orbital hundreds of eV below the deepest of them is not a strongly bound
/// electron — it is a Hamiltonian that has lost its scale.
fn orbital_window(
    molecule: &Molecule,
    params: &Pm6Parameters,
    limits: &SanityLimits,
) -> Result<(f64, f64)> {
    let mut deepest = 0.0_f64;
    for atom in &molecule.atoms {
        let e = params.element(atom.z)?;
        for u in [e.u_ss, e.u_pp, e.u_dd] {
            // `u_dd` is zero for an element without d orbitals, which must not be mistaken for a
            // shallow level; only genuinely negative entries participate.
            if u < deepest {
                deepest = u;
            }
        }
    }
    Ok((deepest - limits.orbital_margin_ev, limits.orbital_margin_ev))
}

/// Checks that apply to any converged density, periodic or molecular.
///
/// `occupancy` is the electrons a filled orbital holds — 2 closed shell, 1 per spin channel.
#[allow(clippy::too_many_arguments)]
fn check_common(
    report: &mut SanityReport,
    molecule: &Molecule,
    params: &Pm6Parameters,
    basis: &Basis,
    density: &Matrix,
    charges: &[f64],
    total_charge: f64,
    orbital_energies: &[f64],
    occupations: &[f64],
    occupancy: f64,
    limits: &SanityLimits,
) -> Result<()> {
    // --- exact identities -----------------------------------------------------------------

    // `tr(P)` is the electron count. This is a definition, not an approximation.
    let mut z_total = 0.0;
    for atom in &molecule.atoms {
        z_total += params.element(atom.z)?.core_charge;
    }
    let n_elec = z_total - total_charge;
    let trace: f64 = (0..density.rows.min(density.cols))
        .map(|i| density[(i, i)])
        .sum();
    if (trace - n_elec).abs() > limits.identity_tolerance.max(1.0e-8 * n_elec.abs()) {
        report.push(
            "density_trace",
            Severity::Violation,
            format!("tr(P) = {trace:.9} but the system holds {n_elec} electrons"),
        );
    }

    // The density matrix is a representation of an observable and must be symmetric.
    let mut asym = 0.0_f64;
    for i in 0..density.rows {
        for j in 0..i {
            asym = asym.max((density[(i, j)] - density[(j, i)]).abs());
        }
    }
    if asym > limits.identity_tolerance {
        report.push(
            "density_symmetry",
            Severity::Violation,
            format!("the density matrix is asymmetric by {asym:.3e}"),
        );
    }

    // Mulliken charges partition the same electrons, so they sum to the total charge.
    let charge_sum: f64 = charges.iter().sum();
    if (charge_sum - total_charge).abs() > limits.identity_tolerance {
        report.push(
            "charge_sum",
            Severity::Violation,
            format!(
                "the atomic charges sum to {charge_sum:.9}, not the system charge {total_charge}"
            ),
        );
    }

    // An atom's population lies between zero and twice its orbital count — it cannot hold
    // negative electrons, and it cannot hold more than its minimal basis has room for. Both
    // bounds are exact, so a charge outside them is not an unusual oxidation state.
    for (ia, atom) in molecule.atoms.iter().enumerate() {
        let core = params.element(atom.z)?.core_charge;
        let norb = basis.atom_norb[ia] as f64;
        let population = core - charges[ia];
        if population < -limits.identity_tolerance
            || population > 2.0 * norb + limits.identity_tolerance
        {
            report.push(
                "atomic_population",
                Severity::Violation,
                format!(
                    "atom {ia} (Z = {}) carries {population:.6} electrons, outside the \
                     [0, {}] its {norb}-orbital minimal basis allows",
                    atom.z,
                    2.0 * norb
                ),
            );
        }
    }

    // Occupations are bounded by construction; a value outside means the filling is wrong.
    for (i, f) in occupations.iter().enumerate() {
        if !f.is_finite() || *f < -1.0e-9 || *f > occupancy + 1.0e-9 {
            report.push(
                "occupation_bounds",
                Severity::Violation,
                format!("occupation {i} is {f}, outside [0, {occupancy}]"),
            );
            break;
        }
    }

    if !trace.is_finite() {
        report.push(
            "finite_density",
            Severity::Violation,
            "the density matrix contains non-finite entries".to_string(),
        );
    }

    // --- bounded physical quantities ------------------------------------------------------

    let (floor, ceiling) = orbital_window(molecule, params, limits)?;
    let mut lowest = f64::INFINITY;
    let mut highest = f64::NEG_INFINITY;
    for e in orbital_energies {
        if !e.is_finite() {
            report.push(
                "finite_orbitals",
                Severity::Violation,
                "an orbital energy is not finite".to_string(),
            );
            break;
        }
        lowest = lowest.min(*e);
        highest = highest.max(*e);
    }
    if lowest.is_finite() && lowest < floor {
        report.push(
            "orbital_scale",
            Severity::Suspicion,
            format!(
                "the deepest orbital is at {lowest:.1} eV, below the {floor:.1} eV floor implied \
                 by the one-centre parameters of the elements present. PM6 is a valence-only \
                 minimal-basis method: a level this deep is not a strongly bound electron but a \
                 Hamiltonian that has lost its scale — most often because a periodic image lies \
                 inside the integral cutoff, so an atom is interacting with itself"
            ),
        );
    }
    if highest.is_finite() && highest > ceiling {
        report.push(
            "orbital_scale",
            Severity::Suspicion,
            format!("the highest orbital is at {highest:.1} eV, above a {ceiling:.1} eV ceiling"),
        );
    }

    Ok(())
}

/// Geometry checks that need no solution at all.
///
/// Run first, because a coincident pair makes everything downstream meaningless — the two-centre
/// integrals diverge — and because it costs nothing to find out before an SCF rather than after.
pub fn check_geometry(molecule: &Molecule, limits: &SanityLimits) -> SanityReport {
    let mut report = SanityReport::default();
    let n = molecule.atoms.len();
    for i in 0..n {
        for j in (i + 1)..n {
            let d = (molecule.atoms[i].position - molecule.atoms[j].position).norm();
            if !d.is_finite() {
                report.push(
                    "finite_geometry",
                    Severity::Violation,
                    format!("the separation of atoms {i} and {j} is not finite"),
                );
            } else if d < limits.min_separation_bohr {
                report.push(
                    "atom_separation",
                    Severity::Suspicion,
                    format!(
                        "atoms {i} and {j} are {d:.4} Bohr ({:.4} Å) apart, far inside the \
                         shortest real bond (H₂ at 1.40 Bohr). Usually a duplicated atom or an \
                         optimizer step that collapsed",
                        d * crate::constants::PM6_A0
                    ),
                );
            }
        }
    }
    report
}

/// Check a converged molecular SCF result.
pub fn check_molecular(
    molecule: &Molecule,
    params: &Pm6Parameters,
    options: &crate::scf::Pm6Options,
    result: &crate::scf::Pm6Result,
    limits: &SanityLimits,
) -> Result<SanityReport> {
    let mut report = check_geometry(molecule, limits);
    let basis = Basis::build(molecule, params)?;

    for (name, value) in [
        ("electronic_ev", result.electronic_ev),
        ("core_ev", result.core_ev),
        ("total_ev", result.total_ev),
        ("heat_of_formation_kcal", result.heat_of_formation_kcal),
    ] {
        if !value.is_finite() {
            report.push(
                "finite_energy",
                Severity::Violation,
                format!("{name} is {value}"),
            );
        }
    }

    // Occupations are implicit in the molecular path: the first `n_occ` orbitals are filled.
    let occupancy = if result.unrestricted { 1.0 } else { 2.0 };
    let occupations: Vec<f64> = (0..result.mo_energies.len())
        .map(|i| if i < result.n_occ { occupancy } else { 0.0 })
        .collect();

    let mut orbitals = result.mo_energies.clone();
    if let Some(beta) = &result.beta {
        orbitals.extend_from_slice(&beta.mo_energies);
    }

    check_common(
        &mut report,
        molecule,
        params,
        &basis,
        &result.density,
        &result.charges,
        crate::scf::charge_and_multiplicity(molecule, options)?.0,
        &orbitals,
        &occupations,
        occupancy,
        limits,
    )?;

    // The frontier orbitals of one spin are ordered, but for a few converged states that no change
    // of the filling lowers (Zn and Cd anions among them). Across the spins there is no such rule: the
    // multiplicity fixes how many electrons each holds, whatever the levels of the other.
    for (spin, homo, lumo) in [
        ("alpha", result.homo_alpha_ev, result.lumo_alpha_ev),
        ("beta", result.homo_beta_ev, result.lumo_beta_ev),
    ] {
        let (Some(homo), Some(lumo)) = (homo, lumo) else {
            continue;
        };
        if lumo < homo - limits.identity_tolerance {
            report.push(
                "frontier_order",
                Severity::Suspicion,
                format!("the {spin} LUMO {lumo:.6} eV lies below the HOMO {homo:.6} eV"),
            );
        }
    }

    Ok(report)
}

/// Check a converged k-point periodic SCF result.
pub fn check_periodic(
    molecule: &Molecule,
    params: &Pm6Parameters,
    options: &crate::pbc::kscf::KpointOptions,
    result: &crate::pbc::kscf::KpointResult,
    limits: &SanityLimits,
) -> Result<SanityReport> {
    let mut report = check_geometry(molecule, limits);
    let basis = Basis::build(molecule, params)?;

    for (name, value) in [
        ("electronic_ev", result.electronic_ev),
        ("core_ev", result.core_ev),
        ("long_range_ev", result.long_range_ev),
        ("total_ev", result.total_ev),
        ("energy_per_atom_ev", result.energy_per_atom_ev),
    ] {
        if !value.is_finite() {
            report.push(
                "finite_energy",
                Severity::Violation,
                format!("{name} is {value}"),
            );
        }
    }

    let occupancy = if result.unrestricted { 1.0 } else { 2.0 };
    let bands: Vec<f64> = result.bands.iter().flatten().copied().collect();
    let occupations: Vec<f64> = result.occupations.iter().flatten().copied().collect();

    check_common(
        &mut report,
        molecule,
        params,
        &basis,
        &result.density,
        &result.charges,
        crate::scf::charge_and_multiplicity(molecule, &options.scf)?.0,
        &bands,
        &occupations,
        1.0,
        limits,
    )?;
    let _ = occupancy;

    Ok(report)
}

/// Is the analytic gradient the derivative of the energy? Two extra energy evaluations, whatever
/// the system size.
///
/// # Why a *directional* check
///
/// The failure this is for does not announce itself. The closed-shell exchange expression that
/// 0.2.0 used for every periodic gradient produced energies, charges and orbital energies that
/// were all entirely ordinary — no identity broken, no quantity out of range — and the gradient
/// itself was smooth and pointed downhill. Nothing above catches it. What catches it is
/// differencing the **energy**, whose code path shares nothing with the gradient past the density.
///
/// Doing that per degree of freedom costs `6N` energy evaluations and nobody runs it. Along a
/// single direction it costs **two**, independent of `N`, and a bug that survives a random
/// direction has to be orthogonal to it — which a systematically wrong term is not.
///
/// `direction` need not be normalised. The comparison is `g·d` against `dE/dλ` along `d`.
pub fn verify_gradient_directional(
    gradient: &[crate::math::Vec3],
    direction: &[crate::math::Vec3],
    energy_at: impl Fn(&[crate::math::Vec3]) -> Result<f64>,
    step: f64,
    displacements: &[crate::math::Vec3],
) -> Result<(f64, f64)> {
    let mut analytic = 0.0;
    for (g, d) in gradient.iter().zip(direction) {
        analytic += g.dot(*d);
    }
    let shifted = |s: f64| -> Result<f64> {
        let moved: Vec<crate::math::Vec3> = displacements
            .iter()
            .zip(direction)
            .map(|(p, d)| *p + *d * s)
            .collect();
        energy_at(&moved)
    };
    let numeric = (shifted(step)? - shifted(-step)?) / (2.0 * step);
    Ok((analytic, numeric))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn water() -> Molecule {
        Molecule::from_xyz_str(
            "3\nwater\nO 0.0000 0.0000 0.1173\nH 0.0000 0.7572 -0.4692\n\
             H 0.0000 -0.7572 -0.4692\n",
            0.0,
        )
        .unwrap()
    }

    /// An ordinary molecule passes everything.
    ///
    /// Worth its own test: a check layer that fires on healthy input is worse than none, because
    /// people learn to ignore it.
    #[test]
    fn a_healthy_molecule_is_clean() {
        let params = Pm6Parameters::standard().unwrap();
        let mol = water();
        let options = crate::scf::Pm6Options::default();
        let r = crate::scf::run_pm6(&mol, &params, &options).unwrap();
        let report =
            check_molecular(&mol, &params, &options, &r, &SanityLimits::default()).unwrap();
        assert!(
            report.is_clean(),
            "a converged water molecule should raise nothing:\n{}",
            report.describe()
        );
    }

    /// A duplicated atom is caught before anything is solved.
    #[test]
    fn coincident_atoms_are_caught() {
        let mut mol = water();
        // The same hydrogen listed twice — an ordinary copy-paste error in an XYZ file, and one
        // that makes the two-centre integrals diverge rather than merely being odd.
        mol.atoms[2].position = mol.atoms[1].position;
        let report = check_geometry(&mol, &SanityLimits::default());
        assert!(
            report.suspicions().any(|f| f.check == "atom_separation"),
            "coincident atoms should be reported:\n{}",
            report.describe()
        );
    }

    /// A real short bond is **not** reported.
    ///
    /// The companion to the test above, and the more important of the two: a check that fires on
    /// healthy input trains people to ignore it. H₂ at its equilibrium 1.40 Bohr is the shortest
    /// bond there is, so if anything real trips this threshold it is this.
    #[test]
    fn the_shortest_real_bond_is_not_reported() {
        let h2 = Molecule::from_xyz_str("2\nh2\nH 0.0 0.0 0.0\nH 0.74 0.0 0.0\n", 0.0).unwrap();
        let report = check_geometry(&h2, &SanityLimits::default());
        assert!(
            report.is_clean(),
            "H2 at equilibrium must not be flagged:\n{}",
            report.describe()
        );
    }

    /// The orbital window comes from the elements present, not from a constant.
    #[test]
    fn the_orbital_window_follows_the_elements() {
        let params = Pm6Parameters::standard().unwrap();
        let limits = SanityLimits::default();
        let h2 = Molecule::from_xyz_str("2\nh2\nH 0.0 0.0 0.0\nH 0.74 0.0 0.0\n", 0.0).unwrap();
        let hf = Molecule::from_xyz_str("2\nhf\nF 0.0 0.0 0.0\nH 0.95 0.0 0.0\n", 0.0).unwrap();
        let (h_floor, _) = orbital_window(&h2, &params, &limits).unwrap();
        let (f_floor, _) = orbital_window(&hf, &params, &limits).unwrap();
        eprintln!("H2 floor {h_floor:.1} eV, HF floor {f_floor:.1} eV");
        assert!(
            f_floor < h_floor,
            "fluorine's one-centre energies are deeper than hydrogen's, so its floor must be \
             lower: got {f_floor:.1} vs {h_floor:.1} eV"
        );
    }

    /// **The case this layer exists for.** The known-meaningless solution is reported, and the
    /// converged one is not.
    ///
    /// The FH cell at 3 Å with a Γ-only mesh converges — since the k-point SCF gained a Pulay
    /// mixer — to −3777.7 eV against a true −485.2 eV. It is refused at the sampling check, so
    /// this test reaches it through the override, which is exactly the path a caller who insisted
    /// would take.
    ///
    /// Note what does *not* fire: `tr(P)` is 8.000000, the charges sum to 1e-15 and every
    /// occupation is in range. Every exact identity holds. If this layer had only the first tier
    /// it would pass this result without comment.
    #[test]
    fn the_known_pathology_is_reported_and_the_converged_answer_is_not() {
        use crate::pbc::kpoints::KMesh;
        use crate::pbc::kscf::{run_pm6_kpoints, KpointOptions, Smearing};
        use crate::pbc::Cell;

        let params = Pm6Parameters::standard().unwrap();
        let mol = Molecule::from_xyz_str("2\nfh\nF 0.0 0.0 0.0\nH 0.95 0.0 0.0\n", 0.0).unwrap();
        let ang = 1.0 / crate::constants::PM6_A0;
        let cell = Cell::orthorhombic(3.0 * ang, 3.0 * ang, 3.0 * ang);
        let limits = SanityLimits::default();

        let run = |grid: [usize; 3]| {
            let mut o = KpointOptions::new(KMesh::monkhorst_pack(&cell, grid, true));
            o.smearing = Smearing::FermiDirac { width_ev: 0.2 };
            o.allow_undersampled_cell = true;
            let r = run_pm6_kpoints(&mol, &params, &cell, &o).unwrap();
            let report = check_periodic(&mol, &params, &o, &r, &limits).unwrap();
            (r.total_ev, report)
        };

        let (bad_energy, bad) = run([1, 1, 1]);
        eprintln!("Gamma-only: {bad_energy:.1} eV\n{}", bad.describe());
        assert!(
            bad.suspicions().any(|f| f.check == "orbital_scale"),
            "the Gamma-only solution at {bad_energy:.1} eV must be reported:\n{}",
            bad.describe()
        );
        assert!(
            bad.violations().next().is_none(),
            "it breaks no exact identity — that is the point, and if it did the tiers would be \
             mislabelled:\n{}",
            bad.describe()
        );

        let (good_energy, good) = run([8, 8, 8]);
        eprintln!("8x8x8: {good_energy:.1} eV");
        assert!(
            good.is_clean(),
            "the converged solution at {good_energy:.1} eV must pass:\n{}",
            good.describe()
        );
    }

    /// A broken identity is a violation; a merely odd number is not.
    #[test]
    fn the_two_tiers_are_kept_apart() {
        let mut report = SanityReport::default();
        report.push("x", Severity::Suspicion, "odd".into());
        assert!(
            report.clone().into_result().is_ok(),
            "a suspicion must pass"
        );
        assert!(
            report.clone().into_strict_result().is_err(),
            "strict mode must stop on a suspicion"
        );
        report.push("y", Severity::Violation, "broken".into());
        assert!(
            report.into_result().is_err(),
            "a violation must stop the caller"
        );
    }
}
