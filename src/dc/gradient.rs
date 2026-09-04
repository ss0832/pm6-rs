// SPDX-License-Identifier: GPL-3.0-or-later

//! Analytic gradient of a molecular divide-and-conquer calculation.
//!
//! # What the gradient has to be the derivative of
//!
//! Not the exact PM6 energy — the divide-and-conquer energy. Those differ by the
//! buffer truncation and the integral cutoff, and a gradient that pointed
//! downhill on the exact surface while the energy reported the approximate one
//! would make every optimisation and every trajectory inconsistent with itself.
//! So each term here is the derivative of the corresponding term in
//! [`super::run_pm6_dc`], truncation and all, and the test compares
//! against finite differences of that same energy.
//!
//! # The four terms
//!
//! ```text
//! E = ½Tr[P(H + F)]  +  E_core-core(near)  +  E_far  +  E_correction
//! ```
//!
//! * the electronic part is the fixed-density gradient over the **near** pair
//!   list, which is the periodic routine with no cell;
//! * the core–core part likewise, over the same neighbour list the energy used;
//! * the far field comes from the same multipole tree that produced the
//!   potential, so the force is the derivative of the potential that was
//!   actually applied rather than of the exact one it approximates;
//! * the corrections are unchanged from the molecular path.
//!
//! # Why the density's own response does not appear
//!
//! At a converged SCF the energy is stationary with respect to the density, so
//! `∂E/∂P · ∂P/∂R` vanishes and only the explicit position dependence survives.
//! Divide-and-conquer keeps that property: the subsystem solutions are the
//! stationary point of the same functional under the partitioning, and the
//! partition weights depend on geometry only through which atoms fall inside the
//! buffer — a discrete membership that does not change under an infinitesimal
//! displacement. The finite-difference test is what confirms this rather than
//! assumes it.

use crate::basis::Basis;
use crate::constants::PM6_EV;
use crate::error::Result;
use crate::math::Vec3;
use crate::params::Pm6Parameters;
use crate::pbc::hamiltonian::PeriodicPairs;
use crate::scf::Pm6Options;
use crate::system::Molecule;

use super::{farfield, run_pm6_dc, DcOptions, DcResult};

/// A divide-and-conquer gradient.
#[derive(Clone, Debug)]
pub struct DcGradient {
    pub scf: DcResult,
    /// `∂E/∂R` in eV/Bohr.
    pub gradient: Vec<Vec3>,
    /// `−∂E/∂R`, the force.
    pub forces: Vec<Vec3>,
    pub max_gradient: f64,
}

/// Analytic gradient of a molecular divide-and-conquer PM6 energy.
pub fn dc_gradient(
    molecule: &Molecule,
    params: &Pm6Parameters,
    options: &Pm6Options,
    dc: &DcOptions,
) -> Result<DcGradient> {
    let scf = run_pm6_dc(molecule, params, options, dc)?;
    dc_gradient_from_scf(molecule, params, options, dc, scf)
}

/// Gradient for an already-converged divide-and-conquer solution.
pub fn dc_gradient_from_scf(
    molecule: &Molecule,
    params: &Pm6Parameters,
    options: &Pm6Options,
    dc: &DcOptions,
    scf: DcResult,
) -> Result<DcGradient> {
    let basis = Basis::build(molecule, params)?;
    let pairs = PeriodicPairs::build(molecule, params, None, dc.integral_cutoff)?;
    let nat = molecule.atoms.len();

    // Electronic, at the converged density, over the near pairs only.
    let (mut gradient, _) = crate::pbc::gradient::electronic_gradient_and_virial(
        molecule,
        params,
        &basis,
        &scf.density,
        scf.spin_density.as_ref(),
        &pairs,
    )?;

    // Core-core, over the same neighbour list the energy summed.
    let (cc, _) = crate::pbc::gradient::core_core_gradient_and_virial(
        molecule,
        params,
        None,
        dc.integral_cutoff,
    )?;
    for (g, c) in gradient.iter_mut().zip(&cc) {
        *g += *c;
    }

    // Far field: the derivative of the monopole energy of the net charges beyond
    // the cutoff, from the same tree that supplied the potential.
    let positions: Vec<Vec3> = molecule.atoms.iter().map(|a| a.position).collect();
    let ff = farfield::far_field(
        &positions,
        &scf.charges,
        dc.far_field_theta,
        dc.integral_cutoff,
    );
    for (g, f) in gradient.iter_mut().zip(&ff.gradient) {
        *g += *f * PM6_EV;
    }

    // Corrections (D3 / H4 / X), unchanged from the molecular path.
    crate::gradient::add_correction_gradient(molecule, options.correction_options(), &mut gradient);

    // External field: `−q_A F`, exactly as the dense path. `scf.charges` are the DC net charges,
    // so the term is consistent with the density that produced them.
    if let Some(f) = options.electric_field {
        for (g, d) in gradient
            .iter_mut()
            .zip(crate::dipole::field_gradient(&scf.charges, f))
        {
            *g += d;
        }
    }

    let forces: Vec<Vec3> = gradient.iter().map(|g| *g * -1.0).collect();
    let max_gradient = gradient
        .iter()
        .fold(0.0_f64, |m, g| m.max(g.norm()))
        .max(0.0);
    debug_assert_eq!(gradient.len(), nat);

    Ok(DcGradient {
        scf,
        gradient,
        forces,
        max_gradient,
    })
}
