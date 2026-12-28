// SPDX-License-Identifier: GPL-3.0-or-later

//! PM6 core-core repulsion.
//!
//! The PM6 core term is *not* the AM1 per-atom exponential/Gaussian form.
//! MOPAC's `ccrep.F90` instead scales the screened monopole interaction with
//! the fitted pair parameters `alpb` and `xfac`.  In particular, using the
//! AM1 expression here changes a water energy by hundreds of eV even while the
//! SCF density and orbital energies remain correct.  This module mirrors the
//! PM6 branch of `ccrep.F90`, including the H-C/H-N/H-O and C-C exceptions.

use crate::constants::{PM6_A0, PM6_EV};
use crate::dual::{Dual, Scalar};
use crate::error::Result;
use crate::math::Vec3;
use crate::params::{Pm6Element, Pm6Parameters};
use crate::system::Molecule;

/// PM6 core-core energy in eV.
pub fn core_core_energy(molecule: &Molecule, params: &Pm6Parameters) -> Result<f64> {
    use rayon::prelude::*;
    let nat = molecule.atoms.len();
    let pairs: Vec<(usize, usize)> = (0..nat)
        .flat_map(|i| ((i + 1)..nat).map(move |j| (i, j)))
        .collect();
    // Collected in pair order and summed serially rather than reduced in parallel: a parallel
    // sum associates according to how the work was scheduled, so the total would move in its
    // last bits from run to run. This energy is compared against MOPAC to 1e-8 kcal/mol.
    let terms = pairs
        .into_par_iter()
        .map(|(i, j)| {
            pair_core_energy(
                molecule.atoms[i].z,
                molecule.atoms[j].z,
                molecule.atoms[i].position,
                molecule.atoms[j].position,
                params,
            )
        })
        .collect::<Result<Vec<f64>>>()?;
    Ok(terms.into_iter().sum())
}

/// Analytic Cartesian gradient of the PM6 core-core energy (eV/Bohr).
///
/// The same generic scalar kernel used by the Hessian is seeded on the radial
/// distance, ensuring that energy, gradient, and second derivatives cannot
/// drift apart when PM6's pair formula changes.
pub fn core_core_gradient(molecule: &Molecule, params: &Pm6Parameters) -> Result<Vec<Vec3>> {
    use rayon::prelude::*;
    let nat = molecule.atoms.len();
    let pairs: Vec<(usize, usize)> = (0..nat)
        .flat_map(|i| ((i + 1)..nat).map(move |j| (i, j)))
        .collect();
    let contributions = pairs
        .into_par_iter()
        .map(|(i, j)| -> Result<(usize, usize, Vec3)> {
            let zi = molecule.atoms[i].z;
            let zj = molecule.atoms[j].z;
            let ei = params.element(zi)?;
            let ej = params.element(zj)?;
            let d = molecule.atoms[j].position - molecule.atoms[i].position;
            let r = d.norm();
            let e = pair_core_energy_scalar::<Dual>(params, ei, ej, zi, zj, Dual::var(r, 0));
            let unit = d / r;
            Ok((i, j, unit * (-e.d[0])))
        })
        .collect::<Result<Vec<_>>>()?;

    let mut grad = vec![Vec3::zero(); nat];
    for (i, j, gi) in contributions {
        grad[i] += gi;
        grad[j] -= gi;
    }
    Ok(grad)
}

/// PM6 core-core pair energy as a generic scalar of the distance in Bohr.
///
/// `S = f64` evaluates the energy; `S = Dual` and `S = Dual2` provide exact
/// first and second derivatives of the identical expression.  The branch on
/// whether a pair is parametrized is fixed by atomic numbers and therefore
/// does not compromise differentiation with respect to nuclear coordinates.
pub fn pair_core_energy_scalar<S: Scalar>(
    params: &Pm6Parameters,
    ei: &Pm6Element,
    ej: &Pm6Element,
    zi: u8,
    zj: u8,
    r: S,
) -> S {
    let s = r * PM6_A0; // Angstrom, as in MOPAC ccrep.F90
                        // `po[9]`, the additive term of the core: `rho0` but for the few metals that have their own.
    let rho = ei.po[9] + ej.po[9];
    let gab = (r * r + rho * rho).sqrt().recip() * PM6_EV;
    let zz = ei.core_charge * ej.core_charge;
    let key = (zi.max(zj), zi.min(zj));
    // MOPAC zeroes alpb/xfac for every pair involving a sparkle (switch.F90:
    // `alpb(:,sparkle)=0`, `xfac(:,sparkle)=0`), so a sparkle pair always takes
    // the unparametrized fallback plus the sparkle's own core-core gaussians —
    // never the parametrized alpb/xfac branch, even though those values exist in
    // the source parameter file.
    let is_sparkle_pair = ei.n_orb == 0 || ej.n_orb == 0;
    let pair = if is_sparkle_pair {
        None
    } else {
        params
            .pair
            .get(&key)
            .copied()
            .filter(|p| p.x.abs() > 1.0e-5)
    };

    let (lo, hi) = (zi.min(zj), zi.max(zj));
    let mut enuc = if let Some(pair) = pair {
        // MOPAC ccrep.F90 PM6 branch. abond = alpb, floored to 1.2 when absent.
        let abond = if pair.alpha < 1.0e-6 { 1.2 } else { pair.alpha };
        // Default: 1 + 2 x_ij exp[-alpha_ij (R + 0.0003 R^6)].
        let mut scale = S::cst(1.0) + ((s + s.powi(6) * 0.0003) * -abond).exp() * (2.0 * pair.x);
        // Special handling codes (ccrep.F90:87-121).
        match (lo, hi) {
            // C-H, N-H, O-H: slower R^2 damping (the O-H par3 term is 0 for PM6).
            (1, 6) | (1, 7) | (1, 8) => {
                scale = S::cst(1.0) + (s.powi(2) * -abond).exp() * (2.0 * pair.x);
            }
            // C-C triple-bond HoF correction, v_par6(1:2) = par1,par2.
            (6, 6) => {
                scale = scale + (s * -params.v_par(2)).exp() * params.v_par(1);
            }
            // Si-O weak long-range correction.
            (8, 14) => {
                let d = s - 2.9;
                scale = scale - (d * d * -1.0).exp() * 0.7e-3;
            }
            _ => {}
        }
        gab * scale * zz
    } else {
        // MOPAC generic PM6 fallback for an unparameterized pair
        // (ccrep.F90:156-183): enuclr = |scale*enuc| + enuc.
        let is_lanthanide = (57..=71).contains(&zi) || (57..=71).contains(&zj);
        // 3.0, **not** the sparkle's own `alp`.
        //
        // `alp` is in the sparkle parameter file and differs element by element (La 2.0955,
        // Gd 2.1346), so using it here looks like the obvious fix for the lanthanide rows of
        // the oracle. It is not: substituted in, GdF₃ moves from 2.8 kcal/mol off MOPAC to
        // **891**, and every other sparkle by a comparable amount. Whatever MOPAC does with
        // `alp`, it is not the decay rate of this term, and the constant reproduces the
        // core-core exactly. The residual sparkle disagreement is electronic — see the
        // lanthanide group in `tests/mopac_oracle.rs`.
        let rate = if is_lanthanide { 3.0 } else { 2.18 };
        let scale = (s * -rate).exp() * 10.0;
        gab * (scale + 1.0) * zz
    };

    // PM6 VdW gaussian (MOPAC ccrep.F90:189-192): the FIRST gaussian of each
    // atom, applied for every pair (`guess(ni,1)`/`guess(nj,1)`).
    for &(k, l, m) in ei.gauss.iter().take(1).chain(ej.gauss.iter().take(1)) {
        let d = s - m;
        enuc = enuc + (d * d * (-l)).exp() * (zz * k) / s;
    }
    // Unparametrized/sparkle pairs (abond == 0) additionally run MOPAC's
    // `do ig=1,4` gaussian loop over ALL of each atom's gaussians
    // (ccrep.F90:234-244). Combined with the VdW term above this counts the
    // index-1 gaussian twice and higher indices once — reproducing the sparkle
    // core-core (two-gaussian lanthanides) exactly. Regular parametrized pairs
    // (abond != 0) skip this (`i=0`), keeping only the single VdW gaussian.
    if pair.is_none() {
        for &(k, l, m) in ei.gauss.iter().chain(ej.gauss.iter()) {
            let d = s - m;
            enuc = enuc + (d * d * (-l)).exp() * (zz * k) / s;
        }
    }

    // Very-short-range unpolarizable-core wall (negligible at normal bonds).
    let ax = s / (f64::powf(zi as f64, 0.3333) + f64::powf(zj as f64, 0.3333));
    if ax.val() < 3.0 {
        enuc = enuc + S::cst(1.0e-8) / ax.powi(12);
    }
    enuc
}

/// Settings for the periodic monopole electrostatics.
#[derive(Clone, Copy, Debug)]
pub struct PeriodicElectrostatics {
    pub ewald: crate::pbc::EwaldParams,
    pub charged: crate::pbc::ChargedCellCorrection,
    /// Radius (Bohr) at which the Klopman–Ohno screening correction is fully
    /// switched off and the interaction is exactly the bare `1/r`.
    ///
    /// This is a **modelling choice, and it has to be made** — see
    /// [`core_core_energy_periodic`] for why the undamped sum does not converge.
    pub screening_cutoff: f64,
    /// Width (Bohr) of the C² taper below `screening_cutoff`, so the correction
    /// reaches zero smoothly and the forces stay continuous.
    pub screening_taper: f64,
}

impl Default for PeriodicElectrostatics {
    fn default() -> Self {
        Self {
            ewald: crate::pbc::EwaldParams::default(),
            charged: crate::pbc::ChargedCellCorrection::default(),
            // 30 Bohr is ~16 Å: far beyond any overlap of the valence densities
            // the screening represents, so the correction being switched off
            // there is physically what should happen.
            screening_cutoff: 30.0,
            screening_taper: 10.0,
        }
    }
}

/// C² taper: 1 below `cut − width`, 0 at `cut`, with zero first and second
/// derivatives at both ends.
///
/// Available for smoothly switching off a short-range correction at a cutoff.
/// The periodic monopole treatment currently uses a hard integral cutoff, whose
/// validity is enforced by the Γ-sampling check in
/// [`crate::pbc::scf::run_pm6_periodic`] rather than by tapering; this is kept
/// for the smooth-force work that will replace that hard cut.
#[inline]
#[allow(dead_code)]
pub(crate) fn screening_switch(r: f64, cut: f64, width: f64) -> f64 {
    if width <= 0.0 {
        return if r < cut { 1.0 } else { 0.0 };
    }
    let lo = cut - width;
    if r <= lo {
        1.0
    } else if r >= cut {
        0.0
    } else {
        let x = (r - lo) / width;
        1.0 - (35.0 * x.powi(4) - 84.0 * x.powi(5) + 70.0 * x.powi(6) - 20.0 * x.powi(7))
    }
}

/// PM6 core-core repulsion **per cell**, summed over lattice images inside
/// `cutoff` (eV).
///
/// # Why there is no Ewald here
///
/// It is tempting to Ewald-sum the `PM6_EV·Z_A Z_B / r` tail of the core-core
/// term on its own. That is wrong twice over.
///
/// First, the cell is not neutral in *core* charge — water carries `ΣZ = 8` —
/// so a core-charge Ewald invents a neutralising background that does not exist,
/// contributing a spurious `q²α_M/2L`. Measured: the periodic total energy of an
/// isolated water sat 41.2 / 20.6 / 10.3 eV above the molecular value for cells
/// of 60 / 120 / 240 Bohr, an exact `1/L` signature of that background.
///
/// Second, the remainder `Z_A Z_B[1/√(r²+ρ²) − 1/r] ≈ −Z_A Z_B ρ²/2r³` summed
/// over a 3D lattice diverges logarithmically (shell count grows as `r²`);
/// measured at a constant ≈13.5 eV per cutoff doubling.
///
/// # What is correct
///
/// PM6 uses the **same** `ρ₀` for the core–core, electron–core and
/// electron–electron monopole channels, so inside the integral cutoff they
/// combine to `q_A q_B · g(r, ρ_AB)` with `q = Z − n` the *net* atomic charge.
/// The long-range monopole tail is therefore `q_A q_B / r` with **net** charges,
/// and belongs to a single Ewald sum over the whole electrostatics — see
/// [`crate::pbc::fock::long_range_potential`]. Both problems disappear: a
/// neutral cell has no background, and the residual `1/r³` coefficient is built
/// from `q ≈ 0.3` rather than `Z ≈ 6`.
///
/// So this function does exactly one thing: sum the full PM6 core-core pair
/// energy over the images within `cutoff`. Everything beyond is the net-charge
/// Ewald's business.
pub fn core_core_energy_periodic(
    molecule: &Molecule,
    params: &Pm6Parameters,
    cell: &crate::pbc::Cell,
    cutoff: f64,
) -> Result<f64> {
    core_core_energy_periodic_at(None, molecule, params, cell, cutoff)
}

/// [`core_core_energy_periodic`] with the pairs in range in the crystal `at`, if given.
pub(crate) fn core_core_energy_periodic_at(
    at: Option<&crate::neighbors::PairsOf>,
    molecule: &Molecule,
    params: &Pm6Parameters,
    cell: &crate::pbc::Cell,
    cutoff: f64,
) -> Result<f64> {
    use crate::neighbors::NeighborList;
    let positions: Vec<Vec3> = molecule.atoms.iter().map(|a| a.position).collect();
    let list = NeighborList::build_at(at, &positions, Some(cell), cutoff);
    let mut energy = 0.0;
    for p in list.pairs() {
        let (zi, zj) = (molecule.atoms[p.i].z, molecule.atoms[p.j].z);
        let (ei, ej) = (params.element(zi)?, params.element(zj)?);
        energy += pair_core_energy_scalar::<f64>(params, ei, ej, zi, zj, p.r);
    }
    Ok(energy)
}

/// PM6 core-core repulsion of a **molecule**, restricted to pairs within
/// `cutoff` (eV).
///
/// The same split as the periodic case, for the same reason: past the cutoff the
/// core–core, electron–core and electron–electron monopole channels share one
/// `ρ_AB` and combine into `q_A q_B / r` with *net* charges, which belongs to a
/// single long-range sum rather than to this function. Truncating here without
/// that sum would be simply wrong — the neglected term is `1/r`.
///
/// This exists so a linear-scaling path has a linear-scaling core–core term;
/// [`core_core_energy`] remains the exact all-pairs form.
pub fn core_core_energy_cutoff(
    molecule: &Molecule,
    params: &Pm6Parameters,
    cutoff: f64,
) -> Result<f64> {
    use crate::neighbors::NeighborList;
    let positions: Vec<Vec3> = molecule.atoms.iter().map(|a| a.position).collect();
    let list = NeighborList::build(&positions, None, cutoff);
    let mut energy = 0.0;
    for p in list.pairs() {
        let (zi, zj) = (molecule.atoms[p.i].z, molecule.atoms[p.j].z);
        let (ei, ej) = (params.element(zi)?, params.element(zj)?);
        energy += pair_core_energy_scalar::<f64>(params, ei, ej, zi, zj, p.r);
    }
    Ok(energy)
}

/// PM6 core-core energy for one pair (eV).
pub fn pair_core_energy(
    zi: u8,
    zj: u8,
    pos_i: Vec3,
    pos_j: Vec3,
    params: &Pm6Parameters,
) -> Result<f64> {
    let ei = params.element(zi)?;
    let ej = params.element(zj)?;
    Ok(pair_core_energy_scalar::<f64>(
        params,
        ei,
        ej,
        zi,
        zj,
        (pos_j - pos_i).norm(),
    ))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::dual2::Dual2;

    #[test]
    fn analytic_core_core_gradient_matches_fd() {
        let mol = Molecule::from_xyz_str(
            "3\nwater\nO 0.0 0.0 0.0\nH 1.02 0.05 0.0\nH -0.28 0.96 0.10\n",
            0.0,
        )
        .unwrap();
        let params = Pm6Parameters::standard().unwrap();
        let analytic = core_core_gradient(&mol, &params).unwrap();
        let step = 1.0e-5;
        let mut max_delta = 0.0_f64;
        for (a, analytic_atom) in analytic.iter().enumerate() {
            for k in 0..3 {
                let mut plus = mol.clone();
                let mut minus = mol.clone();
                match k {
                    0 => {
                        plus.atoms[a].position.x += step;
                        minus.atoms[a].position.x -= step;
                    }
                    1 => {
                        plus.atoms[a].position.y += step;
                        minus.atoms[a].position.y -= step;
                    }
                    _ => {
                        plus.atoms[a].position.z += step;
                        minus.atoms[a].position.z -= step;
                    }
                }
                let fd = (core_core_energy(&plus, &params).unwrap()
                    - core_core_energy(&minus, &params).unwrap())
                    / (2.0 * step);
                let an = analytic_atom.get(k);
                max_delta = max_delta.max((an - fd).abs());
            }
        }
        assert!(
            max_delta < 1e-6,
            "core-core gradient mismatch {max_delta:.3e}"
        );
    }

    /// The taper itself must be a genuine C2 switch. It is used by the
    /// long-range monopole treatment rather than here, but lives in this module.
    #[test]
    fn screening_switch_is_c2() {
        let (cut, width) = (30.0_f64, 10.0_f64);
        assert_eq!(screening_switch(10.0, cut, width), 1.0);
        assert_eq!(screening_switch(20.0, cut, width), 1.0);
        assert_eq!(screening_switch(30.0, cut, width), 0.0);
        assert_eq!(screening_switch(40.0, cut, width), 0.0);
        let mut previous = 1.0;
        for i in 0..=100 {
            let r = 20.0 + 10.0 * i as f64 / 100.0;
            let s = screening_switch(r, cut, width);
            assert!(s <= previous + 1.0e-12 && (0.0..=1.0).contains(&s));
            previous = s;
        }
        let h = 1.0e-5;
        for edge in [20.0_f64, 30.0] {
            let d = (screening_switch(edge + h, cut, width)
                - screening_switch(edge - h, cut, width))
                / (2.0 * h);
            assert!(d.abs() < 1.0e-6, "slope at {edge} is {d}");
        }
    }

    /// An n-fold supercell must have exactly n times the core-core energy.
    #[test]
    fn periodic_core_core_supercell_scaling() {
        use crate::pbc::Cell;
        use crate::system::Atom;
        let params = Pm6Parameters::standard().unwrap();
        let a = 6.0_f64;
        let primitive = Molecule::new(vec![
            Atom {
                z: 1,
                position: Vec3::zero(),
            },
            Atom {
                z: 9,
                position: Vec3::new(a / 2.0, 0.0, 0.0),
            },
        ]);
        let cell1 = Cell::orthorhombic(a, 400.0, 400.0).with_pbc([true, false, false]);
        let e1 = core_core_energy_periodic(&primitive, &params, &cell1, 40.0).unwrap();

        let mut atoms = primitive.atoms.clone();
        atoms.extend(primitive.atoms.iter().map(|at| Atom {
            z: at.z,
            position: at.position + Vec3::new(a, 0.0, 0.0),
        }));
        let doubled = Molecule::new(atoms);
        let cell2 = Cell::orthorhombic(2.0 * a, 400.0, 400.0).with_pbc([true, false, false]);
        let e2 = core_core_energy_periodic(&doubled, &params, &cell2, 40.0).unwrap();
        let rel = (e2 - 2.0 * e1).abs() / (2.0 * e1).abs().max(1.0e-12);
        assert!(
            rel < 1.0e-10,
            "periodic core-core: 2 x {e1:.10} vs {e2:.10} (relative {rel:.3e})"
        );
    }

    /// In a cell larger than the cutoff the periodic core-core reduces exactly
    /// to the molecular sum: no image is in range.
    #[test]
    fn periodic_core_core_reduces_to_the_molecular_sum() {
        use crate::pbc::Cell;
        let params = Pm6Parameters::standard().unwrap();
        let mol = Molecule::from_xyz_str(
            "3\nwater\nO 0.0 0.0 0.0\nH 0.96 0.0 0.0\nH -0.24 0.93 0.0\n",
            0.0,
        )
        .unwrap();
        let molecular = core_core_energy(&mol, &params).unwrap();
        let cell = Cell::cubic(200.0);
        let periodic = core_core_energy_periodic(&mol, &params, &cell, 30.0).unwrap();
        assert!(
            (periodic - molecular).abs() < 1.0e-12,
            "large-cell core-core {periodic} vs molecular {molecular}"
        );
    }

    /// Images genuinely contribute in a tight cell.
    #[test]
    fn periodic_core_core_sees_images() {
        use crate::pbc::Cell;
        let params = Pm6Parameters::standard().unwrap();
        let mol = Molecule::from_xyz_str(
            "3\nwater\nO 0.0 0.0 0.0\nH 0.96 0.0 0.0\nH -0.24 0.93 0.0\n",
            0.0,
        )
        .unwrap();
        let molecular = core_core_energy(&mol, &params).unwrap();
        let cell = Cell::cubic(8.0);
        let periodic = core_core_energy_periodic(&mol, &params, &cell, 30.0).unwrap();
        assert!(
            (periodic - molecular).abs() > 1.0,
            "a tight cell must add image core-core repulsion"
        );
    }
    /// The screened core-core pair really does approach the bare point-core
    /// Coulomb, which is what licenses the Ewald split above. If it did not, the
    /// "short-range remainder" would not be short ranged and the lattice sum
    /// would be wrong in a way no supercell test would reveal.
    #[test]
    fn core_core_approaches_the_bare_coulomb_tail() {
        use crate::constants::PM6_EV;
        let params = Pm6Parameters::standard().unwrap();
        let (zi, zj) = (8u8, 1u8);
        let (ei, ej) = (params.element(zi).unwrap(), params.element(zj).unwrap());
        let zz = ei.core_charge * ej.core_charge;
        let mut previous = f64::INFINITY;
        for r in [20.0_f64, 40.0, 80.0, 160.0] {
            let full = pair_core_energy_scalar::<f64>(&params, ei, ej, zi, zj, r);
            let bare = PM6_EV * zz / r;
            let remainder = (full - bare).abs();
            // The remainder is -PM6_EV·zz·rho²/(2r³), so doubling r should cut it
            // by about 8. Allow 5 to stay robust.
            assert!(
                remainder < previous / 5.0,
                "remainder at r = {r} is {remainder:.3e}, not falling fast enough from {previous:.3e}"
            );
            previous = remainder;
        }
        // The remainder is -PM6_EV*zz*rho^2/(2 r^3): about 8e-5 eV per pair at
        // 160 Bohr for O-H. Small per pair -- but a 3D lattice has O(r^2) pairs
        // per shell, which is exactly why it needs the taper rather than a
        // larger cutoff. See `undamped_screening_remainder_is_logarithmically_divergent`.
        assert!(
            previous < 1.0e-3,
            "core-core remainder at 160 Bohr was {previous:.3e}"
        );
    }

    #[test]
    fn core_core_scalar_matches_energy_and_second_derivative() {
        let params = Pm6Parameters::standard().unwrap();
        // O-H is a PM6 H-O special pair, so this covers the R^2 damping branch.
        let (zi, zj) = (8u8, 1u8);
        let (ei, ej) = (params.element(zi).unwrap(), params.element(zj).unwrap());
        let pi = Vec3::new(0.0, 0.0, 0.0);
        let pj = Vec3::new(1.3, -0.7, 0.4);
        let r = (pj - pi).norm();

        let e_scalar = pair_core_energy_scalar::<f64>(&params, ei, ej, zi, zj, r);
        let e_ref = pair_core_energy(zi, zj, pi, pj, &params).unwrap();
        assert!(
            (e_scalar - e_ref).abs() < 1e-10,
            "scalar {e_scalar} vs ref {e_ref}"
        );

        let ed = pair_core_energy_scalar::<Dual2>(&params, ei, ej, zi, zj, Dual2::var(r, 0));
        let h = 1e-5;
        let ep = pair_core_energy_scalar::<f64>(&params, ei, ej, zi, zj, r + h);
        let em = pair_core_energy_scalar::<f64>(&params, ei, ej, zi, zj, r - h);
        let fd2 = (ep - 2.0 * e_ref + em) / (h * h);
        assert!(
            (ed.h[0][0] - fd2).abs() < 1e-3,
            "core-core d2E/dr2 {} vs FD {}",
            ed.h[0][0],
            fd2
        );
    }
}
