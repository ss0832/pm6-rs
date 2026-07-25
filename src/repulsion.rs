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
    let mut energy = 0.0;
    for i in 0..molecule.atoms.len() {
        for j in (i + 1)..molecule.atoms.len() {
            energy += pair_core_energy(
                molecule.atoms[i].z,
                molecule.atoms[j].z,
                molecule.atoms[i].position,
                molecule.atoms[j].position,
                params,
            )?;
        }
    }
    Ok(energy)
}

/// Analytic Cartesian gradient of the PM6 core-core energy (eV/Bohr).
///
/// The same generic scalar kernel used by the Hessian is seeded on the radial
/// distance, ensuring that energy, gradient, and second derivatives cannot
/// drift apart when PM6's pair formula changes.
pub fn core_core_gradient(molecule: &Molecule, params: &Pm6Parameters) -> Result<Vec<Vec3>> {
    let mut grad = vec![Vec3::zero(); molecule.atoms.len()];
    for i in 0..molecule.atoms.len() {
        for j in (i + 1)..molecule.atoms.len() {
            let zi = molecule.atoms[i].z;
            let zj = molecule.atoms[j].z;
            let ei = params.element(zi)?;
            let ej = params.element(zj)?;
            let d = molecule.atoms[j].position - molecule.atoms[i].position;
            let r = d.norm();
            let e = pair_core_energy_scalar::<Dual>(params, ei, ej, zi, zj, Dual::var(r, 0));
            let unit = d / r;
            let gi = unit * (-e.d[0]);
            grad[i] += gi;
            grad[j] -= gi;
        }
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
    let rho = ei.rho0 + ej.rho0;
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
