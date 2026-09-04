// SPDX-License-Identifier: GPL-3.0-or-later

//! Periodic (Γ-point) NDDO Fock build.
//!
//! # How the electrostatics is split
//!
//! Inside the integral cutoff the **full** NDDO two-centre integrals are used —
//! every multipole channel, exactly as in the molecular path. Beyond it only the
//! monopole channel is appreciable (the dipole and quadrupole channels fall as
//! `1/R³` and `1/R⁵`), and that monopole tail is `q_A q_B / R`, whose lattice sum
//! is conditionally convergent and therefore belongs to Ewald.
//!
//! Writing `q_A` for the net atomic charge (core minus Mulliken population), the
//! energy is
//!
//! ```text
//! E = E_NDDO(pairs within cutoff)  +  [ E_Ewald({q}) − Σ_{pairs within cutoff} q_A q_B / R ]
//! ```
//!
//! The bracket is the long-range remainder: Ewald counts *every* pair's `1/R`,
//! so the pairs already described by the short-range integrals must be removed
//! from it or they would be counted twice.
//!
//! # Why this makes the Fock matrix change
//!
//! `q_A` depends on the density, so the bracket is a functional of `P` and
//! contributes to the Fock matrix:
//!
//! ```text
//! ∂q_A/∂P_μμ = −1   for μ on atom A
//! ⇒ ΔF_μμ = −(φ_A^Ewald − φ_A^short)
//! ```
//!
//! with `φ` the electrostatic potential at atom `A`. This is what makes the
//! long-range electrostatics **self-consistent** rather than a post-hoc energy
//! shift — the charges respond to the Madelung field of their own images.
//!
//! The same structure appears in DFTB's second-order term; the difference is
//! that NDDO's short-range kernel is the Klopman–Ohno form, whose slowly
//! decaying tail is why the cutoff has to be an explicit modelling choice (see
//! [`crate::repulsion::PeriodicElectrostatics`]).

use crate::basis::Basis;
use crate::constants::PM6_EV;
use crate::error::Result;
use crate::fock::oc_two_electron;
use crate::linalg::Matrix;
use crate::math::Vec3;
use crate::params::Pm6Parameters;
use crate::pbc::hamiltonian::{PeriodicCore, PeriodicPairs};
use crate::pbc::Cell;
use crate::repulsion::PeriodicElectrostatics;
use crate::system::Molecule;

/// Net atomic charges `q_A = Z_A − (Mulliken population)` from a total density.
pub fn net_atomic_charges(
    molecule: &Molecule,
    basis: &Basis,
    params: &Pm6Parameters,
    p_tot: &Matrix,
) -> Result<Vec<f64>> {
    let mut q = Vec::with_capacity(molecule.atoms.len());
    for (ia, atom) in molecule.atoms.iter().enumerate() {
        let elem = params.element(atom.z)?;
        let off = basis.atom_offset[ia];
        let n = basis.atom_norb[ia];
        let population: f64 = (0..n).map(|mu| p_tot[(off + mu, off + mu)]).sum();
        q.push(elem.core_charge - population);
    }
    Ok(q)
}

/// The long-range electrostatic potential correction at each atom (eV/e).
///
/// `φ_A^Ewald − φ_A^short`: the Madelung potential of all images minus the
/// `1/R` part of the pairs already carried by the short-range integrals.
/// Returns `None` when the Ewald sum is unavailable for this cell.
/// Takes the **pair list**, not the whole [`PeriodicCore`], because the pair list is all it
/// reads — `h_core` never enters. That used to be hidden behind a `&PeriodicCore`, and two
/// SCF loops paid for it: each iteration fabricated a core by cloning `h_core` and rebuilding
/// every image pair integral from scratch, for a function that wanted `a`, `b` and `r`.
pub fn long_range_potential(
    molecule: &Molecule,
    pairs: &PeriodicPairs,
    charges: &[f64],
    cell: &Cell,
    settings: &PeriodicElectrostatics,
) -> Option<Vec<f64>> {
    let positions: Vec<Vec3> = molecule.atoms.iter().map(|a| a.position).collect();
    let ew = crate::pbc::ewald(&positions, charges, cell, &settings.ewald, settings.charged)?;
    // Ewald returns atomic units; the NDDO integrals are in eV.
    let mut phi: Vec<f64> = ew.potential.iter().map(|p| p * PM6_EV).collect();
    // Remove the bare 1/R of every pair the short-range integrals already cover.
    for pair in &pairs.pairs {
        if pair.r <= 0.0 {
            continue;
        }
        let inv = PM6_EV / pair.r;
        phi[pair.a] -= charges[pair.b] * inv;
        phi[pair.b] -= charges[pair.a] * inv;
    }
    Some(phi)
}

/// Build the spin-σ **Γ-point periodic** Fock matrix.
///
/// Structurally the same as [`crate::fock::build_fock_spin`], with the
/// two-centre terms summed over lattice images and the long-range monopole
/// potential added to the diagonal.
///
/// `long_range` is the output of [`long_range_potential`]; passing `None` gives
/// a purely short-range (cluster-like) Fock, which is what the molecular path
/// reduces to.
pub fn build_fock_spin_periodic(
    molecule: &Molecule,
    basis: &Basis,
    params: &Pm6Parameters,
    core: &PeriodicCore,
    p_tot: &Matrix,
    p_spin: &Matrix,
    long_range: Option<&[f64]>,
) -> Result<Matrix> {
    let mut f = core.h_core.clone();

    // One-centre (intra-atomic) J − K. Unaffected by periodicity.
    for (ia, atom) in molecule.atoms.iter().enumerate() {
        let elem = params.element(atom.z)?;
        let off = basis.atom_offset[ia];
        let n = basis.atom_norb[ia];
        let (gss, gsp, gpp, gp2, hsp) = (elem.g_ss, elem.g_sp, elem.g_pp, elem.g_p2, elem.h_sp);
        let oc = |a: usize, b: usize, c: usize, d: usize| -> f64 {
            if let Some(spd) = &elem.onecenter {
                spd.get(a, b, c, d)
            } else {
                oc_two_electron(a, b, c, d, gss, gsp, gpp, gp2, hsp)
            }
        };
        for mu in 0..n {
            for nu in 0..n {
                let mut acc = 0.0;
                for la in 0..n {
                    for si in 0..n {
                        acc += p_tot[(off + la, off + si)] * oc(mu, nu, la, si);
                        acc -= p_spin[(off + la, off + si)] * oc(mu, la, nu, si);
                    }
                }
                f[(off + mu, off + nu)] += acc;
            }
        }
    }

    // Two-centre terms, summed over image pairs. At Γ the density matrix is the
    // same between every pair of images, so one real `P` serves them all.
    for pair in &core.pairs.pairs {
        let (a, b) = (pair.a, pair.b);
        let te = &pair.te;
        let (oa, ob) = (basis.atom_offset[a], basis.atom_offset[b]);
        let (na, nb) = (te.norb_i, te.norb_j);

        // Coulomb J from the total density.
        for mu in 0..na {
            for nu in 0..na {
                let mut acc = 0.0;
                for la in 0..nb {
                    for si in 0..nb {
                        acc += p_tot[(ob + la, ob + si)] * te.two_e(mu, nu, la, si);
                    }
                }
                f[(oa + mu, oa + nu)] += acc;
            }
        }
        for la in 0..nb {
            for si in 0..nb {
                let mut acc = 0.0;
                for mu in 0..na {
                    for nu in 0..na {
                        acc += p_tot[(oa + mu, oa + nu)] * te.two_e(mu, nu, la, si);
                    }
                }
                f[(ob + la, ob + si)] += acc;
            }
        }

        // Exchange K from the same-spin density. Same uniform rule as the
        // resonance term in `pbc::hamiltonian`: add the block to `(a, b)` and
        // its transpose to `(b, a)`, with no special cases. For a self-image
        // pair both land on the same block and give `B + Bᵀ`, which is what the
        // `±T` partner images require.
        for mu in 0..na {
            for la in 0..nb {
                let mut acc = 0.0;
                for nu in 0..na {
                    for si in 0..nb {
                        acc += p_spin[(oa + nu, ob + si)] * te.two_e(mu, nu, la, si);
                    }
                }
                let v = -acc;
                f[(oa + mu, ob + la)] += v;
                f[(ob + la, oa + mu)] += v;
            }
        }
    }

    // Long-range monopole potential on the diagonal.
    if let Some(phi) = long_range {
        for (ia, _) in molecule.atoms.iter().enumerate() {
            let off = basis.atom_offset[ia];
            let n = basis.atom_norb[ia];
            for mu in 0..n {
                f[(off + mu, off + mu)] -= phi[ia];
            }
        }
    }

    Ok(f)
}

/// RHF (closed-shell) periodic Fock: `F = H_core + J(P) − K(½P)`.
pub fn build_fock_periodic(
    molecule: &Molecule,
    basis: &Basis,
    params: &Pm6Parameters,
    core: &PeriodicCore,
    density: &Matrix,
    long_range: Option<&[f64]>,
) -> Result<Matrix> {
    let mut half = density.clone();
    for v in half.as_mut_slice() {
        *v *= 0.5;
    }
    build_fock_spin_periodic(molecule, basis, params, core, density, &half, long_range)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::fock::build_fock;
    use crate::hamiltonian::build_core;
    use crate::pbc::hamiltonian::build_core_periodic;
    use crate::scf::{run_pm6, Pm6Options};

    fn setup(xyz: &str) -> (Molecule, Basis, Pm6Parameters, Matrix) {
        let mol = Molecule::from_xyz_str(xyz, 0.0).unwrap();
        let params = Pm6Parameters::standard().unwrap();
        let basis = Basis::build(&mol, &params).unwrap();
        let density = run_pm6(&mol, &params, &Pm6Options::default())
            .unwrap()
            .density;
        (mol, basis, params, density)
    }

    /// With no cell and no long-range term, the periodic Fock must reproduce the
    /// molecular one exactly — the same guarantee as for the core Hamiltonian.
    #[test]
    fn no_cell_reproduces_the_molecular_fock() {
        for xyz in [
            "3\nwater\nO 0.0 0.0 0.0\nH 0.9584 0.0 0.0\nH -0.24 0.9278 0.0\n",
            "5\nch4\nC 0 0 0\nH 0.629 0.629 0.629\nH -0.629 -0.629 0.629\nH -0.629 0.629 -0.629\nH 0.629 -0.629 -0.629\n",
            // A d-orbital element, so the spd integral path is covered too.
            "3\nh2s\nS 0.0 0.0 0.0\nH 1.34 0.0 0.0\nH -0.29 1.31 0.0\n",
        ] {
            let (mol, basis, params, density) = setup(xyz);
            let molecular_core = build_core(&mol, &basis, &params).unwrap();
            let reference = build_fock(&mol, &basis, &params, &molecular_core, &density).unwrap();
            let periodic_core =
                build_core_periodic(&mol, &basis, &params, None, 1.0e6).unwrap();
            let got =
                build_fock_periodic(&mol, &basis, &params, &periodic_core, &density, None).unwrap();
            let mut worst = 0.0_f64;
            for i in 0..basis.nao {
                for j in 0..basis.nao {
                    worst = worst.max((reference[(i, j)] - got[(i, j)]).abs());
                }
            }
            assert!(
                worst < 1.0e-12,
                "periodic Fock differs from the molecular one by {worst:.3e}"
            );
        }
    }

    /// The Fock matrix must stay symmetric with images contributing.
    #[test]
    fn periodic_fock_is_symmetric() {
        let (mol, basis, params, density) =
            setup("3\nwater\nO 0.0 0.0 0.0\nH 0.9584 0.0 0.0\nH -0.24 0.9278 0.0\n");
        let cell = Cell::cubic(9.0);
        let core = build_core_periodic(&mol, &basis, &params, Some(&cell), 25.0).unwrap();
        let f = build_fock_periodic(&mol, &basis, &params, &core, &density, None).unwrap();
        let mut worst = 0.0_f64;
        for i in 0..basis.nao {
            for j in 0..basis.nao {
                worst = worst.max((f[(i, j)] - f[(j, i)]).abs());
            }
        }
        assert!(
            worst < 1.0e-12,
            "periodic Fock is not symmetric: {worst:.3e}"
        );
    }

    /// Net charges must sum to the cell's total charge, which is what the Ewald
    /// background and the neutrality logic depend on.
    #[test]
    fn net_charges_sum_to_the_cell_charge() {
        let (mol, basis, params, density) =
            setup("3\nwater\nO 0.0 0.0 0.0\nH 0.9584 0.0 0.0\nH -0.24 0.9278 0.0\n");
        let q = net_atomic_charges(&mol, &basis, &params, &density).unwrap();
        let total: f64 = q.iter().sum();
        assert!(
            total.abs() < 1.0e-8,
            "neutral water should have net charges summing to zero, got {total:.3e}"
        );
    }

    /// The long-range correction must vanish when every pair is already inside
    /// the short-range cutoff and the cell is huge: Ewald then describes exactly
    /// the pairs that are subtracted again.
    #[test]
    fn long_range_potential_vanishes_in_the_isolated_limit() {
        let (mol, basis, params, density) =
            setup("3\nwater\nO 0.0 0.0 0.0\nH 0.9584 0.0 0.0\nH -0.24 0.9278 0.0\n");
        let q = net_atomic_charges(&mol, &basis, &params, &density).unwrap();
        let cell = Cell::cubic(400.0);
        let core = build_core_periodic(&mol, &basis, &params, Some(&cell), 60.0).unwrap();
        let phi = long_range_potential(
            &mol,
            &core.pairs,
            &q,
            &cell,
            &PeriodicElectrostatics::default(),
        )
        .expect("neutral cell");
        // Water is neutral, so no background; in a 400 Bohr cell the images are
        // far outside the 60 Bohr integral cutoff and contribute nothing.
        let worst = phi.iter().fold(0.0_f64, |m, v| m.max(v.abs()));
        assert!(
            worst < 1.0e-3,
            "isolated-limit long-range potential should vanish, saw {worst:.3e} eV"
        );
    }

    /// In a tight cell the Madelung field is real and must not vanish, otherwise
    /// the test above would pass on a term that is always zero.
    #[test]
    fn long_range_potential_is_nonzero_in_a_tight_cell() {
        let (mol, basis, params, density) =
            setup("3\nwater\nO 0.0 0.0 0.0\nH 0.9584 0.0 0.0\nH -0.24 0.9278 0.0\n");
        let q = net_atomic_charges(&mol, &basis, &params, &density).unwrap();
        let cell = Cell::cubic(8.0);
        let core = build_core_periodic(&mol, &basis, &params, Some(&cell), 25.0).unwrap();
        let phi = long_range_potential(
            &mol,
            &core.pairs,
            &q,
            &cell,
            &PeriodicElectrostatics::default(),
        )
        .expect("neutral cell");
        let worst = phi.iter().fold(0.0_f64, |m, v| m.max(v.abs()));
        assert!(
            worst > 1.0e-4,
            "a tight cell should produce a real Madelung field, saw only {worst:.3e} eV"
        );
    }
}
