// SPDX-License-Identifier: GPL-3.0-or-later

//! Periodic NDDO Hamiltonian: image-resolved pair integrals and the Γ-point
//! core Hamiltonian.
//!
//! # Structure
//!
//! Every two-centre quantity in NDDO is a function of one interatomic
//! displacement, so making the Hamiltonian periodic is a matter of enumerating
//! `(atom a, atom b, lattice translation T)` instead of `(a, b)` and summing the
//! same kernels over `T`. [`PeriodicPairs`] holds that enumeration together with
//! the rotated two-electron integrals and the overlap block for each triple, so
//! the SCF can reuse them across iterations exactly as the molecular path does.
//!
//! # Γ point
//!
//! At the Γ point the Bloch orbitals are cell-periodic, so the real-space
//! density matrix is the same between every pair of images:
//! `P^T = P^Γ` for all `T`. The Γ-point Fock is therefore built by summing the
//! image contributions with a single real density matrix — which is what makes
//! Γ the natural first step before general `k`.
//!
//! # What is *not* here
//!
//! The long-range monopole electrostatics. Within the integral cutoff the full
//! NDDO integrals are used; beyond it only the monopole channel survives and it
//! is handled by Ewald on the net atomic charges (see
//! [`crate::repulsion::PeriodicElectrostatics`] for why the screening correction
//! must be tapered rather than summed).

use crate::basis::Basis;
use crate::error::Result;
use crate::hamiltonian::PairIntegral;
use crate::integrals::{pair_two_electron, PairTwoElec};
use crate::integrals_d::pair_two_electron_spd;
use crate::linalg::Matrix;
use crate::math::Vec3;
use crate::neighbors::NeighborList;
use crate::overlap::{diatom_overlap, diatom_overlap_spd};
use crate::params::Pm6Parameters;
use crate::pbc::Cell;
use crate::system::Molecule;

/// Default range (Bohr) for the two-centre NDDO integrals in a periodic system.
///
/// The resonance (`β·S`) and exchange terms decay exponentially with the
/// overlap, so they are negligible well before this. The Coulomb channels decay
/// only as a power, which is why everything beyond this radius is handed to the
/// Ewald monopole treatment instead of being truncated.
pub const DEFAULT_INTEGRAL_CUTOFF: f64 = 30.0;

/// One `(a, b, T)` pair with its rotated integrals.
pub struct PeriodicPair {
    /// Atom indices in the home cell. `a` carries the `e1b` rows, `b` the `e2a`.
    pub a: usize,
    pub b: usize,
    /// Cartesian lattice translation applied to `b` (Bohr); zero in the home cell.
    pub shift: [f64; 3],
    /// Distance (Bohr).
    pub r: f64,
    pub te: PairTwoElec,
    /// Overlap block, embedded into 9×9 as the molecular path does.
    pub s: [[f64; 9]; 9],
}

impl PeriodicPair {
    /// The equivalent molecular pair record, for code shared with the
    /// non-periodic path.
    pub fn as_pair_integral(&self) -> PairIntegral {
        PairIntegral {
            a: self.a,
            b: self.b,
            te: self.te.clone(),
        }
    }
}

/// All image pairs of a periodic system within the integral cutoff.
pub struct PeriodicPairs {
    pub pairs: Vec<PeriodicPair>,
    pub cutoff: f64,
}

/// `(a, b, shift, two-electron integrals, overlap block)` for one ordered pair.
type PairData = (usize, usize, [f64; 3], PairTwoElec, [[f64; 9]; 9]);

/// Compute the rotated integrals and overlap for one ordered displacement,
/// choosing the same s/p vs spd path and the same heavy-atom-first convention as
/// the molecular builder, so a periodic run with one image reproduces it exactly.
fn pair_integrals(
    molecule: &Molecule,
    params: &Pm6Parameters,
    u: usize,
    v: usize,
    shift: Vec3,
) -> Result<PairData> {
    let eu = params.element(molecule.atoms[u].z)?;
    let ev = params.element(molecule.atoms[v].z)?;
    let pos_u = molecule.atoms[u].position;
    let pos_v = molecule.atoms[v].position + shift;
    if eu.has_d() || ev.has_d() || eu.n_orb == 0 || ev.n_orb == 0 {
        let d = pos_v - pos_u;
        let te = pair_two_electron_spd::<f64>(eu, ev, [d.x, d.y, d.z]);
        let s = diatom_overlap_spd::<f64>(eu, ev, [d.x, d.y, d.z]);
        Ok((u, v, [shift.x, shift.y, shift.z], te, s))
    } else {
        // Heavy atom first when the partner is H (the validated convention):
        // swap only when `u` has no p shell and `v` does.
        let swap = !eu.has_p() && ev.has_p();
        let (a, b, pa, pb, sh) = if swap {
            // Swapping the roles negates the displacement, so the recorded shift
            // must negate too for `pos[b] + shift - pos[a]` to stay the same
            // physical vector.
            (v, u, pos_v, pos_u, -shift)
        } else {
            (u, v, pos_u, pos_v, shift)
        };
        let (ea, eb) = (
            params.element(molecule.atoms[a].z)?,
            params.element(molecule.atoms[b].z)?,
        );
        let d = pb - pa;
        let r = d.norm();
        let te = pair_two_electron(ea, eb, d / r, r);
        let s = embed4(diatom_overlap(ea, pa, eb, pb)?);
        Ok((a, b, [sh.x, sh.y, sh.z], te, s))
    }
}

fn embed4(s: [[f64; 4]; 4]) -> [[f64; 9]; 9] {
    let mut out = [[0.0; 9]; 9];
    for (i, row) in s.iter().enumerate() {
        out[i][..4].copy_from_slice(row);
    }
    out
}

impl PeriodicPairs {
    /// Enumerate every image pair within `cutoff` and compute its integrals.
    ///
    /// `cell` of `None` gives exactly the molecular pair set, so the periodic
    /// and molecular Hamiltonians share one implementation.
    pub fn build(
        molecule: &Molecule,
        params: &Pm6Parameters,
        cell: Option<&Cell>,
        cutoff: f64,
    ) -> Result<Self> {
        Self::build_at(None, molecule, params, cell, cutoff)
    }

    /// [`PeriodicPairs::build`] with the pairs in range in the crystal `at`, if given.
    pub(crate) fn build_at(
        at: Option<&crate::neighbors::PairsOf>,
        molecule: &Molecule,
        params: &Pm6Parameters,
        cell: Option<&Cell>,
        cutoff: f64,
    ) -> Result<Self> {
        use rayon::prelude::*;
        let positions: Vec<Vec3> = molecule.atoms.iter().map(|a| a.position).collect();
        let list = NeighborList::build_at(at, &positions, cell, cutoff);
        if let Some((i, j)) = list.coincident() {
            return Err(crate::error::Pm6Error::InvalidInput(format!(
                "atoms {i} and {j} are in the same place{}",
                if cell.is_some() {
                    ", counting the periodic images: a site on the cell boundary must be given once"
                } else {
                    ""
                }
            )));
        }
        let computed: Vec<PeriodicPair> = list
            .pairs()
            .par_iter()
            .map(|p| -> Result<PeriodicPair> {
                let shift = Vec3::new(p.shift[0], p.shift[1], p.shift[2]);
                let (a, b, sh, te, s) = pair_integrals(molecule, params, p.i, p.j, shift)?;
                Ok(PeriodicPair {
                    a,
                    b,
                    shift: sh,
                    r: p.r,
                    te,
                    s,
                })
            })
            .collect::<Result<Vec<_>>>()?;
        Ok(Self {
            pairs: computed,
            cutoff,
        })
    }

    pub fn len(&self) -> usize {
        self.pairs.len()
    }
    pub fn is_empty(&self) -> bool {
        self.pairs.is_empty()
    }
}

/// Γ-point core Hamiltonian and the image pairs it was built from.
pub struct PeriodicCore {
    pub h_core: Matrix,
    pub pairs: PeriodicPairs,
}

/// Resonance β for an orbital index (0 = s, 1..4 = p, 4..9 = d).
#[inline]
fn beta_of(elem: &crate::params::Pm6Element, orb: u8) -> f64 {
    match orb {
        0 => elem.beta_s,
        1..=3 => elem.beta_p,
        _ => elem.beta_d,
    }
}

/// Build the **Γ-point** core Hamiltonian of a periodic system.
///
/// Identical in structure to [`crate::hamiltonian::build_core`], but the
/// resonance and electron–core attraction terms are summed over lattice images.
/// With `cell = None` (or a cell with no periodic axis) it reduces to the
/// molecular result exactly.
pub fn build_core_periodic(
    molecule: &Molecule,
    basis: &Basis,
    params: &Pm6Parameters,
    cell: Option<&Cell>,
    cutoff: f64,
) -> Result<PeriodicCore> {
    core_of_pairs(
        molecule,
        basis,
        params,
        PeriodicPairs::build(molecule, params, cell, cutoff)?,
    )
}

/// [`build_core_periodic`] from the image pairs.
pub(crate) fn core_of_pairs(
    molecule: &Molecule,
    basis: &Basis,
    params: &Pm6Parameters,
    pairs: PeriodicPairs,
) -> Result<PeriodicCore> {
    let mut h = Matrix::zeros(basis.nao, basis.nao);

    // Diagonal U_ss / U_pp / U_dd — one-centre, unaffected by periodicity.
    for (mu, ao) in basis.aos.iter().enumerate() {
        let elem = params.element(ao.z)?;
        h[(mu, mu)] = match ao.orb {
            0 => elem.u_ss,
            1..=3 => elem.u_pp,
            _ => elem.u_dd,
        };
    }

    for pair in &pairs.pairs {
        let (a, b) = (pair.a, pair.b);
        let (ea, eb) = (
            params.element(molecule.atoms[a].z)?,
            params.element(molecule.atoms[b].z)?,
        );
        let (oa, ob) = (basis.atom_offset[a], basis.atom_offset[b]);
        let (na, nb) = (basis.atom_norb[a], basis.atom_norb[b]);

        // Electron–core attraction is a one-centre (diagonal-block) operator, so
        // every image of the partner adds to the same block.
        for i in 0..na {
            for j in 0..na {
                h[(oa + i, oa + j)] += pair.te.e1b(i, j);
            }
        }
        for i in 0..nb {
            for j in 0..nb {
                h[(ob + i, ob + j)] += pair.te.e2a(i, j);
            }
        }

        // Resonance β·S. At Γ the Bloch sum is the plain sum over images, so
        // image contributions **accumulate** into the same (a, b) block rather
        // than overwriting it, as the molecular builder can.
        //
        // The rule is uniform and has no special cases: add the block `B` to
        // `(a, b)` and `Bᵀ` to `(b, a)`. Because `H^{−T} = (H^{T})ᵀ` and the
        // neighbour list keeps only one of each `±T`, the transpose add supplies
        // the partner image. For a **self-image** pair (`a == b`, `T ≠ 0`) both
        // adds land on the same block and correctly give `B + Bᵀ` — including
        // `2·B_ii` on the diagonal, which an `if i == j { skip }` guard would
        // halve. That halving is not academic: at Γ the exchange between an
        // atom and its own image uses the full on-site density, and getting it
        // wrong cost ~6 eV per water in a 12 Å chain.
        for i in 0..na {
            let bi = beta_of(ea, basis.aos[oa + i].orb);
            for j in 0..nb {
                let bj = beta_of(eb, basis.aos[ob + j].orb);
                let value = 0.5 * (bi + bj) * pair.s[i][j];
                h[(oa + i, ob + j)] += value;
                h[(ob + j, oa + i)] += value;
            }
        }
    }

    Ok(PeriodicCore { h_core: h, pairs })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::hamiltonian::build_core;

    fn water() -> Molecule {
        Molecule::from_xyz_str(
            "3\nwater\nO 0.0 0.0 0.0\nH 0.9584 0.0 0.0\nH -0.24 0.9278 0.0\n",
            0.0,
        )
        .unwrap()
    }

    /// With no cell, the periodic builder must reproduce the molecular core
    /// Hamiltonian **exactly** — this is what lets one implementation serve both
    /// and guarantees the molecular results cannot drift.
    #[test]
    fn no_cell_reproduces_the_molecular_core_hamiltonian() {
        let params = Pm6Parameters::standard().unwrap();
        for xyz in [
            "3\nwater\nO 0.0 0.0 0.0\nH 0.9584 0.0 0.0\nH -0.24 0.9278 0.0\n",
            "5\nch4\nC 0 0 0\nH 0.629 0.629 0.629\nH -0.629 -0.629 0.629\nH -0.629 0.629 -0.629\nH 0.629 -0.629 -0.629\n",
            "2\nhcl\nH 0 0 0\nCl 0 0 1.28\n",
        ] {
            let mol = Molecule::from_xyz_str(xyz, 0.0).unwrap();
            let basis = Basis::build(&mol, &params).unwrap();
            let reference = build_core(&mol, &basis, &params).unwrap();
            let periodic = build_core_periodic(&mol, &basis, &params, None, 1.0e6).unwrap();
            let mut worst = 0.0_f64;
            for i in 0..basis.nao {
                for j in 0..basis.nao {
                    worst = worst
                        .max((reference.h_core[(i, j)] - periodic.h_core[(i, j)]).abs());
                }
            }
            assert!(
                worst < 1.0e-12,
                "periodic core Hamiltonian differs from the molecular one by {worst:.3e}"
            );
        }
    }

    /// A molecule in a cell larger than the integral cutoff must also reproduce
    /// the molecular core Hamiltonian: no image is in range.
    #[test]
    fn large_cell_reproduces_the_molecular_core_hamiltonian() {
        let params = Pm6Parameters::standard().unwrap();
        let mol = water();
        let basis = Basis::build(&mol, &params).unwrap();
        let reference = build_core(&mol, &basis, &params).unwrap();
        let cell = Cell::cubic(200.0);
        let periodic = build_core_periodic(&mol, &basis, &params, Some(&cell), 30.0).unwrap();
        let mut worst = 0.0_f64;
        for i in 0..basis.nao {
            for j in 0..basis.nao {
                worst = worst.max((reference.h_core[(i, j)] - periodic.h_core[(i, j)]).abs());
            }
        }
        assert!(
            worst < 1.0e-12,
            "large-cell core Hamiltonian drifted by {worst:.3e}"
        );
    }

    /// The core Hamiltonian must be symmetric, periodic or not.
    #[test]
    fn core_hamiltonian_is_symmetric() {
        let params = Pm6Parameters::standard().unwrap();
        let mol = water();
        let basis = Basis::build(&mol, &params).unwrap();
        let cell = Cell::cubic(9.0);
        let h = build_core_periodic(&mol, &basis, &params, Some(&cell), 25.0)
            .unwrap()
            .h_core;
        let mut worst = 0.0_f64;
        for i in 0..basis.nao {
            for j in 0..basis.nao {
                worst = worst.max((h[(i, j)] - h[(j, i)]).abs());
            }
        }
        assert!(
            worst < 1.0e-12,
            "core Hamiltonian is not symmetric: {worst:.3e}"
        );
    }

    /// Images genuinely contribute in a tight cell — otherwise the tests above
    /// would pass on an implementation that ignores periodicity entirely.
    #[test]
    fn images_change_the_core_hamiltonian_in_a_tight_cell() {
        let params = Pm6Parameters::standard().unwrap();
        let mol = water();
        let basis = Basis::build(&mol, &params).unwrap();
        let reference = build_core(&mol, &basis, &params).unwrap();
        let cell = Cell::cubic(7.0);
        let periodic = build_core_periodic(&mol, &basis, &params, Some(&cell), 25.0).unwrap();
        let mut worst = 0.0_f64;
        for i in 0..basis.nao {
            for j in 0..basis.nao {
                worst = worst.max((reference.h_core[(i, j)] - periodic.h_core[(i, j)]).abs());
            }
        }
        assert!(
            worst > 1.0e-3,
            "a 7 Bohr cell should change the core Hamiltonian appreciably, saw {worst:.3e}"
        );
    }

    /// The pair count must scale with the number of images, and a supercell must
    /// enumerate proportionally more pairs.
    #[test]
    fn pair_enumeration_scales_with_the_cell() {
        let params = Pm6Parameters::standard().unwrap();
        let mol = water();
        let molecular = PeriodicPairs::build(&mol, &params, None, 1.0e6).unwrap();
        assert_eq!(molecular.len(), 3, "water has three unordered atom pairs");
        let cell = Cell::cubic(12.0);
        let periodic = PeriodicPairs::build(&mol, &params, Some(&cell), 20.0).unwrap();
        assert!(
            periodic.len() > molecular.len(),
            "a periodic cell must add image pairs"
        );
    }
}
