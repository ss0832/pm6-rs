// SPDX-License-Identifier: GPL-3.0-or-later

//! Core (one-electron) Hamiltonian assembly.
//!
//! `H_core` holds the diagonal atomic energies `U_ss/U_pp/U_dd`, the
//! electron–core attraction to every other atom (from the NDDO integrals), and
//! the inter-atomic resonance `H_μν = ½(β_μ + β_ν) S_μν`. The per-pair
//! two-electron integrals are returned alongside for reuse in the Fock build.
//! Pairs where either atom carries d orbitals use the spd multipole integrals
//! ([`crate::integrals_d`]) and the spd overlap; all-sp pairs use the validated
//! s/p kernels ([`crate::integrals`], [`crate::overlap`]).

use crate::basis::Basis;
use crate::error::Result;
use crate::integrals::{pair_two_electron, PairTwoElec};
use crate::integrals_d::pair_two_electron_spd;
use crate::linalg::Matrix;
use crate::overlap::{diatom_overlap, diatom_overlap_spd};
use crate::params::Pm6Parameters;
use crate::system::Molecule;

/// Rotated two-electron integrals for one atom pair, tagged with the ordered atom indices.
pub struct PairIntegral {
    pub a: usize,
    pub b: usize,
    pub te: PairTwoElec,
}

pub struct CoreHamiltonian {
    pub h_core: Matrix,
    pub pairs: Vec<PairIntegral>,
}

/// Return the resonance β for orbital index `orb` (0 = s, 1..4 = p, 4..9 = d).
#[inline]
fn beta_of(elem: &crate::params::Pm6Element, orb: u8) -> f64 {
    match orb {
        0 => elem.beta_s,
        1..=3 => elem.beta_p,
        _ => elem.beta_d,
    }
}

/// Embed a 4×4 sp overlap into a 9×9 block.
fn embed4(s: [[f64; 4]; 4]) -> [[f64; 9]; 9] {
    let mut out = [[0.0; 9]; 9];
    for (i, row) in s.iter().enumerate() {
        out[i][..4].copy_from_slice(row);
    }
    out
}

pub fn build_core(
    molecule: &Molecule,
    basis: &Basis,
    params: &Pm6Parameters,
) -> Result<CoreHamiltonian> {
    build_core_with_field(molecule, basis, params, None)
}

/// [`build_core`] plus a uniform external electric field (V/Bohr).
///
/// `None` is bit-identical to [`build_core`] — nothing is added, not even a zero — which is what
/// lets the field be an opt-in without disturbing the 0.1.2 reference results.
///
/// The field terms come from [`crate::dipole::add_field_to_core`] rather than being written out
/// here, so the perturbation and the dipole observable cannot drift apart; that identity is what
/// makes `dE/dF = −µ` exact.
pub fn build_core_with_field(
    molecule: &Molecule,
    basis: &Basis,
    params: &Pm6Parameters,
    field: Option<crate::math::Vec3>,
) -> Result<CoreHamiltonian> {
    let nao = basis.nao;
    let mut h = Matrix::zeros(nao, nao);

    // Diagonal U_ss / U_pp / U_dd.
    for (mu, ao) in basis.aos.iter().enumerate() {
        let elem = params.element(ao.z)?;
        h[(mu, mu)] = match ao.orb {
            0 => elem.u_ss,
            1..=3 => elem.u_pp,
            _ => elem.u_dd,
        };
    }

    use rayon::prelude::*;

    let nat = molecule.atoms.len();
    let pair_indices: Vec<(usize, usize)> = (0..nat)
        .flat_map(|u| ((u + 1)..nat).map(move |v| (u, v)))
        .collect();

    // Per-pair two-electron integrals + overlap, computed in bounded parallel
    // batches. `PairTwoElec` remains cached for every pair because every SCF
    // iteration reuses it, but transient 9×9 overlap blocks no longer remain
    // resident for all O(N²) pairs at once.
    let batch_size = rayon::current_num_threads().saturating_mul(4).max(64);
    let mut pairs = Vec::with_capacity(pair_indices.len());
    for batch in pair_indices.chunks(batch_size) {
        let computed: Vec<(usize, usize, PairTwoElec, [[f64; 9]; 9])> = batch
            .par_iter()
            .map(
                |&(u, v)| -> Result<(usize, usize, PairTwoElec, [[f64; 9]; 9])> {
                    let eu = params.element(molecule.atoms[u].z)?;
                    let ev = params.element(molecule.atoms[v].z)?;
                    if eu.has_d() || ev.has_d() || eu.n_orb == 0 || ev.n_orb == 0 {
                        // spd path (also handles zero-orbital sparkle partners); keep
                        // natural (u, v) ordering.
                        let pos_u = molecule.atoms[u].position;
                        let pos_v = molecule.atoms[v].position;
                        let d = pos_v - pos_u;
                        let te = pair_two_electron_spd::<f64>(eu, ev, [d.x, d.y, d.z]);
                        let s_block = diatom_overlap_spd::<f64>(eu, ev, [d.x, d.y, d.z]);
                        Ok((u, v, te, s_block))
                    } else {
                        // sp path: heavy atom first when the partner is H (validated convention).
                        let (a, b) = if eu.has_p() || !ev.has_p() {
                            (u, v)
                        } else {
                            (v, u)
                        };
                        let (ea, eb) = (
                            params.element(molecule.atoms[a].z)?,
                            params.element(molecule.atoms[b].z)?,
                        );
                        let pos_a = molecule.atoms[a].position;
                        let pos_b = molecule.atoms[b].position;
                        let d = pos_b - pos_a;
                        let r = d.norm();
                        let xij = d / r;
                        let te = pair_two_electron(ea, eb, xij, r);
                        let s_block = embed4(diatom_overlap(ea, pos_a, eb, pos_b)?);
                        Ok((a, b, te, s_block))
                    }
                },
            )
            .collect::<Result<Vec<_>>>()?;

        // Assemble each batch before computing the next one.
        for (a, b, te, s_block) in computed {
            let (ea, eb) = (
                params.element(molecule.atoms[a].z)?,
                params.element(molecule.atoms[b].z)?,
            );
            let off_a = basis.atom_offset[a];
            let off_b = basis.atom_offset[b];
            let na = basis.atom_norb[a];
            let nb = basis.atom_norb[b];

            // Electron–core attraction: e1b onto atom a's block, e2a onto atom b's block.
            for i in 0..na {
                for j in 0..na {
                    h[(off_a + i, off_a + j)] += te.e1b(i, j);
                }
            }
            for i in 0..nb {
                for j in 0..nb {
                    h[(off_b + i, off_b + j)] += te.e2a(i, j);
                }
            }

            // Resonance β·S (inter-atomic, symmetric).
            for i in 0..na {
                let bi = beta_of(ea, basis.aos[off_a + i].orb);
                for j in 0..nb {
                    let bj = beta_of(eb, basis.aos[off_b + j].orb);
                    let value = 0.5 * (bi + bj) * s_block[i][j];
                    h[(off_a + i, off_b + j)] = value;
                    h[(off_b + j, off_a + i)] = value;
                }
            }

            pairs.push(PairIntegral { a, b, te });
        }
    }

    // Last, so it lands on the finished one-electron matrix and nothing above has to know about
    // it. `None` leaves `h` untouched rather than adding zeros.
    if let Some(f) = field {
        crate::dipole::add_field_to_core(&mut h, molecule, params, basis, f)?;
    }

    Ok(CoreHamiltonian { h_core: h, pairs })
}
