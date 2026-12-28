// SPDX-License-Identifier: GPL-3.0-or-later

//! NDDO Fock-matrix build, spin-resolved: `F^σ = H_core + J(P_tot) − K(P^σ)`.
//!
//! The Coulomb part `J` is built from the **total** density (both spins); the exchange
//! part `K` from the **same-spin** density. The RHF (closed-shell) Fock is the special case
//! `P^σ = ½ P_tot`, i.e. `F = H_core + J(P) − K(½P)`. The one-center block uses the exact
//! one-center two-electron integrals ([`oc_two_electron`]); the two-center block uses the
//! rotated integrals from [`crate::integrals`].

use crate::basis::Basis;
use crate::error::Result;
use crate::hamiltonian::CoreHamiltonian;
use crate::linalg::Matrix;
use crate::params::Pm6Parameters;
use crate::system::Molecule;
use rayon::prelude::*;

/// One-center two-electron integral `(a b | c d)` (all orbitals on the same atom), from the
/// PM6 one-center parameters `Gss/Gsp/Gpp/Gp2/Hsp`. Orbital indices: 0 = s, 1..3 = p. Uses the
/// NDDO index symmetries `(ab|cd) = (ba|cd) = (ab|dc) = (cd|ab)`. (d elements use the
/// Slater–Condon table in [`crate::onecenter`] instead.)
#[inline]
#[allow(clippy::too_many_arguments)] // direct mathematical integral signature
pub fn oc_two_electron(
    a: usize,
    b: usize,
    c: usize,
    d: usize,
    gss: f64,
    gsp: f64,
    gpp: f64,
    gp2: f64,
    hsp: f64,
) -> f64 {
    // Diagonal-pair cases: bra = (x,x), ket = (y,y).
    if a == b && c == d {
        return match (a == 0, c == 0) {
            (true, true) => gss,  // (ss|ss)
            (true, false) => gsp, // (ss|pp)
            (false, true) => gsp, // (pp|ss)
            (false, false) => {
                if a == c {
                    gpp // (pp|pp)
                } else {
                    gp2 // (pp|p'p')
                }
            }
        };
    }
    // Off-diagonal-pair cases: sort bra/ket index pairs.
    let (ba, bb) = (a.min(b), a.max(b));
    let (kc, kd) = (c.min(d), c.max(d));
    // (s p_i | s p_i) = H_sp
    if ba == 0 && bb != 0 && kc == 0 && kd != 0 && bb == kd {
        return hsp;
    }
    // (p_i p_j | p_i p_j) = ½(G_pp − G_p2),  i ≠ j
    if ba != 0 && bb != 0 && ba != bb && ba == kc && bb == kd {
        return 0.5 * (gpp - gp2);
    }
    0.0
}

/// Build the spin-σ Fock matrix `F = H_core + J(p_tot) − K(p_spin)`.
pub fn build_fock_spin(
    molecule: &Molecule,
    basis: &Basis,
    params: &Pm6Parameters,
    core: &CoreHamiltonian,
    p_tot: &Matrix,
    p_spin: &Matrix,
) -> Result<Matrix> {
    let mut f = core.h_core.clone();
    add_two_electron(molecule, basis, params, core, p_tot, p_spin, &mut f)?;
    Ok(f)
}

/// Add `J(p_tot) − K(p_spin)` to `f`.
pub(crate) fn add_two_electron(
    molecule: &Molecule,
    basis: &Basis,
    params: &Pm6Parameters,
    core: &CoreHamiltonian,
    p_tot: &Matrix,
    p_spin: &Matrix,
    f: &mut Matrix,
) -> Result<()> {
    // One-center (intra-atomic) contributions.
    for (ia, atom) in molecule.atoms.iter().enumerate() {
        let elem = params.element(atom.z)?;
        let off = basis.atom_offset[ia];
        let n = basis.atom_norb[ia];
        let (gss, gsp, gpp, gp2, hsp) = (elem.g_ss, elem.g_sp, elem.g_pp, elem.g_p2, elem.h_sp);
        // For d elements the one-center (ab|cd) come from the spd Slater–Condon
        // table; for s/p elements the closed-form parameters suffice.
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
                        // Coulomb (μν|λσ) from total density.
                        acc += p_tot[(off + la, off + si)] * oc(mu, nu, la, si);
                        // Exchange (μλ|νσ) from same-spin density.
                        acc -= p_spin[(off + la, off + si)] * oc(mu, la, nu, si);
                    }
                }
                f[(off + mu, off + nu)] += acc;
            }
        }
    }

    // Two-center (inter-atomic) contributions — the SCF's hot loop.
    //
    // Parallel over pairs, but **not** by writing into `f` from several threads: a pair
    // `(a, b)` adds to atom `a`'s diagonal block and atom `b`'s, and every other pair
    // touching either atom adds to the same blocks. The two ways out of that are per-thread
    // `O(nao²)` accumulators — gigabytes at 1500 atoms — or visiting each pair twice under a
    // row-atom decomposition. Neither is necessary here: the per-pair *contributions* are
    // independent, so they are computed in parallel, collected **in pair order**, and
    // scattered serially.
    //
    // Collecting in order is what keeps this bit-identical. A rayon `reduce` would associate
    // the sums according to how the work happened to be scheduled, so `f` would move in its
    // last bits between runs; scattering in pair order performs exactly the additions the
    // serial loop performed, in exactly its order.
    //
    // Chunked so the scratch is bounded: a pair's three blocks are at most `3 × 81` doubles,
    // so a chunk of 2048 pairs is a few megabytes regardless of system size.
    const PAIR_CHUNK: usize = 2048;
    let mut blocks: Vec<PairContribution> = Vec::with_capacity(PAIR_CHUNK);
    for chunk in core.pairs.chunks(PAIR_CHUNK) {
        blocks.clear();
        chunk
            .par_iter()
            .map(|pair| {
                let te = &pair.te;
                let (oa, ob) = (basis.atom_offset[pair.a], basis.atom_offset[pair.b]);
                let (na, nb) = (te.norb_i, te.norb_j);
                let mut out = PairContribution::default();

                // Coulomb J from total density, onto atom `a`'s block.
                for mu in 0..na {
                    for nu in 0..na {
                        let mut acc = 0.0;
                        for la in 0..nb {
                            for si in 0..nb {
                                acc += p_tot[(ob + la, ob + si)] * te.two_e(mu, nu, la, si);
                            }
                        }
                        out.j_a[mu * na + nu] = acc;
                    }
                }
                // ...and onto atom `b`'s.
                for la in 0..nb {
                    for si in 0..nb {
                        let mut acc = 0.0;
                        for mu in 0..na {
                            for nu in 0..na {
                                acc += p_tot[(oa + mu, oa + nu)] * te.two_e(mu, nu, la, si);
                            }
                        }
                        out.j_b[la * nb + si] = acc;
                    }
                }
                // Exchange K from same-spin density:
                // F(μ_a, λ_b) −= Σ P^σ(ν_a, σ_b) (μν|λσ).
                for mu in 0..na {
                    for la in 0..nb {
                        let mut acc = 0.0;
                        for nu in 0..na {
                            for si in 0..nb {
                                acc += p_spin[(oa + nu, ob + si)] * te.two_e(mu, nu, la, si);
                            }
                        }
                        out.k_ab[mu * nb + la] = -acc;
                    }
                }
                out
            })
            .collect_into_vec(&mut blocks);

        for (pair, out) in chunk.iter().zip(&blocks) {
            let te = &pair.te;
            let (oa, ob) = (basis.atom_offset[pair.a], basis.atom_offset[pair.b]);
            let (na, nb) = (te.norb_i, te.norb_j);
            for mu in 0..na {
                for nu in 0..na {
                    f[(oa + mu, oa + nu)] += out.j_a[mu * na + nu];
                }
            }
            for la in 0..nb {
                for si in 0..nb {
                    f[(ob + la, ob + si)] += out.j_b[la * nb + si];
                }
            }
            for mu in 0..na {
                for la in 0..nb {
                    // `+=` rather than `=`: the resonance term `β·S` is already sitting in
                    // this off-diagonal block, put there by the core Hamiltonian.
                    f[(oa + mu, ob + la)] += out.k_ab[mu * nb + la];
                    f[(ob + la, oa + mu)] = f[(oa + mu, ob + la)];
                }
            }
        }
    }

    Ok(())
}

/// One atom pair's contribution to the Fock matrix, before it is scattered.
///
/// Fixed-size rather than heap-allocated: an atom carries at most nine orbitals, so every
/// block fits in `9 × 9`, and a pair list of a million entries would otherwise mean a million
/// allocations per SCF iteration.
#[derive(Clone)]
struct PairContribution {
    /// Coulomb onto atom `a`'s diagonal block, `n_a × n_a` row-major.
    j_a: [f64; 81],
    /// Coulomb onto atom `b`'s diagonal block, `n_b × n_b`.
    j_b: [f64; 81],
    /// Exchange onto the `(a, b)` off-diagonal block, `n_a × n_b`.
    k_ab: [f64; 81],
}

impl Default for PairContribution {
    fn default() -> Self {
        Self {
            j_a: [0.0; 81],
            j_b: [0.0; 81],
            k_ab: [0.0; 81],
        }
    }
}

/// CPHF **response** two-electron operator `G(∂P) = J(∂P) − K(½ ∂P)` (RHF), i.e.
/// the Fock built from the response density with **no** `H_core`. Optional
/// `pair_sw` gives a per-`core.pairs` switch factor in `[0,1]`; a pair with
/// factor 0 is skipped entirely (the CPHF/Hessian distance cutoff). `None`
/// applies every pair at full weight → bit-identical to `build_fock(∂P) − H_core`.
/// The one-center (intra-atomic) block is always exact and full (it is O(N), not
/// the bottleneck).
pub fn response_fock_rhf(
    molecule: &Molecule,
    basis: &Basis,
    params: &Pm6Parameters,
    core: &CoreHamiltonian,
    dp: &Matrix,
    pair_sw: Option<&[f64]>,
) -> Result<Matrix> {
    let nao = basis.nao;
    let mut f = Matrix::zeros(nao, nao);

    // One-center (intra-atomic) J − K, spin ½ (RHF).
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
                        acc += dp[(off + la, off + si)] * oc(mu, nu, la, si);
                        acc -= 0.5 * dp[(off + la, off + si)] * oc(mu, la, nu, si);
                    }
                }
                f[(off + mu, off + nu)] += acc;
            }
        }
    }

    // Two-center, with the per-pair distance switch.
    for (idx, pair) in core.pairs.iter().enumerate() {
        let sw = pair_sw.map_or(1.0, |s| s[idx]);
        if sw == 0.0 {
            continue;
        }
        let (a, b) = (pair.a, pair.b);
        let te = &pair.te;
        let (oa, ob) = (basis.atom_offset[a], basis.atom_offset[b]);
        let (na, nb) = (te.norb_i, te.norb_j);
        for mu in 0..na {
            for nu in 0..na {
                let mut acc = 0.0;
                for la in 0..nb {
                    for si in 0..nb {
                        acc += dp[(ob + la, ob + si)] * te.two_e(mu, nu, la, si);
                    }
                }
                f[(oa + mu, oa + nu)] += sw * acc;
            }
        }
        for la in 0..nb {
            for si in 0..nb {
                let mut acc = 0.0;
                for mu in 0..na {
                    for nu in 0..na {
                        acc += dp[(oa + mu, oa + nu)] * te.two_e(mu, nu, la, si);
                    }
                }
                f[(ob + la, ob + si)] += sw * acc;
            }
        }
        for mu in 0..na {
            for la in 0..nb {
                let mut acc = 0.0;
                for nu in 0..na {
                    for si in 0..nb {
                        acc += 0.5 * dp[(oa + nu, ob + si)] * te.two_e(mu, nu, la, si);
                    }
                }
                let v = -sw * acc;
                f[(oa + mu, ob + la)] += v;
                f[(ob + la, oa + mu)] = f[(oa + mu, ob + la)];
            }
        }
    }
    Ok(f)
}

/// RHF (closed-shell) Fock: `F = H_core + J(P) − K(½P)`.
pub fn build_fock(
    molecule: &Molecule,
    basis: &Basis,
    params: &Pm6Parameters,
    core: &CoreHamiltonian,
    density: &Matrix,
) -> Result<Matrix> {
    let mut half = density.clone();
    for v in half.as_mut_slice() {
        *v *= 0.5;
    }
    build_fock_spin(molecule, basis, params, core, density, &half)
}
