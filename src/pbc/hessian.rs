// SPDX-License-Identifier: GPL-3.0-or-later

//! Analytic second derivatives of a periodic Γ-point calculation, including the
//! coupled-perturbed (CPHF) orbital response.
//!
//! # What is different from the molecular Hessian
//!
//! Structurally, very little — and that is the point. The energy is still a sum
//! over pairs, so the second derivative is still a sum of `3 × 3` blocks
//! scattered onto the atoms at each end. What changes is which pairs there are
//! and how a displacement reaches them.
//!
//! **A pair is `(a, b, T)`.** Its energy depends on `d = R_b + T − R_a`, so
//! displacing atom `c` changes it by `s_c = [c = b] − [c = a]`. Writing it that
//! way rather than as two cases handles the one case that is easy to get wrong:
//! for a **self-image** pair, `a = b` and `d = T` regardless of where the atom
//! is. Such a pair contributes nothing to any derivative, and `s_c = 0` says so
//! without a special case.
//!
//! **The response has a long-range part.** The monopole potential `φ` that the
//! Ewald sum puts on the Fock diagonal depends on the net atomic charges, and
//! those depend on the density — so `∂F/∂P` carries a term the molecular kernel
//! has no analogue for. It enters as `δφ_a = Σ_b M_ab δq_b` with `M` the Ewald
//! potential between atom pairs, and it is not optional: leaving it out makes
//! the response wrong for exactly the polar and charged cells that need periodic
//! boundary conditions in the first place.
//!
//! # What is reused rather than rewritten
//!
//! The response Fock is the periodic Fock builder evaluated at `∂P`. `F` is
//! `H + J(P) − K(½P)` and `H` does not depend on `P`, so
//! `G(∂P) = F(∂P, ½∂P) − H` exactly — no second implementation of the two-electron
//! assembly, and in particular no second chance to get the self-image
//! double-counting rule wrong.
//!
//! # Scope
//!
//! Γ-point, closed shell. A cell small enough to need `k`-point sampling is
//! refused for the same reason [`crate::pbc::scf::run_pm6_periodic`] refuses it:
//! at one `k` the density matrix cannot decay, and a Hessian built on that
//! density would inherit the error.

use crate::basis::Basis;
use crate::constants::PM6_EV;
use crate::dual::{Dual, Scalar};
use crate::dual2::Dual2;
use crate::error::{Pm6Error, Result};
use crate::gradient::resonance_beta;
use crate::linalg::Matrix;
use crate::math::Vec3;
use crate::params::Pm6Parameters;
use crate::pbc::fock::net_atomic_charges;
use crate::pbc::hamiltonian::{build_core_periodic, PeriodicCore, PeriodicPairs};
use crate::pbc::scf::{run_pm6_periodic, PeriodicOptions, PeriodicResult};
use crate::pbc::Cell;
use crate::system::Molecule;
use rayon::prelude::*;

/// A Cartesian `3 × 3` tensor: a polarizability, a dielectric tensor, or one atom's Born
/// effective charge. Indexed `[α][β]`, and **not** symmetric in general — `Z*` is not.
pub type Tensor3 = [[f64; 3]; 3];

/// A periodic Γ-point Hessian and the solution it was built from.
#[derive(Clone, Debug)]
pub struct PeriodicHessian {
    pub scf: PeriodicResult,
    /// `∂²E/∂R∂R` in eV/Bohr², `3N × 3N`.
    pub hessian: Matrix,
}

/// Sign with which displacing atom `c` moves the pair vector `R_b + T − R_a`.
///
/// Zero for a self-image pair, which is the whole reason this is a function.
#[inline]
fn pair_sign(c: usize, a: usize, b: usize) -> f64 {
    f64::from(u8::from(c == b)) - f64::from(u8::from(c == a))
}

/// The long-range monopole coupling `M_ab = ∂φ_a / ∂q_b` (eV per electron).
///
/// One Ewald evaluation per atom, with a unit charge on that atom, minus the
/// bare `1/r` of the pairs the short-range integrals already carry — the same
/// subtraction [`crate::pbc::fock::long_range_potential`] makes, so the two stay
/// consistent by construction.
fn monopole_coupling(
    molecule: &Molecule,
    pairs: &PeriodicPairs,
    cell: &Cell,
    settings: &crate::repulsion::PeriodicElectrostatics,
) -> Option<Matrix> {
    let nat = molecule.atoms.len();
    let positions: Vec<Vec3> = molecule.atoms.iter().map(|a| a.position).collect();
    let mut m = Matrix::zeros(nat, nat);
    for b in 0..nat {
        let mut probe = vec![0.0; nat];
        probe[b] = 1.0;
        let ew = crate::pbc::ewald(&positions, &probe, cell, &settings.ewald, settings.charged)?;
        for a in 0..nat {
            m[(a, b)] = ew.potential[a] * PM6_EV;
        }
    }
    for pair in &pairs.pairs {
        if pair.r <= 0.0 {
            continue;
        }
        let inv = PM6_EV / pair.r;
        m[(pair.a, pair.b)] -= inv;
        m[(pair.b, pair.a)] -= inv;
    }
    Some(m)
}

/// Second-order pair data for one periodic pair, in the orientation the integral
/// kernels want.
pub(crate) struct Pair2 {
    pub(crate) a: usize,
    pub(crate) b: usize,
    pub(crate) te: crate::integrals::PairTwoElecG<Dual2>,
    pub(crate) s: [[Dual2; 9]; 9],
}

pub(crate) fn pair_dual2_pub(
    molecule: &Molecule,
    params: &Pm6Parameters,
    u: usize,
    v: usize,
    shift: Vec3,
) -> Result<Pair2> {
    let eu = params.element(molecule.atoms[u].z)?;
    let ev = params.element(molecule.atoms[v].z)?;
    let d_pair = eu.has_d() || ev.has_d() || eu.n_orb == 0 || ev.n_orb == 0;
    // The sp kernel wants the p-bearing atom first; the spd kernel does not care.
    let swap = !d_pair && !eu.has_p() && ev.has_p();
    let (a, b, disp) = if swap {
        (v, u, Vec3::zero() - shift)
    } else {
        (u, v, shift)
    };
    let ea = params.element(molecule.atoms[a].z)?;
    let eb = params.element(molecule.atoms[b].z)?;
    let pa = molecule.atoms[a].position;
    let pb = molecule.atoms[b].position + disp;
    let dvec = [
        Dual2::var(pb.x - pa.x, 0),
        Dual2::var(pb.y - pa.y, 1),
        Dual2::var(pb.z - pa.z, 2),
    ];
    let (te, s) = if d_pair {
        (
            crate::integrals_d::pair_two_electron_spd::<Dual2>(ea, eb, dvec),
            crate::overlap::diatom_overlap_spd::<Dual2>(ea, eb, dvec),
        )
    } else {
        (
            crate::integrals::pair_two_electron_g::<Dual2>(ea, eb, dvec),
            crate::overlap::embed4_g(crate::overlap::diatom_overlap_dual2(ea, pa, eb, pb)?),
        )
    };
    Ok(Pair2 { a, b, te, s })
}

/// First-order pair data, same orientation convention as [`pair_dual2`].
///
/// Visible to [`crate::pbc::dfpt`], which needs the same per-pair first derivatives with a
/// wavevector phase attached.
pub(crate) struct Pair1 {
    pub(crate) a: usize,
    pub(crate) b: usize,
    pub(crate) te: crate::integrals::PairTwoElecG<Dual>,
    pub(crate) s: [[Dual; 9]; 9],
}

pub(crate) fn pair_dual1(
    molecule: &Molecule,
    params: &Pm6Parameters,
    u: usize,
    v: usize,
    shift: Vec3,
) -> Result<Pair1> {
    let eu = params.element(molecule.atoms[u].z)?;
    let ev = params.element(molecule.atoms[v].z)?;
    let d_pair = eu.has_d() || ev.has_d() || eu.n_orb == 0 || ev.n_orb == 0;
    let swap = !d_pair && !eu.has_p() && ev.has_p();
    let (a, b, disp) = if swap {
        (v, u, Vec3::zero() - shift)
    } else {
        (u, v, shift)
    };
    let ea = params.element(molecule.atoms[a].z)?;
    let eb = params.element(molecule.atoms[b].z)?;
    let pa = molecule.atoms[a].position;
    let pb = molecule.atoms[b].position + disp;
    let dvec = [
        Dual::var(pb.x - pa.x, 0),
        Dual::var(pb.y - pa.y, 1),
        Dual::var(pb.z - pa.z, 2),
    ];
    let (te, s) = if d_pair {
        (
            crate::integrals_d::pair_two_electron_spd::<Dual>(ea, eb, dvec),
            crate::overlap::diatom_overlap_spd::<Dual>(ea, eb, dvec),
        )
    } else {
        (
            crate::integrals::pair_two_electron_g::<Dual>(ea, eb, dvec),
            crate::overlap::embed4_g(crate::overlap::diatom_overlap_dual(ea, pa, eb, pb)?),
        )
    };
    Ok(Pair1 { a, b, te, s })
}

/// The fixed-density (“skeleton”) second derivative, over periodic image pairs.
pub(crate) fn skeleton_hessian(
    molecule: &Molecule,
    params: &Pm6Parameters,
    basis: &Basis,
    cell: &Cell,
    pairs: &PeriodicPairs,
    p: &Matrix,
    cutoff: f64,
) -> Result<Matrix> {
    let nat = molecule.atoms.len();
    let ndof = 3 * nat;
    let mut hess = Matrix::zeros(ndof, ndof);

    for pr in &pairs.pairs {
        // A self-image pair's vector is the lattice translation, which no atomic
        // displacement changes.
        if pr.a == pr.b {
            continue;
        }
        let shift = Vec3::new(pr.shift[0], pr.shift[1], pr.shift[2]);
        let pd = pair_dual2_pub(molecule, params, pr.a, pr.b, shift)?;
        let (a, b) = (pd.a, pd.b);
        let ea = params.element(molecule.atoms[a].z)?;
        let eb = params.element(molecule.atoms[b].z)?;
        let (oa, ob) = (basis.atom_offset[a], basis.atom_offset[b]);
        let (na, nb) = (basis.atom_norb[a], basis.atom_norb[b]);

        let mut epair = Dual2::constant(0.0);
        for i in 0..na {
            let bi = resonance_beta(ea, basis.aos[oa + i].orb);
            for j in 0..nb {
                let bj = resonance_beta(eb, basis.aos[ob + j].orb);
                epair = epair + pd.s[i][j] * (p[(oa + i, ob + j)] * (bi + bj));
            }
        }
        for i in 0..na {
            for j in 0..na {
                epair = epair + pd.te.e1b(i, j) * p[(oa + i, oa + j)];
            }
        }
        for k in 0..nb {
            for l in 0..nb {
                epair = epair + pd.te.e2a(k, l) * p[(ob + k, ob + l)];
            }
        }
        for mu in 0..na {
            for nu in 0..na {
                for la in 0..nb {
                    for si in 0..nb {
                        let coul = p[(oa + mu, oa + nu)] * p[(ob + la, ob + si)];
                        let exch = -0.5 * p[(oa + mu, ob + la)] * p[(oa + nu, ob + si)];
                        epair = epair + pd.te.two_e(mu, nu, la, si) * (coul + exch);
                    }
                }
            }
        }
        scatter(&mut hess, a, b, &epair.h);
    }

    // Core-core, over the same neighbour list the energy summed.
    {
        use crate::neighbors::NeighborList;
        use crate::repulsion::pair_core_energy_scalar;
        let positions: Vec<Vec3> = molecule.atoms.iter().map(|a| a.position).collect();
        let list = NeighborList::build(&positions, Some(cell), cutoff);
        for np in list.pairs() {
            if np.i == np.j && np.shift == [0.0, 0.0, 0.0] {
                continue;
            }
            if np.i == np.j {
                continue; // self-image: the distance is fixed by the lattice
            }
            let (zi, zj) = (molecule.atoms[np.i].z, molecule.atoms[np.j].z);
            let (ei, ej) = (params.element(zi)?, params.element(zj)?);
            let shift = Vec3::new(np.shift[0], np.shift[1], np.shift[2]);
            let d = molecule.atoms[np.j].position + shift - molecule.atoms[np.i].position;
            let dvec = [Dual2::var(d.x, 0), Dual2::var(d.y, 1), Dual2::var(d.z, 2)];
            let r = (dvec[0] * dvec[0] + dvec[1] * dvec[1] + dvec[2] * dvec[2]).sqrt();
            let e = pair_core_energy_scalar::<Dual2>(params, ei, ej, zi, zj, r);
            scatter(&mut hess, np.i, np.j, &e.h);
        }
    }

    Ok(hess)
}

/// Scatter a pair's `3 × 3` second-derivative block onto the two atoms.
fn scatter(hess: &mut Matrix, a: usize, b: usize, block: &[[f64; 3]; 3]) {
    for (i, row) in block.iter().enumerate() {
        for (j, val) in row.iter().enumerate() {
            hess[(3 * a + i, 3 * a + j)] += val;
            hess[(3 * b + i, 3 * b + j)] += val;
            hess[(3 * a + i, 3 * b + j)] -= val;
            hess[(3 * b + i, 3 * a + j)] -= val;
        }
    }
}

/// `∂F/∂R_c` for every atom and axis, as full AO matrices.
///
/// Kept as full matrices rather than projected immediately: the periodic pair
/// list is walked once and every pair contributes to both its endpoints, which
/// is cheaper than the molecular routine's walk-per-atom and costs `O(N · N_AO²)`
/// memory that a Hessian-sized system can afford.
pub(crate) fn skeleton_fock_pub(
    molecule: &Molecule,
    params: &Pm6Parameters,
    basis: &Basis,
    pairs: &PeriodicPairs,
    p: &Matrix,
    coupling: Option<&Matrix>,
) -> Result<Vec<Matrix>> {
    let nat = molecule.atoms.len();
    let nao = basis.nao;
    let mut out: Vec<Matrix> = (0..3 * nat).map(|_| Matrix::zeros(nao, nao)).collect();

    for pr in &pairs.pairs {
        if pr.a == pr.b {
            continue;
        }
        let shift = Vec3::new(pr.shift[0], pr.shift[1], pr.shift[2]);
        let pd = pair_dual1(molecule, params, pr.a, pr.b, shift)?;
        let (a, b) = (pd.a, pd.b);
        let ea = params.element(molecule.atoms[a].z)?;
        let eb = params.element(molecule.atoms[b].z)?;
        let (oa, ob) = (basis.atom_offset[a], basis.atom_offset[b]);
        let (na, nb) = (basis.atom_norb[a], basis.atom_norb[b]);

        for c in [a, b] {
            let sign = pair_sign(c, a, b);
            if sign == 0.0 {
                continue;
            }
            for axis in 0..3 {
                let fm = &mut out[3 * c + axis];
                for i in 0..na {
                    let bi = resonance_beta(ea, basis.aos[oa + i].orb);
                    for j in 0..nb {
                        let bj = resonance_beta(eb, basis.aos[ob + j].orb);
                        let val = sign * 0.5 * (bi + bj) * pd.s[i][j].d[axis];
                        fm[(oa + i, ob + j)] += val;
                        fm[(ob + j, oa + i)] += val;
                    }
                }
                for i in 0..na {
                    for j in 0..na {
                        fm[(oa + i, oa + j)] += sign * pd.te.e1b(i, j).d[axis];
                    }
                }
                for k in 0..nb {
                    for l in 0..nb {
                        fm[(ob + k, ob + l)] += sign * pd.te.e2a(k, l).d[axis];
                    }
                }
                for mu in 0..na {
                    for nu in 0..na {
                        let mut acc = 0.0;
                        for la in 0..nb {
                            for si in 0..nb {
                                acc += p[(ob + la, ob + si)] * pd.te.two_e(mu, nu, la, si).d[axis];
                            }
                        }
                        fm[(oa + mu, oa + nu)] += sign * acc;
                    }
                }
                for la in 0..nb {
                    for si in 0..nb {
                        let mut acc = 0.0;
                        for mu in 0..na {
                            for nu in 0..na {
                                acc += p[(oa + mu, oa + nu)] * pd.te.two_e(mu, nu, la, si).d[axis];
                            }
                        }
                        fm[(ob + la, ob + si)] += sign * acc;
                    }
                }
                for mu in 0..na {
                    for la in 0..nb {
                        let mut acc = 0.0;
                        for nu in 0..na {
                            for si in 0..nb {
                                acc += p[(oa + nu, ob + si)] * pd.te.two_e(mu, nu, la, si).d[axis];
                            }
                        }
                        let val = sign * (-0.5 * acc);
                        fm[(oa + mu, ob + la)] += val;
                        fm[(ob + la, oa + mu)] += val;
                    }
                }
            }
        }
    }

    // The long-range potential moves with the geometry too, and the Fock carries
    // it as `−φ_a` on atom `a`'s diagonal. Leaving this out costs nothing on the
    // strong intramolecular force constants and shows up as a ~25% error on the
    // weak couplings *between* molecules — which is where the long-range term is
    // the whole interaction.
    if let Some(dphi) = coupling {
        for c in 0..nat {
            for axis in 0..3 {
                let fm = &mut out[3 * c + axis];
                for ia in 0..nat {
                    let off = basis.atom_offset[ia];
                    let v = dphi[(3 * c + axis, ia)];
                    for mu in 0..basis.atom_norb[ia] {
                        fm[(off + mu, off + mu)] -= v;
                    }
                }
            }
        }
    }
    Ok(out)
}

/// `∂φ_a/∂R_c` at frozen charges, as a `3N × N` matrix.
///
/// Central differences of the analytic long-range potential — the same
/// construction the strain derivative and the phonon force constants use: the
/// differentiated quantity is analytic, only the outer derivative is numerical.
fn long_range_potential_derivatives(
    molecule: &Molecule,
    params: &Pm6Parameters,
    basis: &Basis,
    cell: &Cell,
    options: &PeriodicOptions,
    charges: &[f64],
    step: f64,
) -> Result<Matrix> {
    let nat = molecule.atoms.len();
    let mut out = Matrix::zeros(3 * nat, nat);

    let potential_at = |m: &Molecule| -> Result<Vec<f64>> {
        let core = build_core_periodic(m, basis, params, Some(cell), options.integral_cutoff)?;
        crate::pbc::fock::long_range_potential(
            m,
            &core.pairs,
            charges,
            cell,
            &options.electrostatics,
        )
        .ok_or_else(|| Pm6Error::InvalidInput("periodic electrostatics unavailable".to_string()))
    };

    for c in 0..nat {
        for axis in 0..3 {
            let mut plus = molecule.clone();
            let mut minus = molecule.clone();
            for (m, sign) in [(&mut plus, 1.0), (&mut minus, -1.0)] {
                let p = &mut m.atoms[c].position;
                match axis {
                    0 => p.x += sign * step,
                    1 => p.y += sign * step,
                    _ => p.z += sign * step,
                }
            }
            let pp = potential_at(&plus)?;
            let pm = potential_at(&minus)?;
            for ia in 0..nat {
                out[(3 * c + axis, ia)] = (pp[ia] - pm[ia]) / (2.0 * step);
            }
        }
    }
    Ok(out)
}

/// AO response density from the MO occupied–virtual coefficients, RHF weight.
///
/// `R = 2 (Cv U Coᵀ + Co Uᵀ Cvᵀ)`, as two matrix products plus a symmetrisation. Written out
/// as a `nao² × nvir × nocc` quadruple loop this is `O(M⁴)`, one order above the molecular
/// routine it mirrors ([`crate::hessian`]'s `ao_response_density_w`), and it runs once per
/// application of the CPHF operator — so that order was the periodic Hessian's, not just this
/// function's.
fn response_density(u: &Matrix, cv: &Matrix, co: &Matrix) -> Matrix {
    // Sequential: called per-perturbation inside what is (or is becoming) a parallel loop.
    let a = cv.matmul_seq(u); // nao × n_occ
    let mut r = a.matmul_transpose_seq(co); // nao × nao
    crate::hessian::add_transpose_in_place(&mut r);
    for x in r.as_mut_slice() {
        *x *= 2.0;
    }
    r
}

/// Project an AO matrix onto the occupied–virtual block: `Cvᵀ F Co`.
///
/// Two matrix products rather than the `nvir × nocc × nao²` quadruple loop this replaces —
/// the same `O(M³)` shape as [`crate::hessian`]'s `project_ov`.
fn project_ov(f: &Matrix, cv: &Matrix, co: &Matrix) -> Matrix {
    let m = f.matmul_seq(co); // nao × n_occ
    cv.transpose_matmul_seq(&m) // n_vir × n_occ
}

/// The periodic CPHF response operator applied to a trial `U`.
#[allow(clippy::too_many_arguments)]
fn apply_a(
    u: &Matrix,
    denom: &Matrix,
    cv: &Matrix,
    co: &Matrix,
    molecule: &Molecule,
    params: &Pm6Parameters,
    basis: &Basis,
    core: &PeriodicCore,
    cell: &Cell,
    coupling: Option<&Matrix>,
) -> Result<Matrix> {
    let dp = response_density(u, cv, co);
    let mut half = dp.clone();
    for v in half.as_mut_slice() {
        *v *= 0.5;
    }
    // `F = H + J(P) − K(½P)` and `H` is density independent, so evaluating the
    // periodic Fock builder at `∂P` and subtracting `H` gives exactly `G(∂P)`.
    // Reusing it is what keeps the self-image bookkeeping identical to the SCF's.
    let mut g = crate::pbc::fock::build_fock_spin_periodic(
        molecule, basis, params, core, &dp, &half, None,
    )?;
    for (v, h) in g.as_mut_slice().iter_mut().zip(core.h_core.as_slice()) {
        *v -= h;
    }

    // The long-range monopole response: a change in the density changes the net
    // atomic charges, which changes the Madelung potential every orbital sits in.
    if let Some(m) = coupling {
        let nat = molecule.atoms.len();
        // `q = Z − population`, so a rise in population lowers the charge.
        let dq: Vec<f64> = (0..nat)
            .map(|ia| {
                let off = basis.atom_offset[ia];
                -(0..basis.atom_norb[ia])
                    .map(|mu| dp[(off + mu, off + mu)])
                    .sum::<f64>()
            })
            .collect();
        for (ia, &off) in basis.atom_offset.iter().enumerate().take(nat) {
            let mut dphi = 0.0;
            for (jb, dqj) in dq.iter().enumerate() {
                dphi += m[(ia, jb)] * dqj;
            }
            for mu in 0..basis.atom_norb[ia] {
                // The Fock carries `−φ` on the diagonal, so its response to a
                // change in the charges is `−δφ`. Getting this sign wrong leaves
                // a Hessian error proportional to the atomic charge and
                // independent of distance — which is invisible on a non-polar
                // system and reads as a partitioning error on a polar one.
                g[(off + mu, off + mu)] -= dphi;
            }
        }
    }
    let _ = cell;

    let mut out = project_ov(&g, cv, co);
    for (idx, ov) in out.as_mut_slice().iter_mut().enumerate() {
        *ov += u.as_slice()[idx] * (-denom.as_slice()[idx]);
    }
    Ok(out)
}

/// Solve the periodic CPHF equations for one perturbation by preconditioned
/// conjugate gradient.
#[allow(clippy::too_many_arguments)]
fn solve_cphf(
    g: &Matrix,
    denom: &Matrix,
    cv: &Matrix,
    co: &Matrix,
    molecule: &Molecule,
    params: &Pm6Parameters,
    basis: &Basis,
    core: &PeriodicCore,
    cell: &Cell,
    coupling: Option<&Matrix>,
) -> Result<Matrix> {
    let n = g.as_slice().len();
    let precond = |v: &Matrix| -> Matrix {
        let mut o = v.clone();
        for (x, d) in o.as_mut_slice().iter_mut().zip(denom.as_slice()) {
            // `−denom = ε_a − ε_i > 0` for an aufbau reference.
            let gap = -*d;
            if gap.abs() > 1.0e-9 {
                *x /= gap;
            } else {
                *x = 0.0;
            }
        }
        o
    };

    // The right-hand side is **minus** the skeleton derivative Fock. `A[U] = −G`
    // is what makes `U` the response that cancels it at the fixed point; solving
    // `A[U] = +G` converges just as happily to the negative of the answer, and
    // the only visible symptom is a Hessian whose diagonal is too large by twice
    // the relaxation — which looks like a plausible Hessian.
    let mut b = g.clone();
    for v in b.as_mut_slice() {
        *v = -*v;
    }

    let mut x = precond(&b);
    let mut ax = apply_a(
        &x, denom, cv, co, molecule, params, basis, core, cell, coupling,
    )?;
    let mut r = b.clone();
    for (rv, av) in r.as_mut_slice().iter_mut().zip(ax.as_slice()) {
        *rv -= av;
    }
    let mut z = precond(&r);
    let mut p = z.clone();
    let mut rz: f64 = r
        .as_slice()
        .iter()
        .zip(z.as_slice())
        .map(|(a, b)| a * b)
        .sum();

    let target = 1.0e-10
        * b.as_slice()
            .iter()
            .map(|v| v * v)
            .sum::<f64>()
            .sqrt()
            .max(1.0e-12);
    for _ in 0..(4 * n).clamp(30, 400) {
        let resid = r.as_slice().iter().map(|v| v * v).sum::<f64>().sqrt();
        if resid < target {
            break;
        }
        ax = apply_a(
            &p, denom, cv, co, molecule, params, basis, core, cell, coupling,
        )?;
        let pap: f64 = p
            .as_slice()
            .iter()
            .zip(ax.as_slice())
            .map(|(a, b)| a * b)
            .sum();
        if pap.abs() < 1.0e-300 {
            break;
        }
        let alpha = rz / pap;
        for (xv, pv) in x.as_mut_slice().iter_mut().zip(p.as_slice()) {
            *xv += alpha * pv;
        }
        for (rv, av) in r.as_mut_slice().iter_mut().zip(ax.as_slice()) {
            *rv -= alpha * av;
        }
        z = precond(&r);
        let rz_new: f64 = r
            .as_slice()
            .iter()
            .zip(z.as_slice())
            .map(|(a, b)| a * b)
            .sum();
        let beta = rz_new / rz;
        rz = rz_new;
        for (pv, zv) in p.as_mut_slice().iter_mut().zip(z.as_slice()) {
            *pv = zv + beta * *pv;
        }
    }
    Ok(x)
}

/// Analytic Γ-point Hessian of a periodic system, with the CPHF orbital response.
pub fn periodic_hessian(
    molecule: &Molecule,
    params: &Pm6Parameters,
    cell: &Cell,
    options: &PeriodicOptions,
) -> Result<PeriodicHessian> {
    let scf = run_pm6_periodic(molecule, params, cell, options)?;
    if scf.unrestricted {
        return Err(Pm6Error::InvalidInput(
            "the periodic analytic Hessian is closed-shell only; use phonons() for \
             an open-shell cell"
                .to_string(),
        ));
    }
    let basis = Basis::build(molecule, params)?;
    let nat = molecule.atoms.len();
    let ndof = 3 * nat;
    let pairs = PeriodicPairs::build(molecule, params, Some(cell), options.integral_cutoff)?;
    let core = build_core_periodic(
        molecule,
        &basis,
        params,
        Some(cell),
        options.integral_cutoff,
    )?;

    let p = scf.density.clone();
    let mut hess = skeleton_hessian(
        molecule,
        params,
        &basis,
        cell,
        &pairs,
        &p,
        options.integral_cutoff,
    )?;

    // Long-range monopole second derivative, at frozen charges. Central
    // differences of the **analytic** Ewald gradient: the differentiated
    // quantity is analytic, only the outer derivative is numerical, which is the
    // same construction the strain derivative and the phonon force constants
    // already use.
    let charges = net_atomic_charges(molecule, &basis, params, &p)?;
    add_long_range_hessian(&mut hess, molecule, params, cell, options, &charges, 1.0e-4)?;

    // CPHF response.
    let n_occ = scf.n_occ;
    let nvir = basis.nao - n_occ;
    if nvir > 0 && n_occ > 0 {
        let c = &scf.mo_coeff;
        let eps = &scf.mo_energies;
        let mut cv = Matrix::zeros(basis.nao, nvir);
        let mut co = Matrix::zeros(basis.nao, n_occ);
        for mu in 0..basis.nao {
            for a in 0..nvir {
                cv[(mu, a)] = c[(mu, n_occ + a)];
            }
            for i in 0..n_occ {
                co[(mu, i)] = c[(mu, i)];
            }
        }
        let mut denom = Matrix::zeros(nvir, n_occ);
        for a in 0..nvir {
            for i in 0..n_occ {
                denom[(a, i)] = eps[i] - eps[n_occ + a];
            }
        }

        // Two different long-range objects, and they do different jobs.
        //
        // coupling is the *response* kernel: how the Madelung potential moves
        // when the density does. dphi is the *skeleton* derivative: how it
        // moves when the atoms do, at frozen charges. Confusing the two, or
        // omitting either, leaves the intramolecular force constants correct and
        // the intermolecular ones wrong.
        let coupling = monopole_coupling(molecule, &core.pairs, cell, &options.electrostatics);
        let dphi = long_range_potential_derivatives(
            molecule, params, &basis, cell, options, &charges, 1.0e-4,
        )?;
        let fock_derivs = skeleton_fock_pub(molecule, params, &basis, &pairs, &p, Some(&dphi))?;
        let gov: Vec<Matrix> = fock_derivs
            .iter()
            .map(|f| project_ov(f, &cv, &co))
            .collect();

        for b in 0..ndof {
            let ub = solve_cphf(
                &gov[b],
                &denom,
                &cv,
                &co,
                molecule,
                params,
                &basis,
                &core,
                cell,
                coupling.as_ref(),
            )?;
            for a in 0..ndof {
                hess[(a, b)] += 4.0 * gov[a].frobenius_dot(&ub);
            }
        }
    }

    // Symmetrise: the two halves differ only by accumulated round-off.
    for i in 0..ndof {
        for j in 0..i {
            let v = 0.5 * (hess[(i, j)] + hess[(j, i)]);
            hess[(i, j)] = v;
            hess[(j, i)] = v;
        }
    }

    // Classical D3/H4/X second derivatives, image aware.
    let mut corr_opts = options.scf.correction_options();
    corr_opts.cell = Some(*cell);
    if corr_opts.variant != crate::corrections::Variant::Pm6 {
        let ch = crate::hessian::correction_hessian_opts(molecule, corr_opts);
        for i in 0..ndof {
            for j in 0..ndof {
                hess[(i, j)] += ch[(i, j)];
            }
        }
    }

    Ok(PeriodicHessian { scf, hessian: hess })
}

/// The Hessian with the coupled-perturbed response left out.
///
/// Exposed so a test can measure how much the response contributes. A Hessian
/// that matched finite differences only because the response happened to be
/// negligible would look correct and be untested, so the size of the term is
/// worth pinning alongside the total.
#[doc(hidden)]
pub fn skeleton_only_hessian_for_test(
    molecule: &Molecule,
    params: &Pm6Parameters,
    cell: &Cell,
    options: &PeriodicOptions,
) -> Result<Matrix> {
    let scf = run_pm6_periodic(molecule, params, cell, options)?;
    let basis = Basis::build(molecule, params)?;
    let pairs = PeriodicPairs::build(molecule, params, Some(cell), options.integral_cutoff)?;
    let p = scf.density.clone();
    let mut hess = skeleton_hessian(
        molecule,
        params,
        &basis,
        cell,
        &pairs,
        &p,
        options.integral_cutoff,
    )?;
    let charges = net_atomic_charges(molecule, &basis, params, &p)?;
    add_long_range_hessian(&mut hess, molecule, params, cell, options, &charges, 1.0e-4)?;
    Ok(hess)
}

// ---------------------------------------------------------------------------
// k-point sampled Hessian at q = 0
// ---------------------------------------------------------------------------

/// A k-point sampled Hessian at `q = 0`, and the solution it came from.
#[derive(Clone, Debug)]
pub struct KpointHessian {
    pub scf: crate::pbc::kscf::KpointResult,
    /// `∂²E/∂R∂R` per cell, in eV/Bohr², `3N × 3N`.
    pub hessian: Matrix,
}

/// Analytic Hessian at `q = 0` for a **k-point sampled** cell.
///
/// # Why this is not the Γ routine with more points
///
/// At Γ the orbitals are real and each perturbation gives one real
/// coupled-perturbed problem. With a sampled zone the orbitals at each `k` are
/// complex, and — the part that matters — the problems at different `k` are **not
/// independent**. A displacement changes the density at every `k`, the density
/// changes the Fock matrix through a real-space sum, and that changed Fock is
/// felt back at every `k`. So this is one linear system over all `k` at once,
/// solved by iterating: assemble the response density from every `k`, push it
/// through the real-space response Fock, project it back at every `k`.
///
/// `q = 0` is what keeps it that size. A general `q` couples `k` to `k + q`,
/// which is a different and larger problem; for the observables that need it,
/// [`crate::pbc::phonon`] reaches every `q` from one set of supercell force
/// constants instead.
///
/// Closed shell only.
pub fn kpoint_hessian(
    molecule: &Molecule,
    params: &Pm6Parameters,
    cell: &Cell,
    options: &crate::pbc::kscf::KpointOptions,
) -> Result<KpointHessian> {
    // An unrestricted cell goes through DFPT at the zone centre instead.
    //
    // Not a fallback in the apologetic sense: `D(q = 0)` **is** this Hessian, and
    // `at_the_zone_centre_it_reproduces_the_analytic_hessian` pins the two against each other
    // for a closed shell. DFPT's response has been spin-resolved since 0.2.1 and is validated
    // against an open-shell supercell, so routing the open-shell case there is reusing a
    // solver that has already answered the three questions a UHF response has to answer —
    // Coulomb sees `Δp^α + Δp^β` while exchange sees only its own spin, the two channels are
    // one coupled fixed point, and each fills from its own `µ` — rather than writing a second
    // solver that would have to answer them again.
    let scf_probe = crate::pbc::kscf::run_pm6_kpoints(molecule, params, cell, options)?;
    if scf_probe.unrestricted {
        return kpoint_hessian_via_dfpt(molecule, params, cell, options, scf_probe);
    }
    drop(scf_probe);

    let ctx = prepare_kresponse(molecule, params, cell, options, "the k-point Hessian")?;
    let KResponse {
        scf,
        basis,
        pairs,
        core,
        p_spin,
        solved,
        coupling,
    } = &ctx;
    let nat = molecule.atoms.len();
    let ndof = 3 * nat;

    // The skeleton — the fixed-density second derivative — is obtained by
    // central differences of the **analytic** gradient evaluated at the frozen
    // density.
    //
    // Deliberately not a fourth hand-written copy of the pair term list. The
    // k-resolved energy weights a pair's resonance and exchange by `P^T` and its
    // Coulomb by `P⁰`, and every block goes into a particular place; getting one
    // of those wrong is precisely the class of bug that cost three separate
    // debugging rounds today, and it produces a plausible Hessian rather than an
    // obviously broken one. `kpoint_gradient_from_scf` already encodes all of it
    // and is validated against finite differences of the energy, so
    // differentiating *it* inherits that validation. The differentiated quantity
    // is analytic; only the outer derivative is numerical — the same
    // construction the phonon force constants use.
    // **Without the classical corrections.** `kpoint_gradient_from_scf` adds the D3/H4/X
    // gradient (`pbc::kgradient`), so differencing it would already carry their second
    // derivative — and the analytic `correction_hessian_opts` is added below, which counted
    // the whole classical correction **twice** for every `pm6-d3*` variant. Every existing
    // test of this routine used plain PM6, where the correction is identically zero, so
    // nothing caught it.
    //
    // Dropped here rather than below because the analytic form is exact and this one is a
    // finite difference: given the choice of which copy to keep, keep the better one.
    let mut electronic_only = options.clone();
    electronic_only.scf.variant = crate::corrections::Variant::Pm6;
    let mut hess = frozen_density_hessian(molecule, params, cell, &electronic_only, scf, 1.0e-4)?;

    // Skeleton Fock derivatives as real-space blocks, one set per degree of
    // freedom, then projected at every k. Same reasoning: differences of the
    // block builder the SCF itself uses, rather than a re-derivation of it.
    let deriv_blocks = frozen_density_fock_derivatives(
        molecule, params, basis, cell, options, scf, p_spin, 1.0e-4,
    )?;

    // Project each degree of freedom's Fock derivative onto the occupied–virtual space at
    // every `k`. Independent across degrees of freedom, so it runs in parallel; `collect`
    // puts the results back in degree-of-freedom order, which is the order the contraction
    // below walks them in, so nothing about the arithmetic changes.
    //
    // `into_par_iter` rather than `par_iter`: each `blocks` is a full real-space set,
    // `N_t · nao²` doubles, and consuming them lets each one be dropped as soon as it has
    // been projected instead of holding all `3N` alive alongside the whole of `gov`.
    let gov: Vec<PerK> = deriv_blocks
        .into_par_iter()
        .map(|blocks| {
            solved
                .iter()
                .map(|s| {
                    let (re, im) = blocks.bloch(&s.kp);
                    project_ov_complex(&re, &im, s)
                })
                .collect()
        })
        .collect();

    for b in 0..ndof {
        let ub = solve_cphf_k(
            &gov[b],
            solved,
            molecule,
            params,
            basis,
            cell,
            pairs,
            core,
            options,
            coupling.as_ref(),
        )?;
        for a in 0..ndof {
            let mut acc = 0.0;
            for (ik, s) in solved.iter().enumerate() {
                acc += s.kp.weight * gov[a][ik].dot(&ub[ik]);
            }
            hess[(a, b)] += 4.0 * acc;
        }
    }

    for i in 0..ndof {
        for j in 0..i {
            let v = 0.5 * (hess[(i, j)] + hess[(j, i)]);
            hess[(i, j)] = v;
            hess[(j, i)] = v;
        }
    }

    let mut corr_opts = options.scf.correction_options();
    corr_opts.cell = Some(*cell);
    if corr_opts.variant != crate::corrections::Variant::Pm6 {
        let ch = crate::hessian::correction_hessian_opts(molecule, corr_opts);
        for i in 0..ndof {
            for j in 0..ndof {
                hess[(i, j)] += ch[(i, j)];
            }
        }
    }

    let scf = scf.clone();
    Ok(KpointHessian { scf, hessian: hess })
}

/// The open-shell k-point Hessian, as `Φ(q = 0)` from the spin-resolved DFPT response.
///
/// The zone-centre force constants are the Hessian by definition — `Φ(q) = Σ_T Φ(T) e^{iq·T}`
/// at `q = 0` is `Σ_T Φ(T)`, which is what displacing an atom and every one of its images does.
/// The imaginary part vanishes there and is asserted to rather than assumed, because a nonzero
/// one would mean the translation set or the phases were wrong and the real part could not then
/// be trusted either.
fn kpoint_hessian_via_dfpt(
    molecule: &Molecule,
    params: &Pm6Parameters,
    cell: &Cell,
    options: &crate::pbc::kscf::KpointOptions,
    scf: crate::pbc::kscf::KpointResult,
) -> Result<KpointHessian> {
    let dfpt = crate::pbc::dfpt::DfptOptions::default();
    let fc =
        crate::pbc::dfpt::force_constants_at_q(molecule, params, cell, options, [0.0; 3], &dfpt)?;
    let ndof = 3 * molecule.atoms.len();
    debug_assert_eq!(fc.n, ndof);
    let worst_imaginary = fc.im.iter().fold(0.0_f64, |m, v| m.max(v.abs()));
    if worst_imaginary > 1.0e-6 {
        return Err(Pm6Error::InvalidInput(format!(
            "the zone-centre force constants came back with an imaginary part of \
             {worst_imaginary:.3e} eV/Bohr²; at `q = 0` it must vanish"
        )));
    }
    let mut hessian = Matrix::zeros(ndof, ndof);
    for i in 0..ndof {
        for j in 0..ndof {
            hessian[(i, j)] = fc.re[i * ndof + j];
        }
    }
    Ok(KpointHessian { scf, hessian })
}

/// Everything the periodic coupled-perturbed equations need, built once from a converged
/// k-point SCF.
///
/// Shared by the phonon Hessian and the field response rather than written twice. They differ
/// only in what they *perturb* — a nuclear displacement or a uniform field — and agree on every
/// piece of the reference: the same orbitals, the same gap, the same coupling. Two copies of
/// this setup would be two chances to sample a different reference, and a response taken at a
/// state that is not the SCF state is wrong in a way that still converges.
pub(crate) struct KResponse {
    pub(crate) scf: crate::pbc::kscf::KpointResult,
    pub(crate) basis: Basis,
    pub(crate) pairs: PeriodicPairs,
    pub(crate) core: crate::pbc::kscf::RealSpaceBlocks,
    /// The converged density blocks, halved to one spin.
    pub(crate) p_spin: crate::pbc::kscf::RealSpaceBlocks,
    pub(crate) solved: Vec<SolvedK>,
    pub(crate) coupling: Option<Matrix>,
}

/// Converge the k-point SCF and recover the band coefficients the response needs.
///
/// `what` names the caller in every refusal, so a user who asks for a polarizability is not
/// told about a Hessian.
pub(crate) fn prepare_kresponse(
    molecule: &Molecule,
    params: &Pm6Parameters,
    cell: &Cell,
    options: &crate::pbc::kscf::KpointOptions,
    what: &str,
) -> Result<KResponse> {
    use crate::linalg::hermitian_eigen;
    use crate::pbc::kscf::{build_core_blocks, build_fock_blocks, run_pm6_kpoints};

    let scf = run_pm6_kpoints(molecule, params, cell, options)?;
    if scf.unrestricted {
        return Err(Pm6Error::InvalidInput(format!(
            "{what} is closed-shell only"
        )));
    }
    let basis = Basis::build(molecule, params)?;
    let pairs = PeriodicPairs::build(molecule, params, Some(cell), options.integral_cutoff)?;
    let core = build_core_blocks(molecule, &basis, params, cell, &pairs)?;

    // Rebuild the converged Fock blocks, then diagonalise at every mesh point to
    // recover the coefficients the response needs. `KpointResult` keeps the
    // density, not the orbitals, so they are reconstructed rather than stored —
    // the density is what everything else needs and orbitals at every `k` would
    // be the largest thing in the result.
    let mut p_spin = scf.density_blocks.clone();
    for v in p_spin.h0.as_mut_slice() {
        *v *= 0.5;
    }
    for (_, m) in p_spin.ht.iter_mut() {
        for v in m.as_mut_slice() {
            *v *= 0.5;
        }
    }
    let lr_pairs = PeriodicPairs::build(molecule, params, Some(cell), options.integral_cutoff)?;
    let phi = crate::pbc::fock::long_range_potential(
        molecule,
        &lr_pairs,
        &scf.charges,
        cell,
        &options.electrostatics,
    )
    .ok_or_else(|| Pm6Error::InvalidInput("periodic electrostatics unavailable".to_string()))?;
    let fock = build_fock_blocks(
        molecule,
        &basis,
        params,
        cell,
        &pairs,
        &core,
        &scf.density,
        &p_spin.h0,
        &p_spin,
        Some(&phi),
    )?;

    // Sharp filling only, **checked against the occupations the SCF actually produced** rather
    // than assumed.
    //
    // Everything below partitions the bands into occupied and virtual by *index*: the lowest
    // `n_elec/2` at every `k` are taken as doubly occupied and the rest as empty. That is the
    // coupled-perturbed problem for an insulator and a different problem for anything else. The
    // gap guard further down catches a band crossing — an occupied band at or above a virtual
    // one — but a partially filled band that stays the highest at every `k` passes it while
    // being fractionally occupied, and the response would then be the response of a reference
    // the SCF never produced, with no warning.
    //
    // The test is on the occupations, not on whether smearing was requested: a smeared run on a
    // genuinely gapped cell comes out integral to machine precision and is allowed through,
    // which is the common case and the one a blanket "no smearing here" rule would have broken.
    //
    // `pbc::dfpt` has no such restriction — its occupation difference quotient carries the
    // Fermi-surface terms and its derivative limit covers the degenerate ones — so the message
    // points there rather than merely refusing.
    {
        // `KpointResult::occupations` is per **spin orbital**: 0 or 1, not 0 or 2. The default
        // smearing is Fermi–Dirac at 0.01 eV, which an insulator fills to 0 or 1 "to many
        // digits" — its own words — so the bar below is what separates that from a real
        // partial filling rather than from smearing being switched on.
        const FULL: f64 = 1.0;
        let mut worst = 0.0_f64;
        let mut where_ = (0usize, 0usize);
        for (ik, occ) in scf.occupations.iter().enumerate() {
            for (n, f) in occ.iter().enumerate() {
                let d = f.abs().min((FULL - f).abs());
                if d > worst {
                    worst = d;
                    where_ = (ik, n);
                }
            }
        }
        // Loose enough that ordinary smearing on a gapped cell passes, tight enough that a
        // genuinely partial band — which is O(0.1) or worse — cannot.
        if worst > 1.0e-4 {
            let (ik, n) = where_;
            return Err(Pm6Error::InvalidInput(format!(
                "{what} needs integer occupations, and this cell has a partially filled band: \
                 band {n} at k-point {ik} holds {:.6} of an electron per spin, {worst:.3e} from \
                 0 or 1. This route sorts bands into occupied and virtual by index, so it would \
                 solve the coupled-perturbed equations for a differently-filled reference than \
                 the one the SCF converged — a plausible answer to the wrong question. Use \
                 `phonons_dfpt`, whose response carries the fractional-occupation terms, or \
                 widen the gap. Smearing itself is not the problem: a smeared run on a gapped \
                 cell fills integrally and is accepted here.",
                scf.occupations[ik][n]
            )));
        }
    }

    // Electron count fixes how many bands are occupied.
    let mut z_total = 0.0;
    for atom in &molecule.atoms {
        z_total += params.element(atom.z)?.core_charge;
    }
    let n_elec = z_total - options.scf.charge;
    let n_occ = (n_elec / 2.0).round() as usize;
    if (n_elec / 2.0 - n_occ as f64).abs() > 1.0e-8 {
        return Err(Pm6Error::InvalidInput(format!(
            "{what} needs a closed shell with an even electron count"
        )));
    }
    let nvir = basis.nao - n_occ;
    if n_occ == 0 || nvir == 0 {
        return Err(Pm6Error::InvalidInput(format!(
            "{what} needs both occupied and virtual bands"
        )));
    }

    let mut solved: Vec<SolvedK> = Vec::with_capacity(options.mesh.len());
    for kp in &options.mesh.points {
        let (re, im) = fock.bloch(kp);
        let (eps, vr, vi) = hermitian_eigen(&re, &im)?;
        let mut co_re = Matrix::zeros(basis.nao, n_occ);
        let mut co_im = Matrix::zeros(basis.nao, n_occ);
        let mut cv_re = Matrix::zeros(basis.nao, nvir);
        let mut cv_im = Matrix::zeros(basis.nao, nvir);
        for mu in 0..basis.nao {
            for i in 0..n_occ {
                co_re[(mu, i)] = vr[(mu, i)];
                co_im[(mu, i)] = vi[(mu, i)];
            }
            for a in 0..nvir {
                cv_re[(mu, a)] = vr[(mu, n_occ + a)];
                cv_im[(mu, a)] = vi[(mu, n_occ + a)];
            }
        }
        let mut denom = Matrix::zeros(nvir, n_occ);
        for a in 0..nvir {
            for i in 0..n_occ {
                denom[(a, i)] = eps[i] - eps[n_occ + a];
            }
        }
        solved.push(SolvedK {
            kp: *kp,
            co_re,
            co_im,
            cv_re,
            cv_im,
            denom,
        });
    }
    // A metallic or near-degenerate reference makes the coupled-perturbed
    // operator indefinite, and the iteration below assumes it is not.
    for s in &solved {
        if s.denom.as_slice().iter().any(|d| *d >= -1.0e-6) {
            return Err(Pm6Error::InvalidInput(format!(
                "{what} needs a gapped reference; this cell has an occupied band at or above \
                 a virtual one"
            )));
        }
    }

    let coupling = monopole_coupling(molecule, &lr_pairs, cell, &options.electrostatics);

    Ok(KResponse {
        scf,
        basis,
        pairs,
        core,
        p_spin,
        solved,
        coupling,
    })
}

/// The clamped-ion polarizability `α_{αβ} = ∂µ_α/∂F_β` of the cell, in Bohr³.
///
/// "Clamped-ion" means the nuclei are held fixed: this is the electronic response alone, which
/// is the piece `ε∞` is built from. The ionic contribution comes from the phonons and the Born
/// charges, not from here.
///
/// # The position-operator approximation, stated rather than hidden
///
/// A uniform field is not a periodic perturbation: `F·r` grows without bound, so it has no
/// representation on a lattice. The rigorous treatment is a Berry phase in `k`. What this
/// routine does instead is evaluate `F·R_A` at each atom's position **in the home cell** and
/// repeat that operator in every cell — the cell treated as a polarizable unit.
///
/// The consequence is that the answer depends on where the cell boundary is drawn, and
/// [`polarizability_origin_sensitivity`] measures exactly that rather than leaving the reader
/// to wonder. For a cell whose contents are a well-separated neutral group — a molecular
/// crystal, a slab of one material, a chain — the dependence is small and the number is
/// meaningful. For a cell cutting through a covalent network it is not, and the sensitivity
/// will say so.
///
/// # The sign
///
/// `α = −∂²E/∂F∂F`. The field enters the energy **linearly**, so unlike a displacement it has
/// no fixed-density second derivative at all: the whole polarizability is the relaxation term,
/// which is why the expression below is one contraction and no skeleton.
///
/// # Closed shell only
///
/// This runs on `solve_cphf_k`, which is the restricted coupled-perturbed solver, and it
/// refuses an unrestricted reference by name rather than solving a different problem quietly.
/// Note the asymmetry with [`crate::pbc::born_charges`], which **does** handle an open shell:
/// `Z*` goes through DFPT, and DFPT's response has been spin-resolved since 0.2.1 — Coulomb
/// sees `Δp^α + Δp^β` while exchange sees only its own spin, and the two channels are iterated
/// together because they are one coupled fixed point. Generalising the field response the same
/// way is the same three changes and is not done here.
#[cfg(test)]
pub(crate) fn polarizability_restricted(
    molecule: &Molecule,
    params: &Pm6Parameters,
    cell: &Cell,
    options: &crate::pbc::kscf::KpointOptions,
) -> Result<Tensor3> {
    let ctx = prepare_kresponse(
        molecule,
        params,
        cell,
        options,
        "the periodic field response",
    )?;
    let (gov, u) = field_response(molecule, params, cell, options, &ctx)?;

    // eV per (V/Bohr)² is `e·Bohr²/V`; one hartree per (e·Bohr) is `PM6_EV` volts per Bohr,
    // and `e²/hartree` is one Bohr, so multiplying by it lands in Bohr³.
    let to_bohr3 = PM6_EV;
    let mut alpha = [[0.0_f64; 3]; 3];
    for (a, row) in alpha.iter_mut().enumerate() {
        for (b, v) in row.iter_mut().enumerate() {
            let mut acc = 0.0;
            for (ik, s) in ctx.solved.iter().enumerate() {
                acc += s.kp.weight * gov[a][ik].dot(&u[b][ik]);
            }
            *v = -4.0 * acc * to_bohr3;
        }
    }
    // `α` is symmetric by the Maxwell relation `∂²E/∂F_α∂F_β`. The two halves come from
    // *different* CPHF solves, so their difference is a residual rather than a definition, and
    // `the_polarizability_is_symmetric_before_it_is_symmetrised` measures it before this
    // averages it away.
    for (a, b) in [(0, 1), (0, 2), (1, 2)] {
        let v = 0.5 * (alpha[a][b] + alpha[b][a]);
        alpha[a][b] = v;
        alpha[b][a] = v;
    }
    Ok(alpha)
}

/// The largest `|α_αβ − α_βα|` before symmetrisation, in Bohr³.
///
/// The Maxwell relation makes `α` symmetric exactly; the two off-diagonal halves are reached
/// through different coupled-perturbed solves, so what comes back is a measurement of how well
/// those solves converged. [`polarizability`] symmetrises, which would hide it — this does not.
#[cfg(test)]
#[allow(dead_code)]
pub(crate) fn polarizability_asymmetry_restricted(
    molecule: &Molecule,
    params: &Pm6Parameters,
    cell: &Cell,
    options: &crate::pbc::kscf::KpointOptions,
) -> Result<f64> {
    let ctx = prepare_kresponse(
        molecule,
        params,
        cell,
        options,
        "the periodic field response",
    )?;
    let (gov, u) = field_response(molecule, params, cell, options, &ctx)?;
    let element = |a: usize, b: usize| -> f64 {
        let mut acc = 0.0;
        for (ik, s) in ctx.solved.iter().enumerate() {
            acc += s.kp.weight * gov[a][ik].dot(&u[b][ik]);
        }
        -4.0 * acc * PM6_EV
    };
    let mut worst = 0.0_f64;
    for (a, b) in [(0, 1), (0, 2), (1, 2)] {
        worst = worst.max((element(a, b) - element(b, a)).abs());
    }
    Ok(worst)
}

/// One perturbation's occupied–virtual block at every `k` in the mesh.
type PerK = Vec<Cx>;

/// The three Cartesian field perturbations and their responses: `(G, U)`.
#[cfg(test)]
type FieldResponse = (Vec<PerK>, Vec<PerK>);

/// The three field perturbations and their coupled-perturbed responses.
///
/// Returns `(G, U)`, each indexed by Cartesian direction and then by `k`.
///
/// The field operator is **on-site**: [`crate::dipole::add_field_to_core`] writes only within
/// an atom's own block. So it lives entirely in the `T = 0` real-space block and carries no
/// Bloch phase — the same matrix at every `k`, which is why this needs no new machinery beyond
/// building one `RealSpaceBlocks` whose translations are all zero.
#[cfg(test)]
fn field_response(
    molecule: &Molecule,
    params: &Pm6Parameters,
    cell: &Cell,
    options: &crate::pbc::kscf::KpointOptions,
    ctx: &KResponse,
) -> Result<FieldResponse> {
    let mut gov: Vec<PerK> = Vec::with_capacity(3);
    for alpha in 0..3 {
        let mut unit = Vec3::zero();
        match alpha {
            0 => unit.x = 1.0,
            1 => unit.y = 1.0,
            _ => unit.z = 1.0,
        }
        let mut h = Matrix::zeros(ctx.basis.nao, ctx.basis.nao);
        crate::dipole::add_field_to_core(&mut h, molecule, params, &ctx.basis, unit)?;
        let zero = Matrix::zeros(ctx.basis.nao, ctx.basis.nao);
        gov.push(
            ctx.solved
                .iter()
                .map(|s| project_ov_complex(&h, &zero, s))
                .collect(),
        );
    }

    let mut u = Vec::with_capacity(3);
    for g in &gov {
        u.push(solve_cphf_k(
            g,
            &ctx.solved,
            molecule,
            params,
            &ctx.basis,
            cell,
            &ctx.pairs,
            &ctx.core,
            options,
            ctx.coupling.as_ref(),
        )?);
    }
    Ok((gov, u))
}

/// How much the polarizability moves when the cell origin does, as a fraction of its own
/// magnitude.
///
/// This is the size of the approximation [`crate::pbc::polarizability`] documents, on the system
/// at hand instead of asserted in general. The atoms are shifted by a quarter of each lattice
/// vector in turn — a rigid translation, which changes no physics — and the largest relative
/// change in `α` is reported. Small means the cell behaves as a polarizable unit and the number
/// can be used; large means the position operator has been truncated somewhere that matters,
/// and `ε∞` built from it should not be trusted.
pub fn polarizability_origin_sensitivity(
    molecule: &Molecule,
    params: &Pm6Parameters,
    cell: &Cell,
    options: &crate::pbc::kscf::KpointOptions,
) -> Result<f64> {
    let base = crate::pbc::response::polarizability(molecule, params, cell, options)?;
    let scale = base
        .iter()
        .flatten()
        .fold(0.0_f64, |m, v| m.max(v.abs()))
        .max(1.0e-12);
    let mut worst = 0.0_f64;
    for axis in 0..3 {
        if !cell.pbc[axis] {
            continue;
        }
        let shift = cell.vectors.col[axis] * 0.25;
        let mut moved = molecule.clone();
        for atom in &mut moved.atoms {
            atom.position += shift;
        }
        let shifted = crate::pbc::response::polarizability(&moved, params, cell, options)?;
        for a in 0..3 {
            for b in 0..3 {
                worst = worst.max((shifted[a][b] - base[a][b]).abs() / scale);
            }
        }
    }
    Ok(worst)
}

/// The clamped-ion polarizability and the high-frequency dielectric tensor
/// `ε∞_{αβ} = δ_αβ + 4π α_{αβ} / Ω`.
///
/// Three-dimensional cells only. The Clausius–Mossotti relation above assumes the depolarizing
/// field of a periodic array of dipoles, and for a slab or a chain that field is not `4πP/Ω` —
/// it depends on the field's orientation relative to the vacuum, and a single tensor cannot
/// express it. Rather than return a number that is right along one axis and meaningless along
/// the others, this refuses and points at [`crate::pbc::polarizability`], well defined in any
/// dimensionality because it is a property of the cell's contents rather than of the array.
pub fn dielectric_tensor(
    molecule: &Molecule,
    params: &Pm6Parameters,
    cell: &Cell,
    options: &crate::pbc::kscf::KpointOptions,
) -> Result<(Tensor3, Tensor3)> {
    if !cell.pbc.iter().all(|p| *p) {
        return Err(Pm6Error::InvalidInput(
            "the dielectric tensor is defined for a 3-D cell; for a slab or a chain the \
             depolarizing field depends on direction and no single tensor describes it — use \
             `polarizability`, which is well defined in any dimensionality"
                .to_string(),
        ));
    }
    let alpha = crate::pbc::response::polarizability(molecule, params, cell, options)?;
    let volume = cell.volume();
    if !volume.is_finite() || volume <= 0.0 {
        return Err(Pm6Error::InvalidInput("the cell has no volume".to_string()));
    }
    let f = 4.0 * std::f64::consts::PI / volume;
    let mut eps = [[0.0_f64; 3]; 3];
    for (a, row) in eps.iter_mut().enumerate() {
        for (b, v) in row.iter_mut().enumerate() {
            *v = if a == b { 1.0 } else { 0.0 } + f * alpha[a][b];
        }
    }

    // `ε∞ < 1` means a **negative** polarizability along that axis: a field would push the
    // charge the wrong way. No material does that, so the number is not a result — it is the
    // position-operator approximation having broken down, and handing it back would be handing
    // back a plausible-looking impossibility.
    //
    // Cubic SrTiO₃ reaches this: `ε∞ = 0.59`, i.e. `α ≈ −13 Bohr³`, on a perfectly converged
    // gapped SCF. A perovskite is a covalent Ti–O–Ti network that spans every cell boundary,
    // which is precisely the case `polarizability` documents as outside what evaluating `F·R_A`
    // in the home cell can describe. A molecular crystal, a slab, or anything whose cell
    // contents form one connected group is fine — water in a box, diamond and rocksalt NaCl all
    // come out above vacuum.
    for (i, row) in eps.iter().enumerate() {
        if row[i] <= 1.0 {
            let axis = ["x", "y", "z"][i];
            return Err(Pm6Error::InvalidInput(format!(
                "ε∞_{axis}{axis} came out at {:.4}, at or below vacuum, which means a negative \
                 polarizability α_{axis}{axis} = {:.4} Bohr³. That is not a material property \
                 but the position-operator approximation failing: a uniform field has no \
                 periodic representation, so `F·R_A` is evaluated in the home cell and repeated, \
                 which only describes a cell whose contents behave as one polarizable unit. A \
                 covalent network spanning the cell boundary — a perovskite, a covalent crystal \
                 cut through its bonds — does not. Check \
                 `polarizability_origin_sensitivity`, and use `polarizability` directly if the \
                 raw response is what you want.",
                row[i], alpha[i][i]
            )));
        }
    }
    Ok((alpha, eps))
}

/// The fixed-density second derivative, from central differences of the analytic
/// k-point gradient evaluated at a frozen solution.
pub(crate) fn frozen_density_hessian(
    molecule: &Molecule,
    params: &Pm6Parameters,
    cell: &Cell,
    options: &crate::pbc::kscf::KpointOptions,
    scf: &crate::pbc::kscf::KpointResult,
    step: f64,
) -> Result<Matrix> {
    let nat = molecule.atoms.len();
    let ndof = 3 * nat;
    let mut hess = Matrix::zeros(ndof, ndof);
    for c in 0..nat {
        for axis in 0..3 {
            let mut grads = Vec::with_capacity(2);
            for sign in [1.0_f64, -1.0] {
                let mut m = molecule.clone();
                let p = &mut m.atoms[c].position;
                match axis {
                    0 => p.x += sign * step,
                    1 => p.y += sign * step,
                    _ => p.z += sign * step,
                }
                grads.push(
                    crate::pbc::kgradient::kpoint_gradient_from_scf(
                        &m,
                        params,
                        cell,
                        options,
                        scf.clone(),
                    )?
                    .gradient,
                );
            }
            for d in 0..nat {
                let diff = (grads[0][d] - grads[1][d]) * (1.0 / (2.0 * step));
                hess[(3 * d, 3 * c + axis)] += diff.x;
                hess[(3 * d + 1, 3 * c + axis)] += diff.y;
                hess[(3 * d + 2, 3 * c + axis)] += diff.z;
            }
        }
    }
    Ok(hess)
}

/// `∂F^T/∂R_c` for every degree of freedom, from central differences of the
/// block Fock builder at a frozen density.
#[allow(clippy::too_many_arguments)]
pub(crate) fn frozen_density_fock_derivatives(
    molecule: &Molecule,
    params: &Pm6Parameters,
    basis: &Basis,
    cell: &Cell,
    options: &crate::pbc::kscf::KpointOptions,
    scf: &crate::pbc::kscf::KpointResult,
    p_spin: &crate::pbc::kscf::RealSpaceBlocks,
    step: f64,
) -> Result<Vec<crate::pbc::kscf::RealSpaceBlocks>> {
    use crate::pbc::kscf::{build_core_blocks, build_fock_blocks};

    let nat = molecule.atoms.len();
    let build = |m: &Molecule| -> Result<crate::pbc::kscf::RealSpaceBlocks> {
        let pr = PeriodicPairs::build(m, params, Some(cell), options.integral_cutoff)?;
        let co = build_core_blocks(m, basis, params, cell, &pr)?;
        let lr_pairs = PeriodicPairs::build(m, params, Some(cell), options.integral_cutoff)?;
        let phi = crate::pbc::fock::long_range_potential(
            m,
            &lr_pairs,
            &scf.charges,
            cell,
            &options.electrostatics,
        )
        .ok_or_else(|| Pm6Error::InvalidInput("periodic electrostatics unavailable".to_string()))?;
        build_fock_blocks(
            m,
            basis,
            params,
            cell,
            &pr,
            &co,
            &scf.density,
            &p_spin.h0,
            p_spin,
            Some(&phi),
        )
    };

    let mut out = Vec::with_capacity(3 * nat);
    for c in 0..nat {
        for axis in 0..3 {
            let mut sides = Vec::with_capacity(2);
            for sign in [1.0_f64, -1.0] {
                let mut m = molecule.clone();
                let p = &mut m.atoms[c].position;
                match axis {
                    0 => p.x += sign * step,
                    1 => p.y += sign * step,
                    _ => p.z += sign * step,
                }
                sides.push(build(&m)?);
            }
            let mut d = sides[0].clone();
            for (v, w) in d.h0.as_mut_slice().iter_mut().zip(sides[1].h0.as_slice()) {
                *v = (*v - w) / (2.0 * step);
            }
            for (idx, (_, m)) in d.ht.iter_mut().enumerate() {
                for (v, w) in m
                    .as_mut_slice()
                    .iter_mut()
                    .zip(sides[1].ht[idx].1.as_slice())
                {
                    *v = (*v - w) / (2.0 * step);
                }
            }
            out.push(d);
        }
    }
    Ok(out)
}

/// Solve the coupled-perturbed equations across every `k` at once.
///
/// The `k` points are coupled through the real-space response Fock, so this is one solve over
/// the whole set rather than a solve per `k`.
///
/// Conjugate gradient on `A[U] = −G`, preconditioned by the orbital-energy gap — the same
/// method and the same preconditioner the Γ path (`solve_cphf`) has always used. A damped
/// fixed point is kept behind it for the case where `A` turns out not to be positive definite,
/// which is a statement about the reference rather than about the solver.
#[allow(clippy::too_many_arguments)]
fn solve_cphf_k(
    g: &[Cx],
    solved: &[SolvedK],
    molecule: &Molecule,
    params: &Pm6Parameters,
    basis: &Basis,
    cell: &Cell,
    pairs: &PeriodicPairs,
    core: &crate::pbc::kscf::RealSpaceBlocks,
    options: &crate::pbc::kscf::KpointOptions,
    coupling: Option<&Matrix>,
) -> Result<Vec<Cx>> {
    let uncoupled = |rhs: &[Cx]| -> Vec<Cx> {
        rhs.iter()
            .zip(solved)
            .map(|(r, s)| {
                let mut o = r.clone();
                for (idx, d) in s.denom.as_slice().iter().enumerate() {
                    let gap = -*d;
                    o.re.as_mut_slice()[idx] /= gap;
                    o.im.as_mut_slice()[idx] /= gap;
                }
                o
            })
            .collect()
    };

    // `A[U] = −G` with `A[U] = (ε_a − ε_i) U + G_resp(U)`.
    let neg_g: Vec<Cx> = g
        .iter()
        .map(|c| {
            let mut o = c.clone();
            for v in o.re.as_mut_slice() {
                *v = -*v;
            }
            for v in o.im.as_mut_slice() {
                *v = -*v;
            }
            o
        })
        .collect();

    // Returning an unconverged response would silently corrupt the Hessian, exactly as it would
    // in the molecular path — which errors. This loop used to run a fixed 60 iterations and hand
    // back whatever it had.
    // Both were compile-time constants until 0.2.6. `TOLERANCE` is the k-point solver's own
    // default because the residual it measures is not the molecular one — `‖r‖ < tol·‖g‖` over
    // every `k`, against `‖r‖ ≤ tol·max(‖b‖,1)` on the occupied–virtual amplitudes — so one
    // number would mean two things. `Pm6Options::cphf_tolerance` is `None` by default and
    // overrides both when set.
    let max_iterations = options.scf.cphf_max_iterations.max(1);
    let tolerance = options.scf.cphf_tolerance.unwrap_or(1.0e-10);

    // `A[U] = (ε_a − ε_i) U + G_resp(U)`, the operator whose fixed point the iteration below
    // chases and whose linear system the conjugate gradient above solves outright.
    let apply_a = |x: &[Cx]| -> Result<Vec<Cx>> {
        let resp = response_fock_k(
            x, solved, molecule, params, basis, cell, pairs, core, options, coupling,
        )?;
        Ok(x.iter()
            .zip(solved)
            .zip(&resp)
            .map(|((v, s), r)| {
                let mut o = v.clone();
                for (idx, d) in s.denom.as_slice().iter().enumerate() {
                    let gap = -*d;
                    o.re.as_mut_slice()[idx] *= gap;
                    o.im.as_mut_slice()[idx] *= gap;
                }
                o.axpy(1.0, r);
                o
            })
            .collect())
    };

    // --- preconditioned conjugate gradient ---------------------------------------------
    //
    // The same operator and the same orbital-gap preconditioner the Γ path has used since
    // 0.1.2 (`solve_cphf`). `A` is symmetric positive definite for an aufbau reference, so CG
    // is not merely an acceleration of a fixed point but the natural solver: it minimises the
    // `A`-norm of the error over a Krylov space, which a damped iteration does not.
    //
    // Pulay on the residual is *also* a Krylov method, which is why it was a large improvement
    // over plain damping. What CG adds over it is a short recurrence — no history to store, no
    // Gram matrix to go singular near convergence, and an optimality property per step.
    //
    // If the curvature `pᵀAp` comes out non-positive the reference is not a minimum and CG has
    // no guarantee, so the Pulay iteration below is kept as the fallback rather than deleted.
    let dot = |a: &[Cx], b: &[Cx]| -> f64 { a.iter().zip(b).map(|(x, y)| x.dot(y)).sum() };
    let axpy_all = |dst: &mut [Cx], a: f64, src: &[Cx]| {
        for (d, s) in dst.iter_mut().zip(src) {
            d.axpy(a, s);
        }
    };
    let trace = std::env::var("PM6_CPHF_TRACE").is_ok();
    // Take the fixed-point fallback deliberately. It exists so the two solvers can be compared
    // on the same system — a claim that one converges faster than the other should be
    // measurable by whoever doubts it, not just asserted here.
    //
    // `diis` and `pulay` both select it, and mean the same thing: the molecular path spells
    // this knob `PM6_CPHF_SOLVER=diis`, and one variable that means different things in two
    // solvers is worse than a synonym.
    let force_pulay = std::env::var("PM6_CPHF_SOLVER")
        .is_ok_and(|v| v.eq_ignore_ascii_case("pulay") || v.eq_ignore_ascii_case("diis"));
    if !force_pulay {
        let mut x = uncoupled(&neg_g);
        let mut r = neg_g.clone();
        let ax0 = apply_a(&x)?;
        axpy_all(&mut r, -1.0, &ax0);
        let mut z = uncoupled(&r);
        let mut p = z.clone();
        let mut rz = dot(&r, &z);
        let target = tolerance * dot(&neg_g, &neg_g).sqrt().max(1.0e-12);
        for iteration in 0..max_iterations {
            let resid = dot(&r, &r).sqrt();
            if resid < target {
                if trace {
                    eprintln!("[cphf_k] pcg converged in {iteration} iterations, |r| {resid:.3e}");
                }
                return Ok(x);
            }
            let ap = apply_a(&p)?;
            let pap = dot(&p, &ap);
            // NaN fails `is_finite` first, so the ordering here is not incidental.
            if !pap.is_finite() || pap <= 0.0 {
                if trace {
                    eprintln!("[cphf_k] pcg gave up at iteration {iteration}: pAp = {pap:.3e}");
                }
                break;
            }
            let alpha = rz / pap;
            axpy_all(&mut x, alpha, &p);
            axpy_all(&mut r, -alpha, &ap);
            z = uncoupled(&r);
            let rz_next = dot(&r, &z);
            if !rz_next.is_finite() {
                break;
            }
            let beta = rz_next / rz;
            rz = rz_next;
            for (pv, zv) in p.iter_mut().zip(&z) {
                for (a, b) in pv.re.as_mut_slice().iter_mut().zip(zv.re.as_slice()) {
                    *a = *a * beta + b;
                }
                for (a, b) in pv.im.as_mut_slice().iter_mut().zip(zv.im.as_slice()) {
                    *a = *a * beta + b;
                }
            }
        }
    }

    let mut u = uncoupled(&neg_g);
    let damping = 0.4;
    // Pulay extrapolation on the fixed-point residual `U_next − U`, the same acceleration the
    // divide-and-conquer and molecular SCFs already use, and for the same reason the DFPT
    // response uses it: the CPHF equation is *linear*, so extrapolating on its residual is a
    // Krylov method rather than a heuristic. Plain damping at 0.4 stalled just above `TOLERANCE`
    // — 200 iterations at a residual of 1.8e-10 on a 3-D H₂ cell — and the cap then made that a
    // hard error rather than a silently wrong Hessian.
    let mut mixer = crate::dc::mixer::PulayMixer::new(8, 1.0 - damping);
    let flatten = |v: &[Cx]| {
        let mut out = Vec::new();
        for c in v {
            out.extend_from_slice(c.re.as_slice());
            out.extend_from_slice(c.im.as_slice());
        }
        out
    };
    let mut last = f64::INFINITY;
    let mut settled = false;
    for iteration in 0..max_iterations {
        let resp = response_fock_k(
            &u, solved, molecule, params, basis, cell, pairs, core, options, coupling,
        )?;
        // Next iterate: `U = (−G − G_resp(U)) / (ε_a − ε_i)`.
        let rhs: Vec<Cx> = neg_g
            .iter()
            .zip(&resp)
            .map(|(b, r)| {
                let mut o = b.clone();
                o.axpy(-1.0, r);
                o
            })
            .collect();
        let next = uncoupled(&rhs);
        let mut change = 0.0_f64;
        for (cur, nx) in u.iter().zip(&next) {
            let mut delta = nx.clone();
            delta.axpy(-1.0, cur);
            change += delta.dot(&delta);
        }
        last = change.sqrt();
        if !last.is_finite() {
            return Err(crate::error::Pm6Error::CphfNotConverged {
                iterations: iteration + 1,
                residual: last,
                tolerance,
            });
        }
        if last < tolerance {
            settled = true;
            if trace {
                eprintln!(
                    "[cphf_k] pulay fallback converged in {} iterations",
                    iteration + 1
                );
            }
            break;
        }
        let stepped = mixer.next(&flatten(&u), &flatten(&next));
        let mut at = 0;
        for c in u.iter_mut() {
            let n = c.re.as_slice().len();
            c.re.as_mut_slice().copy_from_slice(&stepped[at..at + n]);
            at += n;
            c.im.as_mut_slice().copy_from_slice(&stepped[at..at + n]);
            at += n;
        }
    }
    if !settled {
        return Err(crate::error::Pm6Error::CphfNotConverged {
            iterations: max_iterations,
            residual: last,
            tolerance,
        });
    }
    Ok(u)
}

/// `G_resp(U)` projected back to the occupied–virtual block at every `k`.
#[allow(clippy::too_many_arguments)]
fn response_fock_k(
    u: &[Cx],
    solved: &[SolvedK],
    molecule: &Molecule,
    params: &Pm6Parameters,
    basis: &Basis,
    cell: &Cell,
    pairs: &PeriodicPairs,
    core: &crate::pbc::kscf::RealSpaceBlocks,
    options: &crate::pbc::kscf::KpointOptions,
    coupling: Option<&Matrix>,
) -> Result<Vec<Cx>> {
    use crate::pbc::kscf::build_fock_blocks;

    // Back-transform the k-resolved response density to real space. Only the
    // real part survives, because the mesh is closed under time reversal.
    let translations: Vec<[i32; 3]> = core.ht.iter().map(|(t, _)| *t).collect();
    let mut dp = crate::pbc::kscf::RealSpaceBlocks {
        h0: Matrix::zeros(basis.nao, basis.nao),
        ht: translations
            .iter()
            .map(|t| (*t, Matrix::zeros(basis.nao, basis.nao)))
            .collect(),
    };
    for (uk, s) in u.iter().zip(solved) {
        let (re, im) = response_density_k(uk, s);
        let w = s.kp.weight;
        for (v, x) in dp.h0.as_mut_slice().iter_mut().zip(re.as_slice()) {
            *v += w * x;
        }
        for (idx, (t, m)) in dp.ht.iter_mut().enumerate() {
            let _ = idx;
            let phase = s.kp.phase(*t);
            let (c, sn) = (phase.cos(), phase.sin());
            for i in 0..basis.nao {
                for j in 0..basis.nao {
                    // Re[e^{−i·phase}(re + i·im)] = cos·re + sin·im.
                    m[(i, j)] += w * (c * re[(i, j)] + sn * im[(i, j)]);
                }
            }
        }
    }

    let mut half = dp.clone();
    for v in half.h0.as_mut_slice() {
        *v *= 0.5;
    }
    for (_, m) in half.ht.iter_mut() {
        for v in m.as_mut_slice() {
            *v *= 0.5;
        }
    }

    // The long-range monopole response rides on the Fock diagonal, so it is
    // passed as the `long_range` argument the SCF uses for `φ` — with the sign
    // that makes it `−δφ`, as the Fock carries `−φ`.
    let long_range = coupling.map(|m| {
        let nat = molecule.atoms.len();
        let dq: Vec<f64> = (0..nat)
            .map(|ia| {
                let off = basis.atom_offset[ia];
                -(0..basis.atom_norb[ia])
                    .map(|mu| dp.h0[(off + mu, off + mu)])
                    .sum::<f64>()
            })
            .collect();
        (0..nat)
            .map(|ia| (0..nat).map(|jb| m[(ia, jb)] * dq[jb]).sum::<f64>())
            .collect::<Vec<f64>>()
    });

    let mut g = build_fock_blocks(
        molecule,
        basis,
        params,
        cell,
        pairs,
        core,
        &dp.h0,
        &half.h0,
        &half,
        long_range.as_deref(),
    )?;
    // Subtract the density-independent core so what is left is `G(∂P)` alone.
    for (v, h) in g.h0.as_mut_slice().iter_mut().zip(core.h0.as_slice()) {
        *v -= h;
    }
    for (idx, (_, m)) in g.ht.iter_mut().enumerate() {
        for (v, h) in m.as_mut_slice().iter_mut().zip(core.ht[idx].1.as_slice()) {
            *v -= h;
        }
    }
    let _ = options;

    Ok(solved
        .iter()
        .map(|s| {
            let (re, im) = g.bloch(&s.kp);
            project_ov_complex(&re, &im, s)
        })
        .collect())
}

/// The self-consistent solution at one `k`, in the form the response needs.
pub(crate) struct SolvedK {
    kp: crate::pbc::kpoints::KPoint,
    /// Occupied and virtual coefficients, real and imaginary parts.
    co_re: Matrix,
    co_im: Matrix,
    cv_re: Matrix,
    cv_im: Matrix,
    /// `ε_i − ε_a`, `n_vir × n_occ`.
    denom: Matrix,
}

/// Complex `n_vir × n_occ` block.
#[derive(Clone)]
struct Cx {
    re: Matrix,
    im: Matrix,
}

impl Cx {
    // `zeros` used to exist for `project_ov_complex` to accumulate into element by element.
    // That loop is now two matrix products, which allocate their own result, so nothing
    // builds an empty `Cx` any more.
    fn dot(&self, other: &Cx) -> f64 {
        // The real part of `⟨self, other⟩`, which is what a Hessian contraction
        // of two Hermitian perturbations produces.
        self.re.frobenius_dot(&other.re) + self.im.frobenius_dot(&other.im)
    }
    fn axpy(&mut self, a: f64, other: &Cx) {
        for (x, y) in self.re.as_mut_slice().iter_mut().zip(other.re.as_slice()) {
            *x += a * y;
        }
        for (x, y) in self.im.as_mut_slice().iter_mut().zip(other.im.as_slice()) {
            *x += a * y;
        }
    }
}

/// `a + scale · b`, element-wise. The complex products below are four real products each,
/// and this is what combines them.
fn axpy_into(mut a: Matrix, scale: f64, b: &Matrix) -> Matrix {
    for (x, y) in a.as_mut_slice().iter_mut().zip(b.as_slice()) {
        *x += scale * y;
    }
    a
}

/// `m ← m − mᵀ`, the antisymmetric partner of [`crate::hessian::add_transpose_in_place`].
///
/// The imaginary part of a Hermitian matrix is antisymmetric, so this is what turns `Y` into
/// the imaginary half of `Y + Y†` — including the diagonal, which is identically zero.
fn subtract_transpose_in_place(matrix: &mut Matrix) {
    debug_assert_eq!(matrix.rows, matrix.cols);
    for i in 0..matrix.rows {
        matrix[(i, i)] = 0.0;
        for j in 0..i {
            let value = matrix[(i, j)] - matrix[(j, i)];
            matrix[(i, j)] = value;
            matrix[(j, i)] = -value;
        }
    }
}

/// `Cᵃ† M C_i` for the complex coefficients at one `k`.
///
/// `(Cv† M Co)`, expanded into real products: with `X = M Co`, the result is
/// `Cv_reᵀ X_re + Cv_imᵀ X_im` and `Cv_reᵀ X_im − Cv_imᵀ X_re`. The quadruple loop this
/// replaces was `O(M⁴)` per application of the CPHF operator.
fn project_ov_complex(re: &Matrix, im: &Matrix, s: &SolvedK) -> Cx {
    // X = M C_o, as (M_re + iM_im)(C_re + iC_im).
    let x_re = axpy_into(re.matmul_seq(&s.co_re), -1.0, &im.matmul_seq(&s.co_im));
    let x_im = axpy_into(re.matmul_seq(&s.co_im), 1.0, &im.matmul_seq(&s.co_re));
    // Conjugate on the left index: (Cv_re − iCv_im)ᵀ X.
    Cx {
        re: axpy_into(
            s.cv_re.transpose_matmul_seq(&x_re),
            1.0,
            &s.cv_im.transpose_matmul_seq(&x_im),
        ),
        im: axpy_into(
            s.cv_re.transpose_matmul_seq(&x_im),
            -1.0,
            &s.cv_im.transpose_matmul_seq(&x_re),
        ),
    }
}

/// The AO density response at one `k`: `C_v U C_o† + C_o U† C_v†`, occupation
/// weight 2 for a restricted reference.
///
/// With `Y = C_v U C_o†` this is `2(Y + Y†)`, so the real part is symmetrised and the
/// imaginary part antisymmetrised — which is the Hermiticity, obtained rather than assumed.
/// The quadruple loop this replaces was `O(M⁴)`.
fn response_density_k(u: &Cx, s: &SolvedK) -> (Matrix, Matrix) {
    // A = C_v U.
    let a_re = axpy_into(s.cv_re.matmul_seq(&u.re), -1.0, &s.cv_im.matmul_seq(&u.im));
    let a_im = axpy_into(s.cv_re.matmul_seq(&u.im), 1.0, &s.cv_im.matmul_seq(&u.re));
    // Y = A C_o†, i.e. A · conj(C_o)ᵀ.
    let mut y_re = axpy_into(
        a_re.matmul_transpose_seq(&s.co_re),
        1.0,
        &a_im.matmul_transpose_seq(&s.co_im),
    );
    let mut y_im = axpy_into(
        a_im.matmul_transpose_seq(&s.co_re),
        -1.0,
        &a_re.matmul_transpose_seq(&s.co_im),
    );
    crate::hessian::add_transpose_in_place(&mut y_re);
    subtract_transpose_in_place(&mut y_im);
    for x in y_re.as_mut_slice() {
        *x *= 2.0;
    }
    for x in y_im.as_mut_slice() {
        *x *= 2.0;
    }
    (y_re, y_im)
}

/// Add the long-range monopole term's second derivative at frozen charges.
fn add_long_range_hessian(
    hess: &mut Matrix,
    molecule: &Molecule,
    params: &Pm6Parameters,
    cell: &Cell,
    options: &PeriodicOptions,
    charges: &[f64],
    step: f64,
) -> Result<()> {
    let nat = molecule.atoms.len();
    let settings = &options.electrostatics;
    let base: Vec<Vec3> = molecule.atoms.iter().map(|a| a.position).collect();

    // `g(R)` is the analytic gradient of the whole long-range monopole term:
    // the Ewald sum plus the subtraction of the pairs the short-range integrals
    // already carry.
    let gradient_at = |pos: &[Vec3]| -> Result<Vec<Vec3>> {
        let mut g = vec![Vec3::zero(); nat];
        let ew = crate::pbc::ewald(pos, charges, cell, &settings.ewald, settings.charged)
            .ok_or_else(|| {
                Pm6Error::InvalidInput("periodic electrostatics unavailable".to_string())
            })?;
        for (gi, e) in g.iter_mut().zip(&ew.gradient) {
            *gi += *e * PM6_EV;
        }
        let mut displaced = molecule.clone();
        for (atom, p) in displaced.atoms.iter_mut().zip(pos) {
            atom.position = *p;
        }
        let pr = PeriodicPairs::build(&displaced, params, Some(cell), options.integral_cutoff)?;
        for p in &pr.pairs {
            if p.r <= 0.0 {
                continue;
            }
            let shift = Vec3::new(p.shift[0], p.shift[1], p.shift[2]);
            let d = pos[p.b] + shift - pos[p.a];
            let force = d * (PM6_EV * charges[p.a] * charges[p.b] / (p.r * p.r * p.r));
            g[p.b] += force;
            g[p.a] -= force;
        }
        Ok(g)
    };

    for c in 0..nat {
        for axis in 0..3 {
            let mut plus = base.clone();
            let mut minus = base.clone();
            match axis {
                0 => {
                    plus[c].x += step;
                    minus[c].x -= step;
                }
                1 => {
                    plus[c].y += step;
                    minus[c].y -= step;
                }
                _ => {
                    plus[c].z += step;
                    minus[c].z -= step;
                }
            }
            let gp = gradient_at(&plus)?;
            let gm = gradient_at(&minus)?;
            for d in 0..nat {
                let diff = (gp[d] - gm[d]) * (1.0 / (2.0 * step));
                hess[(3 * d, 3 * c + axis)] += diff.x;
                hess[(3 * d + 1, 3 * c + axis)] += diff.y;
                hess[(3 * d + 2, 3 * c + axis)] += diff.z;
            }
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    //! The four routines below were quadruple loops until 0.2.4, one polynomial order
    //! above the molecular routines they mirror, and each ran once per application of the
    //! CPHF operator. Rewriting them as matrix products changes the arithmetic order, so
    //! the replacements are pinned against literal transcriptions of the loops they
    //! replaced rather than against a tolerance chosen after the fact.
    //!
    //! The references here are the pre-0.2.4 bodies, copied unchanged. They are the only
    //! surviving copy, which is the point: a rewrite compared only against itself proves
    //! nothing.

    use super::*;

    /// A deterministic filler. Values are `O(1)` and sign-varying, which is what matters
    /// for catching a dropped conjugate or a transposed index.
    fn filled(rows: usize, cols: usize, seed: u64) -> Matrix {
        let mut m = Matrix::zeros(rows, cols);
        let mut state = seed.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
        for v in m.as_mut_slice() {
            state = state
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            *v = ((state >> 11) as f64 / (1u64 << 53) as f64) - 0.5;
        }
        m
    }

    fn max_abs_diff(a: &Matrix, b: &Matrix) -> f64 {
        assert_eq!((a.rows, a.cols), (b.rows, b.cols));
        a.as_slice()
            .iter()
            .zip(b.as_slice())
            .fold(0.0_f64, |worst, (x, y)| worst.max((x - y).abs()))
    }

    fn reference_response_density(u: &Matrix, cv: &Matrix, co: &Matrix) -> Matrix {
        let nao = cv.rows;
        let (nvir, n_occ) = (cv.cols, co.cols);
        let mut r = Matrix::zeros(nao, nao);
        for mu in 0..nao {
            for nu in 0..nao {
                let mut acc = 0.0;
                for aa in 0..nvir {
                    for ii in 0..n_occ {
                        let uai = u[(aa, ii)];
                        if uai == 0.0 {
                            continue;
                        }
                        acc += uai * (cv[(mu, aa)] * co[(nu, ii)] + co[(mu, ii)] * cv[(nu, aa)]);
                    }
                }
                r[(mu, nu)] = 2.0 * acc;
            }
        }
        r
    }

    fn reference_project_ov(f: &Matrix, cv: &Matrix, co: &Matrix) -> Matrix {
        let nao = cv.rows;
        let (nvir, n_occ) = (cv.cols, co.cols);
        let mut out = Matrix::zeros(nvir, n_occ);
        for aa in 0..nvir {
            for ii in 0..n_occ {
                let mut acc = 0.0;
                for mu in 0..nao {
                    for nu in 0..nao {
                        acc += cv[(mu, aa)] * f[(mu, nu)] * co[(nu, ii)];
                    }
                }
                out[(aa, ii)] = acc;
            }
        }
        out
    }

    fn reference_project_ov_complex(re: &Matrix, im: &Matrix, s: &SolvedK) -> (Matrix, Matrix) {
        let nao = s.co_re.rows;
        let (nvir, n_occ) = (s.cv_re.cols, s.co_re.cols);
        let mut out_re = Matrix::zeros(nvir, n_occ);
        let mut out_im = Matrix::zeros(nvir, n_occ);
        for a in 0..nvir {
            for i in 0..n_occ {
                let (mut acc_re, mut acc_im) = (0.0, 0.0);
                for mu in 0..nao {
                    let (mut row_re, mut row_im) = (0.0, 0.0);
                    for nu in 0..nao {
                        let (mr, mi) = (re[(mu, nu)], im[(mu, nu)]);
                        let (cr, ci) = (s.co_re[(nu, i)], s.co_im[(nu, i)]);
                        row_re += mr * cr - mi * ci;
                        row_im += mr * ci + mi * cr;
                    }
                    let (vr, vi) = (s.cv_re[(mu, a)], -s.cv_im[(mu, a)]);
                    acc_re += vr * row_re - vi * row_im;
                    acc_im += vr * row_im + vi * row_re;
                }
                out_re[(a, i)] = acc_re;
                out_im[(a, i)] = acc_im;
            }
        }
        (out_re, out_im)
    }

    fn reference_response_density_k(u: &Cx, s: &SolvedK) -> (Matrix, Matrix) {
        let nao = s.co_re.rows;
        let (nvir, n_occ) = (s.cv_re.cols, s.co_re.cols);
        let mut re = Matrix::zeros(nao, nao);
        let mut im = Matrix::zeros(nao, nao);
        for a in 0..nvir {
            for i in 0..n_occ {
                let (ur, ui) = (u.re[(a, i)], u.im[(a, i)]);
                if ur == 0.0 && ui == 0.0 {
                    continue;
                }
                for mu in 0..nao {
                    let (vr, vi) = (s.cv_re[(mu, a)], s.cv_im[(mu, a)]);
                    let (xr, xi) = (vr * ur - vi * ui, vr * ui + vi * ur);
                    for nu in 0..nao {
                        let (cr, ci) = (s.co_re[(nu, i)], -s.co_im[(nu, i)]);
                        let tr = xr * cr - xi * ci;
                        let ti = xr * ci + xi * cr;
                        re[(mu, nu)] += 2.0 * tr;
                        im[(mu, nu)] += 2.0 * ti;
                        re[(nu, mu)] += 2.0 * tr;
                        im[(nu, mu)] -= 2.0 * ti;
                    }
                }
            }
        }
        (re, im)
    }

    fn solved(nao: usize, n_occ: usize, nvir: usize) -> SolvedK {
        SolvedK {
            kp: crate::pbc::kpoints::KPoint {
                frac: [0.25, 0.0, 0.0],
                weight: 1.0,
            },
            co_re: filled(nao, n_occ, 11),
            co_im: filled(nao, n_occ, 22),
            cv_re: filled(nao, nvir, 33),
            cv_im: filled(nao, nvir, 44),
            denom: filled(nvir, n_occ, 55),
        }
    }

    /// The tolerance is `1e-12` rather than `0.0` because a matrix product sums in a
    /// different order from a hand-rolled loop; anything above rounding would be a
    /// different expression, not a different summation order.
    const EXACT: f64 = 1.0e-12;

    #[test]
    fn the_real_response_density_matches_the_loop_it_replaced() {
        let (nao, n_occ, nvir) = (13, 5, 8);
        let (cv, co, u) = (
            filled(nao, nvir, 1),
            filled(nao, n_occ, 2),
            filled(nvir, n_occ, 3),
        );
        let worst = max_abs_diff(
            &response_density(&u, &cv, &co),
            &reference_response_density(&u, &cv, &co),
        );
        assert!(worst < EXACT, "response_density differs by {worst:.3e}");
    }

    #[test]
    fn the_real_projection_matches_the_loop_it_replaced() {
        let (nao, n_occ, nvir) = (13, 5, 8);
        let (cv, co, f) = (
            filled(nao, nvir, 4),
            filled(nao, n_occ, 5),
            filled(nao, nao, 6),
        );
        let worst = max_abs_diff(
            &project_ov(&f, &cv, &co),
            &reference_project_ov(&f, &cv, &co),
        );
        assert!(worst < EXACT, "project_ov differs by {worst:.3e}");
    }

    /// The conjugate sits on the left index, and getting it on the wrong one leaves the
    /// result the same shape and the wrong number — so this compares both parts.
    #[test]
    fn the_complex_projection_matches_the_loop_it_replaced() {
        let (nao, n_occ, nvir) = (11, 4, 7);
        let s = solved(nao, n_occ, nvir);
        let (re, im) = (filled(nao, nao, 7), filled(nao, nao, 8));
        let got = project_ov_complex(&re, &im, &s);
        let (want_re, want_im) = reference_project_ov_complex(&re, &im, &s);
        let worst = max_abs_diff(&got.re, &want_re).max(max_abs_diff(&got.im, &want_im));
        assert!(worst < EXACT, "project_ov_complex differs by {worst:.3e}");
    }

    /// The Hermiticity of the result is now obtained by symmetrising `Y` and
    /// antisymmetrising its imaginary part rather than by writing both triangles, and the
    /// diagonal is the case those two constructions most easily disagree on.
    #[test]
    fn the_complex_response_density_matches_the_loop_it_replaced() {
        let (nao, n_occ, nvir) = (11, 4, 7);
        let s = solved(nao, n_occ, nvir);
        let u = Cx {
            re: filled(nvir, n_occ, 9),
            im: filled(nvir, n_occ, 10),
        };
        let (got_re, got_im) = response_density_k(&u, &s);
        let (want_re, want_im) = reference_response_density_k(&u, &s);
        let worst = max_abs_diff(&got_re, &want_re).max(max_abs_diff(&got_im, &want_im));
        assert!(worst < EXACT, "response_density_k differs by {worst:.3e}");

        // Hermitian: the real part symmetric, the imaginary part antisymmetric with a
        // zero diagonal. Asserted rather than assumed, because the matrix form builds it.
        for i in 0..nao {
            assert!(
                got_im[(i, i)].abs() < EXACT,
                "imaginary diagonal is not zero"
            );
            for j in 0..nao {
                assert!((got_re[(i, j)] - got_re[(j, i)]).abs() < EXACT);
                assert!((got_im[(i, j)] + got_im[(j, i)]).abs() < EXACT);
            }
        }
    }

    /// What the rewrite bought, measured rather than argued.
    ///
    /// The ratio of the two implementations is `O(M4)/O(M3) = O(M)`, so doubling the basis
    /// should roughly double the speed-up. Ignored by default because a wall-clock ratio on
    /// a shared machine is not something to fail a build over -- the correctness of the
    /// rewrite is pinned by the four tests above, which do not measure time at all. Run it
    /// with `cargo test --release -- --ignored --nocapture`.
    #[test]
    #[ignore = "wall-clock measurement, not a correctness check"]
    fn the_rewrite_removes_an_order_in_the_basis_size() {
        for nao in [40_usize, 80, 160] {
            let (n_occ, nvir) = (nao / 4, nao - nao / 4);
            let (cv, co, f) = (
                filled(nao, nvir, 4),
                filled(nao, n_occ, 5),
                filled(nao, nao, 6),
            );

            let t0 = std::time::Instant::now();
            let fast = project_ov(&f, &cv, &co);
            let fast_ns = t0.elapsed().as_secs_f64();

            let t1 = std::time::Instant::now();
            let slow = reference_project_ov(&f, &cv, &co);
            let slow_ns = t1.elapsed().as_secs_f64();

            assert!(max_abs_diff(&fast, &slow) < EXACT);
            println!(
                "nao={nao:4}  matmul {:9.3} ms   quadruple loop {:9.3} ms   speed-up {:6.1}x",
                fast_ns * 1e3,
                slow_ns * 1e3,
                slow_ns / fast_ns
            );
        }
    }
}
