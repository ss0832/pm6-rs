// SPDX-License-Identifier: GPL-3.0-or-later

//! k-point sampled analytic gradient and stress.
//!
//! # Why the real-space density is the right object
//!
//! The NDDO integrals live in real space, so the Hellmann–Feynman gradient of a
//! k-sampled calculation is the *same* per-pair sum as the Γ one — only the
//! density weighting changes. Where Γ uses one density matrix for every image,
//! a k-sampled run uses `P^T`, the Brillouin-zone average
//!
//! ```text
//! P^T = Σ_k w_k Re[e^{−ik·T} P(k)]
//! ```
//!
//! which is exactly what makes the forces on a small cell correct: the image
//! contributions are weighted by a density that decays with `T` instead of by
//! the on-site block.
//!
//! The stress uses the same virial identity as the Γ path — see
//! [`crate::pbc::gradient`] — with `d` again including the lattice translation.

use crate::basis::Basis;
use crate::error::Result;
use crate::gradient::{pair_dual, resonance_beta};
use crate::math::{Mat3, Vec3};
use crate::params::Pm6Parameters;
use crate::pbc::hamiltonian::PeriodicPairs;
use crate::pbc::kscf::{run_pm6_kpoints, KpointOptions, KpointResult, RealSpaceBlocks};
use crate::pbc::Cell;
use crate::system::{Atom, Molecule};

/// Gradient and stress of a k-point sampled calculation.
#[derive(Clone, Debug)]
pub struct KpointGradient {
    pub scf: KpointResult,
    pub gradient: Vec<Vec3>,
    pub forces: Vec<Vec3>,
    /// `∂E/∂ε` per cell (eV).
    pub strain_derivative: Mat3,
    /// `σ = (1/V) ∂E/∂ε` (eV/Bohr³).
    pub stress: Mat3,
    pub stress_voigt: [f64; 6],
    pub max_gradient: f64,
}

/// Integer lattice translation of a pair record.
fn translation_of(shift: [f64; 3], cell: &Cell) -> [i32; 3] {
    match cell.vectors.inverse() {
        Some(inv) => {
            let f = inv.mul_vec(Vec3::new(shift[0], shift[1], shift[2]));
            [f.x.round() as i32, f.y.round() as i32, f.z.round() as i32]
        }
        None => [0, 0, 0],
    }
}

/// Read `P^T` at an arbitrary (possibly negative) translation.
fn read_block(blocks: &RealSpaceBlocks, t: [i32; 3], i: usize, j: usize) -> f64 {
    if t == [0, 0, 0] {
        return blocks.h0[(i, j)];
    }
    let (t_pos, r, c) = if t > [0, 0, 0] {
        (t, i, j)
    } else {
        ([-t[0], -t[1], -t[2]], j, i)
    };
    match blocks.ht.iter().position(|(tt, _)| *tt == t_pos) {
        Some(idx) => blocks.ht[idx].1[(r, c)],
        None => 0.0,
    }
}

/// Analytic gradient and stress with k-point sampling.
pub fn kpoint_gradient(
    molecule: &Molecule,
    params: &Pm6Parameters,
    cell: &Cell,
    options: &KpointOptions,
) -> Result<KpointGradient> {
    let scf = run_pm6_kpoints(molecule, params, cell, options)?;
    kpoint_gradient_from_scf(molecule, params, cell, options, scf)
}

/// Analytic gradient and stress for an already-converged periodic solution.
///
/// The gradient depends on the converged density and on nothing else about how
/// it was obtained, so the divide-and-conquer path reaches the same code by
/// handing over its own [`KpointResult`] rather than re-deriving the
/// force expressions. Anything that were to diverge between the two would be a
/// bug in one of them, and sharing the implementation makes that impossible.
pub fn kpoint_gradient_from_scf(
    molecule: &Molecule,
    params: &Pm6Parameters,
    cell: &Cell,
    options: &KpointOptions,
    scf: KpointResult,
) -> Result<KpointGradient> {
    use crate::constants::PM6_EV;

    let basis = Basis::build(molecule, params)?;
    let pairs = PeriodicPairs::build_at(
        options.pairs_as_at.as_deref(),
        molecule,
        params,
        Some(cell),
        options.integral_cutoff,
    )?;
    // Rebuild the converged real-space density blocks for the gradient. The SCF
    // returns P⁰; the image blocks are regenerated from the same converged
    // bands, so the gradient sees the density the energy was computed from.
    let pt = scf.density_blocks.clone();
    // Exchange contracts the **spin** densities: `−Σ_σ P^σ P^σ`. That equals the closed-shell
    // `−½ P P` only when `P^α = P^β = P/2`, so writing the closed-shell form and letting it stand
    // for both is wrong the moment the cell is spin-polarised — and wrong *quietly*, since the
    // gradient stays smooth and the SCF stays converged. Measured on a doublet H chain it put the
    // analytic gradient 2.9e-5 eV/Bohr from the finite difference of its own energy, against
    // 6.9e-8 for the same test closed shell, and finite-differencing it again moved a soft phonon
    // by 7 cm⁻¹.
    let (spin_blocks, exchange_scale): (Vec<&RealSpaceBlocks>, f64) =
        match (&scf.density_blocks_alpha, &scf.density_blocks_beta) {
            (Some(a), Some(b)) => (vec![a, b], 1.0),
            _ => (vec![&pt], 0.5),
        };

    let nat = molecule.atoms.len();
    let mut gradient = vec![Vec3::zero(); nat];
    let mut virial = Mat3::zero();

    for pr in &pairs.pairs {
        let t = translation_of(pr.shift, cell);
        let shift = Vec3::new(pr.shift[0], pr.shift[1], pr.shift[2]);
        let probe = Molecule::new(vec![
            Atom {
                z: molecule.atoms[pr.a].z,
                position: Vec3::zero(),
            },
            Atom {
                z: molecule.atoms[pr.b].z,
                position: molecule.atoms[pr.b].position + shift - molecule.atoms[pr.a].position,
            },
        ]);
        let (local_a, _lb, te, s) = pair_dual(&probe, params, 0, 1)?;
        let swapped = local_a != 0;
        let (a, b) = if swapped { (pr.b, pr.a) } else { (pr.a, pr.b) };
        let t_ab = if swapped { [-t[0], -t[1], -t[2]] } else { t };
        let ea = params.element(molecule.atoms[a].z)?;
        let eb = params.element(molecule.atoms[b].z)?;
        let (oa, ob) = (basis.atom_offset[a], basis.atom_offset[b]);
        let (na, nb) = (basis.atom_norb[a], basis.atom_norb[b]);

        let mut f = [0.0_f64; 3];
        // Resonance: weighted by the inter-cell density P^T.
        for (i, srow) in s.iter().enumerate().take(na) {
            let bi = resonance_beta(ea, basis.aos[oa + i].orb);
            for (j, sij) in srow.iter().enumerate().take(nb) {
                let bj = resonance_beta(eb, basis.aos[ob + j].orb);
                let coef = read_block(&pt, t_ab, oa + i, ob + j) * (bi + bj);
                for (ax, fx) in f.iter_mut().enumerate() {
                    *fx += coef * sij.d[ax];
                }
            }
        }
        // Electron-core attraction: on-site blocks.
        for i in 0..na {
            for j in 0..na {
                let coef = pt.h0[(oa + i, oa + j)];
                for (ax, fx) in f.iter_mut().enumerate() {
                    *fx += coef * te.e1b(i, j).d[ax];
                }
            }
        }
        for k in 0..nb {
            for l in 0..nb {
                let coef = pt.h0[(ob + k, ob + l)];
                for (ax, fx) in f.iter_mut().enumerate() {
                    *fx += coef * te.e2a(k, l).d[ax];
                }
            }
        }
        // Two-electron: Coulomb from on-site blocks, exchange from P^T.
        for mu in 0..na {
            for nu in 0..na {
                for la in 0..nb {
                    for si in 0..nb {
                        let dw = te.two_e(mu, nu, la, si).d;
                        let coul = pt.h0[(oa + mu, oa + nu)] * pt.h0[(ob + la, ob + si)];
                        let exch = -exchange_scale
                            * spin_blocks
                                .iter()
                                .map(|p| {
                                    read_block(p, t_ab, oa + mu, ob + la)
                                        * read_block(p, t_ab, oa + nu, ob + si)
                                })
                                .sum::<f64>();
                        let coef = coul + exch;
                        for (ax, fx) in f.iter_mut().enumerate() {
                            *fx += coef * dw[ax];
                        }
                    }
                }
            }
        }
        let force = Vec3::new(f[0], f[1], f[2]);
        let d = molecule.atoms[b].position + (if swapped { shift * -1.0 } else { shift })
            - molecule.atoms[a].position;
        gradient[b] += force;
        gradient[a] -= force;
        for bb in 0..3 {
            let db = d.get(bb);
            virial.col[bb] += Vec3::new(force.x * db, force.y * db, force.z * db);
        }
    }

    // Core-core, long-range and corrections are density-independent in form and
    // identical to the Γ path.
    let (cc_grad, cc_virial) = crate::pbc::gradient::core_core_gradient_and_virial_at(
        options.pairs_as_at.as_deref(),
        molecule,
        params,
        Some(cell),
        options.integral_cutoff,
    )?;
    for (g, c) in gradient.iter_mut().zip(&cc_grad) {
        *g += *c;
    }
    virial = virial + cc_virial;

    let q = &scf.charges;
    let positions: Vec<Vec3> = molecule.atoms.iter().map(|a| a.position).collect();
    if let Some(ew) = crate::pbc::ewald(
        &positions,
        q,
        cell,
        &options.electrostatics.ewald,
        options.electrostatics.charged,
    ) {
        for (g, e) in gradient.iter_mut().zip(&ew.gradient) {
            *g += *e * PM6_EV;
        }
        if let Some(s) = crate::pbc::ewald::ewald_strain_derivative(
            &positions,
            q,
            cell,
            &options.electrostatics.ewald,
            options.electrostatics.charged,
            1.0e-5,
        ) {
            virial = virial + s.scale(PM6_EV);
        }
        for pr in &pairs.pairs {
            if pr.r <= 0.0 {
                continue;
            }
            let shift = Vec3::new(pr.shift[0], pr.shift[1], pr.shift[2]);
            let d = molecule.atoms[pr.b].position + shift - molecule.atoms[pr.a].position;
            let force = d * (PM6_EV * q[pr.a] * q[pr.b] / (pr.r * pr.r * pr.r));
            gradient[pr.b] += force;
            gradient[pr.a] -= force;
            for bb in 0..3 {
                let db = d.get(bb);
                virial.col[bb] += Vec3::new(force.x * db, force.y * db, force.z * db);
            }
        }
    }

    let mut corr_opts = options.scf.correction_options();
    corr_opts.cell = Some(*cell);
    if !corr_opts.is_empty() {
        let (grad, strain) =
            crate::pbc::gradient::correction_gradient_and_strain_pub(molecule, cell, corr_opts)?;
        for (g, c) in gradient.iter_mut().zip(&grad) {
            *g += *c;
        }
        virial = virial + strain;
    }

    let volume = cell.volume().max(1.0e-30);
    let stress = virial.scale(1.0 / volume);
    let stress_voigt = [
        stress.col[0].x,
        stress.col[1].y,
        stress.col[2].z,
        stress.col[2].y,
        stress.col[2].x,
        stress.col[1].x,
    ];
    let forces: Vec<Vec3> = gradient.iter().map(|g| *g * -1.0).collect();
    let max_gradient = gradient
        .iter()
        .flat_map(|g| g.to_array())
        .fold(0.0_f64, |m, v| m.max(v.abs()));

    Ok(KpointGradient {
        scf,
        gradient,
        forces,
        strain_derivative: virial,
        stress,
        stress_voigt,
        max_gradient,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::pbc::kpoints::KMesh;
    use crate::pbc::kscf::Smearing;

    fn chain(n: usize, spacing: f64) -> Molecule {
        let mut s = format!("{}\nchain\n", 3 * n);
        for k in 0..n {
            let x = k as f64 * spacing;
            s.push_str(&format!(
                "O {:.6} 0.0 0.0\nH {:.6} 0.05 0.0\nH {:.6} 0.9278 0.07\n",
                x,
                x + 0.9584,
                x - 0.24
            ));
        }
        Molecule::from_xyz_str(&s, 0.0).unwrap()
    }

    fn options(cell: &Cell, nk: usize) -> KpointOptions {
        let mut o = KpointOptions::new(KMesh::monkhorst_pack(cell, [nk, 1, 1], true));
        o.smearing = Smearing::None;
        o
    }

    /// The k-sampled gradient must be the derivative of the k-sampled energy.
    #[test]
    fn kpoint_gradient_matches_finite_differences() {
        let params = Pm6Parameters::standard().unwrap();
        let ang = 1.0 / crate::constants::PM6_A0;
        let mol = chain(1, 6.0);
        let cell = Cell::orthorhombic(6.0 * ang, 400.0, 400.0).with_pbc([true, false, false]);
        let opts = options(&cell, 6);
        let g = kpoint_gradient(&mol, &params, &cell, &opts).expect("k gradient");
        let step = 1.0e-4;
        let mut worst = 0.0_f64;
        for (a, k) in [(0usize, 0usize), (0, 1), (1, 0), (2, 2)] {
            let mut plus = mol.clone();
            let mut minus = mol.clone();
            let shift = |m: &mut Molecule, s: f64| match k {
                0 => m.atoms[a].position.x += s,
                1 => m.atoms[a].position.y += s,
                _ => m.atoms[a].position.z += s,
            };
            shift(&mut plus, step);
            shift(&mut minus, -step);
            let ep = run_pm6_kpoints(&plus, &params, &cell, &opts)
                .unwrap()
                .total_ev;
            let em = run_pm6_kpoints(&minus, &params, &cell, &opts)
                .unwrap()
                .total_ev;
            let fd = (ep - em) / (2.0 * step);
            let an = g.gradient[a].get(k);
            eprintln!(
                "atom {a} axis {k}: analytic {an:+.8}, FD {fd:+.8}, D {:.2e}",
                an - fd
            );
            worst = worst.max((an - fd).abs());
        }
        assert!(
            worst < 5.0e-3,
            "k-point gradient disagrees with finite differences by {worst:.3e} eV/Bohr"
        );
    }

    /// The k-sampled stress must be the strain derivative of the k-sampled
    /// energy.
    #[test]
    fn kpoint_stress_matches_finite_differences() {
        let params = Pm6Parameters::standard().unwrap();
        let ang = 1.0 / crate::constants::PM6_A0;
        let mol = chain(1, 6.0);
        let cell = Cell::orthorhombic(6.0 * ang, 26.0 * ang, 27.0 * ang);
        let opts = options(&cell, 4);
        let g = kpoint_gradient(&mol, &params, &cell, &opts).expect("k gradient");
        let step = 1.0e-4;
        let mut worst = 0.0_f64;
        for (a, b) in [(0usize, 0usize), (1, 1), (0, 1)] {
            let mut eps = Mat3::zero();
            let half = 0.5 * step;
            eps.col[b] += basis_vec(a) * half;
            eps.col[a] += basis_vec(b) * half;
            let energy = |e: Mat3| -> f64 {
                let m = Mat3::identity() + e;
                let mut moved = mol.clone();
                for at in &mut moved.atoms {
                    at.position = m.mul_vec(at.position);
                }
                run_pm6_kpoints(&moved, &params, &cell.strained(e), &opts)
                    .unwrap()
                    .total_ev
            };
            let fd = (energy(eps) - energy(Mat3::zero() - eps)) / (2.0 * step);
            let an = g.strain_derivative.col[b].get(a);
            eprintln!(
                "strain ({a},{b}): analytic {an:+.6}, FD {fd:+.6}, D {:.2e}",
                an - fd
            );
            worst = worst.max((an - fd).abs());
        }
        assert!(
            worst < 1.0e-1,
            "k-point stress disagrees with finite differences by {worst:.3e} eV"
        );
    }

    fn basis_vec(i: usize) -> Vec3 {
        match i {
            0 => Vec3::new(1.0, 0.0, 0.0),
            1 => Vec3::new(0.0, 1.0, 0.0),
            _ => Vec3::new(0.0, 0.0, 1.0),
        }
    }
}
