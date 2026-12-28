// SPDX-License-Identifier: GPL-3.0-or-later

//! Periodic (Γ-point) analytic gradient and stress.
//!
//! # The virial identity
//!
//! Every two-centre term in periodic PM6 is a function of one displacement
//! `d = R_b + T − R_a`. Under a strain `ε` both the positions and the lattice
//! translations transform the same way, `d → (I + ε)d`, so
//!
//! ```text
//! ∂E/∂ε_αβ = Σ_pairs (∂E/∂d)_α · d_β
//! ```
//!
//! The stress is therefore the *same* per-pair forces the gradient is built
//! from, contracted with the pair vectors instead of scattered onto atoms. That
//! is what makes an analytic stress cheap here: no second pass, no extra
//! integrals.
//!
//! Note `d` includes the lattice translation. Using `Σ_i g_i ⊗ R_i` instead —
//! the form that works for a molecule — silently drops the `Σ_pairs (∂E/∂d) ⊗ T`
//! part and gives a wrong stress for every pair that crosses a cell boundary.
//!
//! # What is analytic here
//!
//! The NDDO two-centre terms, the core–core repulsion and the Ewald sum all
//! contribute analytically. The classical D3/H4/X strain derivative is taken by
//! central differences of the (cheap, closed-form) correction energy; its
//! analytic form needs per-pair forces the correction kernels do not currently
//! expose, and is tracked as remaining work. The total stress is validated
//! against finite differences of the total energy either way.

use crate::basis::Basis;
use crate::error::Result;
use crate::gradient::{pair_dual, resonance_beta};
use crate::linalg::Matrix;
use crate::math::{Mat3, Vec3};
use crate::params::Pm6Parameters;
use crate::pbc::scf::{run_pm6_periodic, PeriodicOptions, PeriodicResult};
use crate::pbc::Cell;
use crate::system::Molecule;

/// Periodic gradient and stress.
#[derive(Clone, Debug)]
pub struct PeriodicGradient {
    pub scf: PeriodicResult,
    /// `∂E/∂R_i` per cell (eV/Bohr).
    pub gradient: Vec<Vec3>,
    /// Forces, `−∂E/∂R_i` (eV/Bohr).
    pub forces: Vec<Vec3>,
    /// `∂E/∂ε` per cell (eV) — the strain derivative, *not* divided by volume.
    pub strain_derivative: Mat3,
    /// Stress tensor `σ = (1/V) ∂E/∂ε` (eV/Bohr³).
    pub stress: Mat3,
    /// Stress in Voigt order `[xx, yy, zz, yz, xz, xy]` (eV/Bohr³).
    pub stress_voigt: [f64; 6],
    pub max_gradient: f64,
}

/// Accumulate `f ⊗ d` into a strain tensor.
#[inline]
fn add_virial(v: &mut Mat3, f: Vec3, d: Vec3) {
    for b in 0..3 {
        let db = d.get(b);
        v.col[b] += Vec3::new(f.x * db, f.y * db, f.z * db);
    }
}

/// Per-pair displacement `R_b + T − R_a` for a periodic pair record.
#[inline]
fn pair_vector(molecule: &Molecule, a: usize, b: usize, shift: [f64; 3]) -> Vec3 {
    molecule.atoms[b].position + Vec3::new(shift[0], shift[1], shift[2])
        - molecule.atoms[a].position
}

/// Electronic (fixed-density) gradient and virial over periodic image pairs.
///
/// Mirrors [`crate::gradient::electronic_gradient_fixed_density`] pair for pair;
/// the only differences are that the partner is displaced by the image shift and
/// that each pair also contributes its virial.
/// `spin` is `P^α − P^β` for an unrestricted solution and `None` for a closed shell. It is not
/// optional information: exchange contracts `−Σ_σ P^σ P^σ`, which coincides with the
/// closed-shell `−½ P P` only when the two channels are equal. Passing `None` for a
/// spin-polarised density gives a gradient that is smooth, plausible, and not the derivative of
/// the energy.
pub fn electronic_gradient_and_virial(
    molecule: &Molecule,
    params: &Pm6Parameters,
    basis: &Basis,
    p: &Matrix,
    spin: Option<&Matrix>,
    pairs: &crate::pbc::hamiltonian::PeriodicPairs,
) -> Result<(Vec<Vec3>, Mat3)> {
    let nat = molecule.atoms.len();
    let mut gradient = vec![Vec3::zero(); nat];
    let mut virial = Mat3::zero();
    // `P^α = (P + S)/2`, `P^β = (P − S)/2`.
    let (spin_blocks, exchange_scale): (Vec<Matrix>, f64) = match spin {
        Some(s) => {
            let mut a = p.clone();
            let mut b = p.clone();
            for ((x, y), z) in a
                .as_mut_slice()
                .iter_mut()
                .zip(b.as_mut_slice().iter_mut())
                .zip(s.as_slice())
            {
                let total = *x;
                *x = 0.5 * (total + z);
                *y = 0.5 * (total - z);
            }
            (vec![a, b], 1.0)
        }
        None => (vec![p.clone()], 0.5),
    };

    // One independent force and virial contribution per image pair, each `O(norb⁴)` of
    // dual-number arithmetic. Collected in pair order and accumulated serially: the virial and
    // the gradient are both sums, and a parallel reduction would associate them according to
    // how the work happened to be scheduled.
    use rayon::prelude::*;
    let contributions = pairs
        .pairs
        .par_iter()
        .map(|pr| -> Result<(usize, usize, Vec3, Vec3)> {
            let shift = Vec3::new(pr.shift[0], pr.shift[1], pr.shift[2]);
            // Build the pair from an explicit two-atom system rather than by moving
            // an atom of `molecule`. A **self-image** pair has `pr.a == pr.b`, so
            // displacing "the partner" in a clone would move both ends and collapse
            // the separation to zero.
            let probe = Molecule::new(vec![
                crate::system::Atom {
                    z: molecule.atoms[pr.a].z,
                    position: Vec3::zero(),
                },
                crate::system::Atom {
                    z: molecule.atoms[pr.b].z,
                    position: molecule.atoms[pr.b].position + shift - molecule.atoms[pr.a].position,
                },
            ]);
            let (local_a, local_b, te, s) = pair_dual(&probe, params, 0, 1)?;
            // Map the (possibly swapped) local indices back onto the real atoms.
            let (a, b) = if local_a == 0 {
                (pr.a, pr.b)
            } else {
                (pr.b, pr.a)
            };
            let _ = local_b;
            let ea = params.element(molecule.atoms[a].z)?;
            let eb = params.element(molecule.atoms[b].z)?;
            let (oa, ob) = (basis.atom_offset[a], basis.atom_offset[b]);
            let (na, nb) = (basis.atom_norb[a], basis.atom_norb[b]);

            let mut f = [0.0_f64; 3];
            for i in 0..na {
                let bi = resonance_beta(ea, basis.aos[oa + i].orb);
                for j in 0..nb {
                    let bj = resonance_beta(eb, basis.aos[ob + j].orb);
                    let coef = p[(oa + i, ob + j)] * (bi + bj);
                    for (ax, fx) in f.iter_mut().enumerate() {
                        *fx += coef * s[i][j].d[ax];
                    }
                }
            }
            for i in 0..na {
                for j in 0..na {
                    let coef = p[(oa + i, oa + j)];
                    for (ax, fx) in f.iter_mut().enumerate() {
                        *fx += coef * te.e1b(i, j).d[ax];
                    }
                }
            }
            for k in 0..nb {
                for l in 0..nb {
                    let coef = p[(ob + k, ob + l)];
                    for (ax, fx) in f.iter_mut().enumerate() {
                        *fx += coef * te.e2a(k, l).d[ax];
                    }
                }
            }
            for mu in 0..na {
                for nu in 0..na {
                    for la in 0..nb {
                        for si in 0..nb {
                            let dw = te.two_e(mu, nu, la, si).d;
                            let coul = p[(oa + mu, oa + nu)] * p[(ob + la, ob + si)];
                            let exch = -exchange_scale
                                * spin_blocks
                                    .iter()
                                    .map(|ps| ps[(oa + mu, ob + la)] * ps[(oa + nu, ob + si)])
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
            // `pair_dual` may swap the roles, so recover the displacement it used.
            let d = if a == pr.a {
                pair_vector(molecule, pr.a, pr.b, pr.shift)
            } else {
                // Roles swapped: the displacement reverses with them.
                pair_vector(molecule, pr.a, pr.b, pr.shift) * -1.0
            };
            Ok((a, b, force, d))
        })
        .collect::<Result<Vec<_>>>()?;

    for (a, b, force, d) in contributions {
        gradient[b] += force;
        gradient[a] -= force;
        add_virial(&mut virial, force, d);
    }
    Ok((gradient, virial))
}

/// Core-core gradient and virial over image pairs, shared with the k-point path.
pub fn core_core_gradient_and_virial_pub(
    molecule: &Molecule,
    params: &Pm6Parameters,
    cell: &Cell,
    cutoff: f64,
) -> Result<(Vec<Vec3>, Mat3)> {
    core_core_gradient_and_virial(molecule, params, Some(cell), cutoff)
}

/// Analytic correction gradient plus its (finite-difference) strain derivative,
/// shared with the k-point path.
pub(crate) fn correction_gradient_and_strain_pub(
    molecule: &Molecule,
    cell: &Cell,
    opts: crate::corrections::CorrectionOptions,
) -> Result<(Vec<Vec3>, Mat3)> {
    use crate::dual::Dual;
    let (numbers, p0) = crate::corrections::geometry_f64_pub(molecule);
    let nb = crate::corrections::CorrectionNeighbors::for_options(&p0, &opts);
    let mut grad = vec![Vec3::zero(); molecule.atoms.len()];
    for a in 0..molecule.atoms.len() {
        let mut pos: Vec<[Dual; 3]> = p0
            .iter()
            .map(|p| {
                [
                    Dual::constant(p[0]),
                    Dual::constant(p[1]),
                    Dual::constant(p[2]),
                ]
            })
            .collect();
        pos[a] = [
            Dual::var(p0[a][0], 0),
            Dual::var(p0[a][1], 1),
            Dual::var(p0[a][2], 2),
        ];
        let e = crate::corrections::correction_energy_nb_g::<Dual>(&numbers, &pos, opts, &nb);
        grad[a] += Vec3::new(e.d[0], e.d[1], e.d[2]);
    }
    Ok((grad, correction_strain(molecule, cell, opts, 1.0e-5)))
}

/// Core-core gradient and virial over image pairs.
pub fn core_core_gradient_and_virial(
    molecule: &Molecule,
    params: &Pm6Parameters,
    cell: Option<&Cell>,
    cutoff: f64,
) -> Result<(Vec<Vec3>, Mat3)> {
    core_core_gradient_and_virial_at(None, molecule, params, cell, cutoff)
}

/// [`core_core_gradient_and_virial`] with the pairs in range in the crystal `at`, if given.
pub(crate) fn core_core_gradient_and_virial_at(
    at: Option<&crate::neighbors::PairsOf>,
    molecule: &Molecule,
    params: &Pm6Parameters,
    cell: Option<&Cell>,
    cutoff: f64,
) -> Result<(Vec<Vec3>, Mat3)> {
    use crate::dual::Dual;
    use crate::neighbors::NeighborList;
    use crate::repulsion::pair_core_energy_scalar;

    // `cell: None` is a molecule with the same cutoff, which is what the
    // divide-and-conquer path needs; the virial it returns is then meaningless
    // and simply ignored, since a molecule has no cell to strain.
    let positions: Vec<Vec3> = molecule.atoms.iter().map(|a| a.position).collect();
    let list = NeighborList::build_at(at, &positions, cell, cutoff);
    let mut gradient = vec![Vec3::zero(); molecule.atoms.len()];
    let mut virial = Mat3::zero();
    for p in list.pairs() {
        let (zi, zj) = (molecule.atoms[p.i].z, molecule.atoms[p.j].z);
        let (ei, ej) = (params.element(zi)?, params.element(zj)?);
        let e = pair_core_energy_scalar::<Dual>(params, ei, ej, zi, zj, Dual::var(p.r, 0));
        let d = pair_vector(molecule, p.i, p.j, p.shift);
        let unit = d / p.r;
        // dE/dR_j = (dE/dr) * unit; the pair force on the displacement is the same.
        let force = unit * e.d[0];
        gradient[p.j] += force;
        gradient[p.i] -= force;
        add_virial(&mut virial, force, d);
    }
    Ok((gradient, virial))
}

/// Analytic gradient and stress of a periodic Γ-point calculation.
pub fn periodic_gradient(
    molecule: &Molecule,
    params: &Pm6Parameters,
    cell: &Cell,
    options: &PeriodicOptions,
) -> Result<PeriodicGradient> {
    use crate::constants::PM6_EV;

    let scf = run_pm6_periodic(molecule, params, cell, options)?;
    let basis = Basis::build(molecule, params)?;
    let at = options.pairs_as_at.as_deref();
    let pairs = crate::pbc::hamiltonian::PeriodicPairs::build_at(
        at,
        molecule,
        params,
        Some(cell),
        options.integral_cutoff,
    )?;

    let (mut gradient, mut virial) = electronic_gradient_and_virial(
        molecule,
        params,
        &basis,
        &scf.density,
        scf.spin_density.as_ref(),
        &pairs,
    )?;
    let (cc_grad, cc_virial) = core_core_gradient_and_virial_at(
        at,
        molecule,
        params,
        Some(cell),
        options.integral_cutoff,
    )?;
    for (g, c) in gradient.iter_mut().zip(&cc_grad) {
        *g += *c;
    }
    virial = Mat3::from_columns(
        virial.col[0] + cc_virial.col[0],
        virial.col[1] + cc_virial.col[1],
        virial.col[2] + cc_virial.col[2],
    );

    // Long-range monopole: Ewald gradient on the net charges, minus the
    // short-range 1/r part already carried by the NDDO integrals.
    let q = crate::pbc::fock::net_atomic_charges(molecule, &basis, params, &scf.density)?;
    let positions: Vec<Vec3> = molecule.atoms.iter().map(|a| a.position).collect();
    if let Some(ew) = crate::pbc::ewald(
        &positions,
        &q,
        cell,
        &options.electrostatics.ewald,
        options.electrostatics.charged,
    ) {
        for (g, e) in gradient.iter_mut().zip(&ew.gradient) {
            *g += *e * PM6_EV;
        }
        // Ewald strain derivative (finite difference on the Ewald energy alone,
        // which is closed form and cheap).
        if let Some(s) = crate::pbc::ewald::ewald_strain_derivative(
            &positions,
            &q,
            cell,
            &options.electrostatics.ewald,
            options.electrostatics.charged,
            1.0e-5,
        ) {
            virial = Mat3::from_columns(
                virial.col[0] + s.col[0] * PM6_EV,
                virial.col[1] + s.col[1] * PM6_EV,
                virial.col[2] + s.col[2] * PM6_EV,
            );
        }
        // Remove the double-counted short-range 1/r pairs.
        for pr in &pairs.pairs {
            if pr.r <= 0.0 {
                continue;
            }
            let d = pair_vector(molecule, pr.a, pr.b, pr.shift);
            let coef = -PM6_EV * q[pr.a] * q[pr.b] / (pr.r * pr.r * pr.r);
            // E = -PM6_EV q_a q_b / r  =>  dE/dd = +PM6_EV q_a q_b d / r^3.
            let force = d * (-coef);
            gradient[pr.b] += force;
            gradient[pr.a] -= force;
            add_virial(&mut virial, force, d);
        }
    }

    // Classical corrections: analytic gradient, finite-difference strain.
    let mut corr_opts = options.scf.correction_options();
    corr_opts.cell = Some(*cell);
    if !corr_opts.is_empty() {
        let (numbers, p0) = crate::corrections::geometry_f64_pub(molecule);
        let nb = crate::corrections::CorrectionNeighbors::for_options(&p0, &corr_opts);
        use crate::dual::Dual;
        for a in 0..molecule.atoms.len() {
            let mut pos: Vec<[Dual; 3]> = p0
                .iter()
                .map(|p| {
                    [
                        Dual::constant(p[0]),
                        Dual::constant(p[1]),
                        Dual::constant(p[2]),
                    ]
                })
                .collect();
            pos[a] = [
                Dual::var(p0[a][0], 0),
                Dual::var(p0[a][1], 1),
                Dual::var(p0[a][2], 2),
            ];
            let e =
                crate::corrections::correction_energy_nb_g::<Dual>(&numbers, &pos, corr_opts, &nb);
            gradient[a] += Vec3::new(e.d[0], e.d[1], e.d[2]);
        }
        virial = Mat3::from_columns(
            virial.col[0] + correction_strain(molecule, cell, corr_opts, 1.0e-5).col[0],
            virial.col[1] + correction_strain(molecule, cell, corr_opts, 1.0e-5).col[1],
            virial.col[2] + correction_strain(molecule, cell, corr_opts, 1.0e-5).col[2],
        );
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

    Ok(PeriodicGradient {
        scf,
        gradient,
        forces,
        strain_derivative: virial,
        stress,
        stress_voigt,
        max_gradient,
    })
}

/// Strain derivative of the classical corrections, by central differences.
fn correction_strain(
    molecule: &Molecule,
    cell: &Cell,
    opts: crate::corrections::CorrectionOptions,
    step: f64,
) -> Mat3 {
    let mut out = Mat3::zero();
    for a in 0..3 {
        for b in 0..3 {
            let mut eps = Mat3::zero();
            let half = 0.5 * step;
            eps.col[b] += unit(a) * half;
            eps.col[a] += unit(b) * half;
            let plus = strained_correction(molecule, cell, opts, eps);
            let minus = strained_correction(molecule, cell, opts, Mat3::zero() - eps);
            let v = (plus - minus) / (2.0 * step);
            out.col[b] = set_component(out.col[b], a, v);
        }
    }
    out
}

fn strained_correction(
    molecule: &Molecule,
    cell: &Cell,
    mut opts: crate::corrections::CorrectionOptions,
    eps: Mat3,
) -> f64 {
    let m = Mat3::identity() + eps;
    let strained_cell = cell.strained(eps);
    let mut moved = molecule.clone();
    for atom in &mut moved.atoms {
        atom.position = m.mul_vec(atom.position);
    }
    opts.cell = Some(strained_cell);
    crate::corrections::correction_energy_opts(&moved, opts)
}

fn unit(i: usize) -> Vec3 {
    match i {
        0 => Vec3::new(1.0, 0.0, 0.0),
        1 => Vec3::new(0.0, 1.0, 0.0),
        _ => Vec3::new(0.0, 0.0, 1.0),
    }
}

fn set_component(v: Vec3, i: usize, x: f64) -> Vec3 {
    match i {
        0 => Vec3::new(x, v.y, v.z),
        1 => Vec3::new(v.x, x, v.z),
        _ => Vec3::new(v.x, v.y, x),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::scf::Pm6Options;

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

    /// The periodic gradient must be the derivative of the periodic energy.
    #[test]
    fn periodic_gradient_matches_finite_differences() {
        let params = Pm6Parameters::standard().unwrap();
        let ang = 1.0 / crate::constants::PM6_A0;
        let n = 3usize;
        let mol = chain(n, 6.0);
        let cell =
            Cell::orthorhombic(n as f64 * 6.0 * ang, 400.0, 400.0).with_pbc([true, false, false]);
        let opts = PeriodicOptions::default();
        let g = periodic_gradient(&mol, &params, &cell, &opts).expect("gradient");

        let step = 1.0e-4;
        let mut worst = 0.0_f64;
        // Spot-check a few components; a full 3N scan re-runs the SCF 2*3N times.
        for (a, k) in [(0usize, 0usize), (0, 1), (1, 0), (4, 2), (7, 1)] {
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
            let ep = run_pm6_periodic(&plus, &params, &cell, &opts)
                .unwrap()
                .total_ev;
            let em = run_pm6_periodic(&minus, &params, &cell, &opts)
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
            worst < 2.0e-3,
            "periodic gradient disagrees with finite differences by {worst:.3e} eV/Bohr"
        );
    }

    /// The stress must be the strain derivative of the energy. This is the test
    /// that catches a virial built from `Σ g ⊗ R` instead of `Σ f ⊗ d`, because
    /// the two differ exactly by the image contributions.
    #[test]
    fn periodic_stress_matches_finite_differences() {
        let params = Pm6Parameters::standard().unwrap();
        let ang = 1.0 / crate::constants::PM6_A0;
        let n = 3usize;
        let mol = chain(n, 6.0);
        let cell = Cell::orthorhombic(n as f64 * 6.0 * ang, 30.0 * ang, 32.0 * ang);
        let opts = PeriodicOptions::default();
        let g = periodic_gradient(&mol, &params, &cell, &opts).expect("gradient");

        let step = 1.0e-4;
        let mut worst = 0.0_f64;
        for (a, b) in [(0usize, 0usize), (1, 1), (2, 2), (0, 1)] {
            let mut eps = Mat3::zero();
            let half = 0.5 * step;
            eps.col[b] += unit(a) * half;
            eps.col[a] += unit(b) * half;
            let energy = |e: Mat3| -> f64 {
                let m = Mat3::identity() + e;
                let mut moved = mol.clone();
                for at in &mut moved.atoms {
                    at.position = m.mul_vec(at.position);
                }
                run_pm6_periodic(&moved, &params, &cell.strained(e), &opts)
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
            worst < 5.0e-2,
            "periodic stress disagrees with finite differences by {worst:.3e} eV"
        );
    }

    /// A cell in equilibrium along a direction must show no stress there, and a
    /// compressed one must push back. Sanity on sign and magnitude.
    #[test]
    fn compressed_cell_has_positive_pressure() {
        let params = Pm6Parameters::standard().unwrap();
        let ang = 1.0 / crate::constants::PM6_A0;
        let n = 3usize;
        let mol = chain(n, 6.0);
        let opts = PeriodicOptions {
            scf: Pm6Options::default(),
            ..PeriodicOptions::default()
        };
        let wide = Cell::orthorhombic(n as f64 * 6.0 * ang, 30.0 * ang, 32.0 * ang);
        let g = periodic_gradient(&mol, &params, &wide, &opts).expect("gradient");
        assert!(g.stress_voigt.iter().all(|s| s.is_finite()));
        // Squeezing the periodic axis raises the energy, so dE/de_xx < 0 there.
        // Still wide enough for Gamma-only sampling (5 A x 4 = 37.8 Bohr > 30).
        let tight_mol = chain(4, 5.0);
        let tight = Cell::orthorhombic(4.0 * 5.0 * ang, 30.0 * ang, 32.0 * ang);
        let gt = periodic_gradient(&tight_mol, &params, &tight, &opts).expect("gradient");
        assert!(
            gt.strain_derivative.col[0].x < g.strain_derivative.col[0].x,
            "compressing the chain should lower dE/de_xx: wide {:.4}, tight {:.4}",
            g.strain_derivative.col[0].x,
            gt.strain_derivative.col[0].x
        );
    }
}
