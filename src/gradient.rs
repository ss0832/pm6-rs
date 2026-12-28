// SPDX-License-Identifier: GPL-3.0-or-later

//! Nuclear gradients of the PM6 total energy.
//!
//! Because NDDO works in an orthonormal AO basis, the SCF energy is stationary with respect to
//! the density, so the nuclear gradient is the derivative of the energy expression at the
//! **fixed converged density** (there is no Pulay/overlap-constraint term). Three routines are
//! provided:
//!
//! * [`closed_form_gradient`] — the primary, **fully closed-form** gradient (forward-mode
//!   dual-number AD of every integral kernel; radial *and* angular overlap analytic for
//!   `n ≤ 3`). No SCF re-runs and no finite differences. This is what the optimizer uses.
//! * [`analytic_gradient`] — the same Hellmann–Feynman gradient with the electronic term taken
//!   by fixed-density central differences (the core-core term and the corrections stay
//!   closed-form). Kept as a cross-check, for closed shells.
//! * [`numerical_gradient`] — a full-SCF central-difference gradient, kept as an independent
//!   correctness reference (each Cartesian component re-runs the SCF twice).

use crate::basis::Basis;
use crate::dual::Dual;
use crate::error::Result;
use crate::fock::build_fock;
use crate::hamiltonian::build_core;
use crate::linalg::Matrix;
use crate::math::Vec3;
use crate::params::Pm6Parameters;
use crate::repulsion::core_core_energy;
use crate::scf::{run_pm6, run_pm6_from, Pm6Options, Pm6Result, ScfGuess};
use crate::system::Molecule;

/// Electronic energy (eV) at a **fixed density** matrix (no SCF, no core-core term).
pub fn electronic_energy_at_fixed_density(
    molecule: &Molecule,
    params: &Pm6Parameters,
    density: &Matrix,
) -> Result<f64> {
    let basis = Basis::build(molecule, params)?;
    let core = build_core(molecule, &basis, params)?;
    let f = build_fock(molecule, &basis, params, &core, density)?;
    Ok(0.5 * (density.frobenius_dot(&core.h_core) + density.frobenius_dot(&f)))
}

/// Total PM6 energy (eV) at a **fixed density** (electronic + core-core).
pub fn energy_at_fixed_density(
    molecule: &Molecule,
    params: &Pm6Parameters,
    density: &Matrix,
) -> Result<f64> {
    Ok(
        electronic_energy_at_fixed_density(molecule, params, density)?
            + core_core_energy(molecule, params)?,
    )
}

/// Hellmann–Feynman nuclear gradient. `step` is the displacement in Bohr (default 5e-4).
///
/// This is the finite-difference reference path, kept as the independent check on
/// [`closed_form_gradient`]. It differences [`electronic_energy_at_fixed_density`], which has no
/// field argument and one density for both spins, so an external field and an open shell are
/// **refused** here rather than silently dropped — [`closed_form_gradient`] has both.
pub fn analytic_gradient(
    molecule: &Molecule,
    params: &Pm6Parameters,
    options: &Pm6Options,
    step: f64,
) -> Result<GradientResult> {
    use rayon::prelude::*;

    if options.electric_field.is_some() {
        return Err(crate::error::Pm6Error::InvalidInput(
            "analytic_gradient is the fixed-density finite-difference reference and does not \
             carry an external field; use closed_form_gradient"
                .to_string(),
        ));
    }
    crate::hessian::check_step(step)?;
    let scf = run_pm6(molecule, params, options)?;
    if scf.unrestricted {
        return Err(crate::error::Pm6Error::InvalidInput(
            "analytic_gradient is for closed shells; use closed_form_gradient".to_string(),
        ));
    }
    let energy_ev = scf.total_ev;
    let nat = molecule.atoms.len();
    let density = scf.density.clone();

    // Core-core repulsion and the classical terms: exact closed-form derivatives.
    let mut gradient = crate::repulsion::core_core_gradient(molecule, params)?;
    add_correction_gradient(molecule, options.correction_options(), &mut gradient);

    // Electronic term: Hellmann-Feynman (fixed converged density) central difference of the
    // electronic energy only — the 3N components are independent, so run them on rayon.
    let comps: Vec<(usize, usize)> = (0..nat).flat_map(|a| (0..3).map(move |k| (a, k))).collect();
    let electronic: Vec<(usize, usize, f64)> = comps
        .par_iter()
        .map(|&(a, k)| -> Result<(usize, usize, f64)> {
            let mut plus = molecule.clone();
            let mut minus = molecule.clone();
            displace(&mut plus.atoms[a].position, k, step);
            displace(&mut minus.atoms[a].position, k, -step);
            let ep = electronic_energy_at_fixed_density(&plus, params, &density)?;
            let em = electronic_energy_at_fixed_density(&minus, params, &density)?;
            Ok((a, k, (ep - em) / (2.0 * step)))
        })
        .collect::<Result<Vec<_>>>()?;
    for (a, k, g) in electronic {
        match k {
            0 => gradient[a].x += g,
            1 => gradient[a].y += g,
            _ => gradient[a].z += g,
        }
    }

    let forces: Vec<Vec3> = gradient.iter().map(|g| *g * -1.0).collect();
    let max_gradient = gradient
        .iter()
        .flat_map(|g| g.to_array())
        .fold(0.0_f64, |m, v| m.max(v.abs()));
    Ok(GradientResult {
        scf,
        energy_ev,
        gradient,
        forces,
        max_gradient,
    })
}

#[derive(Clone, Debug)]
pub struct GradientResult {
    /// Converged SCF result at the input geometry.
    pub scf: Pm6Result,
    /// Total energy (eV).
    pub energy_ev: f64,
    /// Gradient dE/dR in eV/Bohr (atomic-unit length).
    pub gradient: Vec<Vec3>,
    /// Forces = −gradient (eV/Bohr).
    pub forces: Vec<Vec3>,
    /// Largest gradient component magnitude (eV/Bohr).
    pub max_gradient: f64,
}

/// Finite-difference nuclear gradient. `step` is the displacement in Bohr (default 5e-4).
pub fn numerical_gradient(
    molecule: &Molecule,
    params: &Pm6Parameters,
    options: &Pm6Options,
    step: f64,
) -> Result<GradientResult> {
    crate::hessian::check_step(step)?;
    let scf = run_pm6(molecule, params, options)?;
    let energy_ev = scf.total_ev;
    let nat = molecule.atoms.len();
    let mut gradient = vec![Vec3::zero(); nat];

    let energy_at = |m: &Molecule| -> Result<f64> {
        // The same state on both sides, not whichever lies lowest there.
        Ok(run_pm6_from(m, params, options, &ScfGuess::near(Some(&scf)))?.total_ev)
    };

    for (a, atom_gradient) in gradient.iter_mut().enumerate() {
        for k in 0..3 {
            let mut plus = molecule.clone();
            let mut minus = molecule.clone();
            displace(&mut plus.atoms[a].position, k, step);
            displace(&mut minus.atoms[a].position, k, -step);
            let ep = energy_at(&plus)?;
            let em = energy_at(&minus)?;
            let g = (ep - em) / (2.0 * step);
            set_component(atom_gradient, k, g);
        }
    }

    let forces: Vec<Vec3> = gradient.iter().map(|g| *g * -1.0).collect();
    let max_gradient = gradient
        .iter()
        .flat_map(|g| g.to_array())
        .fold(0.0_f64, |m, v| m.max(v.abs()));

    Ok(GradientResult {
        scf,
        energy_ev,
        gradient,
        forces,
        max_gradient,
    })
}

/// Fully closed-form (dual-number) Hellmann–Feynman gradient. The two-electron and
/// core-attraction integral derivatives, the overlap (radial *and* angular, for valence shells
/// `n ≤ 3`), and the core-core term are all exact forward-mode AD — no SCF re-runs and no
/// finite differences. (Heavy elements, `n ≥ 4`, keep a tight 1-D radial overlap difference.)
/// Falls back to the fixed-density gradient for open-shell (UHF) systems.
/// Whether any atom in the molecule carries valence d orbitals.
pub(crate) fn has_d_atom(molecule: &Molecule, params: &Pm6Parameters) -> Result<bool> {
    for atom in &molecule.atoms {
        if params.element(atom.z)?.has_d() {
            return Ok(true);
        }
    }
    Ok(false)
}

/// Add the external field's nuclear gradient, `∂E_field/∂R_A = −q_A F` (eV/Bohr).
///
/// The field enters `h_core` as `F·R_A` on atom `A`'s AO diagonal and the cores contribute
/// `−Z_A F·R_A`, so the two combine to the *net* charge. The s–p term is geometry-independent and
/// contributes nothing. Nothing here is cacheable: `q_A` moves with the density.
fn add_field_gradient(options: &Pm6Options, scf: &Pm6Result, gradient: &mut [Vec3]) {
    let Some(f) = options.electric_field else {
        return;
    };
    for (g, d) in gradient
        .iter_mut()
        .zip(crate::dipole::field_gradient(&scf.charges, f))
    {
        *g += d;
    }
}

/// Fully closed-form Hellmann–Feynman gradient, at any orientation: see [`crate::rotations`] for the
/// bonds along z.
pub fn closed_form_gradient(
    molecule: &Molecule,
    params: &Pm6Parameters,
    options: &Pm6Options,
) -> Result<GradientResult> {
    closed_form_gradient_from(None, molecule, params, options)
}

/// [`closed_form_gradient`] of the state that `near` turns into when the atoms move a little,
/// or without one of the state [`run_pm6`] finds.
pub(crate) fn closed_form_gradient_from(
    near: Option<&Pm6Result>,
    molecule: &Molecule,
    params: &Pm6Parameters,
    options: &Pm6Options,
) -> Result<GradientResult> {
    let scf = run_pm6_from(molecule, params, options, &ScfGuess::near(near))?;
    if scf.unrestricted {
        // Open-shell: spin-resolved closed-form fixed-density (Hellmann–Feynman) gradient.
        let energy_ev = scf.total_ev;
        let mut gradient = fixed_density_gradient_uhf(molecule, params, &scf)?;
        add_correction_gradient(molecule, options.correction_options(), &mut gradient);
        add_field_gradient(options, &scf, &mut gradient);
        let forces: Vec<Vec3> = gradient.iter().map(|g| *g * -1.0).collect();
        let max_gradient = gradient
            .iter()
            .flat_map(|g| g.to_array())
            .fold(0.0_f64, |m, v| m.max(v.abs()));
        return Ok(GradientResult {
            scf,
            energy_ev,
            gradient,
            forces,
            max_gradient,
        });
    }
    let energy_ev = scf.total_ev;
    let mut gradient = fixed_density_gradient(molecule, params, &scf.density)?;
    add_correction_gradient(molecule, options.correction_options(), &mut gradient);
    add_field_gradient(options, &scf, &mut gradient);
    let forces: Vec<Vec3> = gradient.iter().map(|g| *g * -1.0).collect();
    let max_gradient = gradient
        .iter()
        .flat_map(|g| g.to_array())
        .fold(0.0_f64, |m, v| m.max(v.abs()));
    Ok(GradientResult {
        scf,
        energy_ev,
        gradient,
        forces,
        max_gradient,
    })
}

/// Total closed-form gradient (core-core + electronic) at an **arbitrary fixed density** `p`
/// (no SCF solve). Finite-differencing this over the nuclei at fixed `p` gives the skeleton
/// (fixed-density) second derivative used by the analytic Hessian.
pub fn fixed_density_gradient(
    molecule: &Molecule,
    params: &Pm6Parameters,
    p: &Matrix,
) -> Result<Vec<Vec3>> {
    let basis = Basis::build(molecule, params)?;
    let mut gradient = crate::repulsion::core_core_gradient(molecule, params)?;
    let elec = electronic_gradient_fixed_density(molecule, params, &basis, p)?;
    for (g, e) in gradient.iter_mut().zip(&elec) {
        *g += *e;
    }
    Ok(gradient)
}

/// Electronic part of the closed-form gradient at fixed density `p` (dual-number contraction).
/// Add the **analytic** D3/H4/X correction gradient into `gradient` (eV/Bohr).
///
/// # Scattered by term, not by atom (0.2.4)
///
/// This used to seed one atom at a time and differentiate the **entire** correction energy,
/// once per atom: `N` evaluations of an `O(N_terms)` expression. With a dispersion list that
/// reaches ~94.9 Bohr, `N_terms` is `O(N²)` on a compact system, so the correction gradient
/// was `O(N³)` — and it runs on every optimisation step and every MD step.
///
/// It is now assembled the way the correction *Hessian* has been since 0.2.3:
///
/// * The few-body terms (H4, H–H repulsion, halogen, the D3 hydrogen-bond term) are
///   differentiated **over their own participants** by
///   [`crate::corrections::term_hessian::scattered_correction_gradient`]. A four-atom term
///   costs four evaluations of that term, not four evaluations of everything.
/// * The dispersion is not few-body — every coordination number couples to every neighbour —
///   so it is closed-form through
///   [`crate::corrections::d3_hessian::dispersion_gradient`], which walks the pair list and
///   the coordination list once each.
///
/// The result is `O(N_terms)`, one order below what it replaced, and it is the same
/// arithmetic to within summation order: `the_scattered_correction_gradient_matches_the_per_atom_one`
/// checks it against a literal copy of the loop above on every variant.
pub fn add_correction_gradient(
    molecule: &Molecule,
    opts: crate::corrections::CorrectionOptions,
    gradient: &mut [Vec3],
) {
    if opts.is_empty() {
        return;
    }
    let (numbers, p0) = crate::corrections::geometry_f64(molecule);
    // One topology for every term below (see `correction_hessian`).
    let nb = crate::corrections::CorrectionNeighbors::for_options(&p0, &opts);
    crate::corrections::term_hessian::scattered_correction_gradient(
        &numbers, &p0, opts, &nb, gradient,
    );
    if let Some(params) = crate::corrections::dispersion_params(opts.variant) {
        crate::corrections::d3_hessian::dispersion_gradient(
            &numbers,
            &p0,
            &params,
            &nb.dispersion,
            &nb.coordination,
            gradient,
        );
    }
}

/// The pre-0.2.4 correction gradient: seed one atom, differentiate the whole energy, repeat.
///
/// Kept as the reference [`add_correction_gradient`] is checked against. It is `O(N)`
/// evaluations of an `O(N_terms)` expression where the scattered form is `O(N_terms)` total,
/// so it is far too slow to ship — but it is also the only *independent* statement of what the
/// answer should be, and a rewrite compared only against itself proves nothing.
#[cfg(test)]
pub(crate) fn add_correction_gradient_per_atom(
    molecule: &Molecule,
    opts: crate::corrections::CorrectionOptions,
    gradient: &mut [Vec3],
) {
    if opts.is_empty() {
        return;
    }
    let (numbers, p0) = crate::corrections::geometry_f64(molecule);
    let nb = crate::corrections::CorrectionNeighbors::for_options(&p0, &opts);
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
        // ∂E_corr/∂R_a (eV/Bohr), since positions are in Bohr.
        let e = crate::corrections::correction_energy_nb_g::<Dual>(&numbers, &pos, opts, &nb);
        gradient[a] += Vec3::new(e.d[0], e.d[1], e.d[2]);
    }
}

/// Resonance β for an orbital (0 = s, 1..4 = p, 4..9 = d).
#[inline]
pub(crate) fn resonance_beta(elem: &crate::params::Pm6Element, orb: u8) -> f64 {
    match orb {
        0 => elem.beta_s,
        1..=3 => elem.beta_p,
        _ => elem.beta_d,
    }
}

/// Per-pair dual-number two-electron integrals + overlap (9×9), dispatching to
/// the spd path when either atom has d orbitals. Returns the ordered atom
/// indices `(a, b)` (`te.e1b`/overlap rows belong to `a`, `e2a`/cols to `b`).
pub(crate) type PairDual = (
    usize,
    usize,
    crate::integrals::PairTwoElecG<Dual>,
    [[Dual; 9]; 9],
);
pub(crate) fn pair_dual(
    molecule: &Molecule,
    params: &Pm6Parameters,
    u: usize,
    v: usize,
) -> Result<PairDual> {
    use crate::integrals::pair_two_electron_dual;
    use crate::integrals_d::pair_two_electron_spd_dual;
    use crate::overlap::{diatom_overlap_dual, diatom_overlap_spd_dual, embed4_dual};
    let eu = params.element(molecule.atoms[u].z)?;
    let ev = params.element(molecule.atoms[v].z)?;
    if eu.has_d() || ev.has_d() || eu.n_orb == 0 || ev.n_orb == 0 {
        let d = molecule.atoms[v].position - molecule.atoms[u].position;
        let te = pair_two_electron_spd_dual(eu, ev, d);
        let s = diatom_overlap_spd_dual(eu, ev, d);
        Ok((u, v, te, s))
    } else {
        let (a, b) = if eu.has_p() || !ev.has_p() {
            (u, v)
        } else {
            (v, u)
        };
        let ea = params.element(molecule.atoms[a].z)?;
        let eb = params.element(molecule.atoms[b].z)?;
        let (pa, pb) = (molecule.atoms[a].position, molecule.atoms[b].position);
        let te = pair_two_electron_dual(ea, eb, pb - pa);
        let s = embed4_dual(diatom_overlap_dual(ea, pa, eb, pb)?);
        Ok((a, b, te, s))
    }
}

pub fn electronic_gradient_fixed_density(
    molecule: &Molecule,
    params: &Pm6Parameters,
    basis: &Basis,
    p: &Matrix,
) -> Result<Vec<Vec3>> {
    use rayon::prelude::*;
    let nat = molecule.atoms.len();

    // Each pair contributes one force vector, to `b` and to `a` with the opposite sign, so the
    // pairs are independent and each carries `O(norb⁴)` of dual-number arithmetic — the shape
    // rayon is for. The *finite-difference reference* path in this module has been parallel
    // since 0.2.0; this, the one that actually runs, was not.
    //
    // Collected in pair order and scattered serially rather than reduced in parallel: a
    // `fold`/`reduce` combines in a tree whose shape depends on how the work was scheduled, so
    // the sum would move in its last bits between runs on the same input. The buffer is
    // `O(N_pairs)` small tuples, the same order as the pair data already resident.
    let pairs: Vec<(usize, usize)> = (0..nat)
        .flat_map(|u| ((u + 1)..nat).map(move |v| (u, v)))
        .collect();
    let contributions = pairs
        .into_par_iter()
        .map(|(u, v)| -> Result<(usize, usize, [f64; 3])> {
            let (a, b, te, s) = pair_dual(molecule, params, u, v)?;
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
                            let exch = -0.5 * p[(oa + mu, ob + la)] * p[(oa + nu, ob + si)];
                            let coef = coul + exch;
                            for (ax, fx) in f.iter_mut().enumerate() {
                                *fx += coef * dw[ax];
                            }
                        }
                    }
                }
            }
            Ok((a, b, f))
        })
        .collect::<Result<Vec<_>>>()?;

    let mut gradient = vec![Vec3::zero(); nat];
    for (a, b, f) in contributions {
        let v = Vec3::new(f[0], f[1], f[2]);
        gradient[b] += v;
        gradient[a] -= v;
    }
    Ok(gradient)
}

/// Total closed-form UHF gradient (core-core + spin-resolved electronic) at the converged
/// open-shell density. `Pα = (P_tot + S)/2`, `Pβ = (P_tot − S)/2` are reconstructed from the
/// total density and the spin density `S = Pα − Pβ`. Hellmann–Feynman (orthonormal basis).
pub fn fixed_density_gradient_uhf(
    molecule: &Molecule,
    params: &Pm6Parameters,
    scf: &Pm6Result,
) -> Result<Vec<Vec3>> {
    let basis = Basis::build(molecule, params)?;
    let pt = &scf.density;
    let spin = scf.spin_density.as_ref().ok_or_else(|| {
        crate::error::Pm6Error::InvalidInput("UHF gradient requires a spin density".into())
    })?;
    let mut pa = pt.clone();
    let mut pb = pt.clone();
    {
        let n = pt.as_slice().len();
        let (pas, pbs) = (pa.as_mut_slice(), pb.as_mut_slice());
        let (pts, ss) = (pt.as_slice(), spin.as_slice());
        for i in 0..n {
            pas[i] = 0.5 * (pts[i] + ss[i]);
            pbs[i] = 0.5 * (pts[i] - ss[i]);
        }
    }
    let mut gradient = crate::repulsion::core_core_gradient(molecule, params)?;
    let elec = electronic_gradient_fixed_density_spin(molecule, params, &basis, pt, &pa, &pb)?;
    for (g, e) in gradient.iter_mut().zip(&elec) {
        *g += *e;
    }
    Ok(gradient)
}

/// Spin-resolved electronic part of the closed-form gradient at fixed densities: resonance,
/// electron–core attraction, and Coulomb use the **total** density `P_tot`; exchange uses the
/// **same-spin** densities `Pα`, `Pβ` (`−[Pα_μλ Pα_νσ + Pβ_μλ Pβ_νσ](μν|λσ)`). Reduces to the
/// RHF form when `Pα = Pβ = P_tot/2`.
pub fn electronic_gradient_fixed_density_spin(
    molecule: &Molecule,
    params: &Pm6Parameters,
    basis: &Basis,
    pt: &Matrix,
    pa: &Matrix,
    pb: &Matrix,
) -> Result<Vec<Vec3>> {
    use rayon::prelude::*;
    let nat = molecule.atoms.len();
    // Parallel over pairs, scattered in pair order — see the restricted twin above for why
    // the reduction is serial rather than a rayon `reduce`.
    let pairs: Vec<(usize, usize)> = (0..nat)
        .flat_map(|u| ((u + 1)..nat).map(move |v| (u, v)))
        .collect();
    let contributions = pairs
        .into_par_iter()
        .map(|(u, v)| -> Result<(usize, usize, [f64; 3])> {
            let (a, b, te, s) = pair_dual(molecule, params, u, v)?;
            let ea = params.element(molecule.atoms[a].z)?;
            let eb = params.element(molecule.atoms[b].z)?;
            let (oa, ob) = (basis.atom_offset[a], basis.atom_offset[b]);
            let (na, nb) = (basis.atom_norb[a], basis.atom_norb[b]);

            let mut f = [0.0_f64; 3];
            // Resonance β·S (total density).
            for i in 0..na {
                let bi = resonance_beta(ea, basis.aos[oa + i].orb);
                for j in 0..nb {
                    let bj = resonance_beta(eb, basis.aos[ob + j].orb);
                    let coef = pt[(oa + i, ob + j)] * (bi + bj);
                    for (ax, fx) in f.iter_mut().enumerate() {
                        *fx += coef * s[i][j].d[ax];
                    }
                }
            }
            // Electron–core attraction (total density).
            for i in 0..na {
                for j in 0..na {
                    let coef = pt[(oa + i, oa + j)];
                    for (ax, fx) in f.iter_mut().enumerate() {
                        *fx += coef * te.e1b(i, j).d[ax];
                    }
                }
            }
            for k in 0..nb {
                for l in 0..nb {
                    let coef = pt[(ob + k, ob + l)];
                    for (ax, fx) in f.iter_mut().enumerate() {
                        *fx += coef * te.e2a(k, l).d[ax];
                    }
                }
            }
            // Two-electron: Coulomb from P_tot, exchange from same-spin Pα/Pβ.
            for mu in 0..na {
                for nu in 0..na {
                    for la in 0..nb {
                        for si in 0..nb {
                            let dw = te.two_e(mu, nu, la, si).d;
                            let coul = pt[(oa + mu, oa + nu)] * pt[(ob + la, ob + si)];
                            let exch = -(pa[(oa + mu, ob + la)] * pa[(oa + nu, ob + si)]
                                + pb[(oa + mu, ob + la)] * pb[(oa + nu, ob + si)]);
                            let coef = coul + exch;
                            for (ax, fx) in f.iter_mut().enumerate() {
                                *fx += coef * dw[ax];
                            }
                        }
                    }
                }
            }
            Ok((a, b, f))
        })
        .collect::<Result<Vec<_>>>()?;

    let mut gradient = vec![Vec3::zero(); nat];
    for (a, b, f) in contributions {
        let v = Vec3::new(f[0], f[1], f[2]);
        gradient[b] += v;
        gradient[a] -= v;
    }
    Ok(gradient)
}

#[inline]
fn displace(p: &mut Vec3, k: usize, d: f64) {
    match k {
        0 => p.x += d,
        1 => p.y += d,
        _ => p.z += d,
    }
}

#[inline]
fn set_component(v: &mut Vec3, k: usize, val: f64) {
    match k {
        0 => v.x = val,
        1 => v.y = val,
        _ => v.z = val,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The scattered correction gradient reproduces the per-atom one, on every variant.
    ///
    /// The reference is [`add_correction_gradient_per_atom`] — the pre-0.2.4 body, kept
    /// unchanged. It differentiates the *whole* correction energy once per atom, so it shares
    /// no assembly at all with the scattered form: the few-body terms now come from
    /// `scattered_correction_gradient` and the dispersion from a hand-derived chain rule
    /// through the coordination numbers. Agreement is therefore a statement about both, and
    /// in particular about the sign of the coordination term, which is the piece a closed-form
    /// dispersion derivative is most likely to get wrong while still looking plausible.
    ///
    /// The geometry is deliberately a compact cluster with hydrogen bonds, halogens and a
    /// close H–H contact, so that every branch — H4, H–H repulsion, halogen, hbsimple and
    /// dispersion — is actually exercised rather than skipped.
    #[test]
    fn the_scattered_correction_gradient_matches_the_per_atom_one() {
        use crate::corrections::Variant;
        let mol = Molecule::from_xyz_str(
            "9\ncluster\n\
             O  0.000  0.000  0.000\nH  0.958  0.000  0.000\nH -0.240  0.928  0.000\n\
             O  2.750  0.300 -0.200\nH  3.200 -0.400  0.300\nH  2.100  0.700  0.500\n\
             C -1.900 -1.400  0.400\nH -1.500 -2.300  0.900\nCl -3.400 -0.900 -0.500\n",
            0.0,
        )
        .unwrap();

        for variant in [Variant::Pm6D3, Variant::Pm6D3H4, Variant::Pm6D3H4X] {
            let opts = crate::corrections::CorrectionOptions::from(variant);
            let n = mol.atoms.len();
            let mut fast = vec![Vec3::zero(); n];
            let mut slow = vec![Vec3::zero(); n];
            add_correction_gradient(&mol, opts, &mut fast);
            add_correction_gradient_per_atom(&mol, opts, &mut slow);

            let scale = slow
                .iter()
                .fold(0.0_f64, |m, g| m.max(g.norm()))
                .max(1.0e-12);
            let worst = fast
                .iter()
                .zip(&slow)
                .fold(0.0_f64, |m, (a, b)| m.max((*a - *b).norm()));
            eprintln!(
                "  {variant:?}: |Δ∇| = {worst:.3e} eV/Bohr, |∇| = {scale:.3e}, \
                 relative {:.2e}",
                worst / scale
            );
            assert!(
                worst / scale < 1.0e-10,
                "{variant:?}: the scattered gradient differs from the per-atom one by \
                 {worst:.3e} eV/Bohr ({:.2e} relative)",
                worst / scale
            );
            // A gradient of zero would make the comparison vacuous.
            assert!(
                scale > 1.0e-5,
                "{variant:?}: the correction gradient is ~zero"
            );
        }
    }

    /// The same comparison **under periodic boundary conditions**.
    ///
    /// The test above runs on a molecule, and that turned out to be a hole: a periodic cell
    /// brings self-image pairs and lattice shifts that a molecule has none of, and the
    /// scattered gradient reached production without either being exercised.
    #[test]
    fn the_scattered_correction_gradient_matches_the_per_atom_one_under_pbc() {
        use crate::corrections::Variant;
        use crate::pbc::Cell;

        let ang = 1.0 / crate::constants::PM6_A0;
        // Cells that actually differ in kind: a light covalent one, a heavy metal (which is
        // where the NaN turned up), and an ionic pair.
        let cases: Vec<(&str, Vec<u8>, f64)> = vec![
            ("C", vec![6, 6], 3.567),
            ("Ti", vec![22, 22], 4.6),
            ("NaCl", vec![11, 17], 5.64),
        ];
        for (label, numbers, a) in cases {
            let h = 0.5 * a * ang;
            let cell = Cell::new(
                Vec3::new(0.0, h, h),
                Vec3::new(h, 0.0, h),
                Vec3::new(h, h, 0.0),
            );
            let mut atoms = Vec::new();
            for (k, z) in numbers.iter().enumerate() {
                let f = if k == 0 { 0.0 } else { 0.25 };
                atoms.push(crate::system::Atom {
                    z: *z,
                    position: Vec3::new(f * a * ang, f * a * ang, f * a * ang),
                });
            }
            let mol = Molecule {
                atoms,
                charge: 0.0,
                multiplicity: 1,
            };

            for variant in [Variant::Pm6D3, Variant::Pm6D3H4, Variant::Pm6D3H4X] {
                let mut opts = crate::corrections::CorrectionOptions::from(variant);
                opts.cell = Some(cell);
                let n = mol.atoms.len();
                let mut fast = vec![Vec3::zero(); n];
                let mut slow = vec![Vec3::zero(); n];
                add_correction_gradient(&mol, opts, &mut fast);
                add_correction_gradient_per_atom(&mol, opts, &mut slow);

                let finite =
                    |g: &[Vec3]| g.iter().all(|v| v.to_array().iter().all(|c| c.is_finite()));
                assert!(
                    finite(&slow),
                    "{label} {variant:?}: the per-atom reference is not finite, so the \
                     comparison below would prove nothing"
                );
                assert!(
                    finite(&fast),
                    "{label} {variant:?}: the scattered periodic correction gradient is not \
                     finite: {fast:?}"
                );
                // An absolute floor on the scale: a cell whose correction gradient vanishes by
                // symmetry — diamond's does — has no magnitude to be relative to, and a purely
                // relative bound there compares one rounding error against another.
                let scale = slow
                    .iter()
                    .fold(0.0_f64, |m, g| m.max(g.norm()))
                    .max(1.0e-6);
                let worst = fast
                    .iter()
                    .zip(&slow)
                    .fold(0.0_f64, |m, (x, y)| m.max((*x - *y).norm()));
                eprintln!(
                    "  {label} {variant:?}: |Δ∇| = {worst:.3e}, |∇| = {scale:.3e}, \
                     rel {:.2e}",
                    worst / scale
                );
                assert!(
                    worst / scale < 1.0e-9,
                    "{label} {variant:?}: the scattered periodic gradient differs from the \
                     per-atom one by {worst:.3e} eV/Bohr ({:.2e} relative)",
                    worst / scale
                );
            }
        }
    }

    #[test]
    fn analytic_matches_full_scf_gradient() {
        // Hellmann–Feynman (fixed-density) gradient must match the full-SCF finite
        // difference on a molecule displaced away from equilibrium (nonzero forces).
        let mol = Molecule::from_xyz_str(
            "3\nwater\nO 0.0 0.0 0.0\nH 1.02 0.0 0.0\nH -0.28 0.96 0.0\n",
            0.0,
        )
        .unwrap();
        let params = Pm6Parameters::standard().unwrap();
        let opts = Pm6Options::default();
        let a = analytic_gradient(&mol, &params, &opts, 1.0e-4).unwrap();
        let n = numerical_gradient(&mol, &params, &opts, 1.0e-4).unwrap();
        let mut max_delta = 0.0_f64;
        for (ga, gn) in a.gradient.iter().zip(&n.gradient) {
            for k in 0..3 {
                max_delta = max_delta.max((ga.get(k) - gn.get(k)).abs());
            }
        }
        eprintln!("analytic-vs-numerical gradient max delta = {max_delta:.3e} eV/Bohr");
        assert!(max_delta < 1.0e-4, "gradient mismatch {max_delta:.3e}");
        // Forces must be nonzero for this distorted geometry.
        assert!(a.max_gradient > 1.0e-2);
    }

    #[test]
    fn water_gradient_matches_mopac_reference() {
        // MOPAC v23.2.5: `PM6 PRECISE 1SCF GRADIENTS` at this exact XYZ
        // geometry. MOPAC reports kcal mol^-1 Angstrom^-1; the kernel uses
        // eV Bohr^-1. Keeping the oracle values in the test makes the M3
        // gradient criterion reproducible without requiring MOPAC at test time.
        let mol = Molecule::from_xyz_str(
            "3\nwater\nO 0.0 0.0 0.0\nH 1.05 0.0 0.0\nH -0.30 1.02 0.0\n",
            0.0,
        )
        .unwrap();
        let oracle_kcal_per_ang = [
            [-25.580_768_547_125_5, -42.353_848_662_935_9, 0.0],
            [49.659_909_537_525_9, -8.781_142_283_272_6, 0.0],
            [-24.079_140_962_098_1, 51.134_990_976_064_6, 0.0],
        ];
        let scale = crate::constants::KCAL_TO_EV * crate::constants::BOHR_TO_ANGSTROM;
        let params = Pm6Parameters::standard().unwrap();
        let got = closed_form_gradient(&mol, &params, &Pm6Options::default()).unwrap();
        let mut max_delta = 0.0_f64;
        for (g, reference) in got.gradient.iter().zip(oracle_kcal_per_ang) {
            for (axis, value) in reference.into_iter().enumerate() {
                max_delta = max_delta.max((g.get(axis) - value * scale).abs());
            }
        }
        // 0.02 kcal mol^-1 Angstrom^-1 is the M3 target from the plan.
        let target = 0.02 * scale;
        assert!(
            max_delta < target,
            "MOPAC gradient mismatch {max_delta:.3e}"
        );
    }

    #[test]
    fn closed_form_matches_numerical_gradient() {
        // The fully closed-form (dual-number) gradient must match the full-SCF finite
        // difference on a molecule with s and p atoms displaced from equilibrium.
        let mol = Molecule::from_xyz_str(
            "4\nformaldehyde\nC 0.0 0.0 0.0\nO 0.03 0.0 1.25\nH 0.95 0.02 -0.55\nH -0.94 -0.03 -0.52\n",
            0.0,
        )
        .unwrap();
        let params = Pm6Parameters::standard().unwrap();
        let opts = Pm6Options::default();
        let cf = closed_form_gradient(&mol, &params, &opts).unwrap();
        let n = numerical_gradient(&mol, &params, &opts, 1.0e-4).unwrap();
        let mut max_delta = 0.0_f64;
        for (gc, gn) in cf.gradient.iter().zip(&n.gradient) {
            for k in 0..3 {
                max_delta = max_delta.max((gc.get(k) - gn.get(k)).abs());
            }
        }
        eprintln!("closed-form-vs-numerical gradient max delta = {max_delta:.3e} eV/Bohr");
        assert!(
            max_delta < 5.0e-5,
            "closed-form gradient mismatch {max_delta:.3e}"
        );
    }

    #[test]
    fn d_orbital_gradient_via_numerical_fallback() {
        // Br has a PM6 valence d shell. Until the analytic d-block gradient
        // lands, closed_form_gradient falls back to the full-SCF central
        // difference, which must agree with a direct numerical gradient.
        let mol = Molecule::from_xyz_str(
            "5\nCH3Br\nC 0.0 0.0 0.0\nBr 0.0 0.0 -2.10\nH 1.03 0.0 0.40\nH -0.515 0.892 0.40\nH -0.515 -0.892 0.40\n",
            0.0,
        )
        .unwrap();
        let params = Pm6Parameters::standard().unwrap();
        let opts = Pm6Options::default();
        let cf = closed_form_gradient(&mol, &params, &opts).unwrap();
        let num = numerical_gradient(&mol, &params, &opts, 5.0e-4).unwrap();
        let mut max_delta = 0.0f64;
        for (a, b) in cf.gradient.iter().zip(&num.gradient) {
            for k in 0..3 {
                max_delta = max_delta.max((a.get(k) - b.get(k)).abs());
            }
        }
        assert!(
            max_delta < 1e-6,
            "d gradient fallback mismatch {max_delta:.3e}"
        );
    }

    #[test]
    fn closed_form_gradient_uhf_radical() {
        // Methyl radical (doublet, UHF), distorted from planar: the spin-resolved closed-form
        // gradient must match the full-SCF finite difference (no fixed-density FD fallback).
        let mol = Molecule::from_xyz_str(
            "4\nmethyl\nC 0.0 0.0 0.05\nH 1.12 0.0 0.0\nH -0.55 0.95 0.0\nH -0.55 -0.95 0.0\n",
            0.0,
        )
        .unwrap();
        let params = Pm6Parameters::standard().unwrap();
        let opts = Pm6Options {
            multiplicity: 2,
            ..Pm6Options::default()
        };
        let cf = closed_form_gradient(&mol, &params, &opts).unwrap();
        let n = numerical_gradient(&mol, &params, &opts, 1.0e-4).unwrap();
        assert!(cf.scf.unrestricted);
        let mut max_delta = 0.0_f64;
        for (gc, gn) in cf.gradient.iter().zip(&n.gradient) {
            for k in 0..3 {
                max_delta = max_delta.max((gc.get(k) - gn.get(k)).abs());
            }
        }
        eprintln!("UHF closed-form-vs-numerical gradient max delta = {max_delta:.3e}");
        assert!(max_delta < 5.0e-5, "UHF gradient mismatch {max_delta:.3e}");
        assert!(cf.max_gradient > 1.0e-2);
    }

    /// The cross-check has to hold every term that the energy has, or refuse.
    #[test]
    fn the_fixed_density_gradient_is_that_of_the_energy() {
        let params = Pm6Parameters::standard().unwrap();
        let acetylene = "4\n\nC 0 0 0\nC 1.27 0 0\nH -1.06 0 0\nH 2.33 0 0\n";
        let dimer =
            "6\n\nO 0 0 0\nH .96 0 0\nH -.24 .93 0\nO 2.8 .1 0\nH 3.2 .9 .1\nH 3.2 -.4 .7\n";
        for (xyz, variant) in [
            (acetylene, crate::Variant::Pm6),
            (dimer, crate::Variant::Pm6D3H4),
        ] {
            let mol = Molecule::from_xyz_str(xyz, 0.0).unwrap();
            let opts = Pm6Options {
                variant,
                ..Pm6Options::default()
            };
            let fixed = analytic_gradient(&mol, &params, &opts, 5.0e-4).unwrap();
            let closed = closed_form_gradient(&mol, &params, &opts).unwrap();
            for (a, b) in fixed.gradient.iter().zip(&closed.gradient) {
                assert!((*a - *b).norm() < 2.0e-5, "{a:?} {b:?}");
            }
            assert!(analytic_gradient(&mol, &params, &opts, 0.0).is_err());
        }
        let methyl = "4\n\nC 0 0 0\nH 1.08 0 0\nH -.54 .935 0\nH -.54 -.935 0\n";
        let mol = Molecule::from_xyz_str(methyl, 0.0)
            .unwrap()
            .with_multiplicity(2);
        let opts = Pm6Options {
            multiplicity: 2,
            ..Pm6Options::default()
        };
        assert!(analytic_gradient(&mol, &params, &opts, 5.0e-4).is_err());
    }
}
