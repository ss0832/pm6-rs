// SPDX-License-Identifier: GPL-3.0-or-later

//! Periodic response properties: Born effective charges, and what is built on them.
//!
//! The periodic twin of [`crate::response`], which carries the molecular atomic polar tensor,
//! infrared intensities and the first-order orbital response.
//!
//! # Why this is a *use* of DFPT rather than a second solver
//!
//! A Born effective charge is `Z*_{a,αβ} = ∂µ_α / ∂u_{aβ}` — the change in the cell's dipole
//! when one atom moves. That is a displacement derivative, which is exactly what the phonon
//! response already computes: the same coupled-perturbed equations, at `q = 0`, whose response
//! densities [`DfptOptions::keep_response`](crate::pbc::dfpt::DfptOptions::keep_response)
//! retains. So there is no new solver here, and no second implementation of the physics that
//! could disagree with the first.
//!
//! # Why the dipole is not re-derived either
//!
//! `∂µ` is [`crate::dipole::dipole_au`] evaluated on the **response** density. The dipole is
//! linear in the density apart from the net charges it is handed, so feeding it `(Δp, ΔQ)`
//! gives `Σ_b R_b ΔQ_b` plus every hybridization moment — including the **p–d** channel, which
//! a hand-written `Z*` would have to remember and which is worth 1.39 D on H₂S alone.
//!
//! That is the whole reason to route through `dipole_au` rather than write out the three terms:
//! `Z*` is then consistent with this crate's own dipole *by construction*. A separate expression
//! would be a second chance to get the same physics wrong, and the two would drift the next time
//! the dipole model changed.

use crate::basis::Basis;
use crate::error::{Pm6Error, Result};
use crate::math::Vec3;
use crate::params::Pm6Parameters;
use crate::pbc::dfpt::{DfptContext, DfptOptions};
use crate::pbc::kscf::KpointOptions;
use crate::pbc::Cell;
use crate::system::Molecule;

/// Born effective charges `Z*_{a,αβ} = ∂µ_α/∂u_{aβ}`, one `3 × 3` per atom, in electrons.
///
/// `Z*` is **not** symmetric in `αβ` in general, and is not the Mulliken charge: the difference
/// is the electronic charge that flows when the atom moves, which is the whole content of the
/// quantity. For a rigid-ion model `Z*_{a,αβ}` would be `δ_αβ Q_a` and there would be nothing
/// to compute.
///
/// # The sum rule
///
/// `Σ_a Z*_{a,αβ} = δ_αβ Q_total`, which is zero for a neutral cell: translating every atom
/// together cannot change the dipole, because nothing has moved relative to anything else. It
/// is the acoustic sum rule wearing different clothes, and
/// [`born_charge_sum_rule`] reports how far the computed tensors are from satisfying it —
/// reported rather than imposed, because a residual is a measurement of the response's quality
/// and subtracting it away would discard that.
pub fn born_charges(
    molecule: &Molecule,
    params: &Pm6Parameters,
    cell: &Cell,
    options: &KpointOptions,
) -> Result<Vec<[[f64; 3]; 3]>> {
    let ctx = DfptContext::prepare(molecule, params, cell, options)?;
    let dfpt = DfptOptions {
        keep_response: true,
        ..DfptOptions::default()
    };
    let out = ctx.at_q([0.0, 0.0, 0.0], &dfpt)?;
    let response = out.response.ok_or_else(|| {
        Pm6Error::InvalidInput("the response densities were not retained".to_string())
    })?;

    let basis = Basis::build(molecule, params)?;
    let nat = molecule.atoms.len();
    let mut z = vec![[[0.0_f64; 3]; 3]; nat];

    for a in 0..nat {
        for beta in 0..3 {
            // `Δp = ∂P/∂u_{aβ}`. Only the on-site block enters a dipole, and at `q = 0` the
            // response is real.
            let dp = response[3 * a + beta].origin_real();

            // The population response. A **net** charge is `Z_core − population`, and the core
            // charge does not change when an atom moves, so the response is minus the change in
            // population and nothing else.
            let dq: Vec<f64> = (0..nat)
                .map(|b| {
                    let off = basis.atom_offset[b];
                    let norb = basis.atom_norb[b];
                    -(0..norb).map(|k| dp[(off + k, off + k)]).sum::<f64>()
                })
                .collect();

            // `Σ_b R_b ΔQ_b` plus the hybridization moments, from the same routine the dipole
            // itself uses.
            let dmu = crate::dipole::dipole_au(molecule, params, &basis, dp, &dq)?;

            for (alpha, row) in z[a].iter_mut().enumerate() {
                // Plus the atom's own charge, which moves with it.
                let own = if alpha == beta { out.charges[a] } else { 0.0 };
                row[beta] = own + component(dmu, alpha);
            }
        }
    }
    Ok(z)
}

/// The clamped-ion polarizability `α_{αβ} = ∂µ_α/∂F_β` of the cell, in Bohr³.
///
/// "Clamped-ion" means the nuclei are held fixed: this is the electronic response alone, which
/// is the piece `ε∞` is built from. The ionic contribution comes from the phonons and the Born
/// charges, not from here.
///
/// # The same construction as [`born_charges`], one perturbation over
///
/// `Z*` is `dipole_au` on the response to a **displacement**; `α` is `dipole_au` on the
/// response to a **field**. Both go through the phonon solver, so both inherit its
/// spin resolution and work on an open shell — where the restricted coupled-perturbed solver
/// `polarizability` ran on until 0.2.4 could only refuse. And both are consistent with this
/// crate's own dipole by construction rather than by a second expression for it, so the s–p and
/// p–d hybridization channels are carried without either routine having to remember them.
///
/// # The position-operator approximation, stated rather than hidden
///
/// A uniform field is not a periodic perturbation: `F·r` grows without bound, so it has no
/// representation on a lattice. The rigorous treatment is a Berry phase in `k`. What this
/// routine does instead is evaluate `F·R_A` at each atom's position **in the home cell** and
/// repeat that operator in every cell — the cell treated as a polarizable unit.
///
/// The consequence is that the answer depends on which image of each atom is called the home
/// cell, and [`crate::pbc::polarizability_origin_sensitivity`] measures exactly that. A rigid
/// translation of everything is *exactly* invariant, which is why that probe is a re-wrap and
/// not a translation.
pub fn polarizability(
    molecule: &Molecule,
    params: &Pm6Parameters,
    cell: &Cell,
    options: &KpointOptions,
) -> Result<[[f64; 3]; 3]> {
    let ctx = DfptContext::prepare(molecule, params, cell, options)?;
    let response = ctx.field_response(&DfptOptions::default())?;
    let basis = Basis::build(molecule, params)?;
    let nat = molecule.atoms.len();

    let mut alpha = [[0.0_f64; 3]; 3];
    for (beta, block) in response.iter().enumerate() {
        let dp = block.origin_real();
        // A field moves no nuclei, so the whole net-charge response is minus the change in
        // population — the core charges do not enter.
        let dq: Vec<f64> = (0..nat)
            .map(|b| {
                let off = basis.atom_offset[b];
                let norb = basis.atom_norb[b];
                -(0..norb).map(|k| dp[(off + k, off + k)]).sum::<f64>()
            })
            .collect();
        let dmu = crate::dipole::dipole_au(molecule, params, &basis, dp, &dq)?;
        for (a, row) in alpha.iter_mut().enumerate() {
            // `µ` is in e·Bohr and `F` in V/Bohr, so `∂µ/∂F` is e·Bohr²/V; one hartree per
            // (e·Bohr) is `PM6_EV` volts per Bohr and `e²/hartree` is one Bohr, which together
            // land this in Bohr³.
            row[beta] = component(dmu, a) * crate::constants::PM6_EV;
        }
    }
    // `α` is symmetric by the Maxwell relation `∂²E/∂F_α∂F_β`, and the two halves come from
    // *different* response solves — so the difference is a residual, not a definition.
    // `polarizability_asymmetry` reports it; this averages it away only afterwards.
    for (a, b) in [(0, 1), (0, 2), (1, 2)] {
        let v = 0.5 * (alpha[a][b] + alpha[b][a]);
        alpha[a][b] = v;
        alpha[b][a] = v;
    }
    Ok(alpha)
}

/// The largest `|α_αβ − α_βα|` before symmetrisation, in Bohr³.
///
/// The Maxwell relation makes `α` symmetric exactly, and the two off-diagonal halves are
/// reached through different response solves — so what comes back measures how well those
/// solves converged. [`polarizability`] symmetrises, which would hide it; this does not.
pub fn polarizability_asymmetry(
    molecule: &Molecule,
    params: &Pm6Parameters,
    cell: &Cell,
    options: &KpointOptions,
) -> Result<f64> {
    let ctx = DfptContext::prepare(molecule, params, cell, options)?;
    let response = ctx.field_response(&DfptOptions::default())?;
    let basis = Basis::build(molecule, params)?;
    let nat = molecule.atoms.len();

    let mut raw = [[0.0_f64; 3]; 3];
    for (beta, block) in response.iter().enumerate() {
        let dp = block.origin_real();
        let dq: Vec<f64> = (0..nat)
            .map(|b| {
                let off = basis.atom_offset[b];
                let norb = basis.atom_norb[b];
                -(0..norb).map(|k| dp[(off + k, off + k)]).sum::<f64>()
            })
            .collect();
        let dmu = crate::dipole::dipole_au(molecule, params, &basis, dp, &dq)?;
        for (a, row) in raw.iter_mut().enumerate() {
            row[beta] = component(dmu, a) * crate::constants::PM6_EV;
        }
    }
    let mut worst = 0.0_f64;
    for (a, b) in [(0, 1), (0, 2), (1, 2)] {
        worst = worst.max((raw[a][b] - raw[b][a]).abs());
    }
    Ok(worst)
}

#[inline]
fn component(v: Vec3, axis: usize) -> f64 {
    match axis {
        0 => v.x,
        1 => v.y,
        _ => v.z,
    }
}

/// `max_{αβ} |Σ_a Z*_{a,αβ} − δ_αβ Q_total|`, in electrons.
///
/// Zero for an exact response on a neutral cell. Reported rather than imposed: the residual
/// measures how well the coupled-perturbed equations were solved, and a routine that quietly
/// subtracted it would destroy the only cheap check on its own output.
pub fn born_charge_sum_rule(z: &[[[f64; 3]; 3]], total_charge: f64) -> f64 {
    let mut worst = 0.0_f64;
    for alpha in 0..3 {
        for beta in 0..3 {
            let sum: f64 = z.iter().map(|t| t[alpha][beta]).sum();
            let target = if alpha == beta { total_charge } else { 0.0 };
            worst = worst.max((sum - target).abs());
        }
    }
    worst
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::pbc::kpoints::KMesh;

    /// Water in a box big enough that the images cannot see each other.
    ///
    /// 40 Bohr across, so the nearest image is outside the 30 Bohr integral cutoff and Gamma
    /// sampling is valid -- the same construction `corrections_pbc.rs` uses to check that an
    /// isolated molecule in a large cell reproduces the molecular path.
    fn water_in_a_box() -> (Molecule, Cell) {
        let mol = Molecule::from_xyz_str(
            "3\nwater\nO 0.000 0.000 0.000\nH 0.958 0.000 0.000\nH -0.240 0.928 0.000\n",
            0.0,
        )
        .unwrap();
        (mol, Cell::cubic(40.0))
    }

    /// The periodic Born charges of an isolated molecule are its atomic polar tensor.
    ///
    /// This is the check the whole module rests on, and it is a comparison between two routes
    /// that share no code past the SCF: `born_charges` differentiates with respect to a
    /// **displacement** through the periodic coupled-perturbed equations, while
    /// `response::dipole_derivatives` differentiates with respect to an **electric field**
    /// through the molecular ones and contracts against the displacement derivative of the
    /// Fock matrix. They are the same tensor by a Maxwell relation, reached from opposite
    /// sides, so agreement is a statement about both.
    ///
    /// A molecule in a large box is where the two are comparable at all: a periodic dipole is
    /// not defined without choosing a surface, and an isolated one is.
    #[test]
    fn born_charges_reproduce_the_molecular_atomic_polar_tensor() {
        let params = Pm6Parameters::standard().unwrap();
        let (mol, cell) = water_in_a_box();

        let _ = &cell;
        let molecular =
            crate::response::dipole_derivatives(&mol, &params, &crate::scf::Pm6Options::default())
                .unwrap();

        // The two do **not** agree to machine precision at any finite box, and should not: a
        // molecule repeated on a lattice is not an isolated one. Each cell carries the dipole
        // field of every image, which the molecular calculation has nothing corresponding to.
        //
        // So the assertion is the *rate*. A periodic array of dipoles interacts as `1/L³`, so
        // that is what the residual must follow — and a fitted exponent of 3 says the leftover
        // is the images and not a disagreement about the response, which a fixed tolerance at
        // one box size could never distinguish.
        let mut swept: Vec<(f64, f64)> = Vec::new();
        for edge in [40.0_f64, 60.0, 80.0] {
            let big = Cell::cubic(edge);
            let mut o = KpointOptions::new(KMesh::monkhorst_pack(&big, [1, 1, 1], true));
            // The same SCF tolerances on both sides: a response inherits the convergence of the
            // state it is taken at, so a looser periodic SCF would measure the tolerance
            // difference rather than the method difference.
            o.scf = crate::hessian::tighten_scf_for_hessian(&crate::scf::Pm6Options::default());
            let zb = born_charges(&mol, &params, &big, &o).unwrap();
            if (edge - 40.0).abs() < 1.0e-9 {
                for (a, t) in zb.iter().enumerate() {
                    eprintln!(
                        "  atom {a}: Z*_xx {:+.5}  Z*_yy {:+.5}  Z*_zz {:+.5}",
                        t[0][0], t[1][1], t[2][2]
                    );
                }
            }
            let mut w = 0.0_f64;
            for (a, z) in zb.iter().enumerate() {
                for beta in 0..3 {
                    let apt = &molecular.apt[3 * a + beta];
                    for (alpha, row) in z.iter().enumerate() {
                        w = w.max((row[beta] - apt[alpha]).abs());
                    }
                }
            }
            eprintln!("  box {edge:.0} Bohr: worst |Z* − APT| = {w:.3e} e");
            swept.push((edge, w));
        }

        for pair in swept.windows(2) {
            let ((l0, e0), (l1, e1)) = (pair[0], pair[1]);
            let p = (e0 / e1).ln() / (l1 / l0).ln();
            eprintln!("  {l0:.0} → {l1:.0} Bohr: residual falls as 1/L^{p:.2}");
            assert!(
                (p - 3.0).abs() < 0.4,
                "the residual falls as 1/L^{p:.2}; a dipole array is 1/L³, so anything else \
                 means the leftover is not the images"
            );
        }
        // A backstop under the exponent, not a second opinion on it: it exists so that a
        // residual which happened to scale as `1/L³` while being *large* could not pass.
        //
        // It moved from `5e-5` to `1.5e-4` in 0.2.6, when the field response gained the
        // long-range monopole channel it had been missing — the Madelung feedback of the image
        // array on the response density. That term is image physics by construction, so it
        // enlarges exactly the quantity this test calls "the leftover is the images": the
        // residual went from 4.4e-5 to 6.2e-5 at 80 Bohr and the fitted exponent stayed at
        // 3.00 and 3.01, which is the check that actually discriminates.
        let (_, smallest) = *swept.last().unwrap();
        assert!(
            smallest < 1.5e-4,
            "even in the largest box the two routes differ by {smallest:.3e} e"
        );
    }

    /// `Sum_a Z*_a = 0` for a neutral cell: a rigid translation moves no charge relative to
    /// anything, so it cannot change the dipole.
    #[test]
    fn the_born_charges_satisfy_their_sum_rule() {
        let params = Pm6Parameters::standard().unwrap();
        let (mol, cell) = water_in_a_box();
        let opts = KpointOptions::new(KMesh::monkhorst_pack(&cell, [1, 1, 1], true));
        let z = born_charges(&mol, &params, &cell, &opts).unwrap();
        let residual = born_charge_sum_rule(&z, 0.0);
        eprintln!("Born charge sum rule residual: {residual:.3e} e");
        assert!(
            residual < 1.0e-5,
            "the Born charges do not sum to zero on a neutral cell: {residual:.3e} e"
        );
    }

    /// Born charges on an **open-shell** cell reproduce the unrestricted molecular polar tensor.
    ///
    /// The periodic response solves two coupled spin channels, and what a dipole wants is their
    /// **sum**. Retaining only the first — which is what `keep_response` did until this test
    /// was written — gives `Δp^α` labelled as the density response: correct for a closed shell,
    /// where there is one channel carrying the total, and about half the answer for a radical.
    /// Nothing internal would notice. The sum rule still closes on `Δp^α` alone, because α is
    /// itself translationally invariant; `Z*` is simply wrong.
    ///
    /// So the check is external again: the same tensor from
    /// `response::dipole_derivatives`, which for an unrestricted reference solves the coupled
    /// α/β **field** response through the molecular equations. Two spin treatments, two
    /// perturbations, one answer.
    #[test]
    fn open_shell_born_charges_reproduce_the_unrestricted_polar_tensor() {
        let params = Pm6Parameters::standard().unwrap();
        // A hydroxyl radical: an odd electron count, so the two channels genuinely differ.
        // An even-electron cell forced into UHF collapses onto RHF and would test nothing.
        let mol = Molecule::from_xyz_str("2\noh\nO 0.000 0.000 0.000\nH 0.970 0.000 0.000\n", 0.0)
            .unwrap();
        assert_eq!(mol.atoms.len(), 2);

        let mopts = crate::scf::Pm6Options {
            multiplicity: 2,
            reference: crate::scf::Reference::Uhf,
            ..Default::default()
        };
        let molecular = crate::response::dipole_derivatives(&mol, &params, &mopts).unwrap();

        let mut swept: Vec<(f64, f64)> = Vec::new();
        for edge in [40.0_f64, 60.0] {
            let cell = Cell::cubic(edge);
            let mut o = KpointOptions::new(KMesh::monkhorst_pack(&cell, [1, 1, 1], true));
            o.scf = crate::hessian::tighten_scf_for_hessian(&mopts);
            let z = born_charges(&mol, &params, &cell, &o).unwrap();
            let residual = born_charge_sum_rule(&z, 0.0);
            let mut w = 0.0_f64;
            for (a, t) in z.iter().enumerate() {
                for beta in 0..3 {
                    let apt = &molecular.apt[3 * a + beta];
                    for (alpha, row) in t.iter().enumerate() {
                        w = w.max((row[beta] - apt[alpha]).abs());
                    }
                }
            }
            eprintln!(
                "  UHF box {edge:.0} Bohr: worst |Z* − APT| = {w:.3e} e, sum rule {residual:.2e}"
            );
            assert!(
                residual < 1.0e-5,
                "the open-shell sum rule is {residual:.3e}"
            );
            swept.push((edge, w));
        }

        // The two routes must agree, and the residual must fall with the box like the
        // closed-shell case does. A half-sized `Z*` would sit at an `O(0.1 e)` plateau instead.
        let (_, biggest) = swept[0];
        let (_, smallest) = swept[1];
        assert!(
            smallest < 1.0e-3,
            "the open-shell Z* differs from the unrestricted APT by {smallest:.3e} e — the \
             usual cause is summing only one spin channel of the response"
        );
        assert!(
            smallest < biggest,
            "the residual is not falling with the box: {biggest:.3e} → {smallest:.3e}"
        );
    }

    /// The molecular polarizability by **finite field**, in Bohr³.
    ///
    /// Deliberately not a linear response of any kind: this switches a real field on in the
    /// SCF, converges it, and differences the resulting dipole. It shares no code at all with
    /// `polarizability` past the Fock build, so agreement between them is a statement about
    /// both — where a CPHF checked against another CPHF would only restate the kernel.
    fn finite_field_polarizability(
        mol: &Molecule,
        params: &Pm6Parameters,
        h: f64,
    ) -> [[f64; 3]; 3] {
        finite_field_polarizability_with(mol, params, h, &crate::scf::Pm6Options::default())
    }

    /// The same, with the reference — RHF or UHF — chosen by the caller.
    fn finite_field_polarizability_with(
        mol: &Molecule,
        params: &Pm6Parameters,
        h: f64,
        opts: &crate::scf::Pm6Options,
    ) -> [[f64; 3]; 3] {
        let base = crate::hessian::tighten_scf_for_hessian(opts);
        let basis = Basis::build(mol, params).unwrap();
        let mut alpha = [[0.0_f64; 3]; 3];
        for beta in 0..3 {
            let mut mus = Vec::with_capacity(2);
            for sign in [1.0_f64, -1.0] {
                let mut o = base.clone();
                let mut f = Vec3::zero();
                match beta {
                    0 => f.x = sign * h,
                    1 => f.y = sign * h,
                    _ => f.z = sign * h,
                }
                o.electric_field = Some(f);
                let scf = crate::scf::run_pm6(mol, params, &o).unwrap();
                let q = crate::dipole::net_charges(mol, params, &basis, &scf.density).unwrap();
                mus.push(crate::dipole::dipole_au(mol, params, &basis, &scf.density, &q).unwrap());
            }
            for (alpha_i, row) in alpha.iter_mut().enumerate() {
                let d = component(mus[0], alpha_i) - component(mus[1], alpha_i);
                // e·Bohr per (V/Bohr) is `PM6_EV` times smaller than Bohr³.
                row[beta] = d / (2.0 * h) * crate::constants::PM6_EV;
            }
        }
        alpha
    }

    /// The periodic clamped-ion polarizability of an isolated molecule is the molecule's own.
    ///
    /// The same two-route discipline the Born charges use, and the same reason the assertion is
    /// a **rate** rather than a tolerance: a molecule repeated on a lattice polarizes in the
    /// field of every image, which the isolated calculation has no counterpart for. That
    /// local-field correction is a dipole array, so it dies as `1/L³`; a fitted exponent near 3
    /// says the leftover is the images and not a disagreement about the response.
    #[test]
    fn the_periodic_polarizability_reaches_the_molecular_one_as_the_box_grows() {
        let params = Pm6Parameters::standard().unwrap();
        let (mol, _) = water_in_a_box();
        // 1e-2 V/Bohr is 3.7e-4 a.u. — far inside the linear regime, and large enough that the
        // dipole difference is many orders above the SCF convergence floor.
        let molecular = finite_field_polarizability(&mol, &params, 1.0e-2);
        eprintln!(
            "  finite-field α: xx {:.4}  yy {:.4}  zz {:.4} Bohr³",
            molecular[0][0], molecular[1][1], molecular[2][2]
        );

        let mut swept: Vec<(f64, f64)> = Vec::new();
        for edge in [40.0_f64, 60.0, 80.0] {
            let big = Cell::cubic(edge);
            let mut o = KpointOptions::new(KMesh::monkhorst_pack(&big, [1, 1, 1], true));
            o.scf = crate::hessian::tighten_scf_for_hessian(&crate::scf::Pm6Options::default());
            let a = polarizability(&mol, &params, &big, &o).unwrap();
            let mut w = 0.0_f64;
            for (i, row) in a.iter().enumerate() {
                for (j, v) in row.iter().enumerate() {
                    w = w.max((v - molecular[i][j]).abs());
                }
            }
            eprintln!(
                "  box {edge:.0} Bohr: α_zz {:.4}, worst |Δα| = {w:.3e} Bohr³",
                a[2][2]
            );
            swept.push((edge, w));
        }

        for pair in swept.windows(2) {
            let ((l0, e0), (l1, e1)) = (pair[0], pair[1]);
            let p = (e0 / e1).ln() / (l1 / l0).ln();
            eprintln!("  {l0:.0} → {l1:.0} Bohr: residual falls as 1/L^{p:.2}");
            assert!(
                (p - 3.0).abs() < 0.5,
                "the residual falls as 1/L^{p:.2}; the local field of a dipole array is 1/L³, \
                 so anything else means the leftover is not the images"
            );
        }
    }

    /// Sliding every atom by the same vector cannot change the polarizability — **exactly**.
    ///
    /// A rigid translation adds `F·d` to every diagonal of the field operator, which is a
    /// multiple of the identity; and the occupied–virtual projection of the identity is zero
    /// because the bands are orthonormal. So the invariance is not a physical argument that
    /// happens to hold numerically, it is an algebraic identity, and the tolerance below is the
    /// SCF's own floor rather than a physical estimate.
    ///
    /// This is also why [`polarizability_origin_sensitivity`] probes a **re-wrap** and not a
    /// translation: a translation probe would return zero on every system ever given to it.
    #[test]
    fn the_polarizability_is_exactly_invariant_under_a_rigid_translation() {
        let params = Pm6Parameters::standard().unwrap();
        let (mol, cell) = water_in_a_box();
        let mut o = KpointOptions::new(KMesh::monkhorst_pack(&cell, [1, 1, 1], true));
        o.scf = crate::hessian::tighten_scf_for_hessian(&crate::scf::Pm6Options::default());

        let base = polarizability(&mol, &params, &cell, &o).unwrap();
        let mut moved = mol.clone();
        for atom in &mut moved.atoms {
            atom.position += Vec3::new(3.7, -2.1, 5.9);
        }
        let shifted = polarizability(&moved, &params, &cell, &o).unwrap();

        let mut worst = 0.0_f64;
        for (i, row) in base.iter().enumerate() {
            for (j, v) in row.iter().enumerate() {
                worst = worst.max((v - shifted[i][j]).abs());
            }
        }
        eprintln!("translation moves α by {worst:.3e} Bohr³");
        assert!(
            worst < 1.0e-8,
            "a rigid translation moved α by {worst:.3e} Bohr³; the occupied–virtual projection \
             of the identity is supposed to vanish"
        );
    }

    /// The spin-resolved field response reproduces the restricted one it replaced.
    ///
    /// `polarizability` used to run on `solve_cphf_k`, the restricted periodic
    /// coupled-perturbed solver, which could only refuse an open shell. It now drives the
    /// phonon solver with a field perturbation instead, which is spin-resolved. That is a
    /// different solver, a different representation of the perturbation (a sparse real-space
    /// block set rather than an occupied–virtual projection) and a different way of turning the
    /// answer into a dipole — so on a **closed shell**, where both are valid, they have to
    /// agree, and `polarizability_restricted` is kept under `cfg(test)` so they can be made to.
    ///
    /// # Why the bar is 1e-3 and not machine precision
    ///
    /// Both are **iterative**, and they do not iterate on the same quantity: the restricted
    /// path runs preconditioned CG to a true residual on the occupied–virtual block, the
    /// spin-resolved one runs a Pulay fixed point to a density RMS residual. Two solvers
    /// stopping on different measures of "close enough" land at the same fixed point to within
    /// those measures, not to within the last bit.
    ///
    /// Measured, they differ by **3.2e-4 relative** — and for scale, the periodic-vs-molecular
    /// image residual on this same 40 Bohr box is 4.4e-4, so the two solvers agree with each
    /// other about as well as either agrees with the exact answer. The independent check on
    /// this routine is `the_periodic_polarizability_reaches_the_molecular_one_as_the_box_grows`,
    /// which reaches 5.5e-5 Bohr³ at 80 Bohr against a finite field; this test is here to
    /// catch a factor, a sign or a dropped channel, all of which would be orders larger.
    ///
    /// Sharp filling on both sides so the comparison is between solvers and not between
    /// fillings — the restricted path requires occupations of exactly 0 and 2, the other
    /// weights by `smearing.occupation`.
    #[test]
    fn the_spin_resolved_field_response_matches_the_restricted_one() {
        let params = Pm6Parameters::standard().unwrap();
        let (mol, cell) = water_in_a_box();
        let mut o = KpointOptions::new(KMesh::monkhorst_pack(&cell, [1, 1, 1], true));
        o.scf = crate::hessian::tighten_scf_for_hessian(&crate::scf::Pm6Options::default());
        o.smearing = crate::pbc::kscf::Smearing::None;

        let new = polarizability(&mol, &params, &cell, &o).unwrap();
        let old = crate::pbc::hessian::polarizability_restricted(&mol, &params, &cell, &o).unwrap();

        let mut scale = 0.0_f64;
        let mut worst = 0.0_f64;
        for (i, row) in old.iter().enumerate() {
            for (j, v) in row.iter().enumerate() {
                scale = scale.max(v.abs());
                worst = worst.max((new[i][j] - v).abs());
            }
        }
        eprintln!(
            "  spin-resolved vs restricted α: worst |Δ| = {worst:.3e} Bohr³ \
             ({:.2e} relative), α_xx {:.5} vs {:.5}",
            worst / scale,
            new[0][0],
            old[0][0]
        );
        assert!(
            scale > 1.0,
            "the reference α is ~zero, so this compares nothing"
        );
        assert!(
            worst / scale < 1.0e-3,
            "the two field responses differ by {worst:.3e} Bohr³ ({:.2e} relative)",
            worst / scale
        );
    }

    /// `α` on an **open shell**, where the restricted solver could only refuse.
    ///
    /// Checked against the molecular finite-field polarizability of the same radical: a real
    /// field switched on in an unrestricted SCF, converged, and the dipole differenced. No
    /// linear response of any kind on that side, so agreement is a statement about the periodic
    /// spin-resolved response and not a restatement of its own kernel.
    ///
    /// # Why methyl and not hydroxyl
    ///
    /// The radical has to have a **non-degenerate** singly-occupied orbital. OH is a `²Π`
    /// state: its SOMO is one of a degenerate pair, so a UHF solution has to pick one, and a
    /// field along either perpendicular axis mixes the two through a vanishing energy
    /// denominator. Both codes then answer a question about their own arbitrary choice of
    /// orbital, and they disagree by `0.17 Bohr³` in `α_yy` and `α_zz` while agreeing to
    /// `4e-4` in `α_xx` — a discrepancy that does not shrink with the box, because it is not
    /// an image effect. Methyl's `a₂″` SOMO is non-degenerate and the question is well posed.
    #[test]
    fn the_open_shell_polarizability_matches_a_finite_field() {
        let params = Pm6Parameters::standard().unwrap();
        let mol = Molecule::from_xyz_str(
            "4\nmethyl\nC 0.000 0.000 0.000\nH 1.079 0.000 0.000\n\
             H -0.539 0.934 0.000\nH -0.539 -0.934 0.000\n",
            0.0,
        )
        .unwrap();
        let uhf = crate::scf::Pm6Options {
            multiplicity: 2,
            reference: crate::scf::Reference::Uhf,
            ..Default::default()
        };
        let molecular = finite_field_polarizability_with(&mol, &params, 1.0e-2, &uhf);
        eprintln!(
            "  UHF finite-field α: xx {:.4}  yy {:.4}  zz {:.4} Bohr³",
            molecular[0][0], molecular[1][1], molecular[2][2]
        );

        let mut swept: Vec<(f64, f64)> = Vec::new();
        for edge in [40.0_f64, 60.0] {
            let cell = Cell::cubic(edge);
            let mut o = KpointOptions::new(KMesh::monkhorst_pack(&cell, [1, 1, 1], true));
            o.scf = crate::hessian::tighten_scf_for_hessian(&uhf);
            let a = polarizability(&mol, &params, &cell, &o).unwrap();
            let mut w = 0.0_f64;
            for (i, row) in a.iter().enumerate() {
                for (j, v) in row.iter().enumerate() {
                    w = w.max((v - molecular[i][j]).abs());
                }
            }
            eprintln!(
                "  UHF box {edge:.0} Bohr: α_xx {:.4}, worst |Δα| = {w:.3e} Bohr³",
                a[0][0]
            );
            swept.push((edge, w));
        }
        let (_, big) = swept[0];
        let (_, small) = swept[1];
        assert!(
            small < 1.0e-2,
            "the open-shell α differs from the finite-field one by {small:.3e} Bohr³"
        );
        assert!(
            small < big,
            "the residual is not falling with the box: {big:.3e} → {small:.3e}"
        );

        // `ε∞` is `1 + 4πα/Ω`, so it inherits the open-shell support from `α` — but
        // "inherits" is a claim about a call chain, and a call chain can be broken by a
        // refusal anywhere along it. `dielectric_tensor` runs its own `prepare`, so this
        // checks that the open-shell path actually reaches the end.
        let cell = Cell::cubic(40.0);
        let mut o = KpointOptions::new(KMesh::monkhorst_pack(&cell, [1, 1, 1], true));
        o.scf = crate::hessian::tighten_scf_for_hessian(&uhf);
        let (alpha, eps) =
            crate::pbc::hessian::dielectric_tensor(&mol, &params, &cell, &o).unwrap();
        eprintln!(
            "  UHF ε∞ xx {:.6}  yy {:.6}  zz {:.6}  (α_xx {:.4} Bohr³)",
            eps[0][0], eps[1][1], eps[2][2], alpha[0][0]
        );
        for (i, row) in eps.iter().enumerate() {
            assert!(row[i] > 1.0, "ε∞_{i}{i} = {} is below vacuum", row[i]);
        }
        // And it must be the *same* α, not a second one computed some other way.
        let direct = polarizability(&mol, &params, &cell, &o).unwrap();
        let worst = (0..3)
            .flat_map(|i| (0..3).map(move |j| (i, j)))
            .fold(0.0_f64, |m, (i, j)| {
                m.max((alpha[i][j] - direct[i][j]).abs())
            });
        assert!(
            worst < 1.0e-10,
            "`dielectric_tensor` and `polarizability` disagree by {worst:.3e} Bohr³"
        );
    }

    /// The Maxwell relation makes `α` symmetric; the two halves are separate CPHF solves.
    #[test]
    fn the_polarizability_is_symmetric_before_it_is_symmetrised() {
        let params = Pm6Parameters::standard().unwrap();
        let (mol, cell) = water_in_a_box();
        let mut o = KpointOptions::new(KMesh::monkhorst_pack(&cell, [1, 1, 1], true));
        o.scf = crate::hessian::tighten_scf_for_hessian(&crate::scf::Pm6Options::default());
        let residual = polarizability_asymmetry(&mol, &params, &cell, &o).unwrap();
        eprintln!("α asymmetry before symmetrisation: {residual:.3e} Bohr³");
        assert!(
            residual < 1.0e-6,
            "α_αβ and α_βα disagree by {residual:.3e} Bohr³, so the two CPHF solves did not \
             converge to the same operator"
        );
    }

    /// `ε∞` is a 3-D statement, and a slab is told so by name rather than given a number.
    #[test]
    fn the_dielectric_tensor_refuses_a_slab_and_names_the_alternative() {
        let params = Pm6Parameters::standard().unwrap();
        let (mol, cube) = water_in_a_box();
        let slab = cube.with_pbc([true, true, false]);
        let o = KpointOptions::new(KMesh::monkhorst_pack(&slab, [1, 1, 1], true));
        let err = crate::pbc::hessian::dielectric_tensor(&mol, &params, &slab, &o).unwrap_err();
        let msg = err.to_string();
        eprintln!("refusal: {msg}");
        assert!(
            msg.contains("polarizability"),
            "the refusal must name what to use instead; it said: {msg}"
        );

        // And the 3-D cell does produce one, above vacuum and only just — a single water in a
        // 40 Bohr box is mostly empty space, so `ε∞ − 1` is small but must not be zero.
        let (alpha, eps) =
            crate::pbc::hessian::dielectric_tensor(&mol, &params, &cube, &o).unwrap();
        eprintln!("  α_zz {:.4} Bohr³ → ε∞_zz {:.6}", alpha[2][2], eps[2][2]);
        for (i, row) in eps.iter().enumerate() {
            assert!(row[i] > 1.0, "ε∞_{i}{i} = {} is not above vacuum", row[i]);
        }
    }

    /// The charges must not be the rigid-ion ones, or the tests above would pass on a routine
    /// that returned `delta_ab Q_a` and computed no response at all.
    #[test]
    fn the_response_moves_the_charges_away_from_the_mulliken_ones() {
        let params = Pm6Parameters::standard().unwrap();
        let (mol, cell) = water_in_a_box();
        let opts = KpointOptions::new(KMesh::monkhorst_pack(&cell, [1, 1, 1], true));
        let z = born_charges(&mol, &params, &cell, &opts).unwrap();

        let scf = crate::pbc::kscf::run_pm6_kpoints(&mol, &params, &cell, &opts).unwrap();
        let mut worst = 0.0_f64;
        for (a, t) in z.iter().enumerate() {
            for (alpha, row) in t.iter().enumerate() {
                worst = worst.max((row[alpha] - scf.charges[a]).abs());
            }
        }
        eprintln!("largest |Z*_aa - Q_a| = {worst:.4} e");
        assert!(
            worst > 1.0e-3,
            "Z* equals the Mulliken charge to {worst:.3e}, so no charge transfer was computed"
        );
    }
}
