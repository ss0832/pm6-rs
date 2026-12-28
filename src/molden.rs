// SPDX-License-Identifier: GPL-3.0-or-later

//! Wavefunction output in **Molden** format.
//!
//! # What is written
//!
//! `[Atoms]`, a basis block, `[MO]`, and — when a vibrational analysis is supplied —
//! `[FREQ]`, `[FR-COORD]` and `[FR-NORM-COORD]`.
//!
//! The basis block is `[GTO]` by default and `[STO]` on request. That is a reversal of what
//! 0.2.5 did, and both halves of it were wrong:
//!
//! * PM6's basis really is Slater-type, so `[STO]` represents it exactly and needed no
//!   approximation — but `[STO]` is read by Molden itself and **ignored by most other
//!   viewers** (Jmol, Avogadro, VMD), which show the geometry and no orbitals. A format
//!   nothing renders is not an export.
//! * A Molden `[STO]` line is a single Cartesian monomial, and two of the five real d
//!   functions are *sums* of monomials, so a d-block wavefunction could not be written at all.
//!   Every transition metal, and `S`, `P`, `Cl` — refused.
//!
//! `[GTO]` fixes both. The expansion is of **PM6's own Slater functions**, at PM6's own `ζ`
//! and principal quantum numbers, computed rather than transcribed from a table
//! (see [`crate::gto`]); `[5D]` declares the five real d functions and they are reordered
//! into Molden's convention. `[STO]` remains available, unchanged, for a reader that wants
//! the exact primitives — and still refuses d, because that limitation is the format's.
//!
//! # The coefficients now match the basis
//!
//! **NDDO assumes an orthonormal AO basis.** Its working equations are `F C = C ε` with no
//! overlap matrix, so the converged coefficients belong to an implicitly orthogonalized
//! (Löwdin) basis, while the basis functions written into the file are the raw, non-orthogonal
//! Slater ones. Through 0.2.5 the file carried a four-line apology about this — "amplitudes in
//! the bonding region are approximate" — instead of the one-line fix.
//!
//! The fix is that `S^{−1/2}` is exactly the transformation between them:
//!
//! ```text
//! C_AO = S^{−1/2} C_orth,    S = the overlap of the Slater functions actually listed
//! ```
//!
//! and `S` is something this crate already computes, for its own gradient. `C_AOᵀ S C_AO = I`
//! is checked in the tests. What is drawn is then the orbital the coefficients describe, in
//! the basis the file declares.
//!
//! # Units
//!
//! `[Atoms] Angs` in Ångström; `[STO]`'s `alfa`/`norm` in Å⁻¹ and Å^{−3/2}, which is how
//! Molden documents that section; `[GTO]` exponents in Bohr⁻², which is how Molden documents
//! *that* one, and the reason the two blocks do not share a unit. `[FR-COORD]` is in atomic
//! units, again per the format. Orbital energies are Hartree, converted with the crate's own
//! model constant rather than CODATA's; see [`crate::constants`].

use std::fmt::Write as _;

use crate::basis::Basis;
use crate::constants::{BOHR_TO_ANGSTROM, EV_TO_HARTREE};
use crate::error::{Pm6Error, Result};
use crate::hessian::VibrationalModes;
use crate::linalg::{symmetric_eigen, Matrix};
use crate::params::Pm6Parameters;
use crate::scf::Pm6Result;
use crate::system::{z_to_symbol, Molecule};

/// Which basis block to write.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MoldenBasis {
    /// An STO-nG expansion of PM6's Slater functions. The default, because it is what other
    /// viewers read and because it can represent a d shell.
    Gto { primitives: usize },
    /// The exact Slater primitives. Read by Molden and little else; cannot express a d shell.
    Sto,
}

impl Default for MoldenBasis {
    fn default() -> Self {
        // Six primitives: the overlap with the exact Slater function is ≥ 0.9995 for every
        // shell PM6 uses, and the file is still small. Three is visibly worse in the tails.
        Self::Gto { primitives: 6 }
    }
}

#[derive(Clone, Copy, Debug, Default)]
pub struct MoldenOptions {
    pub basis: MoldenBasis,
    /// Write the raw NDDO coefficients, as 0.2.5 did. Off by default: `S^{−1/2} C` is written, so
    /// that the coefficients belong to the basis the file declares.
    pub raw_coefficients: bool,
}

/// Molden's five real d functions, in its order: `D 0, D+1, D−1, D+2, D−2`
/// = `z², xz, yz, x²−y², xy`. The crate's own order is MNDO-d's,
/// `x²−y², xz, z², yz, xy` (see [`crate::dipole`]), so this is the permutation between them,
/// as *crate* indices in *Molden* positions.
const D_ORDER: [usize; 5] = [2, 1, 3, 0, 4];

/// `(2ζ)^{n+1/2} · sqrt(c / (4π (2n)!))` — the factor normalizing a Slater primitive written in
/// Molden's `r^{kr} e^{−ζr}` form, with `c = 1` for an `s` function and `3` for a `p`.
///
/// Derived rather than tabulated, so it stays correct for whatever principal quantum number the
/// parameter set uses, and checked against a numerical radial integral in the tests below rather
/// than trusted.
fn slater_norm(n: u8, zeta: f64, angular: u32) -> f64 {
    let n = u32::from(n);
    let factorial = |m: u32| -> f64 { (1..=m).map(f64::from).product::<f64>().max(1.0) };
    let c = if angular == 0 { 1.0 } else { 3.0 };
    (2.0 * zeta).powf(f64::from(n) + 0.5)
        * (c / (4.0 * std::f64::consts::PI * factorial(2 * n))).sqrt()
}

/// The overlap of the Slater functions this file lists, in the crate's AO order.
///
/// Diagonal blocks are the identity: `s`, `p` and `d` on one atom are orthogonal by symmetry
/// and normalized by construction. Off-diagonal blocks come from [`crate::overlap`], which is
/// the same routine the Hamiltonian and the gradient use — so this is the crate's own overlap,
/// not a second opinion about it.
pub fn ao_overlap(molecule: &Molecule, params: &Pm6Parameters, basis: &Basis) -> Result<Matrix> {
    let nat = molecule.atoms.len();
    let mut s = Matrix::zeros(basis.nao, basis.nao);
    // First AO index of each atom, and how many it has.
    let mut first = vec![0usize; nat];
    let mut count = vec![0usize; nat];
    for (i, ao) in basis.aos.iter().enumerate() {
        if count[ao.atom] == 0 {
            first[ao.atom] = i;
        }
        count[ao.atom] += 1;
    }
    for a in 0..nat {
        for i in 0..count[a] {
            s[(first[a] + i, first[a] + i)] = 1.0;
        }
        for b in 0..nat {
            if a == b {
                continue;
            }
            let ea = params.element(molecule.atoms[a].z)?;
            let eb = params.element(molecule.atoms[b].z)?;
            let d = molecule.atoms[b].position - molecule.atoms[a].position;
            let block = crate::overlap::diatom_overlap_spd(ea, eb, [d.x, d.y, d.z]);
            for i in 0..count[a] {
                for j in 0..count[b] {
                    s[(first[a] + i, first[b] + j)] = block[i][j];
                }
            }
        }
    }
    Ok(s)
}

/// `S^{−1/2}` by symmetric diagonalization.
fn inverse_sqrt(s: &Matrix) -> Result<Matrix> {
    let (vals, vecs) = symmetric_eigen(s)?;
    if let Some(bad) = vals.iter().find(|v| **v <= 1.0e-10) {
        return Err(Pm6Error::InvalidInput(format!(
            "the Slater basis is linearly dependent at this geometry (overlap eigenvalue \
             {bad:.3e}), so there is no S^-1/2 to transform the coefficients with. Two atoms \
             are probably on top of each other."
        )));
    }
    let n = s.rows;
    let mut out = Matrix::zeros(n, n);
    for i in 0..n {
        for j in 0..n {
            let mut acc = 0.0;
            for (k, v) in vals.iter().enumerate() {
                acc += vecs[(i, k)] * vecs[(j, k)] / v.sqrt();
            }
            out[(i, j)] = acc;
        }
    }
    Ok(out)
}

/// Render the converged wavefunction as a Molden-format string, with the defaults.
pub fn to_molden(
    molecule: &Molecule,
    params: &Pm6Parameters,
    scf: &Pm6Result,
    modes: Option<&VibrationalModes>,
) -> Result<String> {
    to_molden_with(molecule, params, scf, modes, &MoldenOptions::default())
}

/// Render the converged wavefunction as a Molden-format string.
///
/// `modes` is optional; when present the vibrational sections are written too, so one file
/// carries both the orbitals and the normal modes.
pub fn to_molden_with(
    molecule: &Molecule,
    params: &Pm6Parameters,
    scf: &Pm6Result,
    modes: Option<&VibrationalModes>,
    opts: &MoldenOptions,
) -> Result<String> {
    if opts.basis == (MoldenBasis::Gto { primitives: 0 }) {
        return Err(Pm6Error::InvalidInput(
            "a contraction needs at least one primitive".to_string(),
        ));
    }
    let basis = Basis::build(molecule, params)?;
    if scf.density.rows != basis.nao {
        return Err(Pm6Error::InvalidInput(
            "the SCF result is not one of this molecule".to_string(),
        ));
    }
    let has_d = molecule
        .atoms
        .iter()
        .map(|a| params.element(a.z).map(|e| e.has_d()))
        .collect::<Result<Vec<_>>>()?
        .into_iter()
        .any(|x| x);

    if opts.basis == MoldenBasis::Sto && has_d {
        let culprit = molecule
            .atoms
            .iter()
            .find(|a| params.element(a.z).map(|e| e.has_d()).unwrap_or(false))
            .map(|a| (z_to_symbol(a.z).unwrap_or("?"), a.z))
            .unwrap_or(("?", 0));
        return Err(Pm6Error::InvalidInput(format!(
            "the [STO] basis block cannot represent the d shell of {} (Z={}): two of the five \
             real d functions are sums of Cartesian monomials, and a Molden [STO] line is a \
             single monomial. Writing the file anyway would give it fewer basis functions than \
             orbital coefficients. Use the default [GTO] block, which expands the same Slater \
             functions into Gaussians and can carry a d shell.",
            culprit.0, culprit.1
        )));
    }

    // The transformation that makes the coefficients belong to the basis being written.
    let transform = if opts.raw_coefficients {
        None
    } else {
        Some(inverse_sqrt(&ao_overlap(molecule, params, &basis)?)?)
    };

    let mut out = String::with_capacity(1024 + 24 * basis.nao * basis.nao);
    out.push_str("[Molden Format]\n");
    out.push_str("[Title]\n");
    writeln!(
        out,
        " pm6-rs {} PM6 wavefunction",
        env!("CARGO_PKG_VERSION")
    )
    .ok();
    // What the reader needs to know about these coefficients, travelling with the data rather
    // than only with the documentation. No square brackets, on purpose: a bracketed keyword
    // inside the title block is what a parser scanning for section headers would trip over.
    if opts.raw_coefficients {
        out.push_str(
            " NOTE: these MO coefficients are NDDO's own, in an implicitly orthogonalized basis,\n\
             \x20while the basis functions listed below are the raw non-orthogonal ones. They\n\
             \x20differ by S^-1/2. Shapes, nodes and symmetry are faithful; amplitudes in the\n\
             \x20bonding region are approximate.\n",
        );
    } else {
        out.push_str(
            " NOTE: NDDO works in an implicitly orthogonalized basis, so these MO coefficients\n\
             \x20have been transformed by S^-1/2 to the non-orthogonal basis listed below --\n\
             \x20they belong to the functions this file declares.\n",
        );
    }
    if let MoldenBasis::Gto { primitives } = opts.basis {
        writeln!(
            out,
            " Basis: STO-{primitives}G expansion of PM6's own Slater functions."
        )
        .ok();
    }

    // ---- geometry ----
    out.push_str("[Atoms] Angs\n");
    for (i, atom) in molecule.atoms.iter().enumerate() {
        let p = atom.position * BOHR_TO_ANGSTROM;
        writeln!(
            out,
            " {:<2} {:5} {:5} {:18.10} {:18.10} {:18.10}",
            z_to_symbol(atom.z).unwrap_or("X"),
            i + 1,
            atom.z,
            p.x,
            p.y,
            p.z
        )
        .ok();
    }

    // ---- basis, and the row permutation the [MO] block must follow ----
    let mut row_order: Vec<usize> = (0..basis.nao).collect();
    match opts.basis {
        MoldenBasis::Sto => write_sto(&mut out, params, &basis)?,
        MoldenBasis::Gto { primitives } => {
            write_gto(&mut out, molecule, params, &basis, primitives)?;
            if has_d {
                // Spherical d, in Molden's order rather than the crate's.
                out.push_str("[5D]\n");
                permute_d(&mut row_order, &basis);
            }
        }
    }

    // ---- orbitals ----
    let coeff = |c: &Matrix| -> Matrix {
        match &transform {
            None => c.clone(),
            Some(t) => {
                let n = c.rows;
                let mut out = Matrix::zeros(n, c.cols);
                for i in 0..n {
                    for k in 0..c.cols {
                        let mut acc = 0.0;
                        for j in 0..n {
                            acc += t[(i, j)] * c[(j, k)];
                        }
                        out[(i, k)] = acc;
                    }
                }
                out
            }
        }
    };
    out.push_str("[MO]\n");
    match &scf.beta {
        None => write_channel(
            &mut out,
            &coeff(&scf.mo_coeff),
            &scf.mo_energies,
            scf.n_occ,
            "Alpha",
            2.0,
            &row_order,
        ),
        Some(b) => {
            write_channel(
                &mut out,
                &coeff(&scf.mo_coeff),
                &scf.mo_energies,
                scf.n_occ,
                "Alpha",
                1.0,
                &row_order,
            );
            write_channel(
                &mut out,
                &coeff(&b.mo_coeff),
                &b.mo_energies,
                b.n_occ,
                "Beta",
                1.0,
                &row_order,
            );
        }
    }

    // ---- vibrations ----
    if let Some(m) = modes {
        // The **vibrations**, not all 3N. `[FREQ]` used to carry the six translations and
        // rotations at exactly 0.0 alongside the real modes, so a viewer's mode list began
        // with six null entries that animate as nothing at all.
        let freqs = m.vibrational_frequencies_cm();
        let vectors = m.vibrational_mode_vectors();
        out.push_str("[FREQ]\n");
        for f in &freqs {
            writeln!(out, "{f:14.4}").ok();
        }
        out.push_str("[FR-COORD]\n");
        for atom in &molecule.atoms {
            // This section is documented in **atomic units**, unlike `[Atoms] Angs` above.
            writeln!(
                out,
                " {:<2} {:18.10} {:18.10} {:18.10}",
                z_to_symbol(atom.z).unwrap_or("X"),
                atom.position.x,
                atom.position.y,
                atom.position.z
            )
            .ok();
        }
        out.push_str("[FR-NORM-COORD]\n");
        for (i, l) in vectors.iter().enumerate() {
            writeln!(out, " vibration {:8}", i + 1).ok();
            for a in 0..molecule.atoms.len() {
                writeln!(
                    out,
                    " {:18.10} {:18.10} {:18.10}",
                    l[3 * a],
                    l[3 * a + 1],
                    l[3 * a + 2]
                )
                .ok();
            }
        }
    }

    Ok(out)
}

/// Reorder the d block of every atom from the crate's order into Molden's.
fn permute_d(order: &mut [usize], basis: &Basis) {
    let mut i = 0;
    while i < basis.aos.len() {
        // A d shell is five consecutive AOs with `orb` 4..=8 on one atom.
        if basis.aos[i].orb == 4 {
            let base = i;
            let permuted: Vec<usize> = D_ORDER.iter().map(|k| order[base + k]).collect();
            order[base..base + 5].copy_from_slice(&permuted);
            i += 5;
        } else {
            i += 1;
        }
    }
}

/// The exact Slater primitives, one line per basis function.
fn write_sto(out: &mut String, params: &Pm6Parameters, basis: &Basis) -> Result<()> {
    out.push_str("[STO]\n");
    for ao in &basis.aos {
        let elem = params.element(ao.z)?;
        // ζ is Bohr⁻¹ inside the crate; the section is documented as Ångström, so it and the
        // normalization both move into Å before being written.
        let (zeta, n) = if ao.orb == 0 {
            (elem.zeta_s, elem.n_s)
        } else {
            (elem.zeta_p, elem.n_p)
        };
        let zeta_per_angstrom = zeta / BOHR_TO_ANGSTROM;
        let (kx, ky, kz, kr) = match ao.orb {
            0 => (0, 0, 0, i32::from(n) - 1),
            1 => (1, 0, 0, i32::from(n) - 2),
            2 => (0, 1, 0, i32::from(n) - 2),
            _ => (0, 0, 1, i32::from(n) - 2),
        };
        let angular = u32::from(ao.orb != 0);
        writeln!(
            out,
            " {:5} {:3} {:3} {:3} {:3} {:18.10} {:18.10}",
            ao.atom + 1,
            kx,
            ky,
            kz,
            kr,
            zeta_per_angstrom,
            slater_norm(n, zeta_per_angstrom, angular)
        )
        .ok();
    }
    Ok(())
}

/// The Slater functions, expanded into contracted Gaussians, one shell per block.
fn write_gto(
    out: &mut String,
    molecule: &Molecule,
    params: &Pm6Parameters,
    basis: &Basis,
    primitives: usize,
) -> Result<()> {
    out.push_str("[GTO]\n");
    for (a, atom) in molecule.atoms.iter().enumerate() {
        let elem = params.element(atom.z)?;
        // Which shells this atom has, from the AO list rather than from a rule about `n_orb`.
        let orbs: Vec<u8> = basis
            .aos
            .iter()
            .filter(|ao| ao.atom == a)
            .map(|ao| ao.orb)
            .collect();
        if orbs.is_empty() {
            // A sparkle: a point core with no orbitals. Molden wants the atom to appear with
            // an empty shell list rather than be missing.
            writeln!(out, " {:5} 0", a + 1).ok();
            out.push('\n');
            continue;
        }
        writeln!(out, " {:5} 0", a + 1).ok();
        let shells: [(u8, &str, u32, f64, u8); 3] = [
            (0, "s", 0, elem.zeta_s, elem.n_s),
            (1, "p", 1, elem.zeta_p, elem.n_p),
            (4, "d", 2, elem.zeta_d, elem.n_d),
        ];
        for (first_orb, label, l, zeta, n) in shells {
            if !orbs.contains(&first_orb) {
                continue;
            }
            let e = crate::gto::expand(n, l, zeta, primitives);
            writeln!(out, " {label}    {primitives} 1.00").ok();
            for (alpha, c) in e.exponents.iter().zip(&e.coefficients) {
                writeln!(out, " {alpha:20.10} {c:20.10}").ok();
            }
        }
        out.push('\n');
    }
    Ok(())
}

/// Write one spin channel's orbitals. `occupation` is the count for a *filled* orbital;
/// `row_order[p]` is the crate AO index that belongs at output position `p`.
#[allow(clippy::too_many_arguments)]
fn write_channel(
    out: &mut String,
    coeff: &Matrix,
    energies: &[f64],
    n_occ: usize,
    spin: &str,
    occupation: f64,
    row_order: &[usize],
) {
    for k in 0..coeff.cols {
        // No symmetry perception here, so every orbital is labelled `a`. A label is required by
        // the format; inventing an irreducible representation would be worse than declining to.
        writeln!(out, " Sym= {}a", k + 1).ok();
        writeln!(out, " Ene= {:18.10}", energies[k] * EV_TO_HARTREE).ok();
        writeln!(out, " Spin= {spin}").ok();
        writeln!(
            out,
            " Occup= {:12.6}",
            if k < n_occ { occupation } else { 0.0 }
        )
        .ok();
        for (p, &mu) in row_order.iter().enumerate() {
            writeln!(out, " {:5} {:18.10}", p + 1, coeff[(mu, k)]).ok();
        }
    }
}

/// [`to_molden`] straight to a file, in UTF-8 with LF line endings.
pub fn write_molden(
    path: impl AsRef<std::path::Path>,
    molecule: &Molecule,
    params: &Pm6Parameters,
    scf: &Pm6Result,
    modes: Option<&VibrationalModes>,
) -> Result<()> {
    let text = to_molden(molecule, params, scf, modes)?;
    std::fs::write(path, text.as_bytes()).map_err(|e| Pm6Error::InvalidInput(e.to_string()))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn water() -> Molecule {
        Molecule::from_xyz_str(
            "3\nwater\nO 0.0 0.0 0.0\nH 0.9584 0.0 0.0\nH -0.24 0.9278 0.0\n",
            0.0,
        )
        .unwrap()
    }

    /// `slater_norm` against a numerical radial integral, so the closed form is checked rather
    /// than trusted.
    #[test]
    fn the_slater_normalization_is_right() {
        for (n, zeta, angular) in [(1u8, 1.3_f64, 0u32), (2, 2.1, 0), (2, 1.7, 1), (3, 1.9, 1)] {
            let nrm = slater_norm(n, zeta, angular);
            // ∫ |N r^{n-1} e^{-zr}|^2 · (angular part)^2 dV = 1. The angular factors are
            // ∫Y00² dΩ = 1/(4π)·4π and ∫(x/r)² dΩ = 4π/3, both folded into `c` in the formula,
            // so integrating the radial part against `c/(4π)` reproduces it.
            let c = if angular == 0 { 1.0 } else { 3.0 };
            let steps = 200_000;
            let r_max = 60.0 / zeta;
            let h = r_max / steps as f64;
            let mut acc = 0.0;
            for i in 0..=steps {
                let r = i as f64 * h;
                let f = (r.powi(i32::from(n) - 1) * (-zeta * r).exp()).powi(2) * r * r;
                let w = if i == 0 || i == steps {
                    1.0
                } else if i % 2 == 1 {
                    4.0
                } else {
                    2.0
                };
                acc += w * f;
            }
            acc *= h / 3.0;
            let total = nrm * nrm * acc * 4.0 * std::f64::consts::PI / c;
            assert!(
                (total - 1.0).abs() < 1.0e-8,
                "n={n} zeta={zeta} angular={angular}: norm^2 * integral = {total}"
            );
        }
    }

    /// The transformed coefficients are orthonormal **in the basis the file declares**.
    ///
    /// This is the whole point of the change: `C_AOᵀ S C_AO = I` says the coefficients and the
    /// listed functions describe the same orbitals. The raw NDDO coefficients do not satisfy
    /// it, which is what the old caveat was about, and the test checks that too — otherwise it
    /// would pass with the transformation removed.
    #[test]
    fn the_written_coefficients_are_orthonormal_in_the_written_basis() {
        let mol = water();
        let params = Pm6Parameters::standard().unwrap();
        let scf = crate::scf::run_pm6(&mol, &params, &crate::scf::Pm6Options::default()).unwrap();
        let basis = Basis::build(&mol, &params).unwrap();
        let s = ao_overlap(&mol, &params, &basis).unwrap();
        let x = inverse_sqrt(&s).unwrap();

        let n = basis.nao;
        let mut c_ao = Matrix::zeros(n, n);
        for i in 0..n {
            for k in 0..n {
                let mut acc = 0.0;
                for j in 0..n {
                    acc += x[(i, j)] * scf.mo_coeff[(j, k)];
                }
                c_ao[(i, k)] = acc;
            }
        }
        let mut worst = 0.0_f64;
        let mut worst_raw = 0.0_f64;
        for a in 0..n {
            for b in 0..n {
                let want = if a == b { 1.0 } else { 0.0 };
                let mut got = 0.0;
                let mut raw = 0.0;
                for i in 0..n {
                    for j in 0..n {
                        got += c_ao[(i, a)] * s[(i, j)] * c_ao[(j, b)];
                        raw += scf.mo_coeff[(i, a)] * s[(i, j)] * scf.mo_coeff[(j, b)];
                    }
                }
                worst = worst.max((got - want).abs());
                worst_raw = worst_raw.max((raw - want).abs());
            }
        }
        eprintln!("  C_AO^T S C_AO - I: {worst:.2e}   raw coefficients: {worst_raw:.2e}");
        assert!(worst < 1.0e-10, "C_AO^T S C_AO is off I by {worst:.2e}");
        assert!(
            worst_raw > 1.0e-3,
            "the raw coefficients are already orthonormal in S ({worst_raw:.2e}), so this test \
             would pass with the transformation removed"
        );
    }

    /// A d-block molecule writes a [GTO] file with [5D], where [STO] refuses it.
    #[test]
    fn a_d_block_molecule_writes_gto_and_is_refused_by_sto() {
        let mol = Molecule::from_xyz_str(
            "3\nh2s\nS 0.0 0.0 0.0\nH 1.34 0.0 0.0\nH -0.35 1.29 0.0\n",
            0.0,
        )
        .unwrap();
        let params = Pm6Parameters::standard().unwrap();
        let scf = crate::scf::run_pm6(&mol, &params, &crate::scf::Pm6Options::default()).unwrap();

        let text = to_molden(&mol, &params, &scf, None).unwrap();
        assert!(text.contains("[GTO]"), "no [GTO] block");
        assert!(
            text.contains("[5D]"),
            "d shell written without the [5D] marker"
        );
        assert!(
            text.contains(" d    6 1.00"),
            "no d shell in the [GTO] block"
        );
        // One coefficient line per basis function, per orbital.
        let coeff_lines = text.lines().filter(|l| l.starts_with("     ")).count();
        assert!(coeff_lines >= scf.mo_coeff.rows * scf.mo_coeff.cols);

        let err = to_molden_with(
            &mol,
            &params,
            &scf,
            None,
            &MoldenOptions {
                basis: MoldenBasis::Sto,
                ..MoldenOptions::default()
            },
        )
        .unwrap_err()
        .to_string();
        assert!(err.contains("d shell"), "unexpected refusal: {err}");
    }

    /// The d permutation is a permutation: every crate index appears exactly once.
    #[test]
    fn the_d_reordering_is_a_permutation() {
        let mut sorted = D_ORDER;
        sorted.sort_unstable();
        assert_eq!(sorted, [0, 1, 2, 3, 4]);
    }
}
