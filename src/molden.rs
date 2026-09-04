// SPDX-License-Identifier: GPL-3.0-or-later

//! Wavefunction output in **Molden** format.
//!
//! PM6 has a d block, and that turns out to decide what can be written at all.
//!
//! # What is written
//!
//! `[Atoms]`, `[STO]` and `[MO]`, plus `[FREQ]`/`[FR-COORD]`/`[FR-NORM-COORD]` when a vibrational
//! analysis is supplied. The PM6 valence basis really is Slater-type — `s` for H/He, `s`+`p` for
//! the main group — with the exponents `ζ_s`, `ζ_p` and the principal quantum numbers coming
//! straight from the parameter table, so `[STO]` represents it exactly and no Gaussian expansion
//! has to be invented.
//!
//! Molden's `[STO]` line is `atom kx ky kz kr alfa norm`, describing the primitive
//!
//! ```text
//! norm · x^kx y^ky z^kz r^kr e^{−alfa·r}
//! ```
//!
//! which maps onto a Slater orbital with no residue:
//!
//! ```text
//! n s   →  kx=ky=kz=0, kr=n−1        (r^{n−1} e^{−ζr})
//! n p_i →  k_i=1, others 0, kr=n−2   (x r^{n−2} e^{−ζr} = r^{n−1} e^{−ζr} · x/r)
//! ```
//!
//! # Why d elements are refused
//!
//! That primitive is a **single Cartesian monomial**, and one `[STO]` line is one basis function —
//! the `[MO]` coefficients index them 1..nao. Three of the five real d functions are monomials
//! (`xy`, `xz`, `yz`) and two are not: `d_{x²−y²}` and `d_{z²}` are *sums* of monomials, so
//! neither can be written as one line.
//!
//! Rather than emit a file whose basis-function count disagrees with its coefficient count, or
//! silently drop two orbitals per d atom, [`to_molden`] returns an error naming the offending
//! element. An `[STO]`-based export of a d-block NDDO wavefunction is not something this format
//! supports; a `[GTO]` one would require inventing an STO-nG fit, which is a different
//! approximation and not one to make silently.
//!
//! # The caveat that matters, stated plainly
//!
//! **NDDO *assumes* an orthonormal AO basis.** Its working equations are `F C = C ε` with no
//! overlap matrix, so the `[MO]` coefficients are expressed in an implicitly orthogonalized
//! (Löwdin-like) basis, while `[STO]` describes the *un*-orthogonalized Slater functions a viewer
//! will actually draw. The two differ by `S^{−1/2}`, and `S` is not the identity for real Slater
//! functions at bonding distances.
//!
//! The rendered orbitals are therefore a faithful picture of an approximation, not of an exact
//! wavefunction: shapes, nodal structure and symmetry are right; amplitudes in the bonding region
//! are not. That is inherent to writing an NDDO wavefunction in a format that presumes a real
//! basis, and it is written into the file as well as here so it travels with the data.
//!
//! # Units
//!
//! Ångström throughout — positions on `[Atoms] Angs`, and `alfa`/`norm` in Å⁻¹ and Å^{−3/2} —
//! because Molden documents `[STO]` as being in Ångström, and a file that mixed the two would be
//! silently wrong rather than rejected. Orbital energies are in Hartree, converted with the
//! crate's own model constant rather than CODATA's; see [`crate::constants`].

use std::fmt::Write as _;

use crate::basis::Basis;
use crate::constants::{BOHR_TO_ANGSTROM, EV_TO_HARTREE};
use crate::error::{Pm6Error, Result};
use crate::hessian::VibrationalModes;
use crate::linalg::Matrix;
use crate::params::Pm6Parameters;
use crate::scf::Pm6Result;
use crate::system::{z_to_symbol, Molecule};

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

/// Render the converged wavefunction as a Molden-format string.
///
/// `modes` is optional; when present the vibrational sections are written too, so one file
/// carries both the orbitals and the normal modes.
///
/// Returns an error for a molecule containing a d-block element — see the module documentation.
pub fn to_molden(
    molecule: &Molecule,
    params: &Pm6Parameters,
    scf: &Pm6Result,
    modes: Option<&VibrationalModes>,
) -> Result<String> {
    let basis = Basis::build(molecule, params)?;

    // Refuse before writing anything, naming the element rather than the rule.
    for atom in &molecule.atoms {
        if params.element(atom.z)?.has_d() {
            return Err(Pm6Error::InvalidInput(format!(
                "molden export cannot represent the d shell of {} (Z={}): two of the five real d \
                 functions are sums of Cartesian monomials, and a Molden [STO] line is a single \
                 monomial. Writing the file anyway would give it fewer basis functions than \
                 orbital coefficients.",
                z_to_symbol(atom.z).unwrap_or("?"),
                atom.z
            )));
        }
    }

    let mut out = String::with_capacity(1024 + 24 * basis.nao * basis.nao);
    out.push_str("[Molden Format]\n");
    out.push_str("[Title]\n");
    writeln!(
        out,
        " pm6-rs {} PM6 wavefunction",
        env!("CARGO_PKG_VERSION")
    )
    .ok();
    // The caveat travels with the file, not only with the documentation. No square brackets, on
    // purpose: a bracketed keyword inside the title block is what a parser scanning for section
    // headers would trip over.
    out.push_str(
        " NOTE: NDDO assumes an orthonormal AO basis, so these MO coefficients are in an\n\
         \x20implicitly orthogonalized basis while the Slater functions listed below are the raw,\n\
         \x20non-orthogonal ones. Orbital shapes, nodes and symmetry are faithful; amplitudes in\n\
         \x20the bonding region are approximate. See the pm6-rs `molden` module documentation.\n",
    );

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

    // ---- basis ----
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

    // ---- orbitals ----
    out.push_str("[MO]\n");
    match &scf.beta {
        None => write_channel(
            &mut out,
            &scf.mo_coeff,
            &scf.mo_energies,
            scf.n_occ,
            "Alpha",
            2.0,
        ),
        Some(b) => {
            write_channel(
                &mut out,
                &scf.mo_coeff,
                &scf.mo_energies,
                scf.n_occ,
                "Alpha",
                1.0,
            );
            write_channel(&mut out, &b.mo_coeff, &b.mo_energies, b.n_occ, "Beta", 1.0);
        }
    }

    // ---- vibrations ----
    if let Some(m) = modes {
        out.push_str("[FREQ]\n");
        for f in &m.frequencies_cm {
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
        for (i, l) in m.mode_vectors.iter().enumerate() {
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

/// Write one spin channel's orbitals. `occupation` is the count for a *filled* orbital.
fn write_channel(
    out: &mut String,
    coeff: &Matrix,
    energies: &[f64],
    n_occ: usize,
    spin: &str,
    occupation: f64,
) {
    let nao = coeff.rows;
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
        for mu in 0..nao {
            writeln!(out, " {:5} {:18.10}", mu + 1, coeff[(mu, k)]).ok();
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
    std::fs::write(path, to_molden(molecule, params, scf, modes)?)?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The analytic Slater normalization against a numerical radial integral.
    ///
    /// `∫ |N r^{n−1} e^{−ζr}|² r² dr · ∫|Y|² dΩ = 1`. Checking it numerically rather than
    /// trusting the closed form is the point: a wrong `norm` produces a file that loads and
    /// renders orbitals at the wrong scale, which no parser would complain about.
    #[test]
    fn the_slater_normalization_integrates_to_one() {
        for n in 1u8..=4 {
            for zeta in [0.8, 1.3, 2.7] {
                for angular in [0u32, 1] {
                    let norm = slater_norm(n, zeta, angular);
                    // Radial part: N² ∫ r^{2n−2} e^{−2ζr} r² dr, on a fine grid out to where the
                    // integrand is dead.
                    let (mut acc, steps, rmax) = (0.0f64, 400_000, 60.0 / zeta);
                    let h = rmax / steps as f64;
                    for i in 0..steps {
                        let r = (i as f64 + 0.5) * h;
                        let f = r.powi(i32::from(n) - 1) * (-zeta * r).exp();
                        acc += f * f * r * r * h;
                    }
                    // Angular part of |x/r|² over the sphere is 4π/3; of |1|² is 4π.
                    let angular_norm = if angular == 0 {
                        4.0 * std::f64::consts::PI
                    } else {
                        4.0 * std::f64::consts::PI / 3.0
                    };
                    let total = norm * norm * acc * angular_norm;
                    assert!(
                        (total - 1.0).abs() < 1.0e-6,
                        "n={n} zeta={zeta} angular={angular}: integrates to {total}"
                    );
                }
            }
        }
    }
}
