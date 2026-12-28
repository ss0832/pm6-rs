// SPDX-License-Identifier: GPL-3.0-or-later

//! The NDDO dipole operator, and the uniform external field built from it.
//!
//! These live in one module because they are one thing seen twice, and the whole external-field
//! feature rests on their agreeing exactly. The field's one-electron operator is the **transpose**
//! of the dipole expression:
//!
//! ```text
//! Tr[P · h_field] = −µ_elec · F
//! ```
//!
//! If that identity holds element by element, then `dE/dF = −µ` holds to round-off rather than to
//! the accuracy of a finite difference — and every downstream quantity (the field gradient, the
//! field Hessian, the atomic polar tensor, IR intensities) inherits it. If the two expressions are
//! written independently they will disagree by a factor or a sign, and the disagreement is
//! invisible in the energy: it shows up only in a derivative.
//!
//! # Conventions
//!
//! Potential `φ(r) = −F·r`, so a charge `q` at `r` has energy `−q F·r`. Electrons (`−e`) and nuclei
//! (`+Z_A e`) therefore couple to the field with **opposite** signs — the single easiest thing to
//! get wrong here.
//!
//! Internally `F` is in **V/Bohr** and energies are in eV, so `F·R` with `R` in Bohr is volts and
//! `q F·R` is eV directly. Public APIs take V/Å.
//!
//! # The factor of two
//!
//! The dipole's s–p term carries `−2·dd` because the trace picks up both `P_{s,p}` and `P_{p,s}`.
//! The *matrix element* is therefore `+dd·F_α` on each of the two, not `−2·dd·F_α` on one. Putting
//! `−2dd` into the Hamiltonian double-counts it and flips its sign.
//!
//! # MOPAC's `FIELD=` has the opposite sign
//!
//! Measured against MOPAC v23.2.5 on water: `dE/dF_mopac = +µ` to six significant figures, while
//! the physical convention above gives `dE/dF = −µ`. MOPAC's `FIELD=(a,b,c)` vector (in V/Å) is
//! therefore the **negative** of the physical field. The oracle comparison negates the triple; see
//! `tests/electric_field.rs`. A comparison that passed the same numbers to both would silently
//! reverse the linear term while the quadratic (polarizability) term still agreed.

use crate::basis::Basis;
use crate::error::Result;
use crate::linalg::Matrix;
use crate::math::Vec3;
use crate::params::Pm6Parameters;
use crate::system::Molecule;

/// Net atomic charges (e): `Z_A − Σ_µ∈A P_µµ`.
///
/// NDDO's basis is orthonormal, so the Mulliken population is the plain diagonal sum with no
/// overlap contraction.
pub fn net_charges(
    molecule: &Molecule,
    params: &Pm6Parameters,
    basis: &Basis,
    density: &Matrix,
) -> Result<Vec<f64>> {
    let mut charges = vec![0.0; molecule.atoms.len()];
    for (ia, atom) in molecule.atoms.iter().enumerate() {
        let off = basis.atom_offset[ia];
        let n = basis.atom_norb[ia];
        let mut pop = 0.0;
        for mu in 0..n {
            pop += density[(off + mu, off + mu)];
        }
        charges[ia] = params.element(atom.z)?.core_charge - pop;
    }
    Ok(charges)
}

/// The dipole reported for a molecule (e·Bohr): `mu`, taken about the centre of mass.
///
/// For a neutral molecule the two are the same. The dipole of an ion depends on the origin, and
/// the coordinates' own is of no interest: moving the ion would change it. MOPAC takes the centre
/// of mass too.
pub fn about_centre_of_mass(
    molecule: &Molecule,
    params: &Pm6Parameters,
    mu: Vec3,
    charges: &[f64],
) -> Result<Vec3> {
    let (mut mass, mut centre) = (0.0, Vec3::zero());
    for atom in &molecule.atoms {
        let m = params.element(atom.z)?.mass;
        mass += m;
        centre += atom.position * m;
    }
    let net: f64 = charges.iter().sum();
    Ok(if mass > 0.0 {
        mu - centre * (net / mass)
    } else {
        mu
    })
}

/// Total dipole moment in **e·Bohr**, about the origin of the coordinates: point charges plus the s–p hybridization term.
///
/// `charges` is [`net_charges`] for the same density; it is passed in rather than recomputed
/// because every caller already has it.
///
/// # The three channels
///
/// Point charges, the **s–p** hybridization term, and — for a d element — the **p–d** term.
/// Together they match MOPAC to `< 5e-4 D` on every case in `tests/dipole_parity.rs`, including
/// PH₃ to `9e-8 D`.
///
/// The p–d channel was missing until 0.2.1, and it is not a small correction: without it H₂S
/// came out at −2.783 D against MOPAC's −1.395 D. It went unnoticed because the only dipole
/// check in the suite compared `|µ|` for water, which has no d shell. What localized it was
/// comparing the *pieces*: the Mulliken charges agreed to 4e-5 e and the point-charge term to
/// 2e-4 D, so the whole error sat in one absent term rather than in the SCF.
pub fn dipole_au(
    molecule: &Molecule,
    params: &Pm6Parameters,
    basis: &Basis,
    density: &Matrix,
    charges: &[f64],
) -> Result<Vec3> {
    let mut dip = Vec3::zero();
    for (ia, atom) in molecule.atoms.iter().enumerate() {
        dip += atom.position * charges[ia];
        let elem = params.element(atom.z)?;
        if elem.has_p() {
            let off = basis.atom_offset[ia];
            let hyb = -2.0 * sp_charge_separation(elem);
            dip += Vec3::new(
                hyb * density[(off, off + 1)],
                hyb * density[(off, off + 2)],
                hyb * density[(off, off + 3)],
            );
            if elem.has_d() {
                let pd = -2.0 * elem.ddp[5];
                let mut acc = [0.0f64; 3];
                for (axis, a) in acc.iter_mut().enumerate() {
                    for &(p, d, c) in PD_DIPOLE[axis] {
                        *a += c * density[(off + p, off + d)];
                    }
                }
                dip += Vec3::new(pd * acc[0], pd * acc[1], pd * acc[2]);
            }
        }
    }
    Ok(dip)
}

/// Cartesian `⟨p|r_α|d⟩` angular coefficients, as `(p_index, d_index, coefficient)`.
///
/// AO offsets within an atom follow the global order this crate uses throughout
/// ([`crate::rotations`]): `0 = s`, `1..=3 = px, py, pz`, `4..=8 = d(x²−y²), d(xz), d(z²),
/// d(yz), d(xy)`. The radial part is `ddp[5]`, the MNDO-d p–d charge separation, so only the
/// angular factors appear here.
///
/// These are the standard Cartesian dipole couplings between real p and real d functions, not
/// fitted numbers: the only non-unit entries are `±1/√3` and `+2/√3`, which are what
/// `⟨p_α|r_α|d_{z²}⟩` contributes for the in-plane and axial cases respectively. Substituting
/// them reproduces MOPAC's H₂S hybridization term on the first evaluation, with nothing free to
/// adjust — see `tests/dipole_parity.rs`, which checks all three polar d cases.
const INV_SQRT3: f64 = 0.577_350_269_189_625_8;
#[allow(clippy::type_complexity)]
const PD_DIPOLE: [&[(usize, usize, f64)]; 3] = [
    // x: (px, x²−y²) (py, xy) (pz, xz) (px, z²)
    &[(1, 4, 1.0), (2, 8, 1.0), (3, 5, 1.0), (1, 6, -INV_SQRT3)],
    // y: (py, x²−y²) (px, xy) (pz, yz) (py, z²)
    &[(2, 4, -1.0), (1, 8, 1.0), (3, 7, 1.0), (2, 6, -INV_SQRT3)],
    // z: (pz, z²) (px, xz) (py, yz)
    &[(3, 6, 2.0 * INV_SQRT3), (1, 5, 1.0), (2, 7, 1.0)],
];

/// The s–p charge separation `D₁` that the dipole operator uses, in Bohr.
///
/// `ddp[2]`, not `dd`. For a main-group sp element MOPAC's `inid` sets `ddp(2) = dd` and the two
/// are the same number; for a **d** element `ddp(2)` comes from the MNDO-d `aijm` path
/// ([`crate::params`]) and `dd` is left at the sp-only value, which is roughly twice as large.
///
/// Using `dd` unconditionally therefore gave every d-element dipole an s–p term about a factor of
/// two too big — H₂S came out at −2.78 D against MOPAC's −1.39 D. It went unnoticed because the
/// only dipole test in the suite checked `|µ|` for water, which has no d shell.
#[inline]
fn sp_charge_separation(elem: &crate::params::Pm6Element) -> f64 {
    if elem.has_d() {
        elem.ddp[2]
    } else {
        elem.dd
    }
}

/// Add the uniform-field one-electron terms to a core Hamiltonian, in place.
///
/// `field` is in V/Bohr. This is the exact transpose of [`dipole_au`]'s electronic part; see the
/// module docs. Contracting the result with any density `P` gives `−µ_elec(P)·F`, which
/// `tests::the_field_operator_is_the_transpose_of_the_dipole` checks against an independent
/// evaluation rather than assuming.
pub fn add_field_to_core(
    h: &mut Matrix,
    molecule: &Molecule,
    params: &Pm6Parameters,
    basis: &Basis,
    field: Vec3,
) -> Result<()> {
    for (ia, atom) in molecule.atoms.iter().enumerate() {
        let off = basis.atom_offset[ia];
        let n = basis.atom_norb[ia];
        // Point-charge channel: one potential per atom, on every AO diagonal it owns —
        // d orbitals included, because the population that enters the dipole includes them.
        let phi = field.dot(atom.position);
        for mu in 0..n {
            h[(off + mu, off + mu)] += phi;
        }
        // s–p channel. `dd` on each of the symmetric pair, not `2·dd` on one.
        let elem = params.element(atom.z)?;
        if elem.has_p() {
            let dd = sp_charge_separation(elem);
            for (axis, f) in [field.x, field.y, field.z].into_iter().enumerate() {
                let v = dd * f;
                h[(off, off + 1 + axis)] += v;
                h[(off + 1 + axis, off)] += v;
            }
            // p–d channel, the transpose of the same term in `dipole_au`. Adding it there and
            // not here would break `Tr[P·h] = −µ_elec·F` for every d element — silently, since
            // the identity's own test uses water.
            if elem.has_d() {
                let field = [field.x, field.y, field.z];
                for (axis, f) in field.iter().enumerate() {
                    for &(p, d, c) in PD_DIPOLE[axis] {
                        let v = elem.ddp[5] * c * f;
                        h[(off + p, off + d)] += v;
                        h[(off + d, off + p)] += v;
                    }
                }
            }
        }
    }
    Ok(())
}

/// The nuclear (core) energy in a uniform field, eV: `−Σ_A Z_A (F·R_A)`.
///
/// Opposite in sign to the electronic term, because the cores carry the opposite charge.
pub fn field_core_energy(molecule: &Molecule, params: &Pm6Parameters, field: Vec3) -> Result<f64> {
    let mut e = 0.0;
    for atom in &molecule.atoms {
        e -= params.element(atom.z)?.core_charge * field.dot(atom.position);
    }
    Ok(e)
}

/// `∂E_field/∂R_A = −q_A F` — the field's contribution to the nuclear gradient, eV/Bohr.
///
/// The *operator* derivative is geometry-independent, but this value is not: it carries the net
/// charge, which changes with the density along an optimization or a trajectory. Caching it is a
/// bug waiting to happen.
pub fn field_gradient(charges: &[f64], field: Vec3) -> Vec<Vec3> {
    charges.iter().map(|&q| field * -q).collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::scf::{run_pm6, Pm6Options};
    use crate::system::Molecule;

    /// H₂S: a d element with a real dipole, so the p–d channel is exercised.
    fn h2s() -> Molecule {
        Molecule::from_xyz_str(
            "3\nh2s\nS 0.0 0.0 0.103\nH 0.0 0.974 -0.823\nH 0.0 -0.974 -0.823\n",
            0.0,
        )
        .expect("literal geometry parses")
    }

    fn water() -> Molecule {
        Molecule::from_xyz_str(
            "3\nwater\nO  0.0000  0.0000  0.0000\nH  0.9584  0.0000  0.0000\n\
             H -0.2400  0.9278  0.0000\n",
            0.0,
        )
        .expect("literal geometry parses")
    }

    /// The electronic half of [`dipole_au`], written out independently for the transpose test.
    fn electronic_dipole(
        mol: &Molecule,
        params: &Pm6Parameters,
        basis: &Basis,
        density: &Matrix,
        charges: &[f64],
    ) -> Vec3 {
        let mut mu = Vec3::zero();
        for (ia, atom) in mol.atoms.iter().enumerate() {
            let elem = params.element(atom.z).expect("element");
            let pop = elem.core_charge - charges[ia];
            mu += atom.position * -pop;
            if elem.has_p() {
                let off = basis.atom_offset[ia];
                let hyb = -2.0 * sp_charge_separation(elem);
                mu += Vec3::new(
                    hyb * density[(off, off + 1)],
                    hyb * density[(off, off + 2)],
                    hyb * density[(off, off + 3)],
                );
                if elem.has_d() {
                    let pd = -2.0 * elem.ddp[5];
                    let mut acc = [0.0f64; 3];
                    for (axis, a) in acc.iter_mut().enumerate() {
                        for &(p, d, c) in PD_DIPOLE[axis] {
                            *a += c * density[(off + p, off + d)];
                        }
                    }
                    mu += Vec3::new(pd * acc[0], pd * acc[1], pd * acc[2]);
                }
            }
        }
        mu
    }

    /// `Tr[P · h_field] = −µ_elec · F`, element by element.
    ///
    /// The two sides are built by different code paths — one scatters matrix elements, the other
    /// sums atomic contributions — so agreement is evidence, not tautology. This is the identity
    /// `dE/dF = −µ` rests on, and it holds to round-off rather than to a finite-difference step.
    #[test]
    fn the_field_operator_is_the_transpose_of_the_dipole() {
        for mol in [water(), h2s()] {
            check_transpose(&mol);
        }
    }

    /// The identity, for one molecule.
    fn check_transpose(mol: &Molecule) {
        let mol = mol.clone();
        let params = Pm6Parameters::standard().expect("embedded parameters load");
        let basis = Basis::build(&mol, &params).expect("basis builds");
        let scf = run_pm6(&mol, &params, &Pm6Options::default()).expect("water converges");
        let charges = net_charges(&mol, &params, &basis, &scf.density).expect("charges");
        let mu = dipole_au(&mol, &params, &basis, &scf.density, &charges).expect("dipole");

        // Only the electronic part appears in `Tr[P h]`; the cores are a separate energy term.
        let mu_elec = electronic_dipole(&mol, &params, &basis, &scf.density, &charges);

        // Electronic + nuclear must rebuild the reported dipole, or the split above is wrong and
        // the transpose check below would be comparing against the wrong half.
        let mut mu_nuc = Vec3::zero();
        for atom in &mol.atoms {
            mu_nuc += atom.position * params.element(atom.z).expect("element").core_charge;
        }
        assert!(
            (mu_elec + mu_nuc - mu).norm() < 1.0e-12,
            "dipole split does not close"
        );

        for field in [
            Vec3::new(1.0, 0.0, 0.0),
            Vec3::new(0.0, 1.0, 0.0),
            Vec3::new(0.0, 0.0, 1.0),
            Vec3::new(0.3, -0.7, 0.5),
        ] {
            let mut h = Matrix::zeros(basis.nao, basis.nao);
            add_field_to_core(&mut h, &mol, &params, &basis, field).expect("field terms");
            let mut trace = 0.0;
            for i in 0..basis.nao {
                for j in 0..basis.nao {
                    trace += scf.density[(i, j)] * h[(i, j)];
                }
            }
            let expect = -mu_elec.dot(field);
            assert!(
                (trace - expect).abs() < 1.0e-12,
                "field {field:?}: Tr[P h] = {trace}, -mu_elec.F = {expect}"
            );
        }
    }

    /// A zero field must leave the core Hamiltonian untouched, which is what keeps every
    /// `electric_field = None` result bit-identical to 0.1.2.
    #[test]
    fn a_zero_field_adds_nothing() {
        let mol = water();
        let params = Pm6Parameters::standard().expect("embedded parameters load");
        let basis = Basis::build(&mol, &params).expect("basis builds");
        let mut h = Matrix::zeros(basis.nao, basis.nao);
        add_field_to_core(&mut h, &mol, &params, &basis, Vec3::zero()).expect("field terms");
        assert!(h.as_slice().iter().all(|v| *v == 0.0));
    }
}
