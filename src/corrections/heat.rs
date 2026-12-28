// SPDX-License-Identifier: GPL-3.0-or-later

//! The two small corrections MOPAC adds to **every** PM6 heat of formation.
//!
//! They are part of PM6 as MOPAC computes it, not of the `-D3…` family: a plain `PM6` job
//! carries them, with the keyword `NOMM` or without it, and so does every energy here.
//!
//! - **C≡C** (`C_triple_bond_C`): `+12 kcal/mol` for every carbon–carbon pair closer than
//!   1.21 Å, switched off smoothly by 1.33 Å. PM6 over-binds the triple bond by about that.
//! - **Nitrogen with three ligands** (`nsp2_correction`): `−½ exp(−10 δ)` kcal/mol, where `δ` is
//!   how far the three bond angles fall short of 360°. It favours a planar nitrogen, and it is
//!   skipped when two or three of the ligands are hydrogen.
//!
//! The term `NOMM` does switch off is a third one, for the torsion of a `CO–NH` bond
//! ([`super::amide`]), and here it is off unless asked for: **an energy here is what MOPAC gives
//! with `NOMM`.**
//!
//! What counts as a ligand is MOPAC's rule too (`set_up_dentate`): closer than 1.1 times the
//! sum of covalent radii, with other factors for a few pairs. The alkali metals and Mg, Ca, Sr and
//! Ba are ligands of nothing: MOPAC treats their bonds as ionic (`is_metal`). The nitrogen term therefore jumps
//! by up to half a kcal/mol when a neighbour crosses that distance, in MOPAC as here.

use super::CorrectionNeighbors;
use crate::constants::BOHR_TO_ANGSTROM;
use crate::dual::Scalar;

/// MOPAC's `atom_radius_covalent` (Å). Zero where MOPAC has no radius (it writes 999 there).
const COVALENT_RADIUS: [f64; 102] = [
    0.37, 0.32, 1.34, 0.90, 0.82, 0.77, 0.75, 0.73, 0.71, 0.69, 1.54, 1.30, 1.18, 1.11, 1.06, 1.02,
    0.99, 0.97, 1.96, 1.74, 1.44, 1.36, 1.25, 1.27, 1.39, 1.25, 1.26, 1.21, 1.38, 1.31, 1.26, 1.22,
    1.19, 1.16, 1.14, 1.10, 2.11, 1.92, 1.62, 1.48, 1.37, 1.45, 1.56, 1.26, 1.35, 1.31, 1.53, 1.48,
    1.44, 1.41, 1.38, 1.35, 1.33, 1.30, 2.25, 1.98, 1.69, 1.00, 1.00, 1.00, 1.00, 1.00, 1.00, 1.00,
    1.00, 1.00, 1.00, 1.00, 1.00, 1.00, 1.60, 1.50, 1.38, 1.46, 1.59, 1.28, 1.37, 1.28, 1.44, 1.49,
    1.48, 1.47, 1.46, 0.0, 0.0, 1.45, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 2.00, 0.0, 0.0, 0.0, 0.0, 0.0,
    0.0, 2.00, 2.00, 2.00,
];

/// Where the C≡C term starts to fall, and where it is gone (Å).
const TRIPLE_FULL: f64 = 1.21;
const TRIPLE_GONE: f64 = 1.33;

/// Longest distance (Bohr) at which two atoms can be ligands of each other: caesium with
/// caesium, `1.1 · 2 · 2.25 Å`.
pub const REACH: f64 = 1.1 * 2.0 * 2.25 / BOHR_TO_ANGSTROM;

fn radius(z: u8) -> f64 {
    (z as usize)
        .checked_sub(1)
        .and_then(|i| COVALENT_RADIUS.get(i))
        .copied()
        .unwrap_or(0.0)
}

/// Covalent radius in Bohr; zero for an element MOPAC gives none.
pub(crate) fn covalent_radius(z: u8) -> f64 {
    radius(z) / BOHR_TO_ANGSTROM
}

/// The elements that MOPAC bonds to nothing (`is_metal` in `atomradii_C.F90`).
fn is_ionic(z: u8) -> bool {
    matches!(z, 3 | 11 | 12 | 19 | 20 | 37 | 38 | 55 | 56)
}

/// The distance (Bohr) below which MOPAC calls two atoms bonded.
fn bond_limit(za: u8, zb: u8) -> f64 {
    if is_ionic(za) || is_ionic(zb) {
        return 0.0;
    }
    let (ra, rb) = (radius(za), radius(zb));
    if ra == 0.0 || rb == 0.0 {
        return 0.0;
    }
    let safety = match (za.min(zb), za.max(zb)) {
        (1, 6) => 1.25,
        (5, 7) => 1.0,
        (6, 6) | (6, 7) | (16, 16) => 1.2,
        _ => 1.1,
    };
    safety * (ra + rb) / BOHR_TO_ANGSTROM
}

/// One C≡C pair.
#[derive(Clone, Copy, Debug)]
pub struct TripleTerm {
    pub i: usize,
    pub j: usize,
    pub shift: [f64; 3],
}

impl TripleTerm {
    pub fn atoms(&self) -> [usize; 2] {
        [self.i, self.j]
    }
}

/// One nitrogen with three ligands, each `(atom, lattice shift)`.
#[derive(Clone, Copy, Debug)]
pub struct PlanarNTerm {
    pub n: usize,
    pub ligands: [(usize, [f64; 3]); 3],
}

impl PlanarNTerm {
    pub fn atoms(&self) -> [usize; 4] {
        let l = &self.ligands;
        [self.n, l[0].0, l[1].0, l[2].0]
    }
}

/// The carbon pairs close enough to carry the triple-bond term.
pub fn triple_terms(numbers: &[u8], nb: &CorrectionNeighbors) -> Vec<TripleTerm> {
    nb.short_range
        .pairs()
        .iter()
        .filter(|p| numbers[p.i] == 6 && numbers[p.j] == 6 && p.r * BOHR_TO_ANGSTROM < TRIPLE_GONE)
        .map(|p| TripleTerm {
            i: p.i,
            j: p.j,
            shift: p.shift,
        })
        .collect()
}

/// The nitrogen atoms with exactly three ligands, fewer than two of them hydrogen.
pub fn planar_n_terms(
    numbers: &[u8],
    positions: &[[f64; 3]],
    nb: &CorrectionNeighbors,
) -> Vec<PlanarNTerm> {
    let mut out = Vec::new();
    for (n, &z) in numbers.iter().enumerate() {
        if z != 7 {
            continue;
        }
        let ligands: Vec<(usize, [f64; 3])> = nb
            .short_range
            .neighbors_of(n)
            .iter()
            .filter(|(j, shift)| {
                let d2: f64 = (0..3)
                    .map(|k| (positions[*j][k] + shift[k] - positions[n][k]).powi(2))
                    .sum();
                d2.sqrt() < bond_limit(7, numbers[*j])
            })
            .copied()
            .collect();
        let hydrogens = ligands.iter().filter(|l| numbers[l.0] == 1).count();
        if let ([a, b, c], true) = (ligands.as_slice(), hydrogens < 2) {
            out.push(PlanarNTerm {
                n,
                ligands: [*a, *b, *c],
            });
        }
    }
    out
}

fn separation<S: Scalar>(a: &[S; 3], b: &[S; 3], shift: &[f64; 3]) -> [S; 3] {
    [
        b[0] + S::cst(shift[0]) - a[0],
        b[1] + S::cst(shift[1]) - a[1],
        b[2] + S::cst(shift[2]) - a[2],
    ]
}

fn dot<S: Scalar>(a: &[S; 3], b: &[S; 3]) -> S {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

/// Energy of one C≡C pair (kcal/mol).
pub fn triple_term_energy_g<S: Scalar>(pos: &[[S; 3]], t: &TripleTerm) -> S {
    let d = separation(&pos[t.i], &pos[t.j], &t.shift);
    let r = dot(&d, &d).sqrt() * S::cst(BOHR_TO_ANGSTROM);
    if r.val() < TRIPLE_FULL {
        return S::cst(12.0);
    }
    if r.val() >= TRIPLE_GONE {
        return S::cst(0.0);
    }
    let x = (r - S::cst(TRIPLE_FULL)) * S::cst(1.0 / (TRIPLE_GONE - TRIPLE_FULL));
    let (x2, c) = (x * x, |v: f64| S::cst(v));
    let x3 = x2 * x;
    let step = c(1.0) + x3 * (c(-10.0) + x * c(15.0) + x2 * c(-6.0));
    let extra = (c(-5.0) + x * c(25.0)) * x3 * (c(1.0) - x * c(3.0) + x2 * c(3.0) - x3);
    (step + extra) * c(12.0)
}

/// Energy of one three-ligand nitrogen (kcal/mol).
pub fn planar_n_term_energy_g<S: Scalar>(pos: &[[S; 3]], t: &PlanarNTerm) -> S {
    let d: Vec<[S; 3]> = t
        .ligands
        .iter()
        .map(|(j, shift)| separation(&pos[t.n], &pos[*j], shift))
        .collect();
    let angle = |a: &[S; 3], b: &[S; 3]| {
        super::h4::clamp_unit(dot(a, b) / (dot(a, a) * dot(b, b)).sqrt()).acos()
    };
    let sum = angle(&d[0], &d[1]) + angle(&d[0], &d[2]) + angle(&d[1], &d[2]);
    let short = S::cst(2.0 * std::f64::consts::PI) - sum;
    (short * S::cst(-10.0)).exp() * S::cst(-0.5)
}

/// Both corrections (eV).
pub fn heat_energy_g<S: Scalar>(numbers: &[u8], pos: &[[S; 3]], nb: &CorrectionNeighbors) -> S {
    let values: Vec<[f64; 3]> = pos
        .iter()
        .map(|p| [p[0].val(), p[1].val(), p[2].val()])
        .collect();
    let mut e = S::cst(0.0);
    for t in &triple_terms(numbers, nb) {
        e = e + triple_term_energy_g(pos, t);
    }
    for t in &planar_n_terms(numbers, &values, nb) {
        e = e + planar_n_term_energy_g(pos, t);
    }
    e * S::cst(crate::constants::KCAL_TO_EV)
}
