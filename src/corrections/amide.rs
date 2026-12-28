// SPDX-License-Identifier: GPL-3.0-or-later

//! MOPAC's molecular-mechanics correction to the barrier of a `CO–NH` bond. **Off by default.**
//!
//! PM6 makes the rotation about a peptide bond too easy. Unless the keyword `NOMM` is given,
//! MOPAC adds `2.5 sin² φ` kcal/mol for two dihedral angles about each such bond, `O–C–N–X` and
//! `O–C–N–H`. pm6-rs gives what MOPAC gives **with** `NOMM`, and adds this term only where
//! [`crate::scf::Pm6Options::mm_correction`] asks for it.
//!
//! Which bonds carry it is MOPAC's rule (`setup_nhco`), kept as it is, the quirks included:
//!
//! - O within 1.3 Å of C, N within 1.6 Å of C, H within 1.3 Å of N, and a further atom X, of any
//!   element, within 1.7 Å of N;
//! - each carbon counts once and each nitrogen counts once, whichever comes first in the order
//!   of the atoms. Only one of the two C–N bonds of urea has the term, and in a
//!   primary amide X is the second hydrogen.
//!
//! So where a carbon has two such nitrogens the energy depends on the order of the atoms, and it
//! jumps by up to 5 kcal/mol where a distance crosses its limit, in MOPAC as here. The term is a
//! function of the geometry alone, so gradients, Hessians, stresses, phonons and
//! divide-and-conquer all have it. In a crystal every distance and angle is taken to the
//! nearest image.

use super::CorrectionNeighbors;
use crate::constants::BOHR_TO_ANGSTROM;
use crate::dual::Scalar;

/// `htype` for PM6 (kcal/mol).
const BARRIER: f64 = 2.5;

/// An atom and the lattice shift (Bohr) of the image that is meant.
pub type Image = (usize, [f64; 3]);

/// One dihedral angle, `O–C–N–X`.
#[derive(Clone, Copy, Debug)]
pub struct AmideTerm {
    pub images: [Image; 4],
}

impl AmideTerm {
    pub fn atoms(&self) -> [usize; 4] {
        self.images.map(|i| i.0)
    }
}

/// The atoms within `limit` (Å) of `from`, in the order of their numbers, and the images of one
/// atom by distance.
fn within(
    positions: &[[f64; 3]],
    nb: &CorrectionNeighbors,
    from: usize,
    limit: f64,
    wanted: impl Fn(usize) -> bool,
) -> Vec<Image> {
    let mut near: Vec<(f64, Image)> = nb
        .short_range
        .neighbors_of(from)
        .iter()
        .filter(|(j, _)| wanted(*j))
        .map(|&(j, shift)| {
            let d2: f64 = (0..3)
                .map(|k| (positions[j][k] + shift[k] - positions[from][k]).powi(2))
                .sum();
            (d2.sqrt() * BOHR_TO_ANGSTROM, (j, shift))
        })
        .filter(|(d, _)| *d <= limit)
        .collect();
    near.sort_by(|a, b| a.1 .0.cmp(&b.1 .0).then(a.0.total_cmp(&b.0)));
    near.into_iter().map(|(_, image)| image).collect()
}

/// The dihedral angles that carry the term.
pub fn amide_terms(
    numbers: &[u8],
    positions: &[[f64; 3]],
    nb: &CorrectionNeighbors,
) -> Vec<AmideTerm> {
    let mut out = Vec::new();
    let mut taken = vec![false; numbers.len()];
    let near = |from: usize, limit: f64, wanted: &dyn Fn(usize) -> bool| {
        within(positions, nb, from, limit, wanted)
    };
    for c in (0..numbers.len()).filter(|&c| numbers[c] == 6) {
        let Some(&oxygen) = near(c, 1.3, &|j| numbers[j] == 8).first() else {
            continue;
        };
        for nitrogen in near(c, 1.6, &|j| numbers[j] == 7 && !taken[j]) {
            let (n, to_n) = nitrogen;
            // The first hydrogen, and the first other atom than that and the carbon, of which
            // another image can be the one: in `(–NH–CO–)n` with one unit to a cell it is.
            let Some(&h) = near(n, 1.3, &|j| numbers[j] == 1).first() else {
                continue;
            };
            let is_c = |(j, s): Image| j == c && (0..3).all(|k| (s[k] + to_n[k]).abs() < 1.0e-6);
            let Some(x) = near(n, 1.7, &|_| true)
                .into_iter()
                .find(|&i| i != h && !is_c(i))
            else {
                continue;
            };
            // From the nitrogen's image to that of the carbon.
            let moved = |(j, s): Image| (j, [s[0] + to_n[0], s[1] + to_n[1], s[2] + to_n[2]]);
            for end in [x, h] {
                out.push(AmideTerm {
                    images: [oxygen, (c, [0.0; 3]), nitrogen, moved(end)],
                });
            }
            taken[n] = true;
            break;
        }
    }
    out
}

/// Energy of one dihedral angle (kcal/mol).
pub fn amide_term_energy_g<S: Scalar>(pos: &[[S; 3]], t: &AmideTerm) -> S {
    let place = |(i, shift): Image| -> [S; 3] { [0, 1, 2].map(|k| pos[i][k] + S::cst(shift[k])) };
    let [o, c, n, x] = t.images.map(place);
    let minus = |a: &[S; 3], b: &[S; 3]| [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
    let dot = |a: &[S; 3], b: &[S; 3]| a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
    let cross = |a: &[S; 3], b: &[S; 3]| {
        [
            a[1] * b[2] - a[2] * b[1],
            a[2] * b[0] - a[0] * b[2],
            a[0] * b[1] - a[1] * b[0],
        ]
    };
    let axis = minus(&n, &c);
    let left = cross(&minus(&o, &c), &axis);
    let right = cross(&minus(&x, &n), &axis);
    let sizes = dot(&left, &left) * dot(&right, &right);
    // Three atoms on a line have no dihedral angle.
    if sizes.val() < 1.0e-12 {
        return S::cst(0.0);
    }
    let along = dot(&left, &right);
    (S::cst(1.0) - along * along / sizes) * S::cst(BARRIER)
}

/// The whole correction (eV).
pub fn amide_energy_g<S: Scalar>(numbers: &[u8], pos: &[[S; 3]], nb: &CorrectionNeighbors) -> S {
    let values: Vec<[f64; 3]> = pos
        .iter()
        .map(|p| [p[0].val(), p[1].val(), p[2].val()])
        .collect();
    let mut e = S::cst(0.0);
    for t in &amide_terms(numbers, &values, nb) {
        e = e + amide_term_energy_g(pos, t);
    }
    e * S::cst(crate::constants::KCAL_TO_EV)
}
