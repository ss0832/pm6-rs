// SPDX-License-Identifier: GPL-3.0-or-later

//! Halogen-bond correction (the "X" of PM6-D3H4X), ported from MOPAC v23.2.5
//! `corrections/disp_DnX.F90`.
//!
//! `E_X = Σ_{X, A} a_X[X,A]·exp(b_X[X,A]·R_XA)` over halogen atoms
//! `X ∈ {Cl, Br, I}` and acceptor atoms `A ∈ {N, O, S}` (Å, kcal/mol).
//!
//! PROVENANCE: J. Řezáč, P. Hobza, *Chem. Phys. Lett.* **506**, 286 (2011) for the form;
//! P. S. Brahmkshatriya et al., *Curr. Comput.-Aided Drug Des.* **9**, 118 (2013), table 2, for the
//! parameters, via MOPAC (Apache-2.0). See THIRD_PARTY_NOTICES.md.

use super::{CorrectionCutoffs, CorrectionNeighbors};
use crate::constants::{BOHR_TO_ANGSTROM, KCAL_TO_EV};
use crate::dual::Scalar;
use crate::system::Molecule;

/// Halogen index (Cl=0, Br=1, I=2) or `None`.
fn halogen_index(z: u8) -> Option<usize> {
    match z {
        17 => Some(0),
        35 => Some(1),
        53 => Some(2),
        _ => None,
    }
}

/// Acceptor index (N=0, O=1, S=2) or `None`.
fn acceptor_index(z: u8) -> Option<usize> {
    match z {
        7 => Some(0),
        8 => Some(1),
        16 => Some(2),
        _ => None,
    }
}

// a_X[halogen][acceptor] (kcal/mol) and b_X[halogen][acceptor] (Å⁻¹): the set of the D3H4X method,
// the `else` branch of disp_DnX.F90. The other one there belongs to PM6-DH2X. S only with I.
const A_X: [[f64; 3]; 3] = [
    [1.049e12, 1.871e9, 0.0],    // Cl - N, Cl - O, Cl - S
    [5.560e4, 2.160e4, 0.0],     // Br - N, Br - O, Br - S
    [5.237e8, 2.436e6, 1.051e6], // I - N, I - O, I - S
];
const B_X: [[f64; 3]; 3] = [
    [-9.95, -7.44, 0.0],
    [-3.04, -3.30, 0.0],
    [-6.77, -4.71, -3.82],
];

/// Halogen-bond correction energy (eV), f64 entry point.
pub fn hx_energy(mol: &Molecule) -> f64 {
    let (numbers, pos) = super::geometry_f64(mol);
    let nb = CorrectionNeighbors::from_triples(&pos, None, CorrectionCutoffs::default());
    hx_energy_g::<f64>(&numbers, &pos, &nb)
}

/// Halogen-bond correction energy (eV), generic over the scalar.
///
/// A purely exponential pair sum, so the image-aware neighbour list makes this
/// a lattice sum for a periodic system with no further machinery. Each list
/// entry is one physical interaction; the halogen/acceptor roles are tested in
/// both directions because the pair is stored once in an arbitrary order.
pub fn hx_energy_g<S: Scalar>(numbers: &[u8], pos: &[[S; 3]], nb: &CorrectionNeighbors) -> S {
    let p0: Vec<[f64; 3]> = pos
        .iter()
        .map(|q| [q[0].val(), q[1].val(), q[2].val()])
        .collect();
    let mut sum_kcal = S::cst(0.0);
    for t in &hx_terms(numbers, &p0, nb) {
        sum_kcal = sum_kcal + hx_term_energy_g(pos, t);
    }
    sum_kcal * KCAL_TO_EV
}

/// One halogen-bond contact: a pair term.
#[derive(Clone, Copy, Debug)]
pub struct HxTerm {
    pub i: usize,
    pub j: usize,
    pub shift: [f64; 3],
    pub a_x: f64,
    pub b_x: f64,
}

impl HxTerm {
    pub fn atoms(&self) -> [usize; 2] {
        [self.i, self.j]
    }
}

/// Enumerate the halogen-bond contacts, in pair-list order.
///
/// Both orientations of each stored pair are tried, as before. The halogen set `{Cl, Br, I}`
/// and the acceptor set `{N, O, S}` are disjoint, so at most one orientation can qualify and
/// no contact is counted twice.
pub fn hx_terms(numbers: &[u8], pos: &[[f64; 3]], nb: &CorrectionNeighbors) -> Vec<HxTerm> {
    let mut out = Vec::new();
    for p in nb.short_range.pairs() {
        // The stored order is arbitrary, so try i as the halogen and then j.
        for (h, acc) in [(p.i, p.j), (p.j, p.i)] {
            let (Some(x), Some(a)) = (halogen_index(numbers[h]), acceptor_index(numbers[acc]))
            else {
                continue;
            };
            let a_x = A_X[x][a];
            if a_x == 0.0 {
                continue;
            }
            let d = [
                pos[p.j][0] + p.shift[0] - pos[p.i][0],
                pos[p.j][1] + p.shift[1] - pos[p.i][1],
                pos[p.j][2] + p.shift[2] - pos[p.i][2],
            ];
            let rab = (d[0] * d[0] + d[1] * d[1] + d[2] * d[2]).sqrt() * BOHR_TO_ANGSTROM;
            if rab > 8.0 {
                continue;
            }
            out.push(HxTerm {
                i: p.i,
                j: p.j,
                shift: p.shift,
                a_x,
                b_x: B_X[x][a],
            });
        }
    }
    out
}

/// One halogen term's energy, in **kcal/mol**, generic over the scalar.
pub fn hx_term_energy_g<S: Scalar>(pos: &[[S; 3]], t: &HxTerm) -> S {
    let d = [
        pos[t.j][0] + t.shift[0] - pos[t.i][0],
        pos[t.j][1] + t.shift[1] - pos[t.i][1],
        pos[t.j][2] + t.shift[2] - pos[t.i][2],
    ];
    let rab = (d[0] * d[0] + d[1] * d[1] + d[2] * d[2]).sqrt() * BOHR_TO_ANGSTROM;
    (rab * t.b_x).exp() * t.a_x
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn no_halogen_no_correction() {
        let mol = Molecule::from_xyz_str("2\nh2\nH 0 0 0\nH 0 0 0.74\n", 0.0).unwrap();
        assert_eq!(hx_energy(&mol), 0.0);
    }

    #[test]
    fn halogen_acceptor_pair_is_small_and_finite() {
        // Cl···N at ~3 Å: a small short-range repulsive correction that
        // reshapes PM6's halogen-bond potential (a_X·exp(b_X·R), a_X > 0).
        let mol = Molecule::from_xyz_str("2\ncln\nCl 0 0 0\nN 0 0 3.0\n", 0.0).unwrap();
        let e = hx_energy(&mol);
        assert!(
            e.is_finite() && e.abs() < 0.5 && e > 0.0,
            "Cl-N X energy {e} eV"
        );
        // The correction decays with distance.
        let far = Molecule::from_xyz_str("2\ncln\nCl 0 0 0\nN 0 0 5.0\n", 0.0).unwrap();
        assert!(hx_energy(&far) < e, "X correction must decay with distance");
    }
}
