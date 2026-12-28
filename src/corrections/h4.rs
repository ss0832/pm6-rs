// SPDX-License-Identifier: GPL-3.0-or-later

//! H4 hydrogen-bond correction (the "H4" of PM6-D3H4) and the accompanying
//! H–H repulsion, ported verbatim from MOPAC v23.2.5
//! `corrections/H_bonds4.F90` and `Hydrogen_bond_corrections.F90`
//! (Řezáč & Hobza).
//!
//! For each O/N···H–O/N contact the correction is
//! `E = e_para · e_radial(R_DA) · e_angular(∠D–H–A) · e_bond_switch
//!      · e_scale_water · e_scale_NR4+ · e_scale_COO⁻`, summed in kcal/mol.
//! The donor D is the O/N nearer the bridging hydrogen; a triple is counted
//! only when that donor–H bond is covalent (< 1.15 Å), matching MOPAC's
//! `all_h_bonds`/`connected` selection. The water- and charged-group scaling
//! factors use the distance-based covalent-valence measure
//! `cvalence_contribution` (MOPAC `cvalence_contribution`, covalent radii
//! from `radii_C`). The separate H–H repulsion [`hh_rep_energy`]
//! (MOPAC `energy_corr_hh_rep`/`poly`) is added for the D3H4 family.
//!
//! PROVENANCE: J. Řezáč, P. Hobza, *J. Chem. Theory Comput.* **8**, 141 (2012);
//! via MOPAC (Apache-2.0). See THIRD_PARTY_NOTICES.md.

use super::{CorrectionCutoffs, CorrectionNeighbors};
use crate::constants::{BOHR_TO_ANGSTROM, KCAL_TO_EV};
use crate::dual::Scalar;
use crate::neighbors::NeighborList;
use crate::system::Molecule;
use std::f64::consts::PI;

/// One atom in one periodic image: the atom index plus the Cartesian lattice
/// shift (Bohr) that places it. `[0, 0, 0]` is the home cell, and the only case
/// that arises for a molecule.
///
/// H4 is a *three*-body term whose donor, hydrogen and acceptor can each sit in
/// a different image, and whose scaling factors count covalent neighbours of
/// those atoms — which may be in yet other images. Carrying the shift
/// explicitly is what keeps a hydrogen bond across a cell boundary identical to
/// the same bond inside a supercell.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Instance {
    pub index: usize,
    pub shift: [f64; 3],
}

impl Instance {
    #[inline]
    pub(crate) fn home(index: usize) -> Self {
        Self {
            index,
            shift: [0.0; 3],
        }
    }
    /// Position of this instance for a generic scalar geometry.
    #[inline]
    fn position<S: Scalar>(&self, pos: &[[S; 3]]) -> [S; 3] {
        [
            pos[self.index][0] + self.shift[0],
            pos[self.index][1] + self.shift[1],
            pos[self.index][2] + self.shift[2],
        ]
    }
    /// Compose this instance's shift onto a relative shift.
    #[inline]
    fn offset(&self, rel: [f64; 3]) -> [f64; 3] {
        [
            self.shift[0] + rel[0],
            self.shift[1] + rel[1],
            self.shift[2] + rel[2],
        ]
    }
}

/// Every atom within the neighbour cutoff of `anchor`, as instances in
/// `anchor`'s frame.
fn neighbors_of_instance(list: &NeighborList, anchor: Instance) -> Vec<Instance> {
    list.neighbors_of(anchor.index)
        .iter()
        .map(|&(k, rel)| Instance {
            index: k,
            shift: anchor.offset(rel),
        })
        .collect()
}

/// Distance (Å) between two instances, generic.
#[inline]
fn inst_dist_ang<S: Scalar>(pos: &[[S; 3]], a: Instance, b: Instance) -> S {
    let (pa, pb) = (a.position(pos), b.position(pos));
    let (dx, dy, dz) = (pb[0] - pa[0], pb[1] - pa[1], pb[2] - pa[2]);
    (dx * dx + dy * dy + dz * dz).sqrt() * BOHR_TO_ANGSTROM
}

/// `1 − S₇(x)` where `S₇` is the C² 7th-order smoothstep
/// `35x⁴ − 84x⁵ + 70x⁶ − 20x⁷` (0 at `x = 0`, 1 at `x = 1`, with vanishing first
/// *and* second derivatives at both ends).
///
/// The term order is fixed to match the transcription in `H_bonds4.F90` so the
/// MOPAC path stays bit-identical; the H4 model uses this shape for the
/// covalent-valence switch, the bond switch, and (under [`H4Smoothing::C2`]) the
/// covalent-gate taper.
#[inline]
fn one_minus_smoothstep7<S: Scalar>(x: S) -> S {
    -(x.powi(7) * -20.0 + x.powi(6) * 70.0 + x.powi(5) * -84.0 + x.powi(4) * 35.0) + 1.0
}

/// How the H4 model's hard **selection gate** on the donor–hydrogen distance is applied.
///
/// A donor–H–acceptor triple counts only while the donor–H bond is covalent
/// (`rDH < RAH = 1.15 Å`). MOPAC applies that as a hard test, so the whole
/// triple's energy vanishes the instant `rDH` reaches 1.15 Å. That is a genuine
/// **jump discontinuity in the potential energy surface** — measured at
/// 2.3–3.7 kcal/mol for an ammonium/water pair, a water dimer and a formic acid
/// dimer, and reproduced by MOPAC itself to three significant figures. Where the
/// energy jumps, the gradient contains a delta function and the Hessian does not
/// exist; forward-mode AD cannot see this and returns a finite, plausible, wrong
/// number.
///
/// (The model's own [`e_bond_switch`](h4_energy_g) is designed for the adjacent
/// regime `rDH > 1.15 Å` and is therefore unreachable behind the gate — dead in
/// MOPAC too, not an omission here.)
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub enum H4Smoothing {
    /// Hard gate, bit-exact with MOPAC. Correct energies; discontinuous surface.
    #[default]
    Mopac,
    /// Taper the gate to zero with `one_minus_smoothstep7` over the last
    /// `width` Å below `RAH`, making the surface C². The energy then deviates
    /// from MOPAC only inside that window, and by at most the term being
    /// switched off. Use for geometry optimization, MD, Hessians and phonons.
    C2 { width: f64 },
}

impl H4Smoothing {
    /// Width (Å) of the taper window below `RAH`; 0 for the hard gate.
    pub fn width(self) -> f64 {
        match self {
            Self::Mopac => 0.0,
            Self::C2 { width } => width.max(0.0),
        }
    }
}

/// Default taper width (Å). Narrow enough that equilibrium hydrogen bonds
/// (`rDH ≈ 0.96–1.05 Å`) are untouched, wide enough to resolve the step on any
/// practical optimizer or MD step.
pub const DEFAULT_H4_TAPER: f64 = 0.05;

/// Clamp a cosine to `[-1, 1]` (roundoff guard) while preserving derivatives inside the range.
#[inline]
pub(super) fn clamp_unit<S: Scalar>(c: S) -> S {
    if c.val() >= 1.0 {
        S::cst(1.0)
    } else if c.val() <= -1.0 {
        S::cst(-1.0)
    } else {
        c
    }
}

/// `(1 − |target − cv|)` clamped at 0 — the charged-group valence membership factor.
#[inline]
fn f_dev<S: Scalar>(cv: S, target: f64) -> S {
    let dev = (cv - target).abs();
    if dev.val() < 1.0 {
        S::cst(1.0) - dev
    } else {
        S::cst(0.0)
    }
}

const PARA_OH_O: f64 = 2.32;
const PARA_OH_N: f64 = 3.10;
const PARA_NH_O: f64 = 1.07;
const PARA_NH_N: f64 = 2.01;

// Charged-/water-group multipliers (MOPAC H_bonds4.F90:52).
const MULTIPLIER_WH_O: f64 = 0.42;
const MULTIPLIER_NH4: f64 = 3.61;
const MULTIPLIER_COO: f64 = 1.41;

/// Donor–hydrogen covalent-bond cutoff (Å) used to select H-bond triples
/// (MOPAC `all_h_bonds`, `RAH = 1.15` for D3H4/D3H4X). This is the location of
/// the discontinuity described in [`H4Smoothing`].
pub const RAH: f64 = 1.15;
/// Donor–acceptor cutoff (Å); `e_radial` has its minimum at 5.5 Å.
const CUTOFF_DA: f64 = 5.5;

/// Two translations (Bohr) closer than this are one: far above rounding, far below a lattice vector.
const SAME_TRANSLATION: f64 = 1.0e-6;

/// Covalent radii (Å), elements 1..=118 — MOPAC `radii_C::covalent_radii`
/// (H_bonds4.F90:18). Used only by [`cvalence_contribution`].
const COVALENT_RADII: [f64; 118] = [
    0.37, 0.32, 1.34, 0.90, 0.82, 0.77, 0.75, 0.73, 0.71, 0.69, 1.54, 1.30, 1.18, 1.11, 1.06, 1.02,
    0.99, 0.97, 1.96, 1.74, 1.44, 1.36, 1.25, 1.27, 1.39, 1.25, 1.26, 1.21, 1.38, 1.31, 1.26, 1.22,
    1.19, 1.16, 1.14, 1.10, 2.11, 1.92, 1.62, 1.48, 1.37, 1.45, 1.56, 1.26, 1.35, 1.31, 1.53, 1.48,
    1.44, 1.41, 1.38, 1.35, 1.33, 1.30, 2.25, 1.98, 1.69, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
    0.0, 0.0, 0.0, 0.0, 1.60, 1.50, 1.38, 1.46, 1.59, 1.28, 1.37, 1.28, 1.44, 1.49, 0.0, 0.0, 1.46,
    0.0, 0.0, 1.45, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
    0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
];

#[inline]
fn covalent_radius(z: u8) -> f64 {
    COVALENT_RADII
        .get((z as usize).wrapping_sub(1))
        .copied()
        .unwrap_or(0.0)
}

/// Radial term (7th-order polynomial in the donor–acceptor distance, Å), generic.
fn e_radial_g<S: Scalar>(rda: S) -> S {
    rda.powi(7) * -0.003_034_074_074_073_135
        + rda.powi(6) * 0.073_576_296_296_270_92
        + rda.powi(5) * -0.700_871_111_110_828
        + rda.powi(4) * 3.253_096_296_294_617_5
        + rda.powi(3) * -7.206_874_074_068_388
        + rda.powi(2) * 5.317_546_666_655_722
        + rda * 3.407_360_000_011_028
        - 4.685_120_000_004_504
}

/// Angular term for the D–H–A angle `theta` (radians). `angle = π − theta`. Generic.
fn e_angular_g<S: Scalar>(angle: S) -> S {
    let a = angle * (1.0 / (PI / 2.0));
    let x = a.powi(7) * -20.0 + a.powi(6) * 70.0 + a.powi(5) * -84.0 + a.powi(4) * 35.0;
    -(x * x) + 1.0
}

/// Coefficient for a donor/acceptor element pair (O=8, N=7); 0 otherwise.
fn e_para(donor_z: u8, acceptor_z: u8) -> f64 {
    match (donor_z, acceptor_z) {
        (8, 8) => PARA_OH_O,
        (8, 7) => PARA_OH_N,
        (7, 8) => PARA_NH_O,
        (7, 7) => PARA_NH_N,
        _ => 0.0,
    }
}

/// Covalent-valence contribution of the `a–b` contact (MOPAC `cvalence_contribution`): 1 inside
/// the covalent-radii sum `r0`, smoothly switching to 0 at `r1 = 1.6·r0` via the C² 7th-order
/// switch. Generic over the scalar.
fn cvalence_contribution_g<S: Scalar>(
    numbers: &[u8],
    pos: &[[S; 3]],
    a: Instance,
    b: Instance,
) -> S {
    let r0 = covalent_radius(numbers[a.index]) + covalent_radius(numbers[b.index]);
    let r1 = r0 * 1.6;
    let r = inst_dist_ang(pos, a, b);
    let rv = r.val();
    if rv == 0.0 || rv >= r1 {
        S::cst(0.0)
    } else if rv <= r0 {
        S::cst(1.0)
    } else {
        one_minus_smoothstep7((r - r0) / (r1 - r0))
    }
}

/// H4 hydrogen-bond correction energy (eV), f64 entry point (MOPAC gate).
pub fn h4_energy(mol: &Molecule) -> f64 {
    let (numbers, pos) = super::geometry_f64(mol);
    let nb = CorrectionNeighbors::from_triples(&pos, None, CorrectionCutoffs::default());
    h4_energy_g::<f64>(&numbers, &pos, &nb)
}

/// H4 hydrogen-bond correction energy (eV), generic over the scalar, with the
/// bit-exact MOPAC selection gate.
pub fn h4_energy_g<S: Scalar>(numbers: &[u8], pos: &[[S; 3]], nb: &CorrectionNeighbors) -> S {
    h4_energy_smoothed_g(numbers, pos, H4Smoothing::Mopac, nb)
}

/// Smallest signed margin (Å) to the H4 covalent gate over every donor–H–acceptor
/// triple that is otherwise in range: `RAH − rDH`.
///
/// A value near zero means the geometry sits on the discontinuity described in
/// [`H4Smoothing`], where the gradient and Hessian of the `Mopac` gate are not
/// merely inaccurate but undefined. `f64::INFINITY` when no triple is in range.
pub fn h4_gate_margin(numbers: &[u8], pos: &[[f64; 3]]) -> f64 {
    let nb = CorrectionNeighbors::from_triples(pos, None, CorrectionCutoffs::default());
    h4_gate_margin_nb(numbers, pos, &nb)
}

/// [`h4_gate_margin`] with a prebuilt (optionally periodic) topology.
pub fn h4_gate_margin_nb(numbers: &[u8], pos: &[[f64; 3]], nb: &CorrectionNeighbors) -> f64 {
    let is_don_acc = |z: u8| z == 7 || z == 8;
    let list = &nb.short_range;
    let mut margin = f64::INFINITY;
    for pair in list.pairs() {
        if !is_don_acc(numbers[pair.i]) || !is_don_acc(numbers[pair.j]) {
            continue;
        }
        let inst_i = Instance::home(pair.i);
        let inst_j = Instance {
            index: pair.j,
            shift: pair.shift,
        };
        if inst_dist_ang(pos, inst_i, inst_j) >= CUTOFF_DA {
            continue;
        }
        let mut candidates = neighbors_of_instance(list, inst_i);
        candidates.extend(neighbors_of_instance(list, inst_j));
        for inst_h in candidates.into_iter().filter(|k| numbers[k.index] == 1) {
            let rih = inst_dist_ang(pos, inst_i, inst_h);
            let rjh = inst_dist_ang(pos, inst_j, inst_h);
            let (donor, acceptor) = if rih < rjh {
                (inst_i, inst_j)
            } else {
                (inst_j, inst_i)
            };
            if e_para(numbers[donor.index], numbers[acceptor.index]) == 0.0 {
                continue;
            }
            margin = margin.min(RAH - rih.min(rjh));
        }
    }
    margin
}

/// H4 hydrogen-bond correction energy (eV), generic over the scalar, with an
/// explicit [`H4Smoothing`] policy for the covalent selection gate.
/// The carboxylate chain `e_scale_charged_acceptor_g` searches out: the acceptor's nearest
/// bonded carbon, that carbon's second oxygen, and both of their covalent neighbours.
///
/// Resolved once at enumeration because it is a *search* — `cc` is the nearest bonded carbon
/// and `o2` the nearest bonded oxygen that is not `o1` — and repeating it inside a
/// differentiated evaluation would mean carrying the neighbour list there.
#[derive(Clone, Debug)]
pub(crate) struct CooChain {
    pub cc: Instance,
    pub cc_cov: Vec<Instance>,
    pub o2: Instance,
    pub o2_cov: Vec<Instance>,
}

/// One H4 hydrogen bond, with every topological and branch decision already resolved.
///
/// The point of resolving them is that the term then depends on **its own atoms only** — the
/// donor, acceptor and bridging hydrogen plus their covalent neighbourhoods — so the Hessian
/// can differentiate it over that handful of coordinates and scatter the result, rather than
/// differentiating the whole correction energy once per atom pair.
///
/// Every decision here is already made from `.val()` in the evaluation path, and seeding a
/// `Dual2` does not change a value, so resolving them at the reference geometry reproduces
/// exactly the choices the old inline code made.
#[derive(Clone, Debug)]
pub(crate) struct H4Term {
    /// The stored pair, in the order the neighbour list recorded it: `rda` is measured across
    /// it, and swapping the two would change the last bits of the distance.
    pub inst_i: Instance,
    pub inst_j: Instance,
    pub hydrogen: Instance,
    pub donor: Instance,
    pub acceptor: Instance,
    /// `e_para(donor, acceptor)`, a constant of the two elements.
    pub ep: f64,
    /// Covalent neighbours of the donor — everything `e_scale_water_g` and
    /// `e_scale_charged_donor_g` can see.
    pub donor_cov: Vec<Instance>,
    /// Covalent neighbours of the acceptor, for `e_scale_charged_acceptor_g`'s `cv_o1`.
    pub acceptor_cov: Vec<Instance>,
    /// Present only when the acceptor really is a carboxylate oxygen.
    pub coo: Option<CooChain>,
}

impl H4Term {
    /// Every atom this term's energy depends on.
    ///
    /// The Hessian differentiates over exactly these, so the set must be a **superset** of the
    /// true dependency — an extra atom only costs evaluations, a missing one is silently wrong.
    /// `tests/correction_term_hessian.rs` checks it directly by displacing an atom outside the
    /// set and asserting the term does not move.
    pub fn atoms(&self) -> Vec<usize> {
        let mut v = vec![
            self.inst_i.index,
            self.inst_j.index,
            self.hydrogen.index,
            self.donor.index,
            self.acceptor.index,
        ];
        v.extend(self.donor_cov.iter().map(|k| k.index));
        v.extend(self.acceptor_cov.iter().map(|k| k.index));
        if let Some(c) = &self.coo {
            v.push(c.cc.index);
            v.push(c.o2.index);
            v.extend(c.cc_cov.iter().map(|k| k.index));
            v.extend(c.o2_cov.iter().map(|k| k.index));
        }
        v.sort_unstable();
        v.dedup();
        v
    }

    /// Rebuild this term with every [`Instance`] replaced by a local slot.
    ///
    /// `slot` assigns a small index to each distinct instance; the rebuilt term addresses those
    /// slots with **zero** shift, so evaluating it against a position array of instance
    /// positions gives exactly the same energy — but with each image an independent variable.
    ///
    /// That independence is the whole point. A term can involve two different images of the
    /// same home atom, and seeding the home coordinate moves both at once. That is precisely
    /// the `q = 0` derivative, and precisely wrong at any other `q`, where the two images carry
    /// different phases.
    ///
    /// The visiting order is the order [`H4Term::atoms`] lists them, so slot numbering is
    /// deterministic.
    pub(crate) fn localise<F: FnMut(Instance) -> usize>(&self, mut slot: F) -> H4Term {
        // Sequential bindings rather than one struct literal: every helper needs `slot`
        // mutably, and two closures holding it at once is what the borrow checker refuses.
        fn one<F: FnMut(Instance) -> usize>(slot: &mut F, inst: Instance) -> Instance {
            Instance {
                index: slot(inst),
                shift: [0.0; 3],
            }
        }
        fn many<F: FnMut(Instance) -> usize>(slot: &mut F, v: &[Instance]) -> Vec<Instance> {
            v.iter().map(|k| one(slot, *k)).collect()
        }
        let inst_i = one(&mut slot, self.inst_i);
        let inst_j = one(&mut slot, self.inst_j);
        let hydrogen = one(&mut slot, self.hydrogen);
        let donor = one(&mut slot, self.donor);
        let acceptor = one(&mut slot, self.acceptor);
        let donor_cov = many(&mut slot, &self.donor_cov);
        let acceptor_cov = many(&mut slot, &self.acceptor_cov);
        let coo = self.coo.as_ref().map(|c| CooChain {
            cc: one(&mut slot, c.cc),
            cc_cov: many(&mut slot, &c.cc_cov),
            o2: one(&mut slot, c.o2),
            o2_cov: many(&mut slot, &c.o2_cov),
        });
        H4Term {
            inst_i,
            inst_j,
            hydrogen,
            donor,
            acceptor,
            ep: self.ep,
            donor_cov,
            acceptor_cov,
            coo,
        }
    }
}

/// Covalent neighbours of `anchor`: those whose `cvalence_contribution_g` can be non-zero.
///
/// That contribution is **identically zero** at and beyond `r1 = 1.6 · (covalent radii sum)`,
/// which for O–H is about 1.55 Å — while the list being filtered reaches 20 Bohr. On a water
/// cluster that is roughly a hundred neighbours of which two can contribute, and the valence
/// sums were walking all of them on every evaluation. Dropping the rest is exact for the value
/// *and* for every derivative, because the contribution and its derivatives are all zero there.
fn covalent_neighbors(
    numbers: &[u8],
    pos: &[[f64; 3]],
    list: &NeighborList,
    anchor: Instance,
) -> Vec<Instance> {
    neighbors_of_instance(list, anchor)
        .into_iter()
        .filter(|k| cvalence_contribution_g::<f64>(numbers, pos, anchor, *k) != 0.0)
        .collect()
}

/// The carboxylate search of `e_scale_charged_acceptor_g`, run once.
fn coo_chain(
    numbers: &[u8],
    pos: &[[f64; 3]],
    list: &NeighborList,
    acceptor: Instance,
    acceptor_cov: &[Instance],
) -> Option<CooChain> {
    if numbers[acceptor.index] != 8 {
        return None;
    }
    // Closest bonded carbon to O1. Only covalent neighbours can qualify, since the original
    // search required `v.val() > 0.0`.
    let mut cdist = f64::INFINITY;
    let mut cc: Option<Instance> = None;
    for k in acceptor_cov {
        let d = inst_dist_ang(pos, acceptor, *k);
        if numbers[k.index] == 6 && d < cdist {
            cdist = d;
            cc = Some(*k);
        }
    }
    let cc = cc?;
    let cc_cov = covalent_neighbors(numbers, pos, list, cc);

    // Second oxygen bonded to that carbon. "Not O1" compares the *instance*: in a periodic
    // cell the second oxygen can be a different image of the same atom.
    let mut odist = f64::INFINITY;
    let mut o2: Option<Instance> = None;
    for k in &cc_cov {
        let d = inst_dist_ang(pos, cc, *k);
        let is_o1 = k.index == acceptor.index && inst_dist_ang(pos, acceptor, *k) < 1.0e-8;
        if !is_o1 && numbers[k.index] == 8 && d < odist {
            odist = d;
            o2 = Some(*k);
        }
    }
    let o2 = o2?;
    let o2_cov = covalent_neighbors(numbers, pos, list, o2);
    Some(CooChain {
        cc,
        cc_cov,
        o2,
        o2_cov,
    })
}

/// Enumerate the H4 hydrogen bonds of a geometry, in the order the pair list visits them.
///
/// Order matters: the energy is the sum of these, and preserving the order keeps it
/// bit-identical to the loop this replaced — which is what keeps the MOPAC parity at
/// `0.000000 kcal/mol` rather than merely close.
pub(crate) fn h4_terms(numbers: &[u8], pos: &[[f64; 3]], nb: &CorrectionNeighbors) -> Vec<H4Term> {
    let is_don_acc = |z: u8| z == 7 || z == 8;
    let a = BOHR_TO_ANGSTROM;
    let list = &nb.short_range;
    let mut out = Vec::new();
    for pair in list.pairs() {
        if !is_don_acc(numbers[pair.i]) || !is_don_acc(numbers[pair.j]) {
            continue;
        }
        let inst_i = Instance::home(pair.i);
        let inst_j = Instance {
            index: pair.j,
            shift: pair.shift,
        };
        if inst_dist_ang(pos, inst_i, inst_j) >= CUTOFF_DA {
            continue; // donor–acceptor beyond the correction's range
        }
        let mut candidates = neighbors_of_instance(list, inst_i);
        candidates.extend(neighbors_of_instance(list, inst_j));
        candidates.retain(|k| numbers[k.index] == 1);
        // The same hydrogen comes from both sides, and from the partner's side its translation is a
        // sum of two, which need not have the same last bits as the one translation.
        candidates.sort_unstable_by(|x, y| {
            (x.index, x.shift)
                .partial_cmp(&(y.index, y.shift))
                .unwrap_or(std::cmp::Ordering::Equal)
        });
        let mut distinct: Vec<Instance> = Vec::with_capacity(candidates.len());
        for c in candidates {
            let again =
                |d: &&Instance| (0..3).all(|k| (d.shift[k] - c.shift[k]).abs() < SAME_TRANSLATION);
            let known = distinct.iter().rev().take_while(|d| d.index == c.index);
            if known.into_iter().find(again).is_none() {
                distinct.push(c);
            }
        }

        for inst_h in distinct {
            let pi = inst_i.position(pos);
            let pj = inst_j.position(pos);
            let ph = inst_h.position(pos);
            let vih = [pi[0] - ph[0], pi[1] - ph[1], pi[2] - ph[2]];
            let vjh = [pj[0] - ph[0], pj[1] - ph[1], pj[2] - ph[2]];
            let rih = (vih[0] * vih[0] + vih[1] * vih[1] + vih[2] * vih[2]).sqrt();
            let rjh = (vjh[0] * vjh[0] + vjh[1] * vjh[1] + vjh[2] * vjh[2]).sqrt();
            if rih <= 0.0 || rjh <= 0.0 {
                continue;
            }
            let cos_dha = (vih[0] * vjh[0] + vih[1] * vjh[1] + vih[2] * vjh[2]) / (rih * rjh);
            let angle = -clamp_unit(cos_dha).acos() + PI;
            if angle >= PI / 2.0 {
                continue; // ∠D-H-A ≤ 90°: not a hydrogen bond
            }
            let (donor, acceptor, rdh) = if rih < rjh {
                (inst_i, inst_j, rih * a)
            } else {
                (inst_j, inst_i, rjh * a)
            };
            if rdh >= RAH {
                continue;
            }
            let ep = e_para(numbers[donor.index], numbers[acceptor.index]);
            if ep == 0.0 {
                continue;
            }
            let donor_cov = covalent_neighbors(numbers, pos, list, donor);
            let acceptor_cov = covalent_neighbors(numbers, pos, list, acceptor);
            let coo = coo_chain(numbers, pos, list, acceptor, &acceptor_cov);
            out.push(H4Term {
                inst_i,
                inst_j,
                hydrogen: inst_h,
                donor,
                acceptor,
                ep,
                donor_cov,
                acceptor_cov,
                coo,
            });
        }
    }
    out
}

/// One H4 term's energy, in **kcal/mol**, generic over the scalar.
///
/// Arithmetic identical to the loop body this replaced; the only difference is that the
/// covalent neighbourhoods and the carboxylate chain arrive already resolved instead of being
/// searched out of the neighbour list on every evaluation.
pub(crate) fn h4_term_energy_g<S: Scalar>(
    numbers: &[u8],
    pos: &[[S; 3]],
    t: &H4Term,
    smoothing: H4Smoothing,
) -> S {
    let a = BOHR_TO_ANGSTROM;
    let rda = inst_dist_ang(pos, t.inst_i, t.inst_j);
    let pi = t.inst_i.position(pos);
    let pj = t.inst_j.position(pos);
    let ph = t.hydrogen.position(pos);
    let vih = [pi[0] - ph[0], pi[1] - ph[1], pi[2] - ph[2]];
    let vjh = [pj[0] - ph[0], pj[1] - ph[1], pj[2] - ph[2]];
    let rih = (vih[0] * vih[0] + vih[1] * vih[1] + vih[2] * vih[2]).sqrt();
    let rjh = (vjh[0] * vjh[0] + vjh[1] * vjh[1] + vjh[2] * vjh[2]).sqrt();
    let cos_dha = (vih[0] * vjh[0] + vih[1] * vjh[1] + vih[2] * vjh[2]) / (rih * rjh);
    let angle = -clamp_unit(cos_dha).acos() + PI;
    // Donor/acceptor were fixed at enumeration; recomputing which is nearer would be the same
    // comparison on the same values, but reading the stored choice keeps the two in step even
    // for a geometry sitting exactly on the boundary.
    let (rdh, rah) = if t.donor.index == t.inst_i.index && t.donor.shift == t.inst_i.shift {
        (rih * a, rjh * a)
    } else {
        (rjh * a, rih * a)
    };

    let taper = smoothing.width();
    let gate = if taper <= 0.0 || rdh.val() <= RAH - taper {
        S::cst(1.0)
    } else {
        one_minus_smoothstep7((rdh - (RAH - taper)) / taper)
    };
    // Proton-sharing switch. Unreachable behind the RAH gate (`rdh < RAH = 1.15` always holds
    // here) — dead in MOPAC too, and kept verbatim so the transcription stays auditable.
    let e_bond_switch = if rdh.val() > 1.15 {
        let rdhs = rdh - 1.15;
        let ravgs = rdh * 0.5 + rah * 0.5 - 1.15;
        one_minus_smoothstep7(rdhs / ravgs)
    } else {
        S::cst(1.0)
    };
    let e_sw = e_scale_water_term_g(numbers, pos, t);
    let e_chd = e_scale_charged_donor_term_g(numbers, pos, t);
    let e_cha = e_scale_charged_acceptor_term_g(numbers, pos, t);
    e_radial_g(rda) * e_angular_g(angle) * e_bond_switch * e_sw * e_chd * e_cha * gate * t.ep
}

/// [`e_scale_water_g`] over a term's resolved donor neighbourhood.
fn e_scale_water_term_g<S: Scalar>(numbers: &[u8], pos: &[[S; 3]], t: &H4Term) -> S {
    if numbers[t.donor.index] != 8 || numbers[t.acceptor.index] != 8 {
        return S::cst(1.0);
    }
    let mut hydrogens = S::cst(0.0);
    let mut others = S::cst(0.0);
    for k in &t.donor_cov {
        let c = cvalence_contribution_g(numbers, pos, t.donor, *k);
        if numbers[k.index] == 1 {
            hydrogens = hydrogens + c;
        } else {
            others = others + c;
        }
    }
    if hydrogens.val() < 1.0 {
        return S::cst(1.0);
    }
    let slope = MULTIPLIER_WH_O - 1.0;
    let vv = hydrogens.val();
    let fv = if vv > 1.0 && vv <= 2.0 {
        hydrogens - 1.0
    } else if vv > 2.0 && vv < 3.0 {
        -hydrogens + 3.0
    } else {
        S::cst(0.0)
    };
    let fv2 = if (1.0 - others.val()) > 0.0 {
        -others + 1.0
    } else {
        S::cst(0.0)
    };
    fv * fv2 * slope + 1.0
}

/// [`e_scale_charged_donor_g`] over a term's resolved donor neighbourhood.
fn e_scale_charged_donor_term_g<S: Scalar>(numbers: &[u8], pos: &[[S; 3]], t: &H4Term) -> S {
    if numbers[t.donor.index] != 7 {
        return S::cst(1.0);
    }
    let v = t.donor_cov.iter().fold(S::cst(0.0), |acc, k| {
        acc + cvalence_contribution_g(numbers, pos, t.donor, *k)
    });
    let vv = if v.val() > 3.0 { v - 3.0 } else { S::cst(0.0) };
    vv * (MULTIPLIER_NH4 - 1.0) + 1.0
}

/// [`e_scale_charged_acceptor_g`] over a term's resolved carboxylate chain.
fn e_scale_charged_acceptor_term_g<S: Scalar>(numbers: &[u8], pos: &[[S; 3]], t: &H4Term) -> S {
    let Some(coo) = &t.coo else {
        return S::cst(1.0);
    };
    let cv_o1 = t.acceptor_cov.iter().fold(S::cst(0.0), |acc, k| {
        acc + cvalence_contribution_g(numbers, pos, t.acceptor, *k)
    });
    let cv_cc = coo.cc_cov.iter().fold(S::cst(0.0), |acc, k| {
        acc + cvalence_contribution_g(numbers, pos, coo.cc, *k)
    });
    let cv_o2 = coo.o2_cov.iter().fold(S::cst(0.0), |acc, k| {
        acc + cvalence_contribution_g(numbers, pos, coo.o2, *k)
    });
    let f_o1 = f_dev(cv_o1, 1.0);
    let f_o2 = f_dev(cv_o2, 1.0);
    let f_cc = f_dev(cv_cc, 3.0);
    f_o1 * f_o2 * f_cc * (MULTIPLIER_COO - 1.0) + 1.0
}

/// H4 hydrogen-bond correction energy (eV), generic over the scalar, with an
/// explicit [`H4Smoothing`] policy for the covalent selection gate.
pub fn h4_energy_smoothed_g<S: Scalar>(
    numbers: &[u8],
    pos: &[[S; 3]],
    smoothing: H4Smoothing,
    nb: &CorrectionNeighbors,
) -> S {
    let p0: Vec<[f64; 3]> = pos
        .iter()
        .map(|q| [q[0].val(), q[1].val(), q[2].val()])
        .collect();
    let mut sum_kcal = S::cst(0.0);
    for t in &h4_terms(numbers, &p0, nb) {
        sum_kcal = sum_kcal + h4_term_energy_g(numbers, pos, t, smoothing);
    }
    sum_kcal * KCAL_TO_EV
}

/// H–H repulsion `poly(r)` (kcal/mol) for two hydrogens `r` Å apart (MOPAC `poly`), generic.
fn poly_hh_g<S: Scalar>(r: S) -> S {
    let rv = r.val();
    if rv <= 1.0 {
        S::cst(25.462_936_031_476_93)
    } else if rv < 1.5 {
        r.powi(5) * -2_714.952_351_603_469_7
            + r.powi(4) * 17_103.650_110_591_705
            + r.powi(3) * -42_511.857_982_217_96
            + r.powi(2) * 52_063.196_799_138_34
            + r * -31_430.658_335_972_29
            + 7_516.084_696_095_14
    } else {
        (r.powf(1.729_05) * -1.539_65).exp() * 118.7326
    }
}

/// H–H repulsion energy (eV) summed over all hydrogen pairs (MOPAC `energy_corr_hh_rep`),
/// f64 entry point. Added for the PM6-D3H4 family.
pub fn hh_rep_energy(mol: &Molecule) -> f64 {
    let (numbers, pos) = super::geometry_f64(mol);
    let nb = CorrectionNeighbors::from_triples(&pos, None, CorrectionCutoffs::default());
    hh_rep_energy_g::<f64>(&numbers, &pos, &nb)
}

/// Generic (over the scalar) H–H repulsion energy (eV).
///
/// `poly` decays exponentially beyond 1.5 Å, so the short-range list captures it
/// exactly; the image-aware pairs make this a lattice sum for a periodic system.
pub fn hh_rep_energy_g<S: Scalar>(numbers: &[u8], pos: &[[S; 3]], nb: &CorrectionNeighbors) -> S {
    let mut sum_kcal = S::cst(0.0);
    for t in &hh_rep_terms(numbers, nb) {
        sum_kcal = sum_kcal + hh_rep_term_energy_g(pos, t);
    }
    sum_kcal * KCAL_TO_EV
}

/// One H–H repulsion contact: a pair term, so its atom set is the pair.
#[derive(Clone, Copy, Debug)]
pub struct HhRepTerm {
    pub i: usize,
    pub j: usize,
    pub shift: [f64; 3],
}

impl HhRepTerm {
    pub fn atoms(&self) -> [usize; 2] {
        [self.i, self.j]
    }
}

/// Enumerate the hydrogen–hydrogen contacts, in pair-list order.
pub fn hh_rep_terms(numbers: &[u8], nb: &CorrectionNeighbors) -> Vec<HhRepTerm> {
    nb.short_range
        .pairs()
        .iter()
        .filter(|p| numbers[p.i] == 1 && numbers[p.j] == 1)
        .map(|p| HhRepTerm {
            i: p.i,
            j: p.j,
            shift: p.shift,
        })
        .collect()
}

/// One H–H term's energy, in **kcal/mol**, generic over the scalar.
pub fn hh_rep_term_energy_g<S: Scalar>(pos: &[[S; 3]], t: &HhRepTerm) -> S {
    let d = [
        pos[t.j][0] + t.shift[0] - pos[t.i][0],
        pos[t.j][1] + t.shift[1] - pos[t.i][1],
        pos[t.j][2] + t.shift[2] - pos[t.i][2],
    ];
    let r = (d[0] * d[0] + d[1] * d[1] + d[2] * d[2]).sqrt() * BOHR_TO_ANGSTROM;
    poly_hh_g(r)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn no_hbond_no_correction() {
        let mol = Molecule::from_xyz_str("2\nn2\nN 0 0 0\nN 0 0 1.1\n", 0.0).unwrap();
        // Two N with no bridging H → 0.
        assert_eq!(h4_energy(&mol), 0.0);
    }

    #[test]
    fn water_dimer_is_attractive() {
        // Linear-ish water dimer O–H···O.
        let mol = Molecule::from_xyz_str(
            "6\nwater dimer\nO 0.0 0.0 0.0\nH 0.0 0.0 0.96\nH 0.93 0.0 -0.24\nO 0.0 0.0 2.90\nH 0.0 0.76 3.15\nH 0.0 -0.76 3.15\n",
            0.0,
        )
        .unwrap();
        let e = h4_energy(&mol);
        assert!(e < 0.0, "water dimer H4 energy {e} eV should be attractive");
    }

    #[test]
    fn hh_repulsion_is_positive() {
        // Two hydrogens 1.2 Å apart repel.
        let mol = Molecule::from_xyz_str("2\nh2\nH 0 0 0\nH 0 0 1.2\n", 0.0).unwrap();
        assert!(hh_rep_energy(&mol) > 0.0);
    }

    /// A term's declared atom set really is everything it depends on.
    ///
    /// This is the assumption the per-term Hessian rests on: it differentiates over
    /// `H4Term::atoms()` and nothing else, so an atom missing from that list would contribute
    /// silently-zero second derivatives instead of its real ones. The integration gate in
    /// `tests/correction_term_hessian.rs` would catch it too, but only where a fixture happens
    /// to expose that pair — this checks the claim directly, by moving every atom that is
    /// *supposed* to be irrelevant and demanding the term does not notice.
    #[test]
    fn a_term_depends_on_exactly_the_atoms_it_declares() {
        // Two waters and an acetate: enough atoms outside any one hydrogen bond for the check
        // to have something to move, and the carboxylate chain is live so `atoms()` has to
        // reach past the immediate neighbours.
        let mol = Molecule::from_xyz_str(
            "13\nacetate + 2 water\n\
             C  0.000  0.000  0.000\nO  1.250  0.180  0.000\nO -0.700  1.050  0.000\n\
             C -0.750 -1.320  0.000\nH -1.400 -1.400  0.880\nH -1.400 -1.400 -0.880\n\
             H -0.080 -2.180  0.000\n\
             O  3.050  1.600  0.300\nH  2.150  1.350  0.150\nH  3.500  0.900  0.800\n\
             O -2.600  2.400 -0.500\nH -1.800  1.900 -0.300\nH -3.200  2.000 -1.150\n",
            0.0,
        )
        .unwrap();
        let (numbers, pos) = super::super::geometry_f64(&mol);
        let nb = CorrectionNeighbors::from_triples(&pos, None, CorrectionCutoffs::default());
        let terms = h4_terms(&numbers, &pos, &nb);
        assert!(
            !terms.is_empty(),
            "the fixture produced no H4 terms to check"
        );

        for (n, t) in terms.iter().enumerate() {
            let atoms = t.atoms();
            let reference = h4_term_energy_g::<f64>(&numbers, &pos, t, H4Smoothing::default());
            for outside in 0..numbers.len() {
                if atoms.contains(&outside) {
                    continue;
                }
                // A displacement far larger than any tolerance, so a real dependency shows.
                let mut moved = pos.clone();
                moved[outside][0] += 0.37;
                moved[outside][1] -= 0.21;
                moved[outside][2] += 0.14;
                let e = h4_term_energy_g::<f64>(&numbers, &moved, t, H4Smoothing::default());
                assert_eq!(
                    e, reference,
                    "term {n} moved when atom {outside} did, but {outside} is not in its \
                     declared set {atoms:?} — the per-term Hessian would miss that coupling"
                );
            }
        }
    }
}
