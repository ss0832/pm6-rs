// SPDX-License-Identifier: GPL-3.0-or-later

//! Grimme D3 dispersion correction (zero-damping), ported from MOPAC v23.2.5
//! `corrections/dftd3.F90` / `dftd3_bits.F90` / `copyc6.F90`.
//!
//! `E_disp = −Σ_{A<B} [ s6·C6_AB·f6/R⁶ + s8·C8_AB·f8/R⁸ ]`, with the
//! coordination-number-dependent `C6_AB` interpolated from the Grimme reference
//! table and zero-damping `f_n = 1/(1 + 6·(rs_n·R0_AB/R)^{α_n})`,
//! `C8 = 3·C6·√(Q_A Q_B)`. Distances/energies in atomic units internally.
//!
//! PROVENANCE: S. Grimme, J. Antony, S. Ehrlich, H. Krieg, *J. Chem. Phys.*
//! **132**, 154104 (2010); data/algorithm via MOPAC (Apache-2.0). See
//! THIRD_PARTY_NOTICES.md.

use super::{CorrectionCutoffs, CorrectionNeighbors};
use crate::constants::{BOHR_TO_ANGSTROM, HARTREE_TO_EV};
use crate::data_tables::{CsvTable, D3_C6_CSV, D3_R0AB_CSV, D3_RADII_CSV};
use crate::dual::Scalar;
use crate::neighbors::{NeighborList, PairImage};
use crate::system::Molecule;
use std::collections::HashMap;
use std::sync::OnceLock;

/// D3 zero-damping parameters for a PM6 variant.
#[derive(Clone, Copy, Debug)]
pub struct D3Params {
    pub s6: f64,
    pub s8: f64,
    pub rs6: f64,
    pub rs8: f64,
    pub alp6: f64,
    pub alp8: f64,
}

impl D3Params {
    /// PM6-D3H4 dispersion (`v_par6(7..10)`: s6=0.88, α=22, rs6=1.18, s8=0).
    pub fn pm6_d3h4() -> Self {
        let alp = 22.0;
        Self {
            s6: 0.88,
            s8: 0.0,
            rs6: 1.18,
            rs8: 1.0e-10,
            alp6: alp,
            alp8: alp + 2.0,
        }
    }

    /// Plain PM6-D3 dispersion (Grimme's hard-wired PM6 set).
    pub fn pm6_d3() -> Self {
        let alp = 14.0;
        Self {
            s6: 1.0,
            s8: 1.009,
            rs6: 1.560,
            rs8: 1.0,
            alp6: alp,
            alp8: alp + 2.0,
        }
    }
}

/// Static D3 reference data (parsed once from the embedded CSVs).
type C6Reference = (f64, f64, f64);
type C6Table = HashMap<(u8, u8), Vec<C6Reference>>;

struct D3Data {
    /// `c6[(iat,jat)]` = reference `(c6, cn_a, cn_b)` tuples, keyed with `iat ≥ jat`.
    c6: C6Table,
    /// Cutoff radii `r0ab` (Bohr), 94×94 (0-indexed by Z-1).
    r0ab: Vec<Vec<f64>>,
    /// Per-element `r2r4` (transformed: `sqrt(0.5·r2r4·sqrt(Z))`) and scaled `rcov`.
    r2r4: Vec<f64>,
    rcov: Vec<f64>,
    max_elem: usize,
}

fn data() -> &'static D3Data {
    static D: OnceLock<D3Data> = OnceLock::new();
    D.get_or_init(load_data)
}

#[allow(clippy::needless_range_loop)] // symmetric packed-table expansion is clearer by index
fn load_data() -> D3Data {
    const MAX: usize = 94;
    // C6 reference tuples.
    let t = CsvTable::parse(D3_C6_CSV).expect("d3_c6_reference.csv");
    let (ci, cj, cc, ca, cb) = (
        t.col("iat").unwrap(),
        t.col("jat").unwrap(),
        t.col("c6").unwrap(),
        t.col("cn_a").unwrap(),
        t.col("cn_b").unwrap(),
    );
    let mut c6 = C6Table::new();
    for row in &t.rows {
        let iat = t.f64_at(row, ci) as u8;
        let jat = t.f64_at(row, cj) as u8;
        let key = (iat.max(jat), iat.min(jat));
        let (c6v, cna, cnb) = (t.f64_at(row, cc), t.f64_at(row, ca), t.f64_at(row, cb));
        // Store with cn ordered to match the (max,min) key orientation.
        let entry = if iat >= jat {
            (c6v, cna, cnb)
        } else {
            (c6v, cnb, cna)
        };
        c6.entry(key).or_default().push(entry);
        // Homonuclear pairs are tabulated as a triangle only: H–H carries
        // (0.0, 0.9118) but not (0.9118, 0.0). `getc6` weights the two
        // coordination numbers *positionally*, so without the transpose it
        // returns a different C6 depending on which partner is written first —
        // measured at up to 55% for H–H, and reachable whenever the two atoms of
        // a homonuclear pair are inequivalent (an OH hydrogen against a CH₃ one,
        // a terminal carbon against an internal one). DFTD3's own `copyc6`
        // fills `c6ab` symmetrically for exactly this reason.
        if iat == jat && cna != cnb {
            c6.entry(key).or_default().push((c6v, cnb, cna));
        }
    }

    // r0ab packed lower triangle → symmetric matrix (Å → Bohr).
    let tr = CsvTable::parse(D3_R0AB_CSV).expect("d3_r0ab.csv");
    let cval = tr.col("value").unwrap();
    let packed: Vec<f64> = tr.rows.iter().map(|r| tr.f64_at(r, cval)).collect();
    let mut r0ab = vec![vec![0.0; MAX]; MAX];
    let mut k = 0;
    for i in 0..MAX {
        for j in 0..=i {
            let v = packed[k] / BOHR_TO_ANGSTROM; // Å → Bohr
            r0ab[i][j] = v;
            r0ab[j][i] = v;
            k += 1;
        }
    }

    // r2r4 / rcov with the DFTD3 post-load transforms.
    let td = CsvTable::parse(D3_RADII_CSV).expect("d3_radii.csv");
    let (cz, c_r2r4, c_rcov) = (
        td.col("z").unwrap(),
        td.col("r2r4").unwrap(),
        td.col("rcov").unwrap(),
    );
    let mut r2r4 = vec![0.0; MAX + 1];
    let mut rcov = vec![0.0; MAX + 1];
    for row in &td.rows {
        let z = td.f64_at(row, cz) as usize;
        if z == 0 || z > MAX {
            continue;
        }
        // r2r4(i) = sqrt(0.5 * r2r4_raw * sqrt(Z)); rcov = 4/3 * rcov_raw / a0.
        r2r4[z] = (0.5 * td.f64_at(row, c_r2r4) * (z as f64).sqrt()).sqrt();
        rcov[z] = 4.0 / 3.0 * td.f64_at(row, c_rcov) / BOHR_TO_ANGSTROM;
    }

    D3Data {
        c6,
        r0ab,
        r2r4,
        rcov,
        max_elem: MAX,
    }
}

use super::dist2_g;

/// Displacement `pos[j] + shift − pos[i]` for a neighbour-list pair, generic.
#[inline]
fn pair_delta<S: Scalar>(pos: &[[S; 3]], p: &PairImage) -> [S; 3] {
    [
        pos[p.j][0] + p.shift[0] - pos[p.i][0],
        pos[p.j][1] + p.shift[1] - pos[p.i][1],
        pos[p.j][2] + p.shift[2] - pos[p.i][2],
    ]
}

/// Distance for a neighbour-list pair, generic.
#[inline]
fn pair_distance<S: Scalar>(pos: &[[S; 3]], p: &PairImage) -> S {
    let d = pair_delta(pos, p);
    (d[0] * d[0] + d[1] * d[1] + d[2] * d[2]).sqrt()
}

/// Coordination numbers (DFTD3 `ncoord`, k1 = 16), generic over the scalar so the analytic
/// Hessian differentiates through the CN coupling. `pos` is the Bohr geometry.
///
/// Driven by the image-aware neighbour list, so a periodic coordination number
/// counts neighbours in surrounding cells — omitting them would leave every
/// surface-of-the-cell atom looking undercoordinated and inflate its `C6`.
/// Each list entry is one physical interaction, so it is added to **both**
/// partners; for a self-image pair (`i == j`) that correctly counts the `±T`
/// images the halved list represents with one entry.
fn coordination_numbers_g<S: Scalar>(
    numbers: &[u8],
    pos: &[[S; 3]],
    d: &D3Data,
    list: &NeighborList,
) -> Vec<S> {
    const K1: f64 = 16.0;
    let mut cn = vec![S::cst(0.0); numbers.len()];
    for p in list.pairs() {
        let (zi, zj) = (numbers[p.i] as usize, numbers[p.j] as usize);
        if zi == 0 || zi > d.max_elem || zj == 0 || zj > d.max_elem {
            continue;
        }
        let r = pair_distance(pos, p);
        let rco = d.rcov[zi] + d.rcov[zj];
        // 1 / (1 + exp(-K1·(rco/r − 1)))
        let term = (((r.recip() * rco - 1.0) * -K1).exp() + 1.0).recip();
        cn[p.i] = cn[p.i] + term;
        cn[p.j] = cn[p.j] + term;
    }
    cn
}

/// D3 fractional coordination numbers for a geometry — a useful diagnostic in
/// its own right, and what the periodic `C6` interpolation depends on.
pub fn coordination_numbers(
    numbers: &[u8],
    pos: &[[f64; 3]],
    nb: &CorrectionNeighbors,
) -> Vec<f64> {
    coordination_numbers_g::<f64>(numbers, pos, data(), &nb.coordination)
}

/// `C6` for an element pair at given coordination numbers (diagnostics/tests).
#[doc(hidden)]
pub fn c6_for_test(zi: u8, zj: u8, cni: f64, cnj: f64) -> f64 {
    getc6_g::<f64>(data(), zi, zj, cni, cnj)
}

/// Per-pair breakdown of the dispersion sum, for diagnostics: one
/// `(distance, element pair, C6, damped 1/r⁶ term)` per neighbour-list entry.
#[doc(hidden)]
pub fn dispersion_terms(
    numbers: &[u8],
    pos: &[[f64; 3]],
    p: &D3Params,
    nb: &CorrectionNeighbors,
) -> Vec<(f64, (u8, u8), f64, f64)> {
    let d = data();
    let cn = coordination_numbers_g::<f64>(numbers, pos, d, &nb.coordination);
    let mut out = Vec::new();
    for pair in nb.dispersion.pairs() {
        let (zi, zj) = (numbers[pair.i], numbers[pair.j]);
        if zi == 0 || zi as usize > d.max_elem || zj == 0 || zj as usize > d.max_elem {
            continue;
        }
        let r = pair_distance::<f64>(pos, pair);
        let c6 = getc6_g(d, zi, zj, cn[pair.i], cn[pair.j]);
        let rr = r.recip() * d.r0ab[zi as usize - 1][zj as usize - 1];
        let damp6 = ((rr * p.rs6).powf(p.alp6) * 6.0 + 1.0).recip();
        out.push((r, (zi.max(zj), zi.min(zj)), c6, c6 * damp6 / r.powi(6)));
    }
    out
}

/// Gaussian-weighted C6 interpolation (DFTD3 `getc6`, k3 = −4), generic over the scalar.
fn getc6_g<S: Scalar>(d: &D3Data, zi: u8, zj: u8, cni: S, cnj: S) -> S {
    const K3: f64 = -4.0;
    let key = (zi.max(zj), zi.min(zj));
    let refs = match d.c6.get(&key) {
        Some(r) => r,
        None => return S::cst(0.0),
    };
    if refs.is_empty() {
        return S::cst(0.0);
    }
    // The stored tuples are oriented for (max,min); align the CN pair to match.
    let (cn_i, cn_j) = if zi >= zj { (cni, cnj) } else { (cnj, cni) };

    // Shift every exponent by the largest before exponentiating, so the biggest weight is
    // exactly 1 and the denominator can never underflow. The shift cancels between numerator
    // and denominator, so the ratio is the same quantity — this is arithmetic hygiene, not an
    // approximation, and the subtracted constant carries no derivative.
    //
    // Without it the weights are `exp(−4[(ΔCN_i)² + (ΔCN_j)²])`, and an atom whose coordination
    // sits far from every reference point drives that to a **subnormal**. The value survived
    // that — a ratio of two subnormals is an ordinary number — but the derivative did not:
    // `Dual`'s division forms `1/den²`, which overflows to infinity once `den` falls below
    // `√f64::MIN_POSITIVE ≈ 1.5e-154`, and `0 · ∞` is `NaN`. The symptom was a **finite energy
    // with NaN forces**, which is exactly the shape that gets past an energy-only check.
    //
    // Periodic fcc titanium reached it: twelve neighbours put `CN ≈ 12` where the D3 reference
    // set stops far short, so `ΔCN > 10` and every weight underflowed. Guarding the old
    // `den > 0` more tightly would have returned a `C6` of zero — no dispersion at all — where
    // the physics is that the interpolation saturates at the highest-coordination reference,
    // which is what this gives.
    let mut top = f64::NEG_INFINITY;
    for &(_, cna, cnb) in refs {
        let da = cn_i.val() - cna;
        let db = cn_j.val() - cnb;
        top = top.max((da * da + db * db) * K3);
    }

    let mut num = S::cst(0.0);
    let mut den = S::cst(0.0);
    for &(c6, cna, cnb) in refs {
        let da = cn_i - cna;
        let db = cn_j - cnb;
        let t = ((da * da + db * db) * K3 - top).exp();
        num = num + t * c6;
        den = den + t;
    }
    // The largest weight is `exp(0) = 1`, so `den ≥ 1` and this is always well conditioned.
    // The branch stays as a belt-and-braces guard against a degenerate reference table.
    if den.val() > 0.0 {
        num / den
    } else {
        S::cst(0.0)
    }
}

/// Element → hbsimple type index (N=1, O=2, F=3, P=4, S=5, Cl=6), else 0.
fn hbpar(z: u8) -> usize {
    match z {
        7 => 1,
        8 => 2,
        9 => 3,
        15 => 4,
        16 => 5,
        17 => 6,
        _ => 0,
    }
}

/// hbsimple donor/acceptor cutoff radii `r0ab` (Bohr), 6×6 symmetric over
/// {N, O, F, P, S, Cl} (MOPAC `dftd3_bits.F90` hbsimple).
const HB_R0AB: [[f64; 6]; 6] = [
    [
        4.955_806_193_900_96,
        4.695_213_220_497_56,
        4.513_610_383_039_64,
        5.757_050_043_259_74,
        5.490_409_844_454_58,
        5.282_162_180_366_20,
    ],
    [
        4.695_213_220_497_56,
        4.689_732_781_681_66,
        4.442_934_618_839_33,
        5.428_615_689_131_10,
        5.443_355_744_729_65,
        5.188_620_316_956_41,
    ],
    [
        4.513_610_383_039_64,
        4.442_934_618_839_33,
        4.345_613_577_462_78,
        5.227_738_052_841_99,
        5.164_621_095_120_98,
        5.079_772_512_453_76,
    ],
    [
        5.757_050_043_259_74,
        5.428_615_689_131_10,
        5.227_738_052_841_99,
        6.617_253_213_921_16,
        6.270_110_847_547_18,
        6.031_249_499_089_98,
    ],
    [
        5.490_409_844_454_58,
        5.443_355_744_729_65,
        5.164_621_095_120_98,
        6.270_110_847_547_18,
        6.256_315_586_440_32,
        5.956_982_885_057_16,
    ],
    [
        5.282_162_180_366_20,
        5.188_620_316_956_41,
        5.079_772_512_453_76,
        6.031_249_499_089_98,
        5.956_982_885_057_16,
        5.866_843_092_799_86,
    ],
];

/// Per-hydrogen-bond energy `eabh` (Hartree), MOPAC `dftd3_bits.F90`, generic over the scalar.
///
/// Takes the three positions directly (rather than indices) so the caller can
/// pass image-displaced copies for a periodic hydrogen bond.
fn eabh_g<S: Scalar>(pa: &[S; 3], pb: &[S; 3], ph: &[S; 3], shortcut: f64, cab: f64) -> S {
    const LONGCUT: f64 = 7.50388; // 5 Å in Bohr
    const ALP: f64 = 20.0;
    let rab2 = dist2_g(pa, pb);
    let rab = rab2.sqrt();
    let d2ij = dist2_g(pa, ph);
    let d2jk = dist2_g(ph, pb);
    let d2ik = rab2;
    let xy = (d2ij * d2jk + 1.0e-14).sqrt();
    let cosabh = (d2ij + d2jk - d2ik) * 0.5 / xy;
    let aterm = (cosabh - 1.0).powi(4) * 0.125;
    let xm = (pa[0] + pb[0]) * 0.5;
    let ym = (pa[1] + pb[1]) * 0.5;
    let zm = (pa[2] + pb[2]) * 0.5;
    let rhm = ((ph[0] - xm).powi(2) + (ph[1] - ym).powi(2) + (ph[2] - zm).powi(2)).sqrt();
    // sigmoids: 1/(1+exp(-ALP·(x/y − 1))); dampm/dampl use 1 − sigmoid.
    let sig = |ratio: S| (((ratio - 1.0) * (-ALP)).exp() + 1.0).recip();
    let dampm = S::cst(1.0) - sig(rhm / rab);
    let damps = sig(rab / shortcut);
    let dampl = S::cst(1.0) - sig(rab / LONGCUT);
    -(dampl * damps * dampm * aterm * cab) / (rab2 * rab2)
}

/// Simple hydrogen-bond term used with plain PM6-D3 (MOPAC `hbsimple`, `hbscale = 1.301`);
/// returns eV. Not applied for the D3H4 family (there the full H4 model replaces it).
/// f64 entry point.
pub fn hbsimple_energy(mol: &Molecule) -> f64 {
    let (numbers, pos) = super::geometry_f64(mol);
    let nb = CorrectionNeighbors::from_triples(&pos, None, CorrectionCutoffs::default());
    hbsimple_energy_g::<f64>(&numbers, &pos, &nb)
}

/// Generic (over the scalar) hbsimple hydrogen-bond energy (eV).
///
/// The donor–acceptor pair is taken from the image-aware short-range list, and
/// the bridging hydrogen from the neighbours of the donor, so a hydrogen bond
/// spanning a cell boundary is found in a periodic system. The `eabh` damping
/// makes the term negligible well inside the short-range cutoff.
pub fn hbsimple_energy_g<S: Scalar>(numbers: &[u8], pos: &[[S; 3]], nb: &CorrectionNeighbors) -> S {
    let mut energy = S::cst(0.0);
    for t in &hbsimple_terms(numbers, nb) {
        energy = energy + hbsimple_term_energy_g(pos, t);
    }
    energy * HARTREE_TO_EV
}

/// One hbsimple hydrogen bond: a donor, an acceptor and a bridging hydrogen.
///
/// Exactly three atoms, so the Hessian can differentiate it over its own nine coordinates and
/// scatter, instead of differentiating the whole sum once per atom pair.
#[derive(Clone, Copy, Debug)]
pub struct HbSimpleTerm {
    pub i: usize,
    pub j: usize,
    pub h: usize,
    /// Lattice shift placing `j` in the image the pair list recorded.
    pub j_shift: [f64; 3],
    /// Lattice shift placing the hydrogen in the donor's frame.
    pub h_shift: [f64; 3],
    pub shortcut: f64,
    pub cab: f64,
}

impl HbSimpleTerm {
    pub fn atoms(&self) -> [usize; 3] {
        [self.i, self.j, self.h]
    }
}

/// Enumerate the hbsimple terms, in the order the pair list visits them.
///
/// Purely topological — no positions are read beyond the distances the neighbour list already
/// cached — so this is geometry-independent for a fixed list and can be built once.
///
/// Note the bridging hydrogens come from the neighbours of `pair.i` only, not of both ends.
/// `eabh_g` is symmetric under swapping the two heavy atoms, so the *term* does not care which
/// way the pair was stored; the set enumerated does. A hydrogen near `j` but not near `i` would
/// be missed — but it would also sit far from the midpoint of the pair, where the `dampm`
/// sigmoid drives the term to zero. `tests/correction_term_hessian.rs` pins the invariance.
pub fn hbsimple_terms(numbers: &[u8], nb: &CorrectionNeighbors) -> Vec<HbSimpleTerm> {
    const HBSCALE: f64 = 1.301;
    const THR: f64 = 250.0; // Bohr²
    let mut out = Vec::new();
    for pair in nb.short_range.pairs() {
        let (ta, tb) = (hbpar(numbers[pair.i]), hbpar(numbers[pair.j]));
        if ta == 0 || tb == 0 {
            continue;
        }
        if pair.r * pair.r >= THR {
            continue;
        }
        let shortcut = HB_R0AB[ta - 1][tb - 1];
        for (k, shift) in hydrogens_near(numbers, &nb.short_range, pair.i) {
            out.push(HbSimpleTerm {
                i: pair.i,
                j: pair.j,
                h: k,
                j_shift: pair.shift,
                h_shift: shift,
                shortcut,
                cab: HBSCALE, // 0.5*(scalehb+scalehb), all equal
            });
        }
    }
    out
}

/// One hbsimple term's energy, in **Hartree**, generic over the scalar.
pub fn hbsimple_term_energy_g<S: Scalar>(pos: &[[S; 3]], t: &HbSimpleTerm) -> S {
    // Donor and acceptor as seen from atom i's cell: j is displaced by the pair's lattice shift.
    let pa = [pos[t.i][0], pos[t.i][1], pos[t.i][2]];
    let pb = [
        pos[t.j][0] + t.j_shift[0],
        pos[t.j][1] + t.j_shift[1],
        pos[t.j][2] + t.j_shift[2],
    ];
    let ph = [
        pos[t.h][0] + t.h_shift[0],
        pos[t.h][1] + t.h_shift[1],
        pos[t.h][2] + t.h_shift[2],
    ];
    eabh_g(&pa, &pb, &ph, t.shortcut, t.cab)
}

/// Hydrogens within the short-range cutoff of `anchor`, as `(index, shift)`
/// with position `pos[index] + shift`. Includes `anchor`'s own cell.
fn hydrogens_near(numbers: &[u8], list: &NeighborList, anchor: usize) -> Vec<(usize, [f64; 3])> {
    list.neighbors_of(anchor)
        .iter()
        .copied()
        .filter(|(k, _)| numbers[*k] == 1)
        .collect()
}

/// D3 dispersion energy (eV) for a molecule (f64 entry point).
pub fn d3_energy(mol: &Molecule, p: &D3Params) -> f64 {
    let (numbers, pos) = super::geometry_f64(mol);
    let nb = CorrectionNeighbors::from_triples(&pos, None, CorrectionCutoffs::default());
    d3_energy_g::<f64>(&numbers, &pos, p, &nb)
}

/// D3 dispersion energy (eV), generic over the scalar. `pos` is the Bohr geometry; seeding it
/// with [`crate::dual2::Dual2`] gives the exact second derivatives (the CN coupling included,
/// since the coordination numbers are computed in the same generic arithmetic).
///
/// The pair sum runs over the image-aware neighbour list, so this is the lattice
/// sum for a periodic system and the ordinary `i < j` sum for a molecule. `E_disp`
/// decays as `1/R⁶`, so the sum converges absolutely and the real-space cutoff in
/// [`CorrectionCutoffs`] is exact to the stated tolerance — no Ewald needed.
pub fn d3_energy_g<S: Scalar>(
    numbers: &[u8],
    pos: &[[S; 3]],
    p: &D3Params,
    nb: &CorrectionNeighbors,
) -> S {
    let d = data();
    let cn = coordination_numbers_g(numbers, pos, d, &nb.coordination);
    let mut e6 = S::cst(0.0);
    let mut e8 = S::cst(0.0);
    for pair in nb.dispersion.pairs() {
        let (zi, zj) = (numbers[pair.i], numbers[pair.j]);
        if zi == 0 || zi as usize > d.max_elem || zj == 0 || zj as usize > d.max_elem {
            continue;
        }
        let r = pair_distance(pos, pair);
        let r2 = r * r;
        let r6 = r2 * r2 * r2;
        let r8 = r6 * r2;
        let c6 = getc6_g(d, zi, zj, cn[pair.i], cn[pair.j]);
        let c8 = c6 * (3.0 * d.r2r4[zi as usize] * d.r2r4[zj as usize]);
        let rr = r.recip() * d.r0ab[zi as usize - 1][zj as usize - 1];
        // 1 / (1 + 6·(rs·rr)^alp)
        let damp6 = ((rr * p.rs6).powf(p.alp6) * 6.0 + 1.0).recip();
        let damp8 = ((rr * p.rs8).powf(p.alp8) * 6.0 + 1.0).recip();
        e6 = e6 + c6 * damp6 / r6;
        e8 = e8 + c8 * damp8 / r8;
    }
    // Dispersion is attractive; energy in Hartree → eV.
    -(e6 * p.s6 + e8 * p.s8) * HARTREE_TO_EV
}

// ==========================================================================================
// Closed-form derivatives for the analytic dispersion Hessian
// ==========================================================================================

/// `C6(x, y)` and its first and second derivatives in the two coordination numbers.
///
/// The interpolation is a Gaussian-weighted ratio,
///
/// ```text
/// C6 = N/D,  N = Σ_ab c_ab L_ab,  D = Σ_ab L_ab,  L_ab = exp(k₃[(x−x_a)² + (y−y_b)²])
/// ```
///
/// with `k₃ = −4`. Differentiating needs the quotient rule at both orders, and `∂L/∂x = 2k₃(x−x_a)L`
/// — note `k₃` is **negative**, so the sign is carried by the constant rather than written out.
///
/// Returns `(C6, ∂C6/∂x, ∂C6/∂y, ∂²C6/∂x², ∂²C6/∂x∂y, ∂²C6/∂y²)` in the caller's `(cni, cnj)`
/// ordering — the stored tuples are keyed `(max Z, min Z)`, so the arguments are swapped in and
/// the results swapped back out.
#[allow(clippy::type_complexity)]
fn getc6_derivatives(
    d: &D3Data,
    zi: u8,
    zj: u8,
    cni: f64,
    cnj: f64,
) -> (f64, f64, f64, f64, f64, f64) {
    const K3: f64 = -4.0;
    let key = (zi.max(zj), zi.min(zj));
    let refs = match d.c6.get(&key) {
        Some(r) => r,
        None => return (0.0, 0.0, 0.0, 0.0, 0.0, 0.0),
    };
    let swapped = zi < zj;
    let (x, y) = if swapped { (cnj, cni) } else { (cni, cnj) };

    // Sums of L and of c·L, together with their first and second derivatives in (x, y).
    let (mut n, mut nx, mut ny, mut nxx, mut nxy, mut nyy) = (0.0, 0.0, 0.0, 0.0, 0.0, 0.0);
    let (mut e, mut ex, mut ey, mut exx, mut exy, mut eyy) = (0.0, 0.0, 0.0, 0.0, 0.0, 0.0);
    for &(c6, cna, cnb) in refs {
        let (da, db) = (x - cna, y - cnb);
        let l = ((da * da + db * db) * K3).exp();
        // ∂L/∂x = 2k₃ da L;  ∂²L/∂x² = (4k₃²da² + 2k₃) L;  ∂²L/∂x∂y = 4k₃² da db L.
        let lx = 2.0 * K3 * da * l;
        let ly = 2.0 * K3 * db * l;
        let lxx = (4.0 * K3 * K3 * da * da + 2.0 * K3) * l;
        let lyy = (4.0 * K3 * K3 * db * db + 2.0 * K3) * l;
        let lxy = 4.0 * K3 * K3 * da * db * l;

        e += l;
        ex += lx;
        ey += ly;
        exx += lxx;
        exy += lxy;
        eyy += lyy;

        n += c6 * l;
        nx += c6 * lx;
        ny += c6 * ly;
        nxx += c6 * lxx;
        nxy += c6 * lxy;
        nyy += c6 * lyy;
    }
    if e <= 0.0 {
        return (0.0, 0.0, 0.0, 0.0, 0.0, 0.0);
    }

    // f = N/D. f' = (N' − f D')/D. f'' = (N'' − f'' terms)/D, written out below.
    let f = n / e;
    let fx = (nx - f * ex) / e;
    let fy = (ny - f * ey) / e;
    let fxx = (nxx - 2.0 * fx * ex - f * exx) / e;
    let fxy = (nxy - fx * ey - fy * ex - f * exy) / e;
    let fyy = (nyy - 2.0 * fy * ey - f * eyy) / e;

    if swapped {
        (f, fy, fx, fyy, fxy, fxx)
    } else {
        (f, fx, fy, fxx, fxy, fyy)
    }
}

/// The coordination weight `w(r) = 1/(1 + exp(−k₁(r_cov/r − 1)))` and its two radial derivatives.
///
/// The chain rule runs through `u = r_cov/r`, whose derivatives in `r` are `−u/r` and `2u/r²`.
/// Writing `w = σ(k₁(u − 1))` with `σ` the logistic, `σ' = σ(1−σ)` and `σ'' = σ(1−σ)(1−2σ)`:
///
/// ```text
/// w′  = k₁ σ′ u′
/// w″  = k₁² σ″ u′² + k₁ σ′ u″
/// ```
fn coordination_weight_derivatives(rcov: f64, r: f64) -> (f64, f64, f64) {
    const K1: f64 = 16.0;
    let u = rcov / r;
    let du = -u / r;
    let d2u = 2.0 * u / (r * r);
    let x = K1 * (u - 1.0);
    // Guard the exponential the same way the energy path does, so the two agree far out.
    let s = if x > 40.0 {
        1.0
    } else if x < -40.0 {
        0.0
    } else {
        1.0 / (1.0 + (-x).exp())
    };
    let sp = s * (1.0 - s);
    let spp = sp * (1.0 - 2.0 * s);
    let w = s;
    let dw = K1 * sp * du;
    let d2w = K1 * K1 * spp * du * du + K1 * sp * d2u;
    (w, dw, d2w)
}

/// The damped power law `g(r)` and its two radial derivatives, in eV.
///
/// ```text
/// g(r) = [ s6 f6(r)/r⁶ + s8 k f8(r)/r⁸ ] · Hartree→eV,   f_n(r) = 1/(1 + 6 (s_n r₀/r)^α_n)
/// ```
///
/// `k = 3 r2r4_i r2r4_j` is the `C8/C6` ratio, so the whole thing multiplies a single `C6`.
fn damped_power_derivatives(p: &D3Params, r0: f64, k8: f64, r: f64) -> (f64, f64, f64) {
    // One damped term: q(r) = 1/(r^n (1 + 6 (s r₀/r)^α)).
    let term = |n: f64, s: f64, alpha: f64| -> (f64, f64, f64) {
        let z = 6.0 * (s * r0 / r).powf(alpha);
        // z′ = −α z / r, z″ = α(α+1) z / r².
        let dz = -alpha * z / r;
        let d2z = alpha * (alpha + 1.0) * z / (r * r);
        let den = 1.0 + z;
        // f = 1/den, f′ = −z′/den², f″ = (2 z′² / den − z″)/den².
        let f = 1.0 / den;
        let df = -dz / (den * den);
        let d2f = (2.0 * dz * dz / den - d2z) / (den * den);
        // q = f · r^{−n}
        let rn = r.powf(-n);
        let drn = -n * r.powf(-n - 1.0);
        let d2rn = n * (n + 1.0) * r.powf(-n - 2.0);
        (
            f * rn,
            df * rn + f * drn,
            d2f * rn + 2.0 * df * drn + f * d2rn,
        )
    };
    let (a0, a1, a2) = term(6.0, p.rs6, p.alp6);
    let (b0, b1, b2) = term(8.0, p.rs8, p.alp8);
    let w6 = p.s6 * HARTREE_TO_EV;
    let w8 = p.s8 * k8 * HARTREE_TO_EV;
    (w6 * a0 + w8 * b0, w6 * a1 + w8 * b1, w6 * a2 + w8 * b2)
}

/// Everything the analytic Hessian needs, differentiated in closed form.
///
/// Separated from the assembly in [`super::d3_hessian`] so the *derivations* live beside the
/// energy expressions they differentiate, where a change to one is visible against the other.
pub fn d3_hessian_pieces(
    numbers: &[u8],
    positions: &[[f64; 3]],
    params: &D3Params,
    dispersion: &NeighborList,
    coordination: &NeighborList,
) -> super::d3_hessian::HessianPieces {
    use super::d3_hessian::{CoordPiece, HessianPieces, PairPiece};
    let d = data();
    let cn = coordination_numbers_g::<f64>(numbers, positions, d, coordination);

    let mut pairs = Vec::new();
    for p in dispersion.pairs() {
        let (zi, zj) = (numbers[p.i], numbers[p.j]);
        if zi == 0 || zi as usize > d.max_elem || zj == 0 || zj as usize > d.max_elem {
            continue;
        }
        let (r, unit) = super::d3_hessian::pair_geometry(positions, p);
        if r < 1.0e-12 {
            continue;
        }
        let (c6, dci, dcj, dcii, dcij, dcjj) = getc6_derivatives(d, zi, zj, cn[p.i], cn[p.j]);
        let k8 = 3.0 * d.r2r4[zi as usize] * d.r2r4[zj as usize];
        let r0 = d.r0ab[zi as usize - 1][zj as usize - 1];
        let (g0, g1, g2) = damped_power_derivatives(params, r0, k8, r);
        pairs.push(PairPiece {
            i: p.i,
            j: p.j,
            r,
            unit,
            shift: p.shift,
            c6,
            g0,
            g1,
            g2,
            dc6_di: dci,
            dc6_dj: dcj,
            d2c6_dii: dcii,
            d2c6_dij: dcij,
            d2c6_djj: dcjj,
        });
    }

    let mut coord = Vec::new();
    for p in coordination.pairs() {
        let (zi, zj) = (numbers[p.i] as usize, numbers[p.j] as usize);
        if zi == 0 || zi > d.max_elem || zj == 0 || zj > d.max_elem {
            continue;
        }
        let (r, unit) = super::d3_hessian::pair_geometry(positions, p);
        if r < 1.0e-12 {
            continue;
        }
        let rco = d.rcov[zi] + d.rcov[zj];
        let (_w, dw, d2w) = coordination_weight_derivatives(rco, r);
        coord.push(CoordPiece {
            i: p.i,
            k: p.j,
            r,
            unit,
            shift: p.shift,
            dw,
            d2w,
        });
    }

    HessianPieces {
        pairs,
        coordination: coord,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn d3_data_loads() {
        let d = data();
        assert!(!d.c6.is_empty());
        // C-C reference exists.
        assert!(d.c6.contains_key(&(6, 6)));
        assert!(d.r2r4[6] > 0.0 && d.rcov[6] > 0.0);
        assert!(d.r0ab[5][5] > 0.0);
    }

    /// `C6(A,B)` must not depend on which partner is written first.
    ///
    /// The reference table lists homonuclear pairs as a triangle — H–H carries
    /// `(cn_a, cn_b) = (0.0, 0.9118)` but not `(0.9118, 0.0)` — while `getc6`
    /// weights the two coordination numbers *positionally*. Without the
    /// transpose added in `load_data` the interpolation was asymmetric by up to
    /// 55% for H–H, so the dispersion energy depended on the arbitrary order in
    /// which the neighbour list happened to store each pair.
    #[test]
    fn getc6_is_symmetric_in_the_coordination_numbers() {
        let d = data();
        let mut worst = (0.0_f64, 0u8, 0.0, 0.0);
        for z in [1u8, 6, 7, 8, 15, 16, 17] {
            for &a in &[0.0_f64, 0.3, 0.7, 0.99, 1.5, 2.0, 3.0, 4.0] {
                for &b in &[0.0_f64, 0.3, 0.7, 0.99, 1.5, 2.0, 3.0, 4.0] {
                    let ab = getc6_g::<f64>(d, z, z, a, b);
                    let ba = getc6_g::<f64>(d, z, z, b, a);
                    let rel = (ab - ba).abs() / ab.abs().max(1.0e-30);
                    if rel > worst.0 {
                        worst = (rel, z, a, b);
                    }
                }
            }
        }
        assert!(
            worst.0 < 1.0e-12,
            "C6 is order dependent: Z={} at (cn_a, cn_b) = ({}, {}) differs by {:.3e} relative",
            worst.1,
            worst.2,
            worst.3,
            worst.0
        );
    }

    /// Heteronuclear pairs are symmetric under swapping element *and* CN
    /// together — the `(max, min)` key orientation already handles those, so
    /// this guards the orientation logic rather than the transpose.
    #[test]
    fn getc6_heteronuclear_orientation_is_consistent() {
        let d = data();
        for (zi, zj) in [(1u8, 8u8), (6, 1), (8, 7), (16, 1)] {
            for &a in &[0.0_f64, 0.5, 1.0, 2.0, 3.0] {
                for &b in &[0.0_f64, 0.5, 1.0, 2.0, 3.0] {
                    let ij = getc6_g::<f64>(d, zi, zj, a, b);
                    let ji = getc6_g::<f64>(d, zj, zi, b, a);
                    assert!(
                        (ij - ji).abs() <= 1.0e-12 * ij.abs().max(1.0),
                        "C6({zi},{zj};{a},{b}) = {ij} but C6({zj},{zi};{b},{a}) = {ji}"
                    );
                }
            }
        }
    }

    #[test]
    fn c6_is_cn_interpolated() {
        // Each element carries several coordination-number reference points, so
        // getc6 must decrease as the atoms become more coordinated (less
        // polarizable). A single-reference table (the earlier extraction bug)
        // would return a constant, so these monotonicity checks guard it.
        let d = data();
        // Multiple references per pair are present (H at CN 0 and ~0.91; O 0..2).
        assert!(d.c6[&(1, 1)].len() >= 2, "H-H should have >1 CN reference");
        assert!(
            d.c6[&(8, 8)].len() >= 5,
            "O-O should have several CN references"
        );
        // Isolated (CN 0) is more polarizable → larger C6 than bonded.
        let h_iso = getc6_g::<f64>(d, 1, 1, 0.0, 0.0);
        let h_bond = getc6_g::<f64>(d, 1, 1, 1.0, 1.0);
        assert!(h_iso > 7.0 && h_iso < 7.6, "isolated H C6 {h_iso}");
        assert!(h_bond > 2.8 && h_bond < 3.3, "bonded H C6 {h_bond}");
        assert!(h_iso > h_bond);
        let o_iso = getc6_g::<f64>(d, 8, 8, 0.0, 0.0);
        let o_bond = getc6_g::<f64>(d, 8, 8, 2.0, 2.0);
        assert!(o_iso > 15.0 && o_iso < 15.6, "isolated O C6 {o_iso}");
        assert!(o_bond > 10.0 && o_bond < 11.0, "bonded O C6 {o_bond}");
        assert!(o_iso > o_bond);
    }

    #[test]
    fn water_dimer_d3_components_are_sane() {
        // Sanity: coordination numbers and C6 are physical for a water dimer.
        let d = data();
        let mol = Molecule::from_xyz_str(
            "6\nwd\nO -1.551007 -0.114520 0.0\nH -1.934259 0.762503 0.0\nH -0.599677 0.040712 0.0\nO 1.350625 0.111469 0.0\nH 1.680398 -0.373741 -0.758561\nH 1.680398 -0.373741 0.758561\n",
            0.0,
        )
        .unwrap();
        let (numbers, pos) = super::super::geometry_f64(&mol);
        let nb = CorrectionNeighbors::from_triples(&pos, None, CorrectionCutoffs::default());
        let cn = coordination_numbers_g::<f64>(&numbers, &pos, d, &nb.coordination);
        assert!((cn[0] - 2.0).abs() < 0.1, "O coordination number {}", cn[0]);
        assert!((cn[1] - 1.0).abs() < 0.1, "H coordination number {}", cn[1]);
        assert!(
            getc6_g::<f64>(d, 8, 8, cn[0], cn[3]) > 10.0,
            "C6(O,O) too small"
        );
        assert!(d3_energy(&mol, &D3Params::pm6_d3()) < 0.0);
    }

    #[test]
    fn methane_dispersion_is_small_and_negative() {
        let mol = Molecule::from_xyz_str(
            "5\nch4\nC 0 0 0\nH 0.629 0.629 0.629\nH -0.629 -0.629 0.629\nH -0.629 0.629 -0.629\nH 0.629 -0.629 -0.629\n",
            0.0,
        )
        .unwrap();
        let e = d3_energy(&mol, &D3Params::pm6_d3h4());
        assert!(e < 0.0 && e > -1.0, "CH4 D3 energy {e} eV");
    }

    /// hbsimple does not depend on which way round the neighbour list stored a pair.
    ///
    /// The bridging hydrogens are enumerated from the neighbours of `pair.i` only, so the *set*
    /// of terms depends on the stored order. `eabh_g` is symmetric under swapping the two heavy
    /// atoms, and a hydrogen near one end but not the other sits far from the pair's midpoint
    /// where the `dampm` sigmoid drives the term to zero — so the asymmetry should not reach the
    /// answer. That is an argument, and this is the check.
    ///
    /// Reversing the atom order reverses how the neighbour list stores every pair.
    #[test]
    fn hbsimple_does_not_depend_on_the_stored_pair_order() {
        let forward = Molecule::from_xyz_str(
            "9\nwater trimer\n\
             O  0.000  0.000  0.000\nH  0.757  0.586  0.000\nH -0.757  0.586  0.000\n\
             O  2.780  0.300  0.100\nH  3.200 -0.500  0.400\nH  3.100  1.000 -0.400\n\
             O  1.400  2.500 -0.200\nH  1.900  2.900  0.500\nH  0.600  3.000 -0.300\n",
            0.0,
        )
        .unwrap();
        let mut reversed = forward.clone();
        reversed.atoms.reverse();

        let a = hbsimple_energy(&forward);
        let b = hbsimple_energy(&reversed);
        eprintln!("hbsimple forward {a:.15e} eV, reversed {b:.15e} eV");
        assert!(
            a.abs() > 1.0e-9,
            "the fixture produced no hbsimple energy, so this tests nothing"
        );
        assert!(
            (a - b).abs() < 1.0e-12 * a.abs().max(1.0e-12),
            "reversing the atom order changed hbsimple from {a:.15e} to {b:.15e} eV, so the \
             enumerated term set depends on how the neighbour list happened to store each pair"
        );
    }
}
