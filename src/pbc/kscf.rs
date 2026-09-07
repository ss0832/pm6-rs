// SPDX-License-Identifier: GPL-3.0-or-later

//! k-point sampled periodic SCF.
//!
//! # Why this exists
//!
//! With one k-point the real-space density matrix cannot decay:
//! `P^T = P^Γ` for every translation, so an atom exchanges with its own image
//! using the full on-site density. Sampling the Brillouin zone fixes that
//! because
//!
//! ```text
//! P^T = Σ_k w_k e^{−ik·T} P(k)
//! ```
//!
//! and the oscillating phases cancel the further `T` reaches. A small cell then
//! becomes usable, which is exactly what
//! [`crate::pbc::scf::run_pm6_periodic`] has to refuse.
//!
//! # Storage
//!
//! The neighbour list keeps one representative of each `±T` pair, and
//! `H^{−T} = (H^T)ᵀ`, so only `T = 0` and the lexicographically positive
//! translations are stored. The Bloch sum is then
//!
//! ```text
//! H(k) = H⁰ + Σ_{T>0} [ cos(k·T)(H^T + (H^T)ᵀ) + i sin(k·T)(H^T − (H^T)ᵀ) ]
//! ```
//!
//! whose real part is symmetric and imaginary part antisymmetric — Hermitian by
//! construction, rather than by hoping the assembly was symmetric.
//!
//! # Which density enters which term
//!
//! NDDO integrals are `(μ_a ν_a | λ_b σ_b)`, with both members of each pair on
//! the same atom **in the same cell**. So the Coulomb term reads the on-site
//! block `P⁰_{bb}`, while the exchange term — which pairs orbitals across the
//! two centres — reads `P^T`. Getting that distinction wrong is invisible at Γ,
//! where the two coincide.

use crate::basis::Basis;
use crate::error::{Pm6Error, Result};
use crate::linalg::{hermitian_eigen, Matrix};
use crate::math::Vec3;
use crate::params::Pm6Parameters;
use crate::pbc::fock::{long_range_potential, net_atomic_charges};
use crate::pbc::hamiltonian::{PeriodicPairs, DEFAULT_INTEGRAL_CUTOFF};
use crate::pbc::kpoints::{KMesh, KPoint};
use crate::pbc::Cell;
use crate::repulsion::{core_core_energy_periodic, PeriodicElectrostatics};
use crate::scf::{Pm6Options, Reference};
use crate::system::Molecule;

/// Occupation smearing.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Smearing {
    /// Sharp filling. Correct for an insulator; a metal will oscillate.
    None,
    /// Fermi–Dirac with the given width (eV). The electronic entropy is
    /// reported so the free energy and the total energy stay distinguishable.
    FermiDirac { width_ev: f64 },
    /// Gaussian broadening of the step (eV).
    Gaussian { width_ev: f64 },
}

impl Default for Smearing {
    fn default() -> Self {
        // A small but non-zero default: it costs an insulator nothing (the
        // occupations are still 0 or 1 to many digits) and keeps a metallic or
        // small-gap system from oscillating between iterations.
        Smearing::FermiDirac { width_ev: 0.01 }
    }
}

impl Smearing {
    fn width(self) -> f64 {
        match self {
            Smearing::None => 0.0,
            Smearing::FermiDirac { width_ev } | Smearing::Gaussian { width_ev } => {
                width_ev.max(0.0)
            }
        }
    }

    /// Occupation of a level at energy `e` given the Fermi level.
    pub(crate) fn occupation(self, e: f64, fermi: f64) -> f64 {
        let w = self.width();
        if w <= 0.0 {
            return if e < fermi { 1.0 } else { 0.0 };
        }
        match self {
            Smearing::None => unreachable!(),
            Smearing::FermiDirac { .. } => {
                let x = (e - fermi) / w;
                if x > 40.0 {
                    0.0
                } else if x < -40.0 {
                    1.0
                } else {
                    1.0 / (1.0 + x.exp())
                }
            }
            Smearing::Gaussian { .. } => 0.5 * crate::pbc::ewald::erfc((e - fermi) / w),
        }
    }

    /// `∂f/∂ε` at energy `e` — negative, and the `ε_n → ε_m` limit of the occupation
    /// difference quotient `(f_n − f_m)/(ε_n − ε_m)` that linear response needs.
    ///
    /// Without smearing the occupation is a step and this is zero everywhere except at `µ`,
    /// where it is a delta the discrete band sum cannot represent. Returning `0` there is the
    /// right answer for a gapped system and an honest one for an unsmeared metal, which has no
    /// well-defined Fermi-surface response to begin with.
    pub(crate) fn occupation_derivative(self, e: f64, fermi: f64) -> f64 {
        let w = self.width();
        if w <= 0.0 {
            return 0.0;
        }
        match self {
            Smearing::None => 0.0,
            Smearing::FermiDirac { .. } => {
                let x = (e - fermi) / w;
                if x.abs() > 40.0 {
                    return 0.0;
                }
                // f = 1/(1+e^x), f' = −f(1−f)/w.
                let f = 1.0 / (1.0 + x.exp());
                -f * (1.0 - f) / w
            }
            Smearing::Gaussian { .. } => {
                // f = ½ erfc(x), f' = −exp(−x²)/(w√π).
                let x = (e - fermi) / w;
                if x.abs() > 40.0 {
                    return 0.0;
                }
                -(-x * x).exp() / (w * std::f64::consts::PI.sqrt())
            }
        }
    }

    /// `−T·S` per state, so that `E − T·S` is variational and `E₀ = (E + F)/2`
    /// is the usual extrapolation to zero broadening.
    fn entropy_term(self, f: f64) -> f64 {
        match self {
            Smearing::None => 0.0,
            Smearing::FermiDirac { width_ev } => {
                if f <= 1.0e-12 || f >= 1.0 - 1.0e-12 {
                    0.0
                } else {
                    width_ev * (f * f.ln() + (1.0 - f) * (1.0 - f).ln())
                }
            }
            // The Gaussian entropy has a different closed form; the leading
            // behaviour is the same and is only used for reporting.
            Smearing::Gaussian { width_ev } => {
                if f <= 1.0e-12 || f >= 1.0 - 1.0e-12 {
                    0.0
                } else {
                    width_ev * (f * f.ln() + (1.0 - f) * (1.0 - f).ln())
                }
            }
        }
    }
}

/// Options for a k-point sampled calculation.
#[derive(Clone, Debug)]
pub struct KpointOptions {
    pub scf: Pm6Options,
    pub mesh: KMesh,
    pub integral_cutoff: f64,
    pub electrostatics: PeriodicElectrostatics,
    pub smearing: Smearing,
    /// Proceed even when the k-mesh is too coarse for this cell.
    ///
    /// Off by default, for the same reason [`PeriodicOptions::allow_undersampled_cell`] is: the
    /// answer from an undersampled mesh is not slightly worse, it is wrong by hundreds of eV.
    ///
    /// [`PeriodicOptions::allow_undersampled_cell`]: crate::pbc::scf::PeriodicOptions::allow_undersampled_cell
    pub allow_undersampled_cell: bool,
}

impl KpointOptions {
    pub fn new(mesh: KMesh) -> Self {
        Self {
            scf: Pm6Options::default(),
            mesh,
            integral_cutoff: DEFAULT_INTEGRAL_CUTOFF,
            electrostatics: PeriodicElectrostatics::default(),
            smearing: Smearing::default(),
            allow_undersampled_cell: false,
        }
    }
}

/// Result of a k-point sampled SCF. Energies are per cell, in eV.
#[derive(Clone, Debug)]
pub struct KpointResult {
    /// Real-space density `P⁰` (the on-site/home-cell block).
    pub density: Matrix,
    /// The full real-space density `P^T`, which the gradient needs: the image
    /// blocks carry the Brillouin-zone average that makes forces on a small
    /// cell correct.
    pub density_blocks: RealSpaceBlocks,
    /// The α-spin real-space blocks, or `None` for a restricted solution where they are exactly
    /// half of [`Self::density_blocks`].
    ///
    /// Kept because the perturbation theory needs them: an unrestricted response has a Coulomb
    /// term built on the total density and an exchange term built on one spin, and the total
    /// alone cannot supply the second.
    pub density_blocks_alpha: Option<RealSpaceBlocks>,
    /// The β-spin real-space blocks; `None` under the same condition.
    pub density_blocks_beta: Option<RealSpaceBlocks>,
    /// Band energies per k-point, ascending.
    pub bands: Vec<Vec<f64>>,
    /// Occupations matching `bands`.
    pub occupations: Vec<Vec<f64>>,
    pub fermi_ev: f64,
    /// The beta channel's chemical potential, or `None` for a restricted solution where it is
    /// exactly [Self::fermi_ev].
    ///
    /// Under a fixed `M_s` the two spins have separate electron counts and so separate `mu`.
    /// The perturbation theory fills each channel from its own.
    pub fermi_beta_ev: Option<f64>,
    pub electronic_ev: f64,
    pub core_ev: f64,
    pub long_range_ev: f64,
    pub correction_ev: f64,
    pub total_ev: f64,
    /// `−T·S` from the smearing (eV); zero without smearing.
    pub entropy_ev: f64,
    /// `E₀ = E + ½(−T·S)`, the usual extrapolation to zero broadening.
    pub energy_zero_broadening_ev: f64,
    pub energy_per_atom_ev: f64,
    pub charges: Vec<f64>,
    pub homo_ev: Option<f64>,
    pub lumo_ev: Option<f64>,
    pub band_gap_ev: Option<f64>,
    pub iterations: usize,
    pub converged: bool,
    pub unrestricted: bool,
}

/// Real-space matrices indexed by lattice translation, storing `T = 0` and the
/// lexicographically positive translations only.
#[derive(Clone, Debug)]
pub struct RealSpaceBlocks {
    pub h0: Matrix,
    /// `(T, H^T)` for lexicographically positive `T`.
    pub ht: Vec<([i32; 3], Matrix)>,
}

impl RealSpaceBlocks {
    fn zeros(nao: usize, translations: &[[i32; 3]]) -> Self {
        Self {
            h0: Matrix::zeros(nao, nao),
            ht: translations
                .iter()
                .map(|t| (*t, Matrix::zeros(nao, nao)))
                .collect(),
        }
    }

    fn index_of(&self, t: [i32; 3]) -> Option<usize> {
        self.ht.iter().position(|(tt, _)| *tt == t)
    }

    /// Bloch sum at `k`, returned as `(real part, imaginary part)`.
    ///
    /// Hermitian by construction: the real part is built from `H^T + (H^T)ᵀ`
    /// and the imaginary part from `H^T − (H^T)ᵀ`.
    pub fn bloch(&self, k: &KPoint) -> (Matrix, Matrix) {
        let n = self.h0.rows;
        let mut re = self.h0.clone();
        let mut im = Matrix::zeros(n, n);
        for (t, m) in &self.ht {
            let phase = k.phase(*t);
            let (c, s) = (phase.cos(), phase.sin());
            for i in 0..n {
                for j in 0..n {
                    let sym = m[(i, j)] + m[(j, i)];
                    let asym = m[(i, j)] - m[(j, i)];
                    re[(i, j)] += c * sym;
                    im[(i, j)] += s * asym;
                }
            }
        }
        (re, im)
    }
}

/// Collect the distinct lexicographically positive translations of a pair list.
pub fn translations_of(pairs: &PeriodicPairs, cell: &Cell) -> Vec<[i32; 3]> {
    // The pair records carry Cartesian shifts; recover the integer translation.
    let Some(inv) = cell.vectors.inverse() else {
        return Vec::new();
    };
    // Membership by set, not by `contains` on the growing vector: this walks every pair, so a
    // linear scan per pair made it `O(N_pairs · N_t)`. Insertion order is preserved because the
    // block layout depends on it — the set only answers "seen before".
    let mut seen: std::collections::HashSet<[i32; 3]> = std::collections::HashSet::new();
    let mut out: Vec<[i32; 3]> = Vec::new();
    for p in &pairs.pairs {
        let f = inv.mul_vec(Vec3::new(p.shift[0], p.shift[1], p.shift[2]));
        let t = [f.x.round() as i32, f.y.round() as i32, f.z.round() as i32];
        if t == [0, 0, 0] {
            continue;
        }
        // Store the lexicographically positive representative.
        let t = if t > [0, 0, 0] {
            t
        } else {
            [-t[0], -t[1], -t[2]]
        };
        if seen.insert(t) {
            out.push(t);
        }
    }
    out
}

/// Integer translation of a pair record.
fn pair_translation(shift: [f64; 3], cell: &Cell) -> [i32; 3] {
    match cell.vectors.inverse() {
        Some(inv) => {
            let f = inv.mul_vec(Vec3::new(shift[0], shift[1], shift[2]));
            [f.x.round() as i32, f.y.round() as i32, f.z.round() as i32]
        }
        None => [0, 0, 0],
    }
}

/// Build the real-space core Hamiltonian blocks `H^T`.
pub fn build_core_blocks(
    molecule: &Molecule,
    basis: &Basis,
    params: &Pm6Parameters,
    cell: &Cell,
    pairs: &PeriodicPairs,
) -> Result<RealSpaceBlocks> {
    let translations = translations_of(pairs, cell);
    let mut blocks = RealSpaceBlocks::zeros(basis.nao, &translations);

    // Diagonal U terms live entirely in the home cell.
    for (mu, ao) in basis.aos.iter().enumerate() {
        let elem = params.element(ao.z)?;
        blocks.h0[(mu, mu)] = match ao.orb {
            0 => elem.u_ss,
            1..=3 => elem.u_pp,
            _ => elem.u_dd,
        };
    }

    for pair in &pairs.pairs {
        let t = pair_translation(pair.shift, cell);
        let (a, b) = (pair.a, pair.b);
        let (ea, eb) = (
            params.element(molecule.atoms[a].z)?,
            params.element(molecule.atoms[b].z)?,
        );
        let (oa, ob) = (basis.atom_offset[a], basis.atom_offset[b]);
        let (na, nb) = (basis.atom_norb[a], basis.atom_norb[b]);

        // Electron-core attraction is a one-centre operator: it lands in the
        // home-cell diagonal block whatever image the partner core sits in.
        for i in 0..na {
            for j in 0..na {
                blocks.h0[(oa + i, oa + j)] += pair.te.e1b(i, j);
            }
        }
        for i in 0..nb {
            for j in 0..nb {
                blocks.h0[(ob + i, ob + j)] += pair.te.e2a(i, j);
            }
        }

        // Which slot this pair's resonance lands in, and whether it lands transposed, depends
        // only on `T` — so it is resolved once per pair rather than once per matrix element.
        // `index_of` is a linear scan over the translation list, and calling it from inside the
        // `norb²` loop below put a factor of `N_t` on work that is already `O(N_pairs · norb²)`.
        // `pbc::dfpt` documents the same mistake and fixed it there; this is the other half.
        let directed = directed_slot(&blocks, t);

        // Resonance goes into the T slot connecting the two cells.
        for i in 0..na {
            let bi = crate::gradient::resonance_beta(ea, basis.aos[oa + i].orb);
            for j in 0..nb {
                let bj = crate::gradient::resonance_beta(eb, basis.aos[ob + j].orb);
                let value = 0.5 * (bi + bj) * pair.s[i][j];
                match directed {
                    ResonanceTarget::Home => {
                        // Home-cell pair: symmetric assignment, but `accumulate`
                        // would double the diagonal of a same-atom block.
                        blocks.h0[(oa + i, ob + j)] += value;
                        if !(a == b && i == j) {
                            blocks.h0[(ob + j, oa + i)] += value;
                        }
                    }
                    ResonanceTarget::Slot { idx, transposed } => {
                        let (r, c) = if transposed {
                            (ob + j, oa + i)
                        } else {
                            (oa + i, ob + j)
                        };
                        blocks.ht[idx].1[(r, c)] += value;
                    }
                    ResonanceTarget::Dropped => {}
                }
            }
        }
    }
    Ok(blocks)
}

/// Where a pair's resonance term writes.
///
/// Three outcomes, kept apart on purpose: the home cell is assigned symmetrically, a stored
/// translation is assigned to one slot only, and a translation outside the stored set is
/// **dropped** — that being the cutoff rather than an error. Collapsing the last two into one
/// `None` would send dropped translations into the home block, which is a plausible-looking
/// Hamiltonian and a wrong one.
#[derive(Clone, Copy)]
enum ResonanceTarget {
    Home,
    Slot { idx: usize, transposed: bool },
    Dropped,
}

/// Resolve [`ResonanceTarget`] once for a whole pair.
///
/// The block is stored without symmetrising because the Bloch sum supplies `−T` from the
/// transpose, so writing both here would double count.
fn directed_slot(blocks: &RealSpaceBlocks, t: [i32; 3]) -> ResonanceTarget {
    if t == [0, 0, 0] {
        return ResonanceTarget::Home;
    }
    let (t_pos, transposed) = if t > [0, 0, 0] {
        (t, false)
    } else {
        ([-t[0], -t[1], -t[2]], true)
    };
    match blocks.index_of(t_pos) {
        Some(idx) => ResonanceTarget::Slot { idx, transposed },
        None => ResonanceTarget::Dropped,
    }
}

/// Build the real-space Fock blocks for one spin channel.
///
/// `p0` is the home-cell density block (the Coulomb term reads it, because both
/// members of an NDDO charge distribution sit on the same atom in the same
/// cell); `pt` supplies `P^T` for the exchange term, which pairs orbitals across
/// the two centres.
#[allow(clippy::too_many_arguments)]
pub fn build_fock_blocks(
    molecule: &Molecule,
    basis: &Basis,
    params: &Pm6Parameters,
    cell: &Cell,
    pairs: &PeriodicPairs,
    core: &RealSpaceBlocks,
    p0_tot: &Matrix,
    p0_spin: &Matrix,
    pt_spin: &RealSpaceBlocks,
    long_range: Option<&[f64]>,
) -> Result<RealSpaceBlocks> {
    let mut f = core.clone();

    // One-centre J - K, home cell only.
    for (ia, atom) in molecule.atoms.iter().enumerate() {
        let elem = params.element(atom.z)?;
        let off = basis.atom_offset[ia];
        let n = basis.atom_norb[ia];
        let (gss, gsp, gpp, gp2, hsp) = (elem.g_ss, elem.g_sp, elem.g_pp, elem.g_p2, elem.h_sp);
        let oc = |a: usize, b: usize, c: usize, d: usize| -> f64 {
            if let Some(spd) = &elem.onecenter {
                spd.get(a, b, c, d)
            } else {
                crate::fock::oc_two_electron(a, b, c, d, gss, gsp, gpp, gp2, hsp)
            }
        };
        for mu in 0..n {
            for nu in 0..n {
                let mut acc = 0.0;
                for la in 0..n {
                    for si in 0..n {
                        acc += p0_tot[(off + la, off + si)] * oc(mu, nu, la, si);
                        acc -= p0_spin[(off + la, off + si)] * oc(mu, la, nu, si);
                    }
                }
                f.h0[(off + mu, off + nu)] += acc;
            }
        }
    }

    for pair in &pairs.pairs {
        let t = pair_translation(pair.shift, cell);
        let (a, b) = (pair.a, pair.b);
        let te = &pair.te;
        let (oa, ob) = (basis.atom_offset[a], basis.atom_offset[b]);
        let (na, nb) = (te.norb_i, te.norb_j);

        // Coulomb: on-site densities, home-cell diagonal blocks.
        for mu in 0..na {
            for nu in 0..na {
                let mut acc = 0.0;
                for la in 0..nb {
                    for si in 0..nb {
                        acc += p0_tot[(ob + la, ob + si)] * te.two_e(mu, nu, la, si);
                    }
                }
                f.h0[(oa + mu, oa + nu)] += acc;
            }
        }
        for la in 0..nb {
            for si in 0..nb {
                let mut acc = 0.0;
                for mu in 0..na {
                    for nu in 0..na {
                        acc += p0_tot[(oa + mu, oa + nu)] * te.two_e(mu, nu, la, si);
                    }
                }
                f.h0[(ob + la, ob + si)] += acc;
            }
        }

        // Exchange: uses P^T between the two cells.
        let pt = block_for(pt_spin, t);
        // Resolved once per pair, not once per element — see `directed_slot`.
        let directed = directed_slot(&f, t);
        for mu in 0..na {
            for la in 0..nb {
                let mut acc = 0.0;
                for nu in 0..na {
                    for si in 0..nb {
                        acc += pt(oa + nu, ob + si) * te.two_e(mu, nu, la, si);
                    }
                }
                let v = -acc;
                match directed {
                    ResonanceTarget::Home => {
                        f.h0[(oa + mu, ob + la)] += v;
                        if !(a == b && mu == la) {
                            f.h0[(ob + la, oa + mu)] += v;
                        }
                    }
                    ResonanceTarget::Slot { idx, transposed } => {
                        let (r, c) = if transposed {
                            (ob + la, oa + mu)
                        } else {
                            (oa + mu, ob + la)
                        };
                        f.ht[idx].1[(r, c)] += v;
                    }
                    ResonanceTarget::Dropped => {}
                }
            }
        }
    }

    if let Some(phi) = long_range {
        for (ia, p) in phi.iter().enumerate() {
            let off = basis.atom_offset[ia];
            let n = basis.atom_norb[ia];
            for mu in 0..n {
                f.h0[(off + mu, off + mu)] -= p;
            }
        }
    }
    Ok(f)
}

/// One spin channel's solved bands, occupations, Fermi level and per-k densities.
type SolvedChannel = (
    Vec<Vec<f64>>,
    Vec<Vec<f64>>,
    f64,
    Vec<(KPoint, Matrix, Matrix)>,
);

/// Reader for `P^T` at an arbitrary (possibly negative) translation.
fn block_for(blocks: &RealSpaceBlocks, t: [i32; 3]) -> impl Fn(usize, usize) -> f64 + '_ {
    // The slot is resolved once, when the closure is built, rather than on every element it is
    // asked for. This closure is called from inside the innermost `norb²` loop of the exchange
    // build and `index_of` is a linear scan over the translation list, so the lookup was
    // multiplying `O(N_pairs · norb⁴)` work by `N_t`.
    let source = directed_slot(blocks, t);
    move |i, j| match source {
        ResonanceTarget::Home => blocks.h0[(i, j)],
        ResonanceTarget::Slot { idx, transposed } => {
            let (r, c) = if transposed { (j, i) } else { (i, j) };
            blocks.ht[idx].1[(r, c)]
        }
        ResonanceTarget::Dropped => 0.0,
    }
}

/// The Fermi level that yields `target` electrons.
///
/// With smearing this is a bisection on a continuous function. **Without**
/// smearing the electron count is a step function, and bisection converges onto
/// a step edge — where the count evaluates to the value *below* the target. So
/// the sharp case is handled by filling levels in order and placing the Fermi
/// level in the gap that opens, which is both correct and the physically
/// meaningful mid-gap value that the band gap is then read from.
pub(crate) fn find_fermi(
    bands: &[Vec<f64>],
    weights: &[f64],
    smearing: Smearing,
    target: f64,
) -> f64 {
    if smearing.width() <= 0.0 {
        let mut levels: Vec<(f64, f64)> = Vec::new();
        for (b, w) in bands.iter().zip(weights) {
            for e in b {
                levels.push((*e, *w));
            }
        }
        levels.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap_or(std::cmp::Ordering::Equal));
        let mut filled = 0.0;
        for (idx, (e, w)) in levels.iter().enumerate() {
            filled += w;
            if filled >= target - 1.0e-9 {
                // Place the Fermi level between this level and the next one
                // above it, so the count is exactly `target` when evaluated.
                let next = levels[idx + 1..]
                    .iter()
                    .find(|(en, _)| *en > *e + 1.0e-9)
                    .map(|(en, _)| *en);
                return match next {
                    Some(hi) => 0.5 * (e + hi),
                    None => e + 1.0,
                };
            }
        }
        return levels.last().map(|(e, _)| *e + 1.0).unwrap_or(0.0);
    }
    let count = |mu: f64| -> f64 {
        bands
            .iter()
            .zip(weights)
            .map(|(b, w)| w * b.iter().map(|e| smearing.occupation(*e, mu)).sum::<f64>())
            .sum()
    };
    let mut lo = bands
        .iter()
        .flat_map(|b| b.iter())
        .fold(f64::INFINITY, |m, e| m.min(*e))
        - 10.0;
    let mut hi = bands
        .iter()
        .flat_map(|b| b.iter())
        .fold(f64::NEG_INFINITY, |m, e| m.max(*e))
        + 10.0;
    for _ in 0..200 {
        let mid = 0.5 * (lo + hi);
        if count(mid) < target {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    0.5 * (lo + hi)
}

/// Density matrix at one k-point from occupied Bloch coefficients, returned as
/// `(Re P(k), Im P(k))`.
///
/// `P(k)_{μν} = Σ_n f_nk c_{μn} c*_{νn}`.
fn density_at_k(cr: &Matrix, ci: &Matrix, occ: &[f64]) -> (Matrix, Matrix) {
    let n = cr.rows;
    let mut re = Matrix::zeros(n, n);
    let mut im = Matrix::zeros(n, n);
    for (band, f) in occ.iter().enumerate() {
        if *f <= 1.0e-14 {
            continue;
        }
        for i in 0..n {
            for j in 0..n {
                re[(i, j)] += f * (cr[(i, band)] * cr[(j, band)] + ci[(i, band)] * ci[(j, band)]);
                im[(i, j)] += f * (ci[(i, band)] * cr[(j, band)] - cr[(i, band)] * ci[(j, band)]);
            }
        }
    }
    (re, im)
}

/// Back-transform `P(k)` to real space: `P^T = Σ_k w_k Re[e^{−ik·T} P(k)]`.
///
/// The real part suffices because the mesh is closed under time reversal: a
/// reduced point carries the weight of both `±k`, and `P(−k) = P(k)*`, so the
/// imaginary parts cancel exactly. That is also why `P^T` comes out real, as it
/// must.
fn back_transform(
    per_k: &[(KPoint, Matrix, Matrix)],
    nao: usize,
    translations: &[[i32; 3]],
) -> RealSpaceBlocks {
    let mut out = RealSpaceBlocks::zeros(nao, translations);
    for (k, re, _im) in per_k {
        // T = 0: the phase is 1, so only the real part contributes.
        for i in 0..nao {
            for j in 0..nao {
                out.h0[(i, j)] += k.weight * re[(i, j)];
            }
        }
    }
    for (slot, (t, m)) in out.ht.iter_mut().enumerate() {
        let _ = slot;
        for (k, re, im) in per_k {
            let phase = k.phase(*t);
            let (c, s) = (phase.cos(), phase.sin());
            for i in 0..nao {
                for j in 0..nao {
                    // Re[e^{-i phase} (re + i im)] = cos*re + sin*im.
                    m[(i, j)] += k.weight * (c * re[(i, j)] + s * im[(i, j)]);
                }
            }
        }
    }
    out
}

/// `Σ_ij A_ij B_ij`.
fn frobenius(a: &Matrix, b: &Matrix) -> f64 {
    a.as_slice()
        .iter()
        .zip(b.as_slice())
        .map(|(x, y)| x * y)
        .sum()
}

/// Real-space electronic energy `½ Σ_T ⟨P^T, H^T + F^T⟩`.
///
/// Only `T = 0` and positive `T` are stored, and the `−T` term is the transpose
/// of the `+T` one, so the positive translations enter with a factor 2.
pub fn electronic_energy(p: &RealSpaceBlocks, h: &RealSpaceBlocks, f: &RealSpaceBlocks) -> f64 {
    let mut e = frobenius(&p.h0, &h.h0) + frobenius(&p.h0, &f.h0);
    for (idx, (_, pm)) in p.ht.iter().enumerate() {
        e += 2.0 * (frobenius(pm, &h.ht[idx].1) + frobenius(pm, &f.ht[idx].1));
    }
    0.5 * e
}

/// Refuse a uniform external field on a periodic path.
///
/// `E = −µ·F` is not defined for a periodic cell: `µ` depends on the surface termination, and a
/// uniform potential `−F·r` is not lattice-periodic, so the Bloch construction the whole periodic
/// code rests on no longer applies. The honest treatment is the modern theory of polarization
/// (a Berry phase), which is out of scope. Erroring is the point — a field silently dropped here
/// would return a perfectly ordinary-looking number for a calculation nobody performed.
pub(crate) fn reject_field(scf: &Pm6Options) -> Result<()> {
    if scf.electric_field.is_some() {
        return Err(Pm6Error::InvalidInput(
            "an external electric field is molecular-only: a uniform potential is not \
             lattice-periodic, so it has no meaning for a periodic cell. Remove the cell, or \
             remove the field."
                .to_string(),
        ));
    }
    Ok(())
}

/// How much of the charge-transfer channel survives Kerker preconditioning.
///
/// Kerker's `q²/(q² + q₀²)` tends to zero as `q → 0`; this is the same statement for the one
/// long-wavelength mode a minimal atomic basis has. A tenth is the usual order for `q₀` chosen
/// to damp bulk charge transfer without slowing the rest.
const KERKER_KAPPA: f64 = 0.1;

/// The mixing weight after an escalation: short steps, since the long ones are what failed.
const LADDER_MIXING: f64 = 0.1;

/// How many iterations to judge on. One step says nothing — the failures measured here decay
/// for a stretch and then jump — so the ladder reads a window.
const LADDER_WINDOW: usize = 40;

/// A residual falling more slowly than this per step will not arrive before any sane
/// iteration cap: at 0.99 it takes ~900 iterations to fall four orders.
const STIFF_RATIO: f64 = 0.99;

/// A smearing width wide enough to blur a Fermi surface that a narrower one cannot settle.
/// Measured: zinc-blende ZnS goes from 224 iterations to 35 between 0.01 and 0.2 eV.
const SMEARING_STEP: f64 = 0.2;

/// The factor the residual is multiplied by per iteration, over a window.
fn window_ratio(window: &[ScfTrace]) -> Option<f64> {
    let pts: Vec<(f64, f64)> = window
        .iter()
        .enumerate()
        .filter(|(_, t)| t.residual > 0.0 && t.residual.is_finite())
        .map(|(i, t)| (i as f64, t.residual.ln()))
        .collect();
    if pts.len() < 4 {
        return None;
    }
    let m = pts.len() as f64;
    let sx: f64 = pts.iter().map(|p| p.0).sum();
    let sy: f64 = pts.iter().map(|p| p.1).sum();
    let sxx: f64 = pts.iter().map(|p| p.0 * p.0).sum();
    let sxy: f64 = pts.iter().map(|p| p.0 * p.1).sum();
    let den = m * sxx - sx * sx;
    (den.abs() > 0.0).then(|| ((m * sxy - sx * sy) / den).exp())
}

/// Where the SCF is in its fallback ladder.
///
/// A single mixing scheme cannot serve every system, and the failures this crate has measured
/// are two different ones with two different answers: a residual that oscillates or rises
/// wants the long-wavelength channel damped and short steps, and a residual that decays at
/// 0.99+ per step wants the Fermi surface blurred. So the loop escalates rather than running
/// one setting into the iteration cap — and **says** it escalated, in the result and in the
/// error, because a number obtained under settings the caller did not choose should not look
/// like one obtained under settings they did.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ScfStage {
    /// Pulay mixing at the requested damping. Where every run starts.
    Pulay,
    /// Kerker-style preconditioning of the charge-transfer channel, with the history reset
    /// and a short step. Entered when the residual stops falling.
    KerkerDamped,
    /// The above, plus a wider smearing width. Entered when the decay is merely slow.
    Smeared,
}

impl ScfStage {
    fn describe(self) -> &'static str {
        match self {
            ScfStage::Pulay => "Pulay mixing at the requested damping",
            ScfStage::KerkerDamped => {
                "Kerker-preconditioned mixing (charge-transfer channel damped, history reset, \
                 short step)"
            }
            ScfStage::Smeared => "Kerker-preconditioned mixing with a widened smearing width",
        }
    }
}

/// Damp the **charge-transfer channel** of a density residual: a Kerker preconditioner in
/// the basis this code actually has.
///
/// Kerker's preconditioner multiplies the reciprocal-space density residual by
/// `q²/(q² + q₀²)`, which leaves short-wavelength structure alone and strongly suppresses the
/// long-wavelength component — because that component is a bulk transfer of charge from one
/// region to another, and it is what sloshes.
///
/// There is no plane-wave density here to Fourier transform. But the long-wavelength channel
/// has an exact counterpart in a minimal atomic basis: the **net atomic charges**, which are
/// the traces of the home-cell diagonal blocks. Charge sloshing *is* those numbers swinging —
/// measured directly on rocksalt NaCl at 1.1 electrons between Na and Cl. So this splits the
/// residual into the part that changes them and the part that does not, and scales only the
/// first by `kappa`. The traceless part — the short-wavelength structure, the bonding — is
/// untouched, which is the whole point of preconditioning rather than damping.
fn damp_charge_channel(
    residual: &mut [f64],
    layout: &[(usize, usize)],
    block_len: usize,
    kappa: f64,
) {
    // `residual` is the flattened `[alpha h0, alpha ht.., beta h0, beta ht..]`; only the two
    // `h0` blocks carry net atomic charge, and only their diagonals.
    let stride = residual.len() / 2;
    for spin in 0..2 {
        let base = spin * stride;
        for &(offset, norb) in layout {
            if norb == 0 {
                continue;
            }
            let mut trace = 0.0;
            for mu in 0..norb {
                let d = offset + mu;
                trace += residual[base + d * block_len + d];
            }
            // Remove `(1 − kappa)` of the trace, spread evenly over the diagonal: what is left
            // changes this atom's charge by `kappa` times as much and leaves everything else
            // exactly as it was.
            let shift = (1.0 - kappa) * trace / norb as f64;
            for mu in 0..norb {
                let d = offset + mu;
                residual[base + d * block_len + d] -= shift;
            }
        }
    }
}

/// One iteration's worth of what the SCF was doing.
#[derive(Clone, Copy, Debug)]
pub(crate) struct ScfTrace {
    energy: f64,
    /// `‖P_out − P_in‖`, the residual that is zero at a fixed point.
    residual: f64,
    /// Levels neither empty nor full — the level-crossing indicator.
    fractional: usize,
    /// Chemical potential.
    mu: f64,
    /// `max_a q_a − min_a q_a`: how far apart the net atomic charges are spread. Charge
    /// sloshing shows up here directly, as an amplitude that swings between iterations.
    charge_spread: f64,
}

/// Say what a non-converged SCF was doing, from measurements rather than from a story.
///
/// "did not converge after 400 iterations (worst criterion 1.2e4x its tolerance)" says that
/// something went wrong and nothing about what to do, which is where every periodic SCF
/// failure in 0.2.5 ended.
///
/// The quantity that decides what to do is the **convergence ratio**: fit `log(residual)`
/// against the iteration number over the tail, and `r = exp(slope)` is the factor the residual
/// is multiplied by each step. It separates the three cases without appealing to a mechanism:
///
/// * `r < 1` — converging, just slowly. The honest answer is a *number*: at `r` per step it
///   needs `log(tol/residual)/log(r)` more iterations. Diamond and silicon land here, at
///   `r ≈ 0.993`, which is roughly 1300 iterations against a default cap of 200. That is a
///   **stiff** iteration, not an unstable one, and calling it divergent (as an earlier version
///   of this message did) sent the reader after the wrong thing.
/// * `r ≈ 1` with the energy changing sign — oscillating. Report the amplitudes that are
///   actually moving: the spread of the net atomic charges and the swing in `µ`. On rocksalt
///   NaCl these are 1.1 electrons and 12 eV, with the **charge moving first and `µ` following**
///   — so this is charge sloshing, and describing it as levels being dragged across a moving
///   Fermi level has the causality backwards. NaCl converges in the end regardless.
/// * `r > 1` — genuinely diverging.
///
/// The occupation count separates level crossing from sloshing where both are present: a
/// fractional-level count that *moves* is levels changing occupancy; one that holds still
/// while the charges swing is sloshing.
fn diagnose(history: &[ScfTrace], options: &KpointOptions, n_bands: usize, p_tol: f64) -> String {
    let n = history.len();
    if n < 8 {
        return "Too few iterations to say what it was doing.".to_string();
    }
    let tail = &history[n.saturating_sub(30)..];

    // Least-squares slope of log(residual) against iteration index, over a stretch.
    let rate = |slice: &[ScfTrace]| -> Option<f64> {
        let usable: Vec<(f64, f64)> = slice
            .iter()
            .enumerate()
            .filter(|(_, t)| t.residual > 0.0 && t.residual.is_finite())
            .map(|(i, t)| (i as f64, t.residual.ln()))
            .collect();
        if usable.len() < 4 {
            return None;
        }
        let m = usable.len() as f64;
        let sx: f64 = usable.iter().map(|p| p.0).sum();
        let sy: f64 = usable.iter().map(|p| p.1).sum();
        let sxx: f64 = usable.iter().map(|p| p.0 * p.0).sum();
        let sxy: f64 = usable.iter().map(|p| p.0 * p.1).sum();
        let den = m * sxx - sx * sx;
        (den.abs() > 0.0).then(|| ((m * sxy - sx * sy) / den).exp())
    };
    // Two windows, because they can disagree and the disagreement is the finding. Silicon on a
    // 6x6x6 mesh falls at 0.9937 per step over 400 iterations — stiff but converging — while
    // any given 30-iteration window may show it rising, because the decay is punctuated by
    // episodes where the mixer is disturbed and the residual jumps back up. Reporting only the
    // tail calls that "stopped making progress"; reporting only the whole run promises a
    // convergence the long runs do not actually deliver (4000 iterations still fails).
    let overall = rate(history);
    let recent = rate(tail);
    let ratio = match (overall, recent) {
        (Some(o), Some(r)) if o < 1.0 && r >= 1.0 => Some(o.min(r).max(o)),
        (o, _) => o,
    };

    let last = tail.last().copied().unwrap_or(tail[0]);
    let (fmin, fmax) = tail.iter().fold((usize::MAX, 0usize), |(a, b), t| {
        (a.min(t.fractional), b.max(t.fractional))
    });
    let mu_swing = tail.iter().map(|t| t.mu).fold(f64::NEG_INFINITY, f64::max)
        - tail.iter().map(|t| t.mu).fold(f64::INFINITY, f64::min);
    let charge_swing = tail
        .iter()
        .map(|t| t.charge_spread)
        .fold(f64::NEG_INFINITY, f64::max)
        - tail
            .iter()
            .map(|t| t.charge_spread)
            .fold(f64::INFINITY, f64::min);
    let deltas: Vec<f64> = tail.windows(2).map(|w| w[1].energy - w[0].energy).collect();
    let sign_changes = deltas.windows(2).filter(|w| w[0] * w[1] < 0.0).count();
    let oscillating = sign_changes * 2 > deltas.len();
    let total_levels = options.mesh.points.len() * n_bands.max(1);
    let width = match options.smearing {
        Smearing::None => 0.0,
        Smearing::FermiDirac { width_ev } | Smearing::Gaussian { width_ev } => width_ev,
    };

    let mut s = format!(
        "Over the last {} iterations: residual {:.2e} -> {:.2e}; fractionally-occupied levels \
         {fmin}..{fmax} of {total_levels}; mu swung {mu_swing:.3} eV; the spread of the net \
         atomic charges swung {charge_swing:.3} e.\nThe residual is changing by a factor {} per \
         step over the whole run and {} over the last {}.\n",
        tail.len(),
        tail[0].residual,
        last.residual,
        overall.map_or("?".to_string(), |r| format!("{r:.4}")),
        recent.map_or("?".to_string(), |r| format!("{r:.4}")),
        tail.len(),
    );
    if let (Some(o), Some(r)) = (overall, recent) {
        if o < 1.0 && r >= 1.0 {
            s.push_str(
                "Those disagree, which is itself the finding: the decay is punctuated rather \
                 than steady, so the residual falls for a stretch and then jumps back up. That \
                 is the mixer being disturbed, not the iteration diverging -- and it is why \
                 simply raising max_scf may not be enough (silicon on a 6x6x6 mesh falls at \
                 0.9937 per step and still misses tolerance at 4000 iterations).\n",
            );
        }
    }

    match ratio {
        Some(r) if r < 0.9999 => {
            let remaining = ((p_tol.max(1.0e-12) / last.residual.max(1.0e-300)).ln() / r.ln())
                .ceil()
                .max(0.0);
            s.push_str(&format!(
                "Taking {r:.4} per step at face value, it needs about {remaining:.0} more \
                 iterations to reach p_tol = {p_tol:.1e} -- max_scf around {}. Stiffness at \
                 this level is what a preconditioned mixer exists to fix; this SCF has a Pulay \
                 mixer and no Kerker-style preconditioner, so a long-wavelength density error \
                 decays slowly.",
                (n as f64 + remaining).ceil() as usize
            ));
        }
        _ if oscillating => {
            s.push_str("The energy changes sign on most steps, so the iteration is oscillating. ");
            if fmax != fmin {
                s.push_str(&format!(
                    "The occupation count is moving with it, so levels are crossing the Fermi \
                     level and changing occupancy between iterations; the smearing width is \
                     {width} eV. A wider width (smearing_width_ev around 0.2) lets a level cross \
                     without its occupation jumping -- on zinc-blende ZnS that took 224 \
                     iterations down to 25."
                ));
            } else {
                s.push_str(
                    "The occupation count holds still while the charges swing, so this is charge \
                     sloshing: the density is moving charge between atoms and the Fermi level is \
                     following it, not driving it. Shorter steps (scf={'damping': 0.7}) damp it. \
                     Note that an oscillating SCF here is not necessarily a lost one -- rocksalt \
                     NaCl swings 1.1 electrons and 12 eV for many iterations and still arrives.",
                );
            }
        }
        Some(r) => s.push_str(&format!(
            "The residual is not falling ({r:.4} per step) and the energy is not oscillating, so \
             the iteration has stopped making progress rather than diverging. More iterations \
             will not help by themselves: loosen e_tol/p_tol to what the arithmetic can reach, \
             or start from a different density."
        )),
        None => s.push_str("The residual history is too short or degenerate to fit a rate to."),
    }
    s
}

/// Run a k-point sampled periodic SCF.
///
/// Unlike [`crate::pbc::scf::run_pm6_periodic`] this places no restriction on
/// cell size: sampling the Brillouin zone is precisely what lets the real-space
/// density matrix decay, so a primitive cell is usable.
pub fn run_pm6_kpoints(
    molecule: &Molecule,
    params: &Pm6Parameters,
    cell: &Cell,
    options: &KpointOptions,
) -> Result<KpointResult> {
    if cell.dimensionality() == 0 {
        return Err(Pm6Error::InvalidInput(
            "run_pm6_kpoints needs at least one periodic direction".to_string(),
        ));
    }
    reject_field(&options.scf)?;

    // A mesh with a single k-point on every periodic axis **is** Γ-only sampling, and inherits the
    // Γ pathology exactly: `P^T = P^Γ` for every translation, so the real-space density matrix
    // cannot decay and an atom exchanges with its own image through the full on-site density.
    // `run_pm6_periodic` refuses that; reaching the same sampling through this entry point has to
    // refuse it too, or the check is one an unlucky caller routes around.
    //
    // Measured on a 3 Å FH cell, `kpts = (1,1,1)` returns −3777.7 eV against a converged
    // −485.2 eV. Until this SCF gained a Pulay mixer that was hidden behind a convergence
    // failure — the iteration never settled, so the caller got an error rather than an answer.
    // Accelerating the SCF turned a loud failure into a quiet one, which is why the criterion is
    // now checked outright instead of being left to emerge.
    //
    // Through 0.2.5 the bound stopped at `n = 1`, deliberately: "beyond one point the phases do
    // cancel and the density does decay; how *fast* is a convergence question the caller owns",
    // and demanding that the Born–von Kármán supercell clear the whole cutoff "would refuse a
    // great deal of legitimate work to catch a case that is a convergence error rather than a
    // categorical one".
    //
    // **The measurement says otherwise.** Methane in a cubic cell, converged value −177.169 eV:
    //
    // | cell | 2×2×2 | 3×3×3 | 4×4×4 | 5×5×5 |
    // |---|---|---|---|---|
    // | 6 Å  | **−205.862** | −177.169 | −177.169 | −177.169 |
    // | 8 Å  | **−182.579** | −177.167 | −177.167 | −177.167 |
    // | 10 Å | −177.168 | −177.168 | −177.168 | −177.168 |
    //
    // `n = 2` is not a coarse answer, it is a different one — 28 eV out on a five-atom cell —
    // and `n = 3` is already exact. That is the categorical failure, not a convergence tail:
    // the 2×2×2 mesh reproduces a 2×2×2 supercell at Γ to every printed digit
    // (−1646.89206 / 8 = −205.86151), and *that* supercell is undersampled by the criterion
    // `run_pm6_periodic` already applies. The mesh is honest; the sampling is not.
    //
    // So the same criterion is applied to the Born–von Kármán supercell the mesh defines,
    // which is what `automatic_mesh` has documented and used for its default all along —
    // "the mesh needs `n_i · w_i ≥ cutoff` along each periodic axis" — and which an explicit
    // `kpts` bypassed entirely.
    //
    // The old objection stands as a cost, and `allow_undersampled_cell` is the answer to it:
    // a finite-difference test comparing an analytic derivative against **its own** energy is
    // a statement about differentiation and not about zone convergence, so a coarse mesh is
    // right there and the flag says so explicitly.
    //
    // It is a threshold on a decaying quantity, so it is necessary and not sufficient: 8 Å at
    // `n = 2` clears 30 Bohr by 0.24 and is still 5.4 eV out. It catches the cliff, not the tail.
    if !options.allow_undersampled_cell {
        let grid = options.mesh.grid;
        let needed = |i: usize| (options.integral_cutoff / cell.perpendicular_width(i)).ceil();
        let short = (0..3).find(|&i| {
            cell.pbc[i]
                && (grid[i].max(1) as f64) * cell.perpendicular_width(i) < options.integral_cutoff
        });
        if let Some(axis) = short {
            let span = (grid[axis].max(1) as f64) * cell.perpendicular_width(axis);
            let suggest: Vec<usize> = (0..3)
                .map(|i| if cell.pbc[i] { needed(i) as usize } else { 1 })
                .collect();
            return Err(Pm6Error::InvalidInput(format!(
                "a {grid:?} k-mesh undersamples this cell along axis {axis}: it is equivalent to \
                 a Born-von Karman supercell {span:.2} Bohr across there, inside the {:.1} Bohr \
                 integral cutoff, so the real-space density matrix cannot decay before the \
                 supercell wraps onto itself and an atom exchanges with its own image through \
                 the full on-site density. That is a different answer, not a coarser one -- \
                 measured at 28 eV on a five-atom cell. Use kpts = {suggest:?} or denser, or a \
                 larger cell, or set allow_undersampled_cell to override (which is the right \
                 choice when the mesh is deliberately coarse, e.g. comparing an analytic \
                 derivative against a finite difference of its own energy).",
                options.integral_cutoff,
            )));
        }
    }

    let basis = Basis::build(molecule, params)?;
    let nao = basis.nao;
    let pairs = PeriodicPairs::build(molecule, params, Some(cell), options.integral_cutoff)?;
    let core = build_core_blocks(molecule, &basis, params, cell, &pairs)?;
    let translations: Vec<[i32; 3]> = core.ht.iter().map(|(t, _)| *t).collect();

    // Electron count and spin split.
    let mut z_total = 0.0;
    for atom in &molecule.atoms {
        z_total += params.element(atom.z)?.core_charge;
    }
    let n_elec = z_total - options.scf.charge;
    let multiplicity = options.scf.multiplicity.max(1);
    let n_unpaired = (multiplicity - 1) as f64;
    let unrestricted = match options.scf.reference {
        Reference::Rhf => false,
        Reference::Uhf => true,
        Reference::Auto => n_unpaired > 0.0,
    };
    let (target_alpha, target_beta) = if unrestricted {
        (0.5 * (n_elec + n_unpaired), 0.5 * (n_elec - n_unpaired))
    } else {
        (0.5 * n_elec, 0.5 * n_elec)
    };
    if target_beta < -1.0e-9 {
        return Err(Pm6Error::InvalidInput(format!(
            "multiplicity {multiplicity} needs more electrons than the cell's {n_elec}"
        )));
    }

    // Neutral-atom starting density.
    let mut p_alpha = RealSpaceBlocks::zeros(nao, &translations);
    let mut p_beta = RealSpaceBlocks::zeros(nao, &translations);
    for (ia, atom) in molecule.atoms.iter().enumerate() {
        let elem = params.element(atom.z)?;
        let off = basis.atom_offset[ia];
        let n = basis.atom_norb[ia];
        if n == 0 {
            continue;
        }
        let per = elem.core_charge / n as f64;
        for mu in 0..n {
            p_alpha.h0[(off + mu, off + mu)] = 0.5 * per;
            p_beta.h0[(off + mu, off + mu)] = 0.5 * per;
        }
    }

    let damping = if options.scf.damping > 0.0 {
        options.scf.damping
    } else {
        0.3
    };
    let mut mixer = crate::dc::mixer::PulayMixer::new(8, 1.0 - damping);
    let weights: Vec<f64> = options.mesh.points.iter().map(|p| p.weight).collect();

    let mut bands = Vec::new();
    let mut occupations = Vec::new();
    let mut fermi = 0.0;
    // The β channel's own chemical potential. Under a fixed `M_s` the two spins have separate
    // electron counts and so separate `µ`, and the perturbation theory needs both: filling the β
    // response from `µ_α` would occupy the wrong states in any system where the two differ.
    let mut fermi_beta = 0.0;
    let mut entropy = 0.0;
    let mut electronic = 0.0;
    let mut phi = vec![0.0; molecule.atoms.len()];
    let mut converged = false;
    let mut iterations = 0;
    let mut energy_prev = f64::INFINITY;
    let mut last_ratio = f64::INFINITY;
    // `(energy, density residual, fractionally-occupied level count)` per iteration. Read by
    // `diagnose` when the loop runs out, and printed as it goes under `PM6_SCF_TRACE`.
    let mut residual_history: Vec<ScfTrace> = Vec::with_capacity(options.scf.max_scf);
    let trace = std::env::var("PM6_SCF_TRACE").is_ok();
    // The fallback ladder. `(offset, n_orbitals)` per atom is what the Kerker preconditioner
    // needs to find the charge-transfer channel.
    let atom_layout: Vec<(usize, usize)> = (0..molecule.atoms.len())
        .map(|ia| (basis.atom_offset[ia], basis.atom_norb[ia]))
        .collect();
    let mut stage = ScfStage::Pulay;
    let mut smearing = options.smearing;
    let mut escalations: Vec<String> = Vec::new();
    let mut stage_start = 0usize;

    for iter in 0..options.scf.max_scf {
        iterations = iter + 1;
        let mut p_tot0 = p_alpha.h0.clone();
        for (v, b) in p_tot0.as_mut_slice().iter_mut().zip(p_beta.h0.as_slice()) {
            *v += b;
        }
        let q = net_atomic_charges(molecule, &basis, params, &p_tot0)?;
        // The pair list is geometry-only, so it is the one built before the loop. This used
        // to rebuild every image pair integral here — once per SCF iteration — and clone
        // `h_core` alongside it, to call a function that reads neither.
        phi = long_range_potential(molecule, &pairs, &q, cell, &options.electrostatics)
            .ok_or_else(|| {
                Pm6Error::InvalidInput("periodic electrostatics unavailable".to_string())
            })?;

        let mut p_tot = p_alpha.clone();
        for (idx, (_, m)) in p_tot.ht.iter_mut().enumerate() {
            for (v, b) in m.as_mut_slice().iter_mut().zip(p_beta.ht[idx].1.as_slice()) {
                *v += b;
            }
        }

        let f_alpha = build_fock_blocks(
            molecule,
            &basis,
            params,
            cell,
            &pairs,
            &core,
            &p_tot0,
            &p_alpha.h0,
            &p_alpha,
            Some(&phi),
        )?;
        let f_beta = if unrestricted {
            build_fock_blocks(
                molecule,
                &basis,
                params,
                cell,
                &pairs,
                &core,
                &p_tot0,
                &p_beta.h0,
                &p_beta,
                Some(&phi),
            )?
        } else {
            f_alpha.clone()
        };

        // Diagonalise at every k.
        let solve = |f: &RealSpaceBlocks, target: f64| -> Result<SolvedChannel> {
            use rayon::prelude::*;
            // One Bloch sum and one complex diagonalisation per k, and nothing
            // couples them: the Fock matrix is fixed for this iteration and each
            // k is a separate eigenproblem. Only the Fermi search that follows
            // needs them all, and that is `O(bands)` rather than `O(N³)`.
            //
            // This is where the mesh cost lives — per-iteration time went from
            // 0.72 ms at one k-point to 1.66 ms at seventeen, almost all of it in
            // the eigensolver.
            let solved: Vec<(Vec<f64>, KPoint, Matrix, Matrix)> = options
                .mesh
                .points
                .par_iter()
                .map(|kp| {
                    let (re, im) = f.bloch(kp);
                    let (eps, vr, vi) = hermitian_eigen(&re, &im)?;
                    Ok((eps, *kp, vr, vi))
                })
                .collect::<Result<Vec<_>>>()?;
            let mut eps_all = Vec::with_capacity(solved.len());
            let mut vecs = Vec::with_capacity(solved.len());
            for (eps, kp, vr, vi) in solved {
                eps_all.push(eps);
                vecs.push((kp, vr, vi));
            }
            let mu = find_fermi(&eps_all, &weights, smearing, target);
            let occ: Vec<Vec<f64>> = eps_all
                .iter()
                .map(|b| b.iter().map(|e| smearing.occupation(*e, mu)).collect())
                .collect();
            let per_k: Vec<(KPoint, Matrix, Matrix)> = vecs
                .into_par_iter()
                .zip(&occ)
                .map(|((kp, vr, vi), o)| {
                    let (re, im) = density_at_k(&vr, &vi, o);
                    (kp, re, im)
                })
                .collect();
            Ok((eps_all, occ, mu, per_k))
        };

        let (eps_a, occ_a, mu_a, perk_a) = solve(&f_alpha, target_alpha)?;
        let (_eps_b, occ_b, mu_b, perk_b) = if unrestricted {
            solve(&f_beta, target_beta)?
        } else {
            (eps_a.clone(), occ_a.clone(), mu_a, perk_a.clone())
        };
        fermi_beta = mu_b;

        let new_alpha = back_transform(&perk_a, nao, &translations);
        let new_beta = back_transform(&perk_b, nao, &translations);

        // Energy from the pre-mix density and the Fock built from it.
        let e_alpha = electronic_energy(&p_alpha, &core, &f_alpha);
        let e_beta = electronic_energy(&p_beta, &core, &f_beta);
        let e_new = e_alpha + e_beta;

        entropy = options
            .mesh
            .points
            .iter()
            .zip(&occ_a)
            .map(|(k, o)| k.weight * o.iter().map(|f| smearing.entropy_term(*f)).sum::<f64>())
            .sum::<f64>()
            + if unrestricted {
                options
                    .mesh
                    .points
                    .iter()
                    .zip(&occ_b)
                    .map(|(k, o)| {
                        k.weight * o.iter().map(|f| smearing.entropy_term(*f)).sum::<f64>()
                    })
                    .sum::<f64>()
            } else {
                options
                    .mesh
                    .points
                    .iter()
                    .zip(&occ_a)
                    .map(|(k, o)| {
                        k.weight * o.iter().map(|f| smearing.entropy_term(*f)).sum::<f64>()
                    })
                    .sum::<f64>()
            };

        bands = eps_a.clone();
        occupations = occ_a.clone();
        fermi = mu_a;
        electronic = e_new;

        // Pulay-mix every block of both spin channels as one vector, the way the periodic
        // divide-and-conquer SCF already does. The blocks are not independent — they are one
        // density seen at different lattice translations — so extrapolating them separately would
        // let the image blocks converge to something inconsistent with the home block.
        //
        // This path used to be the one periodic SCF still on plain damping, which is why a
        // small-gap cell could sit at the iteration cap while the same system converged quickly
        // through `dc::periodic`. The mixer falls back to exactly that damping step before it has
        // history, so nothing changes for a system that was already converging in a few passes.
        let flatten = |a: &RealSpaceBlocks, b: &RealSpaceBlocks| {
            let mut v = Vec::with_capacity(2 * (a.h0.as_slice().len() * (1 + a.ht.len())));
            for src in [a, b] {
                v.extend_from_slice(src.h0.as_slice());
                for (_, m) in &src.ht {
                    v.extend_from_slice(m.as_slice());
                }
            }
            v
        };
        let old_flat = flatten(&p_alpha, &p_beta);
        let mut new_flat = flatten(&new_alpha, &new_beta);
        if stage != ScfStage::Pulay {
            // Precondition the residual, not the density: `new' = old + P(new − old)`.
            let mut residual: Vec<f64> =
                new_flat.iter().zip(&old_flat).map(|(n, o)| n - o).collect();
            damp_charge_channel(&mut residual, &atom_layout, nao, KERKER_KAPPA);
            for (n, (o, r)) in new_flat.iter_mut().zip(old_flat.iter().zip(&residual)) {
                *n = o + r;
            }
        }
        // The SCF residual, measured **before** mixing: `‖P_out − P_in‖`. This is the quantity
        // that is actually zero at a fixed point. Through 0.2.5 this loop tested the energy
        // alone and passed `p_tol` to `tolerance_ratio` as a literal `0.0`, so a density that
        // was sloshing between two arrangements with nearly equal energy could be reported as
        // converged — which is exactly the failure mode a small-gap cell has.
        let dp = {
            let n = old_flat.len().max(1) as f64;
            (old_flat
                .iter()
                .zip(&new_flat)
                .map(|(a, b)| (a - b) * (a - b))
                .sum::<f64>()
                / n)
                .sqrt()
        };
        // How many levels are neither empty nor full. A gapped insulator has none; a number
        // that stays large, or swings from iteration to iteration, is the band-crossing
        // instability that makes a narrow smearing width unable to settle.
        let fractional = occ_a
            .iter()
            .flat_map(|o| o.iter())
            .filter(|f| **f > 1.0e-3 && **f < 1.0 - 1.0e-3)
            .count();
        // How far apart the net atomic charges are. Charge sloshing is visible here directly,
        // as an amplitude that swings from iteration to iteration -- which is what it is, and
        // is measurable without any story about what drives what.
        let charge_spread = q.iter().fold(f64::NEG_INFINITY, |a, v| a.max(*v))
            - q.iter().fold(f64::INFINITY, |a, v| a.min(*v));
        residual_history.push(ScfTrace {
            energy: e_new,
            residual: dp,
            fractional,
            mu: mu_a,
            charge_spread,
        });
        if trace {
            eprintln!(
                "[scf] iter {:4}  E {:18.9} dE {:11.3e}  dP {:11.3e}  mu {:9.4}  \
                 fractional {fractional:5}  dq {charge_spread:8.4}",
                iterations,
                e_new,
                (e_new - energy_prev).abs(),
                dp,
                mu_a,
            );
        }

        let mixed = mixer.next(&old_flat, &new_flat);
        let mut cursor = 0usize;
        let mut unflatten = |dst: &mut RealSpaceBlocks| {
            let n = dst.h0.as_slice().len();
            dst.h0
                .as_mut_slice()
                .copy_from_slice(&mixed[cursor..cursor + n]);
            cursor += n;
            for (_, m) in dst.ht.iter_mut() {
                let n = m.as_slice().len();
                m.as_mut_slice().copy_from_slice(&mixed[cursor..cursor + n]);
                cursor += n;
            }
        };
        unflatten(&mut p_alpha);
        unflatten(&mut p_beta);

        // Recorded before the comparison so the value that survives the loop is the last
        // one measured. It used to be thrown away, and `ScfNotConverged` reported `NaN`.
        last_ratio = crate::scf::tolerance_ratio(
            (e_new - energy_prev).abs(),
            options.scf.e_tol,
            dp,
            options.scf.p_tol,
        );
        if iterations > 1 && last_ratio < 1.0 {
            converged = true;
            break;
        }
        energy_prev = e_new;

        // --- the fallback ladder ------------------------------------------------------
        //
        // Assessed on a window rather than on a step, because a single step says nothing:
        // the failures measured here decay for a stretch and then jump. `ratio` is the
        // factor the residual is multiplied by per iteration, fitted over the window.
        let since = iterations - stage_start;
        if since >= LADDER_WINDOW && residual_history.len() >= LADDER_WINDOW {
            let w = &residual_history[residual_history.len() - LADDER_WINDOW..];
            let r = window_ratio(w);
            let escalate = match (stage, r) {
                // Judgment B: the residual is not falling. Precondition the long-wavelength
                // channel, cut the step, and drop the history that led here.
                (ScfStage::Pulay, Some(r)) if r >= 1.0 => Some(ScfStage::KerkerDamped),
                // Judgment C: it is falling, but so slowly that the iteration cap will
                // arrive first. Blur the Fermi surface.
                (ScfStage::Pulay, Some(r)) if r > STIFF_RATIO => Some(ScfStage::KerkerDamped),
                (ScfStage::KerkerDamped, Some(r)) if r > STIFF_RATIO => Some(ScfStage::Smeared),
                _ => None,
            };
            if let Some(next) = escalate {
                escalations.push(format!(
                    "iteration {iterations}: residual x{:.4} per step over the last \
                     {LADDER_WINDOW} -> {}",
                    r.unwrap_or(f64::NAN),
                    next.describe()
                ));
                if next == ScfStage::Smeared {
                    // Wider, not arbitrary: enough to span the level spacing that is causing
                    // the trouble, and reported so the `E - TS` it minimises is not a secret.
                    smearing = match smearing {
                        Smearing::None => Smearing::FermiDirac {
                            width_ev: SMEARING_STEP,
                        },
                        Smearing::FermiDirac { width_ev } => Smearing::FermiDirac {
                            width_ev: (width_ev * 4.0).max(SMEARING_STEP),
                        },
                        Smearing::Gaussian { width_ev } => Smearing::Gaussian {
                            width_ev: (width_ev * 4.0).max(SMEARING_STEP),
                        },
                    };
                }
                mixer = crate::dc::mixer::PulayMixer::new(8, LADDER_MIXING);
                stage = next;
                stage_start = iterations;
                if trace {
                    eprintln!("[scf] {}", escalations.last().unwrap());
                }
            } else {
                stage_start = iterations;
            }
        }
    }

    if !converged {
        let ladder = if escalations.is_empty() {
            String::new()
        } else {
            format!(
                "\nThe fallback ladder ran and did not rescue it:\n  {}",
                escalations.join("\n  ")
            )
        };
        return Err(Pm6Error::InvalidInput(format!(
            "periodic SCF did not converge after {iterations} iterations (worst criterion \
             {last_ratio:.3e}x its tolerance).\n{}{ladder}",
            diagnose(&residual_history, options, nao, options.scf.p_tol)
        )));
    }
    if !escalations.is_empty() {
        // Not silent. The answer was reached under settings the caller did not choose, and in
        // the `Smeared` case under a different functional (`E − TS` at a wider width), so it
        // travels with the result and reaches both command lines.
        eprintln!(
            "pm6-rs: the SCF escalated to reach convergence -- {} ({}):\n  {}",
            stage.describe(),
            match smearing {
                Smearing::None => "no smearing".to_string(),
                Smearing::FermiDirac { width_ev } => format!("Fermi-Dirac {width_ev} eV"),
                Smearing::Gaussian { width_ev } => format!("Gaussian {width_ev} eV"),
            },
            escalations.join("\n  ")
        );
    }

    let mut p_tot0 = p_alpha.h0.clone();
    for (v, b) in p_tot0.as_mut_slice().iter_mut().zip(p_beta.h0.as_slice()) {
        *v += b;
    }
    let q = net_atomic_charges(molecule, &basis, params, &p_tot0)?;
    let core_ev = core_core_energy_periodic(molecule, params, cell, options.integral_cutoff)?;
    let mut corr_opts = options.scf.correction_options();
    corr_opts.cell = Some(*cell);
    let correction_ev = crate::corrections::correction_energy_opts(molecule, corr_opts);

    // Long-range monopole term with its double-counting correction, exactly as
    // in the Γ path.
    let positions: Vec<Vec3> = molecule.atoms.iter().map(|a| a.position).collect();
    let long_range_ev = {
        use crate::constants::PM6_EV;
        let ew = crate::pbc::ewald(
            &positions,
            &q,
            cell,
            &options.electrostatics.ewald,
            options.electrostatics.charged,
        )
        .ok_or_else(|| Pm6Error::InvalidInput("periodic electrostatics unavailable".to_string()))?;
        let mut delta = PM6_EV * ew.energy;
        for pair in &pairs.pairs {
            if pair.r > 0.0 {
                delta -= PM6_EV * q[pair.a] * q[pair.b] / pair.r;
            }
        }
        let mut double_counted = 0.0;
        for ((atom, qi), p) in molecule.atoms.iter().zip(&q).zip(&phi) {
            let z = params.element(atom.z)?.core_charge;
            double_counted += 0.5 * (z - qi) * p;
        }
        delta + double_counted
    };

    let total_ev = electronic + core_ev + correction_ev + long_range_ev;
    let n_atoms = molecule.atoms.len().max(1) as f64;

    // HOMO/LUMO across the whole mesh.
    let mut homo = f64::NEG_INFINITY;
    let mut lumo = f64::INFINITY;
    for b in &bands {
        for e in b {
            if *e <= fermi && *e > homo {
                homo = *e;
            }
            if *e > fermi && *e < lumo {
                lumo = *e;
            }
        }
    }
    let homo_ev = homo.is_finite().then_some(homo);
    let lumo_ev = lumo.is_finite().then_some(lumo);
    let band_gap_ev = match (homo_ev, lumo_ev) {
        (Some(h), Some(l)) if l > h => Some(l - h),
        _ => None,
    };

    let mut density_blocks = p_alpha.clone();
    for (v, b) in density_blocks
        .h0
        .as_mut_slice()
        .iter_mut()
        .zip(p_beta.h0.as_slice())
    {
        *v += b;
    }
    for (idx, (_, m)) in density_blocks.ht.iter_mut().enumerate() {
        for (v, b) in m.as_mut_slice().iter_mut().zip(p_beta.ht[idx].1.as_slice()) {
            *v += b;
        }
    }

    Ok(KpointResult {
        density: p_tot0,
        density_blocks,
        density_blocks_alpha: unrestricted.then(|| p_alpha.clone()),
        density_blocks_beta: unrestricted.then(|| p_beta.clone()),
        bands,
        occupations,
        fermi_ev: fermi,
        fermi_beta_ev: unrestricted.then_some(fermi_beta),
        electronic_ev: electronic,
        core_ev,
        long_range_ev,
        correction_ev,
        total_ev,
        entropy_ev: entropy,
        energy_zero_broadening_ev: total_ev + 0.5 * entropy,
        energy_per_atom_ev: total_ev / n_atoms,
        charges: q,
        homo_ev,
        lumo_ev,
        band_gap_ev,
        iterations,
        converged,
        unrestricted,
    })
}

/// Bands along a path of k points.
#[derive(Clone, Debug)]
pub struct BandPath {
    /// One list of eigenvalues (eV) per path point.
    pub bands: Vec<Vec<f64>>,
    pub fermi_ev: f64,
    pub band_gap_ev: Option<f64>,
    /// The self-consistent solution the bands were read from.
    pub scf: KpointResult,
}

/// Electronic bands along an arbitrary path in the Brillouin zone.
///
/// The path points take **no part in the self-consistency**. The density is
/// converged on `options.mesh`, the Fock matrix is rebuilt once from it, and the
/// path is then a set of non-self-consistent diagonalisations of that fixed
/// Hamiltonian. That is what a band structure is: including path points in the
/// SCF would weight the zone by wherever the plot happens to go, so a denser
/// plot would change the energy.
pub fn bands_along_path(
    molecule: &Molecule,
    params: &Pm6Parameters,
    cell: &Cell,
    options: &KpointOptions,
    path: &[[f64; 3]],
) -> Result<BandPath> {
    let scf = run_pm6_kpoints(molecule, params, cell, options)?;
    let basis = Basis::build(molecule, params)?;
    let pairs = PeriodicPairs::build(molecule, params, Some(cell), options.integral_cutoff)?;
    let core = build_core_blocks(molecule, &basis, params, cell, &pairs)?;

    // Rebuild the converged Fock. The stored density blocks are the total; the
    // spin-resolved halves are equal for a restricted solution, and for an
    // unrestricted one the α channel is what the bands are reported from —
    // stated here rather than left for the reader to infer from the numbers.
    let mut p_spin = scf.density_blocks.clone();
    for v in p_spin.h0.as_mut_slice() {
        *v *= 0.5;
    }
    for (_, m) in p_spin.ht.iter_mut() {
        for v in m.as_mut_slice() {
            *v *= 0.5;
        }
    }
    let pairs = PeriodicPairs::build(molecule, params, Some(cell), options.integral_cutoff)?;
    let phi = long_range_potential(
        molecule,
        &pairs,
        &scf.charges,
        cell,
        &options.electrostatics,
    )
    .ok_or_else(|| Pm6Error::InvalidInput("periodic electrostatics unavailable".to_string()))?;
    let fock = build_fock_blocks(
        molecule,
        &basis,
        params,
        cell,
        &pairs,
        &core,
        &scf.density,
        &p_spin.h0,
        &p_spin,
        Some(&phi),
    )?;

    let mut bands = Vec::with_capacity(path.len());
    for frac in path {
        let kp = KPoint {
            frac: *frac,
            weight: 1.0,
        };
        let (re, im) = fock.bloch(&kp);
        let (eps, _, _) = hermitian_eigen(&re, &im)?;
        bands.push(eps);
    }

    let fermi = scf.fermi_ev;
    let mut homo = f64::NEG_INFINITY;
    let mut lumo = f64::INFINITY;
    for b in &bands {
        for e in b {
            if *e <= fermi && *e > homo {
                homo = *e;
            }
            if *e > fermi && *e < lumo {
                lumo = *e;
            }
        }
    }
    let band_gap_ev = (homo.is_finite() && lumo.is_finite() && lumo > homo).then_some(lumo - homo);

    Ok(BandPath {
        bands,
        fermi_ev: fermi,
        band_gap_ev,
        scf,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bloch_sum_is_hermitian() {
        let n = 4;
        let mut blocks = RealSpaceBlocks::zeros(n, &[[1, 0, 0], [0, 1, 0]]);
        for i in 0..n {
            for j in 0..n {
                blocks.h0[(i, j)] = ((i + 2 * j) as f64).sin();
                blocks.ht[0].1[(i, j)] = ((i * 3 + j) as f64).cos() * 0.1;
                blocks.ht[1].1[(i, j)] = ((i + j * 5) as f64).sin() * 0.05;
            }
        }
        // Symmetrise the home block, as a real Hamiltonian would be.
        for i in 0..n {
            for j in 0..i {
                let v = 0.5 * (blocks.h0[(i, j)] + blocks.h0[(j, i)]);
                blocks.h0[(i, j)] = v;
                blocks.h0[(j, i)] = v;
            }
        }
        for frac in [
            [0.0, 0.0, 0.0],
            [0.25, 0.0, 0.0],
            [0.5, 0.5, 0.0],
            [0.1, -0.3, 0.0],
        ] {
            let k = KPoint { frac, weight: 1.0 };
            let (re, im) = blocks.bloch(&k);
            for i in 0..n {
                for j in 0..n {
                    assert!(
                        (re[(i, j)] - re[(j, i)]).abs() < 1.0e-12,
                        "real part must be symmetric at {frac:?}"
                    );
                    assert!(
                        (im[(i, j)] + im[(j, i)]).abs() < 1.0e-12,
                        "imaginary part must be antisymmetric at {frac:?}"
                    );
                }
            }
        }
    }

    /// At Γ every phase is zero, so the Bloch sum must reduce to the plain
    /// `H⁰ + Σ_T (H^T + (H^T)ᵀ)` with no imaginary part.
    #[test]
    fn bloch_sum_at_gamma_is_real() {
        let n = 3;
        let mut blocks = RealSpaceBlocks::zeros(n, &[[1, 0, 0]]);
        for i in 0..n {
            for j in 0..n {
                blocks.h0[(i, j)] = 1.0 + (i * j) as f64;
                blocks.ht[0].1[(i, j)] = 0.25 * (i as f64 - j as f64);
            }
        }
        let g = KPoint {
            frac: [0.0; 3],
            weight: 1.0,
        };
        let (re, im) = blocks.bloch(&g);
        assert!(im.as_slice().iter().all(|v| v.abs() < 1.0e-14));
        for i in 0..n {
            for j in 0..n {
                let want = blocks.h0[(i, j)] + blocks.ht[0].1[(i, j)] + blocks.ht[0].1[(j, i)];
                assert!((re[(i, j)] - want).abs() < 1.0e-12);
            }
        }
    }

    /// Fermi-level bisection must reproduce the requested electron count.
    #[test]
    fn fermi_level_reproduces_the_electron_count() {
        let bands = vec![
            vec![-10.0, -8.0, -2.0, 3.0, 5.0],
            vec![-9.5, -7.5, -1.5, 3.5, 5.5],
        ];
        let weights = vec![0.5, 0.5];
        for smearing in [
            Smearing::None,
            Smearing::FermiDirac { width_ev: 0.1 },
            Smearing::Gaussian { width_ev: 0.2 },
        ] {
            for target in [1.0_f64, 2.0, 3.0] {
                let mu = find_fermi(&bands, &weights, smearing, target);
                let got: f64 = bands
                    .iter()
                    .zip(&weights)
                    .map(|(b, w)| w * b.iter().map(|e| smearing.occupation(*e, mu)).sum::<f64>())
                    .sum();
                assert!(
                    (got - target).abs() < 1.0e-6,
                    "{smearing:?} target {target}: got {got} at mu = {mu}"
                );
            }
        }
    }

    /// **The** test for k-point sampling: an `n`-point mesh on the primitive
    /// cell must reproduce the Γ-point energy of the `n`-fold supercell, because
    /// the supercell's Γ point folds in exactly those k-points.
    ///
    /// This is what makes k-points worth having — the primitive cell here is far
    /// too small for Γ-only sampling, which `run_pm6_periodic` refuses outright.
    #[test]
    fn kmesh_on_a_primitive_cell_matches_the_supercell_gamma_energy() {
        use crate::pbc::scf::{run_pm6_periodic, PeriodicOptions};
        let params = Pm6Parameters::standard().unwrap();
        let ang = 1.0 / crate::constants::PM6_A0;
        let spacing = 6.0_f64;
        let chain = |n: usize| {
            let mut s = format!("{}\nchain\n", 3 * n);
            for k in 0..n {
                let x = k as f64 * spacing;
                s.push_str(&format!(
                    "O {:.6} 0.0 0.0\nH {:.6} 0.0 0.0\nH {:.6} 0.9278 0.0\n",
                    x,
                    x + 0.9584,
                    x - 0.24
                ));
            }
            Molecule::from_xyz_str(&s, 0.0).unwrap()
        };

        // Reference: a 6-cell supercell at Γ, which is converged (M2 measured
        // 3, 4, 6 and 8 cells all agreeing to 1e-6 eV per water).
        let nref = 6usize;
        let big = chain(nref);
        let big_cell = Cell::orthorhombic(nref as f64 * spacing * ang, 400.0, 400.0)
            .with_pbc([true, false, false]);
        let reference = run_pm6_periodic(&big, &params, &big_cell, &PeriodicOptions::default())
            .expect("supercell gamma")
            .total_ev
            / nref as f64;

        // The primitive cell, sampled with a k-mesh.
        let prim = chain(1);
        let prim_cell =
            Cell::orthorhombic(spacing * ang, 400.0, 400.0).with_pbc([true, false, false]);
        let mesh = KMesh::monkhorst_pack(&prim_cell, [8, 1, 1], true);
        let mut opts = KpointOptions::new(mesh);
        opts.smearing = Smearing::None;
        let r = run_pm6_kpoints(&prim, &params, &prim_cell, &opts).expect("k-point SCF");
        eprintln!(
            "per water: {} k-points {:.6} eV, {nref}-cell Γ {reference:.6} eV, D {:.3e}",
            opts.mesh.len(),
            r.total_ev,
            r.total_ev - reference
        );
        assert!(
            (r.total_ev - reference).abs() < 5.0e-3,
            "k-point energy {:.6} vs supercell Γ {reference:.6} eV per water",
            r.total_ev
        );
    }

    /// A one-point mesh is Γ, so it must reproduce the Γ-only path exactly —
    /// including its pathologies. Run on a cell large enough for Γ to be valid.
    #[test]
    fn single_point_mesh_reproduces_the_gamma_path() {
        use crate::pbc::scf::{run_pm6_periodic, PeriodicOptions};
        let params = Pm6Parameters::standard().unwrap();
        let mol = Molecule::from_xyz_str(
            "3\nwater\nO 0.0 0.0 0.0\nH 0.9584 0.0 0.0\nH -0.24 0.9278 0.0\n",
            0.0,
        )
        .unwrap();
        let cell = Cell::cubic(40.0);
        let gamma = run_pm6_periodic(&mol, &params, &cell, &PeriodicOptions::default())
            .expect("gamma")
            .total_ev;
        let mut opts = KpointOptions::new(KMesh::gamma());
        opts.smearing = Smearing::None;
        let k = run_pm6_kpoints(&mol, &params, &cell, &opts).expect("k-point");
        eprintln!("Γ path {gamma:.9} eV, 1-point mesh {:.9} eV", k.total_ev);
        assert!(
            (k.total_ev - gamma).abs() < 1.0e-6,
            "a single-point mesh must reproduce the Γ path: {} vs {gamma}",
            k.total_ev
        );
    }

    /// Denser sampling must converge, and the converged value must not depend on
    /// how dense beyond that.
    #[test]
    fn energy_converges_with_mesh_density() {
        let params = Pm6Parameters::standard().unwrap();
        let ang = 1.0 / crate::constants::PM6_A0;
        let mol = Molecule::from_xyz_str(
            "3\nwater\nO 0.0 0.0 0.0\nH 0.9584 0.0 0.0\nH -0.24 0.9278 0.0\n",
            0.0,
        )
        .unwrap();
        let cell = Cell::orthorhombic(6.0 * ang, 400.0, 400.0).with_pbc([true, false, false]);
        let mut previous: Option<f64> = None;
        for n in [4usize, 6, 8, 12] {
            let mut opts = KpointOptions::new(KMesh::monkhorst_pack(&cell, [n, 1, 1], true));
            opts.smearing = Smearing::None;
            let r = run_pm6_kpoints(&mol, &params, &cell, &opts).expect("k-point SCF");
            if let Some(p) = previous {
                assert!(
                    (r.total_ev - p).abs() < 2.0e-2,
                    "energy still moving at {n} k-points: {} vs {p}",
                    r.total_ev
                );
            }
            previous = Some(r.total_ev);
        }
    }

    /// Smearing must reduce to sharp filling as the width goes to zero.
    #[test]
    fn smearing_approaches_sharp_filling() {
        let e = -1.0;
        let fermi = 0.0;
        for w in [1.0_f64, 0.1, 0.01, 0.001] {
            let f = Smearing::FermiDirac { width_ev: w }.occupation(e, fermi);
            assert!(f > 0.5, "below the Fermi level the occupation exceeds 1/2");
            if w <= 0.01 {
                assert!(
                    (f - 1.0).abs() < 1.0e-40,
                    "at width {w} the occupation should be indistinguishable from 1, got {f}"
                );
            }
        }
        assert_eq!(Smearing::None.occupation(-1.0, 0.0), 1.0);
        assert_eq!(Smearing::None.occupation(1.0, 0.0), 0.0);
    }
}
