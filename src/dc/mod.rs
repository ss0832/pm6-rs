// SPDX-License-Identifier: GPL-3.0-or-later

//! Divide-and-conquer SCF: linear-scaling PM6.
//!
//! # The idea
//!
//! Diagonalising the Fock matrix is `O(N³)`, which is what stops a conventional
//! SCF at a few thousand atoms. Yang's divide-and-conquer replaces the one large
//! diagonalisation with many small ones: the system is cut into **core** regions,
//! each core is grown by a **buffer** of surrounding atoms, and the local Fock
//! matrix of core ∪ buffer is diagonalised on its own. The global density is
//! then reassembled from the core parts.
//!
//! Cost becomes `O(N)` at fixed subsystem size, because the number of
//! subsystems grows linearly and each costs a constant amount.
//!
//! # What makes it correct rather than merely fast
//!
//! Two things.
//!
//! **A common Fermi level.** Each subsystem is diagonalised independently, so
//! nothing stops charge sloshing between them unless they share one chemical
//! potential. `μ` is found by bisecting on the total electron count summed over
//! all subsystems — the one global quantity that survives the partitioning.
//!
//! **A partition that sums to one.** The global density is
//! `P = Σ_α D^α ∘ P^α` with `D^α_{ab}` equal to 1 when both atoms are in the
//! core of `α`, ½ when one is core and one is buffer, and 0 otherwise.
//!
//! The textbook rule leaves those weights summing to ½ rather than 1 for some
//! pairs, and the reason is worth stating because it is not obvious. Atom `b`
//! lies in the buffer of `a`'s subsystem when it is within the buffer radius of
//! **some** core atom of that subsystem — not necessarily of `a` itself. So `b`
//! can see `a`'s subsystem without `a` seeing `b`'s, and the pair collects one
//! ½ instead of two. Left alone that silently halves those density elements.
//!
//! The weights are therefore normalised by their own sum, which makes
//! `Σ_α D^α = 1` true by construction for every pair any subsystem sees. A pair
//! seen by exactly one subsystem then uses that subsystem's estimate in full,
//! which is the right thing to do: it is the only estimate there is. Pairs no
//! subsystem sees are dropped, and that — not the weighting — is the
//! divide-and-conquer approximation.
//!
//! # The approximation, and how to check it
//!
//! The error is entirely in the buffer radius: an orbital pair whose density
//! matrix element has not decayed within the buffer is described by a subsystem
//! that cannot see all of its environment. That is checkable by increasing the
//! radius, and [`DcOptions::buffer_radius`] is the single knob that does it —
//! the tests here pin the convergence rather than asserting a fixed tolerance.

pub mod farfield;
pub mod gradient;
pub mod mixer;
pub mod periodic;

use std::collections::HashMap;

use crate::basis::Basis;
use crate::constants::PM6_EV;
use crate::error::{Pm6Error, Result};
use crate::linalg::{symmetric_eigen, Matrix};
use crate::math::Vec3;
use crate::params::Pm6Parameters;
use crate::pbc::fock::{build_fock_spin_periodic, net_atomic_charges};
use crate::pbc::hamiltonian::{build_core_periodic, PeriodicCore};
use crate::scf::{Pm6Options, Reference};
use crate::system::Molecule;

/// Divide-and-conquer settings.
#[derive(Clone, Copy, Debug)]
pub struct DcOptions {
    /// Target number of atoms in each subsystem **core**. The partition splits
    /// until every core is at most this size.
    pub core_size: usize,
    /// Buffer radius (Bohr) grown around each core. This is the accuracy knob
    /// for the *density*: the density matrix must decay within it.
    pub buffer_radius: f64,
    /// Range (Bohr) of the full NDDO two-centre integrals. Beyond it the pair
    /// interaction is monopole only and goes through [`farfield`].
    ///
    /// This is the accuracy knob for the *Hamiltonian*, and it is what makes the
    /// method linear scaling at all: without it both the core Hamiltonian and
    /// every Fock build enumerate all `N(N−1)/2` pairs, and no amount of
    /// decomposing the diagonalisation helps.
    pub integral_cutoff: f64,
    /// Opening angle of the far-field multipole tree. Smaller is more accurate
    /// and slower; `0` makes the far field exact direct summation, at `O(N²)`.
    pub far_field_theta: f64,
    /// Electronic temperature (eV) for the common Fermi level. A small non-zero
    /// value keeps the level search smooth and differentiable, which the
    /// gradient needs. It is not a temperature: a state with a level that it leaves
    /// partly filled is refused ([`refuse_partly_filled`]).
    pub fermi_width_ev: f64,
    /// Density mixing factor for the DC iteration.
    pub damping: f64,
}

impl Default for DcOptions {
    fn default() -> Self {
        Self {
            core_size: 8,
            // ~5.3 Å: beyond where a density matrix element between valence orbitals of a saturated
            // system has decayed. In a conjugated one it has not; see docs/scope.md.
            buffer_radius: 10.0,
            // ~16 Å. Past this the Klopman–Ohno screening has died to a part in
            // 10⁵ and the pair term is a bare `1/R` to the same accuracy, so the
            // multipole channels that the cutoff discards really are negligible.
            integral_cutoff: 30.0,
            far_field_theta: 0.35,
            fermi_width_ev: 0.05,
            damping: 0.3,
        }
    }
}

impl DcOptions {
    /// Refuse settings that describe no calculation.
    pub(crate) fn check(&self) -> Result<()> {
        // Written so that a value that is not a number fails too.
        let sound = self.core_size > 0
            && self.buffer_radius >= 0.0
            && self.integral_cutoff > 0.0
            && self.far_field_theta >= 0.0
            && self.fermi_width_ev > 0.0
            && (0.0..1.0).contains(&self.damping);
        if sound {
            Ok(())
        } else {
            Err(Pm6Error::InvalidInput(format!(
                "divide-and-conquer needs a core size, an integral cutoff and a Fermi width above \
                 zero, a buffer radius and an opening angle that are not negative, and a damping \
                  in [0, 1); got {self:?}"
            )))
        }
    }

    /// Settings that make the Hamiltonian exact: no integral cutoff and a
    /// directly summed far field. `O(N²)`, and the reference the truncated path
    /// is checked against.
    pub fn exact_hamiltonian(self) -> Self {
        Self {
            integral_cutoff: 1.0e6,
            far_field_theta: 0.0,
            ..self
        }
    }
}

/// The long-range monopole potential at each atom of a **molecule** (eV/e), and
/// the corresponding energy (Hartree).
///
/// The periodic path computes the potential of *everything* by Ewald and then
/// subtracts the pairs the short-range integrals already carry, because a
/// periodic lattice sum cannot be restricted to far pairs without losing its
/// convergence. A finite system has no such constraint, so the tree is asked for
/// the far pairs directly — which makes an all-near system return exactly zero
/// instead of a small approximation residual.
fn molecular_long_range_potential(
    positions: &[Vec3],
    charges: &[f64],
    theta: f64,
    cutoff: f64,
) -> (Vec<f64>, f64) {
    let ff = farfield::far_field(positions, charges, theta, cutoff);
    let phi: Vec<f64> = ff.potential.iter().map(|p| p * PM6_EV).collect();
    (phi, ff.energy)
}

/// A divide-and-conquer partition of a system.
#[derive(Clone, Debug)]
pub struct Partition {
    /// Core atom indices per subsystem. Every atom appears in exactly one core.
    pub cores: Vec<Vec<usize>>,
    /// Core ∪ buffer atom indices per subsystem, sorted.
    pub regions: Vec<Vec<usize>>,
}

impl Partition {
    pub fn len(&self) -> usize {
        self.cores.len()
    }
    pub fn is_empty(&self) -> bool {
        self.cores.is_empty()
    }

    /// Every atom must be in exactly one core — the property the partition
    /// weights depend on.
    pub fn covers_every_atom_once(&self, natoms: usize) -> bool {
        let mut seen = vec![0usize; natoms];
        for core in &self.cores {
            for a in core {
                seen[*a] += 1;
            }
        }
        seen.iter().all(|c| *c == 1)
    }

    /// `Σ_α w^α_{ab}` for every atom pair that any subsystem sees, using the raw
    /// 1 / ½ / 0 rule.
    ///
    /// This is what the per-subsystem weights are divided by, so that they sum
    /// to one.
    ///
    /// Stored sparsely, keyed by the pair. A dense `natoms × natoms` array is
    /// the obvious representation and is `O(N²)` in both time and memory — for
    /// 10 000 atoms that is 800 MB of mostly zeros, in the setup phase of a
    /// method whose entire point is not to be quadratic. The pairs that actually
    /// occur number `O(N × region size)`.
    pub fn raw_weight_sums(&self) -> HashMap<(usize, usize), f64> {
        let mut sums: HashMap<(usize, usize), f64> = HashMap::new();
        for (core, region) in self.cores.iter().zip(&self.regions) {
            let in_core: Vec<bool> = region.iter().map(|a| core.contains(a)).collect();
            for (i, &a) in region.iter().enumerate() {
                for (j, &b) in region.iter().enumerate() {
                    let w = raw_weight(in_core[i], in_core[j]);
                    if w > 0.0 {
                        *sums.entry((a, b)).or_insert(0.0) += w;
                    }
                }
            }
        }
        sums
    }
}

/// Flat indices of the density elements a divide-and-conquer solution can ever
/// make non-zero: the orbital pairs that share a subsystem.
///
/// This is what the density mixer works on, and it is the difference between a
/// linear-scaling method and a quadratic one. Mixing the dense matrix keeps a
/// history of `depth` full `N_AO²` vectors — at 1500 atoms that is over a
/// gigabyte, and the mixer alone took 2.7 s of a 7 s iteration while every other
/// stage was comfortably linear. The support is `O(N × region²)`, so the same
/// history costs a fixed amount per atom.
///
/// Nothing is lost by restricting to it. A density element between orbitals that
/// no subsystem sees is never written, because it is produced only by a local
/// diagonalisation and there is no local problem containing both.
fn density_support(part: &Partition, basis: &Basis) -> Vec<usize> {
    let nao = basis.nao;
    // Collect and deduplicate by sorting, rather than by marking a dense `nao x nao` bitmap.
    //
    // The bitmap was `O(N^2)` **memory** in the setup of a linear-scaling method: at 10 000 atoms
    // it is a multi-gigabyte allocation whose only purpose is to answer "have I seen this pair",
    // and the answer is needed for `O(N)` pairs. Sorting the `O(N)` candidates and running
    // `dedup` gives the same list — the function already sorted before returning — in memory
    // proportional to the support itself.
    let mut out = Vec::new();
    for region in &part.regions {
        for &a in region {
            let (oa, na) = (basis.atom_offset[a], basis.atom_norb[a]);
            for &b in region {
                let (ob, nb) = (basis.atom_offset[b], basis.atom_norb[b]);
                for p in 0..na {
                    for q in 0..nb {
                        out.push((oa + p) * nao + (ob + q));
                    }
                }
            }
        }
    }
    out.sort_unstable();
    out.dedup();
    out
}

/// The textbook divide-and-conquer weight for one atom pair in one subsystem.
#[inline]
fn raw_weight(a_core: bool, b_core: bool) -> f64 {
    match usize::from(a_core) + usize::from(b_core) {
        2 => 1.0,
        1 => 0.5,
        _ => 0.0,
    }
}

/// Recursive coordinate bisection: split the longest axis at the median until
/// every group is at most `target` atoms.
///
/// Chosen over a fixed grid because it adapts to the shape of the system — a
/// long thin molecule and a compact one both get compact, similarly sized cores,
/// which is what keeps the subsystem cost constant.
fn bisect(indices: Vec<usize>, positions: &[Vec3], target: usize, out: &mut Vec<Vec<usize>>) {
    if indices.len() <= target.max(1) {
        out.push(indices);
        return;
    }
    // Longest extent decides the split axis.
    let mut lo = [f64::INFINITY; 3];
    let mut hi = [f64::NEG_INFINITY; 3];
    for &i in &indices {
        for k in 0..3 {
            let v = positions[i].get(k);
            lo[k] = lo[k].min(v);
            hi[k] = hi[k].max(v);
        }
    }
    let axis = (0..3)
        .max_by(|a, b| {
            (hi[*a] - lo[*a])
                .partial_cmp(&(hi[*b] - lo[*b]))
                .unwrap_or(std::cmp::Ordering::Equal)
        })
        .unwrap_or(0);
    let mut sorted = indices;
    sorted.sort_by(|a, b| {
        positions[*a]
            .get(axis)
            .partial_cmp(&positions[*b].get(axis))
            .unwrap_or(std::cmp::Ordering::Equal)
    });
    let mid = sorted.len() / 2;
    let right = sorted.split_off(mid);
    bisect(sorted, positions, target, out);
    bisect(right, positions, target, out);
}

/// Build a divide-and-conquer partition of a molecule.
///
/// The buffer search goes through the cell-list neighbour finder rather than
/// scanning every atom against every core. The naive scan is `O(N²)`, which is
/// the one thing a linear-scaling method cannot afford in its own setup — and it
/// is easy to miss, because at a few hundred atoms it is a rounding error next
/// to the integrals.
pub fn partition(molecule: &Molecule, options: &DcOptions) -> Partition {
    let positions: Vec<Vec3> = molecule.atoms.iter().map(|a| a.position).collect();
    let mut cores = Vec::new();
    bisect(
        (0..positions.len()).collect(),
        &positions,
        options.core_size,
        &mut cores,
    );

    let list = crate::neighbors::NeighborList::build(&positions, None, options.buffer_radius);
    let regions = cores
        .iter()
        .map(|core| {
            let mut region: Vec<usize> = core.clone();
            for &c in core {
                for (j, _) in list.neighbors_of(c) {
                    region.push(*j);
                }
            }
            region.sort_unstable();
            region.dedup();
            region
        })
        .collect();

    Partition { cores, regions }
}

/// Result of a divide-and-conquer SCF.
#[derive(Clone, Debug)]
pub struct DcResult {
    pub density: Matrix,
    pub spin_density: Option<Matrix>,
    pub electronic_ev: f64,
    pub core_ev: f64,
    pub correction_ev: f64,
    pub total_ev: f64,
    pub heat_of_formation_kcal: f64,
    /// The common chemical potential (eV) that fixes the electron count.
    pub fermi_ev: f64,
    pub charges: Vec<f64>,
    pub subsystems: usize,
    /// Largest subsystem size (atoms) — what sets the per-subsystem cost.
    pub largest_region: usize,
    pub iterations: usize,
    pub converged: bool,
    pub unrestricted: bool,
}

/// Whether every region is the whole molecule.
pub fn undivided(part: &Partition, natoms: usize) -> bool {
    part.regions.iter().all(|r| r.len() == natoms)
}

/// Fermi–Dirac occupation.
#[inline]
fn occupation(e: f64, mu: f64, width: f64) -> f64 {
    if width <= 0.0 {
        return if e < mu { 1.0 } else { 0.0 };
    }
    let x = (e - mu) / width;
    if x > 40.0 {
        0.0
    } else if x < -40.0 {
        1.0
    } else {
        1.0 / (1.0 + x.exp())
    }
}

/// The geometry-only part of a subsystem: everything that does not change between
/// SCF iterations.
///
/// Built once, before the loop. `partition_weights` in particular is `O(n_ao^2)` per
/// subsystem with a hash lookup per orbital pair, and it depends only on the partition.
struct LocalSetup {
    /// AO indices of the region, in global numbering.
    aos: Vec<usize>,
    /// Partition weight for each (local) orbital pair.
    weight: Matrix,
}

/// A diagonalised subsystem.
struct Local {
    /// AO indices of the region, in global numbering.
    aos: Vec<usize>,
    /// Partition weight for each (local) orbital pair.
    weight: Matrix,
    eps: Vec<f64>,
    coeff: Matrix,
    /// `sum_i w_ii c_i(band)^2` per band — the core-weighted norm the electron count
    /// needs. Independent of the chemical potential, so the Fermi bisection must not
    /// recompute it: doing so cost a factor of `n_ao` on every one of its 200 steps.
    core_norm: Vec<f64>,
}

/// Build the normalised partition weight matrix `D^α` for one subsystem, at
/// orbital resolution.
///
/// `atoms` and `is_core` describe the subsystem's region atom by atom; `sums`
/// is [`Partition::raw_weight_sums`]. `norb` gives each region atom's orbital
/// count, so the atom weight is replicated over its orbital block.
fn partition_weights(
    atoms: &[usize],
    is_core: &[bool],
    norb: &[usize],
    sums: &HashMap<(usize, usize), f64>,
) -> Matrix {
    let nao: usize = norb.iter().sum();
    let mut w = Matrix::zeros(nao, nao);
    let mut oi = 0;
    for (i, &a) in atoms.iter().enumerate() {
        let mut oj = 0;
        for (j, &b) in atoms.iter().enumerate() {
            let raw = raw_weight(is_core[i], is_core[j]);
            let s = sums.get(&(a, b)).copied().unwrap_or(0.0);
            let v = if raw > 0.0 && s > 0.0 { raw / s } else { 0.0 };
            for p in 0..norb[i] {
                for q in 0..norb[j] {
                    w[(oi + p, oj + q)] = v;
                }
            }
            oj += norb[j];
        }
        oi += norb[i];
    }
    w
}

/// Most of `Σ f (1 − f)` that a common level may leave. A gap of 0.5 eV or more stays below it at
/// the default width.
const PARTLY_FILLED: f64 = 0.02;

/// Refuse a state with a partly filled level at the Fermi energy.
///
/// Divide-and-conquer fills all levels from one Fermi energy. Where a level is degenerate and not
/// full, as the π level of OH or NO, that puts a fraction of an electron into each of its
/// orbitals, which is no determinant and lies electron volts above the state of the full SCF.
pub(crate) fn refuse_partly_filled(amount: f64) -> Result<()> {
    if amount <= PARTLY_FILLED {
        return Ok(());
    }
    Err(Pm6Error::InvalidInput(format!(
        "divide-and-conquer fills all levels from one Fermi energy, and here a level at that \
         energy stays partly filled (sum of f(1-f) = {amount:.3}): it is degenerate, as in many \
         radicals and atoms, or the gap is next to zero, or a conjugated system was cut where \
         its electrons are shared. That is no state of the full SCF, and its energy can be \
         electron volts off. Use the full SCF for this system, or a larger `buffer_radius`."
    )))
}

/// `Σ f (1 − f)` over the levels of one spin: zero where each is full or empty.
fn partly_filled(locals: &[Local], mu: f64, width: f64) -> f64 {
    let share = |l: &Local| -> f64 {
        l.eps
            .iter()
            .zip(&l.core_norm)
            .map(|(e, norm)| {
                let f = occupation(*e, mu, width);
                norm * f * (1.0 - f)
            })
            .sum()
    };
    locals.iter().map(share).sum()
}

/// Total electron count implied by a chemical potential.
fn electron_count(locals: &[Local], mu: f64, width: f64, spin_weight: f64) -> f64 {
    let mut n = 0.0;
    for l in locals {
        for (band, e) in l.eps.iter().enumerate() {
            let f = occupation(*e, mu, width);
            if f <= 1.0e-14 {
                continue;
            }
            // The core-weighted norm does not depend on `mu`, so it is computed once per band
            // in `solve_subsystems` rather than on each of the 200 bisection steps.
            n += spin_weight * f * l.core_norm[band];
        }
    }
    n
}

/// Find the common Fermi level by bisection on the total electron count.
fn common_fermi(locals: &[Local], target: f64, width: f64, spin_weight: f64) -> f64 {
    // Far enough out for a channel with no electrons at any width.
    let margin = 20.0 + 50.0 * width;
    let mut lo = locals
        .iter()
        .flat_map(|l| l.eps.iter())
        .fold(f64::INFINITY, |m, e| m.min(*e))
        - margin;
    let mut hi = locals
        .iter()
        .flat_map(|l| l.eps.iter())
        .fold(f64::NEG_INFINITY, |m, e| m.max(*e))
        + margin;
    for _ in 0..200 {
        let mid = 0.5 * (lo + hi);
        if electron_count(locals, mid, width, spin_weight) < target {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    0.5 * (lo + hi)
}

/// Assemble the global density from the subsystem densities, into a reused
/// buffer.
///
/// Only the support is cleared, not the whole matrix. Everything outside it is
/// zero and stays zero — nothing ever writes there — so clearing it would be
/// `O(N²)` work to overwrite zeros with zeros.
fn assemble_density_into(
    p: &mut Matrix,
    locals: &[Local],
    support: &[usize],
    mu: f64,
    width: f64,
    spin_weight: f64,
) {
    for &i in support {
        p.as_mut_slice()[i] = 0.0;
    }
    accumulate_density(p, locals, mu, width, spin_weight);
}

fn accumulate_density(p: &mut Matrix, locals: &[Local], mu: f64, width: f64, spin_weight: f64) {
    for l in locals {
        let n = l.aos.len();
        for (band, e) in l.eps.iter().enumerate() {
            let f = occupation(*e, mu, width);
            if f <= 1.0e-14 {
                continue;
            }
            let fw = spin_weight * f;
            for i in 0..n {
                let ci = l.coeff[(i, band)];
                if ci == 0.0 {
                    continue;
                }
                for j in 0..n {
                    let w = l.weight[(i, j)];
                    if w == 0.0 {
                        continue;
                    }
                    p[(l.aos[i], l.aos[j])] += fw * w * ci * l.coeff[(j, band)];
                }
            }
        }
    }
}

/// Build every subsystem's geometry-only data, once.
fn subsystem_setups(
    basis: &Basis,
    part: &Partition,
    sums: &HashMap<(usize, usize), f64>,
) -> Vec<LocalSetup> {
    let mut out = Vec::with_capacity(part.len());
    for (core, region) in part.cores.iter().zip(&part.regions) {
        // `core.contains(a)` is a linear scan, and it used to run inside a per-region
        // loop on every SCF iteration. A membership set makes it a lookup, once.
        let core_set: std::collections::HashSet<usize> = core.iter().copied().collect();
        let is_core: Vec<bool> = region.iter().map(|a| core_set.contains(a)).collect();
        let norb: Vec<usize> = region.iter().map(|a| basis.atom_norb[*a]).collect();
        let mut aos = Vec::new();
        for &atom in region {
            let off = basis.atom_offset[atom];
            for mu in 0..basis.atom_norb[atom] {
                aos.push(off + mu);
            }
        }
        if aos.is_empty() {
            continue;
        }
        out.push(LocalSetup {
            weight: partition_weights(region, &is_core, &norb, sums),
            aos,
        });
    }
    out
}

/// Diagonalise every subsystem's local Fock matrix.
///
/// The subsystems are independent, so this runs on rayon — but the results are collected
/// **in subsystem order** rather than reduced as they arrive, so the density assembled from
/// them is summed in a fixed order and the run is bit-reproducible. Divide-and-conquer is a
/// molecular path, and a molecular energy that changed in its last bits from run to run
/// would be a worse bug than the time it saves.
///
/// faer's own rayon pool is left out of it: each local eigensolve is small, so nesting a
/// second layer of threads inside this one oversubscribes the machine. `symmetric_eigen_seq`
/// pins the inner work to one thread.
fn solve_subsystems(f: &Matrix, setups: &[LocalSetup]) -> Result<Vec<Local>> {
    use rayon::prelude::*;
    setups
        .par_iter()
        .map(|s| -> Result<Local> {
            let n = s.aos.len();
            let mut local = Matrix::zeros(n, n);
            for i in 0..n {
                for j in 0..n {
                    local[(i, j)] = f[(s.aos[i], s.aos[j])];
                }
            }
            let (eps, coeff) = symmetric_eigen(&local)?;
            // `sum_i w_ii c_i(band)^2`, hoisted out of the Fermi bisection.
            let core_norm: Vec<f64> = (0..eps.len())
                .map(|band| {
                    (0..n)
                        .map(|i| s.weight[(i, i)] * coeff[(i, band)] * coeff[(i, band)])
                        .sum()
                })
                .collect();
            Ok(Local {
                aos: s.aos.clone(),
                weight: s.weight.clone(),
                eps,
                coeff,
                core_norm,
            })
        })
        .collect()
}

/// Run a divide-and-conquer PM6 SCF on a molecule.
///
/// RHF and UHF are on the same footing: the unrestricted path carries two
/// spin-resolved densities through the identical subsystem machinery, with a
/// separate chemical potential per spin channel so the requested `M_s` is held.
pub fn run_pm6_dc(
    molecule: &Molecule,
    params: &Pm6Parameters,
    options: &Pm6Options,
    dc: &DcOptions,
) -> Result<DcResult> {
    use crate::constants::EV_TO_KCAL;

    dc.check()?;
    let basis = Basis::build(molecule, params)?;
    let nao = basis.nao;
    // The core Hamiltonian is built with a cutoff and no cell — the periodic
    // builder's `None` case is exactly a truncated molecular one, so the two
    // paths share an implementation rather than agreeing by inspection.
    let mut core_ham: PeriodicCore =
        build_core_periodic(molecule, &basis, params, None, dc.integral_cutoff)?;
    // External field: the same one-electron term the dense path adds, on the same operator.
    // A periodic cell is refused upstream, so this is always the molecular case.
    if let Some(f) = options.electric_field {
        crate::dipole::add_field_to_core(&mut core_ham.h_core, molecule, params, &basis, f)?;
    }
    let positions: Vec<Vec3> = molecule.atoms.iter().map(|a| a.position).collect();
    let part = partition(molecule, dc);
    let natoms = molecule.atoms.len();
    if !part.covers_every_atom_once(natoms) {
        return Err(Pm6Error::InvalidInput(
            "divide-and-conquer partition does not cover every atom exactly once".to_string(),
        ));
    }
    let sums = part.raw_weight_sums();

    let (charge, multiplicity) = crate::scf::charge_and_multiplicity(molecule, options)?;
    let (n_alpha, n_beta) =
        crate::scf::count_electrons(molecule, params, nao, charge, multiplicity)?;
    let unrestricted = match options.reference {
        Reference::Rhf if n_alpha != n_beta => {
            return Err(Pm6Error::InvalidInput(
                "RHF requested for an open-shell system; use UHF or Auto".to_string(),
            ))
        }
        Reference::Rhf => false,
        Reference::Uhf => true,
        Reference::Auto => n_alpha != n_beta,
    };
    let (target_a, target_b) = (n_alpha as f64, n_beta as f64);

    // Neutral-atom starting density.
    let mut p_alpha = Matrix::zeros(nao, nao);
    let mut p_beta = Matrix::zeros(nao, nao);
    for (ia, atom) in molecule.atoms.iter().enumerate() {
        let elem = params.element(atom.z)?;
        let off = basis.atom_offset[ia];
        let n = basis.atom_norb[ia];
        if n == 0 {
            continue;
        }
        let per = elem.core_charge / n as f64;
        for mu in 0..n {
            p_alpha[(off + mu, off + mu)] = 0.5 * per;
            p_beta[(off + mu, off + mu)] = 0.5 * per;
        }
    }
    if undivided(&part, natoms) {
        // Every region is the whole molecule: these are the equations of the full SCF, and its
        // search for the ground state is there to be had.
        let full = crate::scf::run_pm6(molecule, params, options)?;
        for (i, total) in full.density.as_slice().iter().enumerate() {
            let spin = full.spin_density.as_ref().map_or(0.0, |s| s.as_slice()[i]);
            p_alpha.as_mut_slice()[i] = 0.5 * (total + spin);
            p_beta.as_mut_slice()[i] = 0.5 * (total - spin);
        }
    } else if charge != 0.0 || n_alpha != n_beta {
        // The electrons and the spin that there are, spread as in the neutral atoms.
        let present: f64 = 2.0 * (0..nao).map(|i| p_alpha[(i, i)]).sum::<f64>();
        if present > 0.0 {
            for i in 0..nao {
                let share = 2.0 * p_alpha[(i, i)] / present;
                p_alpha[(i, i)] = share * n_alpha as f64;
                p_beta[(i, i)] = share * n_beta as f64;
            }
        }
    }

    let mut energy_prev = f64::INFINITY;
    let mut last_ratio = f64::INFINITY;
    let mut electronic = 0.0;
    let mut fermi = 0.0;
    let mut converged = false;
    let mut open = 0.0;
    let mut iterations = 0;
    let mut phi = vec![0.0; natoms];
    let mut far_total = 0.0;
    let support = density_support(&part, &basis);
    // Geometry-only, so built once rather than on every SCF iteration.
    let setups = subsystem_setups(&basis, &part, &sums);
    let damping = if options.damping > 0.0 {
        options.damping
    } else {
        dc.damping
    };
    let mut mixer = mixer::PulayMixer::new(8, 1.0 - damping);

    // Scratch buffers reused across iterations. Each is `N_AO²`, so allocating
    // them per iteration is a quadratic cost inside an otherwise linear loop —
    // small next to a diagonalisation, and not small next to the linear work
    // that replaced it.
    let mut p_tot = Matrix::zeros(nao, nao);
    let mut new_a = Matrix::zeros(nao, nao);
    let mut new_b = Matrix::zeros(nao, nao);

    for iter in 0..options.max_scf {
        iterations = iter + 1;
        crate::interrupt::check()?;
        {
            // Only the support can be non-zero: everything outside it is zero in both spin
            // densities and nothing ever writes there. Walking the whole `N_AO^2` buffer to add
            // zero to zero was the other surviving quadratic term in this loop.
            let (dst, a, b) = (p_tot.as_mut_slice(), p_alpha.as_slice(), p_beta.as_slice());
            for &i in &support {
                dst[i] = a[i] + b[i];
            }
        }
        let q = net_atomic_charges(molecule, &basis, params, &p_tot)?;
        let (new_phi, new_far) =
            molecular_long_range_potential(&positions, &q, dc.far_field_theta, dc.integral_cutoff);
        phi = new_phi;
        far_total = new_far;

        let f_alpha = build_fock_spin_periodic(
            molecule,
            &basis,
            params,
            &core_ham,
            &p_tot,
            &p_alpha,
            Some(&phi),
        )?;
        // For a restricted reference the two spin Fock matrices are the same
        // object, not a copy of it.
        let f_beta = if unrestricted {
            Some(build_fock_spin_periodic(
                molecule,
                &basis,
                params,
                &core_ham,
                &p_tot,
                &p_beta,
                Some(&phi),
            )?)
        } else {
            None
        };
        let f_beta_ref = f_beta.as_ref().unwrap_or(&f_alpha);

        let e_new = 0.5
            * (p_alpha.frobenius_dot(&core_ham.h_core)
                + p_alpha.frobenius_dot(&f_alpha)
                + p_beta.frobenius_dot(&core_ham.h_core)
                + p_beta.frobenius_dot(f_beta_ref));

        let loc_a = solve_subsystems(&f_alpha, &setups)?;
        let mu_a = common_fermi(&loc_a, target_a, dc.fermi_width_ev, 1.0);
        assemble_density_into(&mut new_a, &loc_a, &support, mu_a, dc.fermi_width_ev, 1.0);
        open = partly_filled(&loc_a, mu_a, dc.fermi_width_ev);
        let mu_b = if unrestricted {
            let loc_b = solve_subsystems(f_beta_ref, &setups)?;
            let mu_b = common_fermi(&loc_b, target_b, dc.fermi_width_ev, 1.0);
            assemble_density_into(&mut new_b, &loc_b, &support, mu_b, dc.fermi_width_ev, 1.0);
            open += partly_filled(&loc_b, mu_b, dc.fermi_width_ev);
            mu_b
        } else {
            new_b.as_mut_slice().copy_from_slice(new_a.as_slice());
            mu_a
        };
        fermi = if unrestricted {
            0.5 * (mu_a + mu_b)
        } else {
            mu_a
        };

        // Pulay-mix both spin channels as one vector, so the two stay consistent
        // with each other. Mixing them independently lets α and β drift apart on
        // an open-shell system, which shows up as a spin contamination that
        // slowly heals rather than as an obvious failure.
        let ns = support.len();
        let mut x_in = Vec::with_capacity(2 * ns);
        let mut x_out = Vec::with_capacity(2 * ns);
        for &i in &support {
            x_in.push(p_alpha.as_slice()[i]);
        }
        for &i in &support {
            x_in.push(p_beta.as_slice()[i]);
        }
        for &i in &support {
            x_out.push(new_a.as_slice()[i]);
        }
        for &i in &support {
            x_out.push(new_b.as_slice()[i]);
        }
        let mixed = mixer.next(&x_in, &x_out);
        for (k, &i) in support.iter().enumerate() {
            p_alpha.as_mut_slice()[i] = mixed[k];
            p_beta.as_mut_slice()[i] = mixed[ns + k];
        }

        electronic = e_new;
        // Recorded before the comparison so the value that survives the loop is the last
        // one measured. It used to be thrown away, and `ScfNotConverged` reported `NaN`.
        last_ratio =
            crate::scf::tolerance_ratio((e_new - energy_prev).abs(), options.e_tol, 0.0, 0.0);
        if last_ratio < 1.0 {
            converged = true;
            break;
        }
        energy_prev = e_new;
    }

    if !converged {
        return Err(Pm6Error::ScfNotConverged {
            iterations,
            error: last_ratio,
        });
    }
    refuse_partly_filled(open)?;

    let mut p_tot = p_alpha.clone();
    for (v, b) in p_tot.as_mut_slice().iter_mut().zip(p_beta.as_slice()) {
        *v += b;
    }
    let mut core_ev =
        crate::repulsion::core_core_energy_cutoff(molecule, params, dc.integral_cutoff)?;
    if let Some(f) = options.electric_field {
        core_ev += crate::dipole::field_core_energy(molecule, params, f)?;
    }
    let correction_ev =
        crate::corrections::correction_energy_opts(molecule, options.correction_options());
    let charges = net_atomic_charges(molecule, &basis, params, &p_tot)?;

    // The long-range monopole term, with the same bookkeeping as the periodic
    // path. `far_total` is the *whole* monopole energy of the net charges; the
    // pairs the short-range integrals already cover are subtracted, leaving only
    // what lies beyond the cutoff. `double_counted` then undoes the half of the
    // electron–potential interaction that ½Tr[P(H+F)] counts twice.
    let long_range_ev = {
        let delta = PM6_EV * far_total;
        let mut double_counted = 0.0;
        for ((atom, qi), p) in molecule.atoms.iter().zip(&charges).zip(&phi) {
            let z = params.element(atom.z)?.core_charge;
            double_counted += 0.5 * (z - qi) * p;
        }
        delta + double_counted
    };
    let total_ev = electronic + core_ev + correction_ev + long_range_ev;

    let mut e_isol = 0.0;
    let mut eheat = 0.0;
    for atom in &molecule.atoms {
        let e = params.element(atom.z)?;
        e_isol += e.e_isol;
        eheat += e.eheat_ev;
    }
    let heat_of_formation_kcal = (total_ev - e_isol + eheat) * EV_TO_KCAL;

    let spin_density = unrestricted.then(|| {
        let mut s = Matrix::zeros(nao, nao);
        for i in 0..nao * nao {
            s.as_mut_slice()[i] = p_alpha.as_slice()[i] - p_beta.as_slice()[i];
        }
        s
    });

    Ok(DcResult {
        density: p_tot,
        spin_density,
        electronic_ev: electronic,
        core_ev,
        correction_ev,
        total_ev,
        heat_of_formation_kcal,
        fermi_ev: fermi,
        charges,
        subsystems: part.len(),
        largest_region: part.regions.iter().map(|r| r.len()).max().unwrap_or(0),
        iterations,
        converged,
        unrestricted,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::scf::run_pm6;

    /// A linear alkane-like H chain: cheap, and long enough to partition.
    fn hydrogen_chain(n: usize) -> Molecule {
        let mut s = format!("{}\nchain\n", 2 * n);
        for i in 0..n {
            let x = i as f64 * 2.8;
            s.push_str(&format!("H {:.4} 0.0 0.0\nF {:.4} 0.0 0.0\n", x, x + 0.95));
        }
        Molecule::from_xyz_str(&s, 0.0).unwrap()
    }

    fn water_cluster(n: usize) -> Molecule {
        let mut s = format!("{}\ncluster\n", 3 * n);
        for i in 0..n {
            let x = i as f64 * 3.0;
            s.push_str(&format!(
                "O {:.4} 0.0 0.0\nH {:.4} 0.0 0.0\nH {:.4} 0.9278 0.0\n",
                x,
                x + 0.9584,
                x - 0.24
            ));
        }
        Molecule::from_xyz_str(&s, 0.0).unwrap()
    }

    /// The partition must cover every atom exactly once — the property the
    /// weights depend on for the density to be neither lost nor double counted.
    #[test]
    fn partition_covers_every_atom_exactly_once() {
        for n in [4usize, 9, 17, 33] {
            let mol = hydrogen_chain(n);
            for core_size in [2usize, 5, 8] {
                let opts = DcOptions {
                    core_size,
                    ..DcOptions::default()
                };
                let p = partition(&mol, &opts);
                assert!(
                    p.covers_every_atom_once(mol.atoms.len()),
                    "n = {n}, core_size = {core_size}"
                );
                // Every core must be inside its own region.
                for (core, region) in p.cores.iter().zip(&p.regions) {
                    assert!(core.iter().all(|a| region.contains(a)));
                }
            }
        }
    }

    /// The partition weights must sum to exactly 1 over subsystems for every
    /// orbital pair that appears in at least one region. This is the identity
    /// that makes the reassembled density correct.
    #[test]
    fn partition_weights_sum_to_one() {
        let params = Pm6Parameters::standard().unwrap();
        let mol = water_cluster(6);
        let basis = Basis::build(&mol, &params).unwrap();
        let opts = DcOptions {
            core_size: 4,
            buffer_radius: 12.0,
            ..DcOptions::default()
        };
        let part = partition(&mol, &opts);
        let sums = part.raw_weight_sums();

        // The raw rule really does fall short — if it did not, the
        // normalisation would be pointless and this test would be vacuous.
        let unnormalised: Vec<f64> = sums.values().copied().collect();
        assert!(
            unnormalised.iter().any(|s| (*s - 1.0).abs() > 1.0e-9),
            "the raw weights are expected to miss 1 for some pairs; if they do \
             not, this system no longer exercises the normalisation"
        );

        let mut total = Matrix::zeros(basis.nao, basis.nao);
        for (core, region) in part.cores.iter().zip(&part.regions) {
            let is_core: Vec<bool> = region.iter().map(|a| core.contains(a)).collect();
            let norb: Vec<usize> = region.iter().map(|a| basis.atom_norb[*a]).collect();
            let mut aos = Vec::new();
            for &atom in region {
                let off = basis.atom_offset[atom];
                for mu in 0..basis.atom_norb[atom] {
                    aos.push(off + mu);
                }
            }
            let w = partition_weights(region, &is_core, &norb, &sums);
            for i in 0..aos.len() {
                for j in 0..aos.len() {
                    total[(aos[i], aos[j])] += w[(i, j)];
                }
            }
        }
        // Any pair seen by some subsystem must have weights summing to 1; pairs
        // no subsystem sees are genuinely absent (their density is negligible).
        let mut worst = 0.0_f64;
        for i in 0..basis.nao {
            for j in 0..basis.nao {
                let v = total[(i, j)];
                if v > 0.0 {
                    worst = worst.max((v - 1.0).abs());
                }
            }
        }
        assert!(
            worst < 1.0e-12,
            "normalised partition weights must sum to 1 where present, worst \
             deviation {worst:.3e}"
        );
    }

    /// **The** accuracy test: as the buffer grows, the divide-and-conquer energy
    /// must converge to the full SCF energy. Speed bought with silent error
    /// would show up here.
    #[test]
    fn dc_energy_converges_to_full_scf_as_the_buffer_grows() {
        let params = Pm6Parameters::standard().unwrap();
        let mol = water_cluster(8);
        let opts = Pm6Options::default();
        let reference = run_pm6(&mol, &params, &opts).expect("full SCF").total_ev;
        let radii = [5.0_f64, 8.0, 12.0, 18.0, 26.0];
        let mut errors = Vec::new();
        for radius in radii {
            let dc = DcOptions {
                core_size: 6,
                buffer_radius: radius,
                ..DcOptions::default().exact_hamiltonian()
            };
            let r = run_pm6_dc(&mol, &params, &opts, &dc).expect("DC SCF");
            let err = (r.total_ev - reference).abs();
            eprintln!(
                "buffer {radius:>5.1} Bohr: {:2} subsystems, largest region {:2} atoms, \
                 error {err:.3e} eV",
                r.subsystems, r.largest_region
            );
            errors.push(err);
        }
        // The error is not required to fall at every single step — a slightly
        // larger buffer can pull in a shell of atoms that shifts the local
        // solution before it improves it. What must hold is the trend, and the
        // limit: a buffer wide enough to contain the whole cluster is the full
        // SCF exactly.
        let first = errors[0];
        let last = *errors.last().unwrap();
        assert!(
            last < first,
            "widening the buffer must reduce the error overall: {first:.3e} -> {last:.3e}"
        );
        assert!(
            last < 1.0e-4,
            "with a buffer spanning the cluster the DC energy must reproduce the \
             full SCF, error {last:.3e} eV"
        );
    }

    /// The two knobs that buy linear scaling — the integral cutoff and the
    /// far-field opening angle — must each converge to the exact answer, and
    /// they are checked one at a time.
    ///
    /// Sweeping both together would hide a failure of either behind the other.
    /// So the cutoff sweep runs with `θ = 0`, where the far field is summed
    /// directly and contributes no error of its own; the `θ` sweep then runs at
    /// a fixed cutoff, where the only thing varying is the tree.
    #[test]
    fn the_linear_scaling_approximations_each_converge() {
        let params = Pm6Parameters::standard().unwrap();
        let mol = water_cluster(10);
        let opts = Pm6Options::default();
        let base = DcOptions {
            core_size: 6,
            // Wide enough that the density approximation is negligible here, so
            // what is left is the Hamiltonian truncation.
            buffer_radius: 40.0,
            ..DcOptions::default()
        };
        let exact = run_pm6_dc(&mol, &params, &opts, &base.exact_hamiltonian())
            .expect("exact-Hamiltonian DC")
            .total_ev;

        eprintln!("integral cutoff sweep (far field summed directly):");
        let mut last = f64::INFINITY;
        for cutoff in [12.0_f64, 20.0, 32.0, 50.0, 80.0, 150.0] {
            let dc = DcOptions {
                integral_cutoff: cutoff,
                far_field_theta: 0.0,
                ..base
            };
            let e = run_pm6_dc(&mol, &params, &opts, &dc).expect("DC").total_ev;
            eprintln!("  cutoff {cutoff:>5.1} Bohr: error {:.3e} eV", e - exact);
            last = (e - exact).abs();
        }
        assert!(
            last < 1.0e-4,
            "a 50 Bohr integral cutoff should cost well under 0.1 meV, got {last:.3e} eV"
        );

        eprintln!("far-field opening angle sweep (cutoff fixed at the default):");
        let mut previous = f64::INFINITY;
        for theta in [0.8_f64, 0.5, 0.35, 0.2] {
            let dc = DcOptions {
                far_field_theta: theta,
                ..base
            };
            let e = run_pm6_dc(&mol, &params, &opts, &dc).expect("DC").total_ev;
            let reference = run_pm6_dc(
                &mol,
                &params,
                &opts,
                &DcOptions {
                    far_field_theta: 0.0,
                    ..base
                },
            )
            .expect("direct far field")
            .total_ev;
            let err = (e - reference).abs();
            eprintln!("  theta {theta:.2}: error {err:.3e} eV against a directly summed far field");
            assert!(
                err <= previous * 1.5 + 1.0e-12,
                "tightening theta must not make the far field worse"
            );
            previous = err;
        }
        assert!(
            previous < 1.0e-4,
            "at theta = 0.2 the tree should cost well under 0.1 meV, got {previous:.3e} eV"
        );
    }

    /// Charge must be conserved exactly — that is what the common Fermi level is
    /// there to guarantee.
    #[test]
    fn common_fermi_level_conserves_charge() {
        let params = Pm6Parameters::standard().unwrap();
        for (mol, charge, mult) in [(water_cluster(5), 0.0, 1), (hydrogen_chain(6), 0.0, 1)] {
            let opts = Pm6Options {
                charge,
                multiplicity: mult,
                ..Pm6Options::default()
            };
            let dc = DcOptions {
                core_size: 5,
                buffer_radius: 14.0,
                ..DcOptions::default()
            };
            let r = run_pm6_dc(&mol, &params, &opts, &dc).expect("DC SCF");
            let electrons: f64 = (0..r.density.rows).map(|i| r.density[(i, i)]).sum();
            let mut z = 0.0;
            for a in &mol.atoms {
                z += params.element(a.z).unwrap().core_charge;
            }
            assert!(
                (electrons - (z - charge)).abs() < 1.0e-6,
                "DC must conserve charge: {electrons} electrons vs {} expected",
                z - charge
            );
        }
    }

    /// UHF must work on the same footing as RHF.
    #[test]
    fn dc_handles_an_open_shell_system() {
        let params = Pm6Parameters::standard().unwrap();
        // A methyl radical repeated: an odd electron count forces UHF.
        let mol = Molecule::from_xyz_str(
            "4\nch3\nC 0.0 0.0 0.0\nH 1.079 0.0 0.0\nH -0.5395 0.9345 0.0\nH -0.5395 -0.9345 0.0\n",
            0.0,
        )
        .unwrap()
        .with_multiplicity(2);
        let opts = Pm6Options {
            multiplicity: 2,
            ..Pm6Options::default()
        };
        let dc = DcOptions {
            core_size: 4,
            buffer_radius: 20.0,
            ..DcOptions::default().exact_hamiltonian()
        };
        let r = run_pm6_dc(&mol, &params, &opts, &dc).expect("DC UHF");
        assert!(r.unrestricted, "an odd electron count must use UHF");
        assert!(r.spin_density.is_some());
        // One subsystem containing everything reduces to the full UHF problem.
        let reference = run_pm6(&mol, &params, &opts).expect("full UHF").total_ev;
        eprintln!(
            "UHF: DC {:.6} eV, full {reference:.6} eV, difference {:.3e}",
            r.total_ev,
            r.total_ev - reference
        );
        assert!(
            (r.total_ev - reference).abs() < 0.1,
            "DC UHF {:.6} vs full UHF {reference:.6} eV",
            r.total_ev
        );
    }

    /// A single subsystem covering the whole molecule is just the ordinary SCF,
    /// so the two must agree closely. This isolates the partitioning from the
    /// rest of the machinery.
    #[test]
    fn one_subsystem_reproduces_the_full_scf() {
        let params = Pm6Parameters::standard().unwrap();
        let mol = water_cluster(3);
        let opts = Pm6Options::default();
        let dc = DcOptions {
            core_size: 1000,
            buffer_radius: 1000.0,
            fermi_width_ev: 1.0e-6,
            ..DcOptions::default().exact_hamiltonian()
        };
        let r = run_pm6_dc(&mol, &params, &opts, &dc).expect("DC SCF");
        assert_eq!(r.subsystems, 1);
        let reference = run_pm6(&mol, &params, &opts).expect("full SCF").total_ev;
        eprintln!(
            "single subsystem: DC {:.9} eV, full {reference:.9} eV, D {:.3e}",
            r.total_ev,
            r.total_ev - reference
        );
        assert!(
            (r.total_ev - reference).abs() < 1.0e-5,
            "one subsystem must reproduce the full SCF: {} vs {reference}",
            r.total_ev
        );
    }
}
