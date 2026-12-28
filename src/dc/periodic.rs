// SPDX-License-Identifier: GPL-3.0-or-later

//! Divide-and-conquer under periodic boundary conditions.
//!
//! # Where this is accurate, and where it is not (measured, 0.2.5)
//!
//! Against a converged k-mesh on the same cell, with a 16 Å buffer:
//!
//! | crystal | bonding | nearest image | `E_DC − E_kmesh` |
//! |---|---|---|---|
//! | rocksalt NaCl | ionic | 7.5 Bohr | **0.0003 eV/atom** |
//! | cubic SrTiO₃ | ionic / polar | 7.4 Bohr | **0.0004 eV/atom** |
//! | diamond | covalent network | 4.8 Bohr | **20.03 eV/atom** |
//!
//! The first two are the method working as advertised, and note how far inside the Γ-only
//! validity bound they sit — the nearest image is well within the integral cutoff and it does
//! not matter, because the buffered subsystem is a real-space region many cells across rather
//! than one cell repeated. This is emphatically **not** Γ sampling: a Γ-only calculation on
//! diamond's primitive cell gives −4087 eV/atom against a converged −142.59.
//!
//! Diamond is the method's assumption failing. Divide-and-conquer rests on nearsightedness —
//! that the density matrix decays within the buffer — and a **covalent 3-D network** cuts
//! badly: every subsystem boundary severs sp³ bonds and leaves dangling ones, whose radical
//! character pulls the density. The error does not shrink with the buffer (20.66 eV/atom at
//! 5 Å, 20.03 at 20 Å, `largest_region` 26 → 990 atoms), which is what distinguishes a broken
//! assumption from a truncation that more buffer would fix.
//!
//! **So: do not use this path on a covalent crystal.** It is not guarded, deliberately — the
//! obvious criterion, `image < integral_cutoff`, is the Γ one, and it would refuse the NaCl and
//! SrTiO₃ cases above that are right to 0.0004 eV/atom. There is no cheap a-priori test for
//! nearsightedness, and a guard that fires on correct work is worse than a documented bound.
//! Check against a k-mesh once for any new class of system before trusting it.
//!
//! # Divide-and-conquer *is* the real-space alternative to zone sampling
//!
//! This is the point worth understanding before reading the code. A periodic
//! SCF needs the real-space density blocks `P^T`. The conventional route builds
//! them by sampling the Brillouin zone: diagonalise `F(k)` at every `k`, then
//! back-transform, `P^T = Σ_k w_k Re[e^{-ik·T} P(k)]`. The cost is
//! `O(N_k · N³)`, and `N_k` has to grow as the cell shrinks.
//!
//! Divide-and-conquer skips the zone entirely. Subsystems are cut in **real
//! space** out of atoms and their periodic images, each local Fock matrix is
//! real and small, and the density blocks come straight out of the local
//! eigenvectors. No `k`, no complex arithmetic, no back-transform. The cost is
//! `O(N)` at fixed subsystem size, independent of how the zone would have had to
//! be sampled.
//!
//! So [`run_pm6_dc_periodic`] takes a [`KpointOptions`] for its cutoffs,
//! electrostatics and SCF settings, but the `mesh` inside it is **not used to
//! sample anything** — the real-space solve replaces it. Its role is that the
//! result is a [`KpointResult`], so the same energy decomposition, the same
//! analytic gradient and the same analytic stress serve both paths. That the
//! two agree is a test, not an assumption: `dc_matches_a_converged_k_mesh`
//! pins it.
//!
//! # The subsystem, concretely
//!
//! A subsystem's **core** is a group of home-cell atoms. Its **region** is every
//! `(atom, lattice translation)` pair within the buffer radius of some core
//! atom — so a buffer routinely reaches into neighbouring cells, and for a small
//! cell it reaches into images of the core atoms themselves. The local Fock
//! element between region entries `(a, T_a)` and `(b, T_b)` is `F^{T_b − T_a}_{ab}`,
//! which is exactly what makes one real diagonalisation see the periodic
//! environment.
//!
//! Density is accumulated back the same way: an orbital pair between entries
//! `(a, T_a)` and `(b, T_b)` contributes to `P^{T_b − T_a}_{ab}`. Every home-cell
//! pair is then reached from both ends — once from the subsystem owning `a` and
//! once from the one owning `b` — which is what the ½ weights are for.

use std::collections::HashMap;

use crate::basis::Basis;
use crate::error::{Pm6Error, Result};
use crate::linalg::{symmetric_eigen, Matrix};
use crate::math::Vec3;
use crate::params::Pm6Parameters;
use crate::pbc::fock::{long_range_potential, net_atomic_charges};
use crate::pbc::hamiltonian::PeriodicPairs;
use crate::pbc::kgradient::{kpoint_gradient_from_scf, KpointGradient};
use crate::pbc::kscf::{
    build_core_blocks, build_fock_blocks, electronic_energy, translations_of, KpointOptions,
    KpointResult, RealSpaceBlocks,
};
use crate::pbc::Cell;
use crate::repulsion::core_core_energy_periodic;
use crate::system::Molecule;

use super::{partition, DcOptions, Partition};

/// A divide-and-conquer periodic result.
///
/// The [`KpointResult`] inside is the ordinary periodic solution, carrying the
/// same energy decomposition and the same real-space density blocks a zone
/// sampled run would produce — which is what lets the gradient and stress be
/// shared rather than duplicated.
#[derive(Clone, Debug)]
pub struct DcPeriodicResult {
    pub scf: KpointResult,
    pub subsystems: usize,
    /// Largest subsystem size, counted in `(atom, translation)` entries. This
    /// is what sets the per-subsystem cost, and it is what must stay bounded
    /// for the method to scale linearly.
    pub largest_region: usize,
    pub buffer_radius: f64,
}

/// One `(atom, lattice translation)` entry of a subsystem region.
#[derive(Clone, Copy, Debug)]
struct Entry {
    atom: usize,
    shift: [i32; 3],
    is_core: bool,
}

/// Random access to `F^T` for arbitrary `T`, including negatives.
///
/// The blocks are stored only for `T = 0` and lexicographically positive `T`,
/// since `F^{-T} = (F^T)ᵀ`. This resolves the sign once so the subsystem
/// assembly does not have to think about it.
struct BlockView<'a> {
    h0: &'a Matrix,
    index: HashMap<[i32; 3], (usize, bool)>,
    ht: &'a [([i32; 3], Matrix)],
}

impl<'a> BlockView<'a> {
    fn new(blocks: &'a RealSpaceBlocks) -> Self {
        let mut index = HashMap::new();
        for (i, (t, _)) in blocks.ht.iter().enumerate() {
            index.insert(*t, (i, false));
            index.insert([-t[0], -t[1], -t[2]], (i, true));
        }
        Self {
            h0: &blocks.h0,
            index,
            ht: &blocks.ht,
        }
    }

    #[inline]
    fn get(&self, t: [i32; 3], mu: usize, nu: usize) -> f64 {
        if t == [0, 0, 0] {
            return self.h0[(mu, nu)];
        }
        match self.index.get(&t) {
            Some((i, true)) => self.ht[*i].1[(nu, mu)],
            Some((i, false)) => self.ht[*i].1[(mu, nu)],
            None => 0.0,
        }
    }
}

/// Build the region of every subsystem as a list of `(atom, translation)`
/// entries, and the normalising weight sums that go with them.
struct PeriodicPartition {
    regions: Vec<Vec<Entry>>,
    /// `Σ_α w^α` per `(atom a, atom b, translation T_b − T_a)`, keyed the same
    /// way the density blocks are.
    sums: HashMap<(usize, usize, [i32; 3]), f64>,
}

#[inline]
fn raw_weight(a: bool, b: bool) -> f64 {
    match usize::from(a) + usize::from(b) {
        2 => 1.0,
        1 => 0.5,
        _ => 0.0,
    }
}

/// The storage slot an entry pair's density lands in, as `(row atom, column
/// atom, block translation)`.
///
/// This has to be what the weights are normalised over, and it is **not** the
/// same as `(a, b, T)`. Blocks exist only for `T = 0` and lexicographically
/// positive `T`, so a pair at `−T` is written into block `T` transposed — which
/// means `(a, b, −T)` and `(b, a, +T)` are the *same* stored element. Four
/// distinct entry pairs therefore reach one slot for every `T ≠ 0`: the core
/// atom can be either end, and the pair can be read in either direction.
///
/// Normalising per `(a, b, T)` instead splits those four across two keys that
/// each sum to one, so every image block comes out doubled — and because the
/// density then feeds back through the SCF, the final error is larger still and
/// no longer a clean factor. `T = 0` is unaffected, since `(a, b, 0)` and
/// `(b, a, 0)` really are different elements of the home block.
#[inline]
pub(crate) fn canonical_slot(a: usize, b: usize, t: [i32; 3]) -> (usize, usize, [i32; 3]) {
    if t >= [0, 0, 0] {
        (a, b, t)
    } else {
        (b, a, [-t[0], -t[1], -t[2]])
    }
}

fn build_regions(
    molecule: &Molecule,
    cell: &Cell,
    part: &Partition,
    shifts: &[[i32; 3]],
    buffer_radius: f64,
) -> PeriodicPartition {
    let positions: Vec<Vec3> = molecule.atoms.iter().map(|a| a.position).collect();
    let r2 = buffer_radius * buffer_radius;
    let translations: Vec<([i32; 3], Vec3)> =
        shifts.iter().map(|t| (*t, cell.translation(*t))).collect();

    let mut regions = Vec::with_capacity(part.len());
    for core in &part.cores {
        let mut entries = Vec::new();
        for (t, tv) in &translations {
            for (j, pj) in positions.iter().enumerate() {
                let p = *pj + *tv;
                let near = core.iter().any(|&c| (positions[c] - p).norm2() <= r2);
                if near {
                    entries.push(Entry {
                        atom: j,
                        shift: *t,
                        // Cores live in the home cell by construction; an image
                        // of a core atom is a buffer atom, not a second core.
                        is_core: *t == [0, 0, 0] && core.contains(&j),
                    });
                }
            }
        }
        regions.push(entries);
    }

    let mut sums: HashMap<(usize, usize, [i32; 3]), f64> = HashMap::new();
    for entries in &regions {
        for ei in entries {
            for ej in entries {
                let w = raw_weight(ei.is_core, ej.is_core);
                if w == 0.0 {
                    continue;
                }
                let t = [
                    ej.shift[0] - ei.shift[0],
                    ej.shift[1] - ei.shift[1],
                    ej.shift[2] - ei.shift[2],
                ];
                *sums
                    .entry(canonical_slot(ei.atom, ej.atom, t))
                    .or_insert(0.0) += w;
            }
        }
    }

    PeriodicPartition { regions, sums }
}

/// A diagonalised periodic subsystem.
struct LocalP {
    entries: Vec<Entry>,
    /// AO offset of each entry within the local matrix.
    offsets: Vec<usize>,
    norb: Vec<usize>,
    /// Normalised partition weight per entry pair.
    weight: Vec<f64>,
    eps: Vec<f64>,
    coeff: Matrix,
}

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

fn solve_subsystems(
    f: &RealSpaceBlocks,
    basis: &Basis,
    pp: &PeriodicPartition,
) -> Result<Vec<LocalP>> {
    let view = BlockView::new(f);
    let mut out = Vec::with_capacity(pp.regions.len());
    for entries in &pp.regions {
        let norb: Vec<usize> = entries.iter().map(|e| basis.atom_norb[e.atom]).collect();
        let mut offsets = Vec::with_capacity(entries.len());
        let mut n = 0;
        for nb in &norb {
            offsets.push(n);
            n += nb;
        }
        if n == 0 {
            continue;
        }
        let mut local = Matrix::zeros(n, n);
        let mut weight = vec![0.0; entries.len() * entries.len()];
        for (i, ei) in entries.iter().enumerate() {
            let oi = basis.atom_offset[ei.atom];
            for (j, ej) in entries.iter().enumerate() {
                let oj = basis.atom_offset[ej.atom];
                let t = [
                    ej.shift[0] - ei.shift[0],
                    ej.shift[1] - ei.shift[1],
                    ej.shift[2] - ei.shift[2],
                ];
                for p in 0..norb[i] {
                    for q in 0..norb[j] {
                        local[(offsets[i] + p, offsets[j] + q)] = view.get(t, oi + p, oj + q);
                    }
                }
                let raw = raw_weight(ei.is_core, ej.is_core);
                let s = pp
                    .sums
                    .get(&canonical_slot(ei.atom, ej.atom, t))
                    .copied()
                    .unwrap_or(0.0);
                weight[i * entries.len() + j] = if raw > 0.0 && s > 0.0 { raw / s } else { 0.0 };
            }
        }
        // Finite-precision assembly can leave a whisker of asymmetry; the local
        // problem is symmetric by construction, so impose it.
        for i in 0..n {
            for j in 0..i {
                let v = 0.5 * (local[(i, j)] + local[(j, i)]);
                local[(i, j)] = v;
                local[(j, i)] = v;
            }
        }
        let (eps, coeff) = symmetric_eigen(&local)?;
        out.push(LocalP {
            entries: entries.clone(),
            offsets,
            norb,
            weight,
            eps,
            coeff,
        });
    }
    Ok(out)
}

/// How many of its electrons a level of a subsystem gives to the atoms of the home cell.
fn core_norm(l: &LocalP, band: usize) -> f64 {
    let ne = l.entries.len();
    let mut acc = 0.0;
    for (i, ei) in l.entries.iter().enumerate() {
        if !ei.is_core {
            continue;
        }
        let w = l.weight[i * ne + i];
        for p in 0..l.norb[i] {
            let c = l.coeff[(l.offsets[i] + p, band)];
            acc += w * c * c;
        }
    }
    acc
}

/// Electrons per cell implied by a chemical potential: the trace of `P^0` over
/// the home cell, which only core entries contribute to.
fn electron_count(locals: &[LocalP], mu: f64, width: f64) -> f64 {
    let mut n = 0.0;
    for l in locals {
        for (band, e) in l.eps.iter().enumerate() {
            let f = occupation(*e, mu, width);
            if f > 1.0e-14 {
                n += f * core_norm(l, band);
            }
        }
    }
    n
}

/// Regions with a smaller gap (eV) than this are taken for parts of a metal. A larger one proves
/// nothing: a region of a metal can have it too.
const SMALL_GAP: f64 = 2.5;

/// The gap around the Fermi level in the levels of one spin, over those that reach into a core.
fn local_gap(locals: &[LocalP], mu: f64) -> f64 {
    let (mut below, mut above) = (f64::NEG_INFINITY, f64::INFINITY);
    for l in locals {
        for (band, &e) in l.eps.iter().enumerate() {
            if core_norm(l, band) <= 1.0e-3 {
                continue;
            }
            if e <= mu {
                below = below.max(e);
            } else {
                above = above.min(e);
            }
        }
    }
    above - below
}

/// `Σ f (1 − f)` over the levels of one spin: zero where each is full or empty.
fn partly_filled(locals: &[LocalP], mu: f64, width: f64) -> f64 {
    let mut sum = 0.0;
    for l in locals {
        for (band, e) in l.eps.iter().enumerate() {
            let f = occupation(*e, mu, width);
            if f * (1.0 - f) > 1.0e-14 {
                sum += f * (1.0 - f) * core_norm(l, band);
            }
        }
    }
    sum
}

fn common_fermi(locals: &[LocalP], target: f64, width: f64) -> f64 {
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
        if electron_count(locals, mid, width) < target {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    0.5 * (lo + hi)
}

/// Assemble the real-space density blocks from the subsystem solutions.
fn assemble_blocks(
    locals: &[LocalP],
    basis: &Basis,
    translations: &[[i32; 3]],
    mu: f64,
    width: f64,
) -> RealSpaceBlocks {
    let nao = basis.nao;
    let mut out = RealSpaceBlocks {
        h0: Matrix::zeros(nao, nao),
        ht: translations
            .iter()
            .map(|t| (*t, Matrix::zeros(nao, nao)))
            .collect(),
    };
    let index: HashMap<[i32; 3], usize> = translations
        .iter()
        .enumerate()
        .map(|(i, t)| (*t, i))
        .collect();

    for l in locals {
        let ne = l.entries.len();
        for (band, e) in l.eps.iter().enumerate() {
            let f = occupation(*e, mu, width);
            if f <= 1.0e-14 {
                continue;
            }
            for (i, ei) in l.entries.iter().enumerate() {
                let oi = basis.atom_offset[ei.atom];
                for (j, ej) in l.entries.iter().enumerate() {
                    let w = l.weight[i * ne + j];
                    if w == 0.0 {
                        continue;
                    }
                    let oj = basis.atom_offset[ej.atom];
                    let t = [
                        ej.shift[0] - ei.shift[0],
                        ej.shift[1] - ei.shift[1],
                        ej.shift[2] - ei.shift[2],
                    ];
                    // Blocks are stored for T = 0 and lexicographically positive
                    // T only, since P^{-T}_{ab} = P^{T}_{ba}. Resolve which of
                    // the two this pair lands in, then write it.
                    enum Slot {
                        Home,
                        Direct(usize),
                        Transposed(usize),
                    }
                    let slot = if t == [0, 0, 0] {
                        Slot::Home
                    } else if let Some(k) = index.get(&t) {
                        Slot::Direct(*k)
                    } else if let Some(k) = index.get(&[-t[0], -t[1], -t[2]]) {
                        Slot::Transposed(*k)
                    } else {
                        // No block stored for this translation, which means the
                        // Fock coupling there was zero to begin with.
                        continue;
                    };
                    let fw = f * w;
                    for p in 0..l.norb[i] {
                        let ci = l.coeff[(l.offsets[i] + p, band)];
                        if ci == 0.0 {
                            continue;
                        }
                        for q in 0..l.norb[j] {
                            let v = fw * ci * l.coeff[(l.offsets[j] + q, band)];
                            match slot {
                                Slot::Home => out.h0[(oi + p, oj + q)] += v,
                                Slot::Direct(k) => out.ht[k].1[(oi + p, oj + q)] += v,
                                Slot::Transposed(k) => out.ht[k].1[(oj + q, oi + p)] += v,
                            }
                        }
                    }
                }
            }
        }
    }
    out
}

/// Run a periodic divide-and-conquer PM6 SCF.
///
/// RHF and UHF go through the identical machinery; the unrestricted path simply
/// carries two spin channels with a chemical potential each, which is what holds
/// the requested `M_s` per cell.
pub fn run_pm6_dc_periodic(
    molecule: &Molecule,
    params: &Pm6Parameters,
    cell: &Cell,
    options: &KpointOptions,
    dc: &DcOptions,
) -> Result<DcPeriodicResult> {
    use crate::constants::PM6_EV;

    if cell.dimensionality() == 0 {
        return Err(Pm6Error::InvalidInput(
            "run_pm6_dc_periodic needs at least one periodic direction; use \
             run_pm6_dc for a molecule"
                .to_string(),
        ));
    }
    cell.check()?;
    cell.check_atoms(molecule)?;
    crate::pbc::kscf::check_cutoff(options.integral_cutoff)?;
    dc.check()?;
    crate::pbc::kscf::reject_field(&options.scf)?;
    let (charge, _) = crate::scf::charge_and_multiplicity(molecule, &options.scf)?;
    crate::pbc::kscf::check_charge(cell, charge, &options.electrostatics)?;

    // **This is not Γ sampling, despite solving in real space** — worth stating, because the
    // resemblance is close enough to invite the wrong guard, and one was written and reverted
    // here on the way to 0.2.5.
    //
    // A Γ-only calculation on a cell smaller than the integral cutoff is catastrophically
    // wrong: diamond's primitive cell gives −4087 eV/atom against a converged −142.59. This
    // path gives −122.56 on the same cell, because the buffered subsystem is a real-space
    // region many cells across rather than one cell repeated. Applying `run_pm6_periodic`'s
    // `image < integral_cutoff` criterion here therefore refuses work that is correct: with an
    // adequate buffer, rocksalt NaCl and cubic SrTiO₃ agree with the zone-sampled energy to
    // **0.0004 eV/atom** at nearest-image distances of 7.5 and 7.4 Bohr, far inside that bound.
    //
    // What does bound this method is the buffer, and what the buffer cannot fix is a **covalent
    // network**. See the module docs.
    let basis = Basis::build(molecule, params)?;
    let nao = basis.nao;
    let natoms = molecule.atoms.len();
    let pairs = PeriodicPairs::build(molecule, params, Some(cell), options.integral_cutoff)?;
    let core = build_core_blocks(molecule, &basis, params, cell, &pairs)?;
    let translations = translations_of(&pairs, cell);

    let part = partition(molecule, dc);
    if !part.covers_every_atom_once(natoms) {
        return Err(Pm6Error::InvalidInput(
            "divide-and-conquer partition does not cover every atom exactly once".to_string(),
        ));
    }
    // Which lattice images a region may draw on is set by the **buffer radius**,
    // not by how far the Fock blocks reach. Those are different questions: two
    // entries at large individual shifts can sit at a small `T_b − T_a` and so
    // couple strongly. Deriving the region from the block set instead caps the
    // buffer at the integral range, and then widening it changes nothing —
    // which looks exactly like a converged answer while being a truncated one.
    let positions: Vec<Vec3> = molecule.atoms.iter().map(|a| a.position).collect();
    let view_shifts = cell.image_shifts_between(&positions, dc.buffer_radius);
    let pp = build_regions(molecule, cell, &part, &view_shifts, dc.buffer_radius);
    let largest_region = pp.regions.iter().map(|r| r.len()).max().unwrap_or(0);

    options.smearing.check()?;
    if matches!(options.smearing, crate::pbc::kscf::Smearing::Gaussian { width_ev } if width_ev > dc.fermi_width_ev)
    {
        return Err(Pm6Error::InvalidInput(
            "divide-and-conquer fills its levels by the Fermi-Dirac function; Gaussian smearing \
             needs the full SCF"
                .to_string(),
        ));
    }
    let (unrestricted, target_alpha, target_beta) =
        crate::pbc::kscf::spin_channels(molecule, params, basis.nao, &options.scf)?;

    // Neutral-atom starting density.
    let mut p_alpha = RealSpaceBlocks {
        h0: Matrix::zeros(nao, nao),
        ht: translations
            .iter()
            .map(|t| (*t, Matrix::zeros(nao, nao)))
            .collect(),
    };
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
        }
    }
    let mut p_beta = p_alpha.clone();

    let damping = if options.scf.damping > 0.0 {
        options.scf.damping
    } else {
        dc.damping
    };
    let mut mixer = super::mixer::PulayMixer::new(8, 1.0 - damping);
    // A smearing wider than the divide-and-conquer width governs the chemical-potential search,
    // since a caller asking for 0.1 eV of broadening means it here as much as in the zone-sampled
    // path. That width exists to keep the level search differentiable rather than to model a
    // temperature, and so must stay non-zero.
    let width = match options.smearing {
        crate::pbc::kscf::Smearing::None => dc.fermi_width_ev,
        crate::pbc::kscf::Smearing::FermiDirac { width_ev }
        | crate::pbc::kscf::Smearing::Gaussian { width_ev } => width_ev.max(dc.fermi_width_ev),
    };

    let mut electronic = 0.0;
    let mut fermi = 0.0;
    let mut bands: Vec<Vec<f64>> = Vec::new();
    let mut occupations: Vec<Vec<f64>> = Vec::new();
    let mut phi = vec![0.0; natoms];
    let mut converged = false;
    let mut open = 0.0;
    let mut gap = f64::INFINITY;
    let mut iterations = 0;
    let mut energy_prev = f64::INFINITY;
    let mut last_ratio = f64::INFINITY;

    for iter in 0..options.scf.max_scf {
        crate::interrupt::check()?;
        iterations = iter + 1;
        let mut p_tot0 = p_alpha.h0.clone();
        for (v, b) in p_tot0.as_mut_slice().iter_mut().zip(p_beta.h0.as_slice()) {
            *v += b;
        }
        let q = net_atomic_charges(molecule, &basis, params, &p_tot0)?;
        // Geometry-only, so this is the pair list built before the loop. It used to be a
        // full `PeriodicPairs::build` — every image pair integral — on every iteration.
        phi = long_range_potential(molecule, &pairs, &q, cell, &options.electrostatics)
            .ok_or_else(|| {
                Pm6Error::InvalidInput("periodic electrostatics unavailable".to_string())
            })?;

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

        let loc_a = solve_subsystems(&f_alpha, &basis, &pp)?;
        let mu_a = common_fermi(&loc_a, target_alpha, width);
        let new_alpha = assemble_blocks(&loc_a, &basis, &translations, mu_a, width);
        open = partly_filled(&loc_a, mu_a, width);
        gap = local_gap(&loc_a, mu_a);
        let (new_beta, eps_b, mu_b) = if unrestricted {
            let loc_b = solve_subsystems(&f_beta, &basis, &pp)?;
            let mu_b = common_fermi(&loc_b, target_beta, width);
            open += partly_filled(&loc_b, mu_b, width);
            gap = gap.min(local_gap(&loc_b, mu_b));
            (
                assemble_blocks(&loc_b, &basis, &translations, mu_b, width),
                loc_b.iter().map(|l| l.eps.clone()).collect::<Vec<_>>(),
                mu_b,
            )
        } else {
            (
                new_alpha.clone(),
                loc_a.iter().map(|l| l.eps.clone()).collect::<Vec<_>>(),
                mu_a,
            )
        };
        let _ = eps_b;

        let e_new = electronic_energy(&p_alpha, &core, &f_alpha)
            + electronic_energy(&p_beta, &core, &f_beta);

        // The subsystem eigenvalues stand in for bands: they are the same
        // spectrum seen in real space rather than resolved by k. Reported as
        // one "band" list per subsystem so the density of states is still
        // recoverable.
        bands = loc_a.iter().map(|l| l.eps.clone()).collect();
        occupations = bands
            .iter()
            .map(|b| b.iter().map(|e| occupation(*e, mu_a, width)).collect())
            .collect();
        fermi = if unrestricted {
            0.5 * (mu_a + mu_b)
        } else {
            mu_a
        };
        electronic = e_new;

        // Pulay-mix every block of both spin channels as one vector. The blocks
        // are not independent — they are one density seen at different lattice
        // translations — so extrapolating them separately would let the image
        // blocks converge to something inconsistent with the home block.
        let flatten = |a: &RealSpaceBlocks, b: &RealSpaceBlocks| {
            let mut v = Vec::with_capacity(2 * (a.h0.as_slice().len() * (1 + a.ht.len())));
            v.extend_from_slice(a.h0.as_slice());
            for (_, m) in &a.ht {
                v.extend_from_slice(m.as_slice());
            }
            v.extend_from_slice(b.h0.as_slice());
            for (_, m) in &b.ht {
                v.extend_from_slice(m.as_slice());
            }
            v
        };
        let x_in = flatten(&p_alpha, &p_beta);
        let x_out = flatten(&new_alpha, &new_beta);
        let mixed = mixer.next(&x_in, &x_out);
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
        last_ratio =
            crate::scf::tolerance_ratio((e_new - energy_prev).abs(), options.scf.e_tol, 0.0, 0.0);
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
    if width <= dc.fermi_width_ev {
        super::refuse_partly_filled(open)?;
        if gap < SMALL_GAP {
            return Err(Pm6Error::InvalidInput(format!(
                "divide-and-conquer needs a system with a gap, and here the levels of the regions \
                 around the Fermi energy are only {gap:.2} eV apart. That is so in a metal, where the \
                 energy can be tenths of an eV per atom off, and it can come from the cut ends of a \
                 region in an insulator. Use the full SCF, or for an insulator a larger core_size."
            )));
        }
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

    // The long-range monopole term and its double-counting correction, taken
    // verbatim from the zone-sampled path: divide-and-conquer changes how the
    // density is obtained, not what the electrostatics of that density are.
    let positions: Vec<Vec3> = molecule.atoms.iter().map(|a| a.position).collect();
    let long_range_ev = {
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
    let n_atoms = natoms.max(1) as f64;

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

    let scf = KpointResult {
        density: p_tot0,
        density_blocks,
        // The gradient takes the exchange from these.
        density_blocks_alpha: unrestricted.then_some(p_alpha),
        density_blocks_beta: unrestricted.then_some(p_beta),
        // `None`: the divide-and-conquer level search produces one common Fermi level, not
        // a per-spin chemical potential of the kind an unrestricted response fills from.
        fermi_beta_ev: None,
        bands,
        occupations,
        fermi_ev: fermi,
        electronic_ev: electronic,
        core_ev,
        long_range_ev,
        correction_ev,
        total_ev,
        // **No electronic entropy is reported on this path, even when the caller asked for
        // smearing**, and that is a stated gap rather than an oversight.
        //
        // Two different things share the `width` above. The divide-and-conquer fallback
        // (`dc.fermi_width_ev`) is a numerical device that keeps the common-level search
        // differentiable; it is not a temperature and has no entropy. An explicit
        // `Smearing::FermiDirac` request *is* a temperature, and does deserve one.
        //
        // What blocks it is that the divide-and-conquer entropy is not defined by the same
        // arithmetic the zone-sampled path uses. There, `S = Σ_k w_k Σ_i s(f_i)` sums over a
        // set of states that partitions the system exactly once. Here the subsystems
        // **overlap** — every buffer atom appears in several — so summing `s(f_i)` over
        // subsystem eigenvalues counts those states more than once. The density avoids that
        // with per-atom partition weights, but an eigenvalue of a subsystem is delocalised
        // across it and has no atom to inherit a weight from. Choosing one would be inventing
        // a definition, and a plausible wrong entropy is worse than a missing one.
        //
        // The consequence, which `docs/pbc.md` states: on this path `free_energy` equals
        // `energy`. Use the k-point path (`run_pm6_kpoints`) when the Mermin free energy
        // matters.
        entropy_ev: 0.0,
        energy_zero_broadening_ev: total_ev,
        energy_per_atom_ev: total_ev / n_atoms,
        charges: q,
        // A subsystem's levels at the edge of its buffer are not the crystal's, so the levels next
        // to the Fermi energy are no band edges.
        homo_ev: None,
        lumo_ev: None,
        // The levels are those of overlapping regions, which hold no whole number of electrons:
        // nothing here tells a gap from the spacing of a metal's.
        band_gap_ev: None,
        bands_beta: None,
        iterations,
        converged,
        unrestricted,
    };

    Ok(DcPeriodicResult {
        scf,
        subsystems: pp.regions.len(),
        largest_region,
        buffer_radius: dc.buffer_radius,
    })
}

/// Analytic gradient and stress for a divide-and-conquer periodic solution.
pub fn dc_periodic_gradient(
    molecule: &Molecule,
    params: &Pm6Parameters,
    cell: &Cell,
    options: &KpointOptions,
    dc: &DcOptions,
) -> Result<KpointGradient> {
    let r = run_pm6_dc_periodic(molecule, params, cell, options, dc)?;
    kpoint_gradient_from_scf(molecule, params, cell, options, r.scf)
}
