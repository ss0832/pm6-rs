// SPDX-License-Identifier: GPL-3.0-or-later

//! Perturbation theory for phonons at any wavevector **of the k-mesh**.
//!
//! # What this buys over a supercell
//!
//! Real-space force constants read off an `n₁×n₂×n₃` supercell give `D(q)` exactly at the `q`
//! commensurate with that supercell, and Fourier interpolation between them. The interpolation is
//! only as good as the decay of `Φ(0, T)` inside the supercell, and enlarging it costs cubically.
//! Perturbation theory computes `D(q)` from the primitive cell at a cost that does not depend on
//! `q` — and exactly, with no interpolation.
//!
//! **`q` must lie on the k-mesh.** The response density carries wavevector `q` and is represented
//! by a Bloch sum over that mesh, which closes only when `k → k + q` maps the mesh onto itself.
//! Off it the self-consistent iteration diverges; [`DfptContext::at_q`] refuses rather than
//! returning the result of that divergence. Choosing the mesh to contain the `q` you want is the
//! whole cost of the restriction: `q = [¼, 0, 0]` needs `kpts = [4, 1, 1]`. That is still weaker
//! than the supercell route's requirement, which needs a supercell *large enough* for `Φ` to
//! decay inside it, growing cubically.
//!
//! ## Why this is not a smoothness problem, and what would actually lift it
//!
//! The restriction is **not** about differentiability. The linear response *is* a Fréchet
//! derivative — `δρ = χ[δV]`, the derivative of the density map at the ground state — and it is
//! perfectly well defined and smooth in `q` on the continuum. (`D(q)` does have a genuine
//! non-analyticity, but only at `q → 0` in 3-D, and that one is physics: LO–TO splitting.)
//!
//! The obstruction is **aliasing in the discrete representation**. `solve_one` stores the response
//! as real-space blocks `Δp(T)` over a finite translation set, formed by
//! `Δp(T) = Σ_k w_k e^{−ik·T} ΔP(k)`. That back-transform is *replicating*: the result is identical
//! in every cell of a Born–von Kármán residue class, because a k-mesh is dual to a BvK supercell
//! and can carry no finer distinction. When `q` is a mesh vector, that replication agrees with the
//! `e^{iq·T}` phase the kernel then re-applies. When it is not, the two disagree — the response is
//! aliased onto a mesh vector — so the iteration's fixed point is not `χ`, and the map picks up
//! eigenvalues above one.
//!
//! That is why damping does not rescue it: damping changes an iteration's *stability*, not its
//! fixed point. Measured, the blow-up merely slows — `2.8e40 → 1.1e14 → 6.4e5 → 4.9e3 cm⁻¹` as the
//! mixing goes `0.5 → 0.2 → 0.05 → 0.01` — and never converges.
//!
//! The fix that *would* free `q` is a change of representation, not of differentiation: stop
//! round-tripping the response through a BvK-replicated real-space object, and carry it at the one
//! wavevector it has — its Fourier components `δρ(q+G)`, with the Hartree kernel applied at `q+G`
//! directly. The k-mesh then appears only as the Brillouin-zone integration measure for `χ`, where
//! it belongs, and `q` never has to be representable on it. That is the Sternheimer formulation
//! plane-wave DFPT codes use, and it is a real redesign of this module rather than a repair.
//!
//! ## Why "it converges there" would not be evidence against this
//!
//! An implementation on this same real-space representation *can* be made to return an answer
//! at an off-mesh `q` — one that converges, has real frequencies, and moves continuously with
//! `q`. That looks like a counter-example and is not one.
//!
//! None of those three properties distinguishes a correct answer from an aliased one. Aliasing
//! maps `q` onto a mesh vector, and it does so *smoothly* in `q`, so the aliased spectrum is
//! real, finite and continuous. What it is not is the response at the `q` that was asked for.
//! A check that cannot fail on the defect it would have to catch is not evidence, so the
//! refusal stands until the representation changes.
//!
//! # The perturbation
//!
//! Displace atom `A` along `α` with a phase:
//!
//! ```text
//! u_{Aα}(T) = ε e^{i q·T}
//! ```
//!
//! Every real-space block `H_{μν}(T)` is translation-covariant, so its response factorizes and
//! the Bloch transform couples exactly the pair `(k + q, k)` — the whole content of "a phonon at
//! `q` mixes `k` with `k + q`".
//!
//! # The phase bookkeeping
//!
//! This is the entire difficulty. Every contribution lands in a block `H(T_block)` whose **row**
//! atom sits in cell 0, and carries `e^{i q·S}` where `S` is the cell of the atom being displaced,
//! measured from that row atom's cell. For a pair `(a, b, T)` — `a` in cell 0, `b` in cell `T` —
//! that is four cases, and they are written out explicitly in [`bare_perturbation`].
//!
//! Summed over `T` at `q = 0` the result must reproduce the ordinary Γ derivative Fock, which
//! `tests::the_bare_perturbation_reduces_to_the_gamma_derivative_fock` checks rather than
//! assumes.
//!
//! # Scope
//!
//! RHF **and UHF**, 1-D, 2-D and 3-D, s/p and d elements. The response is spin-resolved and
//! the two channels are solved together, because they are coupled: Coulomb sees the sum of
//! both response densities while exchange sees only its own spin. (This said "closed shell"
//! until 0.2.4, three releases after `dynamical_matrix_dfpt` stopped refusing an unrestricted
//! cell.)

use crate::basis::Basis;
use crate::error::Result;
use crate::linalg::Matrix;
use crate::math::Vec3;
use crate::params::Pm6Parameters;
use crate::pbc::ewald::miller_bound;
use crate::pbc::kpoints::KPoint;
use crate::pbc::kscf::RealSpaceBlocks;
use crate::pbc::Cell;
use crate::system::Molecule;

/// Complex translation-resolved blocks over the **full** translation set.
///
/// Deliberately not [`RealSpaceBlocks`], which stores only the lexicographically positive half and
/// recovers the rest from `H(−T) = H(T)ᵀ`. A `q`-phased perturbation obeys no such relation — the
/// phase breaks it — so every translation is stored explicitly, negatives included.
#[derive(Clone, Debug)]
pub struct CxBlocks {
    translations: Vec<[i32; 3]>,
    /// Translation → slot. A map, not a scan.
    ///
    /// `add` is called from inside the innermost `nao × nao` loops of the back-transform, the
    /// bare perturbation and the response kernel. Finding the slot by `iter().position()` there
    /// put a factor of `N_t` on work that is already `O(N_t · nao²)`, making it `O(N_t² · nao²)`
    /// — an order in the translation count, thrown away for nothing.
    index: std::collections::HashMap<[i32; 3], usize>,
    re: Vec<Matrix>,
    im: Vec<Matrix>,
    nao: usize,
}

impl CxBlocks {
    /// Zero blocks over `translations`, which must contain `[0, 0, 0]`.
    pub fn zeros(translations: Vec<[i32; 3]>, nao: usize) -> Self {
        let n = translations.len();
        let index = translations
            .iter()
            .enumerate()
            .map(|(i, t)| (*t, i))
            .collect();
        Self {
            translations,
            index,
            re: (0..n).map(|_| Matrix::zeros(nao, nao)).collect(),
            im: (0..n).map(|_| Matrix::zeros(nao, nao)).collect(),
            nao,
        }
    }

    #[inline]
    fn position(&self, t: [i32; 3]) -> Option<usize> {
        self.index.get(&t).copied()
    }

    /// The real part of the `T = 0` block.
    ///
    /// Every **on-site** quantity — a Mulliken population, a hybridization moment — lives in
    /// this block, and at `q = 0` the response density is real, so for a Born charge this is
    /// the whole of what is needed. Away from `q = 0` the imaginary part is not zero and this
    /// accessor would be throwing information away, which is why it says `origin` rather than
    /// pretending to be general.
    pub fn origin_real(&self) -> &Matrix {
        let slot = self
            .position([0, 0, 0])
            .expect("the block set always contains the zero translation");
        &self.re[slot]
    }

    /// Add `[re, im]` at `(row, col)` of the block at `t`; translations outside the set are
    /// dropped, which is the cutoff and not an error.
    #[inline]
    fn add(&mut self, t: [i32; 3], row: usize, col: usize, value: [f64; 2]) {
        if let Some(i) = self.position(t) {
            self.re[i][(row, col)] += value[0];
            self.im[i][(row, col)] += value[1];
        }
    }

    /// `Σ_T B(T) e^{i k·T}`, as `(Re, Im)`.
    pub fn at_k(&self, k: &KPoint) -> (Matrix, Matrix) {
        let n = self.nao;
        let mut re = Matrix::zeros(n, n);
        let mut im = Matrix::zeros(n, n);
        for (idx, t) in self.translations.iter().enumerate() {
            let phase = k.phase(*t);
            let (c, s) = (phase.cos(), phase.sin());
            let (br, bi) = (&self.re[idx], &self.im[idx]);
            for i in 0..n {
                for j in 0..n {
                    let (x, y) = (br[(i, j)], bi[(i, j)]);
                    re[(i, j)] += x * c - y * s;
                    im[(i, j)] += x * s + y * c;
                }
            }
        }
        (re, im)
    }

    /// `Σ_T B(T)`, the `k = 0` Bloch sum, real part only.
    ///
    /// Used by the reduction test: at `q = 0` the imaginary part is zero and this is the ordinary
    /// Γ derivative Fock.
    pub fn summed_real(&self) -> Matrix {
        let mut out = Matrix::zeros(self.nao, self.nao);
        for b in &self.re {
            for (x, y) in out.as_mut_slice().iter_mut().zip(b.as_slice()) {
                *x += y;
            }
        }
        out
    }

    /// Largest absolute imaginary element anywhere.
    pub fn max_imaginary(&self) -> f64 {
        self.im
            .iter()
            .flat_map(|m| m.as_slice().iter())
            .fold(0.0_f64, |a, v| a.max(v.abs()))
    }

    pub fn translations(&self) -> &[[i32; 3]] {
        &self.translations
    }

    /// `self += other`, elementwise.
    fn add_assign(&mut self, other: &Self) {
        for (dst, src) in self
            .re
            .iter_mut()
            .chain(self.im.iter_mut())
            .zip(other.re.iter().chain(&other.im))
        {
            for (x, y) in dst.as_mut_slice().iter_mut().zip(src.as_slice()) {
                *x += y;
            }
        }
    }

    /// `other − self`, elementwise — the fixed-point residual when `other` is `G(self)`.
    fn difference(&self, other: &Self) -> Self {
        let mut out = self.clone();
        for (dst, src) in out.re.iter_mut().zip(&other.re) {
            for (x, y) in dst.as_mut_slice().iter_mut().zip(src.as_slice()) {
                *x = y - *x;
            }
        }
        for (dst, src) in out.im.iter_mut().zip(&other.im) {
            for (x, y) in dst.as_mut_slice().iter_mut().zip(src.as_slice()) {
                *x = y - *x;
            }
        }
        out
    }

    /// RMS over every stored element, real and imaginary — the norm `rms_diff` measures against.
    fn rms(&self) -> f64 {
        let mut acc = 0.0;
        let mut count = 0usize;
        for b in self.re.iter().chain(&self.im) {
            for x in b.as_slice() {
                acc += x * x;
                count += 1;
            }
        }
        if count == 0 {
            0.0
        } else {
            (acc / count as f64).sqrt()
        }
    }

    /// Every stored element as one flat real vector: all real blocks, then all imaginary ones.
    ///
    /// This is the shape [`PulayMixer`](crate::dc::mixer::PulayMixer) works in. Treating
    /// `(re, im)` as one *real* vector is also the correct metric for the extrapolation, which
    /// minimizes the norm of a real linear combination of residuals; a complex `Σ conj(a)·b`
    /// would make the Gram matrix Hermitian rather than symmetric and admit complex
    /// coefficients, which is a different and — for a real-linear response map — wrong fit.
    fn to_flat(&self) -> Vec<f64> {
        let mut out = Vec::with_capacity(2 * self.re.len() * self.nao * self.nao);
        for b in self.re.iter().chain(&self.im) {
            out.extend_from_slice(b.as_slice());
        }
        out
    }

    /// Inverse of [`CxBlocks::to_flat`], in place.
    fn load_flat(&mut self, flat: &[f64]) {
        let mut at = 0;
        for b in self.re.iter_mut().chain(self.im.iter_mut()) {
            let n = b.as_slice().len();
            b.as_mut_slice().copy_from_slice(&flat[at..at + n]);
            at += n;
        }
        debug_assert_eq!(at, flat.len());
    }
}

/// One translation's block of a half-stored [`RealSpaceBlocks`], resolved once.
///
/// The lookup used to happen per *element*, inside the `O(norb⁴)` two-electron loops, by scanning
/// `blocks.ht` for the matching translation — an `O(N_t)` factor on work that is already the
/// dominant cost of the skeleton. Resolving the block once per atom pair, where the translation
/// is fixed anyway, removes that factor entirely.
#[derive(Clone, Copy)]
enum BlockRef<'a> {
    /// `P(T)` stored directly.
    Direct(&'a Matrix),
    /// `P(−T) = P(T)ᵀ`, so indices are swapped on read.
    Transposed(&'a Matrix),
    /// Outside the stored set: zero, which is the cutoff rather than an error.
    Zero,
}

impl BlockRef<'_> {
    #[inline]
    fn get(&self, i: usize, j: usize) -> f64 {
        match self {
            BlockRef::Direct(m) => m[(i, j)],
            BlockRef::Transposed(m) => m[(j, i)],
            BlockRef::Zero => 0.0,
        }
    }
}

/// Resolve the block for translation `t`, honouring the half-storage convention `P(−T) = P(T)ᵀ`.
fn block_ref(blocks: &RealSpaceBlocks, t: [i32; 3]) -> BlockRef<'_> {
    if t == [0, 0, 0] {
        return BlockRef::Direct(&blocks.h0);
    }
    let positive = t > [0, 0, 0];
    let tp = if positive { t } else { [-t[0], -t[1], -t[2]] };
    match blocks.ht.iter().find(|(tt, _)| *tt == tp) {
        Some((_, m)) if positive => BlockRef::Direct(m),
        Some((_, m)) => BlockRef::Transposed(m),
        None => BlockRef::Zero,
    }
}

/// The full translation set a perturbation needs: every stored translation and its negation.
///
/// [`RealSpaceBlocks`] keeps a canonical half-set; the perturbation needs both signs because
/// `e^{i q·T}` and `e^{−i q·T}` are different numbers.
pub fn full_translations(blocks: &RealSpaceBlocks) -> Vec<[i32; 3]> {
    // Membership by set, not by `contains` on the growing vector, which made this `O(N_t²)`.
    // The order of `out` is still insertion order, which the block layout depends on.
    let mut seen = std::collections::HashSet::with_capacity(2 * blocks.ht.len() + 1);
    let mut out = vec![[0, 0, 0]];
    seen.insert([0, 0, 0]);
    for (t, _) in &blocks.ht {
        for cand in [*t, [-t[0], -t[1], -t[2]]] {
            if seen.insert(cand) {
                out.push(cand);
            }
        }
    }
    out
}

/// One nonzero of a bare perturbation: translation slot, row, column, value.
type BareEntry = (u32, u32, [f64; 2]);

/// One perturbation's bare Fock derivative, as a list of its nonzero entries.
///
/// # Why this is not `nao²` per translation
///
/// Displacing atom `a` changes the Hamiltonian only where `a` appears. The resonance and
/// exchange terms touch the blocks `(a, b)` and `(b, a)` for the neighbours `b` of `a`, and the
/// core-attraction and Coulomb terms touch the on-site blocks `(a, a)` and `(b, b)` — a
/// handful of `norb × norb` blocks, not the whole matrix. So `nnz` is `O(N)` per perturbation
/// against `N_t · nao²` dense.
///
/// That difference is the order. Contracting `D^resp_{j,j'}` over every pair of perturbations
/// costs `ndof² · nnz = O(N³)` here where the dense form costs `ndof² · N_t · nao² = O(N⁴·N_t)`;
/// and holding all `3N` of them costs `O(ndof · nnz) = O(N²)` rather than `O(ndof · N_t · nao²)`,
/// which was the memory ceiling of the method — ~480 MB at twenty atoms, and a wall not far
/// beyond.
///
/// Grouping by translation matters as much as the sparsity: the Bloch phase `e^{ik·T}` depends
/// only on `(k, T)`, so a group lets it be computed once rather than once per entry.
pub struct SparseBare {
    /// The translation set, in the order the dense [`CxBlocks`] uses. Kept so a slot index is
    /// meaningful against a response built on the same set.
    translations: Vec<[i32; 3]>,
    /// One group per translation that has any nonzero entry; empty translations are omitted.
    groups: Vec<(usize, Vec<BareEntry>)>,
    nao: usize,
}

impl SparseBare {
    pub fn nnz(&self) -> usize {
        self.groups.iter().map(|(_, e)| e.len()).sum()
    }

    /// What the dense form would have held, for the same shape.
    pub fn dense_elements(&self) -> usize {
        self.translations.len() * self.nao * self.nao
    }

    pub fn translations(&self) -> &[[i32; 3]] {
        &self.translations
    }

    /// `Σ_T B(T) e^{i k·T}`, materialised densely.
    ///
    /// The band-basis projection needs the full matrix, so it is rebuilt here rather than
    /// stored. That is `O(nao² + nnz)` per `k`, transient.
    pub fn at_k(&self, k: &KPoint) -> (Matrix, Matrix) {
        let n = self.nao;
        let mut re = Matrix::zeros(n, n);
        let mut im = Matrix::zeros(n, n);
        for (slot, entries) in &self.groups {
            let phase = k.phase(self.translations[*slot]);
            let (c, s) = (phase.cos(), phase.sin());
            for &(row, col, v) in entries {
                let (i, j) = (row as usize, col as usize);
                re[(i, j)] += c * v[0] - s * v[1];
                im[(i, j)] += c * v[1] + s * v[0];
            }
        }
        (re, im)
    }

    /// `Σ_T B(T)`, the `k = 0` Bloch sum, real part only.
    pub fn summed_real(&self) -> Matrix {
        let mut out = Matrix::zeros(self.nao, self.nao);
        for (_, entries) in &self.groups {
            for &(row, col, v) in entries {
                out[(row as usize, col as usize)] += v[0];
            }
        }
        out
    }

    /// Largest `|Im|` anywhere.
    pub fn max_imaginary(&self) -> f64 {
        self.groups
            .iter()
            .flat_map(|(_, e)| e.iter())
            .fold(0.0_f64, |m, (_, _, v)| m.max(v[1].abs()))
    }
}

/// Accumulates one perturbation's nonzeros, with [`CxBlocks::add`]'s signature.
///
/// Having the same `add` is the point: the four-case scatter in [`bare_perturbation`] is the
/// piece of this module that is hardest to get right and easiest to break, so it is left
/// character for character as it was and only its destination changed.
struct BareBuilder<'a> {
    index: &'a std::collections::HashMap<[i32; 3], usize>,
    entries: std::collections::HashMap<(u32, u32, u32), [f64; 2]>,
}

impl BareBuilder<'_> {
    /// Add `[re, im]` at `(row, col)` of the block at `t`; translations outside the set are
    /// dropped, which is the cutoff and not an error — exactly as the dense form does.
    #[inline]
    fn add(&mut self, t: [i32; 3], row: usize, col: usize, value: [f64; 2]) {
        if let Some(&slot) = self.index.get(&t) {
            let e = self
                .entries
                .entry((slot as u32, row as u32, col as u32))
                .or_insert([0.0, 0.0]);
            e[0] += value[0];
            e[1] += value[1];
        }
    }

    /// Group by translation and drop the exact zeros the accumulation may have produced.
    ///
    /// The threshold is exact equality, not a tolerance: the sparsity here is structural — a
    /// block either has a term in it or does not — and a numeric drop tolerance would turn a
    /// statement about which atoms interact into an approximation nobody asked for.
    fn finish(self, translations: &[[i32; 3]], nao: usize) -> SparseBare {
        let mut grouped: Vec<Vec<BareEntry>> = vec![Vec::new(); translations.len()];
        for ((slot, row, col), v) in self.entries {
            if v[0] != 0.0 || v[1] != 0.0 {
                grouped[slot as usize].push((row, col, v));
            }
        }
        let mut groups = Vec::new();
        for (slot, mut entries) in grouped.into_iter().enumerate() {
            if entries.is_empty() {
                continue;
            }
            // Sorted so the contraction walks memory in order, and so a run is reproducible:
            // the map's iteration order is not.
            entries.sort_unstable_by_key(|(r, c, _)| (*r, *c));
            groups.push((slot, entries));
        }
        groups.sort_unstable_by_key(|(slot, _)| *slot);
        SparseBare {
            translations: translations.to_vec(),
            groups,
            nao,
        }
    }
}

/// The bare (fixed-density) perturbation blocks for all `3N` degrees of freedom.
///
/// `Δh^{Aα,q}(T)` such that the matrix element coupling `⟨u_{m,k+q}|` to `|u_{n,k}⟩` is the Bloch
/// sum `Σ_T Δh(T) e^{i k·T}`.
///
/// # The four cases
///
/// For a pair `(a, b, T)` — `a` in cell 0, `b` in cell `T`, pair vector `d = R_b + T − R_a` —
/// every term is a function of `d` alone, so displacing `b` moves `d` forwards and displacing `a`
/// moves it backwards. Each term also lands in a block whose row atom is either `a` (in cell 0) or
/// `b` (in cell 0, the same pair re-expressed with `a` at `−T`). Crossing those gives:
///
/// | displaced | sign | that atom's cell, from the row atom | phase |
/// |---|---|---|---|
/// | `a` | `−1` | 0 | `1` |
/// | `b` | `+1` | `T` | `e^{i q·T}` |
/// | `b` | `+1` | 0 | `1` |
/// | `a` | `−1` | `−T` | `e^{−i q·T}` |
///
/// The first two feed blocks whose row atom is `a`, the last two blocks whose row atom is `b`.
#[allow(clippy::too_many_arguments)]
pub fn bare_perturbation(
    molecule: &Molecule,
    params: &Pm6Parameters,
    basis: &Basis,
    cell: &Cell,
    pairs: &crate::pbc::hamiltonian::PeriodicPairs,
    density: &RealSpaceBlocks,
    exchange: &RealSpaceBlocks,
    exchange_scale: f64,
    q_frac: [f64; 3],
    translations: &[[i32; 3]],
    monopole: Option<&MonopoleChannel>,
) -> Result<Vec<SparseBare>> {
    let nat = molecule.atoms.len();
    let ndof = 3 * nat;
    let nao = basis.nao;
    // One shared translation → slot map. The builders below only ever look up, so they borrow
    // it rather than each carrying a copy — which at `3N` builders would be the `O(N · N_t)`
    // this structure exists to avoid.
    let index: std::collections::HashMap<[i32; 3], usize> = translations
        .iter()
        .enumerate()
        .map(|(i, t)| (*t, i))
        .collect();
    let mut bare: Vec<BareBuilder> = (0..ndof)
        .map(|_| BareBuilder {
            index: &index,
            entries: std::collections::HashMap::new(),
        })
        .collect();

    for pr in &pairs.pairs {
        let shift = Vec3::new(pr.shift[0], pr.shift[1], pr.shift[2]);
        let pd = super::hessian::pair_dual1(molecule, params, pr.a, pr.b, shift)?;
        let (a, b) = (pd.a, pd.b);
        // `pair_dual1` may swap the pair to put the heavier partner first; if it did, the pair
        // vector — and so the translation that goes with it — is negated too.
        let t = {
            let raw = pair_translation(pr.shift, cell);
            if a == pr.a {
                raw
            } else {
                [-raw[0], -raw[1], -raw[2]]
            }
        };
        let neg_t = [-t[0], -t[1], -t[2]];
        if a == b && t == [0, 0, 0] {
            continue;
        }
        // Resolved once per pair, where the translation is fixed, rather than per element.
        // Exchange is the only term here that reads a cross-cell density block, and it is also
        // the only spin-dependent one: closed shell contracts the *total* density at ½, open
        // shell contracts `P^σ` at 1. Coulomb below keeps reading the total density either way.
        let pblk = block_ref(exchange, t);
        let ea = params.element(molecule.atoms[a].z)?;
        let eb = params.element(molecule.atoms[b].z)?;
        let (oa, ob) = (basis.atom_offset[a], basis.atom_offset[b]);
        let (na, nb) = (basis.atom_norb[a], basis.atom_norb[b]);

        let angle = q_phase(q_frac, t);
        let phase = [angle.cos(), angle.sin()];
        let conj = [phase[0], -phase[1]];
        let one = [1.0, 0.0];

        for axis in 0..3 {
            let cases: [(usize, f64, [f64; 2], bool); 4] = [
                (a, -1.0, one, true),   // a in cell 0, row atom a
                (b, 1.0, phase, true),  // b in cell T, row atom a
                (b, 1.0, one, false),   // b in cell 0, row atom b
                (a, -1.0, conj, false), // a in cell −T, row atom b
            ];
            for (atom, sign, ph, row_is_a) in cases {
                let target = &mut bare[3 * atom + axis];
                let scale = |x: f64| -> [f64; 2] { [ph[0] * sign * x, ph[1] * sign * x] };

                if row_is_a {
                    // Resonance, into H(T)[a, b].
                    for i in 0..na {
                        let bi = crate::gradient::resonance_beta(ea, basis.aos[oa + i].orb);
                        for j in 0..nb {
                            let bj = crate::gradient::resonance_beta(eb, basis.aos[ob + j].orb);
                            let v = 0.5 * (bi + bj) * pd.s[i][j].d[axis];
                            target.add(t, oa + i, ob + j, scale(v));
                        }
                    }
                    // b's core attracting a's electrons, into H(0)[a, a].
                    for i in 0..na {
                        for j in 0..na {
                            target.add([0, 0, 0], oa + i, oa + j, scale(pd.te.e1b(i, j).d[axis]));
                        }
                    }
                    // Coulomb from b's on-site density, into H(0)[a, a].
                    for mu in 0..na {
                        for nu in 0..na {
                            let mut acc = 0.0;
                            for la in 0..nb {
                                for si in 0..nb {
                                    acc += density.h0[(ob + la, ob + si)]
                                        * pd.te.two_e(mu, nu, la, si).d[axis];
                                }
                            }
                            target.add([0, 0, 0], oa + mu, oa + nu, scale(acc));
                        }
                    }
                    // Exchange, into H(T)[a, b]; it reads P^T between the two cells.
                    for mu in 0..na {
                        for la in 0..nb {
                            let mut acc = 0.0;
                            for nu in 0..na {
                                for si in 0..nb {
                                    acc += pblk.get(oa + nu, ob + si)
                                        * pd.te.two_e(mu, nu, la, si).d[axis];
                                }
                            }
                            target.add(t, oa + mu, ob + la, scale(-exchange_scale * acc));
                        }
                    }
                } else {
                    // The same pair with `b` in cell 0 and `a` in cell −T.
                    for i in 0..na {
                        let bi = crate::gradient::resonance_beta(ea, basis.aos[oa + i].orb);
                        for j in 0..nb {
                            let bj = crate::gradient::resonance_beta(eb, basis.aos[ob + j].orb);
                            let v = 0.5 * (bi + bj) * pd.s[i][j].d[axis];
                            target.add(neg_t, ob + j, oa + i, scale(v));
                        }
                    }
                    // a's core attracting b's electrons, into H(0)[b, b].
                    for k in 0..nb {
                        for l in 0..nb {
                            target.add([0, 0, 0], ob + k, ob + l, scale(pd.te.e2a(k, l).d[axis]));
                        }
                    }
                    // Coulomb from a's on-site density, into H(0)[b, b].
                    for la in 0..nb {
                        for si in 0..nb {
                            let mut acc = 0.0;
                            for mu in 0..na {
                                for nu in 0..na {
                                    acc += density.h0[(oa + mu, oa + nu)]
                                        * pd.te.two_e(mu, nu, la, si).d[axis];
                                }
                            }
                            target.add([0, 0, 0], ob + la, ob + si, scale(acc));
                        }
                    }
                    // Exchange, into H(−T)[b, a].
                    for mu in 0..na {
                        for la in 0..nb {
                            let mut acc = 0.0;
                            for nu in 0..na {
                                for si in 0..nb {
                                    acc += pblk.get(oa + nu, ob + si)
                                        * pd.te.two_e(mu, nu, la, si).d[axis];
                                }
                            }
                            target.add(neg_t, ob + la, oa + mu, scale(-exchange_scale * acc));
                        }
                    }
                }
            }
        }
    }

    // The long-range monopole part of the derivative Fock.
    //
    // The Fock carries `−φ_a` on atom `a`'s diagonal and `φ` moves with the geometry, so a
    // displacement changes it even at frozen charges. Everything above is a *pair* term, cut
    // off at the integral radius; this is what lies beyond that radius, and leaving it out is
    // not a small approximation in an ionic cell — it is the whole Madelung field.
    //
    // Local to atom `a`'s own diagonal, so `T = 0` and `μ = ν`, which is where the potential
    // enters the Fock in the first place. The analytic k-point Hessian has had this term since
    // 0.1.2 (`fock_derivatives`' `coupling` argument); the perturbation theory did not, and the
    // two disagreed by `3.8e-2 eV/Bohr²` at the zone centre of an H–F chain because of it.
    if let Some(mono) = monopole {
        for (dof, target) in bare.iter_mut().enumerate() {
            for ia in 0..nat {
                let v = mono.potential_derivative(dof, ia);
                if v[0] == 0.0 && v[1] == 0.0 {
                    continue;
                }
                let off = basis.atom_offset[ia];
                for mu in 0..basis.atom_norb[ia] {
                    target.add([0, 0, 0], off + mu, off + mu, [-v[0], -v[1]]);
                }
            }
        }
    }

    Ok(bare
        .into_iter()
        .map(|b| b.finish(translations, nao))
        .collect())
}

/// Integer translation of a Cartesian pair shift.
pub(crate) fn pair_translation(shift: [f64; 3], cell: &Cell) -> [i32; 3] {
    match cell.vectors.inverse() {
        Some(inv) => {
            let f = inv.mul_vec(Vec3::new(shift[0], shift[1], shift[2]));
            [f.x.round() as i32, f.y.round() as i32, f.z.round() as i32]
        }
        None => [0, 0, 0],
    }
}

/// `q·T` in radians, from **fractional** reciprocal coordinates.
///
/// The same convention as [`KPoint::phase`], deliberately: mixing a Cartesian `q·T` here with a
/// fractional `k·T` there is a sign-and-scale error that survives every symmetry check, because
/// both conventions give a Hermitian `D(q)` with the right acoustic modes — just at the wrong `q`.
#[inline]
pub fn q_phase(q_frac: [f64; 3], t: [i32; 3]) -> f64 {
    std::f64::consts::TAU
        * (q_frac[0] * t[0] as f64 + q_frac[1] * t[1] as f64 + q_frac[2] * t[2] as f64)
}

/// A square complex matrix, stored as separate real and imaginary parts.
///
/// Only what `D(q)` needs. Real and imaginary parts are kept in separate arrays rather than
/// interleaved because every accumulation is a real multiply-add against a phase.
#[derive(Clone, Debug)]
pub struct CxMat {
    pub n: usize,
    pub re: Vec<f64>,
    pub im: Vec<f64>,
}

impl CxMat {
    pub fn zeros(n: usize) -> Self {
        Self {
            n,
            re: vec![0.0; n * n],
            im: vec![0.0; n * n],
        }
    }

    #[inline]
    pub fn get(&self, i: usize, j: usize) -> (f64, f64) {
        let k = i * self.n + j;
        (self.re[k], self.im[k])
    }

    #[inline]
    fn add(&mut self, i: usize, j: usize, v: [f64; 2]) {
        let k = i * self.n + j;
        self.re[k] += v[0];
        self.im[k] += v[1];
    }

    /// `½(M + M†)`. `D(q)` is Hermitian by construction, so this removes rounding, not physics —
    /// [`hermiticity_error`](Self::hermiticity_error) is what checks the construction.
    pub fn hermitised(&self) -> Self {
        let n = self.n;
        let mut out = Self::zeros(n);
        for i in 0..n {
            for j in 0..n {
                let (ar, ai) = self.get(i, j);
                let (br, bi) = self.get(j, i);
                out.re[i * n + j] = 0.5 * (ar + br);
                out.im[i * n + j] = 0.5 * (ai - bi);
            }
        }
        out
    }

    /// Largest `|M − M†|` anywhere.
    pub fn hermiticity_error(&self) -> f64 {
        let n = self.n;
        let mut worst = 0.0_f64;
        for i in 0..n {
            for j in 0..n {
                let (ar, ai) = self.get(i, j);
                let (br, bi) = self.get(j, i);
                worst = worst.max((ar - br).abs()).max((ai + bi).abs());
            }
        }
        worst
    }
}

#[inline]
fn cmul(a: [f64; 2], b: [f64; 2]) -> [f64; 2] {
    [a[0] * b[0] - a[1] * b[1], a[0] * b[1] + a[1] * b[0]]
}

/// Scatter one pair's `3 × 3` second-derivative block into `D(q)` with the phases a wavevector
/// demands.
///
/// The diagonal entries carry no phase; the off-diagonal ones carry `e^{±i q·T}`. A self-image
/// pair cancels to nothing at `q = 0` but contributes `2h(1 − cos q·T)` away from it — an atom
/// really does feel its own images when they move out of step with it, which is why the Γ routine
/// may skip such pairs and this one may not.
fn scatter_q(out: &mut CxMat, a: usize, b: usize, block: &[[f64; 3]; 3], phase: [f64; 2]) {
    let conj = [phase[0], -phase[1]];
    for (i, row) in block.iter().enumerate() {
        for (j, value) in row.iter().enumerate() {
            let w = *value;
            out.add(3 * a + i, 3 * a + j, [w, 0.0]);
            out.add(3 * b + i, 3 * b + j, [w, 0.0]);
            out.add(3 * a + i, 3 * b + j, cmul([-w, 0.0], phase));
            out.add(3 * b + i, 3 * a + j, cmul([-w, 0.0], conj));
        }
    }
}

/// The fixed-density ("skeleton") contribution to `D(q)`.
///
/// The same pair energies the Γ Hessian differentiates, scattered with wavevector phases. Uses
/// `P^T` for the terms that pair orbitals across the two cells (resonance, exchange) and `P^0` for
/// the on-site Coulomb — the same split [`crate::pbc::kscf::build_fock_blocks`] makes.
#[allow(clippy::too_many_arguments)]
pub fn skeleton_q(
    molecule: &Molecule,
    params: &Pm6Parameters,
    basis: &Basis,
    cell: &Cell,
    pairs: &crate::pbc::hamiltonian::PeriodicPairs,
    density: &RealSpaceBlocks,
    exchange: &[&RealSpaceBlocks],
    exchange_scale: f64,
    q_frac: [f64; 3],
    cutoff: f64,
) -> Result<CxMat> {
    use crate::dual::Scalar;
    use crate::dual2::Dual2;

    let nat = molecule.atoms.len();
    let mut out = CxMat::zeros(3 * nat);

    for pr in &pairs.pairs {
        let shift = Vec3::new(pr.shift[0], pr.shift[1], pr.shift[2]);
        let pd = super::hessian::pair_dual2_pub(molecule, params, pr.a, pr.b, shift)?;
        let (a, b) = (pd.a, pd.b);
        let raw = pair_translation(pr.shift, cell);
        let t = if a == pr.a {
            raw
        } else {
            [-raw[0], -raw[1], -raw[2]]
        };
        if a == b && t == [0, 0, 0] {
            continue;
        }
        // Resolved once per pair: the inner loops below are O(norb^4) and used to search the
        // translation list on every one of those element reads.
        let pblk = block_ref(density, t);
        // The exchange energy is the one term that is not a functional of the total density:
        // closed shell is `−½ P·P`, open shell `−Σ_σ P^σ·P^σ`. The two agree when
        // `P^α = P^β = P/2`, which is why one expression with a scale covers both.
        let xblk: Vec<BlockRef> = exchange.iter().map(|x| block_ref(x, t)).collect();
        let ea = params.element(molecule.atoms[a].z)?;
        let eb = params.element(molecule.atoms[b].z)?;
        let (oa, ob) = (basis.atom_offset[a], basis.atom_offset[b]);
        let (na, nb) = (basis.atom_norb[a], basis.atom_norb[b]);

        let mut epair = Dual2::constant(0.0);
        for i in 0..na {
            let bi = crate::gradient::resonance_beta(ea, basis.aos[oa + i].orb);
            for j in 0..nb {
                let bj = crate::gradient::resonance_beta(eb, basis.aos[ob + j].orb);
                epair = epair + pd.s[i][j] * (pblk.get(oa + i, ob + j) * (bi + bj));
            }
        }
        for i in 0..na {
            for j in 0..na {
                epair = epair + pd.te.e1b(i, j) * density.h0[(oa + i, oa + j)];
            }
        }
        for k in 0..nb {
            for l in 0..nb {
                epair = epair + pd.te.e2a(k, l) * density.h0[(ob + k, ob + l)];
            }
        }
        for mu in 0..na {
            for nu in 0..na {
                for la in 0..nb {
                    for si in 0..nb {
                        let coul = density.h0[(oa + mu, oa + nu)] * density.h0[(ob + la, ob + si)];
                        let exch = -exchange_scale
                            * xblk
                                .iter()
                                .map(|x| x.get(oa + mu, ob + la) * x.get(oa + nu, ob + si))
                                .sum::<f64>();
                        epair = epair + pd.te.two_e(mu, nu, la, si) * (coul + exch);
                    }
                }
            }
        }
        let angle = q_phase(q_frac, t);
        scatter_q(&mut out, a, b, &epair.h, [angle.cos(), angle.sin()]);
    }

    // Core-core, over the same neighbour list the energy summed.
    {
        use crate::neighbors::NeighborList;
        use crate::repulsion::pair_core_energy_scalar;
        let positions: Vec<Vec3> = molecule.atoms.iter().map(|a| a.position).collect();
        let list = NeighborList::build(&positions, Some(cell), cutoff);
        for np in list.pairs() {
            if np.i == np.j && np.shift == [0.0, 0.0, 0.0] {
                continue;
            }
            let (zi, zj) = (molecule.atoms[np.i].z, molecule.atoms[np.j].z);
            let (ei, ej) = (params.element(zi)?, params.element(zj)?);
            let shift = Vec3::new(np.shift[0], np.shift[1], np.shift[2]);
            let d = molecule.atoms[np.j].position + shift - molecule.atoms[np.i].position;
            let dvec = [Dual2::var(d.x, 0), Dual2::var(d.y, 1), Dual2::var(d.z, 2)];
            let r = (dvec[0] * dvec[0] + dvec[1] * dvec[1] + dvec[2] * dvec[2]).sqrt();
            let e = pair_core_energy_scalar::<Dual2>(params, ei, ej, zi, zj, r);
            let t = pair_translation(np.shift, cell);
            let angle = q_phase(q_frac, t);
            scatter_q(&mut out, np.i, np.j, &e.h, [angle.cos(), angle.sin()]);
        }
    }

    Ok(out)
}

// ---------------------------------------------------------------------------
// complex matrix helpers
// ---------------------------------------------------------------------------

/// `A · B` for complex matrices held as `(re, im)` pairs.
fn cmat_mul(a: (&Matrix, &Matrix), b: (&Matrix, &Matrix)) -> (Matrix, Matrix) {
    // (Ar + iAi)(Br + iBi) = (ArBr − AiBi) + i(ArBi + AiBr)
    let rr = a.0.matmul_seq(b.0);
    let ii = a.1.matmul_seq(b.1);
    let ri = a.0.matmul_seq(b.1);
    let ir = a.1.matmul_seq(b.0);
    let mut re = rr;
    let mut im = ri;
    for (x, y) in re.as_mut_slice().iter_mut().zip(ii.as_slice()) {
        *x -= y;
    }
    for (x, y) in im.as_mut_slice().iter_mut().zip(ir.as_slice()) {
        *x += y;
    }
    (re, im)
}

/// `A†` — transpose with the imaginary part negated.
fn cmat_adjoint(a: (&Matrix, &Matrix)) -> (Matrix, Matrix) {
    let re = a.0.transpose();
    let mut im = a.1.transpose();
    for v in im.as_mut_slice() {
        *v = -*v;
    }
    (re, im)
}

/// The two-electron response of the Fock to a density change at wavevector `q`.
///
/// The linear kernel `K[Δp]` alone — no core Hamiltonian, no nuclear charges, nothing that does
/// not move with the density. It mirrors [`crate::pbc::kscf::build_fock_blocks`] term for term,
/// and the only additions are the `e^{±i q·T}` factors on the **Coulomb** couplings.
///
/// The exchange gets none, and that asymmetry is the thing to get right. Coulomb couples the
/// **on-site** block of one atom to the on-site block of another in cell `T`, and it is that
/// second block which carries the perturbation phase. Exchange couples the `(0, T)` block, whose
/// perturbation prefactor is `e^{i q·0} = 1`. Swapping the two produces a plausible and wrong
/// dispersion.
#[allow(clippy::too_many_arguments)]
fn fock_response_q(
    molecule: &Molecule,
    params: &Pm6Parameters,
    basis: &Basis,
    cell: &Cell,
    pairs: &crate::pbc::hamiltonian::PeriodicPairs,
    q_frac: [f64; 3],
    delta_p: &CxBlocks,
    delta_exchange: &CxBlocks,
    exchange_scale: f64,
    monopole: Option<&MonopoleChannel>,
) -> Result<CxBlocks> {
    let nao = basis.nao;
    let mut out = CxBlocks::zeros(delta_p.translations.to_vec(), nao);
    let zero = delta_p
        .position([0, 0, 0])
        .expect("the block set contains the zero translation");
    let (p0r, p0i) = (&delta_p.re[zero], &delta_p.im[zero]);
    // Coulomb reads the **total** response density, exchange only its own spin channel. Closed
    // shell passes the same blocks for both with `exchange_scale = ½`; open shell passes
    // `Δp^α + Δp^β` and `Δp^σ` with `exchange_scale = 1`. The two coincide when the channels are
    // equal, which is the closed-shell case, so there is one expression rather than two.
    let (x0r, x0i) = {
        let z = delta_exchange
            .position([0, 0, 0])
            .expect("the block set contains the zero translation");
        (&delta_exchange.re[z], &delta_exchange.im[z])
    };

    // One-centre J − K on the home cell. Local, so no phase.
    for (ia, atom) in molecule.atoms.iter().enumerate() {
        let elem = params.element(atom.z)?;
        let off = basis.atom_offset[ia];
        let n = basis.atom_norb[ia];
        let (gss, gsp, gpp, gp2, hsp) = (elem.g_ss, elem.g_sp, elem.g_pp, elem.g_p2, elem.h_sp);
        let oc = |a: usize, b: usize, c: usize, d: usize| -> f64 {
            match &elem.onecenter {
                Some(spd) => spd.get(a, b, c, d),
                None => crate::fock::oc_two_electron(a, b, c, d, gss, gsp, gpp, gp2, hsp),
            }
        };
        for mu in 0..n {
            for nu in 0..n {
                let mut acc = [0.0, 0.0];
                for la in 0..n {
                    for si in 0..n {
                        let j = oc(mu, nu, la, si);
                        let k = exchange_scale * oc(mu, la, nu, si);
                        acc[0] += p0r[(off + la, off + si)] * j - x0r[(off + la, off + si)] * k;
                        acc[1] += p0i[(off + la, off + si)] * j - x0i[(off + la, off + si)] * k;
                    }
                }
                out.add([0, 0, 0], off + mu, off + nu, acc);
            }
        }
    }

    for pair in &pairs.pairs {
        let te = &pair.te;
        let (a, b) = (pair.a, pair.b);
        let (oa, ob) = (basis.atom_offset[a], basis.atom_offset[b]);
        let (na, nb) = (te.norb_i, te.norb_j);
        let t = pair_translation(pair.shift, cell);
        let neg_t = [-t[0], -t[1], -t[2]];
        let angle = q_phase(q_frac, t);
        let phase = [angle.cos(), angle.sin()];
        let conj = [phase[0], -phase[1]];

        // Coulomb: a's on-site block sees b's density in cell T (phase e^{+i q·T}); b's sees a's
        // in cell −T (phase e^{−i q·T}).
        for mu in 0..na {
            for nu in 0..na {
                let mut acc = [0.0, 0.0];
                for la in 0..nb {
                    for si in 0..nb {
                        let w = te.two_e(mu, nu, la, si);
                        acc[0] += p0r[(ob + la, ob + si)] * w;
                        acc[1] += p0i[(ob + la, ob + si)] * w;
                    }
                }
                out.add([0, 0, 0], oa + mu, oa + nu, cmul(acc, phase));
            }
        }
        for la in 0..nb {
            for si in 0..nb {
                let mut acc = [0.0, 0.0];
                for mu in 0..na {
                    for nu in 0..na {
                        let w = te.two_e(mu, nu, la, si);
                        acc[0] += p0r[(oa + mu, oa + nu)] * w;
                        acc[1] += p0i[(oa + mu, oa + nu)] * w;
                    }
                }
                out.add([0, 0, 0], ob + la, ob + si, cmul(acc, conj));
            }
        }

        // Exchange: the response block at this translation, unphased, into F(T) and F(−T).
        let Some(idx) = delta_exchange.position(t) else {
            continue;
        };
        let (ptr, pti) = (&delta_exchange.re[idx], &delta_exchange.im[idx]);
        for mu in 0..na {
            for la in 0..nb {
                let mut acc = [0.0, 0.0];
                for nu in 0..na {
                    for si in 0..nb {
                        let w = te.two_e(mu, nu, la, si);
                        acc[0] += ptr[(oa + nu, ob + si)] * w;
                        acc[1] += pti[(oa + nu, ob + si)] * w;
                    }
                }
                // −½ P^T closed shell, −P^{σ,T} open shell — the same weight the Fock build uses.
                let v = [-exchange_scale * acc[0], -exchange_scale * acc[1]];
                out.add(t, oa + mu, ob + la, v);
                // The `−T` block is the `+T` one times `e^{−iq·T}`, **not** its complex
                // conjugate.
                //
                // `ΔF` is the derivative of a symmetric matrix along the complexified pattern
                // `u e^{iq·R}`, so it stays symmetric rather than becoming Hermitian:
                // `ΔF_{λR',μR} = ΔF_{μR,λR'}`. Writing both in the convention where the *row*
                // cell carries the phase — `ΔF_{μR,νR'} = e^{iq·R} Δf_{μν}(T)` — gives
                // `Δf_{λμ}(−T) = e^{−iq·T} Δf_{μλ}(T)`.
                //
                // Conjugation and this phase agree exactly when `Δf(T)` is real, which is the
                // zone centre — which is why `q = 0` reproduced the analytic Hessian to 1e-9
                // while `q = ½` sat 128 cm⁻¹ from its own supercell with every symmetry-required
                // degeneracy broken and every frequency too high. `bare_perturbation` builds the
                // same block with the same phase and always did; only the kernel disagreed.
                out.add(neg_t, ob + la, oa + mu, cmul(v, conj));
            }
        }
    }

    // The long-range monopole response: the response density moves charge between atoms, and
    // that changes the Madelung potential every orbital sits in. The pair terms above stop at
    // the integral cutoff; this is the rest of the lattice.
    //
    // `Δq_b = −Σ_{μ∈b} Δp(0)_{μμ}` (a charge falls as a population rises) and the Fock carries
    // `−φ`, so the two signs cancel and what is added is `+Σ_b M_ab Σ_μ Δp(0)_{μμ}`. Same
    // expression, same subtraction of the near pairs, as `response_fock_k` reaches through
    // `build_fock_blocks`' `long_range` argument on the analytic side.
    if let Some(mono) = monopole {
        let nat = molecule.atoms.len();
        let dq: Vec<[f64; 2]> = (0..nat)
            .map(|ib| {
                let off = basis.atom_offset[ib];
                let mut acc = [0.0, 0.0];
                for mu in 0..basis.atom_norb[ib] {
                    acc[0] += p0r[(off + mu, off + mu)];
                    acc[1] += p0i[(off + mu, off + mu)];
                }
                acc
            })
            .collect();
        for ia in 0..nat {
            let mut acc = [0.0, 0.0];
            for (ib, d) in dq.iter().enumerate() {
                let c = cmul(mono.coupling(ia, ib), *d);
                acc[0] += c[0];
                acc[1] += c[1];
            }
            let off = basis.atom_offset[ia];
            for mu in 0..basis.atom_norb[ia] {
                out.add([0, 0, 0], off + mu, off + mu, acc);
            }
        }
    }

    Ok(out)
}

/// Every point of an `n₁×n₂×n₃` Monkhorst–Pack mesh, unfolded and equally weighted.
///
/// The **full** mesh, not the time-reversal-reduced one the SCF uses. Folding pairs `k` with `−k`;
/// a `q ≠ 0` response relates `k` to `k + q`, which is a different pairing entirely, and reusing
/// the folded set silently averages the wrong partners together.
///
/// `gamma_centred` must match what the SCF sampled. It used to be ignored, and the Γ-centred
/// convention hard-coded: a caller who asked for a shifted Monkhorst–Pack mesh then got a response
/// built on one sampling of the zone and a ground-state density built on another. Nothing about
/// that is visible in the result — it converges perfectly well and is wrong — which is why the
/// convention is now a parameter rather than an assumption.
fn full_mesh(n: [usize; 3], gamma_centred: bool) -> Vec<KPoint> {
    let n = [n[0].max(1), n[1].max(1), n[2].max(1)];
    let total = (n[0] * n[1] * n[2]) as f64;
    // The same coordinate rule as `KMesh::monkhorst_pack`, minus the time-reversal folding.
    let coord = |i: usize, ni: usize| -> f64 {
        if ni <= 1 {
            return 0.0;
        }
        if gamma_centred {
            i as f64 / ni as f64
        } else {
            (2.0 * i as f64 - ni as f64 + 1.0) / (2.0 * ni as f64)
        }
    };
    let mut out = Vec::with_capacity(n[0] * n[1] * n[2]);
    for i in 0..n[0] {
        for j in 0..n[1] {
            for k in 0..n[2] {
                out.push(KPoint {
                    frac: [coord(i, n[0]), coord(j, n[1]), coord(k, n[2])],
                    weight: 1.0 / total,
                });
            }
        }
    }
    out
}

/// One `k`, its partner at `k + q`, and everything the response needs from both.
struct BandPair {
    k: KPoint,
    eps_k: Vec<f64>,
    c_k: (Matrix, Matrix),
    occ_k: Vec<f64>,
    eps_kq: Vec<f64>,
    c_kq: (Matrix, Matrix),
    occ_kq: Vec<f64>,
}

/// Whether the long-range monopole (Ewald) term enters the response.
///
/// The Ewald kernel diverges at the zone centre in every dimensionality — `4π/(Vq²)` in 3-D,
/// `2π/(A|q|)` on a slab, `−2ln|q|` on a wire — but the *contribution to* `D(q)` carries two
/// factors of `q` from charge conservation, so only the 3-D case opens at Γ and that opening is
/// LO–TO splitting. See `docs/pbc.md`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum LongRange {
    /// Include it wherever there is a lattice to sum over. The default.
    ///
    /// At `q = 0` it goes without its non-analytic part, which has a limit along each
    /// direction `q̂` and no value at the point itself, so what is reported at Γ is the
    /// transverse spectrum — as in every other phonon code. Including that part there was
    /// wrong by 68 cm⁻¹ on a polyethylene chain and by 170 cm⁻¹, plus three spurious
    /// −458 cm⁻¹ modes, on a methane molecule alone in a 10 Å box, where there is no LO–TO
    /// splitting to add at all. For the directional limit see
    /// [`ForceConstants::frequencies_at_gamma_along`](crate::pbc::phonon::ForceConstants::frequencies_at_gamma_along).
    #[default]
    Auto,
    /// Require it: a cell with no periodic direction is an error rather than a quiet difference.
    /// At `q = 0` it means the same as `Auto`.
    Require,
    /// Leave it out. Kept so the term's effect can be **measured** rather than argued — the
    /// difference between `Auto` and `Off` is exactly what the long-range physics contributes.
    Off,
}

/// Settings for the perturbation solve.
///
/// # The k-set is deliberately not here
///
/// The coupled-perturbed equations assume the zeroth-order state satisfies the SCF condition,
/// so a response sampled on a finer mesh than the density it is built on would be the response
/// of a different functional. One way to allow a `kmesh` here is to re-run the ground state
/// whenever it is set.
///
/// pm6-rs gets the same guarantee structurally instead: the mesh lives in
/// [`KpointOptions`](crate::pbc::kscf::KpointOptions), which is what
/// [`DfptContext::prepare`] runs the SCF on and what the response reads back. There is one
/// mesh, used by both, so there is nothing to keep in step. Adding a second place to name it
/// would create precisely the inconsistency such a re-run exists to prevent.
#[derive(Clone, Debug)]
pub struct DfptOptions {
    /// Iteration cap on the self-consistent response.
    ///
    /// The default was 80 through 0.2.3, which is too few for an ordinary solid: the
    /// conventional 8-atom cell of **diamond** needs 95, and refused at 80 with a residual of
    /// 5.9e-10 against a 1e-10 target — a solve that had all but arrived. Cubic SrTiO₃ refused
    /// the same way. Neither is an exotic system, so the default now clears them.
    ///
    /// Raising a cap is only safe because hitting it is an **error** rather than a silently
    /// returned iterate: a cap that is too high costs time on a genuinely divergent case, where
    /// one that is too low costs a correct answer on a routine one.
    pub max_iterations: usize,
    /// Convergence threshold on the RMS change in the response density.
    pub tolerance: f64,
    /// Linear mixing weight on the new response density.
    pub mixing: f64,
    /// Whether the long-range monopole term enters. See [`LongRange`].
    pub long_range: LongRange,
    /// Return the first-order response densities in [`DfptResult::response`].
    ///
    /// Off by default because it is `O(ndof · N_t · nao²)` — the largest array the method can
    /// hold, and one the force constants do not need. The solver streams each perturbation
    /// (solve, contract, drop), so asking for this is what *creates* the array rather than
    /// retaining one that already existed.
    pub keep_response: bool,
}

impl Default for DfptOptions {
    fn default() -> Self {
        Self {
            max_iterations: 250,
            tolerance: 1.0e-10,
            mixing: 0.5,
            long_range: LongRange::Auto,
            keep_response: false,
        }
    }
}

impl DfptOptions {
    /// The defaults, with what `scf` says of its coupled-perturbed solve where that is not the
    /// default there.
    pub(crate) fn of(scf: &crate::scf::Pm6Options) -> Self {
        let mut out = Self::default();
        if scf.cphf_max_iterations != crate::scf::Pm6Options::default().cphf_max_iterations {
            out.max_iterations = scf.cphf_max_iterations;
        }
        if let Some(tolerance) = scf.cphf_tolerance {
            out.tolerance = tolerance;
        }
        out
    }

    /// Validate the request against the cell, naming what is wrong rather than picking a winner.
    fn check(&self, cell: &Cell, q_frac: [f64; 3]) -> Result<()> {
        // A `q` component along a non-periodic axis has no meaning: every lattice translation
        // has a zero component there, so the phase `e^{iq·T}` never sees it. Silently treating
        // it as Γ — which is what an integer component used to do — answers a question the
        // caller did not ask.
        for (axis, (&periodic, &component)) in cell.pbc.iter().zip(q_frac.iter()).enumerate() {
            if !periodic && component != 0.0 {
                return Err(crate::error::Pm6Error::InvalidInput(format!(
                    "q has a component {component} along non-periodic axis {axis}; there is no \
                     dispersion in that direction and no lattice translation to carry the phase, \
                     so this is a misunderstanding rather than a harmless no-op"
                )));
            }
        }
        if self.long_range == LongRange::Require && cell.dimensionality() == 0 {
            return Err(crate::error::Pm6Error::InvalidInput(
                "LongRange::Require was asked for on a cell with no periodic direction. There is \
                 no lattice sum to correct, so there is no long-range monopole term to require. \
                 See docs/pbc.md."
                    .to_string(),
            ));
        }
        Ok(())
    }
}

/// The dynamical matrix at one wavevector, and what it took to get there.
#[derive(Clone, Debug)]
pub struct DfptResult {
    /// Mass-**un**weighted force constants `Φ(q)` in eV/Bohr², `3N × 3N`, Hermitian.
    pub force_constants: CxMat,
    /// Atomic masses (amu), in atom order.
    pub masses: Vec<f64>,
    /// Ground-state net atomic charges, in atom order.
    ///
    /// Carried because anything built on the response needs the zeroth order beside it — a
    /// Born charge is the atom's own charge plus the transfer its displacement induces — and
    /// re-running the SCF to recover them would be running it twice.
    pub charges: Vec<f64>,
    pub q_frac: [f64; 3],
    pub iterations: usize,
    pub converged: bool,
    pub residual: f64,
    /// Nonzeros in the largest bare perturbation, and the `N_t · nao²` a dense one would have
    /// held.
    ///
    /// Reported for the same reason `DcResult` returns its operation counters: that the
    /// contraction is `O(N³)` rather than `O(N⁴·N_t)` is a *claim about scaling*, and such a
    /// claim should be checkable from a result rather than believed. `bare_nonzeros` is set by
    /// the displaced atom's neighbourhood and so grows as `N`; `bare_dense_elements` grows as
    /// `N² · N_t` regardless.
    pub bare_nonzeros: usize,
    pub bare_dense_elements: usize,
    /// The k-set the response was built on, with weights.
    ///
    /// The **unfolded** mesh, not the time-reversal-reduced one the SCF uses: folding pairs `k`
    /// with `−k`, while a `q ≠ 0` response relates `k` to `k + q`, which is a different pairing.
    pub k_points: Vec<KPoint>,
    /// Band energies at `k` and at `k + q` (eV), one entry per k point, first spin channel.
    pub eigenvalues: Vec<(Vec<f64>, Vec<f64>)>,
    /// Occupations at `k` and at `k + q`, electrons per orbital, first spin channel.
    pub occupations: Vec<(Vec<f64>, Vec<f64>)>,
    /// First-order response density per degree of freedom, in real space, first spin channel.
    ///
    /// `None` unless [`DfptOptions::keep_response`] asked for it. These are the whole content of
    /// the perturbation theory — a caller wanting an electron–phonon matrix element or a
    /// first-order wavefunction has no other way to reach them — but they are also the largest
    /// array in the calculation, which is why retaining them is opt-in.
    pub response: Option<Vec<CxBlocks>>,
    /// The change of the cell's electronic dipole moment (e·Bohr) with each degree of freedom, in
    /// e per unit of it. Kept with `response`, at `q = 0` of a cell with a gap.
    pub response_dipoles: Option<Vec<[f64; 3]>>,
}

/// Phonon frequencies and the polarization vectors that go with them.
///
/// The eigenvectors used to be computed and thrown away — `hermitian_eigen` returns them and
/// every frequency routine discarded them — which left a caller who wanted to know *what moves*
/// in a mode with no way to ask. They are needed for infrared intensities, for mode assignment,
/// and for projecting a displacement onto a branch.
#[derive(Clone, Debug)]
pub struct PhononModes {
    /// cm⁻¹, ascending. Negative denotes an imaginary mode.
    pub frequencies_cm: Vec<f64>,
    /// Mass-weighted polarization vectors, one column per mode, as `(real, imaginary)`.
    ///
    /// Complex because `D(q)` is Hermitian rather than real symmetric away from Γ: a travelling
    /// wave carries a phase between atoms, and dropping the imaginary part would silently turn
    /// it into a standing one.
    pub vectors: (Matrix, Matrix),
}

impl DfptResult {
    /// The mass-weighted dynamical matrix `D(q)`, in eV/(Å²·amu).
    ///
    /// [`DfptResult::force_constants`] is deliberately **un**weighted, because the masses are a
    /// property of the isotopes rather than of the electronic structure and a caller may want
    /// to substitute them.
    pub fn dynamical_matrix(&self) -> (Matrix, Matrix) {
        let n = self.force_constants.n;
        let mut re = Matrix::zeros(n, n);
        let mut im = Matrix::zeros(n, n);
        let inv_sqrt_m: Vec<f64> = self.masses.iter().map(|m| 1.0 / m.sqrt()).collect();
        for i in 0..n {
            for j in 0..n {
                let w = inv_sqrt_m[i / 3] * inv_sqrt_m[j / 3];
                let (r, m) = self.force_constants.get(i, j);
                re[(i, j)] = r * w;
                im[(i, j)] = m * w;
            }
        }
        (re, im)
    }

    /// Frequencies **and** polarization vectors at this `q`.
    pub fn modes(&self) -> Result<PhononModes> {
        let (re, im) = self.dynamical_matrix();
        let (vals, vec_re, vec_im) = crate::linalg::hermitian_eigen(&re, &im)?;
        Ok(PhononModes {
            frequencies_cm: vals
                .into_iter()
                .map(crate::pbc::phonon::eigenvalue_to_cm)
                .collect(),
            vectors: (vec_re, vec_im),
        })
    }

    /// Phonon frequencies at this `q`, in cm⁻¹ (negative = imaginary).
    pub fn frequencies_cm(&self) -> Result<Vec<f64>> {
        Ok(self.modes()?.frequencies_cm)
    }
}

/// Everything a `D(q)` evaluation needs that does **not** depend on `q`.
///
/// A phonon dispersion asks for `D(q)` at many `q`. The k-point SCF, the image pair list, the
/// core and Fock real-space blocks and the classical correction Hessian are identical at every
/// one of them, and rebuilding them per point dominated a dispersion run — the correction
/// Hessian alone is the slowest path in the library. Preparing once and evaluating many times
/// is a pure refactor: same code, same order, fewer repetitions.
pub struct DfptContext<'a> {
    molecule: &'a Molecule,
    params: &'a Pm6Parameters,
    cell: &'a Cell,
    options: &'a crate::pbc::kscf::KpointOptions,
    scf: crate::pbc::kscf::KpointResult,
    basis: Basis,
    pairs: crate::pbc::hamiltonian::PeriodicPairs,
    translations: Vec<[i32; 3]>,
    /// The converged Fock, rebuilt as real-space blocks so it can be evaluated at any `k`.
    ///
    /// Two of them for an unrestricted cell — `F^α` and `F^β` differ by the exchange term — and
    /// the same matrix twice for a closed shell, so the two cases share one code path below.
    fock: crate::pbc::kscf::RealSpaceBlocks,
    fock_beta: crate::pbc::kscf::RealSpaceBlocks,
    /// The spin density blocks the exchange terms contract: `P^α` and `P^β` open shell, the
    /// *total* density twice (paired with a ½ exchange weight) closed shell.
    density_alpha: crate::pbc::kscf::RealSpaceBlocks,
    density_beta: crate::pbc::kscf::RealSpaceBlocks,
    /// ½ closed shell, 1 open shell — the weight that goes with `density_alpha`/`density_beta`.
    exchange_scale: f64,
    /// Electrons per occupied orbital: 2 closed shell, 1 per spin channel open shell.
    occupancy: f64,
    n_elec: f64,
    /// The classical D3/H4/X second derivatives, resolved by lattice image, or `None` for
    /// plain PM6.
    ///
    /// The *differentiation* is geometry-only and happens once here. What depends on `q` is
    /// only the phase each image earns, which [`PhasedCorrection::at_q`] applies.
    correction: Option<PhasedCorrection>,
}

/// The classical correction Hessian, kept in a form that can be evaluated at any `q`.
///
/// # Why a matrix was not enough
///
/// This used to be a single real `3N × 3N` matrix, added to `D(q)` unchanged at every `q`.
/// That matrix is `Σ_T Φ^corr(T)` — the `q = 0` lattice sum — and the contribution at a
/// wavevector is `Σ_T e^{iq·T} Φ^corr(T)`. The two agree at the zone centre and nowhere else,
/// so every `pm6-d3`, `pm6-d3h4` and `pm6-d3h4x` dispersion curve was wrong away from `q = 0`.
/// Measured on a water chain, the phase moves the dispersion Hessian alone by
/// `2.1e-2 eV/Bohr²` at `q = ½`.
///
/// The comment that justified caching it said the matrix is "geometry-only, so it is the same
/// at every `q`". That is true of `Φ^corr(T)` and false of its Fourier transform, which is the
/// whole of the defect.
struct PhasedCorrection {
    /// The few-body terms — H4, the H–H repulsion, the halogen term, hbsimple — each already
    /// differentiated over its own periodic images.
    terms: Vec<crate::corrections::term_hessian::LocalTermBlock>,
    /// The D3 dispersion, as pieces to be assembled per `q`. `None` for a variant without it.
    ///
    /// Dispersion is not few-body: its coordination-number coupling reaches every atom, so it
    /// cannot be localised to a handful of coordinates and is phased in closed form instead.
    dispersion: Option<crate::corrections::d3_hessian::HessianPieces>,
}

impl PhasedCorrection {
    /// `Σ_T e^{iq·T} Φ^corr(T)`, as `(real, imaginary)` in eV/Bohr².
    ///
    /// Every contribution is a second derivative with respect to two instances — an atom in a
    /// definite image — and lands in the home block of those two atoms carrying
    /// `e^{iq·(T_n − T_m)}`. That is the same four-case rule [`bare_perturbation`] documents
    /// for the electronic part, and it makes the result Hermitian by construction: the `(n, m)`
    /// entry of a symmetric block picks up the conjugate phase.
    fn at_q(&self, cell: &Cell, q_frac: [f64; 3], nat: usize) -> (Matrix, Matrix) {
        let ndof = 3 * nat;
        let mut re = Matrix::zeros(ndof, ndof);
        let mut im = Matrix::zeros(ndof, ndof);
        let phase_of = |shift: [f64; 3]| -> [f64; 2] {
            let angle = q_phase(q_frac, pair_translation(shift, cell));
            [angle.cos(), angle.sin()]
        };

        for term in &self.terms {
            let k = term.participants.len();
            let ph: Vec<[f64; 2]> = term
                .participants
                .iter()
                .map(|p| phase_of(p.shift))
                .collect();
            for m in 0..k {
                for n in 0..k {
                    let (a, b) = (term.participants[m].index, term.participants[n].index);
                    // e^{iq·(T_n − T_m)} = ph[n] · conj(ph[m]).
                    let p = [
                        ph[n][0] * ph[m][0] + ph[n][1] * ph[m][1],
                        ph[n][1] * ph[m][0] - ph[n][0] * ph[m][1],
                    ];
                    for al in 0..3 {
                        for be in 0..3 {
                            let v = term.block[(3 * m + al, 3 * n + be)];
                            re[(3 * a + al, 3 * b + be)] += v * p[0];
                            im[(3 * a + al, 3 * b + be)] += v * p[1];
                        }
                    }
                }
            }
        }

        if let Some(pieces) = &self.dispersion {
            let (dr, di) = crate::corrections::d3_hessian::dispersion_hessian_q_from_pieces(
                pieces, nat, phase_of,
            );
            for i in 0..ndof {
                for j in 0..ndof {
                    re[(i, j)] += dr[(i, j)];
                    im[(i, j)] += di[(i, j)];
                }
            }
        }
        (re, im)
    }
}

const NEEDS_A_GAP: &str = "the response to a uniform field needs a gap: this cell has bands that \
                           are partly filled, and a metal screens a static field completely";

/// The position operator of a crystal, in Bohr, per spin channel, `k` and axis: what a uniform
/// field multiplies.
///
/// `r` itself has no Bloch form, since it grows from cell to cell, but between a filled and an
/// empty band only a difference of positions is needed:
///
/// ```text
/// ⟨c|r|v⟩ = ⟨c|[F, r]|v⟩ / (ε_c − ε_v),   [F, r]_{µν}(k) = Σ_T e^{ik·T} F_µν(T) (R_ν + T − R_µ)
/// ```
///
/// and for a molecule that is the plain `R_A` on each atom's diagonal, exactly. Between two
/// filled or two empty bands it is left at zero, because no response at a fixed number of
/// electrons has such a part. The dipoles between the orbitals of one atom are periodic as they
/// stand and are added as they are.
///
/// Until 0.2.7 the `R_A` of the home cell were used in every cell instead, so that `ε∞` and `Z*`
/// depended on which image of an atom was given: 3.49 rather than 1.06 for a crystal of water
/// with one H named in the next cell.
struct PositionOperator {
    at: Vec<Vec<Vec<(Matrix, Matrix)>>>,
}

/// The band pairs `(k, k + q)` every channel needs, filled from that channel's own `µ`.
///
/// Lifted out of `at_q` so the **field** response can share it. The two perturbations differ
/// only in what is being differentiated; they agree on the reference state, and a second copy
/// of this would be a second chance to fill it differently.
struct BandSet<'a> {
    /// `(Fock, exchange density, µ)` per spin channel: one entry closed shell, two open.
    channels: Vec<(
        &'a crate::pbc::kscf::RealSpaceBlocks,
        &'a crate::pbc::kscf::RealSpaceBlocks,
        f64,
    )>,
    per_channel: Vec<Vec<BandPair>>,
    mus: Vec<f64>,
}

impl<'a> DfptContext<'a> {
    /// Diagonalise at every `k` and `k + q`, and fill from the SCF's own chemical potential.
    fn band_pairs(&self, q_frac: [f64; 3]) -> Result<BandSet<'_>> {
        use crate::linalg::hermitian_eigen;
        let (options, fock, scf) = (self.options, &self.fock, &self.scf);
        let kpoints = full_mesh(options.mesh.grid, options.mesh.gamma_centred);
        let occupancy = self.occupancy;

        let channels: Vec<(
            &crate::pbc::kscf::RealSpaceBlocks,
            &crate::pbc::kscf::RealSpaceBlocks,
            f64,
        )> = if scf.unrestricted {
            vec![
                (fock, &self.density_alpha, scf.fermi_ev),
                (
                    &self.fock_beta,
                    &self.density_beta,
                    // Under a fixed `M_s` each channel has its own electron count, so its own
                    // `µ`. Filling β from `µ_α` would occupy the wrong states.
                    scf.fermi_beta_ev.unwrap_or(scf.fermi_ev),
                ),
            ]
        } else {
            vec![(fock, &self.density_alpha, scf.fermi_ev)]
        };

        let mut raw_per_channel = Vec::with_capacity(channels.len());
        for (channel_fock, _, _) in &channels {
            let mut raw = Vec::with_capacity(kpoints.len());
            for k in &kpoints {
                let kq = KPoint {
                    frac: [
                        k.frac[0] + q_frac[0],
                        k.frac[1] + q_frac[1],
                        k.frac[2] + q_frac[2],
                    ],
                    weight: k.weight,
                };
                let (re, im) = channel_fock.bloch(k);
                let (eps_k, vr, vi) = hermitian_eigen(&re, &im)?;
                let (re, im) = channel_fock.bloch(&kq);
                let (eps_kq, wr, wi) = hermitian_eigen(&re, &im)?;
                raw.push((*k, eps_k, (vr, vi), eps_kq, (wr, wi)));
            }
            raw_per_channel.push(raw);
        }

        // The chemical potential is the **SCF's own**, not a fresh one fitted to the union of the
        // `k` and `k + q` band sets.
        //
        // Rebuilding it was harmless in a gapped system — `µ` is arbitrary anywhere in the gap, so
        // the occupations came out the same, which is why every existing test passes either way.
        // In a **metal** it is not: a `µ` different from the one the ground-state density was
        // built with gives occupations inconsistent with that density, and the response is then
        // the response of a state the SCF never produced. Using `scf.fermi_ev` also keeps the
        // property the old construction was protecting — occupations come from an energy and a
        // common `µ`, never from a per-`k` aufbau assumption that a band crossing would break.

        let mut bands_per_channel: Vec<Vec<BandPair>> = Vec::with_capacity(channels.len());
        for (raw, (_, _, mu)) in raw_per_channel.into_iter().zip(&channels) {
            let mut bands: Vec<BandPair> = Vec::with_capacity(raw.len());
            for (k, eps_k, c_k, eps_kq, c_kq) in raw.into_iter() {
                // `occupancy` electrons per filled orbital, matching the normalisation of the
                // density this channel's exchange term contracts: two for a closed-shell spatial
                // orbital, one per spin otherwise.
                let occ_k = eps_k
                    .iter()
                    .map(|e| occupancy * options.smearing.occupation(*e, *mu))
                    .collect();
                let occ_kq = eps_kq
                    .iter()
                    .map(|e| occupancy * options.smearing.occupation(*e, *mu))
                    .collect();
                bands.push(BandPair {
                    k,
                    eps_k,
                    c_k,
                    occ_k,
                    eps_kq,
                    c_kq,
                    occ_kq,
                });
            }
            bands_per_channel.push(bands);
        }

        let mus: Vec<f64> = channels.iter().map(|(_, _, m)| *m).collect();
        Ok(BandSet {
            channels,
            per_channel: bands_per_channel,
            mus,
        })
    }

    /// Run the SCF and build everything that is common to all `q`.
    pub fn prepare(
        molecule: &'a Molecule,
        params: &'a Pm6Parameters,
        cell: &'a Cell,
        options: &'a crate::pbc::kscf::KpointOptions,
    ) -> Result<Self> {
        use crate::pbc::kscf::{build_core_blocks, build_fock_blocks, run_pm6_kpoints};

        let scf = run_pm6_kpoints(molecule, params, cell, options)?;
        let basis = Basis::build(molecule, params)?;
        let pairs = crate::pbc::hamiltonian::PeriodicPairs::build(
            molecule,
            params,
            Some(cell),
            options.integral_cutoff,
        )?;
        let core = build_core_blocks(molecule, &basis, params, cell, &pairs)?;
        let translations = full_translations(&core);

        // Rebuild the converged Fock so it can be evaluated at any k, not just the mesh points.
        //
        // The spin channels: for a closed shell the exchange terms downstream contract the
        // *total* density at weight ½, so `half` (= P/2) is what the Fock build wants and the
        // total is what the response kernel wants. For an unrestricted cell the SCF's own `P^α`
        // and `P^β` serve both, at weight 1. Keeping the closed-shell case on the total density
        // rather than routing it through `P/2` twice is what makes this refactor exactly inert
        // there — the two are algebraically identical, but not bit-identical.
        let mut half = scf.density_blocks.clone();
        for v in half.h0.as_mut_slice() {
            *v *= 0.5;
        }
        for (_, m) in half.ht.iter_mut() {
            for v in m.as_mut_slice() {
                *v *= 0.5;
            }
        }
        let (density_alpha, density_beta, exchange_scale, occupancy) = if scf.unrestricted {
            let (Some(a), Some(b)) = (
                scf.density_blocks_alpha.clone(),
                scf.density_blocks_beta.clone(),
            ) else {
                return Err(crate::error::Pm6Error::InvalidInput(
                    "an unrestricted response needs the spin-resolved density blocks, and this \
                     solution has none (a divide-and-conquer result, for instance). Use the \
                     supercell route (`pbc::phonon::force_constants`) for that case."
                        .to_string(),
                ));
            };
            (a, b, 1.0, 1.0)
        } else {
            (
                scf.density_blocks.clone(),
                scf.density_blocks.clone(),
                0.5,
                2.0,
            )
        };
        // The pair list built above is the only thing the long-range potential reads. This
        // used to build a whole second core Hamiltonian to reach it.
        let phi = crate::pbc::fock::long_range_potential(
            molecule,
            &pairs,
            &scf.charges,
            cell,
            &options.electrostatics,
        );
        // `build_fock_blocks` already takes the total density for Coulomb and a *spin* density
        // for exchange, which is the unrestricted form; the closed-shell call is the same thing
        // with `P/2` in the spin slot. So both cases are one call each, not two code paths.
        let fock = build_fock_blocks(
            molecule,
            &basis,
            params,
            cell,
            &pairs,
            &core,
            &scf.density,
            if scf.unrestricted {
                &density_alpha.h0
            } else {
                &half.h0
            },
            if scf.unrestricted {
                &density_alpha
            } else {
                &half
            },
            phi.as_deref(),
        )?;
        let fock_beta = if scf.unrestricted {
            build_fock_blocks(
                molecule,
                &basis,
                params,
                cell,
                &pairs,
                &core,
                &scf.density,
                &density_beta.h0,
                &density_beta,
                phi.as_deref(),
            )?
        } else {
            fock.clone()
        };

        let mut z_total = 0.0;
        for atom in &molecule.atoms {
            z_total += params.element(atom.z)?.core_charge;
        }
        let n_elec = z_total - crate::scf::charge_and_multiplicity(molecule, &options.scf)?.0;

        // The differentiation is geometry-only and happens here, once per dispersion rather
        // than once per `q` — but only the differentiation. The phase each image earns depends
        // on `q` and is applied in `PhasedCorrection::at_q`.
        let mut corr_opts = options.scf.correction_options();
        corr_opts.cell = Some(*cell);
        let correction = (!corr_opts.is_empty()).then(|| {
            let (numbers, positions) = crate::corrections::geometry_f64_pub(molecule);
            let nb = crate::corrections::CorrectionNeighbors::for_options(&positions, &corr_opts);
            let terms = crate::corrections::term_hessian::localised_correction_terms(
                &numbers, &positions, corr_opts, &nb,
            );
            let dispersion = crate::corrections::dispersion_params(corr_opts.variant).map(|p| {
                crate::corrections::d3::d3_hessian_pieces(
                    &numbers,
                    &positions,
                    &p,
                    &nb.dispersion,
                    &nb.coordination,
                )
            });
            PhasedCorrection { terms, dispersion }
        });

        Ok(Self {
            molecule,
            params,
            cell,
            options,
            scf,
            basis,
            pairs,
            translations,
            fock,
            fock_beta,
            density_alpha,
            density_beta,
            exchange_scale,
            occupancy,
            n_elec,
            correction,
        })
    }

    /// Is `q` a vector of the k-mesh?
    ///
    /// The self-consistent response is only defined when it is. The response density carries
    /// wavevector `q`, and it is represented here by a Bloch sum over the **k-mesh**: the kernel
    /// reads `Δp(T) = Σ_k w_k e^{−ik·T} ΔP(k)` and re-applies `e^{iq·T}`. That round trip closes
    /// only if the mesh is mapped onto itself by `k → k + q`, i.e. if `q·N` is integral on every
    /// periodic axis.
    ///
    /// Off the mesh the fixed-point map is not the physical one and the iteration **diverges** —
    /// to `1e40`, not to a slightly wrong answer. It used to be reported as `converged: false`
    /// with the frequencies returned anyway.
    fn q_is_on_the_mesh(&self, q_frac: [f64; 3]) -> bool {
        let n = self.options.mesh.grid;
        (0..3).all(|i| {
            if !self.cell.pbc[i] || n[i] <= 1 {
                // A non-sampled axis has one k-point, so only `q ≡ 0` is representable there.
                return (q_frac[i] - q_frac[i].round()).abs() < 1.0e-9;
            }
            let x = q_frac[i] * n[i] as f64;
            (x - x.round()).abs() < 1.0e-6
        })
    }

    /// The density response to a uniform electric field along each Cartesian direction.
    ///
    /// Returns `∂P/∂F_α` for `α = x, y, z`, in the same real-space block form the phonon
    /// response uses, **summed over spin channels** so what comes back is the total density
    /// response a dipole wants.
    ///
    /// # Why this shares the phonon solver
    ///
    /// A field is just a different bare perturbation. Everything the self-consistency needs —
    /// the kernel, the band pairs, the coupled α/β iteration, each channel's own `µ` — is the
    /// same, and it is the part that was hard to get right. So this builds `∂F/∂F_α` and hands
    /// it to `solve_one`, which has been spin-resolved since 0.2.1 and is validated against an
    /// open-shell supercell. A separate restricted field solver is what
    /// [`crate::pbc::polarizability`] used to run on, and it could not answer an open-shell
    /// question at all.
    ///
    /// `∂F/∂F_α` is simpler than its displacement counterpart: a field does not touch the
    /// two-electron integrals, so there is no density-contracted piece, and the bare perturbation
    /// is the [`PositionOperator`].
    ///
    /// Returns the response densities, one per direction of the field, and the change of the
    /// dipole moment that goes with each (e·Bohr per V/Bohr).
    pub fn field_response(&self, dfpt: &DfptOptions) -> Result<(Vec<CxBlocks>, Vec<[f64; 3]>)> {
        let bands = self.band_pairs([0.0; 3])?;
        let nao = self.basis.nao;
        let position = self.position_operator(&bands)?;
        // A field moves charge between atoms just as a displacement does, so the response sees
        // the same Madelung feedback. The *bare* perturbation has no long-range part to add.
        let monopole = self.monopole([0.0; 3], dfpt);

        // The three directions do not couple, so they are solved in parallel, and `collect` puts
        // them back in `x, y, z` order.
        use rayon::prelude::*;
        let stop = crate::interrupt::Token::current();
        let solved: Result<Vec<(CxBlocks, [f64; 3])>> = (0..3usize)
            .into_par_iter()
            .map(|alpha| {
                stop.check()?;
                let bare_at_k = position
                    .at
                    .iter()
                    .map(|channel| channel.iter().map(|k| k[alpha].clone()).collect())
                    .collect();
                let (delta, _iters, ok, residual, dipole) = solve_one(
                    bare_at_k,
                    Some(&position),
                    &bands.per_channel,
                    self.molecule,
                    self.params,
                    &self.basis,
                    self.cell,
                    &self.pairs,
                    [0.0; 3],
                    &self.translations,
                    nao,
                    dfpt,
                    self.options.smearing,
                    &bands.mus,
                    self.exchange_scale,
                    self.occupancy,
                    monopole.as_ref(),
                )?;
                if !ok {
                    return Err(crate::error::Pm6Error::InvalidInput(format!(
                        "the field response along axis {alpha} did not converge; residual \
                         {residual:.3e} after {} iterations",
                        dfpt.max_iterations
                    )));
                }
                // Sum the spin channels: a closed-shell solve has one channel already carrying
                // the total density, an unrestricted one has two single-spin channels.
                let mut it = delta.into_iter();
                let mut acc = it.next().expect("at least one spin channel");
                for rest in it {
                    acc.add_assign(&rest);
                }
                Ok((acc, dipole))
            })
            .collect();
        Ok(solved?.into_iter().unzip())
    }

    /// The [`PositionOperator`] of the converged bands.
    fn position_operator(&self, bands: &BandSet<'_>) -> Result<PositionOperator> {
        let nao = self.basis.nao;
        let full = if bands.per_channel.len() == 1 {
            2.0
        } else {
            1.0
        };
        // A band that is partly filled and has a slope carries a current. A level of a molecule in a
        // box has none, and may be degenerate and shared.
        let conducts = |channel: &Vec<BandPair>| {
            let filled = |b: &BandPair| b.occ_k.iter().sum::<f64>();
            let range = |of: &dyn Fn(&BandPair) -> f64| {
                let (low, high) = channel
                    .iter()
                    .map(of)
                    .fold((f64::INFINITY, f64::NEG_INFINITY), |(l, h), x| {
                        (l.min(x), h.max(x))
                    });
                high - low
            };
            let partly = |n: usize| {
                channel
                    .iter()
                    .any(|b| b.occ_k[n].min(full - b.occ_k[n]) > 1.0e-4)
            };
            range(&filled) > 0.5 || (0..nao).any(|n| partly(n) && range(&|b| b.eps_k[n]) > 1.0e-3)
        };
        if bands.per_channel.iter().any(conducts) {
            return Err(crate::error::Pm6Error::InvalidInput(
                NEEDS_A_GAP.to_string(),
            ));
        }
        let mut place = vec![[0.0_f64; 3]; nao];
        for (a, atom) in self.molecule.atoms.iter().enumerate() {
            let first = self.basis.atom_offset[a];
            place[first..first + self.basis.atom_norb[a]].fill(atom.position.to_array());
        }
        // The dipoles between the orbitals of one atom: the field operator with every atom at the
        // origin.
        let mut central = self.molecule.clone();
        for atom in &mut central.atoms {
            atom.position = crate::math::Vec3::zero();
        }
        let mut within = Vec::with_capacity(3);
        for axis in 0..3 {
            let mut unit = [0.0; 3];
            unit[axis] = 1.0;
            let mut h = Matrix::zeros(nao, nao);
            crate::dipole::add_field_to_core(
                &mut h,
                &central,
                self.params,
                &self.basis,
                crate::math::Vec3::new(unit[0], unit[1], unit[2]),
            )?;
            within.push(h);
        }

        let mut at = Vec::with_capacity(bands.per_channel.len());
        for ((fock, _, _), pairs) in bands.channels.iter().zip(&bands.per_channel) {
            let mut channel = Vec::with_capacity(pairs.len());
            for band in pairs {
                let mut operators = Vec::with_capacity(3);
                for axis in 0..3 {
                    // `[F, r]` between an orbital of the home cell and one in the cell at `T`.
                    let mut re = Matrix::zeros(nao, nao);
                    let mut im = Matrix::zeros(nao, nao);
                    for i in 0..nao {
                        for j in 0..nao {
                            re[(i, j)] = fock.h0[(i, j)] * (place[j][axis] - place[i][axis]);
                        }
                    }
                    for (t, m) in &fock.ht {
                        let shift = self.cell.translation(*t).to_array()[axis];
                        let phase = band.k.phase(*t);
                        let (c, s) = (phase.cos(), phase.sin());
                        for i in 0..nao {
                            for j in 0..nao {
                                let apart = place[j][axis] - place[i][axis];
                                let there = m[(i, j)] * (apart + shift);
                                let back = m[(j, i)] * (apart - shift);
                                re[(i, j)] += c * (there + back);
                                im[(i, j)] += s * (there - back);
                            }
                        }
                    }
                    // Into the bands, over the energy differences, and out again.
                    let c = (&band.c_k.0, &band.c_k.1);
                    let adjoint = cmat_adjoint(c);
                    let adjoint = (&adjoint.0, &adjoint.1);
                    let inner = cmat_mul((&re, &im), c);
                    let mut b = cmat_mul(adjoint, (&inner.0, &inner.1));
                    for m in 0..nao {
                        for n in 0..nao {
                            let gap = band.eps_k[m] - band.eps_k[n];
                            let moved = (band.occ_k[m] - band.occ_k[n]).abs();
                            let over = if moved < 1.0e-8 {
                                0.0
                            } else if gap.abs() < 1.0e-3 {
                                return Err(crate::error::Pm6Error::InvalidInput(
                                    NEEDS_A_GAP.to_string(),
                                ));
                            } else {
                                1.0 / gap
                            };
                            b.0[(m, n)] *= over;
                            b.1[(m, n)] *= over;
                        }
                    }
                    let right = cmat_mul((&b.0, &b.1), adjoint);
                    let mut out = cmat_mul(c, (&right.0, &right.1));
                    for (x, y) in out.0.as_mut_slice().iter_mut().zip(within[axis].as_slice()) {
                        *x += y;
                    }
                    operators.push(out);
                }
                channel.push(operators);
            }
            at.push(channel);
        }
        Ok(PositionOperator { at })
    }
    /// The long-range monopole channel at one `q`, or `None` when there is nothing to sum over
    /// or the caller asked for it to be left out.
    ///
    /// Gated on [`LongRange::Off`] along with the classical term, so the difference between
    /// `Auto` and `Off` stays exactly "what the long-range physics contributes" — both halves of
    /// it, rather than the classical half with the response half always on.
    fn monopole(&self, q_frac: [f64; 3], dfpt: &DfptOptions) -> Option<MonopoleChannel> {
        if dfpt.long_range == LongRange::Off {
            return None;
        }
        monopole_channel(
            self.molecule,
            self.cell,
            &self.pairs,
            &self.scf.charges,
            q_frac,
            &self.options.electrostatics,
        )
    }

    /// The dynamical matrix at one wavevector, reusing the prepared setup.
    ///
    /// `q` must lie on the k-mesh; see `Self::q_is_on_the_mesh`. A `q` between mesh points is
    /// refused rather than iterated into an overflow.
    pub fn at_q(&self, q_frac: [f64; 3], dfpt: &DfptOptions) -> Result<DfptResult> {
        dfpt.check(self.cell, q_frac)?;
        if !self.q_is_on_the_mesh(q_frac) {
            let n = self.options.mesh.grid;
            return Err(crate::error::Pm6Error::InvalidInput(format!(
                "q = {q_frac:?} is not a vector of the {n:?} k-mesh, so the self-consistent \
                 response is not defined: the kernel represents the response density as a Bloch \
                 sum over that mesh, and the sum only closes when `k -> k + q` maps the mesh onto \
                 itself. Off it the iteration diverges rather than converging to a slightly wrong \
                 answer. Use a mesh that contains this q — every component of `q * kpts` must be \
                 an integer, so q = [0.25, 0, 0] needs kpts = [4, 1, 1] or a multiple — or use the \
                 supercell route (`pbc::phonon::force_constants`), which has no such restriction."
            )));
        }
        let (molecule, params, cell, options) =
            (self.molecule, self.params, self.cell, self.options);
        let (basis, pairs, translations, scf) =
            (&self.basis, &self.pairs, &self.translations, &self.scf);
        let nat = molecule.atoms.len();
        let ndof = 3 * nat;
        let nao = basis.nao;
        let n_elec = self.n_elec;
        // Bands at k and k + q over the full mesh, filled from one common Fermi level.
        //
        // The k set and the k + q set are the same zone sampled from two origins, so filling them
        // together at half weight each keeps the electron count right and produces one E_F both are
        // consistent with. Filling each independently by band index would assume aufbau per k, which
        // fails the moment a band crosses E_F between mesh points — and fails silently, because the
        // response still converges.
        // The mesh comes from `options`, not from a second argument: a `grid` that disagreed with
        // the mesh the SCF actually used would give a response built on one sampling and a density
        // built on another, which converges perfectly well and is wrong.
        let grid = options.mesh.grid;
        let kpoints = full_mesh(grid, options.mesh.gamma_centred);

        // One channel closed shell, two open shell. Everything below loops over this list, so the
        // unrestricted case is not a parallel implementation — it is the same code with a second
        // entry whose exchange term reads its own spin density and whose orbitals hold one
        // electron rather than two.
        let bands = self.band_pairs(q_frac)?;
        let channels = &bands.channels;
        let bands_per_channel = &bands.per_channel;
        let occupancy = self.occupancy;
        let exchange_scale = self.exchange_scale;
        let _ = n_elec;

        // The long-range monopole channel of the response, at this `q`. Built once and read by
        // both the bare perturbation and every kernel application below.
        let monopole = self.monopole(q_frac, dfpt);

        // One derivative-Fock set per channel: they share every term except exchange, which reads
        // that channel's own density.
        let mut bare_per_channel = Vec::with_capacity(channels.len());
        for (_, exchange_density, _) in channels {
            bare_per_channel.push(bare_perturbation(
                molecule,
                params,
                basis,
                cell,
                pairs,
                &scf.density_blocks,
                exchange_density,
                exchange_scale,
                q_frac,
                translations,
                monopole.as_ref(),
            )?);
        }
        let exchange_densities: Vec<&crate::pbc::kscf::RealSpaceBlocks> =
            channels.iter().map(|(_, d, _)| *d).collect();
        let mut total = skeleton_q(
            molecule,
            params,
            basis,
            cell,
            pairs,
            &scf.density_blocks,
            &exchange_densities,
            exchange_scale,
            q_frac,
            options.integral_cutoff,
        )?;

        let mus = &bands.mus;
        // A moved atom changes the dipole of the cell, at `q = 0` and for an insulator.
        let at_gamma = q_frac.iter().all(|f| (f - f.round()).abs() < 1.0e-12);
        let position = if dfpt.keep_response && at_gamma {
            self.position_operator(&bands).ok()
        } else {
            None
        };

        // One independent response solve per degree of freedom, in parallel.
        //
        // The perturbations do not couple: each solves its own `(1 − K)Δp = Δp_bare` against the
        // same read-only ground state, and each contributes one *column* of `D^resp`. So the
        // only thing that has to be arranged is that the columns are merged in a fixed order —
        // they are collected in `jp` order and added below, so the arithmetic is exactly the
        // serial arithmetic and the result is bit-identical run to run. Deterministic
        // parallelism, the way `dc::solve_subsystems` does it.
        //
        // The memory trade is real and bounded: each thread holds one response density while it
        // works, so resident response memory goes from `O(1)` to `O(threads · N_t · nao²)`.
        // That is still far below the `O(3N · N_t · nao²)` this method had before the response
        // was streamed, for anything past a handful of atoms.
        use rayon::prelude::*;
        let stop = crate::interrupt::Token::current();
        let solved_columns: Result<Vec<PerturbationOutcome>> = (0..ndof)
            .into_par_iter()
            .map(|jp| {
                stop.check()?;
                // Only the kernel term changes from one iteration to the next, so the Bloch sums
                // of the bare one are done once.
                let bare_at_k = bare_per_channel
                    .iter()
                    .zip(bands_per_channel)
                    .map(|(b, bands)| bands.iter().map(|band| b[jp].at_k(&band.k)).collect())
                    .collect();
                let (delta_real, iters, ok, res, dipole) = solve_one(
                    bare_at_k,
                    position.as_ref(),
                    bands_per_channel,
                    molecule,
                    params,
                    basis,
                    cell,
                    pairs,
                    q_frac,
                    translations,
                    nao,
                    dfpt,
                    options.smearing,
                    mus,
                    exchange_scale,
                    occupancy,
                    monopole.as_ref(),
                )?;
                // Contract against every bare perturbation now, so this perturbation's response
                // density is dropped here rather than held to the end.
                //
                // Summed over channels: the second-order energy is `Σ_σ Tr[Δh^σ† Δp^σ]`, which
                // for a closed shell collapses to the single term with the total response.
                let per_channel: Vec<Vec<[f64; 2]>> = bare_per_channel
                    .iter()
                    .zip(&delta_real)
                    .map(|(bare, delta)| response_column(bare, delta, jp))
                    .collect();
                // Retained only on request: this is the array the streaming exists to avoid
                // holding, so asking for it is what creates it.
                //
                // **Summed over spin channels.** A closed-shell solve has one channel and it
                // already carries the total density; an unrestricted one has two, each a
                // single spin. Keeping only the first would hand a caller `Δp^α` while
                // calling it the density response — right for RHF, and quietly half the
                // answer for UHF. Everything downstream of `keep_response` (Born charges,
                // and any dipole taken from the response) wants the total, so it is summed
                // here rather than in each consumer.
                let kept = dfpt.keep_response.then(|| {
                    let mut it = delta_real.into_iter();
                    let mut acc = it.next().expect("at least one spin channel");
                    for rest in it {
                        acc.add_assign(&rest);
                    }
                    acc
                });
                Ok((iters, ok, res, per_channel, kept.map(|k| (k, dipole))))
            })
            .collect();
        let solved_columns = solved_columns?;

        let mut iterations = 0;
        let mut converged = true;
        let mut residual = 0.0_f64;
        let mut kept_response: Vec<CxBlocks> = Vec::new();
        let mut kept_dipoles: Vec<[f64; 3]> = Vec::new();
        for (jp, (iters, ok, res, per_channel, kept)) in solved_columns.into_iter().enumerate() {
            iterations = iterations.max(iters);
            converged &= ok;
            residual = residual.max(res);
            for column in per_channel {
                for (j, acc) in column.into_iter().enumerate() {
                    total.add(j, jp, acc);
                }
            }
            if let Some((k, dipole)) = kept {
                kept_response.push(k);
                kept_dipoles.push(dipole);
            }
        }

        // The long-range monopole term, in every periodicity.
        //
        // In 3-D this is what produces LO–TO splitting in a polar crystal, and it is not a small
        // correction there. In 2-D and 1-D there is no such opening — the slab kernel vanishes
        // linearly in `|q|` and the wire's as `q² ln q` — but the term is still present away from
        // Γ and still has to be summed, which is why each dimension has its own kernel rather
        // than a shared one with the low-dimensional cases dropped.
        //
        // This used to be 3-D only, with a lower-dimensional cell refused at `q ≠ 0` whenever the
        // charges were large enough for the omission to matter.
        //
        // `LongRange::Off` skips it, which is not a shortcut but an instrument: the difference
        // between `Auto` and `Off` *is* the long-range contribution, and being able to take
        // that difference is how the term's size gets measured rather than asserted.
        //
        // **At the zone centre too.** This used to be skipped at `q = 0` on the argument that
        // what it adds there is the non-analytic term, which has no value at the point. That
        // argument was right about the non-analytic term and wrong about this sum: the
        // reciprocal half excludes `G + q = 0`, so what `long_range_q` returns at Γ is the
        // *analytic* part — the transverse frequencies every phonon code reports — and
        // dropping it dropped the Madelung force constants of every ionic cell along with it.
        // What actually made the term unusable at Γ was the near-neighbour double count
        // documented on `long_range_q`; with that subtracted, methane in a box gets a term of
        // the size its charges justify (nothing) and SrTiO₃ gets the one its charges justify
        // (a great deal), from the same expression.
        //
        // For the `q → 0` limit *along a stated direction* — the LO–TO opening, which is the
        // non-analytic term and does depend on `q̂` — the supercell route has
        // `ForceConstants::frequencies_at_gamma_along`, which builds it from Born effective
        // charges and `ε∞` rather than from bare point charges.
        if dfpt.long_range != LongRange::Off {
            // `None` means the kernel could not be formed for this cell — the Ewald splitting or
            // the reciprocal lattice was unavailable. That is a failure to compute the term, not
            // a statement that it is zero, and dropping it silently — as an `if let` with no
            // `else` once did — returns a dispersion missing the whole long-range physics while
            // looking entirely ordinary.
            let Some(lr) = long_range_q(
                molecule,
                cell,
                pairs,
                &scf.charges,
                q_frac,
                &options.electrostatics,
            ) else {
                return Err(crate::error::Pm6Error::InvalidInput(format!(
                    "the long-range monopole term of D(q) could not be formed for this {}-D cell \
                     (the Ewald splitting parameter or the reciprocal lattice was unavailable). \
                     Omitting it would drop the long-range electrostatics entirely, so this is an \
                     error rather than a silent approximation.",
                    cell.dimensionality()
                )));
            };
            for i in 0..ndof {
                for j in 0..ndof {
                    let (re, im) = lr.get(i, j);
                    total.add(i, j, [re, im]);
                }
            }
        }

        if !converged {
            return Err(crate::error::Pm6Error::CphfNotConverged {
                iterations,
                residual,
                tolerance: dfpt.tolerance,
            });
        }

        // A non-finite entry must not leave this function. `hermitised()` averages, so an
        // infinity reaching it becomes an infinity or a NaN in the spectrum, and a NaN
        // frequency is the one failure mode a caller cannot see coming.
        //
        // Where one can come from, at the formula level: every division in the assembly is
        // guarded except the occupation difference quotient
        //
        //     w_{mn} = (f_{n,k} − f_{m,k+q}) / (ε_{n,k} − ε_{m,k+q})
        //
        // which is evaluated whenever `|Δε| > DEGENERACY_EV` (1e-8 eV) and replaced by its
        // derivative limit below that. Just above the cut it is bounded only by
        // `Δf / 1e-8`, so a pair of levels 1.1e-8 eV apart with *sharp* occupations either
        // side of the Fermi level contributes `1e8` where a smeared one would contribute
        // `1/(4σ)`. With `Smearing::None` there is no `σ` to bound it, and the response of a
        // metal with no smearing genuinely does not exist — the physics, not the arithmetic,
        // is what runs out. So this reports the worst pair rather than the symptom.
        if let Some(bad) = non_finite_pair(&total) {
            let worst = worst_difference_quotient(&bands.per_channel);
            return Err(crate::error::Pm6Error::InvalidInput(format!(
                "the perturbation-theory response is not finite: entry ({}, {}) of D(q) came \
                 out {}. The occupation difference quotient (f_n − f_m)/(eps_n − eps_m) reached \
                 {:.3e} per eV, from a level pair {:.3e} eV apart with occupations differing by \
                 {:.3e}. With sharp occupations that quotient is unbounded, which is the \
                 response of a metal with no smearing failing to exist rather than a numerical \
                 accident. Set smearing='fermi-dirac' with a width wider than that separation, \
                 or displace the geometry so the levels are not degenerate at the Fermi level.",
                bad.0, bad.1, bad.2, worst.0, worst.1, worst.2
            )));
        }

        let mut force_constants = total.hermitised();

        // The classical corrections, Fourier-transformed to this `q`. The expensive part — the
        // differentiation of every term — was done once in `prepare`; what happens here is the
        // phase. Adding the `q = 0` matrix unchanged, as this did before, is right only at the
        // zone centre.
        if let Some(corr) = &self.correction {
            let (cre, cim) = corr.at_q(cell, q_frac, molecule.atoms.len());
            for i in 0..ndof {
                for j in 0..ndof {
                    force_constants.add(i, j, [cre[(i, j)], cim[(i, j)]]);
                }
            }
        }

        Ok(DfptResult {
            force_constants,
            masses: molecule
                .atoms
                .iter()
                .map(|a| crate::pbc::phonon::atomic_mass(params, a.z))
                .collect::<Result<Vec<f64>>>()?,
            charges: scf.charges.clone(),
            q_frac,
            iterations,
            converged,
            residual,
            bare_nonzeros: bare_per_channel
                .iter()
                .flat_map(|c| c.iter())
                .map(|b| b.nnz())
                .max()
                .unwrap_or(0),
            bare_dense_elements: bare_per_channel
                .first()
                .and_then(|c| c.first())
                .map(|b| b.dense_elements())
                .unwrap_or(0),
            k_points: kpoints.clone(),
            eigenvalues: bands_per_channel
                .first()
                .map(|bands| {
                    bands
                        .iter()
                        .map(|b| (b.eps_k.clone(), b.eps_kq.clone()))
                        .collect()
                })
                .unwrap_or_default(),
            occupations: bands_per_channel
                .first()
                .map(|bands| {
                    bands
                        .iter()
                        .map(|b| (b.occ_k.clone(), b.occ_kq.clone()))
                        .collect()
                })
                .unwrap_or_default(),
            response: dfpt.keep_response.then_some(kept_response),
            response_dipoles: position.is_some().then_some(kept_dipoles),
        })
    }
}

/// The dynamical matrix at `q_frac` by perturbation theory.
///
/// RHF and UHF alike. For more than one `q`, use [`DfptContext`] instead: this rebuilds the SCF and
/// every `q`-independent intermediate on each call.
pub fn dynamical_matrix_dfpt(
    molecule: &Molecule,
    params: &Pm6Parameters,
    cell: &Cell,
    options: &crate::pbc::kscf::KpointOptions,
    q_frac: [f64; 3],
    dfpt: &DfptOptions,
) -> Result<DfptResult> {
    DfptContext::prepare(molecule, params, cell, options)?.at_q(q_frac, dfpt)
}

/// [`dynamical_matrix_dfpt`] with the default response controls.
pub fn dynamical_matrix_dfpt_default(
    molecule: &Molecule,
    params: &Pm6Parameters,
    cell: &Cell,
    options: &crate::pbc::kscf::KpointOptions,
    q_frac: [f64; 3],
) -> Result<DfptResult> {
    dynamical_matrix_dfpt(
        molecule,
        params,
        cell,
        options,
        q_frac,
        &DfptOptions::default(),
    )
}

/// Harmonic frequencies at `q`, in cm⁻¹, ascending. Negative denotes an imaginary mode.
pub fn frequencies_dfpt(
    molecule: &Molecule,
    params: &Pm6Parameters,
    cell: &Cell,
    options: &crate::pbc::kscf::KpointOptions,
    q_frac: [f64; 3],
    dfpt: &DfptOptions,
) -> Result<Vec<f64>> {
    dynamical_matrix_dfpt(molecule, params, cell, options, q_frac, dfpt)?.frequencies_cm()
}

/// Frequencies **and** polarization vectors at `q`.
pub fn modes_dfpt(
    molecule: &Molecule,
    params: &Pm6Parameters,
    cell: &Cell,
    options: &crate::pbc::kscf::KpointOptions,
    q_frac: [f64; 3],
    dfpt: &DfptOptions,
) -> Result<PhononModes> {
    dynamical_matrix_dfpt(molecule, params, cell, options, q_frac, dfpt)?.modes()
}

/// `Φ(q) = Σ_T Φ(T) e^{iq·T}`, mass-**un**weighted, in eV/Bohr².
///
/// The quantity to compare against a supercell Hessian or to re-weight with different isotope
/// masses; [`DfptResult::dynamical_matrix`] is the mass-weighted partner.
pub fn force_constants_at_q(
    molecule: &Molecule,
    params: &Pm6Parameters,
    cell: &Cell,
    options: &crate::pbc::kscf::KpointOptions,
    q_frac: [f64; 3],
    dfpt: &DfptOptions,
) -> Result<CxMat> {
    Ok(dynamical_matrix_dfpt(molecule, params, cell, options, q_frac, dfpt)?.force_constants)
}

/// `Σ'_T e^{i q·T} ∇∇ v(d + T)` for the Ewald-screened Coulomb kernel, in eV/Bohr².
///
/// The second derivative of the phased lattice sum with respect to the displacement `d`, which is
/// exactly what the long-range monopole contributes to `D(q)`.
///
/// # Why this needs its own sum
///
/// Away from `q = 0` the reciprocal sum is *simpler*, not harder: `|G + q|` never vanishes, so
/// there is no divergent `G = 0` term, no neutralising background and no special case. The price
/// is that `|G + q| ≠ |−G + q|`, so the sum runs over the full set of reciprocal vectors and
/// cannot be folded onto cosines.
///
/// # Scope
///
/// Each periodicity gets its own kernel, because none is a limit of another: 3-D here, the Parry
/// bracket in [`phased_kernel_hessian_2d`], and a direct wire sum in [`phased_kernel_hessian_1d`].
fn phased_kernel_hessian(
    cell: &Cell,
    displacements: &[Vec3],
    q_frac: [f64; 3],
    params: &crate::pbc::EwaldParams,
) -> Option<Vec<[[[f64; 2]; 3]; 3]>> {
    match cell.dimensionality() {
        3 => phased_kernel_hessian_3d(cell, displacements, q_frac, params),
        2 => phased_kernel_hessian_2d(cell, displacements, q_frac, params),
        1 => phased_kernel_hessian_1d(cell, displacements, q_frac, params),
        _ => None,
    }
}

fn phased_kernel_hessian_3d(
    cell: &Cell,
    displacements: &[Vec3],
    q_frac: [f64; 3],
    params: &crate::pbc::EwaldParams,
) -> Option<Vec<[[[f64; 2]; 3]; 3]>> {
    use crate::constants::PM6_EV;
    use crate::pbc::ewald::erfc;
    const SQRT_PI: f64 = 1.772_453_850_905_516;

    if cell.dimensionality() != 3 {
        return None;
    }
    let resolved = params.resolved(cell);
    let alpha = resolved.alpha?;
    let b = cell.reciprocal()?;
    let volume = cell.volume();
    let mut out = vec![[[[0.0_f64; 2]; 3]; 3]; displacements.len()];

    // Cartesian q, from the periodic reciprocal directions.
    let q_cart = b.col[0] * q_frac[0] + b.col[1] * q_frac[1] + b.col[2] * q_frac[2];
    // At a reciprocal lattice vector the phase is 1 exactly; taking cos(2πn) instead leaves an
    // imaginary residue of order 1e-16 per image, and the reduction to the unphased sum then
    // holds only to within that.
    let at_gamma = q_frac.iter().all(|f| (f - f.round()).abs() < 1.0e-12);

    // --- real space: Σ_T e^{iq·T} ∇∇[erfc(αr)/r] ---------------------------------------
    let images = cell.image_shifts_of(displacements, resolved.real_cutoff);
    let two_alpha_over_sqrt_pi = 2.0 * alpha / SQRT_PI;
    for (i, d) in displacements.iter().enumerate() {
        for t in &images {
            let shift = cell.translation(*t);
            let v = *d + shift;
            let r = v.norm();
            if r < 1.0e-12 || r > resolved.real_cutoff {
                continue;
            }
            let e = if at_gamma {
                [1.0, 0.0]
            } else {
                let phase = q_cart.dot(shift);
                [phase.cos(), phase.sin()]
            };
            let f = erfc(alpha * r) / r;
            let gauss = two_alpha_over_sqrt_pi * (-(alpha * r).powi(2)).exp();
            let df = -(f + gauss) / r;
            let d2f = -2.0 * df / r + 2.0 * alpha * alpha * gauss;
            for (a, row) in out[i].iter_mut().enumerate() {
                for (bb, slot) in row.iter_mut().enumerate() {
                    let radial = v.get(a) * v.get(bb) / (r * r);
                    let delta = if a == bb { 1.0 } else { 0.0 };
                    let val = d2f * radial + df * (delta - radial) / r;
                    slot[0] += e[0] * val;
                    slot[1] += e[1] * val;
                }
            }
        }
    }

    // --- reciprocal space, shifted by q ------------------------------------------------
    let g_max = resolved.recip_cutoff;
    let bounds: [i32; 3] = [0, 1, 2].map(|i| miller_bound(cell, i, g_max + q_cart.norm()));
    let pref0 = 2.0 * std::f64::consts::TAU / volume;
    let inv_4a2 = 1.0 / (4.0 * alpha * alpha);
    for h in -bounds[0]..=bounds[0] {
        for k in -bounds[1]..=bounds[1] {
            for l in -bounds[2]..=bounds[2] {
                let g = b.col[0] * h as f64 + b.col[1] * k as f64 + b.col[2] * l as f64 + q_cart;
                let g2 = g.norm2();
                if g2 < 1.0e-20 || g2 > g_max * g_max {
                    continue;
                }
                let pref = pref0 * (-g2 * inv_4a2).exp() / g2;
                for (i, d) in displacements.iter().enumerate() {
                    let phase = g.dot(*d);
                    // e^{−i K·d}; ∂²/∂d∂d brings down (−iK)(−iK) = −KK.
                    let e = [phase.cos(), -phase.sin()];
                    for (a, row) in out[i].iter_mut().enumerate() {
                        for (bb, slot) in row.iter_mut().enumerate() {
                            let val = -pref * g.get(a) * g.get(bb);
                            slot[0] += e[0] * val;
                            slot[1] += e[1] * val;
                        }
                    }
                }
            }
        }
    }

    for slot in &mut out {
        for row in slot.iter_mut() {
            for cell_ in row.iter_mut() {
                cell_[0] *= PM6_EV;
                cell_[1] *= PM6_EV;
            }
        }
    }
    Some(out)
}

/// The real-space half of a phased kernel: `Σ'_T e^{iq·T} ∇∇[erfc(αr)/r]`.
///
/// Identical in every dimension — only the image set and the reciprocal half differ — so it is
/// written once rather than three times with three chances to get a sign wrong.
fn phased_real_space(
    cell: &Cell,
    displacements: &[Vec3],
    q_cart: Vec3,
    at_gamma: bool,
    alpha: f64,
    cutoff: f64,
    out: &mut [[[[f64; 2]; 3]; 3]],
) {
    use crate::pbc::ewald::erfc;
    const SQRT_PI: f64 = 1.772_453_850_905_516;
    let images = cell.image_shifts_of(displacements, cutoff);
    let two_alpha_over_sqrt_pi = 2.0 * alpha / SQRT_PI;
    for (i, d) in displacements.iter().enumerate() {
        for t in &images {
            let shift = cell.translation(*t);
            let v = *d + shift;
            let r = v.norm();
            if r < 1.0e-12 || r > cutoff {
                continue;
            }
            let e = if at_gamma {
                [1.0, 0.0]
            } else {
                let phase = q_cart.dot(shift);
                [phase.cos(), phase.sin()]
            };
            let f = erfc(alpha * r) / r;
            let gauss = two_alpha_over_sqrt_pi * (-(alpha * r).powi(2)).exp();
            let df = -(f + gauss) / r;
            let d2f = -2.0 * df / r + 2.0 * alpha * alpha * gauss;
            for (a, row) in out[i].iter_mut().enumerate() {
                for (bb, slot) in row.iter_mut().enumerate() {
                    let radial = v.get(a) * v.get(bb) / (r * r);
                    let delta = if a == bb { 1.0 } else { 0.0 };
                    let val = d2f * radial + df * (delta - radial) / r;
                    slot[0] += e[0] * val;
                    slot[1] += e[1] * val;
                }
            }
        }
    }
}

/// The phased kernel for a **2-D slab**, from Parry's formulation.
///
/// Periodic in two directions, open in the third — exact for a slab, with no vacuum thickness to
/// converge and no interaction between replicas along the normal. The reciprocal half of the
/// unphased sum that [`crate::pbc::ewald`] already implements is
///
/// ```text
/// v_recip(s, z) = (π/A) Σ_{G≠0} cos(G·s)/|G| · f_G(z)
/// f_k(z) = e^{ k z} erfc(αz + k/2α) + e^{−k z} erfc(−αz + k/2α)
/// ```
///
/// and the phased version replaces `G` by `K = G + q` throughout, drops the `cos` for `e^{−iK·s}`,
/// and runs over the **full** reciprocal set — exactly the substitution the 3-D case makes, and
/// for the same reason: away from `q = 0` there is no vanishing `|K|` and so no excluded term.
///
/// Differentiating twice with respect to the displacement splits by component, because `s` and `z`
/// enter separately:
///
/// ```text
/// ∂²/∂s_a ∂s_b → −K_a K_b f(z)      ∂²/∂s_a ∂z → −i K_a f′(z)      ∂²/∂z² → f″(z)
/// f′(z) = k[A − B]                  f″(z) = k² f(z) − (4αk/√π) W
/// A = e^{kz} erfc(αz + k/2α)        B = e^{−kz} erfc(−αz + k/2α)   W = e^{−α²z² − k²/4α²}
/// ```
///
/// The `f′` and `f″` forms are worth writing out: the Gaussian pieces of `A′` and `B′` cancel in
/// `f′` and reinforce in `f″`, so neither is the naive derivative of a product.
///
/// # Zone centre
///
/// At `q = 0` the `K = 0` member is excluded and replaced by the `G = 0` term the slab geometry
/// demands, `v₀(z) = −(2π/A)[z erf(αz) + e^{−α²z²}/(α√π)]`, which depends on `z` alone.
///
/// Approaching `Γ` the `K = q` member contributes `−(π/A)|q| q̂_a q̂_b f(z)` in the plane: it
/// **vanishes linearly in `|q|`** rather than tending to a finite direction-dependent limit. A
/// slab has no LO–TO opening, and asserting one — by analogy with the 3-D `−(4π/V) q̂_a q̂_b`
/// term — would certify a wrong implementation as correct.
fn phased_kernel_hessian_2d(
    cell: &Cell,
    displacements: &[Vec3],
    q_frac: [f64; 3],
    params: &crate::pbc::EwaldParams,
) -> Option<Vec<[[[f64; 2]; 3]; 3]>> {
    use crate::constants::PM6_EV;
    use crate::pbc::ewald::{erf, exp_times_erfc_pub};
    const SQRT_PI: f64 = 1.772_453_850_905_516;
    let pi = std::f64::consts::PI;

    if cell.dimensionality() != 2 {
        return None;
    }
    let resolved = params.resolved(cell);
    let alpha = resolved.alpha?;
    let b = cell.reciprocal()?;

    // The two periodic directions and the open one.
    let periodic: Vec<usize> = (0..3).filter(|i| cell.pbc[*i]).collect();
    let free = (0..3).find(|i| !cell.pbc[*i])?;
    let (ia, ib) = (periodic[0], periodic[1]);
    let normal = {
        let n = cell.vector(ia).cross(cell.vector(ib));
        let len = n.norm();
        if len < 1.0e-12 {
            return None;
        }
        n * (1.0 / len)
    };
    let _ = free;
    let area = cell.vector(ia).cross(cell.vector(ib)).norm();

    let mut out = vec![[[[0.0_f64; 2]; 3]; 3]; displacements.len()];

    let q_cart = b.col[0] * q_frac[0] + b.col[1] * q_frac[1] + b.col[2] * q_frac[2];
    let at_gamma = q_frac.iter().all(|f| (f - f.round()).abs() < 1.0e-12);

    phased_real_space(
        cell,
        displacements,
        q_cart,
        at_gamma,
        alpha,
        resolved.real_cutoff,
        &mut out,
    );

    // In-plane reciprocal vectors, and the in-plane part of q.
    let g1 = b.col[ia] - normal * b.col[ia].dot(normal);
    let g2 = b.col[ib] - normal * b.col[ib].dot(normal);
    let q_plane = q_cart - normal * q_cart.dot(normal);
    let g_max = resolved.recip_cutoff;
    let bounds = [ia, ib].map(|i| miller_bound(cell, i, g_max + q_plane.norm()));

    for h in -bounds[0]..=bounds[0] {
        for k in -bounds[1]..=bounds[1] {
            let kv = g1 * h as f64 + g2 * k as f64 + q_plane;
            let kn = kv.norm();
            // `K = 0` happens only at Γ, where the `G = 0` term below replaces it.
            if kn < 1.0e-12 || kn > g_max + q_plane.norm() {
                continue;
            }
            let pref = pi / area / kn;
            let w_k = (-kn * kn / (4.0 * alpha * alpha)).exp();
            for (i, d) in displacements.iter().enumerate() {
                let z = d.dot(normal);
                let s = *d - normal * z;
                // `e^{−iK·s}`, the same convention the 3-D reciprocal half uses.
                let phase = kv.dot(s);
                let e = [phase.cos(), -phase.sin()];

                let up = alpha * z + kn / (2.0 * alpha);
                let um = -alpha * z + kn / (2.0 * alpha);
                let a_term = exp_times_erfc_pub(kn * z, up);
                let b_term = exp_times_erfc_pub(-kn * z, um);
                let f = a_term + b_term;
                let df = kn * (a_term - b_term);
                let w = (-alpha * alpha * z * z).exp() * w_k;
                let d2f = kn * kn * f - 4.0 * alpha * kn / SQRT_PI * w;

                for (a, row) in out[i].iter_mut().enumerate() {
                    for (bb, slot) in row.iter_mut().enumerate() {
                        // Split each Cartesian index into its in-plane and normal parts; the
                        // second derivative is bilinear, so the four combinations just add.
                        let (na, nb) = (normal.get(a), normal.get(bb));
                        let (ka, kb) = (kv.get(a), kv.get(bb));
                        // in-plane × in-plane: −K_a K_b f, with the in-plane projection of the
                        // Cartesian index folded into K_a already (K is in the plane).
                        let ss = -ka * kb * f;
                        // normal × normal.
                        let zz = na * nb * d2f;
                        // The two cross terms carry a factor of `−i`, from differentiating
                        // `e^{−iK·s}` once, so they land on the imaginary part of the phase
                        // instead of the real one.
                        let cross = (ka * nb + kb * na) * df;

                        let real = pref * (ss + zz);
                        let imag = -pref * cross;
                        // `(real + i·imag) · e`, with `e = e^{−iK·s}`.
                        slot[0] += real * e[0] - imag * e[1];
                        slot[1] += real * e[1] + imag * e[0];
                    }
                }
            }
        }
    }

    // The `G = 0` term, present only at Γ. It depends on `z` alone, so only the normal–normal
    // component survives differentiation.
    if at_gamma {
        for (i, d) in displacements.iter().enumerate() {
            let z = d.dot(normal);
            // v₀(z) = −(2π/A)[z erf(αz) + e^{−α²z²}/(α√π)], v₀″(z) = −(2π/A)(2α/√π) e^{−α²z²}.
            let _ = erf(alpha * z);
            let d2 = -(2.0 * pi / area) * (2.0 * alpha / SQRT_PI) * (-alpha * alpha * z * z).exp();
            for (a, row) in out[i].iter_mut().enumerate() {
                for (bb, slot) in row.iter_mut().enumerate() {
                    slot[0] += normal.get(a) * normal.get(bb) * d2;
                }
            }
        }
    }

    for slot in &mut out {
        for row in slot.iter_mut() {
            for cell_ in row.iter_mut() {
                cell_[0] *= PM6_EV;
                cell_[1] *= PM6_EV;
            }
        }
    }
    Some(out)
}

/// The phased kernel for a **1-D wire**, summed directly.
///
/// No Ewald splitting, for the same reason [`crate::pbc::ewald`] sums a wire directly rather than
/// splitting it: the 1-D reciprocal form is an incomplete-Bessel expression that is easy to get
/// subtly wrong, and there is nothing to gain here because **the sum converges absolutely
/// anyway**. `∇∇(1/r)` falls off as `1/r³`, and `Σ_n 1/n³` converges — unlike the energy's
/// `Σ_n 1/n`, which is what forces the wire's special treatment in the first place. So the
/// screened split would be machinery bolted onto a series that does not need it.
///
/// ```text
/// Φ(d, q) = Σ'_T e^{iq·T} (3 r_a r_b − r² δ_ab)/r⁵,   r = d + T
/// ```
///
/// # Zone centre
///
/// A wire has **no** LO–TO opening and no linear term either. The 1-D Coulomb kernel's small-`q`
/// behaviour is `q² ln(1/q)`, so both the splitting and its slope vanish at `Γ` — weaker even
/// than the slab's linear-in-`|q|` term. That falls out of the direct sum rather than needing to
/// be put in, which is a further reason to prefer it: there is no closed form here to get wrong.
fn phased_kernel_hessian_1d(
    cell: &Cell,
    displacements: &[Vec3],
    q_frac: [f64; 3],
    params: &crate::pbc::EwaldParams,
) -> Option<Vec<[[[f64; 2]; 3]; 3]>> {
    use crate::constants::PM6_EV;

    if cell.dimensionality() != 1 {
        return None;
    }
    let b = cell.reciprocal()?;
    let q_cart = b.col[0] * q_frac[0] + b.col[1] * q_frac[1] + b.col[2] * q_frac[2];
    let at_gamma = q_frac.iter().all(|f| (f - f.round()).abs() < 1.0e-12);

    // The wire cutoff, not the real-space one: the latter bounds a *screened* sum and is far too
    // short for a bare series, which is exactly the distinction `EwaldParams` documents.
    let resolved = params.resolved(cell);
    const DEFAULT_WIRE_CUTOFF: f64 = 2000.0;
    let cutoff = if params.wire_cutoff > 0.0 {
        params.wire_cutoff
    } else {
        DEFAULT_WIRE_CUTOFF.max(resolved.real_cutoff)
    };

    let mut out = vec![[[[0.0_f64; 2]; 3]; 3]; displacements.len()];
    let images = cell.image_shifts_of(displacements, cutoff);
    for (i, d) in displacements.iter().enumerate() {
        for t in &images {
            let shift = cell.translation(*t);
            let v = *d + shift;
            let r = v.norm();
            if r < 1.0e-12 || r > cutoff {
                continue;
            }
            let e = if at_gamma {
                [1.0, 0.0]
            } else {
                let phase = q_cart.dot(shift);
                [phase.cos(), phase.sin()]
            };
            let r2 = r * r;
            let inv_r5 = 1.0 / (r2 * r2 * r);
            for (a, row) in out[i].iter_mut().enumerate() {
                for (bb, slot) in row.iter_mut().enumerate() {
                    let delta = if a == bb { r2 } else { 0.0 };
                    let val = (3.0 * v.get(a) * v.get(bb) - delta) * inv_r5;
                    slot[0] += e[0] * val;
                    slot[1] += e[1] * val;
                }
            }
        }
    }

    for slot in &mut out {
        for row in slot.iter_mut() {
            for cell_ in row.iter_mut() {
                cell_[0] *= PM6_EV;
                cell_[1] *= PM6_EV;
            }
        }
    }
    Some(out)
}

/// `Σ'_T e^{iq·T} v(d + T)` and its gradient with respect to `d`, for the Ewald-screened Coulomb
/// kernel, in atomic units — the same lattice sum [`phased_kernel_hessian`] takes two derivatives
/// of, taken zero and one times instead.
///
/// The zeroth derivative is what a change in atomic charge does to its neighbours' potential, and
/// the first is what moving an atom does to it: between them they are the whole long-range channel
/// of the *response*, which is a different quantity from the long-range channel of the classical
/// force constants and was missing entirely until 0.2.6.
///
/// Returned as `(v, ∇v)` per displacement, each `[re, im]`.
type PhasedPotential = (Vec<[f64; 2]>, Vec<[[f64; 2]; 3]>);

fn phased_kernel_potential(
    cell: &Cell,
    displacements: &[Vec3],
    q_frac: [f64; 3],
    params: &crate::pbc::EwaldParams,
) -> Option<PhasedPotential> {
    match cell.dimensionality() {
        3 => phased_kernel_potential_3d(cell, displacements, q_frac, params),
        2 => phased_kernel_potential_2d(cell, displacements, q_frac, params),
        1 => phased_kernel_potential_1d(cell, displacements, q_frac, params),
        _ => None,
    }
}

/// The real-space half of the phased potential and its gradient: `Σ'_T e^{iq·T} erfc(αr)/r`.
///
/// Shared by the 3-D and 2-D kernels for the same reason [`phased_real_space`] is: only the
/// reciprocal half knows about the dimensionality.
#[allow(clippy::too_many_arguments)]
fn phased_real_space_potential(
    cell: &Cell,
    displacements: &[Vec3],
    q_cart: Vec3,
    at_gamma: bool,
    alpha: f64,
    cutoff: f64,
    v: &mut [[f64; 2]],
    g: &mut [[[f64; 2]; 3]],
) {
    use crate::pbc::ewald::erfc;
    const SQRT_PI: f64 = 1.772_453_850_905_516;
    let images = cell.image_shifts_of(displacements, cutoff);
    let two_alpha_over_sqrt_pi = 2.0 * alpha / SQRT_PI;
    for (i, d) in displacements.iter().enumerate() {
        for t in &images {
            let shift = cell.translation(*t);
            let w = *d + shift;
            let r = w.norm();
            if r < 1.0e-12 || r > cutoff {
                continue;
            }
            let e = if at_gamma {
                [1.0, 0.0]
            } else {
                let phase = q_cart.dot(shift);
                [phase.cos(), phase.sin()]
            };
            let f = erfc(alpha * r) / r;
            let gauss = two_alpha_over_sqrt_pi * (-(alpha * r).powi(2)).exp();
            // d/dr [erfc(αr)/r].
            let df = -(f + gauss) / r;
            v[i][0] += e[0] * f;
            v[i][1] += e[1] * f;
            for (a, slot) in g[i].iter_mut().enumerate() {
                let val = df * w.get(a) / r;
                slot[0] += e[0] * val;
                slot[1] += e[1] * val;
            }
        }
    }
}

/// The Gaussian self-interaction the reciprocal sum introduces at zero displacement.
///
/// The `T = 0` member is excluded from the real-space half but *is* present in the reciprocal
/// one, so an atom's own smeared charge contributes `2α/√π` to the potential at its own site and
/// has to come back off. Only the `a = b` displacement is affected, and only the potential — the
/// term is a constant, so it does not reach the gradient.
fn subtract_ewald_self(displacements: &[Vec3], alpha: f64, v: &mut [[f64; 2]]) {
    const SQRT_PI: f64 = 1.772_453_850_905_516;
    for (i, d) in displacements.iter().enumerate() {
        if d.norm() < 1.0e-12 {
            v[i][0] -= 2.0 * alpha / SQRT_PI;
        }
    }
}

fn phased_kernel_potential_3d(
    cell: &Cell,
    displacements: &[Vec3],
    q_frac: [f64; 3],
    params: &crate::pbc::EwaldParams,
) -> Option<PhasedPotential> {
    if cell.dimensionality() != 3 {
        return None;
    }
    let resolved = params.resolved(cell);
    let alpha = resolved.alpha?;
    let b = cell.reciprocal()?;
    let volume = cell.volume();
    let n = displacements.len();
    let mut v = vec![[0.0_f64; 2]; n];
    let mut g = vec![[[0.0_f64; 2]; 3]; n];

    let q_cart = b.col[0] * q_frac[0] + b.col[1] * q_frac[1] + b.col[2] * q_frac[2];
    let at_gamma = q_frac.iter().all(|f| (f - f.round()).abs() < 1.0e-12);
    phased_real_space_potential(
        cell,
        displacements,
        q_cart,
        at_gamma,
        alpha,
        resolved.real_cutoff,
        &mut v,
        &mut g,
    );

    // `K = G + q`, phase `e^{−iK·d}` — the same substitution and the same convention the phased
    // Hessian's reciprocal half uses, so the two sums are consistent by construction. `K = 0` is
    // excluded, which at `q = 0` is the uniform neutralising background and away from it cannot
    // occur.
    let g_max = resolved.recip_cutoff;
    let bounds: [i32; 3] = [0, 1, 2].map(|i| miller_bound(cell, i, g_max + q_cart.norm()));
    let pref0 = 2.0 * std::f64::consts::TAU / volume;
    let inv_4a2 = 1.0 / (4.0 * alpha * alpha);
    for h in -bounds[0]..=bounds[0] {
        for k in -bounds[1]..=bounds[1] {
            for l in -bounds[2]..=bounds[2] {
                let kv = b.col[0] * h as f64 + b.col[1] * k as f64 + b.col[2] * l as f64 + q_cart;
                let k2 = kv.norm2();
                if k2 < 1.0e-20 || k2 > g_max * g_max {
                    continue;
                }
                let pref = pref0 * (-k2 * inv_4a2).exp() / k2;
                for (i, d) in displacements.iter().enumerate() {
                    let phase = kv.dot(*d);
                    let e = [phase.cos(), -phase.sin()];
                    v[i][0] += pref * e[0];
                    v[i][1] += pref * e[1];
                    for (a, slot) in g[i].iter_mut().enumerate() {
                        // `∇_d e^{−iK·d} = −iK e^{−iK·d}`.
                        let c = cmul([0.0, -pref * kv.get(a)], e);
                        slot[0] += c[0];
                        slot[1] += c[1];
                    }
                }
            }
        }
    }

    subtract_ewald_self(displacements, alpha, &mut v);
    Some((v, g))
}

/// The phased potential for a **2-D slab**, from the same Parry bracket
/// [`phased_kernel_hessian_2d`] differentiates twice.
///
/// `v_recip(s, z) = (π/A) Σ_K e^{−iK·s} f_K(z)/|K|`, `f_k(z) = A + B` with
/// `A = e^{kz}erfc(αz + k/2α)` and `B = e^{−kz}erfc(−αz + k/2α)`; the gradient splits into
/// `−iK_a f` in the plane and `f′ = k(A − B)` along the normal. At `Γ` the excluded `K = 0`
/// member is replaced by `v₀(z) = −(2π/A)[z erf(αz) + e^{−α²z²}/(α√π)]`, whose derivative is
/// `−(2π/A) erf(αz)` — the Gaussian halves of the product rule cancel exactly.
fn phased_kernel_potential_2d(
    cell: &Cell,
    displacements: &[Vec3],
    q_frac: [f64; 3],
    params: &crate::pbc::EwaldParams,
) -> Option<PhasedPotential> {
    use crate::pbc::ewald::{erf, exp_times_erfc_pub};
    const SQRT_PI: f64 = 1.772_453_850_905_516;
    let pi = std::f64::consts::PI;

    if cell.dimensionality() != 2 {
        return None;
    }
    let resolved = params.resolved(cell);
    let alpha = resolved.alpha?;
    let b = cell.reciprocal()?;
    let periodic: Vec<usize> = (0..3).filter(|i| cell.pbc[*i]).collect();
    let (ia, ib) = (periodic[0], periodic[1]);
    let normal = {
        let nv = cell.vector(ia).cross(cell.vector(ib));
        let len = nv.norm();
        if len < 1.0e-12 {
            return None;
        }
        nv * (1.0 / len)
    };
    let area = cell.vector(ia).cross(cell.vector(ib)).norm();

    let n = displacements.len();
    let mut v = vec![[0.0_f64; 2]; n];
    let mut g = vec![[[0.0_f64; 2]; 3]; n];

    let q_cart = b.col[0] * q_frac[0] + b.col[1] * q_frac[1] + b.col[2] * q_frac[2];
    let at_gamma = q_frac.iter().all(|f| (f - f.round()).abs() < 1.0e-12);
    phased_real_space_potential(
        cell,
        displacements,
        q_cart,
        at_gamma,
        alpha,
        resolved.real_cutoff,
        &mut v,
        &mut g,
    );

    let g1 = b.col[ia] - normal * b.col[ia].dot(normal);
    let g2 = b.col[ib] - normal * b.col[ib].dot(normal);
    let q_plane = q_cart - normal * q_cart.dot(normal);
    let g_max = resolved.recip_cutoff;
    let bounds = [ia, ib].map(|i| miller_bound(cell, i, g_max + q_plane.norm()));

    for h in -bounds[0]..=bounds[0] {
        for k in -bounds[1]..=bounds[1] {
            let kv = g1 * h as f64 + g2 * k as f64 + q_plane;
            let kn = kv.norm();
            if kn < 1.0e-12 || kn > g_max + q_plane.norm() {
                continue;
            }
            let pref = pi / area / kn;
            for (i, d) in displacements.iter().enumerate() {
                let z = d.dot(normal);
                let s = *d - normal * z;
                let phase = kv.dot(s);
                let e = [phase.cos(), -phase.sin()];
                let up = alpha * z + kn / (2.0 * alpha);
                let um = -alpha * z + kn / (2.0 * alpha);
                let a_term = exp_times_erfc_pub(kn * z, up);
                let b_term = exp_times_erfc_pub(-kn * z, um);
                let f = a_term + b_term;
                let df = kn * (a_term - b_term);
                let c = cmul([pref * f, 0.0], e);
                v[i][0] += c[0];
                v[i][1] += c[1];
                for (a, slot) in g[i].iter_mut().enumerate() {
                    // In-plane `−iK_a f`, normal `n_a f′`.
                    let piece = [pref * normal.get(a) * df, -pref * kv.get(a) * f];
                    let c = cmul(piece, e);
                    slot[0] += c[0];
                    slot[1] += c[1];
                }
            }
        }
    }

    if at_gamma {
        for (i, d) in displacements.iter().enumerate() {
            let z = d.dot(normal);
            let v0 = -(2.0 * pi / area)
                * (z * erf(alpha * z) + (-alpha * alpha * z * z).exp() / (alpha * SQRT_PI));
            let dv0 = -(2.0 * pi / area) * erf(alpha * z);
            v[i][0] += v0;
            for (a, slot) in g[i].iter_mut().enumerate() {
                slot[0] += normal.get(a) * dv0;
            }
        }
    }

    subtract_ewald_self(displacements, alpha, &mut v);
    Some((v, g))
}

/// The phased potential for a **1-D wire**, summed directly.
///
/// No Ewald splitting, for the reason [`phased_kernel_hessian_1d`] gives. The gradient converges
/// absolutely (`1/r²`); the potential does not (`1/r`), so the pair-independent reference sum
/// `Σ_{T≠0} e^{iq·T}/|T|` is subtracted from every entry, which leaves a sum that converges.
/// At `q = 0` that shift cancels in the only contraction this kernel ever enters,
/// `Σ_b M_ab Δq_b` against a response that conserves the charge. At `q ≠ 0` charge flows between
/// the cells and the shift counts, so it is added again in closed form,
/// `(2/L) Σ_{n≥1} cos(2πqn)/n = −(2/L) ln|2 sin(πq)|`.
fn phased_kernel_potential_1d(
    cell: &Cell,
    displacements: &[Vec3],
    q_frac: [f64; 3],
    params: &crate::pbc::EwaldParams,
) -> Option<PhasedPotential> {
    if cell.dimensionality() != 1 {
        return None;
    }
    let b = cell.reciprocal()?;
    let q_cart = b.col[0] * q_frac[0] + b.col[1] * q_frac[1] + b.col[2] * q_frac[2];
    let at_gamma = q_frac.iter().all(|f| (f - f.round()).abs() < 1.0e-12);
    let resolved = params.resolved(cell);
    const DEFAULT_WIRE_CUTOFF: f64 = 2000.0;
    let cutoff = if params.wire_cutoff > 0.0 {
        params.wire_cutoff
    } else {
        DEFAULT_WIRE_CUTOFF.max(resolved.real_cutoff)
    };

    let n = displacements.len();
    let mut v = vec![[0.0_f64; 2]; n];
    let mut g = vec![[[0.0_f64; 2]; 3]; n];
    let images = cell.image_shifts_of(displacements, cutoff);

    let mut reference = [0.0_f64; 2];
    for t in &images {
        let shift = cell.translation(*t);
        let r = shift.norm();
        if r < 1.0e-12 || r > cutoff {
            continue;
        }
        let e = if at_gamma {
            [1.0, 0.0]
        } else {
            let phase = q_cart.dot(shift);
            [phase.cos(), phase.sin()]
        };
        reference[0] += e[0] / r;
        reference[1] += e[1] / r;
    }

    let closed = if at_gamma {
        0.0
    } else {
        let axis = (0..3).find(|&k| cell.pbc[k])?;
        let sine = (std::f64::consts::PI * q_frac[axis]).sin();
        -2.0 / cell.vector(axis).norm() * (2.0 * sine).abs().ln()
    };

    for (i, d) in displacements.iter().enumerate() {
        for t in &images {
            let shift = cell.translation(*t);
            let w = *d + shift;
            let r = w.norm();
            // By image, as the reference is: cutting the pairs instead would keep one more image
            // of some than of others, and the two sums would no longer cancel.
            if r < 1.0e-12 || shift.norm() > cutoff {
                continue;
            }
            let e = if at_gamma {
                [1.0, 0.0]
            } else {
                let phase = q_cart.dot(shift);
                [phase.cos(), phase.sin()]
            };
            v[i][0] += e[0] / r;
            v[i][1] += e[1] / r;
            let inv_r3 = 1.0 / (r * r * r);
            for (a, slot) in g[i].iter_mut().enumerate() {
                let val = -w.get(a) * inv_r3;
                slot[0] += e[0] * val;
                slot[1] += e[1] * val;
            }
        }
        v[i][0] += closed - reference[0];
        v[i][1] -= reference[1];
        if at_gamma {
            // The images beyond, as the energy has them. Away from Γ the phases cancel them.
            let (value, slope) = crate::pbc::ewald::beyond_the_images(cell, *d, cutoff)?;
            v[i][0] += value;
            for (a, slot) in g[i].iter_mut().enumerate() {
                slot[0] += slope.get(a);
            }
        }
    }
    Some((v, g))
}

/// The long-range monopole channel of the **response**, at one `q`.
///
/// Two quantities, both missing from the perturbation theory before 0.2.6 and both present in the
/// analytic k-point Hessian this module is pinned against:
///
/// * `m[a][b] = M_ab(q)` — what a change in atom `b`'s charge does to the potential atom `a` sits
///   in. The Fock carries `−φ_a` on `a`'s diagonal, so this is the long-range part of the
///   response kernel.
/// * `dphi[3c + i][a]` — what displacing atom `c` along `i`, in every cell with phase `e^{iq·R}`,
///   does to `φ_a` at frozen charges. This is the long-range part of the *bare* perturbation.
///
/// Both carry the same subtraction the rest of the periodic electrostatics make: the bare `1/R`
/// of every pair inside the integral cutoff is removed, because those pairs are already described
/// by the NDDO two-centre integrals.
///
/// Measured on a 3 Å H–F chain, leaving this channel out moved the zone-centre response by
/// `3.8e-2 eV/Bohr²`; putting the analytic path's own copy of it back on both sides brings the two
/// to `2.2e-8`.
pub struct MonopoleChannel {
    nat: usize,
    /// `M_ab(q)`, eV per electron, at `a * nat + b`.
    m: Vec<[f64; 2]>,
    /// `∂φ_a/∂u_{c,i}`, eV/Bohr, at `(3c + i) * nat + a`.
    dphi: Vec<[f64; 2]>,
}

impl MonopoleChannel {
    #[inline]
    fn coupling(&self, a: usize, b: usize) -> [f64; 2] {
        self.m[a * self.nat + b]
    }

    #[inline]
    fn potential_derivative(&self, dof: usize, a: usize) -> [f64; 2] {
        self.dphi[dof * self.nat + a]
    }
}

fn monopole_channel(
    molecule: &Molecule,
    cell: &Cell,
    pairs: &crate::pbc::hamiltonian::PeriodicPairs,
    charges: &[f64],
    q_frac: [f64; 3],
    settings: &crate::repulsion::PeriodicElectrostatics,
) -> Option<MonopoleChannel> {
    use crate::constants::PM6_EV;
    let nat = molecule.atoms.len();
    let mut displacements = Vec::with_capacity(nat * nat);
    for a in 0..nat {
        for b in 0..nat {
            displacements.push(molecule.atoms[b].position - molecule.atoms[a].position);
        }
    }

    let (mut vq, mut gq) = phased_kernel_potential(cell, &displacements, q_frac, &settings.ewald)?;
    let at_gamma = q_frac.iter().all(|f| (f - f.round()).abs() < 1.0e-12);
    // The on-site term of `∂φ_a/∂R_a` sums over every partner with **no** phase: displacing atom
    // `a` in the home cell moves it relative to all of them at once. That is the `q = 0` gradient,
    // which at the zone centre is the one already in hand.
    let g0 = if at_gamma {
        gq.clone()
    } else {
        phased_kernel_potential(cell, &displacements, [0.0; 3], &settings.ewald)?.1
    };
    let mut g0 = g0;

    // Remove the pairs the short-range integrals already carry, from both the potential and its
    // gradient, in both orderings — one pair record stands for both, exactly as it does in
    // `long_range_potential` and in `long_range_q`.
    for pair in &pairs.pairs {
        let (a, b, r) = (pair.a, pair.b, pair.r);
        if r <= 0.0 {
            continue;
        }
        let t = pair_translation(pair.shift, cell);
        let angle = q_phase(q_frac, t);
        let (c, s) = (angle.cos(), angle.sin());
        let w = molecule.atoms[b].position - molecule.atoms[a].position
            + Vec3::new(pair.shift[0], pair.shift[1], pair.shift[2]);
        let inv_r = 1.0 / r;
        let inv_r3 = inv_r / (r * r);
        let (ab, ba) = (a * nat + b, b * nat + a);
        vq[ab][0] -= c * inv_r;
        vq[ab][1] -= s * inv_r;
        vq[ba][0] -= c * inv_r;
        vq[ba][1] += s * inv_r;
        for i in 0..3 {
            // `∇_d(1/r) = −d/r³`, and the reverse ordering sees `−d`.
            let val = -w.get(i) * inv_r3;
            gq[ab][i][0] -= c * val;
            gq[ab][i][1] -= s * val;
            gq[ba][i][0] += c * val;
            gq[ba][i][1] -= s * val;
            g0[ab][i][0] -= val;
            g0[ba][i][0] += val;
        }
    }

    let m: Vec<[f64; 2]> = vq.iter().map(|v| [PM6_EV * v[0], PM6_EV * v[1]]).collect();

    // `Δφ_a = Σ_c u_c · [ q_c ∇M_ac(q) − δ_ac Σ_b q_b ∇M_ab(0) ]`.
    let mut dphi = vec![[0.0_f64; 2]; 3 * nat * nat];
    for c in 0..nat {
        for i in 0..3 {
            for a in 0..nat {
                let mut acc = [
                    charges[c] * gq[a * nat + c][i][0],
                    charges[c] * gq[a * nat + c][i][1],
                ];
                if c == a {
                    for b in 0..nat {
                        acc[0] -= charges[b] * g0[a * nat + b][i][0];
                        acc[1] -= charges[b] * g0[a * nat + b][i][1];
                    }
                }
                dphi[(3 * c + i) * nat + a] = [PM6_EV * acc[0], PM6_EV * acc[1]];
            }
        }
    }

    Some(MonopoleChannel { nat, m, dphi })
}

/// The long-range monopole contribution to `D(q)`.
///
/// `E_LR = ½ Σ_{a,b,T} q_a q_b v(R_ab + T)` over net atomic charges, so
/// `∂²E/∂R_a(0)∂R_b(T) = q_a q_b ∇∇v`, and the `q`-resolved sum is the phased kernel. The
/// on-site block takes minus the sum over partners, which is the acoustic sum rule for this term.
///
/// # The pairs the short-range integrals already carry
///
/// `E_LR` is **not** the whole monopole energy. The SCF's long-range potential is
/// [`crate::pbc::fock::long_range_potential`], which is the Ewald sum *minus the bare `1/R` of
/// every pair inside the integral cutoff* — those pairs are already described, and far better
/// than by a point charge, by the NDDO two-centre integrals and the core–core repulsion that
/// [`skeleton_q`] differentiates. The same subtraction therefore has to be made here, or this
/// term double counts every near neighbour.
///
/// It used to not be made. Measured on a 3 Å H–F chain against the analytic k-point Hessian,
/// the double count was **1.06 eV/Bohr²** on a matrix whose largest element is 16.6 — which is
/// why this term had to be switched off at the zone centre to get a usable answer there, and
/// why it was still wrong at every `q` where it was left on. With the subtraction the term is
/// correct at every `q` including `q = 0`, so nothing has to be switched off: the reciprocal
/// sum excludes `G + q = 0`, which is exactly the statement that what is returned at Γ is the
/// analytic (transverse) part and not the direction-dependent non-analytic one.
/// The first non-finite entry of a complex matrix, as `(row, col, value)`.
fn non_finite_pair(m: &CxMat) -> Option<(usize, usize, f64)> {
    for i in 0..m.n {
        for j in 0..m.n {
            let (re, im) = m.get(i, j);
            if !re.is_finite() {
                return Some((i, j, re));
            }
            if !im.is_finite() {
                return Some((i, j, im));
            }
        }
    }
    None
}

/// The largest occupation difference quotient in a band set, and the pair that produced it.
///
/// Returned as `(quotient, |Δε|, |Δf|)`. This is the quantity that is unbounded without
/// smearing, so when the response comes back non-finite it is the first thing to look at.
fn worst_difference_quotient(bands: &[Vec<BandPair>]) -> (f64, f64, f64) {
    let mut worst = (0.0_f64, 0.0_f64, 0.0_f64);
    for channel in bands {
        for band in channel {
            for (n, (&e_n, &f_n)) in band.eps_k.iter().zip(&band.occ_k).enumerate() {
                let _ = n;
                for (&e_m, &f_m) in band.eps_kq.iter().zip(&band.occ_kq) {
                    let de = (e_n - e_m).abs();
                    let df = (f_n - f_m).abs();
                    if de <= DEGENERACY_EV || df == 0.0 {
                        continue;
                    }
                    let w = df / de;
                    if w > worst.0 {
                        worst = (w, de, df);
                    }
                }
            }
        }
    }
    worst
}

fn long_range_q(
    molecule: &Molecule,
    cell: &Cell,
    pairs: &crate::pbc::hamiltonian::PeriodicPairs,
    charges: &[f64],
    q_frac: [f64; 3],
    settings: &crate::repulsion::PeriodicElectrostatics,
) -> Option<CxMat> {
    let nat = molecule.atoms.len();
    let mut out = CxMat::zeros(3 * nat);
    let mut displacements = Vec::with_capacity(nat * nat);
    for a in 0..nat {
        for b in 0..nat {
            displacements.push(molecule.atoms[b].position - molecule.atoms[a].position);
        }
    }
    let phased = phased_kernel_hessian(cell, &displacements, q_frac, &settings.ewald)?;
    // The same kernel at q = 0 supplies the on-site block: Φ_aa = −Σ_b Φ_ab(q = 0).
    let unphased = phased_kernel_hessian(cell, &displacements, [0.0, 0.0, 0.0], &settings.ewald)?;

    for a in 0..nat {
        for b in 0..nat {
            let qq = charges[a] * charges[b];
            if qq == 0.0 {
                continue;
            }
            let idx = a * nat + b;
            for i in 0..3 {
                for j in 0..3 {
                    // `d = R_b + T − R_a`, so `∂/∂R_a = −∇_d` and `∂/∂R_b = +∇_d`: the mixed
                    // second derivative carries one factor of `−1` and the on-site one carries
                    // two. Both signs were the other way round until 0.2.6.
                    let ph = phased[idx][i][j];
                    out.add(3 * a + i, 3 * b + j, [-qq * ph[0], -qq * ph[1]]);
                    let un = unphased[idx][i][j];
                    out.add(3 * a + i, 3 * a + j, [qq * un[0], 0.0]);
                }
            }
        }
    }

    // Undo the pairs the short-range integrals already carry, in exactly the shape the sums
    // above build: the `(a, b)` block at `+q`, the `(b, a)` block at `−q` — one pair record
    // stands for both orderings, the way `long_range_potential` credits both `phi[a]` and
    // `phi[b]` from one record — and each ordering's on-site block unphased, so the acoustic
    // sum rule survives the subtraction.
    for pair in &pairs.pairs {
        let (a, b, r) = (pair.a, pair.b, pair.r);
        if r <= 0.0 {
            continue;
        }
        let qq = charges[a] * charges[b];
        if qq == 0.0 {
            continue;
        }
        let t = pair_translation(pair.shift, cell);
        let angle = q_phase(q_frac, t);
        let (c, s) = (angle.cos(), angle.sin());
        let v = molecule.atoms[b].position - molecule.atoms[a].position
            + Vec3::new(pair.shift[0], pair.shift[1], pair.shift[2]);
        let inv_r3 = 1.0 / (r * r * r);
        let inv_r5 = inv_r3 / (r * r);
        for i in 0..3 {
            for j in 0..3 {
                let delta = if i == j { inv_r3 } else { 0.0 };
                // `∇∇(1/r)`, scaled to eV/Bohr² like every other term here.
                let h =
                    qq * crate::constants::PM6_EV * (3.0 * v.get(i) * v.get(j) * inv_r5 - delta);
                // Opposite sign to the Ewald terms above, because this removes what they added.
                out.add(3 * a + i, 3 * b + j, [h * c, h * s]);
                out.add(3 * b + i, 3 * a + j, [h * c, -h * s]);
                out.add(3 * a + i, 3 * a + j, [-h, 0.0]);
                out.add(3 * b + i, 3 * b + j, [-h, 0.0]);
            }
        }
    }
    Some(out)
}

/// What one degree of freedom's response solve returns: the response density **in real
/// space**, one per spin channel, the iteration count, whether it converged, and the residual.
///
/// Real space rather than per-`k` because that is what the second-order contraction wants
/// (see `at_q`), and because it is `O(N_t · nao²)` instead of `O(N_k · nao²)` per degree of
/// freedom — which is what lets the caller drop it after one contraction instead of holding
/// all `3N` of them.
type SolveOutcome = (Vec<CxBlocks>, usize, bool, f64, [f64; 3]);

/// What one perturbation contributes: its iteration count, whether it converged, its residual,
/// and — per spin channel — the column of `D^resp` it produces.
///
/// The column rather than the response density: the response is contracted and dropped inside
/// the parallel task, so what crosses back is `O(ndof)` numbers instead of `O(N_t · nao²)`.
type PerturbationOutcome = (
    usize,
    bool,
    f64,
    Vec<Vec<[f64; 2]>>,
    Option<(CxBlocks, [f64; 3])>,
);

/// Add one perturbation's column of the second-order response term, `D^resp[:, jp]`.
///
/// `D^resp_{j jp} = Σ_T Tr[Δh_j(T)† Δp_jp(T)]`, which equals the `Σ_k w_k Tr[Δh_j(k)† ΔP_jp(k)]`
/// this used to evaluate — see the module note on the back-transform. Doing it in real space
/// removes the `N_k` factor and every Bloch transform from this stage, and lets `Δp_jp` be
/// dropped immediately rather than retained for all `3N` perturbations.
///
/// Both `bare` and `delta` are built over the same translation list and in the same order, so
/// slot `idx` means the same lattice vector on both sides; that is the one thing this relies on.
fn response_column(bare: &[SparseBare], delta: &CxBlocks, jp: usize) -> Vec<[f64; 2]> {
    // The slot indices in a `SparseBare` are positions in *its* translation list, and the
    // response's blocks are indexed the same way. Both are built from the same list, so this
    // holds by construction — asserted rather than `debug_assert`ed because the release build
    // is the one that ships and the one CI tests, and a silent mismatch here would contract
    // the wrong blocks together and still return a plausible Hermitian matrix.
    assert_eq!(
        delta.translations(),
        bare[jp].translations(),
        "the response and the bare perturbation are on different translation sets"
    );
    bare.iter()
        .map(|column| {
            let mut acc = [0.0, 0.0];
            for (slot, entries) in &column.groups {
                let (pr, pi) = (&delta.re[*slot], &delta.im[*slot]);
                for &(row, col, h) in entries {
                    let (i, k) = (row as usize, col as usize);
                    let (x, y) = (pr[(i, k)], pi[(i, k)]);
                    // Tr[h† p] = Σ conj(h) · p, over the nonzeros of `h` only: every element
                    // the dense loop visited outside them contributed exactly zero.
                    acc[0] += h[0] * x + h[1] * y;
                    acc[1] += h[0] * y - h[1] * x;
                }
            }
            acc
        })
        .collect()
}

/// Below this energy separation the occupation difference quotient is replaced by its
/// derivative limit. Well above the SCF's own convergence noise, well below any real band
/// separation, and — unlike the old hard `continue` — the two branches join smoothly.
const DEGENERACY_EV: f64 = 1.0e-8;

/// How many previous iterates the response mixer keeps.
///
/// The same depth the divide-and-conquer and molecular SCFs use. The Gram matrix of the residuals
/// goes singular as they become linearly dependent near convergence, which is the normal end
/// state rather than a failure; [`PulayMixer`](crate::dc::mixer::PulayMixer) handles that by
/// dropping the oldest vectors until the fit is well conditioned.
const DIIS_HISTORY: usize = 8;

/// Solve the self-consistent response for one degree of freedom, over every spin channel.
///
/// The channels are solved **together**, not one after the other, because they are coupled: the
/// Coulomb part of the kernel sees `Δp^α + Δp^β` while exchange sees only its own spin. Converging
/// α against a frozen β and then β against the new α is a different — and wrong — fixed point.
/// The same structure `ucphf_ov` uses molecularly.
///
/// A closed shell passes one channel and the whole thing reduces to the restricted equation.
#[allow(clippy::too_many_arguments)]
fn solve_one(
    bare_at_k: Vec<Vec<(Matrix, Matrix)>>,
    position: Option<&PositionOperator>,
    bands_per_channel: &[Vec<BandPair>],
    molecule: &Molecule,
    params: &Pm6Parameters,
    basis: &Basis,
    cell: &Cell,
    pairs: &crate::pbc::hamiltonian::PeriodicPairs,
    q_frac: [f64; 3],
    translations: &[[i32; 3]],
    nao: usize,
    dfpt: &DfptOptions,
    smearing: crate::pbc::kscf::Smearing,
    mus: &[f64],
    exchange_scale: f64,
    occupancy: f64,
    monopole: Option<&MonopoleChannel>,
) -> Result<SolveOutcome> {
    let nch = bands_per_channel.len();
    let weight = 1.0 / bands_per_channel[0].len() as f64;
    let mut delta_p: Vec<CxBlocks> = (0..nch)
        .map(|_| CxBlocks::zeros(translations.to_vec(), nao))
        .collect();
    // The response density at the first `k`, kept **only** for the trace below.
    //
    // This used to be a `Vec` of one `(Matrix, Matrix)` per `k`, written by cloning `ΔP(k)`
    // on every iteration for every `k` and every channel — `2 · n_k · nao²` doubles held
    // and rewritten per iteration — of which exactly one entry was ever read, and only when
    // `PM6_DFPT_TRACE` is set. The clone is now conditional on both.
    let trace = std::env::var_os("PM6_DFPT_TRACE").is_some();
    let mut traced_k0: Option<(Matrix, Matrix)> = None;
    // Pulay extrapolation on the fixed-point residual `G(x) − x`.
    //
    // Worth doing here specifically because the response equation is **linear**:
    // `(1 − K)Δp = Δp_bare`. Pulay mixing on a linear fixed-point map is a Krylov method, so it
    // converges in a number of steps set by the spectrum of `K` rather than by `‖K‖ⁿ`. Plain
    // damped mixing needed 135 iterations on the 3-D H₂ cell and silently ran out at the default
    // cap of 80. The fixed point is identical either way — it is defined by the residual falling
    // below `tolerance`, not by the path the iterates took to reach it.
    //
    // Note this is *Pulay on the density residual*, not ADIIS: ADIIS models a nonlinear SCF
    // energy over the convex hull of previous densities, and a linear response equation has no
    // such functional and no wrong stationary point to be steered away from.
    let mut mixer = crate::dc::mixer::PulayMixer::new(DIIS_HISTORY, dfpt.mixing);

    for iteration in 0..dfpt.max_iterations {
        crate::interrupt::check()?;
        // The self-consistent perturbing potential: bare plus the kernel applied to the current
        // response. On the first pass the response is zero, so this is the uncoupled answer.
        //
        // Coulomb reads the total response — the sum over channels — so it is formed once and
        // every channel's kernel is built against it. That sum is the whole coupling between the
        // spins.
        let kernels: Vec<Option<CxBlocks>> = if iteration == 0 {
            (0..nch).map(|_| None).collect()
        } else {
            let mut total_response = delta_p[0].clone();
            for other in &delta_p[1..] {
                total_response.add_assign(other);
            }
            let mut out = Vec::with_capacity(nch);
            for channel in &delta_p {
                out.push(Some(fock_response_q(
                    molecule,
                    params,
                    basis,
                    cell,
                    pairs,
                    q_frac,
                    &total_response,
                    channel,
                    exchange_scale,
                    monopole,
                )?));
            }
            out
        };

        let mut next_all: Vec<CxBlocks> = Vec::with_capacity(nch);
        let mut dipole = [0.0_f64; 3];
        for (ch, bands) in bands_per_channel.iter().enumerate() {
            let (kernel, mu) = (&kernels[ch], mus[ch]);
            let mut next = CxBlocks::zeros(translations.to_vec(), nao);

            // Project the perturbing potential into the band basis at every `k` first, because the
            // chemical-potential shift below is a sum over all of them.
            let mut projected_all: Vec<(Matrix, Matrix)> = Vec::with_capacity(bands.len());
            for (slot, band) in bands.iter().enumerate() {
                let (mut vr, mut vi) = bare_at_k[ch][slot].clone();
                if let Some(k) = kernel {
                    let (er, ei) = k.at_k(&band.k);
                    for (x, y) in vr.as_mut_slice().iter_mut().zip(er.as_slice()) {
                        *x += y;
                    }
                    for (x, y) in vi.as_mut_slice().iter_mut().zip(ei.as_slice()) {
                        *x += y;
                    }
                }
                // Into the band basis of the coupled pair: rows at k + q, columns at k.
                let inner = cmat_mul((&vr, &vi), (&band.c_k.0, &band.c_k.1));
                let adj = cmat_adjoint((&band.c_kq.0, &band.c_kq.1));
                projected_all.push(cmat_mul((&adj.0, &adj.1), (&inner.0, &inner.1)));
            }

            // The first-order shift in this channel's chemical potential.
            //
            // At `q = 0` the perturbation has a uniform (`G = 0`) component, so the *diagonal*
            // occupation response enters: `Δf_n = f′(ε_n)(⟨n|ΔV|n⟩ − Δµ)`. The `Δµ` is not optional —
            // it is what enforces charge conservation, `Σ_n Δf_n = 0`, which fixes
            //
            // ```text
            // Δµ = Σ_n f′_n ⟨n|ΔV|n⟩ / Σ_n f′_n
            // ```
            //
            // per spin channel under a fixed `M_s`. Leaving it out lets the perturbation change the
            // electron count, which is invisible in a gapped system — there `f′ ≈ 0` everywhere and
            // both numerator and denominator vanish — and shifts the soft modes of anything with
            // weight at the Fermi level. A partly filled SOMO is exactly that case.
            //
            // At `q ≠ 0` the perturbation carries no `q = 0` Fourier component, so `Δµ = 0`.
            let at_gamma = q_frac.iter().all(|f| (f - f.round()).abs() < 1.0e-12);
            let delta_mu = if at_gamma {
                let (mut num, mut den) = (0.0, 0.0);
                for (band, projected) in bands.iter().zip(&projected_all) {
                    for n in 0..nao {
                        let fp = occupancy * smearing.occupation_derivative(band.eps_k[n], mu);
                        num += weight * fp * projected.0[(n, n)];
                        den += weight * fp;
                    }
                }
                // `den` is `Σ f′`, which is zero for a gapped system. There is then no Fermi-level
                // charge to redistribute and no shift to compute, rather than a small denominator to
                // divide by.
                if den.abs() > 1.0e-12 {
                    num / den
                } else {
                    0.0
                }
            } else {
                0.0
            };

            for (slot, band) in bands.iter().enumerate() {
                let projected = &projected_all[slot];
                // Linear response. Both the occupied–empty and the empty–occupied blocks contribute;
                // the second is the response of the bra at k + q, and dropping it halves the answer.
                let mut rr = Matrix::zeros(nao, nao);
                let mut ri = Matrix::zeros(nao, nao);
                for m in 0..nao {
                    let f_m = band.occ_kq[m];
                    let e_m = band.eps_kq[m];
                    for n in 0..nao {
                        // The occupation difference quotient, with its limit taken rather than its
                        // singularity avoided.
                        //
                        // The old code skipped `df == 0` (an exact float compare on *smeared*
                        // occupations) and `|de| < 1e-8`, discarding two things that are not
                        // negligible in a metal: degenerate transitions across the Fermi surface,
                        // whose contribution is finite, and near-degenerate ones, whose quotient is
                        // large but bounded. Both were dropped without a diagnostic.
                        //
                        // As `ε_n → ε_m` the quotient tends to `∂f/∂ε` (negative). The occupations
                        // here are `occupancy · f`, so the limit carries the same factor — two for a
                        // closed-shell spatial orbital, one per spin channel otherwise.
                        let de = band.eps_k[n] - e_m;
                        let w = if de.abs() > DEGENERACY_EV {
                            (band.occ_k[n] - f_m) / de
                        } else {
                            occupancy
                                * smearing.occupation_derivative(0.5 * (band.eps_k[n] + e_m), mu)
                        };
                        if w == 0.0 {
                            continue;
                        }
                        // The `Δµ` shift rides on the diagonal only: it is the response to the
                        // *uniform* part of the perturbation, which cannot connect different bands.
                        let shift = if m == n { delta_mu } else { 0.0 };
                        rr[(m, n)] = w * (projected.0[(m, n)] - shift);
                        ri[(m, n)] = w * projected.1[(m, n)];
                    }
                }
                let ck_adj = cmat_adjoint((&band.c_k.0, &band.c_k.1));
                let right = cmat_mul((&rr, &ri), (&ck_adj.0, &ck_adj.1));
                let ao = cmat_mul((&band.c_kq.0, &band.c_kq.1), (&right.0, &right.1));
                if trace && slot == 0 {
                    traced_k0 = Some(ao.clone());
                }

                if let Some(position) = position {
                    for (slot_mu, (re, im)) in dipole.iter_mut().zip(&position.at[ch][slot]) {
                        // `−Tr[ΔP r]`, both Hermitian.
                        *slot_mu -= weight * (ao.0.frobenius_dot(re) + ao.1.frobenius_dot(im));
                    }
                }

                // Back to real space for the kernel: Δp(T) = Σ_k w_k e^{−i k·T} ΔP(k).
                //
                // A *replicating* transform — the result is the same in every cell of a Born–von
                // Kármán residue class, which is what the kernel wants when it reads one block at a
                // time. It is emphatically not invertible by summing the stored translations back up:
                // the block set is far larger than the k mesh, so a Bloch sum over it would multiply
                // by the number of translations per class. The second-order energy therefore
                // contracts ΔP(k) directly and never round-trips through real space.
                for t in translations {
                    let phase = -band.k.phase(*t);
                    let (c, s) = (phase.cos(), phase.sin());
                    for i in 0..nao {
                        for j in 0..nao {
                            let (xr, xi) = (ao.0[(i, j)], ao.1[(i, j)]);
                            next.add(
                                *t,
                                i,
                                j,
                                [weight * (xr * c - xi * s), weight * (xr * s + xi * c)],
                            );
                        }
                    }
                }
            }

            next_all.push(next);
        }

        // The *true* fixed-point residual `‖G(x) − x‖`, not the change between successive `G(x)`.
        // The two differ by a factor of the mixing weight times the kernel norm, so the old
        // measure reported convergence that the equation had not reached; and DIIS extrapolates
        // iterates that need not be close to each other, which makes a successive-difference test
        // meaningless as well as optimistic.
        //
        // Both channels are measured together, and mixed together below, because they are one
        // coupled fixed point rather than two independent ones.
        let mut residual = 0.0_f64;
        for (x, g) in delta_p.iter().zip(&next_all) {
            residual = residual.max(x.difference(g).rms());
        }
        if trace {
            let bands = &bands_per_channel[0];
            let (br, bi) = &bare_at_k[0][0];
            let bmax = br
                .as_slice()
                .iter()
                .chain(bi.as_slice())
                .fold(0.0_f64, |a, v| a.max(v.abs()));
            let pmax = traced_k0.as_ref().map_or(0.0, |(re, im)| {
                re.as_slice()
                    .iter()
                    .chain(im.as_slice())
                    .fold(0.0_f64, |a, v| a.max(v.abs()))
            });
            eprintln!(
                "  iter {iteration:3} residual {residual:.6e}  |bare(k0)| {bmax:.6e}  \
                 |dP(k0)| {pmax:.6e}  occ_k {:?} eps_k {:?}",
                bands[0].occ_k, bands[0].eps_k
            );
        }
        if residual < dfpt.tolerance {
            return Ok((next_all, iteration + 1, true, residual, dipole));
        }
        if iteration + 1 == dfpt.max_iterations {
            return Ok((next_all, iteration + 1, false, residual, dipole));
        }

        // The mixer forms the residual itself from `(x_in, x_out)`, and with no history yet its
        // fallback is `x + β(G(x) − x)` — exactly the plain mixing step this replaced. Both
        // channels go in as one vector so the extrapolation respects their coupling.
        let concat = |v: &[CxBlocks]| -> Vec<f64> {
            let mut out = Vec::new();
            for c in v {
                out.extend_from_slice(&c.to_flat());
            }
            out
        };
        let stepped = mixer.next(&concat(&delta_p), &concat(&next_all));
        let mut at = 0;
        for c in delta_p.iter_mut() {
            let n = 2 * c.re.len() * nao * nao;
            c.load_flat(&stepped[at..at + n]);
            at += n;
        }
    }
    Ok((
        (0..nch)
            .map(|_| CxBlocks::zeros(translations.to_vec(), nao))
            .collect(),
        dfpt.max_iterations,
        false,
        f64::INFINITY,
        [0.0; 3],
    ))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::pbc::kscf::{build_core_blocks, run_pm6_kpoints, KpointOptions};
    use crate::pbc::KMesh;

    /// A 1-D chain of well-separated H–F molecules.
    ///
    /// Polar, so the monopole channel is genuinely exercised, and wide-gap, so the SCF solution is
    /// a smooth function of geometry — without which a finite-difference reference is noise.
    fn hf_chain(repeat_ang: f64) -> (Molecule, Cell) {
        let ang = 1.0 / crate::constants::PM6_A0;
        let mol = Molecule::from_xyz_str("2\nchain\nH 0.0 0.0 0.0\nF 0.95 0.0 0.0\n", 0.0)
            .expect("chain parses");
        let cell =
            Cell::orthorhombic(repeat_ang * ang, 400.0, 400.0).with_pbc([true, false, false]);
        (mol, cell)
    }

    /// At `q = 0` the phased perturbation must collapse onto the ordinary Γ derivative Fock.
    ///
    /// This is the checkpoint the whole phase table rests on. Every one of the four
    /// (displaced atom, sign, phase, row atom) cases carries a factor of 1 at `q = 0`, so summing
    /// the blocks over `T` has to reproduce exactly what the Γ Hessian's `skeleton_fock` builds —
    /// a routine already validated against finite differences. A phase attached to the wrong half
    /// of a pair is invisible at `q = 0` in *magnitude* but not in *placement*, and this catches
    /// the placement.
    #[test]
    fn the_bare_perturbation_reduces_to_the_gamma_derivative_fock() {
        let params = Pm6Parameters::standard().unwrap();
        let (mol, cell) = hf_chain(20.0);
        let basis = Basis::build(&mol, &params).unwrap();
        let mut opts = KpointOptions::new(KMesh::monkhorst_pack(&cell, [1, 1, 1], true));
        opts.scf = crate::scf::Pm6Options::default();
        let scf = run_pm6_kpoints(&mol, &params, &cell, &opts).unwrap();
        let pairs = crate::pbc::hamiltonian::PeriodicPairs::build(
            &mol,
            &params,
            Some(&cell),
            opts.integral_cutoff,
        )
        .unwrap();
        let core = build_core_blocks(&mol, &basis, &params, &cell, &pairs).unwrap();
        let translations = full_translations(&core);

        // Spin density (half the total) is what the exchange term reads.
        let mut half = scf.density_blocks.clone();
        for v in half.h0.as_mut_slice() {
            *v *= 0.5;
        }
        for (_, m) in half.ht.iter_mut() {
            for v in m.as_mut_slice() {
                *v *= 0.5;
            }
        }

        let bare = bare_perturbation(
            &mol,
            &params,
            &basis,
            &cell,
            &pairs,
            &scf.density_blocks,
            &scf.density_blocks,
            0.5,
            [0.0, 0.0, 0.0],
            &translations,
            // No long-range term on either side: what this test pins is the pair walk and its
            // phases, and the reference below has no monopole channel to compare one against.
            None,
        )
        .unwrap();

        // The reference: the Γ derivative Fock at the same (frozen) density, no long-range term
        // on either side so the comparison is of the pair walk alone.
        let reference = crate::pbc::hessian::skeleton_fock_pub(
            &mol,
            &params,
            &basis,
            &pairs,
            &scf.density,
            None,
        )
        .unwrap();

        assert_eq!(bare.len(), reference.len());
        let mut worst = 0.0_f64;
        let mut worst_im = 0.0_f64;
        for (j, (got, want)) in bare.iter().zip(&reference).enumerate() {
            worst_im = worst_im.max(got.max_imaginary());
            let summed = got.summed_real();
            for i in 0..basis.nao {
                for k in 0..basis.nao {
                    let d = (summed[(i, k)] - want[(i, k)]).abs();
                    if d > worst {
                        worst = d;
                        if d > 1.0e-9 {
                            eprintln!(
                                "dof {j} ({i},{k}): perturbation {} vs Gamma {}",
                                summed[(i, k)],
                                want[(i, k)]
                            );
                        }
                    }
                }
            }
        }
        eprintln!("worst |Δ| {worst:.3e} eV/Bohr, worst imaginary {worst_im:.3e}");
        assert!(
            worst_im < 1.0e-12,
            "q = 0 must be purely real, got {worst_im:.3e}"
        );
        assert!(
            worst < 1.0e-9,
            "the q = 0 perturbation differs from the Gamma derivative Fock by {worst:.3e}"
        );
    }

    /// The `q = 0` skeleton must reproduce the Γ Hessian's fixed-density second derivative.
    ///
    /// Same argument as the perturbation checkpoint: at `q = 0` every phase is 1, so the phased
    /// scatter has to collapse onto the plain one. It also pins the self-image handling — the Γ
    /// routine skips those pairs, this one keeps them, and at `q = 0` their four contributions
    /// must cancel to exactly nothing.
    ///
    /// The comparison is against [`crate::pbc::hessian::skeleton_hessian`], the pair walk alone,
    /// **not** against `skeleton_only_hessian_for_test`, which adds the long-range monopole term
    /// on top. Comparing against the latter leaves a 1.8e-4 eV/Bohr² residue that is the
    /// long-range term and nothing else — a real quantity, but not one this function claims to
    /// compute.
    #[test]
    fn the_q_zero_skeleton_reproduces_the_gamma_skeleton() {
        let params = Pm6Parameters::standard().unwrap();
        let (mol, cell) = hf_chain(20.0);
        let basis = Basis::build(&mol, &params).unwrap();
        let mut opts = KpointOptions::new(KMesh::monkhorst_pack(&cell, [1, 1, 1], true));
        opts.scf = crate::scf::Pm6Options::default();
        let scf = run_pm6_kpoints(&mol, &params, &cell, &opts).unwrap();
        let pairs = crate::pbc::hamiltonian::PeriodicPairs::build(
            &mol,
            &params,
            Some(&cell),
            opts.integral_cutoff,
        )
        .unwrap();

        let got = skeleton_q(
            &mol,
            &params,
            &basis,
            &cell,
            &pairs,
            &scf.density_blocks,
            &[&scf.density_blocks],
            0.5,
            [0.0, 0.0, 0.0],
            opts.integral_cutoff,
        )
        .unwrap();
        let want = crate::pbc::hessian::skeleton_hessian(
            &mol,
            &params,
            &basis,
            &cell,
            &pairs,
            &scf.density,
            opts.integral_cutoff,
        )
        .unwrap();

        let n = 3 * mol.atoms.len();
        let mut worst = 0.0_f64;
        let mut worst_im = 0.0_f64;
        for i in 0..n {
            for j in 0..n {
                let (re, im) = got.get(i, j);
                worst = worst.max((re - want[(i, j)]).abs());
                worst_im = worst_im.max(im.abs());
            }
        }
        eprintln!("skeleton worst |Δ| {worst:.3e} eV/Bohr², worst imaginary {worst_im:.3e}");
        assert!(worst_im < 1.0e-12, "q = 0 must be real, got {worst_im:.3e}");
        assert!(
            worst < 1.0e-8,
            "the q = 0 skeleton differs from the Gamma skeleton by {worst:.3e}"
        );
    }

    /// A 1-D chain of **two inequivalent** H₂ molecules per cell.
    ///
    /// Homonuclear, so the atomic charges stay near zero and the long-range monopole term is
    /// negligible — which is what lets the response machinery be tested before that term exists.
    /// Wide-gap, so the SCF solution is a smooth function of geometry.
    ///
    /// Two molecules, tilted rather than parallel, and not one. A single H₂ in a minimal basis has
    /// **no** coupled-perturbed response at all: `⟨σ*|∂F/∂R|σ⟩ = ½(∂F_aa − ∂F_bb)`, and for a
    /// homonuclear pair those two derivatives are equal, so it vanishes by symmetry. A test built
    /// on one H₂ passes with the response solver deleted, which is exactly what the first version
    /// of this test did.
    fn h2_chain(repeat_ang: f64) -> (Molecule, Cell) {
        let ang = 1.0 / crate::constants::PM6_A0;
        let mol = Molecule::from_xyz_str(
            "4\nchain\n\
             H 0.00 0.00 0.00\n\
             H 0.74 0.00 0.00\n\
             H 0.30 2.90 0.50\n\
             H 0.88 3.25 0.90\n",
            0.0,
        )
        .unwrap();
        let cell =
            Cell::orthorhombic(repeat_ang * ang, 400.0, 400.0).with_pbc([true, false, false]);
        (mol, cell)
    }

    /// At the zone centre, perturbation theory must reproduce the analytic Hessian.
    ///
    /// The two routes share only the pair integrals: one solves a coupled-perturbed problem in the
    /// occupied–virtual block at Γ, the other a linear response between `k` and `k + q` with
    /// `q = 0`. Agreement is a statement that the response, the occupations and the second-order
    /// contraction are all consistent.
    #[test]
    fn at_the_zone_centre_it_reproduces_the_analytic_hessian() {
        let params = Pm6Parameters::standard().unwrap();
        let (mol, cell) = h2_chain(20.0);
        let mut opts = KpointOptions::new(KMesh::monkhorst_pack(&cell, [1, 1, 1], true));
        opts.scf = crate::scf::Pm6Options::default();

        let out = dynamical_matrix_dfpt(
            &mol,
            &params,
            &cell,
            &opts,
            [0.0, 0.0, 0.0],
            &DfptOptions::default(),
        )
        .unwrap();
        assert!(out.converged, "the response did not converge");

        let reference = crate::pbc::hessian::kpoint_hessian(&mol, &params, &cell, &opts)
            .unwrap()
            .hessian;

        let n = out.force_constants.n;
        let (mut worst, mut worst_im) = (0.0_f64, 0.0_f64);
        for i in 0..n {
            for j in 0..n {
                let (re, im) = out.force_constants.get(i, j);
                worst = worst.max((re - reference[(i, j)]).abs());
                worst_im = worst_im.max(im.abs());
            }
        }
        let scale = (0..n * n)
            .map(|k| reference.as_slice()[k].abs())
            .fold(0.0_f64, f64::max);
        eprintln!(
            "q = 0: worst |Δ| {worst:.3e} eV/Bohr² ({:.2e} relative), worst imaginary {worst_im:.3e}, \
             {} iterations",
            worst / scale,
            out.iterations
        );
        assert!(worst_im < 1.0e-9, "q = 0 must be real, got {worst_im:.3e}");
        assert!(
            worst / scale < 1.0e-6,
            "perturbation theory and the analytic Hessian differ by {worst:.3e} eV/Bohr² \
             ({:.2e} relative)",
            worst / scale
        );

        // How much of that agreement the *response* is responsible for. A result that matched
        // only because the response happened to be negligible would look correct and be
        // untested, so the size of the term is pinned alongside the total.
        let basis = Basis::build(&mol, &params).unwrap();
        let pairs = crate::pbc::hamiltonian::PeriodicPairs::build(
            &mol,
            &params,
            Some(&cell),
            opts.integral_cutoff,
        )
        .unwrap();
        let scf = run_pm6_kpoints(&mol, &params, &cell, &opts).unwrap();
        let bare_only = skeleton_q(
            &mol,
            &params,
            &basis,
            &cell,
            &pairs,
            &scf.density_blocks,
            &[&scf.density_blocks],
            0.5,
            [0.0, 0.0, 0.0],
            opts.integral_cutoff,
        )
        .unwrap();
        let mut response_size = 0.0_f64;
        for i in 0..n {
            for j in 0..n {
                let (full, _) = out.force_constants.get(i, j);
                let (skel, _) = bare_only.get(i, j);
                response_size = response_size.max((full - skel).abs());
            }
        }
        eprintln!(
            "response contributes {response_size:.4e} eV/Bohr², {:.0}x the residual disagreement",
            response_size / worst
        );
        // The comparison that matters is not the response against the *largest* force constant —
        // that is the intramolecular H–H stretch, which no response touches — but the response
        // against the disagreement being asserted above. Two orders of magnitude means deleting
        // the response solver would fail this test by a wide margin.
        assert!(
            response_size > 100.0 * worst,
            "the response ({response_size:.2e}) is not much larger than the residual \
             ({worst:.2e}), so this test would pass with the response solver removed"
        );
    }

    /// At a commensurate wavevector, perturbation theory must reproduce the supercell.
    ///
    /// This is the test the whole module exists to pass. A `2×1×1` supercell at Γ carries exactly
    /// the primitive cell's `q = 0` and `q = ½` modes, so the union of the two DFPT frequency sets
    /// has to be the supercell's frequency set — the same physics reached two completely different
    /// ways, one never leaving the primitive cell.
    ///
    /// Frequencies rather than matrices, because the two routes order and label their degrees of
    /// freedom differently and only the spectrum is basis independent.
    #[test]
    fn at_a_commensurate_wavevector_it_reproduces_the_supercell() {
        let params = Pm6Parameters::standard().unwrap();
        let (mol, cell) = h2_chain(20.0);
        let mut opts = KpointOptions::new(KMesh::monkhorst_pack(&cell, [1, 1, 1], true));
        opts.scf = crate::scf::Pm6Options::default();

        // The primitive cell at both commensurate q, on a mesh dense enough to represent them.
        let mut from_dfpt: Vec<f64> = Vec::new();
        let mut mesh_opts = KpointOptions::new(KMesh::monkhorst_pack(&cell, [2, 1, 1], true));
        mesh_opts.scf = opts.scf.clone();
        for q in [[0.0, 0.0, 0.0], [0.5, 0.0, 0.0]] {
            let out =
                dynamical_matrix_dfpt(&mol, &params, &cell, &mesh_opts, q, &DfptOptions::default())
                    .unwrap();
            assert!(out.converged, "q = {q:?}: the response did not converge");
            from_dfpt.extend(out.frequencies_cm().unwrap());
        }

        // The same modes from a doubled cell at Γ.
        let (sc_mol, sc_cell, _) = crate::pbc::phonon::build_supercell(&mol, &cell, [2, 1, 1]);
        let mut sc_opts = KpointOptions::new(KMesh::monkhorst_pack(&sc_cell, [1, 1, 1], true));
        sc_opts.scf = opts.scf.clone();
        let sc = crate::pbc::hessian::kpoint_hessian(&sc_mol, &params, &sc_cell, &sc_opts).unwrap();
        let n = 3 * sc_mol.atoms.len();
        let masses: Vec<f64> = sc_mol
            .atoms
            .iter()
            .map(|a| crate::pbc::phonon::atomic_mass(&params, a.z).unwrap())
            .collect();
        let mut mw = Matrix::zeros(n, n);
        for i in 0..n {
            for j in 0..n {
                mw[(i, j)] = sc.hessian[(i, j)] / (masses[i / 3].sqrt() * masses[j / 3].sqrt());
            }
        }
        let (vals, _) = crate::linalg::symmetric_eigen(&mw).unwrap();
        let mut from_supercell: Vec<f64> = vals
            .into_iter()
            .map(crate::pbc::phonon::eigenvalue_to_cm)
            .collect();

        from_dfpt.sort_by(|a, b| a.partial_cmp(b).unwrap());
        from_supercell.sort_by(|a, b| a.partial_cmp(b).unwrap());
        assert_eq!(from_dfpt.len(), from_supercell.len());
        let worst = from_dfpt
            .iter()
            .zip(&from_supercell)
            .fold(0.0_f64, |m, (a, b)| m.max((a - b).abs()));
        eprintln!("q = 0 and q = 1/2 vs the 2x supercell at Gamma: worst |Δν| {worst:.4} cm^-1");
        eprintln!("  dfpt      {:?}", &from_dfpt[from_dfpt.len() - 4..]);
        eprintln!(
            "  supercell {:?}",
            &from_supercell[from_supercell.len() - 4..]
        );
        assert!(
            worst < 1.0,
            "perturbation theory and the supercell disagree by {worst:.4} cm^-1"
        );
    }

    /// The phased Ewald kernel is **discontinuous** at the zone centre, by exactly the
    /// non-analytic dipole term.
    ///
    /// This is the piece of physics the whole long-range term exists for. Away from `q = 0` the
    /// reciprocal sum has a `G = 0` member at `|G + q| = |q|`, whose Hessian contribution is
    ///
    /// ```text
    /// −(4π/V) · (q_a q_b / |q|²) · e²  ⟶  −(4π/V) · q̂_a q̂_b · e²
    /// ```
    ///
    /// — finite, but dependent on the **direction** of approach and unequal to the value at
    /// `q = 0`, where that member is excluded. That direction dependence is LO–TO splitting: the
    /// longitudinal and transverse optic modes of a polar crystal do not meet at Γ.
    ///
    /// So the right assertion is not that the limit closes but that it opens by the predicted
    /// amount. A kernel that *was* continuous here would have the dipole term missing.
    #[test]
    fn the_phased_kernel_opens_by_the_non_analytic_dipole_term() {
        let ang = 1.0 / crate::constants::PM6_A0;
        let cell = Cell::cubic(6.0 * ang);
        let d = [
            Vec3::new(1.7, 0.4, -0.9),
            Vec3::new(-2.6, 1.1, 3.0),
            Vec3::new(0.2, -4.4, 1.3),
        ];
        let params = crate::pbc::EwaldParams::default();
        let at_zero = phased_kernel_hessian(&cell, &d, [0.0, 0.0, 0.0], &params).unwrap();

        // Fractional q along a general direction; for a cubic cell the Cartesian direction is the
        // same up to the 2π/a scale, which cancels in the unit vector.
        let dir = [0.31_f64, -0.57, 0.19];
        let norm = dir.iter().map(|v| v * v).sum::<f64>().sqrt();
        let hat = [dir[0] / norm, dir[1] / norm, dir[2] / norm];
        let pref = 2.0 * std::f64::consts::TAU / cell.volume() * crate::constants::PM6_EV;

        let mut worst = f64::INFINITY;
        for scale in [1.0e-3_f64, 1.0e-4, 1.0e-5] {
            let q = [dir[0] * scale, dir[1] * scale, dir[2] * scale];
            let near = phased_kernel_hessian(&cell, &d, q, &params).unwrap();
            let mut err = 0.0_f64;
            for (a, b) in near.iter().zip(&at_zero) {
                for i in 0..3 {
                    for j in 0..3 {
                        let opened = a[i][j][0] - b[i][j][0];
                        let expected = -pref * hat[i] * hat[j];
                        err = err.max((opened - expected).abs());
                    }
                }
            }
            eprintln!("q scale {scale:.0e}: |opening − predicted dipole term| {err:.4e} eV/Bohr²");
            worst = worst.min(err);
        }
        assert!(
            worst < 1.0e-6,
            "the zone-centre opening is not the non-analytic dipole term: off by {worst:.3e} \
             eV/Bohr²"
        );
    }

    /// Diagnostic: the acoustic sum rule of the **full** `D(q)` on a polar 3-D cell as `q → 0`.
    ///
    /// Confounded on purpose, and worth knowing why. `q` must be a vector of the k-mesh, so
    /// approaching the zone centre means refining the mesh — which changes the ground state
    /// too. The sequence below therefore mixes the `q → 0` limit with mesh convergence and
    /// cannot be turned into an assertion. For a clean statement about the zone-centre
    /// behaviour see `the_long_range_acoustic_sum_rule_stays_finite_at_the_zone_centre`, which
    /// sweeps `q` continuously through the kernel at a fixed geometry.
    #[test]
    #[ignore = "diagnostic: the mesh changes with q, so this is not a clean limit"]
    fn diagnostic_full_asr_vs_q() {
        let params = Pm6Parameters::standard().unwrap();
        let ang = 1.0 / crate::constants::PM6_A0;
        // A polar diatomic crystal: real net charges, so the long-range monopole term is not
        // incidentally zero the way it is for the H₂ fixtures the other tests use.
        let mol =
            Molecule::from_xyz_str("2\nHF\nH 0.00 0.00 0.00\nF 0.95 0.00 0.00\n", 0.0).unwrap();
        let cell = Cell::cubic(5.0 * ang);
        for n in [2_usize, 4, 6, 8] {
            let opts = KpointOptions::new(KMesh::monkhorst_pack(&cell, [n, n, n], true));
            let q = [1.0 / n as f64, 0.0, 0.0];
            let out = match dynamical_matrix_dfpt(
                &mol,
                &params,
                &cell,
                &opts,
                q,
                &DfptOptions::default(),
            ) {
                Ok(o) => o,
                Err(e) => {
                    eprintln!("n={n}: {e}");
                    continue;
                }
            };
            let nat = mol.atoms.len();
            let mut worst = 0.0_f64;
            for a in 0..nat {
                for i in 0..3 {
                    for j in 0..3 {
                        let (mut re, mut im) = (0.0, 0.0);
                        for b in 0..nat {
                            let (r, m) = out.force_constants.get(3 * a + i, 3 * b + j);
                            re += r;
                            im += m;
                        }
                        worst = worst.max(re.hypot(im));
                    }
                }
            }
            let qn = q[0];
            eprintln!(
                "n={n:2} |q|={qn:.4}: ASR {worst:.6e}   /q {:.4e}   xq^2 {:.4e}",
                worst / qn,
                worst * qn * qn
            );
        }
    }

    /// Where the zone-centre difference from the analytic Hessian lives.
    ///
    /// Prints, for a polar 1-D chain, the worst element of `D_DFPT(0) − H_analytic` with the
    /// long-range monopole term left out, added as it stands, and added with the short-range
    /// pairs subtracted the way [`crate::pbc::fock::long_range_potential`] subtracts them.
    #[test]
    #[ignore = "diagnostic"]
    fn diagnostic_where_the_zone_centre_difference_lives() {
        use crate::constants::PM6_EV;
        let params = Pm6Parameters::standard().unwrap();
        let (mol, cell) = hf_chain(3.0);
        let mut opts = KpointOptions::new(KMesh::monkhorst_pack(&cell, [8, 1, 1], true));
        opts.scf = crate::scf::Pm6Options::default();

        let reference = crate::pbc::hessian::kpoint_hessian(&mol, &params, &cell, &opts)
            .unwrap()
            .hessian;
        let dopts = DfptOptions {
            long_range: LongRange::Off,
            ..DfptOptions::default()
        };
        let out =
            dynamical_matrix_dfpt(&mol, &params, &cell, &opts, [0.0, 0.0, 0.0], &dopts).unwrap();
        // What ships: both halves of the long-range channel on.
        let full = dynamical_matrix_dfpt(
            &mol,
            &params,
            &cell,
            &opts,
            [0.0, 0.0, 0.0],
            &DfptOptions::default(),
        )
        .unwrap();

        let scf = run_pm6_kpoints(&mol, &params, &cell, &opts).unwrap();
        let pairs = crate::pbc::hamiltonian::PeriodicPairs::build(
            &mol,
            &params,
            Some(&cell),
            opts.integral_cutoff,
        )
        .unwrap();
        let lr = long_range_q(
            &mol,
            &cell,
            &pairs,
            &scf.charges,
            [0.0; 3],
            &opts.electrostatics,
        )
        .unwrap();

        // The bare `1/r` of every pair the short-range integrals already carry, in exactly the
        // shape `long_range_q` builds: off-diagonal at `q`, on-site from the `q = 0` value.
        let pairs = crate::pbc::hamiltonian::PeriodicPairs::build(
            &mol,
            &params,
            Some(&cell),
            opts.integral_cutoff,
        )
        .unwrap();
        let nat = mol.atoms.len();
        let mut near = CxMat::zeros(3 * nat);
        for pair in &pairs.pairs {
            let (a, b, r) = (pair.a, pair.b, pair.r);
            if r <= 0.0 {
                continue;
            }
            let qq = scf.charges[a] * scf.charges[b];
            let v = mol.atoms[b].position - mol.atoms[a].position
                + Vec3::new(pair.shift[0], pair.shift[1], pair.shift[2]);
            for i in 0..3 {
                for j in 0..3 {
                    let delta = if i == j { 1.0 } else { 0.0 };
                    let h = PM6_EV * (3.0 * v.get(i) * v.get(j) / r.powi(5) - delta / r.powi(3));
                    near.add(3 * a + i, 3 * b + j, [qq * h, 0.0]);
                    near.add(3 * b + i, 3 * a + j, [qq * h, 0.0]);
                    near.add(3 * a + i, 3 * a + j, [-qq * h, 0.0]);
                    near.add(3 * b + i, 3 * b + j, [-qq * h, 0.0]);
                }
            }
        }

        let n = 3 * nat;
        let report = |name: &str, f: &dyn Fn(usize, usize) -> f64| {
            let mut worst = 0.0_f64;
            for i in 0..n {
                for j in 0..n {
                    worst = worst.max((f(i, j) - reference[(i, j)]).abs());
                }
            }
            eprintln!("  {name:<28} worst |Δ| {worst:.6e} eV/Bohr²");
        };
        let scale = reference
            .as_slice()
            .iter()
            .fold(0.0_f64, |m, v| m.max(v.abs()));
        eprintln!("charges {:?}  |H| {scale:.4}", scf.charges);
        report("skeleton+response only", &|i, j| {
            out.force_constants.get(i, j).0
        });
        report("+ long_range_q as it is", &|i, j| {
            out.force_constants.get(i, j).0 + lr.get(i, j).0
        });
        report("+ long_range_q − near pairs", &|i, j| {
            out.force_constants.get(i, j).0 + lr.get(i, j).0 - near.get(i, j).0
        });
        report("+ near pairs only", &|i, j| {
            out.force_constants.get(i, j).0 + near.get(i, j).0
        });
        report("DFPT as shipped (Auto)", &|i, j| {
            full.force_constants.get(i, j).0
        });

        // Split that residual into its skeleton and its response halves.
        let basis = Basis::build(&mol, &params).unwrap();
        let mut electronic_only = opts.clone();
        electronic_only.scf.variant = crate::corrections::Variant::Pm6;
        electronic_only.scf.heat_terms = false;
        electronic_only.scf.mm_correction = false;
        let skel_ana = crate::pbc::hessian::frozen_density_hessian(
            &mol,
            &params,
            &cell,
            &electronic_only,
            &scf,
            1.0e-4,
        )
        .unwrap();
        let skel_dfpt = skeleton_q(
            &mol,
            &params,
            &basis,
            &cell,
            &pairs,
            &scf.density_blocks,
            &[&scf.density_blocks],
            0.5,
            [0.0; 3],
            opts.integral_cutoff,
        )
        .unwrap();
        let (mut ds, mut dr) = (0.0_f64, 0.0_f64);
        for i in 0..n {
            for j in 0..n {
                let s_d = skel_dfpt.get(i, j).0;
                let s_a = skel_ana[(i, j)];
                ds = ds.max((s_d - s_a).abs());
                let r_d = out.force_constants.get(i, j).0 - s_d;
                let r_a = reference[(i, j)] - s_a;
                dr = dr.max((r_d - r_a).abs());
            }
        }
        eprintln!("  skeleton difference          {ds:.6e} eV/Bohr²");
        eprintln!("  response difference          {dr:.6e} eV/Bohr²");
    }

    /// Is the cubic degeneracy breaking Born–von Kármán aliasing of the response density?
    ///
    /// `Δp(T) = Σ_k w_k e^{−ik·T} ΔP(k)` is periodic on the k-mesh's supercell, while the kernel
    /// reads it at *pair* translations that run out to the integral cutoff. Where the cutoff
    /// reaches past the supercell, a pair reads a block belonging to a nearer cell — and the
    /// response density there is not small, so the error is not a tail.
    ///
    /// The controlled variable is the **cutoff**, at fixed geometry and fixed mesh. An earlier
    /// pass varied the lattice constant instead, which changes the bonding, the response and the
    /// frequencies all at once and cannot separate them; this changes only how far the pair list
    /// reaches. The analytic k-point Hessian is rebuilt at each cutoff too, so both sides are
    /// always describing the same Hamiltonian.
    ///
    /// A rocksalt primitive cell: two atoms, cubic, and its optical branch is 3-fold degenerate
    /// at Γ by symmetry, which is the quantity that breaks.
    #[test]
    #[ignore = "diagnostic"]
    fn diagnostic_is_the_degeneracy_breaking_born_von_karman_aliasing() {
        let ang = 1.0 / crate::constants::PM6_A0;
        let params = Pm6Parameters::standard().unwrap();
        // Two rocksalt cells, one without and one with a d shell.
        for (name, lattice, xyz) in [
            (
                "LiH ",
                4.08_f64,
                "2\nLiH rocksalt\nLi 0.0 0.0 0.0\nH 2.04 2.04 2.04\n",
            ),
            (
                "NaCl",
                5.64_f64,
                "2\nNaCl rocksalt\nNa 0.0 0.0 0.0\nCl 2.82 2.82 2.82\n",
            ),
        ] {
            let a = lattice * ang;
            let mol = Molecule::from_xyz_str(xyz, 0.0).unwrap();
            let cell = Cell::new(
                crate::math::Vec3::new(0.0, a / 2.0, a / 2.0),
                crate::math::Vec3::new(a / 2.0, 0.0, a / 2.0),
                crate::math::Vec3::new(a / 2.0, a / 2.0, 0.0),
            )
            .with_pbc([true, true, true]);
            // The primitive lattice vector is a/√2, so a 6-point mesh gives a Born–von Kármán
            // supercell 3 vectors deep.
            let grid = [6usize, 6, 6];
            let span = |cutoff: f64| cutoff / (a / 2.0 * std::f64::consts::SQRT_2);
            eprintln!("--- {name} rocksalt, a = {lattice} Å ---");

            for cutoff in [30.0_f64, 16.0] {
                let mut o = KpointOptions::new(KMesh::monkhorst_pack(&cell, grid, true));
                o.integral_cutoff = cutoff;
                o.allow_undersampled_cell = true;
                let Ok(reference) = crate::pbc::hessian::kpoint_hessian(&mol, &params, &cell, &o)
                else {
                    eprintln!("cutoff {cutoff:5.1}: analytic Hessian unavailable");
                    continue;
                };
                let out = match dynamical_matrix_dfpt(
                    &mol,
                    &params,
                    &cell,
                    &o,
                    [0.0; 3],
                    &DfptOptions::default(),
                ) {
                    Ok(o) => o,
                    Err(e) => {
                        eprintln!("cutoff {cutoff:5.1}: {e}");
                        continue;
                    }
                };
                let n = out.force_constants.n;
                let mut worst = 0.0_f64;
                for i in 0..n {
                    for j in 0..n {
                        worst = worst.max(
                            (out.force_constants.get(i, j).0 - reference.hessian[(i, j)]).abs(),
                        );
                    }
                }
                // Split it the way the H–F chain was split: skeleton against the analytic
                // frozen-density Hessian, response against what is left of the analytic total.
                let basis = Basis::build(&mol, &params).unwrap();
                let pairs = crate::pbc::hamiltonian::PeriodicPairs::build(
                    &mol,
                    &params,
                    Some(&cell),
                    cutoff,
                )
                .unwrap();
                let scf = run_pm6_kpoints(&mol, &params, &cell, &o).unwrap();
                let mut electronic_only = o.clone();
                electronic_only.scf.variant = crate::corrections::Variant::Pm6;
                electronic_only.scf.heat_terms = false;
                electronic_only.scf.mm_correction = false;
                let skel_ana = crate::pbc::hessian::frozen_density_hessian(
                    &mol,
                    &params,
                    &cell,
                    &electronic_only,
                    &scf,
                    1.0e-4,
                )
                .unwrap();
                let skel_dfpt = skeleton_q(
                    &mol,
                    &params,
                    &basis,
                    &cell,
                    &pairs,
                    &scf.density_blocks,
                    &[&scf.density_blocks],
                    0.5,
                    [0.0; 3],
                    cutoff,
                )
                .unwrap();
                let lr = long_range_q(
                    &mol,
                    &cell,
                    &pairs,
                    &scf.charges,
                    [0.0; 3],
                    &o.electrostatics,
                )
                .unwrap();
                let (mut ds, mut dr) = (0.0_f64, 0.0_f64);
                let (mut bare_only, mut lr_size) = (0.0_f64, 0.0_f64);
                for i in 0..n {
                    for j in 0..n {
                        bare_only = bare_only.max((skel_dfpt.get(i, j).0 - skel_ana[(i, j)]).abs());
                        lr_size = lr_size.max(lr.get(i, j).0.abs());
                        // The classical long-range term belongs to the skeleton half: it is the
                        // frozen-charge second derivative, and the analytic reference carries it
                        // inside `frozen_density_hessian` through the gradient it differences.
                        let s_d = skel_dfpt.get(i, j).0 + lr.get(i, j).0;
                        let s_a = skel_ana[(i, j)];
                        ds = ds.max((s_d - s_a).abs());
                        let r_d = out.force_constants.get(i, j).0 - s_d;
                        let r_a = reference.hessian[(i, j)] - s_a;
                        dr = dr.max((r_d - r_a).abs());
                    }
                }
                // How far the two disagree, and how far the cutoff reaches in supercell units.
                eprintln!(
                    "cutoff {cutoff:5.1} Bohr ({:.2} lattice vectors, mesh reaches 3): \
                 worst |ΔD| {worst:.4e}   skeleton {ds:.4e}   response {dr:.4e} eV/Bohr²\n\
                 {:26}skeleton without the long-range term {bare_only:.4e}, \
                 |long_range_q| {lr_size:.4e}",
                    span(cutoff),
                    ""
                );
            }
        }
    }

    /// Which of the two slab values is the potential: the phased kernel's, or `pbc::ewald`'s?
    ///
    /// Neither is an authority over the other, so a third is needed. A **neutral** charge set's
    /// real-space lattice sum converges, slowly, to the answer, so summing it out to growing
    /// radii and watching where it settles decides it without reference to either construction.
    ///
    /// Measured, on a water molecule with hand-set neutral charges in a 6 Å cell, as the
    /// potential on atom 0 after the usual near-pair subtraction:
    ///
    /// | cell | phased kernel | `pbc::ewald` | direct sum, R = 100 / 200 / 400 / 800 Bohr |
    /// |---|---|---|---|
    /// | 3-D | −0.093785 | −0.093785 | conditionally convergent; no limit over a sphere |
    /// | slab | **−0.0246** | **−8.1040** | −0.345 / −0.526 / −0.106 / −0.205 |
    /// | wire | −0.003837 | −0.003837 | −0.003495 / −0.003757 / −0.003818 / −0.003833 |
    ///
    /// The wire row is the control: three independent constructions to four figures. The 3-D
    /// row agrees to nine. The slab row does not, and the direct sum — noisy, because a
    /// spherical cutoff on a 2-D lattice with a dipole converges conditionally and by shape —
    /// is nonetheless unambiguously of order `0.1`, not `8`.
    ///
    /// So the disagreement is in **`pbc::ewald`'s slab branch**, which is what
    /// `pbc::fock::long_range_potential` feeds to the Fock diagonal of every 2-D cell. That is
    /// a defect in the periodic SCF, not in the perturbation theory, and it is out of this
    /// release's scope; it is recorded here because this is where it surfaced and because the
    /// evidence is cheaper to keep than to re-derive.
    #[test]
    #[ignore = "diagnostic: records a disagreement in pbc::ewald's slab branch"]
    fn diagnostic_slab_potential_by_direct_summation() {
        use crate::constants::PM6_EV;
        let ang = 1.0 / crate::constants::PM6_A0;
        let params = Pm6Parameters::standard().unwrap();
        let settings = crate::repulsion::PeriodicElectrostatics::default();
        let mol = Molecule::from_xyz_str(
            "3\npolar\nO 0.00 0.00 0.00\nH 0.96 0.12 0.00\nH -0.24 0.93 0.31\n",
            0.0,
        )
        .unwrap();
        let charges = [0.7_f64, -0.5, -0.2];
        let nat = mol.atoms.len();
        let positions: Vec<Vec3> = mol.atoms.iter().map(|a| a.position).collect();

        for (label, cell) in [
            ("3-D ", Cell::cubic(6.0 * ang)),
            ("slab", Cell::cubic(6.0 * ang).with_pbc([true, true, false])),
            (
                "wire",
                Cell::cubic(6.0 * ang).with_pbc([true, false, false]),
            ),
        ] {
            let pairs = crate::pbc::hamiltonian::PeriodicPairs::build(
                &mol,
                &params,
                Some(&cell),
                crate::pbc::hamiltonian::DEFAULT_INTEGRAL_CUTOFF,
            )
            .unwrap();
            let ch = monopole_channel(&mol, &cell, &pairs, &charges, [0.0; 3], &settings).unwrap();
            let kernel: f64 = (0..nat).map(|b| ch.coupling(0, b)[0] * charges[b]).sum();

            let ew = crate::pbc::ewald(
                &positions,
                &charges,
                &cell,
                &settings.ewald,
                settings.charged,
            )
            .unwrap();
            let mut ewald = ew.potential[0] * PM6_EV;
            for pair in &pairs.pairs {
                if pair.r <= 0.0 {
                    continue;
                }
                let inv = PM6_EV / pair.r;
                if pair.a == 0 {
                    ewald -= charges[pair.b] * inv;
                }
                if pair.b == 0 {
                    ewald -= charges[pair.a] * inv;
                }
            }

            eprint!("{label}  kernel {kernel:12.6}  ewald {ewald:12.6}  direct:");
            for radius in [100.0_f64, 200.0, 400.0, 800.0] {
                let mut acc = 0.0;
                for t in &cell.image_shifts(radius) {
                    let shift = cell.translation(*t);
                    for b in 0..nat {
                        let v = positions[b] + shift - positions[0];
                        let r = v.norm();
                        if r < 1.0e-12 || r > radius {
                            continue;
                        }
                        acc += charges[b] * PM6_EV / r;
                    }
                }
                // The same near-pair subtraction, so this is comparable to both.
                for pair in &pairs.pairs {
                    if pair.r <= 0.0 {
                        continue;
                    }
                    let inv = PM6_EV / pair.r;
                    if pair.a == 0 {
                        acc -= charges[pair.b] * inv;
                    }
                    if pair.b == 0 {
                        acc -= charges[pair.a] * inv;
                    }
                }
                eprint!("  R={radius:.0}: {acc:11.6}");
            }
            eprintln!();
        }
    }

    /// The bare perturbation at `q = 0` against a **finite difference of the Fock builder**.
    ///
    /// `the_bare_perturbation_reduces_to_the_gamma_derivative_fock` compares it against the Γ
    /// Hessian's `skeleton_fock`, which reaches its derivatives through the same `pair_dual1`
    /// that this does — so the two agree by construction wherever `pair_dual1` is wrong, and a
    /// defect in the analytic pair derivatives is invisible to it. Its fixture is also an H–F
    /// chain, which has no d shell to get wrong.
    ///
    /// This differences `build_fock_blocks` itself, which is the SCF's own builder and shares no
    /// derivative code with the perturbation theory. The cells are rocksalt, where every bond lies
    /// along an axis: there the derivatives of the d shells were zero until 1.0.0, which split the
    /// 3-fold optical mode of NaCl by 1.30 cm⁻¹ and of SrTiO₃ by 44.8.
    #[test]
    fn the_bare_perturbation_matches_a_finite_difference_of_the_fock_builder() {
        let params = Pm6Parameters::standard().unwrap();
        let mut failures: Vec<(&str, f64, f64, f64)> = Vec::new();
        for (name, lattice, xyz) in [
            (
                "NaF ",
                4.63_f64,
                "2\nNaF\nNa 0.0 0.0 0.0\nF 2.315 2.315 2.315\n",
            ),
            (
                "NaCl",
                5.64_f64,
                "2\nNaCl\nNa 0.0 0.0 0.0\nCl 2.82 2.82 2.82\n",
            ),
            (
                "LiCl",
                5.14_f64,
                "2\nLiCl\nLi 0.0 0.0 0.0\nCl 2.57 2.57 2.57\n",
            ),
        ]
        .into_iter()
        .collect::<Vec<_>>()
        {
            let ang = 1.0 / crate::constants::PM6_A0;
            let a = lattice * ang;
            let mol = Molecule::from_xyz_str(xyz, 0.0).unwrap();
            let cell = Cell::new(
                Vec3::new(0.0, a / 2.0, a / 2.0),
                Vec3::new(a / 2.0, 0.0, a / 2.0),
                Vec3::new(a / 2.0, a / 2.0, 0.0),
            );
            let mut o = KpointOptions::new(KMesh::monkhorst_pack(&cell, [4, 4, 4], true));
            o.allow_undersampled_cell = true;
            o.scf = crate::scf::Pm6Options {
                max_scf: 600,
                ..Default::default()
            };

            let basis = Basis::build(&mol, &params).unwrap();
            let pairs = crate::pbc::hamiltonian::PeriodicPairs::build(
                &mol,
                &params,
                Some(&cell),
                o.integral_cutoff,
            )
            .unwrap();
            let core = build_core_blocks(&mol, &basis, &params, &cell, &pairs).unwrap();
            let translations = full_translations(&core);
            let scf = run_pm6_kpoints(&mol, &params, &cell, &o).unwrap();

            // Half the total density in the spin slot, which is the closed-shell convention both
            // sides use.
            let mut half = scf.density_blocks.clone();
            for v in half.h0.as_mut_slice() {
                *v *= 0.5;
            }
            for (_, m) in half.ht.iter_mut() {
                for v in m.as_mut_slice() {
                    *v *= 0.5;
                }
            }
            let reference = crate::pbc::hessian::frozen_density_fock_derivatives(
                &mol, &params, &basis, &cell, &o, &scf, &half, 1.0e-4,
            )
            .unwrap();

            let monopole = monopole_channel(
                &mol,
                &cell,
                &pairs,
                &scf.charges,
                [0.0; 3],
                &o.electrostatics,
            );
            let bare = bare_perturbation(
                &mol,
                &params,
                &basis,
                &cell,
                &pairs,
                &scf.density_blocks,
                &scf.density_blocks,
                0.5,
                [0.0; 3],
                &translations,
                monopole.as_ref(),
            )
            .unwrap();

            assert_eq!(bare.len(), reference.len());
            let (mut worst, mut scale, mut where_) = (0.0_f64, 0.0_f64, (0usize, 0usize, 0usize));
            for (j, (got, want)) in bare.iter().zip(&reference).enumerate() {
                // `Σ_T` on both sides: the reference stores the half translation set with
                // `H(−T) = H(T)ᵀ`, so its Γ sum is `h0 + Σ_{T>0}(H(T) + H(T)ᵀ)`.
                let summed = got.summed_real();
                let mut ref_sum = want.h0.clone();
                for (_, m) in &want.ht {
                    for i in 0..basis.nao {
                        for k in 0..basis.nao {
                            ref_sum[(i, k)] += m[(i, k)] + m[(k, i)];
                        }
                    }
                }
                for i in 0..basis.nao {
                    for k in 0..basis.nao {
                        scale = scale.max(ref_sum[(i, k)].abs());
                        let d = (summed[(i, k)] - ref_sum[(i, k)]).abs();
                        if d > worst {
                            worst = d;
                            where_ = (j, i, k);
                        }
                    }
                }
            }
            let (j, i, k) = where_;
            eprintln!(
            "{name}: bare perturbation vs finite differences: {worst:.3e} of {scale:.3e} eV/Bohr, \
             worst at dof {j}, AO ({i}, {k})"
        );
            // Collected rather than asserted per row, so one run prints the whole table.
            failures.push((name, worst, scale, worst / scale.max(1.0)));
        }
        eprintln!("--- relative disagreement, worst first ---");
        failures.sort_by(|a, b| b.3.total_cmp(&a.3));
        for (name, worst, scale, rel) in &failures {
            eprintln!("  {name}  {worst:.3e} of {scale:.3e}  ({rel:.2e} relative)");
        }
        let bad: Vec<&str> = failures
            .iter()
            // 1e-4 step central differences on a quantity of size `scale`.
            .filter(|(_, worst, scale, _)| *worst >= 2.0e-5 * scale.max(1.0))
            .map(|(n, _, _, _)| *n)
            .collect();
        assert!(
            bad.is_empty(),
            "the bare perturbation differs from a finite difference of the Fock builder on: {}",
            bad.join(", ")
        );
    }

    /// At `q = 0`, `long_range_q` must be the second derivative of the long-range monopole
    /// energy — sign, scale and all.
    ///
    /// The reference is central differences of the **Ewald force** at frozen charges, minus the
    /// near pairs the short-range integrals carry, which is the same quantity
    /// `pbc::fock::long_range_potential` subtracts and has nothing in common with the phased
    /// kernel's code path. Nothing pinned this before 0.2.6: the existing tests check the
    /// *row sums* (an acoustic sum rule, which any overall sign satisfies), the *rate* at which
    /// the kernel opens as `q → 0`, and the *size* of the term when it is switched off. All
    /// three pass on a matrix with the wrong sign, and the matrix did have the wrong sign —
    /// `∂²/∂R_a∂R_b v(R_b − R_a)` carries one factor of `−1` from the chain rule, and the sum
    /// was written without it. On a LiH rocksalt cell that is 0.55 eV/Bohr², applied twice over.
    #[test]
    fn the_long_range_force_constants_match_finite_differences_of_the_ewald_force() {
        use crate::constants::PM6_EV;
        let ang = 1.0 / crate::constants::PM6_A0;
        let params = Pm6Parameters::standard().unwrap();
        let settings = crate::repulsion::PeriodicElectrostatics::default();
        let a = 4.08 * ang;
        let mol =
            Molecule::from_xyz_str("2\nLiH rocksalt\nLi 0.0 0.0 0.0\nH 2.04 2.04 2.04\n", 0.0)
                .unwrap();
        let cell = Cell::new(
            Vec3::new(0.0, a / 2.0, a / 2.0),
            Vec3::new(a / 2.0, 0.0, a / 2.0),
            Vec3::new(a / 2.0, a / 2.0, 0.0),
        );
        // Hand-set and frozen: this term is the *frozen-charge* second derivative, so the
        // charges must not be allowed to respond.
        let charges = [0.62_f64, -0.62];
        let nat = mol.atoms.len();
        let cutoff = crate::pbc::hamiltonian::DEFAULT_INTEGRAL_CUTOFF;
        let pairs =
            crate::pbc::hamiltonian::PeriodicPairs::build(&mol, &params, Some(&cell), cutoff)
                .unwrap();
        let lr = long_range_q(&mol, &cell, &pairs, &charges, [0.0; 3], &settings).unwrap();

        // `−∂E/∂R` for the Ewald monopole energy minus the near pairs, at frozen charges.
        let force = |m: &Molecule| -> Vec<Vec3> {
            let positions: Vec<Vec3> = m.atoms.iter().map(|at| at.position).collect();
            let ew = crate::pbc::ewald(
                &positions,
                &charges,
                &cell,
                &settings.ewald,
                settings.charged,
            )
            .unwrap();
            let mut g: Vec<Vec3> = ew.gradient.iter().map(|v| *v * PM6_EV).collect();
            let pr = crate::pbc::hamiltonian::PeriodicPairs::build(m, &params, Some(&cell), cutoff)
                .unwrap();
            for pair in &pr.pairs {
                if pair.r <= 0.0 {
                    continue;
                }
                let d = positions[pair.b] - positions[pair.a]
                    + Vec3::new(pair.shift[0], pair.shift[1], pair.shift[2]);
                let qq = charges[pair.a] * charges[pair.b];
                // `∇_{R_a} (q_a q_b / r) = +q_a q_b d / r³`; remove it from both ends.
                let t = d * (qq * PM6_EV / (pair.r * pair.r * pair.r));
                g[pair.a] -= t;
                g[pair.b] += t;
            }
            g
        };

        let step = 1.0e-4;
        let mut worst = 0.0_f64;
        let mut scale = 0.0_f64;
        for c in 0..nat {
            for axis in 0..3 {
                let mut sides = Vec::with_capacity(2);
                for sign in [1.0_f64, -1.0] {
                    let mut m = mol.clone();
                    let p = &mut m.atoms[c].position;
                    match axis {
                        0 => p.x += sign * step,
                        1 => p.y += sign * step,
                        _ => p.z += sign * step,
                    }
                    sides.push(force(&m));
                }
                for (d, (plus, minus)) in sides[0].iter().zip(&sides[1]).enumerate() {
                    let diff = (*plus - *minus) * (1.0 / (2.0 * step));
                    for (i, want) in [diff.x, diff.y, diff.z].into_iter().enumerate() {
                        let (re, im) = lr.get(3 * d + i, 3 * c + axis);
                        assert!(im.abs() < 1.0e-10, "q = 0 must be real, got {im:.3e}");
                        worst = worst.max((re - want).abs());
                        scale = scale.max(want.abs());
                    }
                }
            }
        }
        eprintln!("long-range Hessian vs finite differences: {worst:.3e} of {scale:.3e} eV/Bohr²");
        assert!(
            scale > 0.1,
            "the reference is {scale:.3e} eV/Bohr², too small for this test to mean anything"
        );
        assert!(
            worst < 1.0e-4 * scale.max(1.0),
            "long_range_q disagrees with finite differences of the Ewald force by \
             {worst:.3e} eV/Bohr² on a term of size {scale:.3e}"
        );
    }

    /// At `q = 0` the phased monopole channel must be the ordinary periodic electrostatics.
    ///
    /// The two quantities in [`MonopoleChannel`] are new code — a phased Ewald *potential* and
    /// its *gradient*, in three dimensionalities — and the zone centre is where each has an
    /// independent reference that is already pinned by finite differences:
    ///
    /// * `M_ab(0)` against a direct Ewald evaluation with a unit probe charge on `b`, which is
    ///   exactly how `pbc::hessian::monopole_coupling` builds the analytic path's copy.
    ///   Contracted against a **neutral** test vector, because a wire's potential is only
    ///   defined up to an additive constant and the two constructions need not choose the same
    ///   one — that constant cancels in the only contraction either is ever used in.
    /// * `∂φ_a/∂R_c` against central differences of `pbc::fock::long_range_potential` itself.
    ///
    /// Run for a 3-D cell, a slab and a wire, because the reciprocal half is written three
    /// times and a sign that is wrong in one of them is invisible in the others.
    ///
    /// The slab case is what found the missing site potentials in `pbc::ewald`'s 2-D branch:
    /// the two constructions disagreed by 8 eV, a direct lattice sum sided with this one, and
    /// `recip_2d` turned out never to have written `potential` at all. Both are now the same
    /// number, which is a stronger statement than either alone —
    /// `diagnostic_slab_potential_by_direct_summation` keeps the third opinion that decided it.
    #[test]
    fn the_monopole_channel_reduces_to_the_unphased_electrostatics_at_gamma() {
        use crate::constants::PM6_EV;
        let ang = 1.0 / crate::constants::PM6_A0;
        let params = Pm6Parameters::standard().unwrap();
        let settings = crate::repulsion::PeriodicElectrostatics::default();
        // Polar and off-centre, so no component of either quantity is zero by symmetry.
        let mol = Molecule::from_xyz_str(
            "3\npolar\nO 0.00 0.00 0.00\nH 0.96 0.12 0.00\nH -0.24 0.93 0.31\n",
            0.0,
        )
        .unwrap();
        let charges = [-0.62_f64, 0.35, 0.27];
        let probe_vector = [0.7_f64, -0.5, -0.2]; // neutral, as a response density is
        let nat = mol.atoms.len();

        let base = Cell::cubic(6.0 * ang);
        for (label, cell) in [
            ("3-D", base),
            ("slab", Cell::cubic(6.0 * ang).with_pbc([true, true, false])),
            (
                "wire",
                Cell::cubic(6.0 * ang).with_pbc([true, false, false]),
            ),
        ] {
            let pairs = crate::pbc::hamiltonian::PeriodicPairs::build(
                &mol,
                &params,
                Some(&cell),
                crate::pbc::hamiltonian::DEFAULT_INTEGRAL_CUTOFF,
            )
            .unwrap();
            let ch = monopole_channel(&mol, &cell, &pairs, &charges, [0.0; 3], &settings)
                .expect("every periodic dimensionality has a monopole channel");

            // --- the coupling, against the Ewald potential of the same neutral charge set ---
            //
            // One evaluation with `probe_vector` as the charges, rather than `nat` evaluations
            // with a unit probe each. A unit probe is a *charged* cell, and the neutralising
            // background that then has to be added is a constant only in 3-D — on a slab it
            // depends on `z`, so it would not cancel in the contraction and the reference would
            // be measuring the background rather than the kernel. Contracting first keeps every
            // dimensionality neutral and convention-free, and is exactly the contraction the
            // kernel is used in.
            let positions: Vec<Vec3> = mol.atoms.iter().map(|a| a.position).collect();
            let ew = crate::pbc::ewald(
                &positions,
                &probe_vector,
                &cell,
                &settings.ewald,
                settings.charged,
            )
            .expect("a periodic cell has an Ewald sum");
            let mut reference: Vec<f64> = ew.potential.iter().map(|p| p * PM6_EV).collect();
            for pair in &pairs.pairs {
                if pair.r <= 0.0 {
                    continue;
                }
                let inv = PM6_EV / pair.r;
                reference[pair.a] -= probe_vector[pair.b] * inv;
                reference[pair.b] -= probe_vector[pair.a] * inv;
            }
            for (a, &want) in reference.iter().enumerate() {
                let mut got = 0.0;
                for (b, &t) in probe_vector.iter().enumerate() {
                    let c = ch.coupling(a, b);
                    assert!(
                        c[1].abs() < 1.0e-10,
                        "{label}: M[{a}][{b}] has an imaginary part {:.3e} at q = 0",
                        c[1]
                    );
                    got += c[0] * t;
                }
                assert!(
                    (got - want).abs() < 1.0e-6 * want.abs().max(1.0),
                    "{label}: the monopole coupling on atom {a} is {got:.9} eV, the direct \
                     Ewald construction gives {want:.9}"
                );
            }

            // --- the potential derivative, against central differences ----------------------
            let phi_at = |m: &Molecule| -> Vec<f64> {
                let pr = crate::pbc::hamiltonian::PeriodicPairs::build(
                    m,
                    &params,
                    Some(&cell),
                    crate::pbc::hamiltonian::DEFAULT_INTEGRAL_CUTOFF,
                )
                .unwrap();
                crate::pbc::fock::long_range_potential(m, &pr, &charges, &cell, &settings)
                    .expect("a periodic cell has a long-range potential")
            };
            let step = 1.0e-4;
            for c in 0..nat {
                for axis in 0..3 {
                    let mut sides = Vec::with_capacity(2);
                    for sign in [1.0_f64, -1.0] {
                        let mut m = mol.clone();
                        let p = &mut m.atoms[c].position;
                        match axis {
                            0 => p.x += sign * step,
                            1 => p.y += sign * step,
                            _ => p.z += sign * step,
                        }
                        sides.push(phi_at(&m));
                    }
                    for (a, (plus, minus)) in sides[0].iter().zip(&sides[1]).enumerate() {
                        let want = (plus - minus) / (2.0 * step);
                        let got = ch.potential_derivative(3 * c + axis, a);
                        assert!(
                            got[1].abs() < 1.0e-10,
                            "{label}: dphi[{c},{axis}][{a}] has an imaginary part at q = 0"
                        );
                        assert!(
                            (got[0] - want).abs() < 2.0e-5 * want.abs().max(1.0),
                            "{label}: d(phi_{a})/d(R_{c},{axis}) is {:.9} eV/Bohr analytically \
                             and {want:.9} by central differences of long_range_potential",
                            got[0]
                        );
                    }
                }
            }
        }
    }

    /// The long-range term's acoustic sum rule stays **finite** as `q → 0`.
    ///
    /// The Ewald kernel itself diverges at the zone centre — `4π/(Vq²)` in 3-D, `2π/(A|q|)` on
    /// a slab, `−2ln|q|` on a wire — so the question of whether that divergence survives into
    /// `D(q)` is a real one and the answer is not obvious by inspection. It does not: the
    /// contribution carries two factors of `q`, one from each end of `Σ_b Q_b e^{iq·d_ab}`
    /// vanishing with the cell's net charge, and the on-site block subtracts the `q = 0` kernel
    /// so the row sum is a *difference* of kernels rather than a kernel.
    ///
    /// The check is the scaling over eight decades rather than a bound at one `q`: a `1/q²`
    /// term with a small coefficient is invisible at `q = 0.1` and dominant at `q = 10⁻⁵`, and
    /// only a swept exponent can tell the two apart. `ASR · q²` is printed for the same reason —
    /// under a genuine `1/q²` it would be constant.
    #[test]
    fn the_long_range_acoustic_sum_rule_stays_finite_at_the_zone_centre() {
        let ang = 1.0 / crate::constants::PM6_A0;
        let cell = Cell::cubic(6.0 * ang);
        let mol = Molecule::from_xyz_str(
            "3\npolar\nO 0.00 0.00 0.00\nH 0.96 0.00 0.00\nH -0.24 0.93 0.00\n",
            0.0,
        )
        .unwrap();
        let settings = crate::repulsion::PeriodicElectrostatics::default();
        let params = Pm6Parameters::standard().unwrap();
        // A neutral set (Σ Q = 0) and a charged one, because charge conservation is exactly
        // what is supposed to supply the two factors of `q` that tame the `4π/(Vq²)` kernel.
        let slab = Cell::cubic(6.0 * ang).with_pbc([true, true, false]);
        let wire = Cell::cubic(6.0 * ang).with_pbc([true, false, false]);
        for (label, charges, geom, dir) in [
            (
                "3-D neutral",
                vec![-0.7_f64, 0.35, 0.35],
                cell,
                [0.31, -0.57, 0.19],
            ),
            (
                "3-D charged",
                vec![-0.7_f64, 0.35, 0.20],
                cell,
                [0.31, -0.57, 0.19],
            ),
            (
                "2-D slab   ",
                vec![-0.7_f64, 0.35, 0.35],
                slab,
                [0.31, -0.57, 0.0],
            ),
            (
                "1-D wire   ",
                vec![-0.7_f64, 0.35, 0.35],
                wire,
                [1.0, 0.0, 0.0],
            ),
        ] {
            let net: f64 = charges.iter().sum();
            eprintln!("--- {label}: sum Q = {net:.3} ---");
            let mut swept: Vec<(f64, f64)> = Vec::new();
            for scale in [1.0e-2_f64, 1.0e-4, 1.0e-6, 1.0e-8] {
                let q = [dir[0] * scale, dir[1] * scale, dir[2] * scale];
                let cell = geom;
                let pairs = crate::pbc::hamiltonian::PeriodicPairs::build(
                    &mol,
                    &params,
                    Some(&cell),
                    crate::pbc::hamiltonian::DEFAULT_INTEGRAL_CUTOFF,
                )
                .unwrap();
                let lr = long_range_q(&mol, &cell, &pairs, &charges, q, &settings).unwrap();
                // Row sums: Σ_b Φ_{aα,bβ}(q). Zero at q = 0 by construction; the question is
                // what it does on the way there.
                let nat = mol.atoms.len();
                let mut worst = 0.0_f64;
                for a in 0..nat {
                    for i in 0..3 {
                        for j in 0..3 {
                            let (mut re, mut im) = (0.0, 0.0);
                            for b in 0..nat {
                                let (r, m) = lr.get(3 * a + i, 3 * b + j);
                                re += r;
                                im += m;
                            }
                            worst = worst.max(re.hypot(im));
                        }
                    }
                }
                let qn = (q[0] * q[0] + q[1] * q[1] + q[2] * q[2]).sqrt();
                eprintln!(
                    "  |q_frac| {qn:.2e}: max row sum {worst:.6e}   x q^2 = {:.6e}",
                    worst * qn * qn
                );
                swept.push((qn, worst));
            }

            // `ASR · q²` must fall, not sit at a constant. Under a `C/q²` divergence it would
            // be flat; under any finite behaviour it decreases by `q²` per step.
            for w in swept.windows(2) {
                let (q0, a0) = w[0];
                let (q1, a1) = w[1];
                assert!(
                    a1 * q1 * q1 < 0.5 * a0 * q0 * q0,
                    "{label}: ASR·q² is not falling ({:.3e} → {:.3e}); that is the signature \
                     of a 1/q² divergence in the zone-centre kernel",
                    a0 * q0 * q0,
                    a1 * q1 * q1
                );
            }

            // And the sum rule itself must not grow as `q` shrinks.
            let (q_far, a_far) = swept[0];
            let (q_near, a_near) = *swept.last().unwrap();
            assert!(
                a_near <= a_far * 1.01,
                "{label}: the sum rule grows towards the zone centre, {a_far:.3e} at \
                 |q| {q_far:.1e} to {a_near:.3e} at |q| {q_near:.1e}"
            );

            if net.abs() < 1.0e-12 {
                // A neutral cell has `Σ_b Q_b = 0`, so the leading term is `O(q)` and the sum
                // rule closes. The exponent is fitted rather than bounded: "small at one `q`"
                // and "vanishing as `q → 0`" are different claims and only the second is the
                // one being made.
                let p = (a_near / a_far).ln() / (q_near / q_far).ln();
                eprintln!("  fitted exponent: ASR ~ q^{p:.3}");
                assert!(
                    p > 0.9,
                    "{label}: the sum rule closes only as q^{p:.2}; a neutral cell should give \
                     one clean power of q from charge conservation"
                );
            }
        }
    }

    /// A **slab** kernel closes at Γ, linearly in `|q|`.
    ///
    /// This is the assertion that must *not* be copied from the 3-D case. In 3-D the `G = 0`
    /// member tends to a finite direction-dependent `−(4π/V) q̂_a q̂_b e²` and the kernel genuinely
    /// opens; in 2-D the Parry prefactor carries `1/|K|` against an `f(z)` that tends to a
    /// constant, so the in-plane second derivative goes as
    ///
    /// ```text
    /// −(π/A) |q| q̂_a q̂_b f(z)  ⟶  0
    /// ```
    ///
    /// A slab has no LO–TO splitting. Mirroring the 3-D "it opens by this much" test into 2-D
    /// would assert false physics and would certify a wrong implementation as correct — so what
    /// is checked here is the *rate*: halving `|q|` must halve the opening.
    #[test]
    fn the_slab_kernel_closes_linearly_in_q() {
        let ang = 1.0 / crate::constants::PM6_A0;
        // Periodic in x and y, open along z.
        let cell = Cell::new(
            Vec3::new(6.0 * ang, 0.0, 0.0),
            Vec3::new(0.0, 6.0 * ang, 0.0),
            Vec3::new(0.0, 0.0, 40.0 * ang),
        )
        .with_pbc([true, true, false]);
        let d = [Vec3::new(1.7, 0.4, -0.9), Vec3::new(-2.6, 1.1, 1.3)];
        let params = crate::pbc::EwaldParams::default();
        let at_zero = phased_kernel_hessian(&cell, &d, [0.0, 0.0, 0.0], &params).unwrap();

        let dir = [0.6_f64, -0.8, 0.0];
        let mut previous: Option<(f64, f64)> = None;
        for scale in [4.0e-3_f64, 2.0e-3, 1.0e-3, 5.0e-4] {
            let q = [dir[0] * scale, dir[1] * scale, 0.0];
            let near = phased_kernel_hessian(&cell, &d, q, &params).unwrap();
            let mut opening = 0.0_f64;
            for (a, b) in near.iter().zip(&at_zero) {
                for i in 0..3 {
                    for j in 0..3 {
                        opening = opening.max((a[i][j][0] - b[i][j][0]).abs());
                    }
                }
            }
            if let Some((prev_scale, prev_opening)) = previous {
                let ratio = prev_opening / opening.max(1.0e-300);
                let expected = prev_scale / scale;
                eprintln!(
                    "  |q| {scale:.1e}: opening {opening:.6e}, ratio {ratio:.3} (linear would be \
                     {expected:.3})"
                );
                assert!(
                    (ratio - expected).abs() < 0.15 * expected,
                    "the slab opening should scale linearly in |q| — halving q gave a ratio of \
                     {ratio:.3} where {expected:.3} was expected"
                );
            }
            previous = Some((scale, opening));
        }
        // And it really does go to zero, rather than merely being small.
        assert!(
            previous.unwrap().1 < 1.0e-3,
            "the slab kernel should close at Gamma; it still differs by {:.3e} eV/Bohr^2",
            previous.unwrap().1
        );
    }

    /// A **wire** kernel closes at Γ faster than linearly — `q² ln(1/q)`.
    ///
    /// Weaker even than the slab's linear term: for a 1-D Coulomb kernel both the splitting and
    /// its slope vanish. So the check is that the opening falls by *more* than a factor of two
    /// when `|q|` is halved, which rules out both the 3-D constant (ratio 1) and the 2-D linear
    /// term (ratio 2), while `q² ln(1/q)` gives a ratio somewhat below 4.
    #[test]
    fn the_wire_kernel_closes_faster_than_linearly_in_q() {
        let ang = 1.0 / crate::constants::PM6_A0;
        let cell = Cell::new(
            Vec3::new(6.0 * ang, 0.0, 0.0),
            Vec3::new(0.0, 40.0 * ang, 0.0),
            Vec3::new(0.0, 0.0, 40.0 * ang),
        )
        .with_pbc([true, false, false]);
        let d = [Vec3::new(1.7, 0.4, -0.9), Vec3::new(-2.6, 1.1, 1.3)];
        let params = crate::pbc::EwaldParams::default();
        let at_zero = phased_kernel_hessian(&cell, &d, [0.0, 0.0, 0.0], &params).unwrap();

        let mut previous: Option<f64> = None;
        for scale in [8.0e-3_f64, 4.0e-3, 2.0e-3, 1.0e-3] {
            let near = phased_kernel_hessian(&cell, &d, [scale, 0.0, 0.0], &params).unwrap();
            let mut opening = 0.0_f64;
            for (a, b) in near.iter().zip(&at_zero) {
                for i in 0..3 {
                    for j in 0..3 {
                        opening = opening.max((a[i][j][0] - b[i][j][0]).abs());
                    }
                }
            }
            if let Some(prev) = previous {
                let ratio = prev / opening.max(1.0e-300);
                eprintln!("  |q| {scale:.1e}: opening {opening:.6e}, ratio {ratio:.3}");
                assert!(
                    ratio > 2.2,
                    "the wire opening fell by only {ratio:.3} when |q| halved; a constant would \
                     give 1 (a 3-D style LO-TO opening) and a linear term 2 (a slab), and a wire \
                     must decay faster than either"
                );
            }
            previous = Some(opening);
        }
        assert!(
            previous.unwrap() < 1.0e-4,
            "the wire kernel should close at Gamma; it still differs by {:.3e} eV/Bohr^2",
            previous.unwrap()
        );
    }

    /// `D(q)` must be Hermitian at every `q`, and `D(−q) = D(q)*`.
    ///
    /// Both follow from the phase table alone — no self-consistency involved — so they test the
    /// scatter independently of everything downstream. A phase attached with the wrong sign
    /// survives the `q = 0` checkpoints and dies here.
    #[test]
    fn the_skeleton_is_hermitian_and_conjugate_symmetric() {
        let params = Pm6Parameters::standard().unwrap();
        let (mol, cell) = hf_chain(20.0);
        let basis = Basis::build(&mol, &params).unwrap();
        let mut opts = KpointOptions::new(KMesh::monkhorst_pack(&cell, [1, 1, 1], true));
        opts.scf = crate::scf::Pm6Options::default();
        let scf = run_pm6_kpoints(&mol, &params, &cell, &opts).unwrap();
        let pairs = crate::pbc::hamiltonian::PeriodicPairs::build(
            &mol,
            &params,
            Some(&cell),
            opts.integral_cutoff,
        )
        .unwrap();
        let build = |q: [f64; 3]| {
            skeleton_q(
                &mol,
                &params,
                &basis,
                &cell,
                &pairs,
                &scf.density_blocks,
                &[&scf.density_blocks],
                0.5,
                q,
                opts.integral_cutoff,
            )
            .unwrap()
        };
        for qx in [0.1_f64, 0.25, 0.5, -0.37] {
            let plus = build([qx, 0.0, 0.0]);
            let minus = build([-qx, 0.0, 0.0]);
            let herm = plus.hermiticity_error();
            assert!(herm < 1.0e-10, "q = {qx}: not Hermitian, {herm:.3e}");
            let n = plus.n;
            let mut worst = 0.0_f64;
            for i in 0..n {
                for j in 0..n {
                    let (ar, ai) = plus.get(i, j);
                    let (br, bi) = minus.get(i, j);
                    worst = worst.max((ar - br).abs()).max((ai + bi).abs());
                }
            }
            assert!(
                worst < 1.0e-10,
                "q = {qx}: D(-q) != conj(D(q)), {worst:.3e}"
            );
        }
    }

    /// Repeated runs in one process must be **bit-identical**.
    ///
    /// Two things here could quietly stop being deterministic. The `3N` response solves run in
    /// parallel, so their columns must be merged in a fixed order rather than as they finish;
    /// and the sparse bare perturbation accumulates into a `HashMap`, whose iteration order is
    /// seeded per process and per run. Both are handled — the columns are collected in `jp`
    /// order and the entries sorted before use — and this is what says so.
    ///
    /// Not a hypothetical failure: an unordered accumulator is exactly how a phonon spectrum
    /// comes to differ by hundreds of cm⁻¹ between identical calls in one process.
    #[test]
    fn repeated_runs_are_bit_identical() {
        let params = Pm6Parameters::standard().unwrap();
        let (mol, cell) = h2_chain(5.0);
        let mut opts = KpointOptions::new(KMesh::monkhorst_pack(&cell, [4, 1, 1], true));
        opts.scf.variant = crate::corrections::Variant::Pm6D3H4X;

        let run = || {
            dynamical_matrix_dfpt(
                &mol,
                &params,
                &cell,
                &opts,
                [0.25, 0.0, 0.0],
                &DfptOptions::default(),
            )
            .unwrap()
        };
        let reference = run();
        let n = reference.force_constants.n;
        for attempt in 1..4 {
            let again = run();
            for i in 0..n {
                for j in 0..n {
                    let (r0, i0) = reference.force_constants.get(i, j);
                    let (r1, i1) = again.force_constants.get(i, j);
                    assert!(
                        r0.to_bits() == r1.to_bits() && i0.to_bits() == i1.to_bits(),
                        "run {attempt} differs at ({i}, {j}): {r0:?}+{i0:?}i vs {r1:?}+{i1:?}i"
                    );
                }
            }
            assert_eq!(reference.bare_nonzeros, again.bare_nonzeros);
        }
    }

    /// The bare perturbation is sparse, and stays sparse as the cell grows.
    ///
    /// The claim the sparse form rests on is that displacing one atom touches `O(1)` blocks of
    /// the Hamiltonian, so `nnz` grows as `N` while the dense `N_t · nao²` grows as `N²`. That
    /// is a statement about scaling, so it is measured at two sizes rather than asserted at
    /// one: a single ratio could be a coincidence of the fixture.
    ///
    /// Both the contraction's `O(N³)` instead of `O(N⁴·N_t)` and the `O(N²)` instead of
    /// `O(N³·N_t)` resident memory follow from this ratio, which is why the counters are on
    /// the result where a caller can check them.
    #[test]
    fn the_bare_perturbation_is_sparse_and_stays_sparse() {
        let params = Pm6Parameters::standard().unwrap();
        let ang = 1.0 / crate::constants::PM6_A0;
        let mut measured = Vec::new();
        for units in [2_usize, 4] {
            // `units` H₂ molecules strung along x, 2.5 Å apart, in a cell that grows with them
            // so the density per unit length is fixed — otherwise the comparison would be
            // about the cell rather than about the atom count.
            let mut xyz = format!("{}\nchain\n", 2 * units);
            for u in 0..units {
                let x = 2.5 * u as f64;
                xyz.push_str(&format!(
                    "H {:.3} 0.00 0.00\nH {:.3} 0.00 0.00\n",
                    x,
                    x + 0.74
                ));
            }
            let mol = Molecule::from_xyz_str(&xyz, 0.0).unwrap();
            let cell = Cell::orthorhombic(2.5 * units as f64 * ang, 400.0, 400.0)
                .with_pbc([true, false, false]);
            let mut opts = KpointOptions::new(KMesh::monkhorst_pack(&cell, [2, 1, 1], true));
            // This measures how the *sparsity* of the bare perturbation scales with atom count.
            // That is a structural property of the pair list, not of the zone sampling, so the
            // mesh is deliberately coarse and stays fixed as the chain grows.
            opts.allow_undersampled_cell = true;
            let out = dynamical_matrix_dfpt(
                &mol,
                &params,
                &cell,
                &opts,
                [0.0; 3],
                &DfptOptions::default(),
            )
            .unwrap();
            eprintln!(
                "{:2} atoms: nnz {:6}  dense {:9}  ratio {:.1}x",
                mol.atoms.len(),
                out.bare_nonzeros,
                out.bare_dense_elements,
                out.bare_dense_elements as f64 / out.bare_nonzeros as f64
            );
            measured.push((
                mol.atoms.len() as f64,
                out.bare_nonzeros,
                out.bare_dense_elements,
            ));
        }

        let (n0, nnz0, dense0) = measured[0];
        let (n1, nnz1, dense1) = measured[1];
        assert!(
            nnz0 > 0 && nnz1 > 0,
            "a sparse perturbation with no entries is a bug"
        );
        assert!(
            nnz1 < dense1,
            "the sparse form holds {nnz1} entries against a dense {dense1}, so it saves nothing"
        );
        // Exponents in the atom count. `nnz` should be near-linear, the dense count clearly
        // superlinear; the bounds are loose because this is a shape check, not a fit.
        let ratio = (n1 / n0).ln();
        let p_nnz = ((nnz1 as f64) / (nnz0 as f64)).ln() / ratio;
        let p_dense = ((dense1 as f64) / (dense0 as f64)).ln() / ratio;
        eprintln!("exponents in N: nnz ~ N^{p_nnz:.2}, dense ~ N^{p_dense:.2}");
        assert!(
            p_nnz < p_dense - 0.5,
            "nnz grows as N^{p_nnz:.2} against a dense N^{p_dense:.2}; the sparsity is not \
             buying an order"
        );
    }

    /// At `q = 0` the phased correction must be the matrix the `q = 0` routine builds.
    ///
    /// The checkpoint the whole rewrite rests on, and the direct analogue of
    /// `the_q_zero_skeleton_reproduces_the_gamma_skeleton`: every phase is one at the zone
    /// centre, so the localised terms and the phased dispersion, summed, must reproduce
    /// `correction_hessian_opts` — a routine already validated against finite differences and
    /// against MOPAC.
    #[test]
    fn the_phased_correction_reduces_to_the_gamma_correction() {
        let params = Pm6Parameters::standard().unwrap();
        let (mol, cell) = h2_chain(20.0);
        for variant in [
            crate::corrections::Variant::Pm6D3,
            crate::corrections::Variant::Pm6D3H4,
            crate::corrections::Variant::Pm6D3H4X,
        ] {
            let mut opts = KpointOptions::new(KMesh::monkhorst_pack(&cell, [2, 1, 1], true));
            opts.scf.variant = variant;
            let ctx = DfptContext::prepare(&mol, &params, &cell, &opts).unwrap();
            let corr = ctx
                .correction
                .as_ref()
                .expect("a corrected variant has one");
            let (re, im) = corr.at_q(&cell, [0.0, 0.0, 0.0], mol.atoms.len());

            let mut corr_opts = opts.scf.correction_options();
            corr_opts.cell = Some(cell);
            let want = crate::hessian::correction_hessian_opts(&mol, corr_opts);

            let worst = want
                .as_slice()
                .iter()
                .zip(re.as_slice())
                .fold(0.0_f64, |m, (a, b)| m.max((a - b).abs()));
            let imag = im.as_slice().iter().fold(0.0_f64, |m, x| m.max(x.abs()));
            let scale = want.as_slice().iter().fold(0.0_f64, |m, x| m.max(x.abs()));
            eprintln!(
                "{variant:?}: |phased(q=0) - gamma| = {worst:.3e}, imaginary {imag:.3e}, \
                 scale {scale:.3e}"
            );
            assert!(
                scale > 1.0e-9,
                "{variant:?}: the correction is identically zero here"
            );
            assert!(
                worst < 1.0e-9 * scale.max(1.0),
                "{variant:?}: phased correction at q = 0 differs from the gamma one by {worst:.3e}"
            );
            assert!(
                imag < 1.0e-12,
                "{variant:?}: q = 0 must be real, saw {imag:.3e}"
            );
        }
    }

    /// The primitive correction at `q = 0` and `q = ½` must fold onto the supercell's.
    ///
    /// A `2×1×1` supercell at Γ is the primitive cell at `q = 0` and `q = ½` together, so for
    /// every pair of home atoms
    ///
    /// ```text
    /// Φ(q=0)[a,b] = Φ_sc[a, b] + Φ_sc[a, b']      Φ(q=½)[a,b] = Φ_sc[a, b] − Φ_sc[a, b']
    /// ```
    ///
    /// with `b'` the second copy of `b`. This isolates the correction from the electronic part
    /// and from the eigensolver: it compares matrices, so a disagreement says which block is
    /// wrong rather than only that some frequency moved.
    #[test]
    fn the_correction_folds_onto_the_supercell() {
        let params = Pm6Parameters::standard().unwrap();
        let (mol, cell) = h2_chain(20.0);
        let nat = mol.atoms.len();
        for variant in [
            crate::corrections::Variant::Pm6D3,
            crate::corrections::Variant::Pm6D3H4X,
        ] {
            let mut opts = KpointOptions::new(KMesh::monkhorst_pack(&cell, [2, 1, 1], true));
            opts.scf.variant = variant;
            let ctx = DfptContext::prepare(&mol, &params, &cell, &opts).unwrap();
            let corr = ctx.correction.as_ref().unwrap();
            let (re0, _) = corr.at_q(&cell, [0.0, 0.0, 0.0], nat);
            let (reh, _) = corr.at_q(&cell, [0.5, 0.0, 0.0], nat);

            let (sc_mol, sc_cell, _) = crate::pbc::phonon::build_supercell(&mol, &cell, [2, 1, 1]);
            let mut sc_corr_opts = opts.scf.correction_options();
            sc_corr_opts.cell = Some(sc_cell);
            let hsc = crate::hessian::correction_hessian_opts(&sc_mol, sc_corr_opts);

            let (mut worst0, mut worsth) = (0.0_f64, 0.0_f64);
            for a in 0..3 * nat {
                for b in 0..3 * nat {
                    let same = hsc[(a, b)];
                    let other = hsc[(a, b + 3 * nat)];
                    worst0 = worst0.max((re0[(a, b)] - (same + other)).abs());
                    worsth = worsth.max((reh[(a, b)] - (same - other)).abs());
                }
            }
            let scale = re0.as_slice().iter().fold(0.0_f64, |m, x| m.max(x.abs()));
            eprintln!(
                "{variant:?}: fold error q=0 {worst0:.3e}, q=1/2 {worsth:.3e} (scale {scale:.3e})"
            );
            assert!(
                worst0 < 1.0e-9 * scale.max(1.0) && worsth < 1.0e-9 * scale.max(1.0),
                "{variant:?}: the correction does not fold onto the supercell"
            );
        }
    }

    /// The classical corrections must be Fourier-transformed like everything else.
    ///
    /// This is the test the correction phase bug survived for want of. Every DFPT test used
    /// `Variant::Pm6`, for which the correction is identically zero, so the branch that adds it
    /// was never executed at all -- and what it added was the `q = 0` lattice sum `Sum_T
    /// Phi(T)`, at every `q`, where the answer is `Sum_T e^{iq.T} Phi(T)`.
    ///
    /// The check is the same one the module exists to pass, run with a correction switched on:
    /// a `2x1x1` supercell at Gamma carries exactly the primitive cell's `q = 0` and `q = 1/2`
    /// modes, so the union of the two DFPT spectra must be the supercell's spectrum. The
    /// supercell route builds its correction Hessian directly over the doubled cell, so it has
    /// no phase convention to share with the primitive-cell route and cannot agree by making
    /// the same mistake.
    #[test]
    fn a_corrected_variant_reproduces_the_supercell_at_a_commensurate_wavevector() {
        let params = Pm6Parameters::standard().unwrap();
        let (mol, cell) = h2_chain(20.0);

        for variant in [
            crate::corrections::Variant::Pm6D3,
            crate::corrections::Variant::Pm6D3H4X,
        ] {
            let scf = crate::scf::Pm6Options {
                variant,
                ..Default::default()
            };

            let mut mesh_opts = KpointOptions::new(KMesh::monkhorst_pack(&cell, [2, 1, 1], true));
            mesh_opts.scf = scf.clone();
            let mut from_dfpt: Vec<f64> = Vec::new();
            for q in [[0.0, 0.0, 0.0], [0.5, 0.0, 0.0]] {
                let out = dynamical_matrix_dfpt(
                    &mol,
                    &params,
                    &cell,
                    &mesh_opts,
                    q,
                    &DfptOptions::default(),
                )
                .unwrap();
                assert!(
                    out.converged,
                    "{variant:?} q = {q:?}: response did not converge"
                );
                from_dfpt.extend(out.frequencies_cm().unwrap());
            }

            let (sc_mol, sc_cell, _) = crate::pbc::phonon::build_supercell(&mol, &cell, [2, 1, 1]);
            let mut sc_opts = KpointOptions::new(KMesh::monkhorst_pack(&sc_cell, [1, 1, 1], true));
            sc_opts.scf = scf.clone();
            let sc =
                crate::pbc::hessian::kpoint_hessian(&sc_mol, &params, &sc_cell, &sc_opts).unwrap();
            let n = 3 * sc_mol.atoms.len();
            let masses: Vec<f64> = sc_mol
                .atoms
                .iter()
                .map(|a| crate::pbc::phonon::atomic_mass(&params, a.z).unwrap())
                .collect();
            let mut mw = Matrix::zeros(n, n);
            for i in 0..n {
                for j in 0..n {
                    mw[(i, j)] = sc.hessian[(i, j)] / (masses[i / 3].sqrt() * masses[j / 3].sqrt());
                }
            }
            let (vals, _) = crate::linalg::symmetric_eigen(&mw).unwrap();
            let mut from_supercell: Vec<f64> = vals
                .into_iter()
                .map(crate::pbc::phonon::eigenvalue_to_cm)
                .collect();

            from_dfpt.sort_by(|a, b| a.partial_cmp(b).unwrap());
            from_supercell.sort_by(|a, b| a.partial_cmp(b).unwrap());
            assert_eq!(from_dfpt.len(), from_supercell.len());
            let worst = from_dfpt
                .iter()
                .zip(&from_supercell)
                .fold(0.0_f64, |m, (a, b)| m.max((a - b).abs()));
            eprintln!("{variant:?}: worst |dnu| vs the 2x supercell = {worst:.4} cm^-1");
            eprintln!("  dfpt      {from_dfpt:?}");
            eprintln!("  supercell {from_supercell:?}");
            assert!(
                worst < 1.0,
                "{variant:?}: perturbation theory and the supercell disagree by {worst:.4} cm^-1"
            );
        }
    }

    /// The correction must actually reach `D(q)`, or the test above would pass on a variant
    /// whose correction happened to be negligible -- and the bug it guards would be invisible.
    ///
    /// Two things are asserted: switching the correction on moves the zone-boundary spectrum,
    /// and the *phase* moves it too. The second is the one that matters: an implementation that
    /// added the `q = 0` correction matrix at every `q` would pass the first and fail this.
    #[test]
    fn the_correction_phase_changes_the_zone_boundary_spectrum() {
        let params = Pm6Parameters::standard().unwrap();
        // A **short** repeat, deliberately. At the 20 Å spacing the other tests use, the
        // classical terms barely reach the neighbouring cell — the phase moves the correction
        // by 9e-8 eV/Bohr², which is true and useless as a test. Bringing the cells to 5 Å is
        // what gives the inter-cell coupling something to be wrong about.
        let (mol, cell) = h2_chain(5.0);
        let q_half = [0.5, 0.0, 0.0];

        let spectrum = |variant| {
            let scf = crate::scf::Pm6Options {
                variant,
                ..Default::default()
            };
            let mut opts = KpointOptions::new(KMesh::monkhorst_pack(&cell, [4, 1, 1], true));
            opts.scf = scf;
            dynamical_matrix_dfpt(&mol, &params, &cell, &opts, q_half, &DfptOptions::default())
                .unwrap()
                .frequencies_cm()
                .unwrap()
        };
        let plain = spectrum(crate::corrections::Variant::Pm6);
        let corrected = spectrum(crate::corrections::Variant::Pm6D3H4X);
        let moved = plain
            .iter()
            .zip(&corrected)
            .fold(0.0_f64, |m, (a, b)| m.max((a - b).abs()));
        eprintln!("the correction moves the q = 1/2 spectrum by {moved:.4} cm^-1");
        assert!(
            moved > 1.0e-3,
            "the correction does not reach D(q) at all, so this fixture proves nothing"
        );

        // What the unphased code would have produced: the q = 0 correction, added at q = 1/2.
        let mut ctx_opts = KpointOptions::new(KMesh::monkhorst_pack(&cell, [4, 1, 1], true));
        ctx_opts.scf.variant = crate::corrections::Variant::Pm6D3H4X;
        let ctx = DfptContext::prepare(&mol, &params, &cell, &ctx_opts).unwrap();
        let corr = ctx
            .correction
            .as_ref()
            .expect("a corrected variant has one");
        let nat = mol.atoms.len();
        let (re_gamma, _) = corr.at_q(&cell, [0.0, 0.0, 0.0], nat);
        let (re_half, im_half) = corr.at_q(&cell, q_half, nat);
        let gap = re_gamma
            .as_slice()
            .iter()
            .zip(re_half.as_slice())
            .fold(0.0_f64, |m, (a, b)| m.max((a - b).abs()))
            .max(
                im_half
                    .as_slice()
                    .iter()
                    .fold(0.0, |m: f64, x| m.max(x.abs())),
            );
        eprintln!("the q = 0 and q = 1/2 correction matrices differ by {gap:.3e} eV/Bohr^2");
        assert!(
            gap > 1.0e-6,
            "the correction is the same matrix at both wavevectors, which is the defect"
        );
    }
}
