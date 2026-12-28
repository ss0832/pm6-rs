// SPDX-License-Identifier: GPL-3.0-or-later

//! Cutoff neighbour lists over atoms and their periodic images.
//!
//! One implementation serves three callers that would otherwise each grow their
//! own: the classical D3/H4/X corrections, the divide-and-conquer partitioning,
//! and the periodic Hamiltonian's `(a, b, T)` pair enumeration. A molecule is
//! the special case of a system with no cell, where the only translation is the
//! home cell — so molecular and periodic code paths stay identical rather than
//! being maintained twice.
//!
//! The list stores **topology only** (which pairs are in range, and the constant
//! lattice shift for each). Displacements are recomputed by the caller from its
//! own positions, which is what lets the same list drive an `f64` energy, a
//! [`Dual`](crate::dual::Dual) gradient and a [`Dual2`](crate::dual2::Dual2)
//! Hessian: the AD seeds live in the positions, never in the list.
//!
//! Construction is a cell (bucket) sort, so building the list is `O(N)` at fixed
//! density rather than the `O(N²)` of scanning every pair.

use crate::math::Vec3;
use crate::pbc::Cell;

/// One neighbour pair: atoms `i` and `j`, with `j` taken in the periodic image
/// displaced by `shift` (Bohr, zero for the home cell).
///
/// The displacement is `pos[j] + shift − pos[i]`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PairImage {
    pub i: usize,
    pub j: usize,
    /// Cartesian lattice translation applied to `j` (Bohr).
    pub shift: [f64; 3],
    /// Integer lattice image of `j`; `[0, 0, 0]` in the home cell.
    pub image: [i32; 3],
    /// Distance at build time (Bohr). A cached convenience — callers that
    /// differentiate must recompute it from their own scalar positions.
    pub r: f64,
}

impl PairImage {
    /// `true` when both atoms are in the home cell (the only case for a molecule).
    #[inline]
    pub fn is_home(&self) -> bool {
        self.image == [0, 0, 0]
    }
}

/// Lexicographic sign test used to keep one representative of each `±T` pair.
#[inline]
pub(crate) fn is_lexicographically_positive(t: [i32; 3]) -> bool {
    t > [0, 0, 0]
}

/// Neighbour pairs within a cutoff, built once and reused across evaluations.
#[derive(Clone, Debug)]
pub struct NeighborList {
    pairs: Vec<PairImage>,
    /// Index ranges into `pairs` grouped by `i`, so the neighbours of one atom
    /// can be walked without scanning the whole list.
    offsets: Vec<usize>,
    /// Adjacency in **both** directions, as `(partner, shift)` with the
    /// displacement `pos[partner] + shift − pos[atom]`, grouped by atom and
    /// indexed by [`adj_offsets`](Self::adj_offsets).
    ///
    /// Stored explicitly because `pairs` holds each unordered pair once: finding
    /// every neighbour of one atom from it alone means scanning the whole list,
    /// which turns an inner-loop lookup into `O(total pairs)`. The H4 scaling
    /// factors do exactly that lookup per triple, so this is the difference
    /// between linear and quadratic there.
    adjacency: Vec<(usize, [f64; 3])>,
    adj_offsets: Vec<usize>,
    cutoff: f64,
    natoms: usize,
    /// Two atoms in one place, if there are any: such a pair has no direction and is in no list.
    coincident: Option<(usize, usize)>,
}

/// A crystal that says which image pairs are in range, for another one that is close to it.
///
/// The energy has a step where a pair passes the cutoff. A finite difference magnifies it and a
/// line search cannot climb it, so both keep the pairs of one geometry.
#[derive(Clone, Debug)]
pub struct PairsOf {
    /// Bohr.
    pub positions: Vec<Vec3>,
    pub cell: Cell,
}

/// Atoms closer than this (Bohr) are one atom entered twice, not a pair.
pub(crate) const COINCIDENT: f64 = 1.0e-3;

impl NeighborList {
    /// Build the list of pairs within `cutoff` (Bohr).
    ///
    /// # Counting convention
    ///
    /// The list holds each **physical interaction exactly once**, so a sum over
    /// [`pairs`](Self::pairs) is the energy per cell with no factor of ½:
    ///
    /// - home cell (`T = 0`): unordered pairs with `i < j`;
    /// - image (`T ≠ 0`): every `(i, j)` — including `i == j`, an atom with its
    ///   own image, which is a real interaction in a small cell — but only for
    ///   lexicographically **positive** `T`.
    ///
    /// Halving the image set is what avoids double counting: `(i, j, T)` and
    /// `(j, i, −T)` describe the same interaction related by a lattice
    /// translation, and exactly one of `±T` is lexicographically positive. Note
    /// `(i, j, T)` and `(j, i, T)` are *both* kept — those are distinct.
    ///
    /// `cell` of `None` (or a cell with no periodic axis) restricts the search
    /// to the home cell, which is the molecular case.
    pub fn build(positions: &[Vec3], cell: Option<&Cell>, cutoff: f64) -> Self {
        Self::build_at(None, positions, cell, cutoff)
    }

    /// [`NeighborList::build`], holding the pairs that are in range in the crystal `at`, if given,
    /// with their distances in this one.
    pub(crate) fn build_at(
        at: Option<&PairsOf>,
        positions: &[Vec3],
        cell: Option<&Cell>,
        cutoff: f64,
    ) -> Self {
        let (moved, now) = (positions, cell);
        let (positions, cell) = match at {
            Some(p) => (&p.positions[..], Some(&p.cell)),
            None => (positions, cell),
        };
        let natoms = positions.len();
        let shifts: Vec<[i32; 3]> = match cell {
            Some(c) if c.dimensionality() > 0 => c.image_shifts_between(positions, cutoff),
            _ => vec![[0, 0, 0]],
        };
        let cut2 = cutoff * cutoff;

        let mut pairs = Vec::new();
        let mut coincident = None;
        let grid = Grid::build(positions, cutoff);
        for &image in &shifts {
            let home = image == [0, 0, 0];
            if !home && !is_lexicographically_positive(image) {
                continue;
            }
            let shift_vec = cell.map_or(Vec3::zero(), |c| c.translation(image));
            let shift_now = now.map_or(Vec3::zero(), |c| c.translation(image));
            let shift = [shift_now.x, shift_now.y, shift_now.z];
            for i in 0..natoms {
                grid.for_each_candidate(positions[i] - shift_vec, |j| {
                    if home && j <= i {
                        return;
                    }
                    let d = positions[j] + shift_vec - positions[i];
                    let r2 = d.norm2();
                    if r2 <= COINCIDENT * COINCIDENT {
                        coincident = Some((i, j));
                    }
                    if r2 > cut2 || r2 <= 0.0 {
                        return;
                    }
                    pairs.push(PairImage {
                        i,
                        j,
                        shift,
                        image,
                        r: (moved[j] + shift_now - moved[i]).norm2().sqrt(),
                    });
                });
            }
        }

        pairs.sort_unstable_by_key(|p| p.i);
        let mut offsets = vec![0usize; natoms + 1];
        for p in &pairs {
            offsets[p.i + 1] += 1;
        }
        for i in 0..natoms {
            offsets[i + 1] += offsets[i];
        }

        // Both-direction adjacency, counted first so it can be filled in place.
        let mut degree = vec![0usize; natoms];
        for p in &pairs {
            degree[p.i] += 1;
            degree[p.j] += 1;
        }
        let mut adj_offsets = vec![0usize; natoms + 1];
        for i in 0..natoms {
            adj_offsets[i + 1] = adj_offsets[i] + degree[i];
        }
        let mut cursor = adj_offsets.clone();
        let mut adjacency = vec![(0usize, [0.0f64; 3]); adj_offsets[natoms]];
        for p in &pairs {
            adjacency[cursor[p.i]] = (p.j, p.shift);
            cursor[p.i] += 1;
            // Stored the other way round: negate the shift.
            adjacency[cursor[p.j]] = (p.i, [-p.shift[0], -p.shift[1], -p.shift[2]]);
            cursor[p.j] += 1;
        }

        Self {
            pairs,
            offsets,
            adjacency,
            adj_offsets,
            cutoff,
            natoms,
            coincident,
        }
    }

    /// Every pair in the list.
    #[inline]
    pub fn pairs(&self) -> &[PairImage] {
        &self.pairs
    }

    /// A list holding only the pairs `keep` accepts, with its indices rebuilt.
    ///
    /// For dropping pairs a caller has *proved* cannot contribute, not for
    /// approximating. The analytic correction Hessian uses it: a mixed second
    /// derivative `∂²E/∂R_a∂R_b` only sees terms that depend on both `a` and
    /// `b`, and with a 94.87 Bohr dispersion cutoff almost none of them do —
    /// but walking the full list to compute zeros is what made that Hessian
    /// scale as `N^3.5`.
    pub fn filtered(&self, keep: impl Fn(&PairImage) -> bool) -> Self {
        let pairs: Vec<PairImage> = self.pairs.iter().filter(|p| keep(p)).copied().collect();
        Self::from_pairs(pairs, self.cutoff, self.natoms)
    }

    /// Rebuild the grouping indices for an arbitrary pair set.
    fn from_pairs(pairs: Vec<PairImage>, cutoff: f64, natoms: usize) -> Self {
        let mut offsets = vec![0usize; natoms + 1];
        for p in &pairs {
            offsets[p.i + 1] += 1;
        }
        for i in 0..natoms {
            offsets[i + 1] += offsets[i];
        }
        let mut degree = vec![0usize; natoms];
        for p in &pairs {
            degree[p.i] += 1;
            degree[p.j] += 1;
        }
        let mut adj_offsets = vec![0usize; natoms + 1];
        for i in 0..natoms {
            adj_offsets[i + 1] = adj_offsets[i] + degree[i];
        }
        let mut cursor = adj_offsets.clone();
        let mut adjacency = vec![(0usize, [0.0f64; 3]); adj_offsets[natoms]];
        for p in &pairs {
            adjacency[cursor[p.i]] = (p.j, p.shift);
            cursor[p.i] += 1;
            adjacency[cursor[p.j]] = (p.i, [-p.shift[0], -p.shift[1], -p.shift[2]]);
            cursor[p.j] += 1;
        }
        Self {
            pairs,
            offsets,
            adjacency,
            adj_offsets,
            cutoff,
            natoms,
            coincident: None,
        }
    }

    /// Pairs whose first atom is `i`. Because home-cell pairs are stored once
    /// with `i < j`, this is *not* the full neighbour set of `i` — use
    /// [`neighbors_of`](Self::neighbors_of) for that.
    #[inline]
    pub fn pairs_from(&self, i: usize) -> &[PairImage] {
        &self.pairs[self.offsets[i]..self.offsets[i + 1]]
    }

    /// Every atom within the cutoff of `i`, in either storage direction, as
    /// `(j, shift)` with the displacement `pos[j] + shift − pos[i]`.
    ///
    /// `O(degree)` — served from the prebuilt adjacency index, not by scanning
    /// the pair list.
    #[inline]
    pub fn neighbors_of(&self, i: usize) -> &[(usize, [f64; 3])] {
        &self.adjacency[self.adj_offsets[i]..self.adj_offsets[i + 1]]
    }

    #[inline]
    pub fn cutoff(&self) -> f64 {
        self.cutoff
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.pairs.len()
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.pairs.is_empty()
    }

    #[inline]
    /// Two atoms that sit in one place, counting periodic images.
    pub fn coincident(&self) -> Option<(usize, usize)> {
        self.coincident
    }

    pub fn natoms(&self) -> usize {
        self.natoms
    }
}

/// Uniform bucket grid over the home-cell positions.
///
/// Buckets are one cutoff wide, so every neighbour of a point lies in its own
/// bucket or one of the 26 adjacent ones. That makes the pair search `O(N)` at
/// fixed density instead of `O(N²)`.
struct Grid {
    /// Atom indices, bucketed.
    buckets: Vec<Vec<usize>>,
    origin: Vec3,
    inv_side: f64,
    dims: [i64; 3],
}

impl Grid {
    fn build(positions: &[Vec3], cutoff: f64) -> Self {
        if positions.is_empty() {
            return Self {
                buckets: vec![Vec::new()],
                origin: Vec3::zero(),
                inv_side: 1.0,
                dims: [1, 1, 1],
            };
        }
        let mut lo = positions[0];
        let mut hi = positions[0];
        for p in positions {
            lo = Vec3::new(lo.x.min(p.x), lo.y.min(p.y), lo.z.min(p.z));
            hi = Vec3::new(hi.x.max(p.x), hi.y.max(p.y), hi.z.max(p.z));
        }
        let span = hi - lo;
        // Buckets wider than the cutoff are as right as buckets of its size, so there are never
        // more than a few to an atom: neither a sparse geometry nor a cutoff of zero, which is
        // that of a term switched off, pays for millions of empty ones.
        let most = 2.0 * (positions.len() as f64).cbrt().ceil();
        let side = cutoff
            .max(span.x.max(span.y).max(span.z) / most)
            .max(1.0e-6);
        let along = |x: f64| (x / side).floor() as i64 + 1;
        let dims = [along(span.x), along(span.y), along(span.z)];
        let mut grid = Self {
            buckets: vec![Vec::new(); (dims[0] * dims[1] * dims[2]) as usize],
            origin: lo,
            inv_side: 1.0 / side,
            dims,
        };
        for (idx, p) in positions.iter().enumerate() {
            let c = grid.cell_of(*p);
            let k = grid.index(c);
            grid.buckets[k].push(idx);
        }
        grid
    }

    #[inline]
    fn cell_of(&self, p: Vec3) -> [i64; 3] {
        let d = p - self.origin;
        [
            ((d.x * self.inv_side).floor() as i64).clamp(0, self.dims[0] - 1),
            ((d.y * self.inv_side).floor() as i64).clamp(0, self.dims[1] - 1),
            ((d.z * self.inv_side).floor() as i64).clamp(0, self.dims[2] - 1),
        ]
    }

    #[inline]
    fn index(&self, c: [i64; 3]) -> usize {
        ((c[0] * self.dims[1] + c[1]) * self.dims[2] + c[2]) as usize
    }

    /// Call `f` for every atom in the buckets that can hold a neighbour of
    /// `probe` (the query point expressed in home-cell coordinates).
    fn for_each_candidate(&self, probe: Vec3, mut f: impl FnMut(usize)) {
        // Buckets are one cutoff wide, so a single ring around the probe's own
        // bucket covers every possible neighbour. The MAX_DIM clamp can only
        // make buckets *wider* than the cutoff, which keeps that true, and
        // `cell_of` clamps a probe lying outside the grid onto the border.
        const REACH: i64 = 1;
        let c = self.cell_of(probe);
        for dx in -REACH..=REACH {
            let x = c[0] + dx;
            if x < 0 || x >= self.dims[0] {
                continue;
            }
            for dy in -REACH..=REACH {
                let y = c[1] + dy;
                if y < 0 || y >= self.dims[1] {
                    continue;
                }
                for dz in -REACH..=REACH {
                    let z = c[2] + dz;
                    if z < 0 || z >= self.dims[2] {
                        continue;
                    }
                    for &idx in &self.buckets[self.index([x, y, z])] {
                        f(idx);
                    }
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::math::Vec3;

    /// Reference O(N²) enumeration, used to prove the grid search misses nothing.
    fn brute_force(
        positions: &[Vec3],
        cell: Option<&Cell>,
        cutoff: f64,
    ) -> Vec<(usize, usize, [i32; 3])> {
        let shifts = match cell {
            Some(c) if c.dimensionality() > 0 => c.image_shifts(cutoff),
            _ => vec![[0, 0, 0]],
        };
        let mut out = Vec::new();
        for &image in &shifts {
            let home = image == [0, 0, 0];
            if !home && !is_lexicographically_positive(image) {
                continue;
            }
            let s = cell.map_or(Vec3::zero(), |c| c.translation(image));
            for i in 0..positions.len() {
                for j in 0..positions.len() {
                    if home && j <= i {
                        continue;
                    }
                    let d = positions[j] + s - positions[i];
                    let r = d.norm();
                    if r > 0.0 && r <= cutoff {
                        out.push((i, j, image));
                    }
                }
            }
        }
        out.sort_unstable();
        out
    }

    /// Independent check of the counting convention: summing a pair function
    /// over the list must reproduce the textbook `½ Σ_{i,j,T}'` lattice sum.
    fn half_sum_reference(positions: &[Vec3], cell: &Cell, cutoff: f64) -> f64 {
        let mut e = 0.0;
        for image in cell.image_shifts(cutoff) {
            let s = cell.translation(image);
            for i in 0..positions.len() {
                for j in 0..positions.len() {
                    if i == j && image == [0, 0, 0] {
                        continue;
                    }
                    let r = (positions[j] + s - positions[i]).norm();
                    if r > 0.0 && r <= cutoff {
                        e += 0.5 * r.powi(-6);
                    }
                }
            }
        }
        e
    }

    /// Deterministic pseudo-random cloud (a small LCG, so the test is reproducible).
    fn cloud(n: usize, box_size: f64) -> Vec<Vec3> {
        let mut state = 0x2545_F491_4F6C_DD1Du64;
        let mut next = || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            (state >> 11) as f64 / (1u64 << 53) as f64
        };
        (0..n)
            .map(|_| Vec3::new(next() * box_size, next() * box_size, next() * box_size))
            .collect()
    }

    fn as_triples(list: &NeighborList) -> Vec<(usize, usize, [i32; 3])> {
        let mut v: Vec<_> = list.pairs().iter().map(|p| (p.i, p.j, p.image)).collect();
        v.sort_unstable();
        v
    }

    #[test]
    fn molecular_list_matches_brute_force() {
        let pos = cloud(60, 12.0);
        for cutoff in [2.0, 5.0, 9.0] {
            let list = NeighborList::build(&pos, None, cutoff);
            assert_eq!(
                as_triples(&list),
                brute_force(&pos, None, cutoff),
                "cutoff {cutoff}"
            );
        }
    }

    #[test]
    fn periodic_list_matches_brute_force_3d() {
        let cell = Cell::cubic(10.0);
        let pos = cloud(24, 10.0);
        for cutoff in [3.0, 6.0, 11.0] {
            let list = NeighborList::build(&pos, Some(&cell), cutoff);
            assert_eq!(
                as_triples(&list),
                brute_force(&pos, Some(&cell), cutoff),
                "cutoff {cutoff}"
            );
        }
    }

    #[test]
    fn periodic_list_matches_brute_force_low_dimensional() {
        let pos = cloud(20, 8.0);
        for pbc in [
            [true, false, false],
            [true, true, false],
            [false, true, false],
        ] {
            let cell = Cell::cubic(8.0).with_pbc(pbc);
            let list = NeighborList::build(&pos, Some(&cell), 9.0);
            assert_eq!(
                as_triples(&list),
                brute_force(&pos, Some(&cell), 9.0),
                "pbc {pbc:?}"
            );
        }
    }

    #[test]
    fn skewed_cell_matches_brute_force() {
        // A strongly sheared cell: bounding the image range by |a_i| instead of
        // the perpendicular width would silently drop pairs here.
        let cell = Cell::new(
            Vec3::new(9.0, 0.0, 0.0),
            Vec3::new(7.0, 6.0, 0.0),
            Vec3::new(4.0, 3.0, 8.0),
        );
        let pos = cloud(16, 8.0);
        let list = NeighborList::build(&pos, Some(&cell), 7.0);
        assert_eq!(as_triples(&list), brute_force(&pos, Some(&cell), 7.0));
    }

    /// A periodic atom interacts with its own images; dropping those would lose
    /// real energy in a small cell.
    #[test]
    fn self_image_pairs_are_present() {
        let cell = Cell::cubic(4.0);
        let list = NeighborList::build(&[Vec3::zero()], Some(&cell), 5.0);
        assert!(!list.is_empty(), "an atom must see its own periodic images");
        assert!(list.pairs().iter().all(|p| p.i == 0 && p.j == 0));
        assert!(list.pairs().iter().all(|p| !p.is_home()));
        // 6 face images at 4 Bohr, but +T and -T are the same interaction, so
        // the canonical half-set keeps 3. (Edge images are at 5.66 > 5.)
        assert_eq!(list.len(), 3);
    }

    /// The counting convention is the whole point of halving the image set:
    /// a plain sum over the list must equal the textbook half-sum over all
    /// (i, j, T). This is what lets the correction kernels drop the factor of ½.
    #[test]
    fn plain_sum_over_list_equals_the_half_lattice_sum() {
        let cutoff = 9.0;
        for (label, cell) in [
            ("3D", Cell::cubic(6.0)),
            ("2D slab", Cell::cubic(6.0).with_pbc([true, true, false])),
            ("1D chain", Cell::cubic(6.0).with_pbc([true, false, false])),
            (
                "sheared",
                Cell::new(
                    Vec3::new(6.0, 0.0, 0.0),
                    Vec3::new(3.0, 5.0, 0.0),
                    Vec3::new(1.0, 2.0, 6.5),
                ),
            ),
        ] {
            let pos = cloud(8, 6.0);
            let list = NeighborList::build(&pos, Some(&cell), cutoff);
            let from_list: f64 = list.pairs().iter().map(|p| p.r.powi(-6)).sum();
            let reference = half_sum_reference(&pos, &cell, cutoff);
            let rel = (from_list - reference).abs() / reference.abs().max(1e-30);
            assert!(
                rel < 1e-12,
                "{label}: list sum {from_list:.12e} vs half lattice sum {reference:.12e} \
                 (relative {rel:.2e}) -- the image set is being double counted or halved twice"
            );
        }
    }

    /// A molecule must give exactly the classic `i < j` pair set, so switching
    /// the kernels onto this list cannot change any molecular energy.
    #[test]
    fn molecular_list_is_each_unordered_pair_once() {
        let pos = cloud(25, 6.0);
        let list = NeighborList::build(&pos, None, 1.0e9);
        assert_eq!(list.len(), 25 * 24 / 2);
        assert!(list.pairs().iter().all(|p| p.i < p.j && p.is_home()));
    }

    #[test]
    fn neighbors_of_returns_both_storage_directions() {
        let pos = vec![
            Vec3::new(0.0, 0.0, 0.0),
            Vec3::new(1.0, 0.0, 0.0),
            Vec3::new(0.0, 1.0, 0.0),
        ];
        let list = NeighborList::build(&pos, None, 2.0);
        for i in 0..3 {
            let mut got: Vec<usize> = list.neighbors_of(i).iter().map(|(j, _)| *j).collect();
            got.sort_unstable();
            let want: Vec<usize> = (0..3).filter(|j| *j != i).collect();
            assert_eq!(got, want, "atom {i}");
        }
    }

    /// The grouping index must agree with the flat list.
    #[test]
    fn pairs_from_partitions_the_list() {
        let pos = cloud(30, 10.0);
        let list = NeighborList::build(&pos, None, 4.0);
        let total: usize = (0..list.natoms()).map(|i| list.pairs_from(i).len()).sum();
        assert_eq!(total, list.len());
        for i in 0..list.natoms() {
            assert!(list.pairs_from(i).iter().all(|p| p.i == i));
        }
    }

    /// Pair count must grow linearly with atom count at fixed density — the
    /// property the whole linear-scaling effort rests on.
    #[test]
    fn pair_count_is_linear_at_fixed_density() {
        let cutoff = 4.0;
        let density = 0.02; // atoms per Bohr^3
        let mut ratios = Vec::new();
        for n in [200usize, 400, 800] {
            let box_size = (n as f64 / density).cbrt();
            let pos = cloud(n, box_size);
            let list = NeighborList::build(&pos, None, cutoff);
            ratios.push(list.len() as f64 / n as f64);
        }
        // Pairs per atom must be roughly constant, not growing with N.
        let spread = ratios.iter().cloned().fold(0.0_f64, f64::max)
            / ratios.iter().cloned().fold(f64::MAX, f64::min);
        assert!(
            spread < 1.35,
            "pairs per atom should be size-independent, got {ratios:?}"
        );
    }
}
