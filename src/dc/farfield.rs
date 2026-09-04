// SPDX-License-Identifier: GPL-3.0-or-later

//! Linear-scaling far field: a cell-multipole tree over net atomic charges.
//!
//! # Why a tree is unavoidable
//!
//! The NDDO two-electron integrals look short ranged but are not: `(ss|ss)`
//! approaches `e²/R`. So every atom interacts with every other, `build_core` and
//! `build_fock_spin` both enumerate all `N(N−1)/2` pairs, and the SCF stays
//! `O(N²)` however cleverly the diagonalisation is decomposed. Divide-and-conquer
//! fixes the diagonalisation and leaves that `O(N²)` untouched — which is exactly
//! what the measured exponent showed before this module existed.
//!
//! The escape is the same split the periodic code uses:
//!
//! ```text
//! full pair term = [ full − monopole ] + monopole
//!                    \____________/      \______/
//!                  decays like 1/R³      long ranged
//!                  -> real-space cutoff  -> this module
//! ```
//!
//! Beyond the cutoff every channel of the Dewar–Sabelli–Klopman multipole model
//! except monopole–monopole has died, and what remains is a classical
//! point-charge potential. Truncating *that* is not an option — it is `1/R`, and
//! the error accumulates rather than cancels.
//!
//! # The expansion
//!
//! Atoms go in an octree. A node is used as one multipole when it is far enough
//! that its internal structure cannot be resolved, `size / distance < θ`, and is
//! otherwise opened. Expanding `1/|d − s|` about the node's geometric centre,
//!
//! ```text
//! φ(d) = Q/r + (d·P)/r³ + [3 dᵀM d − r² tr M] / (2r⁵) + O(1/r⁴)
//! Q = Σ q_b,  P = Σ q_b s_b,  M = Σ q_b s_b s_bᵀ
//! ```
//!
//! Two choices here are worth stating because the obvious alternatives are
//! wrong for charges rather than masses.
//!
//! **The expansion is about the geometric centre, not a centre of charge.** A
//! neutral node has `Q ≈ 0`, so a charge-weighted centroid is ill-conditioned
//! and wanders; using it as the distance in the opening test then makes the test
//! erratic. The geometric centre is stable, and the offset it costs is carried
//! exactly by `P`.
//!
//! **The quadrupole is kept.** For masses the monopole dominates and `θ ≈ 0.5`
//! with monopole only is standard. For a neutral molecular system the monopole
//! of a box is near zero and the dipole is ordinary, so the series effectively
//! starts one order later — dropping `M` would force a much tighter `θ` and give
//! most of the speed back.
//!
//! # Accuracy is a setting, not a hope
//!
//! `θ → 0` recovers direct summation exactly, and [`ChargeTree::direct`]
//! computes that reference, so the error at any `θ` is measurable rather than
//! assumed. The tests measure it.

use crate::math::{Mat3, Vec3};

/// sqrt(3): the half-diagonal of a unit cube, in units of its half-width.
const SQRT_3: f64 = 1.732_050_807_568_877_2;

/// One octree node.
struct Node {
    /// Geometric centre of the node's cube, and the point the expansion is
    /// about.
    centre: Vec3,
    /// Half-width of the cube. With `θ` this decides whether the node may be
    /// collapsed to a single multipole.
    half: f64,
    /// Monopole, dipole and second moment about `centre`.
    charge: f64,
    dipole: Vec3,
    moment: Mat3,
    /// Non-empty children. Empty octants are not stored at all — an octree of a
    /// molecular system is mostly empty space, and materialising those nodes
    /// costs a stack push each on every traversal.
    children: Vec<usize>,
    /// Atom indices, for leaves.
    atoms: Vec<usize>,
}

/// A cell-multipole tree over point charges.
pub struct ChargeTree {
    nodes: Vec<Node>,
    positions: Vec<Vec3>,
    charges: Vec<f64>,
    /// Opening angle. Smaller is more accurate and slower; `0` forces exact
    /// direct summation.
    pub theta: f64,
}

/// Leaf capacity. Small enough that a leaf sits well inside any sensible
/// integral cutoff, so leafmates are always part of the near set that gets
/// subtracted back out.
const LEAF_ATOMS: usize = 8;
const MAX_DEPTH: usize = 24;

impl ChargeTree {
    /// Build a tree over `positions` carrying `charges`.
    pub fn build(positions: &[Vec3], charges: &[f64], theta: f64) -> Self {
        let mut tree = Self {
            nodes: Vec::new(),
            positions: positions.to_vec(),
            charges: charges.to_vec(),
            theta,
        };
        if positions.is_empty() {
            return tree;
        }
        let mut lo = positions[0];
        let mut hi = positions[0];
        for p in positions {
            lo = Vec3::new(lo.x.min(p.x), lo.y.min(p.y), lo.z.min(p.z));
            hi = Vec3::new(hi.x.max(p.x), hi.y.max(p.y), hi.z.max(p.z));
        }
        let centre = (lo + hi) * 0.5;
        let half = ((hi.x - lo.x).max(hi.y - lo.y).max(hi.z - lo.z) * 0.5).max(1.0e-6) * 1.0001;
        let all: Vec<usize> = (0..positions.len()).collect();
        tree.insert(centre, half, all, 0);
        tree
    }

    /// Build a node from `atoms`, returning its index.
    fn insert(&mut self, centre: Vec3, half: f64, atoms: Vec<usize>, depth: usize) -> usize {
        let idx = self.nodes.len();
        self.nodes.push(Node {
            centre,
            half,
            charge: 0.0,
            dipole: Vec3::zero(),
            moment: Mat3::zero(),
            children: Vec::new(),
            atoms: Vec::new(),
        });

        let mut q = 0.0;
        let mut dip = Vec3::zero();
        let mut mom = Mat3::zero();
        for &a in &atoms {
            let c = self.charges[a];
            let s = self.positions[a] - centre;
            q += c;
            dip += s * c;
            for col in 0..3 {
                mom.col[col] += s * (c * s.get(col));
            }
        }
        self.nodes[idx].charge = q;
        self.nodes[idx].dipole = dip;
        self.nodes[idx].moment = mom;

        if atoms.len() <= LEAF_ATOMS || depth >= MAX_DEPTH {
            self.nodes[idx].atoms = atoms;
            return idx;
        }

        let quarter = half * 0.5;
        let mut buckets: [Vec<usize>; 8] = Default::default();
        for &a in &atoms {
            let p = self.positions[a];
            let o = usize::from(p.x >= centre.x)
                | (usize::from(p.y >= centre.y) << 1)
                | (usize::from(p.z >= centre.z) << 2);
            buckets[o].push(a);
        }
        let mut children = Vec::new();
        for (o, bucket) in buckets.into_iter().enumerate() {
            if bucket.is_empty() {
                continue;
            }
            let c = Vec3::new(
                centre.x + if o & 1 != 0 { quarter } else { -quarter },
                centre.y + if o & 2 != 0 { quarter } else { -quarter },
                centre.z + if o & 4 != 0 { quarter } else { -quarter },
            );
            children.push(self.insert(c, quarter, bucket, depth + 1));
        }
        self.nodes[idx].children = children;
        idx
    }

    /// Potential and its gradient at `point`, skipping atom `skip` if given.
    ///
    /// Returns `(Σ_b q_b / |r − r_b|, ∇_r of that)` in atomic units.
    pub fn potential_and_gradient(&self, point: Vec3, skip: Option<usize>) -> (f64, Vec3) {
        if self.nodes.is_empty() {
            return (0.0, Vec3::zero());
        }
        let mut phi = 0.0;
        let mut grad = Vec3::zero();
        let mut stack = vec![0usize];
        while let Some(n) = stack.pop() {
            let node = &self.nodes[n];
            let d = point - node.centre;
            let r = d.norm();
            if accepts(node, r, self.theta) {
                let (p, g) = multipole(node, d, r);
                phi += p;
                grad += g;
                continue;
            }
            if node.children.is_empty() {
                for &a in &node.atoms {
                    if Some(a) == skip {
                        continue;
                    }
                    let dd = point - self.positions[a];
                    let rr = dd.norm();
                    if rr <= 0.0 {
                        continue;
                    }
                    let inv = 1.0 / rr;
                    phi += self.charges[a] * inv;
                    grad -= dd * (self.charges[a] * inv * inv * inv);
                }
            } else {
                stack.extend_from_slice(&node.children);
            }
        }
        (phi, grad)
    }

    /// Potential and gradient at atom `at` from the charges **further away than
    /// `cutoff`**.
    ///
    /// A node is used as a multipole only when its whole cube lies beyond the
    /// cutoff — `r − √3·half > cutoff` — as well as satisfying the opening
    /// angle. A node whose cube lies wholly *inside* the cutoff contributes
    /// nothing and is dropped without descending into it. Everything between is
    /// opened, and leaves filter atom by atom.
    pub fn beyond_cutoff(&self, point: Vec3, at: usize, cutoff: f64) -> (f64, Vec3) {
        if self.nodes.is_empty() {
            return (0.0, Vec3::zero());
        }
        let mut phi = 0.0;
        let mut grad = Vec3::zero();
        let mut stack = vec![0usize];
        while let Some(n) = stack.pop() {
            let node = &self.nodes[n];
            let d = point - node.centre;
            let r = d.norm();
            let reach = SQRT_3 * node.half;
            if r + reach <= cutoff {
                // Entirely within the near region: contributes nothing here.
                continue;
            }
            if r - reach > cutoff && accepts(node, r, self.theta) {
                let (p, g) = multipole(node, d, r);
                phi += p;
                grad += g;
                continue;
            }
            if node.children.is_empty() {
                for &a in &node.atoms {
                    if a == at {
                        continue;
                    }
                    let dd = point - self.positions[a];
                    let rr = dd.norm();
                    if rr <= cutoff || rr <= 0.0 {
                        continue;
                    }
                    let inv = 1.0 / rr;
                    phi += self.charges[a] * inv;
                    grad -= dd * (self.charges[a] * inv * inv * inv);
                }
            } else {
                stack.extend_from_slice(&node.children);
            }
        }
        (phi, grad)
    }

    /// Direct summation at `point` — the exact reference the tree approximates.
    pub fn direct(&self, point: Vec3, skip: Option<usize>) -> (f64, Vec3) {
        let mut phi = 0.0;
        let mut grad = Vec3::zero();
        for (a, p) in self.positions.iter().enumerate() {
            if Some(a) == skip {
                continue;
            }
            let d = point - *p;
            let r = d.norm();
            if r <= 0.0 {
                continue;
            }
            let inv = 1.0 / r;
            phi += self.charges[a] * inv;
            grad -= d * (self.charges[a] * inv * inv * inv);
        }
        (phi, grad)
    }
}

/// The monopole electrostatics of a finite set of charges.
///
/// The same three quantities [`crate::pbc::ewald()`] returns for a periodic cell,
/// so the long-range accounting written for the periodic path — subtract the
/// pairs the short-range integrals already carry, add the potential to the Fock
/// diagonal, correct the double count — applies unchanged to a molecule.
pub struct FarField {
    /// `½ Σ_i q_i φ_i = Σ_{i<j} q_i q_j / R_ij` (Hartree).
    pub energy: f64,
    /// `φ_i = Σ_{j≠i} q_j / R_ij` (Hartree/e).
    pub potential: Vec<f64>,
    /// `∂E/∂r_i` (Hartree/Bohr).
    pub gradient: Vec<Vec3>,
}

/// Monopole electrostatics of the pairs **separated by more than `cutoff`**.
///
/// The cutoff is applied inside the traversal rather than by computing the full
/// potential and subtracting the near pairs afterwards. The difference is not
/// cosmetic. Subtracting afterwards leaves the tree's approximation error on the
/// *full* potential behind in what is supposed to be a small correction, so a
/// system whose atoms are all within the cutoff — where the far field is exactly
/// zero — would come back with a spurious residual. Excluding near atoms during
/// the walk makes that case exactly zero, which is what lets the integral cutoff
/// be checked for convergence independently of everything else.
///
/// It is also faster: a node lying wholly inside the cutoff is skipped outright
/// rather than computed and then cancelled.
///
/// `theta = 0` makes this exact direct summation over the far pairs, at `O(N²)`,
/// which is what the accuracy of any other `theta` is measured against.
pub fn far_field(positions: &[Vec3], charges: &[f64], theta: f64, cutoff: f64) -> FarField {
    use rayon::prelude::*;
    let tree = ChargeTree::build(positions, charges, theta);
    let n = positions.len();
    // Each site's traversal is independent and read-only against the tree, so the `O(N log N)`
    // sweep runs in parallel. `collect` into an indexed vector rather than reducing as results
    // arrive: the energy below is then summed in site order, so a divide-and-conquer run stays
    // bit-reproducible from one execution to the next.
    let per_site: Vec<(f64, Vec3)> = (0..n)
        .into_par_iter()
        .map(|i| tree.beyond_cutoff(positions[i], i, cutoff))
        .collect();
    let mut potential = vec![0.0; n];
    let mut gradient = vec![Vec3::zero(); n];
    let mut energy = 0.0;
    for (i, (phi, grad)) in per_site.into_iter().enumerate() {
        potential[i] = phi;
        energy += 0.5 * charges[i] * phi;
        // E = ½ Σ_i q_i φ_i, and for a pair sum the two halves of ∂E/∂r_i are
        // equal, so the factor ½ cancels: the force on `i` is its charge times
        // the field there.
        gradient[i] = grad * charges[i];
    }
    FarField {
        energy,
        potential,
        gradient,
    }
}

/// Whether a node may be collapsed to a single multipole at distance `r`.
///
/// Leaves are eligible too, and that matters more than it looks. Restricting the
/// test to internal nodes makes the cost depend on where the octree's binary
/// subdivision happens to stop: a system whose finest level is entirely leaves
/// then falls back to direct summation over all of them, and the measured cost
/// jumps by a factor of two against neighbouring sizes. A distant leaf of eight
/// atoms is one multipole or eight direct terms, and the multipole is both
/// cheaper and, at these distances, accurate.
///
/// The `√3 · half` guard makes the evaluation point provably outside the node's
/// cube. That is what allows the multipole to be used without checking whether
/// the skipped atom is inside it — a skipped atom is by definition at the
/// evaluation point. The opening angle already implies the guard for any
/// `θ ≤ 2/√3`, so it costs nothing in practice and removes a silent failure mode
/// if someone raises `θ`.
#[inline]
fn accepts(node: &Node, r: f64, theta: f64) -> bool {
    theta > 0.0 && r > 0.0 && 2.0 * node.half < theta * r && r > node.half * SQRT_3
}

/// Monopole + dipole + quadrupole potential and gradient of one node at
/// displacement `d` (from the node centre), with `r = |d|`.
#[inline]
fn multipole(node: &Node, d: Vec3, r: f64) -> (f64, Vec3) {
    let inv = 1.0 / r;
    let inv3 = inv * inv * inv;
    let inv5 = inv3 * inv * inv;
    let inv7 = inv5 * inv * inv;

    // Monopole.
    let mut phi = node.charge * inv;
    let mut grad = d * (-node.charge * inv3);

    // Dipole: (d·P)/r³.
    let pd = node.dipole.dot(d);
    phi += pd * inv3;
    grad = grad + node.dipole * inv3 - d * (3.0 * pd * inv5);

    // Quadrupole: [3 dᵀM d − r² tr M] / (2 r⁵).
    let md = node.moment.mul_vec(d);
    let a = md.dot(d);
    let trace = node.moment.col[0].x + node.moment.col[1].y + node.moment.col[2].z;
    phi += (3.0 * a - r * r * trace) * 0.5 * inv5;
    grad = grad + (md * 3.0 - d * trace) * inv5 - d * (2.5 * (3.0 * a - r * r * trace) * inv7);

    (phi, grad)
}

#[cfg(test)]
impl ChargeTree {
    /// Number of node interactions a traversal performs, for cost testing.
    fn count_interactions(&self, point: Vec3, skip: Option<usize>) -> usize {
        if self.nodes.is_empty() {
            return 0;
        }
        let mut count = 0;
        let mut stack = vec![0usize];
        while let Some(n) = stack.pop() {
            let node = &self.nodes[n];
            let d = point - node.centre;
            let r = d.norm();
            if accepts(node, r, self.theta) {
                count += 1;
            } else if node.children.is_empty() {
                count += node.atoms.iter().filter(|a| Some(**a) != skip).count();
            } else {
                stack.extend_from_slice(&node.children);
            }
        }
        count
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A pseudo-random but reproducible cloud of charges at **constant density**,
    /// so the box grows as `N^{1/3}` the way a real system does.
    ///
    /// The density matters as much as the determinism. A cloud of fixed extent
    /// gets denser as `N` rises, every node stays close to every point, and the
    /// tree degenerates to direct summation — so a cost test on it would measure
    /// the geometry rather than the algorithm.
    fn cloud(n: usize) -> (Vec<Vec3>, Vec<f64>) {
        let mut pos = Vec::with_capacity(n);
        let mut q = Vec::with_capacity(n);
        let mut total = 0.0;
        // A jittered cubic lattice at ~2.5 Bohr spacing: condensed-matter
        // density, roughly uniform, and the shape a real bulk system has. A
        // clustered cloud would flatter or punish the tree for reasons that have
        // nothing to do with the chemistry it will actually see.
        let per_side = (n as f64).cbrt().ceil() as usize;
        let spacing = 2.5_f64;
        for i in 0..n {
            let (ix, iy, iz) = (
                i % per_side,
                (i / per_side) % per_side,
                i / (per_side * per_side),
            );
            let f = i as f64;
            pos.push(Vec3::new(
                ix as f64 * spacing + 1.0 * (f * 0.7391).sin(),
                iy as f64 * spacing + 1.0 * (f * 1.2137).cos(),
                iz as f64 * spacing + 1.0 * (f * 0.4271).sin(),
            ));
            let c = 0.4 * (f * 2.113).sin();
            q.push(c);
            total += c;
        }
        // Make it neutral, which is the case that matters: a neutral box has a
        // vanishing monopole, so the dipole and quadrupole terms lead.
        let shift = total / n as f64;
        for c in q.iter_mut() {
            *c -= shift;
        }
        (pos, q)
    }

    /// The tree must reproduce direct summation, and tightening `θ` must make it
    /// better. Both halves matter: the first says it is right, the second says
    /// the accuracy is under the caller's control.
    #[test]
    fn tree_converges_to_direct_summation_as_theta_tightens() {
        let (pos, q) = cloud(4096);
        let mut previous = f64::INFINITY;
        for theta in [0.8_f64, 0.6, 0.4, 0.25] {
            let tree = ChargeTree::build(&pos, &q, theta);
            let mut worst_phi = 0.0_f64;
            let mut worst_grad = 0.0_f64;
            for (i, p) in pos.iter().enumerate() {
                let (pt, gt) = tree.potential_and_gradient(*p, Some(i));
                let (pd, gd) = tree.direct(*p, Some(i));
                worst_phi = worst_phi.max((pt - pd).abs());
                worst_grad = worst_grad.max((gt - gd).norm());
            }
            eprintln!(
                "theta {theta:.2}: worst |dphi| {worst_phi:.3e} Hartree/e, \
                 worst |dgrad| {worst_grad:.3e}"
            );
            assert!(
                worst_phi < previous,
                "tightening theta must improve the potential: {worst_phi:.3e} after {previous:.3e}"
            );
            previous = worst_phi;
        }
        // The observed convergence is ~θ⁴, which is what keeping terms through
        // the quadrupole should give — the leading neglected term is the
        // octupole, relative order `(s/r)³`. That rate is itself the evidence
        // the quadrupole is right: dropping it would show ~θ³ instead.
        //
        // 1e-3 Hartree/e is the worst **pointwise** potential error anywhere in
        // the box. What it costs the energy is a different and smaller number,
        // because the far field is a small part of the total and the errors do
        // not all point the same way — and that is not left to argument either:
        // `dc_far_field_energy_error_is_small` measures the energy directly
        // against the untruncated path.
        assert!(
            previous < 1.0e-3,
            "at theta = 0.25 the worst pointwise potential error should be under \
             1e-3 Hartree/e, got {previous:.3e}"
        );
    }

    /// `θ = 0` opens every node, so the tree must agree with direct summation to
    /// round-off. This separates "the expansion is inaccurate" from "the
    /// traversal is wrong" — only the latter would survive here.
    #[test]
    fn zero_theta_is_exact() {
        let (pos, q) = cloud(120);
        let tree = ChargeTree::build(&pos, &q, 0.0);
        for (i, p) in pos.iter().enumerate() {
            let (pt, gt) = tree.potential_and_gradient(*p, Some(i));
            let (pd, gd) = tree.direct(*p, Some(i));
            assert!(
                (pt - pd).abs() < 1.0e-12,
                "theta = 0 must be exact, got {:.3e} at atom {i}",
                pt - pd
            );
            assert!((gt - gd).norm() < 1.0e-12);
        }
    }

    /// The gradient must be the derivative of the potential **the same tree
    /// returns** — not of the exact potential, which it only approximates.
    /// Otherwise forces and energies drift apart in exactly the way that ruins
    /// dynamics, and the discrepancy hides inside the expansion error.
    #[test]
    fn gradient_is_the_derivative_of_the_returned_potential() {
        let (pos, q) = cloud(500);
        let tree = ChargeTree::build(&pos, &q, 0.5);
        let h = 1.0e-6;
        for probe in [
            Vec3::new(7.3, -4.1, 2.6),
            Vec3::new(60.0, 3.0, 5.0),
            Vec3::new(11.0, 12.0, 13.0),
        ] {
            let (_, g) = tree.potential_and_gradient(probe, None);
            for k in 0..3 {
                let step = |s: f64| {
                    let mut p = probe;
                    match k {
                        0 => p.x += s,
                        1 => p.y += s,
                        _ => p.z += s,
                    }
                    tree.potential_and_gradient(p, None).0
                };
                let fd = (step(h) - step(-h)) / (2.0 * h);
                assert!(
                    (g.get(k) - fd).abs() < 1.0e-6,
                    "probe {probe:?} axis {k}: analytic {:+.9}, FD {fd:+.9}",
                    g.get(k)
                );
            }
        }
    }

    /// Evaluating the potential everywhere must cost far less than `N²`.
    /// Counting interactions rather than wall-clock keeps this meaningful on a
    /// loaded machine.
    #[test]
    fn cost_grows_far_slower_than_quadratically() {
        let mut per_atom = Vec::new();
        for k in [10usize, 12, 14, 16, 18, 20, 23, 26] {
            let n = k * k * k;
            let (pos, q) = cloud(n);
            let tree = ChargeTree::build(&pos, &q, 0.5);
            let mut touched = 0usize;
            for (i, p) in pos.iter().enumerate() {
                touched += tree.count_interactions(*p, Some(i));
            }
            let avg = touched as f64 / n as f64;
            eprintln!(
                "N = {n:5}: {avg:8.1} interactions per atom = {:5.2}% of the system \
                 (direct summation would be 100%)",
                100.0 * avg / (n - 1) as f64
            );
            per_atom.push(avg / (n - 1) as f64);
        }
        // The claim tested is sub-linearity: the *fraction* of the system each
        // atom has to look at must keep falling as the system grows. That is
        // what separates `O(N log N)` from `O(N²)`, and it is the robust form of
        // the statement.
        //
        // The absolute per-atom count deliberately is not asserted. It has a
        // pronounced sawtooth against `N` for a perfectly regular lattice like
        // this one, because the octree's binary subdivision lands differently
        // depending on how the lattice size sits between powers of two. That is
        // an artefact of an idealised test geometry, not of the algorithm, and
        // pinning it would be pinning noise.
        for w in per_atom.windows(2) {
            assert!(
                w[1] < w[0],
                "the fraction of the system touched per atom must fall as N grows, \
                 went {:.3}% -> {:.3}%",
                100.0 * w[0],
                100.0 * w[1]
            );
        }
        let last = *per_atom.last().unwrap();
        assert!(
            last < 0.10,
            "at the largest size each atom should touch well under a tenth of the \
             system, got {:.2}%",
            100.0 * last
        );
    }
}
