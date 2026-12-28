// SPDX-License-Identifier: GPL-3.0-or-later

//! The periodic simulation cell: lattice vectors plus per-axis periodicity.
//!
//! Periodicity is per axis rather than a single dimensionality flag, so 1D
//! (polymer), 2D (slab) and 3D (crystal) systems are the same type with
//! different `pbc` masks. A non-periodic axis has its lattice vector present
//! only to define the vacuum direction; nothing is ever translated along it.
//!
//! Lattice vectors are stored **in Bohr as the columns** of a [`Mat3`], matching
//! the internal unit convention (`src/constants.rs`) and the usual
//! `r_cart = A · r_frac` convention.

use crate::math::{Mat3, Vec3};

/// Lattice vectors (Bohr, as columns) and which axes are periodic.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Cell {
    /// Columns are the lattice vectors `a1, a2, a3` in Bohr.
    pub vectors: Mat3,
    /// Periodicity per lattice direction.
    pub pbc: [bool; 3],
}

impl Cell {
    /// A cell from lattice vectors (Bohr) with every axis periodic (3D crystal).
    pub fn new(a1: Vec3, a2: Vec3, a3: Vec3) -> Self {
        Self {
            vectors: Mat3::from_columns(a1, a2, a3),
            pbc: [true; 3],
        }
    }

    /// Restrict which axes are periodic: `[true, false, false]` is a polymer,
    /// `[true, true, false]` a slab, `[true; 3]` a crystal.
    pub fn with_pbc(mut self, pbc: [bool; 3]) -> Self {
        self.pbc = pbc;
        self
    }

    /// The cell with a vector for every axis, or an error if its periodic vectors span nothing.
    ///
    /// A non-periodic axis is often given as zero. Fractional coordinates need a vector there all
    /// the same, and any one out of the plane of the others does: this puts in a perpendicular one
    /// as long as the longest periodic vector. (Only the energy of a charged wire depends on the
    /// length: it is measured against the cell's own transverse size.)
    pub fn completed(mut self) -> crate::error::Result<Self> {
        let length = (0..3)
            .filter(|&i| self.pbc[i])
            .map(|i| self.vector(i).norm())
            .fold(0.0, f64::max);
        for i in 0..3 {
            if self.pbc[i] || self.vector(i).norm() > 0.0 {
                continue;
            }
            let (u, v) = (self.vector((i + 1) % 3), self.vector((i + 2) % 3));
            let along = if u.norm() > 0.0 && v.norm() > 0.0 {
                u.cross(v)
            } else {
                // One direction given: whichever Cartesian axis is furthest from it.
                let given = if u.norm() > 0.0 { u } else { v };
                [
                    Vec3::new(1.0, 0.0, 0.0),
                    Vec3::new(0.0, 1.0, 0.0),
                    Vec3::new(0.0, 0.0, 1.0),
                ]
                .map(|e| given.cross(e))
                .into_iter()
                .fold(Vec3::zero(), |best, x| {
                    if x.norm() > best.norm() + 1.0e-9 * given.norm() {
                        x
                    } else {
                        best
                    }
                })
            };
            let norm = along.norm();
            if norm > 0.0 {
                self.vectors.col[i] = along * (length / norm);
            }
        }
        self.check()?;
        Ok(self)
    }

    /// Refuse lattice vectors that span no volume; see [`completed`](Self::completed).
    pub(crate) fn check(&self) -> crate::error::Result<()> {
        let edges: f64 = (0..3).map(|i| self.vector(i).norm()).product();
        // Written so that a coordinate that is not a number fails too.
        let sound = self.volume() > 1.0e-6 * edges && edges.is_finite();
        if sound {
            Ok(())
        } else {
            Err(crate::error::Pm6Error::InvalidInput(
                "the lattice vectors are not three independent directions (a zero vector, two \
                 parallel ones or all three in a plane). For a non-periodic axis any vector \
                 outside the others will do"
                    .to_string(),
            ))
        }
    }

    /// Refuse atoms so many cells apart that listing the cells between them is the calculation.
    pub(crate) fn check_atoms(
        &self,
        molecule: &crate::system::Molecule,
    ) -> crate::error::Result<()> {
        let mut cells = 1.0_f64;
        for axis in (0..3).filter(|&i| self.pbc[i]) {
            let (low, high) = molecule
                .atoms
                .iter()
                .filter_map(|a| self.to_fractional(a.position))
                .map(|f| f.get(axis))
                .fold((0.0_f64, 0.0_f64), |(l, h), x| (l.min(x), h.max(x)));
            cells *= 2.0 * (high - low) + 1.0;
        }
        let finite = molecule
            .atoms
            .iter()
            .all(|a| a.position.to_array().iter().all(|x| x.is_finite()));
        if finite && cells < 1.0e6 {
            Ok(())
        } else {
            Err(crate::error::Pm6Error::InvalidInput(
                "the atoms lie too many cells apart, or a coordinate is not a number: wrap them \
                 into the cell"
                    .to_string(),
            ))
        }
    }

    /// Orthorhombic cell from three edge lengths (Bohr).
    pub fn orthorhombic(a: f64, b: f64, c: f64) -> Self {
        Self::new(
            Vec3::new(a, 0.0, 0.0),
            Vec3::new(0.0, b, 0.0),
            Vec3::new(0.0, 0.0, c),
        )
    }

    pub fn cubic(a: f64) -> Self {
        Self::orthorhombic(a, a, a)
    }

    /// Number of periodic directions (0..=3).
    pub fn dimensionality(&self) -> usize {
        self.pbc.iter().filter(|p| **p).count()
    }

    /// Lattice vector `i`.
    #[inline]
    pub fn vector(&self, i: usize) -> Vec3 {
        self.vectors.col[i]
    }

    /// Cell volume (Bohr³). Meaningful for a 3D cell; for lower dimensionality
    /// it is the volume of the box spanned by all three stored vectors, which is
    /// what the Ewald reciprocal sums use once the vacuum axis is fixed.
    pub fn volume(&self) -> f64 {
        self.vectors.det().abs()
    }

    /// Reciprocal lattice **including** the 2π factor, as columns:
    /// `b_i · a_j = 2π δ_ij`. `None` for a degenerate lattice.
    pub fn reciprocal(&self) -> Option<Mat3> {
        // B = 2π (A⁻¹)ᵀ satisfies Bᵀ A = 2π I, i.e. b_i · a_j = 2π δ_ij.
        self.vectors
            .inverse()
            .map(|inv| inv.transpose().scale(std::f64::consts::TAU))
    }

    /// Cartesian (Bohr) → fractional coordinates. `None` for a degenerate lattice.
    pub fn to_fractional(&self, cart: Vec3) -> Option<Vec3> {
        self.vectors.inverse().map(|inv| inv.mul_vec(cart))
    }

    /// Fractional → Cartesian (Bohr).
    #[inline]
    pub fn to_cartesian(&self, frac: Vec3) -> Vec3 {
        self.vectors.mul_vec(frac)
    }

    /// Translation vector (Bohr) for the integer lattice image `t`.
    #[inline]
    pub fn translation(&self, t: [i32; 3]) -> Vec3 {
        self.vector(0) * t[0] as f64 + self.vector(1) * t[1] as f64 + self.vector(2) * t[2] as f64
    }

    /// Perpendicular width (Bohr) of the slab between the periodic images along
    /// axis `i` — the distance between the planes spanned by the other two
    /// vectors. This, not `|a_i|`, is what bounds how many images a cutoff needs
    /// (they differ badly for a skewed cell).
    pub fn perpendicular_width(&self, i: usize) -> f64 {
        let (j, k) = ((i + 1) % 3, (i + 2) % 3);
        let normal = self.vector(j).cross(self.vector(k));
        let n = normal.norm();
        if n <= 0.0 {
            return f64::INFINITY;
        }
        (self.vector(i).dot(normal) / n).abs()
    }

    /// Every lattice translation whose image can bring an atom within `cutoff`
    /// (Bohr) of the home cell, including the home cell `[0, 0, 0]` itself.
    ///
    /// The per-axis range uses [`perpendicular_width`](Self::perpendicular_width)
    /// so skewed cells get enough images; non-periodic axes contribute only 0.
    ///
    /// The `+ 1` matters. `ceil(cutoff / width)` would be the answer if both
    /// atoms sat at the cell origin, but they are spread through the cell, so
    /// their separation already carries up to one full cell width before the
    /// translation is applied: a pair needs `|n| ≤ cutoff/width + 1`. Dropping
    /// the extra shell silently loses the outermost pairs — small in energy, but
    /// enough to break the exact `n×` supercell identity that says the lattice
    /// sum is right.
    pub fn image_shifts(&self, cutoff: f64) -> Vec<[i32; 3]> {
        self.shifts_reaching(cutoff, [1.0; 3])
    }

    /// [`image_shifts`](Self::image_shifts) for atoms that need not lie inside the cell.
    ///
    /// Coordinates are taken as given, never wrapped, so two atoms can start any number of cells
    /// apart: a trajectory that let them drift, or a molecule written across the boundary. Their
    /// separation in cells then takes the place of the one cell assumed above.
    pub fn image_shifts_between(&self, positions: &[Vec3], cutoff: f64) -> Vec<[i32; 3]> {
        let mut lo = [f64::INFINITY; 3];
        let mut hi = [f64::NEG_INFINITY; 3];
        for f in positions.iter().filter_map(|p| self.to_fractional(*p)) {
            for i in 0..3 {
                lo[i] = lo[i].min(f.get(i));
                hi[i] = hi[i].max(f.get(i));
            }
        }
        self.shifts_reaching(cutoff, [0, 1, 2].map(|i| f64::max(1.0, hi[i] - lo[i])))
    }

    /// Every translation `T` with `|d + T| ≤ cutoff` for one of these separations `d`.
    pub(crate) fn image_shifts_of(&self, separations: &[Vec3], cutoff: f64) -> Vec<[i32; 3]> {
        let mut spread = [1.0_f64; 3];
        for f in separations.iter().filter_map(|d| self.to_fractional(*d)) {
            for (i, s) in spread.iter_mut().enumerate() {
                *s = s.max(f.get(i).abs());
            }
        }
        self.shifts_reaching(cutoff, spread)
    }

    /// The translations that bring points up to `spread` cells apart within `cutoff`.
    fn shifts_reaching(&self, cutoff: f64, spread: [f64; 3]) -> Vec<[i32; 3]> {
        let mut n = [0i32; 3];
        for (i, ni) in n.iter_mut().enumerate() {
            if !self.pbc[i] {
                continue;
            }
            let w = self.perpendicular_width(i);
            *ni = if w.is_finite() && w > 0.0 {
                (cutoff / w).ceil() as i32 + spread[i].ceil() as i32
            } else {
                0
            };
        }
        let mut out = Vec::new();
        for a in -n[0]..=n[0] {
            for b in -n[1]..=n[1] {
                for c in -n[2]..=n[2] {
                    out.push([a, b, c]);
                }
            }
        }
        out
    }

    /// Wrap a Cartesian position into the home cell along the periodic axes.
    pub fn wrap(&self, cart: Vec3) -> Vec3 {
        let Some(mut f) = self.to_fractional(cart) else {
            return cart;
        };
        for i in 0..3 {
            if !self.pbc[i] {
                continue;
            }
            let v = f.get(i);
            let w = v - v.floor();
            match i {
                0 => f.x = w,
                1 => f.y = w,
                _ => f.z = w,
            }
        }
        self.to_cartesian(f)
    }

    /// Apply an infinitesimal strain: `A' = (I + ε) · A`.
    ///
    /// Both the lattice and every atomic position transform with the same
    /// `(I + ε)`, which is what makes the stress `∂E/∂ε` well defined.
    pub fn strained(&self, eps: Mat3) -> Self {
        Self {
            vectors: (Mat3::identity() + eps).mul_mat(self.vectors),
            pbc: self.pbc,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn triclinic() -> Cell {
        Cell::new(
            Vec3::new(6.0, 0.0, 0.0),
            Vec3::new(2.5, 5.5, 0.0),
            Vec3::new(1.5, 1.0, 7.0),
        )
    }

    #[test]
    fn reciprocal_is_biorthogonal() {
        let c = triclinic();
        let b = c.reciprocal().unwrap();
        for i in 0..3 {
            for j in 0..3 {
                let dot = b.col[i].dot(c.vector(j));
                let want = if i == j { std::f64::consts::TAU } else { 0.0 };
                assert!((dot - want).abs() < 1e-10, "b{i}·a{j} = {dot}, want {want}");
            }
        }
    }

    #[test]
    fn fractional_round_trip() {
        let c = triclinic();
        let p = Vec3::new(1.3, -2.7, 4.1);
        let f = c.to_fractional(p).unwrap();
        let back = c.to_cartesian(f);
        assert!((back - p).norm() < 1e-12);
    }

    #[test]
    fn volume_matches_determinant() {
        assert!((Cell::cubic(4.0).volume() - 64.0).abs() < 1e-12);
        // A skewed cell has the same volume as the orthorhombic one it shears from.
        let c = Cell::new(
            Vec3::new(6.0, 0.0, 0.0),
            Vec3::new(2.5, 5.5, 0.0),
            Vec3::new(1.5, 1.0, 7.0),
        );
        assert!((c.volume() - 6.0 * 5.5 * 7.0).abs() < 1e-10);
    }

    /// For a skewed cell the perpendicular width is strictly smaller than the
    /// vector length; using `|a_i|` to bound the image range would miss images.
    #[test]
    fn perpendicular_width_is_not_the_vector_length() {
        let c = triclinic();
        for i in 0..3 {
            let w = c.perpendicular_width(i);
            assert!(w > 0.0 && w <= c.vector(i).norm() + 1e-12);
        }
        assert!(c.perpendicular_width(1) < c.vector(1).norm() - 1e-6);
        // Orthorhombic: width equals the edge length.
        let o = Cell::orthorhombic(3.0, 4.0, 5.0);
        assert!((o.perpendicular_width(1) - 4.0).abs() < 1e-12);
    }

    #[test]
    fn image_shifts_cover_the_cutoff_and_respect_pbc() {
        let c = Cell::cubic(5.0);
        // ceil(12/5) = 3, plus the extra shell for the intra-cell spread = 4.
        let s = c.image_shifts(12.0);
        assert_eq!(s.len(), 9 * 9 * 9);
        assert!(s.contains(&[0, 0, 0]));
        // A slab is periodic only in a and b.
        let slab = Cell::cubic(5.0).with_pbc([true, true, false]);
        let s = slab.image_shifts(12.0);
        assert_eq!(s.len(), 9 * 9);
        assert!(s.iter().all(|t| t[2] == 0));
        // A molecule in a box: only the home cell.
        let iso = Cell::cubic(5.0).with_pbc([false; 3]);
        assert_eq!(iso.image_shifts(12.0), vec![[0, 0, 0]]);
    }

    /// The returned shells must cover **every** translation that can put two
    /// points of the cell within the cutoff — not just two cell origins.
    ///
    /// Checked directly against the geometry rather than against the same
    /// formula: for each candidate translation, minimise `|T + (q − p)|` over
    /// points of the cell and confirm that anything reachable is included. A
    /// bound of `ceil(cutoff/width)` fails this for a skewed cell.
    #[test]
    fn image_shifts_cover_every_reachable_translation() {
        for (label, cell) in [
            ("cubic", Cell::cubic(3.0)),
            (
                "skewed",
                Cell::new(
                    Vec3::new(3.0, 0.0, 0.0),
                    Vec3::new(2.0, 6.0, 0.0),
                    Vec3::new(1.0, 1.5, 7.0),
                ),
            ),
            (
                "very flat",
                Cell::new(
                    Vec3::new(10.0, 0.0, 0.0),
                    Vec3::new(9.0, 2.0, 0.0),
                    Vec3::new(0.0, 0.0, 11.0),
                ),
            ),
        ] {
            let cutoff = 12.0;
            let got: std::collections::HashSet<[i32; 3]> =
                cell.image_shifts(cutoff).into_iter().collect();
            // Scan a deliberately wider range and check nothing reachable was missed.
            let wide = 12;
            for a in -wide..=wide {
                for b in -wide..=wide {
                    for c in -wide..=wide {
                        let t = [a, b, c];
                        // Closest approach of T + (q - p) over fractional
                        // differences in [-1, 1]^3, sampled on a coarse grid.
                        let mut closest = f64::INFINITY;
                        let n = 4;
                        for fi in -n..=n {
                            for fj in -n..=n {
                                for fk in -n..=n {
                                    let df = Vec3::new(
                                        fi as f64 / n as f64,
                                        fj as f64 / n as f64,
                                        fk as f64 / n as f64,
                                    );
                                    let v = cell.translation(t) + cell.to_cartesian(df);
                                    closest = closest.min(v.norm());
                                }
                            }
                        }
                        if closest <= cutoff {
                            assert!(
                                got.contains(&t),
                                "{label}: translation {t:?} can reach {closest:.3} Bohr \
                                 (<= cutoff {cutoff}) but was not enumerated"
                            );
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn a_missing_vacuum_vector_is_supplied() {
        let zero = Vec3::zero();
        let a = Vec3::new(3.0, 4.0, 0.0);
        let wire = Cell::new(a, zero, zero).with_pbc([true, false, false]);
        let c = wire.completed().unwrap();
        assert_eq!(c.vector(0), a);
        assert!((c.volume() - 125.0).abs() < 1.0e-9);
        assert!(a.dot(c.vector(1)).abs() < 1.0e-9 && a.dot(c.vector(2)).abs() < 1.0e-9);
        // What is given stays, and a periodic axis has to be.
        assert_eq!(triclinic().completed().unwrap(), triclinic());
        assert!(wire.with_pbc([true, true, false]).completed().is_err());
        assert!(Cell::new(a, a, Vec3::new(0.0, 0.0, 1.0))
            .completed()
            .is_err());
        assert!(Cell::cubic(f64::NAN).completed().is_err());
    }

    /// Atoms cells apart are the same crystal, so every pair still has to be found.
    #[test]
    fn image_shifts_between_distant_atoms_reach_every_pair() {
        let c = triclinic();
        let near = [Vec3::new(0.5, 0.4, 0.3), Vec3::new(3.0, 2.0, 4.0)];
        assert_eq!(c.image_shifts_between(&near, 9.0), c.image_shifts(9.0));
        let far = [near[0], near[1] + c.translation([5, -4, 3])];
        let count = |p: &[Vec3]| {
            c.image_shifts_between(p, 9.0)
                .iter()
                .filter(|t| (p[1] + c.translation(**t) - p[0]).norm() <= 9.0)
                .count()
        };
        assert_eq!(count(&near), count(&far));
    }

    #[test]
    fn dimensionality_counts_periodic_axes() {
        assert_eq!(Cell::cubic(1.0).dimensionality(), 3);
        assert_eq!(
            Cell::cubic(1.0)
                .with_pbc([true, true, false])
                .dimensionality(),
            2
        );
        assert_eq!(
            Cell::cubic(1.0)
                .with_pbc([true, false, false])
                .dimensionality(),
            1
        );
        assert_eq!(Cell::cubic(1.0).with_pbc([false; 3]).dimensionality(), 0);
    }

    #[test]
    fn wrap_folds_only_periodic_axes() {
        let c = Cell::cubic(4.0).with_pbc([true, false, true]);
        let w = c.wrap(Vec3::new(9.0, 9.0, -1.0));
        assert!((w.x - 1.0).abs() < 1e-12, "x wrapped: {}", w.x);
        assert!((w.y - 9.0).abs() < 1e-12, "y must not wrap: {}", w.y);
        assert!((w.z - 3.0).abs() < 1e-12, "z wrapped: {}", w.z);
    }

    #[test]
    fn strain_scales_the_lattice() {
        let c = Cell::cubic(4.0);
        // 1% isotropic expansion multiplies the volume by (1.01)^3.
        let eps = Mat3::identity().scale(0.01);
        let s = c.strained(eps);
        assert!((s.volume() - 64.0 * 1.01_f64.powi(3)).abs() < 1e-9);
        // Zero strain is the identity.
        assert_eq!(c.strained(Mat3::zero()), c);
    }
}
