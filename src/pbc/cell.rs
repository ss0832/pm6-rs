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
        let mut n = [0i32; 3];
        for (i, ni) in n.iter_mut().enumerate() {
            if !self.pbc[i] {
                continue;
            }
            let w = self.perpendicular_width(i);
            *ni = if w.is_finite() && w > 0.0 {
                (cutoff / w).ceil() as i32 + 1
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
