// SPDX-License-Identifier: GPL-3.0-or-later

//! Brillouin-zone sampling: Monkhorst–Pack meshes with time-reversal reduction.
//!
//! k-points are what remove the Γ-only restriction described in
//! [`crate::pbc::scf::run_pm6_periodic`]. With a single k-point the real-space
//! density matrix cannot decay between cells; sampling `N_k` points makes
//! `P^T = Σ_k w_k e^{−ik·T} P(k)` decay as it should, so a small cell becomes
//! usable.
//!
//! Points are stored in **fractional** reciprocal coordinates, so `k·T` for an
//! integer lattice translation `T` is simply `2π k_frac · T` — no reciprocal
//! lattice needed at the point of use.

use crate::pbc::Cell;

/// A sampled k-point: fractional reciprocal coordinates and its weight.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct KPoint {
    /// Fractional coordinates in the reciprocal cell.
    pub frac: [f64; 3],
    /// Normalised weight; the weights of a mesh sum to 1.
    pub weight: f64,
}

impl KPoint {
    /// `k·T` in radians for the integer lattice translation `t`.
    #[inline]
    pub fn phase(&self, t: [i32; 3]) -> f64 {
        std::f64::consts::TAU
            * (self.frac[0] * t[0] as f64 + self.frac[1] * t[1] as f64 + self.frac[2] * t[2] as f64)
    }

    /// `true` when this point is its own time-reversal partner (`k ≡ −k`), so
    /// the Bloch matrices at it are real.
    pub fn is_time_reversal_invariant(&self) -> bool {
        self.frac
            .iter()
            .all(|f| (2.0 * f - (2.0 * f).round()).abs() < 1.0e-9)
    }
}

/// A Brillouin-zone sampling mesh.
#[derive(Clone, Debug)]
pub struct KMesh {
    pub points: Vec<KPoint>,
    /// The requested subdivisions per axis, kept for reporting.
    pub grid: [usize; 3],
    /// Whether the mesh was Γ-centred.
    pub gamma_centred: bool,
}

impl KMesh {
    /// The Γ point alone.
    pub fn gamma() -> Self {
        Self {
            points: vec![KPoint {
                frac: [0.0; 3],
                weight: 1.0,
            }],
            grid: [1, 1, 1],
            gamma_centred: true,
        }
    }

    /// A Monkhorst–Pack mesh, reduced by time-reversal symmetry (`k` and `−k`
    /// give complex-conjugate Bloch matrices and therefore the same
    /// contribution, so only one of each pair is kept, with doubled weight).
    ///
    /// Non-periodic axes are forced to a single point regardless of `grid`: a
    /// direction with no translational symmetry has no Brillouin zone to sample.
    pub fn monkhorst_pack(cell: &Cell, grid: [usize; 3], gamma_centred: bool) -> Self {
        let n = [
            if cell.pbc[0] { grid[0].max(1) } else { 1 },
            if cell.pbc[1] { grid[1].max(1) } else { 1 },
            if cell.pbc[2] { grid[2].max(1) } else { 1 },
        ];
        let coord = |i: usize, ni: usize| -> f64 {
            if ni <= 1 {
                return 0.0;
            }
            let x = if gamma_centred {
                i as f64 / ni as f64
            } else {
                // Classic Monkhorst-Pack: (2i - n + 1) / 2n.
                (2.0 * i as f64 - ni as f64 + 1.0) / (2.0 * ni as f64)
            };
            // Fold into [-1/2, 1/2).
            let y = x - (x + 0.5).floor();
            if y >= 0.5 {
                y - 1.0
            } else {
                y
            }
        };

        let mut raw: Vec<[f64; 3]> = Vec::new();
        for i in 0..n[0] {
            for j in 0..n[1] {
                for k in 0..n[2] {
                    raw.push([coord(i, n[0]), coord(j, n[1]), coord(k, n[2])]);
                }
            }
        }

        // Time-reversal reduction: fold each k onto whichever of ±k comes first
        // in a canonical ordering, accumulating weights.
        let total = raw.len() as f64;
        let mut points: Vec<KPoint> = Vec::new();
        'outer: for f in raw {
            for existing in points.iter_mut() {
                if same_k(existing.frac, f) || same_k(existing.frac, [-f[0], -f[1], -f[2]]) {
                    existing.weight += 1.0 / total;
                    continue 'outer;
                }
            }
            points.push(KPoint {
                frac: f,
                weight: 1.0 / total,
            });
        }

        Self {
            points,
            grid: n,
            gamma_centred,
        }
    }

    pub fn len(&self) -> usize {
        self.points.len()
    }
    pub fn is_empty(&self) -> bool {
        self.points.is_empty()
    }

    /// Weights must sum to 1 — the invariant every Brillouin-zone average relies
    /// on.
    pub fn weight_sum(&self) -> f64 {
        self.points.iter().map(|p| p.weight).sum()
    }
}

/// Two fractional k-points equal modulo a reciprocal lattice vector.
fn same_k(a: [f64; 3], b: [f64; 3]) -> bool {
    (0..3).all(|i| {
        let d = a[i] - b[i];
        (d - d.round()).abs() < 1.0e-9
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn cubic() -> Cell {
        Cell::cubic(10.0)
    }

    #[test]
    fn gamma_mesh_is_a_single_unit_weight_point() {
        let m = KMesh::gamma();
        assert_eq!(m.len(), 1);
        assert_eq!(m.points[0].frac, [0.0; 3]);
        assert!((m.weight_sum() - 1.0).abs() < 1.0e-12);
        assert!(m.points[0].is_time_reversal_invariant());
    }

    /// Weights must always sum to one, whatever the grid or reduction.
    #[test]
    fn weights_sum_to_one() {
        for grid in [[1, 1, 1], [2, 2, 2], [3, 1, 1], [4, 3, 2], [5, 5, 5]] {
            for centred in [true, false] {
                let m = KMesh::monkhorst_pack(&cubic(), grid, centred);
                assert!(
                    (m.weight_sum() - 1.0).abs() < 1.0e-12,
                    "grid {grid:?} centred {centred}: weights sum to {}",
                    m.weight_sum()
                );
            }
        }
    }

    /// Time-reversal reduction must actually reduce, and by the right amount:
    /// a 4x4x4 Γ-centred mesh has 64 points, of which 8 are their own partners,
    /// so the reduced count is 8 + (64 − 8)/2 = 36.
    #[test]
    fn time_reversal_reduction_halves_the_general_points() {
        let m = KMesh::monkhorst_pack(&cubic(), [4, 4, 4], true);
        assert_eq!(m.len(), 36, "reduced 4x4x4 mesh should have 36 points");
        let invariant = m
            .points
            .iter()
            .filter(|p| p.is_time_reversal_invariant())
            .count();
        assert_eq!(invariant, 8, "4x4x4 has 8 time-reversal-invariant points");
        assert!((m.weight_sum() - 1.0).abs() < 1.0e-12);
    }

    /// A non-periodic axis has no Brillouin zone: it must collapse to one point
    /// however many subdivisions are asked for.
    #[test]
    fn non_periodic_axes_are_not_sampled() {
        let slab = Cell::cubic(10.0).with_pbc([true, true, false]);
        let m = KMesh::monkhorst_pack(&slab, [4, 4, 4], true);
        assert_eq!(m.grid, [4, 4, 1]);
        assert!(m.points.iter().all(|p| p.frac[2] == 0.0));
        let wire = Cell::cubic(10.0).with_pbc([true, false, false]);
        let m = KMesh::monkhorst_pack(&wire, [6, 6, 6], true);
        assert_eq!(m.grid, [6, 1, 1]);
        assert!(m
            .points
            .iter()
            .all(|p| p.frac[1] == 0.0 && p.frac[2] == 0.0));
    }

    /// A 1x1x1 mesh is the Γ point, whichever convention is used.
    #[test]
    fn unit_grid_is_gamma() {
        for centred in [true, false] {
            let m = KMesh::monkhorst_pack(&cubic(), [1, 1, 1], centred);
            assert_eq!(m.len(), 1);
            assert_eq!(m.points[0].frac, [0.0; 3]);
        }
    }

    /// The phase `k·T` must be `2π` times the fractional dot product, and must
    /// be a multiple of `2π` at Γ (so every Bloch sum reduces to a plain sum).
    #[test]
    fn phases_are_consistent() {
        let g = KPoint {
            frac: [0.0; 3],
            weight: 1.0,
        };
        for t in [[1, 0, 0], [0, 2, -3], [-1, -1, 1]] {
            assert_eq!(g.phase(t), 0.0);
        }
        let k = KPoint {
            frac: [0.5, 0.0, 0.0],
            weight: 1.0,
        };
        assert!((k.phase([1, 0, 0]) - std::f64::consts::PI).abs() < 1.0e-12);
        assert!((k.phase([2, 0, 0]) - std::f64::consts::TAU).abs() < 1.0e-12);
    }

    /// The zone-boundary point of an even mesh is its own time-reversal partner
    /// (`k = −k` modulo a reciprocal lattice vector), which is what lets the
    /// Bloch matrices there be treated as real.
    #[test]
    fn zone_boundary_points_are_time_reversal_invariant() {
        let half = KPoint {
            frac: [0.5, 0.5, 0.0],
            weight: 1.0,
        };
        assert!(half.is_time_reversal_invariant());
        let general = KPoint {
            frac: [0.25, 0.0, 0.0],
            weight: 1.0,
        };
        assert!(!general.is_time_reversal_invariant());
    }
}
