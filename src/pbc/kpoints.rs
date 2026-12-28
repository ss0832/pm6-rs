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

/// The `i`th of `n` points along one axis of the zone, in `[-1/2, 1/2)`.
pub(crate) fn mp_coordinate(i: usize, n: usize, gamma_centred: bool) -> f64 {
    if n <= 1 {
        return 0.0;
    }
    let x = if gamma_centred {
        i as f64 / n as f64
    } else {
        // Classic Monkhorst-Pack: (2i - n + 1) / 2n.
        (2.0 * i as f64 - n as f64 + 1.0) / (2.0 * n as f64)
    };
    let y = x - (x + 0.5).floor();
    if y >= 0.5 {
        y - 1.0
    } else {
        y
    }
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
        let mut raw: Vec<[f64; 3]> = Vec::new();
        for i in 0..n[0] {
            for j in 0..n[1] {
                for k in 0..n[2] {
                    raw.push([
                        mp_coordinate(i, n[0], gamma_centred),
                        mp_coordinate(j, n[1], gamma_centred),
                        mp_coordinate(k, n[2], gamma_centred),
                    ]);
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

/// Bonds over which the density of two atoms is large enough to matter: the two oxygens of CO2, the
/// para carbons of benzene.
const BONDS_APART: usize = 3;

/// The pairs of neighbouring atoms near enough for a bond, images included.
fn bonded_pairs(
    molecule: &crate::system::Molecule,
    cell: &Cell,
) -> Vec<crate::neighbors::PairImage> {
    use crate::corrections::heat::covalent_radius;
    let positions: Vec<crate::math::Vec3> = molecule.atoms.iter().map(|a| a.position).collect();
    let limit = |i: usize, j: usize| {
        1.3 * (covalent_radius(molecule.atoms[i].z) + covalent_radius(molecule.atoms[j].z))
    };
    let longest = molecule
        .atoms
        .iter()
        .map(|a| 2.6 * covalent_radius(a.z))
        .fold(0.0, f64::max);
    crate::neighbors::NeighborList::build(&positions, Some(cell), longest)
        .pairs()
        .iter()
        .filter(|p| p.r <= limit(p.i, p.j))
        .copied()
        .collect()
}

/// For a cell that holds whole molecules or atoms, the lattice translation of each atom that puts
/// every molecule in one piece, and the number of its molecule. `None` where a chain of bonds leads
/// on from cell to cell.
pub(crate) fn whole_molecules(
    molecule: &crate::system::Molecule,
    cell: &Cell,
) -> Option<(Vec<[i32; 3]>, Vec<usize>)> {
    let mut group = vec![0; molecule.atoms.len()];
    let bonds = bonded_pairs(molecule, cell);
    let mut at: Vec<Option<[i32; 3]>> = vec![None; molecule.atoms.len()];
    for start in 0..at.len() {
        if at[start].is_some() {
            continue;
        }
        at[start] = Some([0; 3]);
        group[start] = start;
        let mut todo = vec![start];
        while let Some(i) = todo.pop() {
            let here = at[i]?;
            for p in &bonds {
                let ends = [(p.i, p.j, 1), (p.j, p.i, -1)];
                for (_, to, sign) in ends.into_iter().filter(|(from, _, _)| *from == i) {
                    let there = [0, 1, 2].map(|k| here[k] + sign * p.image[k]);
                    match at[to] {
                        None => {
                            at[to] = Some(there);
                            group[to] = start;
                            todo.push(to);
                        }
                        Some(seen) if seen != there => return None,
                        Some(_) => {}
                    }
                }
            }
        }
    }
    Some((at.into_iter().collect::<Option<Vec<_>>>()?, group))
}

/// The same in a molecule with conjugated double bonds, as far as the automatic mesh looks.
const CONJUGATED_BONDS_APART: usize = 12;

/// How far apart (Bohr), along each axis, two atoms are at most that up to `bonds_apart` bonds
/// connect.
fn density_reach(molecule: &crate::system::Molecule, cell: &Cell, bonds_apart: usize) -> [f64; 3] {
    let positions: Vec<crate::math::Vec3> = molecule.atoms.iter().map(|a| a.position).collect();
    let pairs = bonded_pairs(molecule, cell);
    [0, 1, 2].map(|axis| {
        let normal = cell
            .vector((axis + 1) % 3)
            .cross(cell.vector((axis + 2) % 3));
        // Each bond in the direction in which it runs up the axis; every path has such a mirror.
        let bonds: Vec<(usize, usize, f64)> = pairs
            .iter()
            .flat_map(|p| {
                let s = crate::math::Vec3::new(p.shift[0], p.shift[1], p.shift[2]);
                let up = (positions[p.j] + s - positions[p.i]).dot(normal) / normal.norm();
                [(p.i, p.j, up), (p.j, p.i, -up)]
            })
            .collect();
        // The furthest that a path of so many bonds gets from each atom.
        let mut far = vec![0.0_f64; positions.len()];
        for _ in 0..bonds_apart {
            let mut next = far.clone();
            for &(i, j, up) in &bonds {
                next[i] = next[i].max(up + far[j]);
            }
            far = next;
        }
        far.into_iter().fold(0.0, f64::max)
    })
}

/// The coarsest mesh this cell can be sampled with, given the range of its integrals.
///
/// A mesh of `n` points treats the crystal as if it repeated after `n` cells, so the density
/// between two atoms is the same whether they are neighbours or `n` cells further apart. The
/// integrals must not reach that far: between an atom and its own `n`-th image, and between atoms
/// of one group, where the partner on the other side is nearer by the distance between the two.
pub fn coarsest_mesh(
    molecule: &crate::system::Molecule,
    cell: &Cell,
    integral_cutoff: f64,
) -> [usize; 3] {
    let reach = density_reach(molecule, cell, BONDS_APART);
    [0, 1, 2].map(|i| {
        let width = cell.perpendicular_width(i);
        if cell.pbc[i] && width > 0.0 {
            // An image exactly at the cutoff is still in range, so the cells have to go past it.
            (((integral_cutoff + reach[i]) / width * (1.0 + 1.0e-9)).floor() + 1.0) as usize
        } else {
            1
        }
    })
}

/// The length along each axis of the longest pair of atoms that a stretched bond could join, or that
/// lie in one molecule and could be conjugated.
fn contact_reach(molecule: &crate::system::Molecule, cell: &Cell) -> [f64; 3] {
    const STRETCHED: f64 = 8.0;
    let at: Vec<crate::math::Vec3> = molecule.atoms.iter().map(|a| a.position).collect();
    let list = crate::neighbors::NeighborList::build(&at, Some(cell), STRETCHED);
    let conjugated = if whole_molecules(molecule, cell).is_some() {
        density_reach(molecule, cell, CONJUGATED_BONDS_APART)
    } else {
        [0.0; 3]
    };
    [0, 1, 2].map(|axis| {
        let normal = cell
            .vector((axis + 1) % 3)
            .cross(cell.vector((axis + 2) % 3));
        list.pairs()
            .iter()
            .map(|p| {
                let s = crate::math::Vec3::new(p.shift[0], p.shift[1], p.shift[2]);
                (at[p.j] + s - at[p.i]).dot(normal).abs() / normal.norm()
            })
            .fold(conjugated[axis], f64::max)
    })
}

/// The mesh that is taken where the caller names none: [`coarsest_mesh`], with 5 Bohr more to
/// spare along each axis that needs more than one point, and with room for stretched
/// bonds and conjugated molecules.
pub fn automatic_mesh(
    molecule: &crate::system::Molecule,
    cell: &Cell,
    integral_cutoff: f64,
) -> [usize; 3] {
    let least = coarsest_mesh(molecule, cell, integral_cutoff);
    let ample = coarsest_mesh(molecule, cell, integral_cutoff + 5.0);
    let contact = contact_reach(molecule, cell);
    [0, 1, 2].map(|i| {
        let width = cell.perpendicular_width(i);
        let apart = if cell.pbc[i] && width > 0.0 {
            ((integral_cutoff + contact[i]) / width).floor() as usize + 1
        } else {
            1
        };
        apart.max(if least[i] > 1 { ample[i] } else { 1 })
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Methane at 8 Å: an atom's own image two cells on lies beyond the integrals, the other end
    /// of a C–H bond does not, and the energy at n = 2 is 5.4 eV off.
    #[test]
    fn the_coarsest_mesh_counts_the_length_of_a_bond() {
        let ang = 1.0 / crate::constants::BOHR_TO_ANGSTROM;
        let xyz = "5\nmethane\nC 0 0 0\nH 0.63 0.63 0.63\nH -0.63 -0.63 0.63\n\
                   H -0.63 0.63 -0.63\nH 0.63 -0.63 -0.63\n";
        let methane = crate::system::Molecule::from_xyz_str(xyz, 0.0).unwrap();
        let mesh = |edge: f64| coarsest_mesh(&methane, &Cell::cubic(edge * ang), 30.0);
        assert_eq!(mesh(6.0), [3, 3, 3]);
        assert_eq!(mesh(8.0), [3, 3, 3]);
        assert_eq!(mesh(10.0), [2, 2, 2]);
        // The two oxygens of CO2 share a density of their own.
        let co2 = "3\nCO2\nC 0 0 0\nO 1.18 0 0\nO -1.18 0 0\n";
        let co2 = crate::system::Molecule::from_xyz_str(co2, 0.0).unwrap();
        let mesh = |edge: f64| coarsest_mesh(&co2, &Cell::cubic(edge * ang), 30.0);
        assert_eq!(mesh(9.0), [3, 2, 2]);
        assert_eq!(mesh(18.0), [2, 1, 1]);
        assert_eq!(mesh(18.3), [1, 1, 1]);
        // Written across the boundary it is the same crystal.
        let mut moved = methane.clone();
        moved.atoms[1].position.x -= 8.0 * ang;
        assert_eq!(
            coarsest_mesh(&moved, &Cell::cubic(8.0 * ang), 30.0),
            [3, 3, 3]
        );
    }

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
