// SPDX-License-Identifier: GPL-3.0-or-later

//! Geometry relaxation of a periodic cell: ions, lattice, or both.
//!
//! Until 0.2.6 this did not exist at any level. `optimizer::optimize` takes no [`Cell`], and
//! the Rust CLI, the Python CLI and the ASE calculator each refused a periodic system and
//! pointed at ASE's `FrechetCellFilter`. That is a perfectly good route — it is still there,
//! still documented, and it is what the polyethylene example in the README uses — but it
//! meant the crate could compute an analytic stress and could not use it.
//!
//! # Coordinates
//!
//! Ions move in **fractional** coordinates, so relaxing the lattice carries them with it
//! rather than leaving them behind at fixed Cartesian positions. The lattice moves through a
//! symmetric **strain** `ε`, applied as `A = (I + ε) A₀` to the vectors of the cell the
//! relaxation started from, with the six Voigt components as the variables. Strain rather
//! than the nine lattice components because `∂E/∂ε` follows from what
//! [`crate::pbc::kgradient`] already computes, and because it cannot rotate the cell —
//! a rotation costs no energy, so leaving it in the variable set gives the optimizer three
//! flat directions to wander along.
//!
//! The two blocks are scaled to comparable magnitudes before being handed to L-BFGS: an ionic
//! gradient is eV/Bohr and a strain derivative is eV per unit strain, and a quasi-Newton
//! method with one Hessian estimate over both would otherwise be solving a badly conditioned
//! problem for no reason. The scale factor is a length, `V^{1/3}`, so the strain variables
//! carry the same units as the coordinates.
//!
//! # The discontinuity this cannot fix
//!
//! The periodic energy is **not continuous in the lattice parameter**: the integral sum runs
//! to a fixed radius, so a shell of images crosses that radius at some cell size and the
//! energy steps — 0.517 eV on cubic SrTiO₃ between scale factors 1.0008 and 1.0010, measured
//! in 0.2.5 and recorded in the changelog. A cell relaxation walks straight into it.
//!
//! A single pair of atoms does the same when they move at a fixed cell, by some meV in a polar
//! crystal. So the pairs in range are held fixed while the geometry relaxes and are chosen anew
//! afterwards. [`PeriodicRelaxResult::cutoff_shell_crossed`] reports that a shell crossed, or that
//! the geometry is converged with the pairs it was relaxed with and not quite with its own: forces
//! computed there afresh can then exceed `fmax`, by some 0.01 eV/Å. The cure is a tapered cutoff,
//! which changes every periodic number in the library.

use crate::error::{Pm6Error, Result};
use crate::lbfgs::{self, Evaluation, LbfgsOptions};
use crate::math::{Mat3, Vec3};
use crate::params::Pm6Parameters;
use crate::pbc::kgradient::kpoint_gradient;
use crate::pbc::kpoints::coarsest_mesh;
use crate::pbc::kscf::{refuse_double_counting, KpointOptions, KpointResult};
use crate::pbc::Cell;
use crate::system::Molecule;

/// Which degrees of freedom move.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum RelaxMode {
    /// Ions only; the lattice is held fixed.
    #[default]
    Ions,
    /// Lattice only; ions ride along at fixed fractional coordinates.
    Cell,
    /// Both.
    All,
}

#[derive(Clone, Debug)]
pub struct RelaxOptions {
    pub mode: RelaxMode,
    pub max_iter: usize,
    /// Convergence on the largest force component (eV/Bohr).
    pub fmax: f64,
    /// Convergence on the largest stress component (eV/Bohr³). Ignored for
    /// [`RelaxMode::Ions`]. In a chain or a slab the force is taken over the space that the atoms
    /// fill and not over the vacuum, so the size of the box does not matter.
    pub smax: f64,
    /// L-BFGS history length.
    pub history: usize,
    /// Which Voigt strain components may move, in ASE's `xx yy zz yz xz xy` order. A
    /// non-periodic axis is masked off regardless: straining a direction with no lattice
    /// vector to strain is not a degree of freedom. Mirrors `FrechetCellFilter(mask=…)`, so
    /// "relax the c axis only" is `[false, false, true, false, false, false]`.
    pub cell_mask: [bool; 6],
}

impl Default for RelaxOptions {
    fn default() -> Self {
        Self {
            mode: RelaxMode::Ions,
            max_iter: 200,
            fmax: 1.0e-3,
            smax: 1.0e-5,
            history: 8,
            cell_mask: [true; 6],
        }
    }
}

#[derive(Clone, Debug)]
pub struct RelaxStep {
    /// What the relaxation minimizes: `E − TS`, which is `E` without smearing.
    pub energy_ev: f64,
    pub max_force: f64,
    pub max_stress: f64,
    pub cell: Cell,
    pub positions: Vec<Vec3>,
}

#[derive(Clone, Debug)]
pub struct PeriodicRelaxResult {
    pub molecule: Molecule,
    pub cell: Cell,
    pub scf: KpointResult,
    pub converged: bool,
    pub iterations: usize,
    pub max_force: f64,
    /// The largest component that may relax, or of all in [`RelaxMode::Ions`], counted as for
    /// [`RelaxOptions::smax`]: without the vacuum around a chain or a slab.
    pub max_stress: f64,
    pub stress_voigt: [f64; 6],
    /// A shell of periodic images crossed the integral cutoff during the relaxation, so the
    /// energy surface it walked over has a step in it. See the module documentation.
    pub cutoff_shell_crossed: bool,
    /// The cell has shrunk until the k-mesh is too coarse for it, and this is the coarsest one
    /// that would do. The run is then not [`converged`](Self::converged): start again from here.
    pub mesh_needed: Option<[usize; 3]>,
    pub trajectory: Vec<RelaxStep>,
}

/// The furthest an atom may move in one trial step (Bohr), and the most that a cell may strain.
const LONGEST_MOVE: f64 = 0.6;
const LARGEST_STRAIN: f64 = 0.05;
/// A cell may shrink by this much past the size that the k-mesh needs before the run ends.
const ROOM_FOR_THE_MESH: f64 = 0.05;

/// Voigt index `(row, col)` pairs, in ASE's `xx yy zz yz xz xy` order.
const VOIGT: [(usize, usize); 6] = [(0, 0), (1, 1), (2, 2), (1, 2), (0, 2), (0, 1)];

/// Element `(row, col)` of a column-major [`Mat3`].
#[inline]
fn at(m: Mat3, r: usize, c: usize) -> f64 {
    m.col[c].get(r)
}

/// `(I + ε) A₀`, with `ε` symmetric and built from six Voigt components.
///
/// The off-diagonal Voigt components are engineering shear strains, so each contributes half
/// to both symmetric matrix entries — the same convention the stress is reported in, which is
/// what makes `∂E/∂ε_voigt` the quantity `kpoint_gradient` returns.
fn strained(base: Mat3, eps: &[f64; 6]) -> Mat3 {
    let mut e = [[0.0_f64; 3]; 3];
    for (v, &(r, c)) in VOIGT.iter().enumerate() {
        if r == c {
            e[r][c] += eps[v];
        } else {
            e[r][c] += 0.5 * eps[v];
            e[c][r] += 0.5 * eps[v];
        }
    }
    for (i, row) in e.iter_mut().enumerate() {
        row[i] += 1.0;
    }
    Mat3::from_columns(
        Vec3::new(e[0][0], e[1][0], e[2][0]),
        Vec3::new(e[0][1], e[1][1], e[2][1]),
        Vec3::new(e[0][2], e[1][2], e[2][2]),
    )
    .mul_mat(base)
}

/// The projector on the line, plane or space that the periodic lattice vectors span.
fn periodic_projector(cell: &Cell) -> [[f64; 3]; 3] {
    let mut axes: Vec<Vec3> = Vec::new();
    for i in (0..3).filter(|&i| cell.pbc[i]) {
        let mut v = cell.vector(i);
        for u in &axes {
            v = v - *u * v.dot(*u);
        }
        let n = v.norm();
        if n > 1.0e-9 * cell.vector(i).norm() {
            axes.push(v / n);
        }
    }
    let mut p = [[0.0; 3]; 3];
    for (i, row) in p.iter_mut().enumerate() {
        for (j, x) in row.iter_mut().enumerate() {
            *x = axes.iter().map(|u| u.get(i) * u.get(j)).sum();
        }
    }
    p
}

/// `P ε P` for a symmetric tensor in Voigt components, the shears being engineering strains.
fn within(p: [[f64; 3]; 3], voigt: [f64; 6]) -> [f64; 6] {
    let mut full = [[0.0; 3]; 3];
    for (v, &(r, c)) in VOIGT.iter().enumerate() {
        let x = if r == c { voigt[v] } else { 0.5 * voigt[v] };
        full[r][c] = x;
        full[c][r] = x;
    }
    VOIGT.map(|(r, c)| {
        let mut sum = 0.0;
        for (i, row) in full.iter().enumerate() {
            for (j, x) in row.iter().enumerate() {
                sum += p[r][i] * x * p[j][c];
            }
        }
        if r == c {
            sum
        } else {
            2.0 * sum
        }
    })
}

/// The components of a stress that a strain `P ε P` works against, in Voigt order.
fn stress_within(p: [[f64; 3]; 3], voigt: [f64; 6]) -> [f64; 6] {
    // A stress counts its shears once, and the projector takes care of itself.
    let mut doubled = voigt;
    doubled[3..].iter_mut().for_each(|x| *x *= 2.0);
    let mut out = within(p, doubled);
    out[3..].iter_mut().for_each(|x| *x *= 0.5);
    out
}

/// How many times larger the cell of a chain or a slab is than the space its atoms take up.
///
/// The stress is a force over a face of the cell, vacuum included, so the same pull on a chain is a
/// smaller stress in a wider box. Times this factor it no longer depends on the box.
fn vacuum_factor(molecule: &Molecule, cell: &Cell) -> f64 {
    /// Room for the electrons around the outermost nuclei (Bohr).
    const SKIN: f64 = 3.0;
    let p = periodic_projector(cell);
    let across: Vec<Vec3> = molecule
        .atoms
        .iter()
        .map(|a| {
            let r = a.position;
            let along = [0, 1, 2].map(|i| (0..3).map(|j| p[i][j] * r.get(j)).sum::<f64>());
            r - Vec3::new(along[0], along[1], along[2])
        })
        .collect();
    let middle = across.iter().fold(Vec3::zero(), |m, r| m + *r) / across.len().max(1) as f64;
    let radius = SKIN
        + across
            .iter()
            .map(|r| (*r - middle).norm())
            .fold(0.0_f64, f64::max);
    let periodic: Vec<Vec3> = (0..3)
        .filter(|&i| cell.pbc[i])
        .map(|i| cell.vector(i))
        .collect();
    let taken = match periodic[..] {
        [a] => a.norm() * std::f64::consts::PI * radius * radius,
        [a, b] => a.cross(b).norm() * 2.0 * radius,
        _ => return 1.0,
    };
    (cell.volume().abs() / taken).max(1.0)
}

/// Relax a periodic system.
///
/// What falls is the free energy `E − TS` when the occupations are smeared: the forces and the
/// stress are its derivatives, not those of `E`.
pub fn relax_periodic(
    molecule: &Molecule,
    params: &Pm6Parameters,
    cell: &Cell,
    options: &KpointOptions,
    relax: &RelaxOptions,
) -> Result<PeriodicRelaxResult> {
    if cell.dimensionality() == 0 {
        return Err(Pm6Error::InvalidInput(
            "relax_periodic needs at least one periodic direction; use optimizer::optimize for \
             a molecule"
                .to_string(),
        ));
    }
    let nat = molecule.atoms.len();
    let base = cell.vectors;
    let inv = base.inverse().ok_or_else(|| {
        Pm6Error::InvalidInput("the lattice vectors are singular; the cell has no volume".into())
    })?;

    // Which strain components are free: the caller's mask, and never an axis with no lattice.
    //
    // The mask counts Cartesian components and `pbc` counts lattice vectors, and nothing makes the
    // i-th vector lie along the i-th axis. What a strain may touch is the line or the plane the
    // periodic vectors span, whichever way it points.
    let span = periodic_projector(cell);
    let mut mask = relax.cell_mask;
    if relax.mode == RelaxMode::Ions {
        mask = [false; 6];
    }
    for (v, free) in mask.iter_mut().enumerate() {
        let mut unit = [0.0; 6];
        unit[v] = 1.0;
        *free &= within(span, unit).iter().any(|x| x.abs() > 1.0e-12);
    }
    let move_ions = relax.mode != RelaxMode::Cell;
    // The sampling is checked for the cell the run starts from and again for the one it ends in.
    // In between a cell that shrinks a little past the limit must not stop the line search.
    let grid = options.mesh.grid;
    let too_coarse = |molecule: &Molecule, cell: &Cell| {
        let needed = coarsest_mesh(molecule, cell, options.integral_cutoff);
        (!options.allow_undersampled_cell && (0..3).any(|i| grid[i].max(1) < needed[i]))
            .then_some(needed)
    };
    let undersampled_on_purpose = options.allow_undersampled_cell;
    let mut sampled = options.clone();
    sampled.allow_undersampled_cell |= too_coarse(molecule, cell).is_none();
    let options = &sampled;

    // Fractional coordinates, so the ions ride with the lattice.
    let frac0: Vec<Vec3> = molecule
        .atoms
        .iter()
        .map(|a| inv.mul_vec(a.position))
        .collect();

    // The strain block is scaled by a length so both blocks reach L-BFGS in comparable units;
    // a shared inverse-Hessian estimate over eV/Bohr and eV-per-unit-strain would otherwise be
    // conditioned by the cell size.
    let scale = cell.volume().abs().cbrt().max(1.0);

    let mut x0 = Vec::with_capacity(3 * nat + 6);
    for f in &frac0 {
        x0.extend_from_slice(&[f.x, f.y, f.z]);
    }
    x0.extend_from_slice(&[0.0; 6]);

    let shells0 = cell.image_shifts(options.integral_cutoff).len();
    let mut shells_seen = vec![shells0];

    let build = |x: &[f64]| -> (Molecule, Cell) {
        let eps = within(
            span,
            [0, 1, 2, 3, 4, 5].map(|v| if mask[v] { x[3 * nat + v] / scale } else { 0.0 }),
        );
        let vectors = strained(base, &eps);
        let mut mol = molecule.clone();
        for (i, atom) in mol.atoms.iter_mut().enumerate() {
            let f = if move_ions {
                Vec3::new(x[3 * i], x[3 * i + 1], x[3 * i + 2])
            } else {
                frac0[i]
            };
            atom.position = vectors.mul_vec(f);
        }
        (
            mol,
            Cell {
                vectors,
                pbc: cell.pbc,
            },
        )
    };

    let fixed_cell = mask == [false; 6];
    let residual = |g: &crate::pbc::kgradient::KpointGradient, at: (&Molecule, &Cell)| {
        let stress = stress_within(span, g.stress_voigt);
        let max_stress = (0..6)
            .filter(|&v| fixed_cell || mask[v])
            .map(|v| stress[v].abs())
            .fold(0.0_f64, f64::max);
        (g.max_gradient, max_stress * vacuum_factor(at.0, at.1))
    };
    // The forces count only if the atoms are free to follow them.
    let met = |max_force: f64, max_stress: f64| {
        (!move_ions || max_force < relax.fmax) && (fixed_cell || max_stress < relax.smax)
    };

    // Within a pass the image pairs are those of its first geometry: a pair that passes the cutoff
    // makes a step in the energy, small as it is, that no line search gets over. A pass that has
    // converged is followed by another unless its last geometry, with its own pairs, is converged
    // too. Pairs can change back and forth for ever, so the third pass is the last.
    let mut x = x0;
    let mut steps = Vec::new();
    let mut iterations = 0;
    let mut out;
    let mut last;
    let mut pass = 0;
    let mut pairs_changed = false;
    let mut restarted = false;
    loop {
        pass += 1;
        let mut frozen = options.clone();
        let own_pairs = |x: &[f64]| {
            let (m, cell) = build(x);
            Some(std::sync::Arc::new(crate::neighbors::PairsOf {
                positions: m.atoms.iter().map(|a| a.position).collect(),
                cell,
            }))
        };
        frozen.pairs_as_at = own_pairs(&x);
        out = lbfgs::minimize_within(
            x,
            &LbfgsOptions {
                max_iter: relax.max_iter - iterations,
                // The line search and the L-BFGS update work on the packed vector, so its
                // convergence test would mix forces and stresses. Each evaluation says instead
                // whether the two physical criteria are met.
                gtol: 0.0,
                history: relax.history,
            },
            // An unbounded trial can flatten the cell until it holds more images than memory.
            |x, d| {
                let vectors = build(x).1.vectors;
                let moved = (0..nat)
                    .filter(|_| move_ions)
                    .map(|i| {
                        vectors
                            .mul_vec(Vec3::new(d[3 * i], d[3 * i + 1], d[3 * i + 2]))
                            .norm()
                    })
                    .fold(0.0_f64, f64::max);
                let strain = d[3 * nat..]
                    .iter()
                    .fold(0.0_f64, |m, e| m.max(e.abs() / scale));
                (LONGEST_MOVE / moved.max(LONGEST_MOVE))
                    .min(LARGEST_STRAIN / strain.max(LARGEST_STRAIN))
            },
            |x| {
                let (mol, c) = build(x);
                shells_seen.push(c.image_shifts(options.integral_cutoff).len());
                let g = kpoint_gradient(&mol, params, &c, &frozen)?;
                let (max_force, max_stress) = residual(&g, (&mol, &c));

                // dE/d(fractional) = A^T dE/d(cartesian), since r = A f.
                let vectors = c.vectors;
                let mut grad = Vec::with_capacity(3 * nat + 6);
                let at_t = vectors.transpose();
                for gi in &g.gradient {
                    let f = at_t.mul_vec(*gi);
                    let block = if move_ions {
                        [f.x, f.y, f.z]
                    } else {
                        [0.0, 0.0, 0.0]
                    };
                    grad.extend_from_slice(&block);
                }
                // `∂E/∂ε` for a shear counts both of its symmetric entries and an engineering strain
                // puts half of itself into each, so every component is taken as it stands.
                // It is the derivative by a strain of this cell, `A' = (I + δ) A`, while the
                // variables strain the first one: `δ = dε (I + ε)⁻¹`.
                let strain = vectors.mul_mat(inv);
                let back = strain.inverse().ok_or_else(|| {
                    Pm6Error::InvalidInput("the strained cell has no volume".into())
                })?;
                let by_strain = g.strain_derivative.mul_mat(back.transpose());
                let d = stress_within(
                    span,
                    VOIGT.map(|(r, c)| 0.5 * (at(by_strain, r, c) + at(by_strain, c, r))),
                );
                for (v, d) in d.into_iter().enumerate() {
                    grad.push(if mask[v] { d / scale } else { 0.0 });
                }
                // Well below the size that the mesh is good for, the missing sampling pulls the cell
                // together without end.
                let mut wider = mol.clone();
                for atom in &mut wider.atoms {
                    atom.position = atom.position * (1.0 + ROOM_FOR_THE_MESH);
                }
                let room = Mat3::identity().scale(ROOM_FOR_THE_MESH);
                let lost = !fixed_cell && too_coarse(&wider, &c.strained(room)).is_some();
                Ok(Evaluation {
                    value: g.scf.total_ev + g.scf.entropy_ev,
                    gradient: grad,
                    done: lost || met(max_force, max_stress),
                    extra: Box::new(g),
                })
            },
        )?;
        iterations += out.iterations;
        x = out.x.clone();
        let (mol, c) = build(&x);
        last = kpoint_gradient(&mol, params, &c, options)?;
        let (max_force, max_stress) = residual(&out.extra, (&mol, &c));
        let settled = met(max_force, max_stress);
        steps.extend(std::mem::take(&mut out.trajectory));
        let (max_force, max_stress) = residual(&last, (&mol, &c));
        if met(max_force, max_stress) {
            break;
        }
        if !settled && !fixed_cell && too_coarse(&mol, &c).is_some() {
            pairs_changed = (last.scf.total_ev - out.extra.scf.total_ev).abs() > 1.0e-6;
            last = (*out.extra).clone();
            break;
        }
        // A line search that finds nothing downhill often had a poor Hessian: once more without it.
        if !settled && !restarted && out.iterations > 1 && iterations < relax.max_iter {
            restarted = true;
            pass -= 1;
            continue;
        }
        if !settled || pass == 3 || iterations >= relax.max_iter {
            let shift = last.scf.total_ev - out.extra.scf.total_ev;
            pairs_changed = settled || shift.abs() > 1.0e-6;
            last = (*out.extra).clone();
            break;
        }
    }

    let (mol, final_cell) = build(&x);
    let g = &last;
    let (max_force, max_stress) = residual(g, (&mol, &final_cell));
    let coarse = too_coarse(&mol, &final_cell);
    let converged = met(max_force, max_stress) && coarse.is_none();
    if !undersampled_on_purpose && coarse.is_none() {
        // Within the run this check is off, as it is for `too_coarse`.
        let mut checked = options.clone();
        checked.allow_undersampled_cell = false;
        refuse_double_counting(&mol, params, &final_cell, &checked, &g.scf)?;
    }

    let trajectory = steps
        .iter()
        .map(|s| {
            let (m, c) = build(&s.x);
            RelaxStep {
                energy_ev: s.value,
                max_force: s.extra.max_gradient,
                max_stress: residual(&s.extra, (&m, &c)).1,
                cell: c,
                positions: m.atoms.iter().map(|a| a.position).collect(),
            }
        })
        .collect();

    Ok(PeriodicRelaxResult {
        molecule: mol,
        cell: final_cell,
        scf: g.scf.clone(),
        converged,
        iterations,
        max_force,
        max_stress,
        stress_voigt: g.stress_voigt,
        cutoff_shell_crossed: pairs_changed || shells_seen.iter().any(|n| *n != shells0),
        mesh_needed: coarse,
        trajectory,
    })
}
