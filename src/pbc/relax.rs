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
//! than the nine lattice components because `∂E/∂ε` is exactly what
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
//! This does not paper over it. `image_shifts(cutoff).len()` is a pure function of the cell,
//! so it changes exactly when a shell crosses — and [`PeriodicRelaxResult::cutoff_shell_crossed`]
//! reports whether that happened during the run. A relaxation that stalls with a large
//! residual stress and a crossed shell has stalled *on the step*, and saying so is more useful
//! than a converged-looking answer or an unexplained failure. The fix is a tapered cutoff,
//! which changes every periodic number in the library and is a release of its own.

use crate::error::{Pm6Error, Result};
use crate::lbfgs::{self, Evaluation, LbfgsOptions};
use crate::math::{Mat3, Vec3};
use crate::params::Pm6Parameters;
use crate::pbc::kgradient::kpoint_gradient;
use crate::pbc::kscf::{KpointOptions, KpointResult};
use crate::pbc::Cell;
use crate::system::Molecule;

/// Which degrees of freedom move.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum RelaxMode {
    /// Ions only; the lattice is held fixed. The safe default — it cannot meet the cutoff
    /// discontinuity, because that is a function of the cell alone.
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
    /// [`RelaxMode::Ions`].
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
    pub max_stress: f64,
    pub stress_voigt: [f64; 6],
    /// A shell of periodic images crossed the integral cutoff during the relaxation, so the
    /// energy surface it walked over has a step in it. See the module documentation.
    pub cutoff_shell_crossed: bool,
    pub trajectory: Vec<RelaxStep>,
}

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
fn strained(base: Mat3, eps: &[f64]) -> Mat3 {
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

/// Relax a periodic system.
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
    let mut mask = relax.cell_mask;
    if relax.mode == RelaxMode::Ions {
        mask = [false; 6];
    } else {
        for (v, &(r, c)) in VOIGT.iter().enumerate() {
            if !cell.pbc[r] || !cell.pbc[c] {
                mask[v] = false;
            }
        }
    }
    let move_ions = relax.mode != RelaxMode::Cell;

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
        let eps: Vec<f64> = (0..6)
            .map(|v| if mask[v] { x[3 * nat + v] / scale } else { 0.0 })
            .collect();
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

    let out = lbfgs::minimize(
        x0,
        &LbfgsOptions {
            max_iter: relax.max_iter,
            // The line search and the L-BFGS update work on the packed vector, so its
            // convergence test would mix forces and stresses. Convergence is decided below,
            // on the two physical criteria; this is set past anything either can reach so the
            // inner loop never stops on it.
            gtol: 0.0,
            history: relax.history,
        },
        |x| {
            let (mol, c) = build(x);
            shells_seen.push(c.image_shifts(options.integral_cutoff).len());
            let g = kpoint_gradient(&mol, params, &c, options)?;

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
            for (v, &(r, cc)) in VOIGT.iter().enumerate() {
                let d = if mask[v] {
                    at(g.strain_derivative, r, cc) / scale
                } else {
                    0.0
                };
                // Off-diagonal Voigt components collect both symmetric entries.
                grad.push(if r == cc { d } else { 2.0 * d });
            }
            Ok(Evaluation {
                value: g.scf.total_ev,
                gradient: grad,
                extra: Box::new(g),
            })
        },
    )?;

    let (mol, final_cell) = build(&out.x);
    let g = &out.extra;
    let max_force = g.max_gradient;
    let max_stress = VOIGT
        .iter()
        .enumerate()
        .filter(|(v, _)| mask[*v])
        .map(|(v, _)| g.stress_voigt[v].abs())
        .fold(0.0_f64, f64::max);
    let converged = max_force < relax.fmax && (mask == [false; 6] || max_stress < relax.smax);

    let trajectory = out
        .trajectory
        .iter()
        .map(|s| {
            let (m, c) = build(&s.x);
            RelaxStep {
                energy_ev: s.value,
                max_force: s.extra.max_gradient,
                max_stress: s
                    .extra
                    .stress_voigt
                    .iter()
                    .fold(0.0_f64, |a, v| a.max(v.abs())),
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
        iterations: out.iterations,
        max_force,
        max_stress,
        stress_voigt: g.stress_voigt,
        cutoff_shell_crossed: shells_seen.iter().any(|n| *n != shells0),
        trajectory,
    })
}
