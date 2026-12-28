// SPDX-License-Identifier: GPL-3.0-or-later

//! Ewald summation of the point-charge Coulomb lattice sum, in 3D, 2D and 1D.
//!
//! # Why this exists
//!
//! The NDDO two-electron integrals and the PM6 core–core repulsion are screened
//! Coulomb forms, `e²/√(R² + ρ²)`, which approach `e²/R` at long range. A
//! lattice sum of `1/R` is only *conditionally* convergent: its value depends on
//! the order of summation, so a real-space cutoff does not converge to anything
//! well defined. Splitting off the bare `1/R` and treating it by Ewald is what
//! makes the periodic energy meaningful (see [`crate::pbc`]).
//!
//! Only the **monopole–monopole** channel needs this. The dipole and quadrupole
//! channels of the multipole model fall off as `1/R³` and `1/R⁵`, converge
//! absolutely, and are handled by a plain real-space cutoff.
//!
//! # What is computed
//!
//! For point charges `q_i` at positions `r_i` in a cell, the energy per cell
//!
//! ```text
//! E = ½ Σ_{i,j,T}' q_i q_j / |r_ij + T|
//! ```
//!
//! split as real space + reciprocal space + self + (for a charged cell) a
//! neutralising background:
//!
//! ```text
//! E_real = ½ Σ_{i,j,T}' q_i q_j erfc(α|r_ij+T|) / |r_ij+T|
//! E_recip = (2π/V) Σ_{G≠0} exp(−G²/4α²)/G² |S(G)|²      (3D)
//! E_self  = −α/√π Σ_i q_i²
//! E_bg    = −π q_tot² / (2 V α²)                         (3D)
//! ```
//!
//! # Charged cells
//!
//! `E_bg` is the uniform neutralising background. Without it a cell with net
//! charge diverges; with it the energy is finite but **depends on the cell
//! size** through the Madelung-like `q²α_M/2L` term. That dependence is physical
//! bookkeeping, not an error, and is not hidden — see
//! [`ChargedCellCorrection`].
//!
//! Units are atomic: charges in `e`, distances in Bohr, energies in Hartree.
//! Callers working in eV multiply by [`HARTREE_TO_EV`](crate::constants::HARTREE_TO_EV).

use crate::math::{Mat3, Vec3};
use crate::pbc::Cell;
use rayon::prelude::*;
use std::f64::consts::PI;

/// How the energy of a cell with non-zero net charge is defined.
///
/// A charged periodic cell has no finite Coulomb energy on its own; something
/// must neutralise it. The options differ in what they do about the residual
/// dependence on cell size that the neutralisation leaves behind.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub enum ChargedCellCorrection {
    /// Uniform neutralising background (jellium) only. The energy is finite and
    /// well defined, but retains the `q²α_M/2L` monopole term, so it changes as
    /// the cell is enlarged. This is the honest default: the dependence is
    /// reported rather than removed.
    #[default]
    Background,
    /// Background plus the Makov–Payne monopole correction, removing the leading
    /// `q²α_M/2L` finite-size term. 3D only.
    MakovPayne,
    /// Refuse to evaluate a charged cell. Use when a silent background would be
    /// a modelling error rather than a convenience.
    Forbid,
}

/// Ewald convergence settings.
#[derive(Clone, Copy, Debug)]
pub struct EwaldParams {
    /// Splitting parameter α (Bohr⁻¹). `None` picks one from the cell so that
    /// the real- and reciprocal-space sums cost about the same.
    pub alpha: Option<f64>,
    /// Real-space cutoff (Bohr) for `erfc(αr)/r`.
    pub real_cutoff: f64,
    /// Range (Bohr) of the **1D** direct lattice sum, which is a different
    /// length from `real_cutoff` and must not be conflated with it.
    ///
    /// `real_cutoff` bounds a *screened* `erfc(alpha r)/r` sum, so half a cell
    /// width is generous. The 1D wire sum has no screening: it is the bare
    /// `1/r` lattice sum, convergent only because whole neutral cells fall off
    /// as `1/n^3`, and it needs hundreds of cells for the same accuracy.
    /// Reusing one field for both silently truncates the wire sum to a single
    /// cell whenever the parameters are resolved. `0` picks the default range.
    pub wire_cutoff: f64,
    /// Reciprocal-space cutoff `|G|` (Bohr⁻¹).
    pub recip_cutoff: f64,
    /// Target relative accuracy, used to derive α and the cutoffs when
    /// `alpha` is `None`.
    pub accuracy: f64,
}

impl Default for EwaldParams {
    fn default() -> Self {
        Self {
            alpha: None,
            real_cutoff: 0.0,
            wire_cutoff: 0.0,
            recip_cutoff: 0.0,
            accuracy: 1.0e-10,
        }
    }
}

impl EwaldParams {
    /// Fill in α and both cutoffs for a cell, balancing the two sums.
    ///
    /// With `p = −ln(accuracy)`, choosing `α = √p / r_c` makes the neglected
    /// real-space tail `≈ accuracy`, and `G_max = 2α√p` does the same in
    /// reciprocal space. `r_c` is taken as half the smallest perpendicular
    /// width so the real-space sum needs only the nearest images, which is what
    /// keeps its cost linear.
    pub fn resolved(&self, cell: &Cell) -> Self {
        if self.alpha.is_some() && self.real_cutoff > 0.0 && self.recip_cutoff > 0.0 {
            return *self;
        }
        let p = -self.accuracy.ln();
        let min_width = (0..3)
            .filter(|i| cell.pbc[*i])
            .map(|i| cell.perpendicular_width(i))
            .fold(f64::INFINITY, f64::min);
        // A non-periodic or degenerate cell has no images to sum; fall back to a
        // length scale from the volume so the parameters stay finite.
        let r_c = if min_width.is_finite() && min_width > 0.0 {
            0.5 * min_width
        } else {
            cell.volume().cbrt().max(1.0)
        };
        let alpha = self.alpha.unwrap_or(p.sqrt() / r_c);
        Self {
            alpha: Some(alpha),
            real_cutoff: if self.real_cutoff > 0.0 {
                self.real_cutoff
            } else {
                r_c
            },
            recip_cutoff: if self.recip_cutoff > 0.0 {
                self.recip_cutoff
            } else {
                2.0 * alpha * p.sqrt()
            },
            wire_cutoff: self.wire_cutoff,
            accuracy: self.accuracy,
        }
    }

    fn alpha_or_default(&self, cell: &Cell) -> f64 {
        self.resolved(cell).alpha.expect("resolved sets alpha")
    }
}

/// Result of an Ewald evaluation (atomic units).
#[derive(Clone, Debug)]
pub struct EwaldResult {
    /// Total electrostatic energy per cell (Hartree).
    pub energy: f64,
    /// `∂E/∂r_i` (Hartree/Bohr).
    pub gradient: Vec<Vec3>,
    /// Electrostatic potential at each site, excluding that site's own charge
    /// (Hartree/e). `E = ½ Σ_i q_i φ_i`, the background of a charged cell included.
    pub potential: Vec<f64>,
    /// The neutralising-background contribution included in `energy` (Hartree).
    /// Zero for a neutral cell; reported separately because it carries the whole
    /// cell-size dependence of a charged cell.
    pub background_energy: f64,
}

/// `erfc(x)`, via a rational approximation with ~1e-7 relative accuracy
/// (Abramowitz & Stegun 7.1.26) refined by one Newton step on `erf`.
///
/// Written out because the standard library has no `erfc` and the Ewald real
/// space sum needs it in an inner loop; the refinement brings it to ~1e-15,
/// which is below the Ewald truncation error itself.
#[inline]
pub fn erfc(x: f64) -> f64 {
    if x < 0.0 {
        return 2.0 - erfc(-x);
    }
    if x > 26.0 {
        return 0.0; // underflows f64
    }
    // A&S 7.1.26 gives erf to ~1.5e-7.
    const A: [f64; 5] = [
        0.254_829_592,
        -0.284_496_736,
        1.421_413_741,
        -1.453_152_027,
        1.061_405_429,
    ];
    const P: f64 = 0.327_591_1;
    let t = 1.0 / (1.0 + P * x);
    let poly = t * (A[0] + t * (A[1] + t * (A[2] + t * (A[3] + t * A[4]))));
    let mut e = poly * (-x * x).exp();
    // Newton refinement on f(e) = erfc(x) - e using d/dx erfc = -2/sqrt(pi) e^{-x^2}.
    // Two steps of the series for the complementary error function about the
    // approximate value converge to full double precision here.
    for _ in 0..2 {
        let err = erfc_series(x) - e;
        e += err;
    }
    e.clamp(0.0, 2.0)
}

/// `erf(x)`.
#[inline]
pub fn erf(x: f64) -> f64 {
    1.0 - erfc(x)
}

/// Scaled complementary error function `erfcx(x) = exp(x²)·erfc(x)`, for `x ≥ 0`.
///
/// The 2D lattice sum needs products like `exp(Gz)·erfc(αz + G/2α)` in which
/// each factor overflows or underflows on its own while the product stays
/// bounded. Working with `erfcx` keeps the arithmetic in range: it decays like
/// `1/(x√π)` instead of growing.
#[inline]
pub fn erfcx(x: f64) -> f64 {
    debug_assert!(
        x >= 0.0,
        "erfcx is used only for non-negative arguments here"
    );
    if x < 2.0 {
        (x * x).exp() * erfc(x)
    } else {
        // From the continued fraction: erfc(x) = e^{-x²} / (√π (x + f)).
        let mut f = 0.0;
        for n in (1..=60).rev() {
            f = 0.5 * n as f64 / (x + f);
        }
        1.0 / (PI.sqrt() * (x + f))
    }
}

/// `exp(a) · erfc(x)` evaluated without overflowing either factor.
#[inline]
/// Re-exported for the DFPT slab kernel, which needs the same bounded product.
pub(crate) fn exp_times_erfc_pub(a: f64, x: f64) -> f64 {
    exp_times_erfc(a, x)
}

fn exp_times_erfc(a: f64, x: f64) -> f64 {
    if x >= 0.0 {
        (a - x * x).exp() * erfcx(x)
    } else {
        // erfc(x) = 2 − erfc(−x); in the 2D sum `a` is strongly negative here,
        // so `exp(a)` cannot overflow.
        2.0 * a.exp() - (a - x * x).exp() * erfcx(-x)
    }
}

/// High-accuracy `erfc` for `x >= 0`: series below 2, continued fraction above.
fn erfc_series(x: f64) -> f64 {
    if x < 2.0 {
        // erf(x) = 2/sqrt(pi) * sum_{n>=0} (-1)^n x^(2n+1) / (n! (2n+1))
        let mut term = x;
        let mut sum = x;
        for n in 1..200 {
            term *= -x * x / n as f64;
            let add = term / (2 * n + 1) as f64;
            sum += add;
            if add.abs() < 1.0e-18 * sum.abs().max(1.0e-300) {
                break;
            }
        }
        1.0 - 2.0 / PI.sqrt() * sum
    } else {
        // Continued fraction: erfc(x) = e^{-x^2}/(x sqrt(pi)) * 1/(1+ 1/(2x^2)/(1+ 2/(2x^2)/(1+...)))
        let x2 = x * x;
        let mut f = 0.0;
        for n in (1..=60).rev() {
            f = 0.5 * n as f64 / (x + f);
        }
        (-x2).exp() / (PI.sqrt() * (x + f))
    }
}

/// Ewald energy, gradient and site potentials for point charges in a cell.
///
/// `charges` are in units of `e`; `positions` in Bohr. Returns `None` when the
/// cell has no periodic direction (use the direct molecular sum instead) or when
/// a charged cell is evaluated under [`ChargedCellCorrection::Forbid`].
pub fn ewald(
    positions: &[Vec3],
    charges: &[f64],
    cell: &Cell,
    params: &EwaldParams,
    charged: ChargedCellCorrection,
) -> Option<EwaldResult> {
    let n = positions.len();
    assert_eq!(n, charges.len(), "positions and charges length mismatch");
    if cell.dimensionality() == 0 {
        return None;
    }
    let q_tot: f64 = charges.iter().sum();
    if charged == ChargedCellCorrection::Forbid && q_tot.abs() > 1.0e-6 {
        return None;
    }
    // A wire is summed directly rather than split; see `direct_1d`.
    if cell.dimensionality() == 1 {
        return direct_1d(positions, charges, cell, params, q_tot, charged);
    }
    let p = params.resolved(cell);
    let alpha = p.alpha_or_default(cell);

    let mut energy = 0.0;
    let mut gradient = vec![Vec3::zero(); n];
    let mut potential = vec![0.0; n];

    // ---- real space: erfc(alpha r)/r over images within the cutoff ----
    //
    // Parallel over atoms, with the image and partner loops kept inside in their original
    // order. That ordering is the point: for a fixed `i` the terms reach `potential[i]` and
    // `gradient[i]` in exactly the sequence the serial triple loop used, so **the site
    // potentials and the forces are bit-identical**. Only the total energy is regrouped —
    // it used to accumulate flat across `(image, i, j)` and now sums per-atom partials in
    // atom order, which changes the associativity and nothing else.
    // `the_parallel_real_space_sum_matches_the_serial_one` measures all three against a
    // verbatim copy of the loops this replaced, rather than asserting they are close.
    let shifts = cell.image_shifts_between(positions, p.real_cutoff);
    let per_atom: Vec<(f64, f64, Vec3)> = (0..n)
        .into_par_iter()
        .map(|i| {
            let (mut e_i, mut phi_i, mut grad_i) = (0.0, 0.0, Vec3::zero());
            for t in &shifts {
                let shift = cell.translation(*t);
                let home = *t == [0, 0, 0];
                for j in 0..n {
                    if home && j == i {
                        continue;
                    }
                    let d = positions[j] + shift - positions[i];
                    let r = d.norm();
                    if r <= 0.0 || r > p.real_cutoff {
                        continue;
                    }
                    let ar = alpha * r;
                    let e_term = erfc(ar) / r;
                    // Half because the (i,j) and (j,i) directions are both walked.
                    e_i += 0.5 * charges[i] * charges[j] * e_term;
                    phi_i += charges[j] * e_term;
                    // d/dr [erfc(ar)/r] = -[erfc(ar)/r + 2a/sqrt(pi) e^{-a²r²}]/r
                    let dedr = -(e_term + 2.0 * alpha / PI.sqrt() * (-ar * ar).exp()) / r;
                    // dE/dr_i = -0.5*2*q_i q_j dedr * (d/r): the 0.5 and the double
                    // walk cancel, leaving the full pair force on i.
                    grad_i -= d / r * (charges[i] * charges[j] * dedr);
                }
            }
            (e_i, phi_i, grad_i)
        })
        .collect();
    for (i, (e_i, phi_i, grad_i)) in per_atom.into_iter().enumerate() {
        energy += e_i;
        potential[i] += phi_i;
        gradient[i] += grad_i;
    }

    // ---- reciprocal space ----
    match cell.dimensionality() {
        3 => recip_3d(
            positions,
            charges,
            cell,
            alpha,
            p.recip_cutoff,
            &mut energy,
            &mut gradient,
            &mut potential,
        ),
        2 => recip_2d(
            positions,
            charges,
            cell,
            alpha,
            p.recip_cutoff,
            &mut energy,
            &mut gradient,
            &mut potential,
        )?,
        _ => return None,
    }

    // ---- self energy ----
    let self_e = -alpha / PI.sqrt() * charges.iter().map(|q| q * q).sum::<f64>();
    energy += self_e;
    for i in 0..n {
        potential[i] -= 2.0 * alpha / PI.sqrt() * charges[i];
    }

    // ---- neutralising background ----
    //
    // A crystal only. The `G = 0` term of the slab sum is the whole of its own zero mode, with
    // nothing left over to subtract.
    let mut background_energy = 0.0;
    if cell.dimensionality() == 3 && q_tot.abs() > 1.0e-14 {
        background_energy = -PI * q_tot * q_tot / (2.0 * cell.volume() * alpha * alpha);
        if charged == ChargedCellCorrection::MakovPayne {
            // The interaction of the net charge with its own images and their background, which
            // is the energy of one point charge in this cell with the sign turned round.
            background_energy +=
                0.5 * q_tot * q_tot * madelung_constant(cell)? / cell.volume().cbrt();
        }
        energy += background_energy;
        // `E = ½ Σ q_i φ_i` holds for the total too: the background is quadratic in the net
        // charge, so every site feels its derivative.
        for p in potential.iter_mut() {
            *p += 2.0 * background_energy / q_tot;
        }
    }

    Some(EwaldResult {
        energy,
        gradient,
        potential,
        background_energy,
    })
}

/// The largest index along reciprocal axis `i` of any `|G| ≤ g_max`.
///
/// `G·a_i = 2π h_i`, so `|h_i| ≤ |G| |a_i| / 2π`. Dividing by the length of `b_i` instead is right
/// only for a rectangular cell: in a skewed one a long combination of indices can add up to a
/// short vector.
pub(crate) fn miller_bound(cell: &Cell, i: usize, g_max: f64) -> i32 {
    (g_max * cell.vector(i).norm() / (2.0 * PI)).floor() as i32 + 1
}

/// 3D reciprocal-space sum.
#[allow(clippy::too_many_arguments)]
fn recip_3d(
    positions: &[Vec3],
    charges: &[f64],
    cell: &Cell,
    alpha: f64,
    g_max: f64,
    energy: &mut f64,
    gradient: &mut [Vec3],
    potential: &mut [f64],
) {
    let Some(b) = cell.reciprocal() else { return };
    let v = cell.volume();
    let n = positions.len();
    // How many reciprocal shells reach g_max along each axis.
    let bounds: [i32; 3] = [0, 1, 2].map(|i| miller_bound(cell, i, g_max));
    let g2_max = g_max * g_max;
    let pref = 2.0 * PI / v;

    // Enumerate the surviving `G` first, so both halves below can walk them in a fixed
    // order. The triple loop is the only place the order is decided, and it is serial.
    let mut mesh: Vec<(i32, i32, i32)> = Vec::new();
    for h in -bounds[0]..=bounds[0] {
        for k in -bounds[1]..=bounds[1] {
            for l in -bounds[2]..=bounds[2] {
                if h == 0 && k == 0 && l == 0 {
                    continue;
                }
                mesh.push((h, k, l));
            }
        }
    }

    // ---- pass 1: the structure factor, parallel over `G` ----
    //
    // `S(G) = Σ_j q_j e^{iG·r_j}` costs `O(n)` per `G` and depends on no other `G`, so this
    // is embarrassingly parallel. Collecting **in mesh order** and summing the energy in
    // that same order matters: each `G` contributes exactly one term to `E_recip`, so an
    // ordered collect reproduces the serial sum's associativity exactly rather than
    // approximately. A rayon `reduce` would not.
    let waves: Vec<(Vec3, f64, f64, f64)> = mesh
        .par_iter()
        .filter_map(|&(h, k, l)| {
            let g = b.col[0] * h as f64 + b.col[1] * k as f64 + b.col[2] * l as f64;
            let g2 = g.norm2();
            if g2 > g2_max || g2 <= 0.0 {
                return None;
            }
            let (mut sre, mut sim) = (0.0, 0.0);
            for j in 0..n {
                let phase = g.dot(positions[j]);
                sre += charges[j] * phase.cos();
                sim += charges[j] * phase.sin();
            }
            let weight = (-g2 / (4.0 * alpha * alpha)).exp() / g2;
            Some((g, weight, sre, sim))
        })
        .collect();

    for (_, weight, sre, sim) in &waves {
        *energy += pref * weight * (sre * sre + sim * sim);
    }

    // ---- pass 2: the site potentials and forces, parallel over atoms ----
    //
    // Parallelised over `i` rather than over `G` for two reasons. It keeps the per-atom
    // accumulation in `G` order, so `potential[i]` and `gradient[i]` are summed in exactly
    // the order the serial loop used. And it needs no per-`G` scratch: a `G`-parallel
    // version would hold `n_G × n` partials, megabytes for a cell of any size.
    //
    // Each accumulator is **seeded with the value already there** rather than with zero.
    // That is not decoration: the real-space sum has already run, and
    // `(real + g₁) + g₂ + …` is not `real + (g₁ + g₂ + …)` in floating point. Seeding makes
    // this bit-identical to the serial loop; starting from zero would move the forces in
    // their last bits for no reason.
    let site: Vec<(f64, Vec3)> = (0..n)
        .into_par_iter()
        .map(|i| {
            let (mut phi, mut grad) = (potential[i], gradient[i]);
            for (g, weight, sre, sim) in &waves {
                let phase = g.dot(positions[i]);
                let (c, s) = (phase.cos(), phase.sin());
                // phi_i = (4pi/V) sum_G weight * Re[S(G) e^{-i G·r_i}]
                phi += 2.0 * pref * weight * (sre * c + sim * s);
                // dE/dr_i = (4pi/V) sum_G weight q_i G Im[S(G) e^{-i G·r_i}]
                let im = sim * c - sre * s;
                grad += *g * (2.0 * pref * weight * charges[i] * im);
            }
            (phi, grad)
        })
        .collect();
    for (i, (phi, grad)) in site.into_iter().enumerate() {
        potential[i] = phi;
        gradient[i] = grad;
    }
}

/// Coulomb lattice sum for a **1D periodic wire**, summed directly.
///
/// No Ewald split is used here, and that is deliberate. In 1D the interaction
/// between two *neutral* cells separated by `nL` falls off as `1/n³` (the
/// monopole term vanishes by neutrality and the dipole–dipole term leads), so
/// the direct sum converges absolutely and a cutoff is a controlled
/// approximation. Ewald's machinery buys nothing here and the correct 1D
/// reciprocal form is an incomplete-Bessel expression that is easy to get subtly
/// wrong — a direct sum that can be checked against its own convergence is the
/// more trustworthy implementation.
///
/// # A charged wire
///
/// A charged 1D cell **is** evaluated, but the number it returns is defined only
/// relative to a transverse reference length, and that is not a shortcoming of
/// the implementation. The potential of a charged line falls off logarithmically,
/// so there is no reference at infinity: neutralising the wire leaves an energy
/// that depends on where the compensating charge was put, and the dependence is
/// exactly `+(Q^2/L) ln(R_perp)`.
///
/// The cell's own transverse size is used as that reference, since it is the
/// only length in the problem the caller can see. Two consequences follow, and
/// both are reported rather than hidden: `background_energy` carries the whole
/// regularisation, and [`wire_log_coefficient`] gives `dE/d ln(R_perp)` so a
/// caller comparing two cells can tell whether they are comparable at all.
///
/// Only differences at a fixed transverse size are physically meaningful.
fn direct_1d(
    positions: &[Vec3],
    charges: &[f64],
    cell: &Cell,
    params: &EwaldParams,
    q_tot: f64,
    charged: ChargedCellCorrection,
) -> Option<EwaldResult> {
    let is_charged = q_tot.abs() > 1.0e-10;
    if q_tot.abs() > 1.0e-6 && charged == ChargedCellCorrection::Forbid {
        return None;
    }
    let n = positions.len();
    // Honour an explicitly requested range; otherwise use a wide default. The
    // truncation error is set by the `1/n³` cell–cell tail, so it falls as
    // `(L/cutoff)²` — 2000 Bohr keeps it below ~1e-6 relative for any ordinary
    // repeat length, and the sum is cheap because each image is one pass.
    const DEFAULT_WIRE_CUTOFF: f64 = 2000.0;
    // Deliberately `wire_cutoff` and not `real_cutoff`: the latter bounds a
    // screened sum and `EwaldParams::resolved` sets it to half a cell width,
    // which here would truncate an unscreened `1/r` lattice sum after a single
    // cell. That cost nothing in the energy — nothing resolves the parameters on
    // the way in — but it made the strain derivative, which does resolve them
    // to hold α fixed across the strain, differentiate a badly truncated sum.
    let cutoff = if params.wire_cutoff > 0.0 {
        params.wire_cutoff
    } else {
        DEFAULT_WIRE_CUTOFF
    };
    let mut energy = 0.0;
    let mut gradient = vec![Vec3::zero(); n];
    let mut potential = vec![0.0; n];
    let axis = (0..3).find(|i| cell.pbc[*i])?;
    let repeat = cell.vector(axis).norm();
    if repeat <= 0.0 {
        return None;
    }
    // From one atom to the nearest image of the other, whichever image was given: the images kept
    // then lie evenly about every pair.
    let between = |i: usize, j: usize| {
        let d = positions[j] - positions[i];
        let along = d.dot(cell.vector(axis)) / (repeat * repeat);
        d - cell.vector(axis) * along.round()
    };

    // Truncate on **whole images**, never on individual pair distances. A
    // spherical pair cutoff slices an image cell in half, so the retained
    // fragment carries a net charge that the excluded fragment would have
    // cancelled; the tail then decays as 1/R² instead of the 1/R³ that
    // neutrality should give, and the sum converges an order more slowly. Taking
    // each image whole keeps every contribution charge neutral.
    for t in cell.image_shifts(cutoff) {
        let shift = cell.translation(t);
        let home = t == [0, 0, 0];
        if !home && shift.norm() > cutoff {
            continue;
        }
        for i in 0..n {
            for j in 0..n {
                if home && i == j {
                    continue;
                }
                let d = between(i, j) + shift;
                let r = d.norm();
                if r <= 0.0 {
                    continue;
                }
                let inv = 1.0 / r;
                energy += 0.5 * charges[i] * charges[j] * inv;
                potential[i] += charges[j] * inv;
                // ∂/∂R_i of `q_i q_j / r` with `r = |R_j + T − R_i|` is
                // `+q_i q_j d / r³`. The factor ½ in the energy is cancelled by
                // the (j, i) iteration, which contributes the same amount to
                // atom `i` but is accumulated onto `gradient[j]` there — the
                // same bookkeeping as the 3D real-space sum above.
                gradient[i] += d * (charges[i] * charges[j] * inv * inv * inv);
            }
        }
    }

    // How many whole images the loop above actually kept, so that what is added for the rest
    // matches the truncation exactly rather than approximately.
    let images = (cutoff / repeat).floor() as i64;

    for i in 0..n {
        for j in 0..n {
            let (value, slope) = beyond_the_images(cell, between(i, j), cutoff)?;
            energy += 0.5 * charges[i] * charges[j] * value;
            potential[i] += charges[j] * value;
            gradient[i] -= slope * (charges[i] * charges[j]);
        }
    }

    let mut background_energy = 0.0;
    if is_charged {
        if images < 1 {
            return None;
        }
        let harmonic: f64 = (1..=images).map(|k| 1.0 / k as f64).sum();

        // Two pieces, and they do different jobs.
        //
        // The first removes the divergence. Each shell at |n| contributes
        // `Q²/(|n|L)` to the double sum, so the truncated sum carries
        // `(Q²/L)·H_N`, which grows without bound. Subtracting it is the
        // neutralising background: what is left converges, and converges at the
        // same `1/N²` rate as the neutral case — the dipole term that would
        // otherwise decay only as `1/N` cancels identically, because
        // `Σ_ij q_i q_j (z_j − z_i) = 0` by antisymmetry.
        let regulator = -(q_tot * q_tot / repeat) * harmonic;

        // The second fixes the reference. Neutralising a charged line leaves an
        // energy that depends on *where* the compensating charge sits: the
        // potential of a charged line falls off logarithmically, so there is no
        // reference at infinity to measure against. The cell's own transverse
        // size is the only length in the problem, so it is the reference, and
        // the dependence is exactly `+(Q²/L)·ln(R⊥)`: moving the compensating
        // charge further out costs energy.
        //
        // This is physics, not a modelling choice that could be made
        // differently: the energy per unit length of a charged wire genuinely
        // diverges as the transverse box grows. Only *differences* at fixed
        // transverse size mean anything, and `wire_log_coefficient` says how
        // fast the number moves if that size changes.
        let transverse = transverse_extent(cell)?;
        let reference = (q_tot * q_tot / repeat) * (transverse / repeat).ln();

        background_energy = regulator + reference;
        energy += background_energy;
        // `E = ½ Σ q_i φ_i` has to keep holding, so the same shift goes onto
        // every site potential.
        let shift = 2.0 * background_energy / q_tot;
        for p in potential.iter_mut() {
            *p += shift;
        }
    }

    Some(EwaldResult {
        energy,
        gradient,
        potential,
        background_energy,
    })
}

/// What the images of a wire further away than `cutoff` add to `Σ_n 1/|nL + d|`, and its gradient
/// with respect to `d`, but for the `2 Σ 1/(nL)` that belongs to the net charge.
///
/// With `d` split into `z` along the wire and `ρ` across it, the two images at `±nL` add
/// `2/(nL) + (2z² − ρ²)/(nL)³`, and `Σ_{n>N} 1/n³` is `1/(2(N + ½)²)`.
pub(crate) fn beyond_the_images(cell: &Cell, d: Vec3, cutoff: f64) -> Option<(f64, Vec3)> {
    let axis = (0..3).find(|i| cell.pbc[*i])?;
    let repeat = cell.vector(axis).norm();
    if repeat <= 0.0 {
        return None;
    }
    let along = cell.vector(axis) / repeat;
    let images = (cutoff / repeat).floor();
    let sum = 0.5 / ((images + 0.5).powi(2) * repeat.powi(3));
    let z = d.dot(along);
    Some((
        (3.0 * z * z - d.dot(d)) * sum,
        (along * (3.0 * z) - d) * (2.0 * sum),
    ))
}

/// Transverse extent of a 1D cell: the square root of its cross-section across the wire.
///
/// This is the reference length a charged wire's energy is measured against, so
/// it has to be a property of the cell and nothing else — any other choice would
/// make the number depend on something the caller cannot see.
fn transverse_extent(cell: &Cell) -> Option<f64> {
    let axis = (0..3).find(|i| cell.pbc[*i])?;
    let section = cell.volume() / cell.vector(axis).norm();
    (section.is_finite() && section > 0.0).then(|| section.sqrt())
}

/// `∂E/∂ln(R⊥)` for a charged 1D cell: `+Q²/L`, and zero otherwise.
///
/// A charged wire has no energy per unit length independent of how far away the
/// neutralising charge is put. This reports the rate at which the returned
/// energy moves with that distance, so a caller comparing two cells can check
/// they used the same transverse size — or correct for it if they did not.
pub fn wire_log_coefficient(charges: &[f64], cell: &Cell) -> f64 {
    if cell.dimensionality() != 1 {
        return 0.0;
    }
    let q: f64 = charges.iter().sum();
    if q.abs() <= 1.0e-10 {
        return 0.0;
    }
    match (0..3).find(|i| cell.pbc[*i]) {
        Some(axis) => {
            let l = cell.vector(axis).norm();
            if l > 0.0 {
                q * q / l
            } else {
                0.0
            }
        }
        None => 0.0,
    }
}

/// Orthonormal frame `(e1, e2, n)` for a slab: two in-plane directions spanning
/// the periodic lattice vectors and the unit normal. `None` if degenerate.
fn slab_frame(cell: &Cell) -> Option<(usize, usize, usize, Vec3)> {
    let periodic: Vec<usize> = (0..3).filter(|i| cell.pbc[*i]).collect();
    if periodic.len() != 2 {
        return None;
    }
    let (a, b) = (periodic[0], periodic[1]);
    let free = (0..3).find(|i| !cell.pbc[*i])?;
    let normal = cell.vector(a).cross(cell.vector(b));
    let len = normal.norm();
    if len <= 0.0 {
        return None;
    }
    Some((a, b, free, normal / len))
}

/// 2D (slab) reciprocal-space sum — Parry's formulation.
///
/// Periodic in two lattice directions, open in the third. Unlike the common
/// trick of padding a 3D cell with vacuum, this is *exact* for a slab: there is
/// no vacuum thickness to converge and no spurious interaction between periodic
/// replicas along the normal.
///
/// ```text
/// E_k = (π/2A) Σ_{G≠0} Σ_{i,j} q_i q_j cos(G·s_ij)/G ×
///       [ e^{ G z_ij} erfc(αz_ij + G/2α) + e^{−G z_ij} erfc(−αz_ij + G/2α) ]
/// E_0 = −(π/A) Σ_{i,j} q_i q_j [ z_ij erf(α z_ij) + e^{−α²z_ij²}/(α√π) ] / 2
/// ```
///
/// with `s_ij` the in-plane separation, `z_ij` the separation along the normal
/// and `A` the cell area. The `G = 0` term is what a 3D code cannot supply; it
/// carries the slab's dipole physics.
///
/// # Site potentials
///
/// `potential` was **not** an argument here until 0.2.6, so a slab's site potentials carried the
/// real-space half and the self term and nothing else — no reciprocal sum and no `G = 0` term.
/// The *energy* was right, and `slab_2d_agrees_with_vacuum_padded_3d` pinned it; nothing pinned
/// the potentials, because `site_potentials_reproduce_the_energy` ran on a 3-D cubic cell alone.
///
/// It is not a small omission. On a neutral water molecule with hand-set charges in a 6 Å cell
/// the missing part is **8.1 eV**, and `pbc::fock::long_range_potential` puts this array on the
/// Fock diagonal of every 2-D cell — so it reached slab SCF energies, forces, and anything built
/// on them.
///
/// Both terms are written as full `(i, j)` double sums with no ½, the same convention
/// [`recip_3d`] uses, so `φ_i = ∂E/∂q_i` carries a factor of two.
#[allow(clippy::too_many_arguments)]
fn recip_2d(
    positions: &[Vec3],
    charges: &[f64],
    cell: &Cell,
    alpha: f64,
    g_max: f64,
    energy: &mut f64,
    gradient: &mut [Vec3],
    potential: &mut [f64],
) -> Option<()> {
    let (ia, ib, _free, normal) = slab_frame(cell)?;
    let b = cell.reciprocal()?;
    let area = cell.vector(ia).cross(cell.vector(ib)).norm();
    let n = positions.len();
    let sqrt_pi = PI.sqrt();

    // In-plane reciprocal vectors are the reciprocal columns of the two
    // periodic directions, projected into the plane.
    let g1 = b.col[ia] - normal * b.col[ia].dot(normal);
    let g2 = b.col[ib] - normal * b.col[ib].dot(normal);
    let bounds = [miller_bound(cell, ia, g_max), miller_bound(cell, ib, g_max)];

    for h in -bounds[0]..=bounds[0] {
        for k in -bounds[1]..=bounds[1] {
            if h == 0 && k == 0 {
                continue;
            }
            let g = g1 * h as f64 + g2 * k as f64;
            let gn = g.norm();
            if gn <= 0.0 || gn > g_max {
                continue;
            }
            let pref = PI / (2.0 * area) / gn;
            for i in 0..n {
                for j in 0..n {
                    let d = positions[j] - positions[i];
                    let z = d.dot(normal);
                    let s = d - normal * z;
                    let phase = g.dot(s);
                    let (cp, sp) = (phase.cos(), phase.sin());
                    // Both exponential/erfc products are bounded even though the
                    // individual factors are not; `exp_times_erfc` keeps them so.
                    let up = alpha * z + gn / (2.0 * alpha);
                    let um = -alpha * z + gn / (2.0 * alpha);
                    let tp = exp_times_erfc(gn * z, up);
                    let tm = exp_times_erfc(-gn * z, um);
                    let f = tp + tm;
                    let qq = charges[i] * charges[j];
                    *energy += pref * qq * cp * f;
                    potential[i] += 2.0 * pref * charges[j] * cp * f;
                    // The exponential parts of df/dz cancel exactly, leaving
                    // df/dz = G[e^{Gz}erfc(u+) − e^{−Gz}erfc(u−)].
                    let dfdz = gn * (tp - tm);
                    // Both `cos(G·s)` and `f(z)` are even, so the (i,j) and
                    // (j,i) terms of the double sum contribute equally to
                    // ∂E/∂r_i — but this loop only visits atom `i` as the outer
                    // index, so each visit must carry both. Hence the factor 2.
                    let two = 2.0 * pref * qq;
                    gradient[i] += g * (two * sp * f);
                    gradient[i] -= normal * (two * cp * dfdz);
                }
            }
        }
    }

    // G = 0 term.
    for i in 0..n {
        for j in 0..n {
            let z = (positions[j] - positions[i]).dot(normal);
            let qq = charges[i] * charges[j];
            // E_0 = −(π/A) Σ_{i,j} q_i q_j g(z_ij), from the G = 0 limit of the
            // 2D Green's function; g is even, so the ordered double sum is the
            // right normalisation with no extra ½.
            let e0 = z * erf(alpha * z) + (-alpha * alpha * z * z).exp() / (alpha * sqrt_pi);
            *energy -= PI / area * qq * e0;
            potential[i] -= 2.0 * PI / area * charges[j] * e0;
            // g'(z) = erf(αz) exactly — the Gaussian pieces cancel. Factor 2 for
            // the same reason as the reciprocal term above.
            gradient[i] += normal * (2.0 * PI / area * qq * erf(alpha * z));
        }
    }
    Some(())
}

/// Madelung constant of a lattice for a unit point charge with a neutralising
/// background, `α_M` in the convention `E = −α_M q²/(2 L)` with `L = V^{1/3}`.
///
/// Computed by evaluating the Ewald energy of a single unit charge in the cell,
/// which is exactly that self-interaction-with-background energy.
pub fn madelung_constant(cell: &Cell) -> Option<f64> {
    let r = ewald(
        &[Vec3::zero()],
        &[1.0],
        cell,
        &EwaldParams::default(),
        ChargedCellCorrection::Background,
    )?;
    let l = cell.volume().cbrt();
    Some(-2.0 * l * r.energy)
}

/// Strain derivative of the Ewald energy, `∂E/∂ε` (Hartree), as a 3×3 tensor.
///
/// Obtained by central differences on the strained cell *and* the strained
/// positions — both transform with `(I + ε)`, which is what makes the derivative
/// the physical stress. This is the reference implementation; the analytic form
/// lands with the periodic Hamiltonian's stress.
pub fn ewald_strain_derivative(
    positions: &[Vec3],
    charges: &[f64],
    cell: &Cell,
    params: &EwaldParams,
    charged: ChargedCellCorrection,
    step: f64,
) -> Option<Mat3> {
    let mut out = Mat3::zero();
    for a in 0..3 {
        for bb in 0..3 {
            let mut eps = Mat3::zero();
            // Symmetric strain component, so shear is differentiated correctly.
            let half = 0.5 * step;
            eps.col[bb] += basis(a) * half;
            eps.col[a] += basis(bb) * half;
            let plus = strained_energy(positions, charges, cell, params, charged, eps)?;
            let minus = strained_energy(
                positions,
                charges,
                cell,
                params,
                charged,
                Mat3::zero() - eps,
            )?;
            out.col[bb] = set_component(out.col[bb], a, (plus - minus) / (2.0 * step));
        }
    }
    Some(out)
}

fn basis(i: usize) -> Vec3 {
    match i {
        0 => Vec3::new(1.0, 0.0, 0.0),
        1 => Vec3::new(0.0, 1.0, 0.0),
        _ => Vec3::new(0.0, 0.0, 1.0),
    }
}

fn set_component(v: Vec3, i: usize, x: f64) -> Vec3 {
    match i {
        0 => Vec3::new(x, v.y, v.z),
        1 => Vec3::new(v.x, x, v.z),
        _ => Vec3::new(v.x, v.y, x),
    }
}

fn strained_energy(
    positions: &[Vec3],
    charges: &[f64],
    cell: &Cell,
    params: &EwaldParams,
    charged: ChargedCellCorrection,
    eps: Mat3,
) -> Option<f64> {
    let m = Mat3::identity() + eps;
    let strained_cell = cell.strained(eps);
    let moved: Vec<Vec3> = positions.iter().map(|p| m.mul_vec(*p)).collect();
    // Keep alpha and the cutoffs fixed across the strain so the derivative is of
    // the energy and not of the convergence parameters.
    let fixed = params.resolved(cell);
    ewald(&moved, charges, &strained_cell, &fixed, charged).map(|r| r.energy)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn erfc_matches_reference_values() {
        // Reference values from the complementary error function.
        let cases = [
            (0.0, 1.0),
            (0.5, 0.479_500_122_186_953_1),
            (1.0, 0.157_299_207_050_285_1),
            (2.0, 0.004_677_734_981_047_266),
            (3.0, 2.209_049_699_858_544e-5),
            (5.0, 1.537_459_794_428_035e-12),
        ];
        for (x, want) in cases {
            let got = erfc(x);
            let err = (got - want).abs() / want.max(1.0e-300);
            assert!(
                err < 1.0e-12,
                "erfc({x}) = {got}, want {want} (rel {err:.2e})"
            );
        }
        assert!((erfc(-1.0) - (2.0 - erfc(1.0))).abs() < 1.0e-14);
    }

    /// The NaCl Madelung constant is a textbook number, and it is the sharpest
    /// available check that the whole Ewald split is right: real space,
    /// reciprocal space, self term and background all have to be correct
    /// together to reproduce it.
    #[test]
    fn nacl_madelung_constant() {
        // Rock salt: a conventional cubic cell of 8 ions, alternating sign.
        let a = 1.0_f64;
        let cell = Cell::cubic(a);
        let mut pos = Vec::new();
        let mut q = Vec::new();
        for i in 0..2 {
            for j in 0..2 {
                for k in 0..2 {
                    pos.push(Vec3::new(
                        i as f64 * a / 2.0,
                        j as f64 * a / 2.0,
                        k as f64 * a / 2.0,
                    ));
                    q.push(if (i + j + k) % 2 == 0 { 1.0 } else { -1.0 });
                }
            }
        }
        let r = ewald(
            &pos,
            &q,
            &cell,
            &EwaldParams::default(),
            ChargedCellCorrection::Background,
        )
        .expect("ewald");
        // The Madelung energy *per ion* is -alpha_M q^2/d, and each interaction
        // is shared between two ions, so a cell of N ions has
        // E = -(N/2) alpha_M q^2 / d with d = a/2 the nearest-neighbour distance.
        let d = a / 2.0;
        let madelung = -r.energy * d * 2.0 / 8.0;
        assert!(
            (madelung - 1.747_564_594_633_2).abs() < 1.0e-6,
            "NaCl Madelung constant came out {madelung}, expected 1.7475646"
        );
    }

    /// A neutral cell must not acquire a background term, and the energy must be
    /// independent of where the origin sits.
    /// The parallel sums reproduce the serial ones they replaced.
    ///
    /// The reference below is the pre-0.2.4 loop body — real space, reciprocal space, self
    /// and background — transcribed unchanged. Comparing a rewrite only against its own
    /// output proves nothing, and the claims here are precise enough to be worth separating:
    ///
    /// * The **site potentials and forces** are bit-identical *by construction*. Splitting
    ///   the work over atoms leaves each atom's accumulation in the order the serial triple
    ///   loop used, and the reciprocal pass seeds its accumulators from the real-space
    ///   totals rather than from zero, so the order survives across the two halves too.
    ///   Asserted at exactly zero; a tolerance would let a real reordering through.
    /// * The **energy** is regrouped: it used to accumulate flat across `(image, i, j)` and
    ///   now sums per-atom partials. On this fixture the two happen to agree to the last
    ///   bit, which is worth knowing but is not something the arithmetic guarantees — so the
    ///   assertion is at the rounding level, and the measured value is printed so a genuine
    ///   drift would be visible long before it tripped the bound.
    #[test]
    fn the_parallel_real_space_sum_matches_the_serial_one() {
        let cell = Cell::cubic(9.0);
        let pos = vec![
            Vec3::new(1.0, 2.0, 3.0),
            Vec3::new(5.0, 1.0, 6.0),
            Vec3::new(2.0, 7.0, 1.0),
            Vec3::new(6.0, 4.0, 4.5),
            Vec3::new(7.5, 6.0, 2.0),
        ];
        let q = vec![1.0, -0.7, 0.4, -0.9, 1.2];
        let params = EwaldParams::default();
        let p = params.resolved(&cell);
        let alpha = p.alpha_or_default(&cell);
        let n = pos.len();

        // --- the serial loop, verbatim ---
        let mut e_ref = 0.0;
        let mut phi_ref = vec![0.0; n];
        let mut grad_ref = vec![Vec3::zero(); n];
        for t in &cell.image_shifts(p.real_cutoff) {
            let shift = cell.translation(*t);
            let home = *t == [0, 0, 0];
            for i in 0..n {
                for j in 0..n {
                    if home && j == i {
                        continue;
                    }
                    let d = pos[j] + shift - pos[i];
                    let r = d.norm();
                    if r <= 0.0 || r > p.real_cutoff {
                        continue;
                    }
                    let ar = alpha * r;
                    let e_term = erfc(ar) / r;
                    e_ref += 0.5 * q[i] * q[j] * e_term;
                    phi_ref[i] += q[j] * e_term;
                    let dedr = -(e_term + 2.0 * alpha / PI.sqrt() * (-ar * ar).exp()) / r;
                    grad_ref[i] -= d / r * (q[i] * q[j] * dedr);
                }
            }
        }

        // --- the serial reciprocal loop, verbatim, continuing the same accumulators ---
        let b = cell.reciprocal().unwrap();
        let v = cell.volume();
        let bounds: [i32; 3] = [0, 1, 2].map(|i| {
            let len = b.col[i].norm();
            if len > 0.0 {
                (p.recip_cutoff / len).ceil() as i32
            } else {
                0
            }
        });
        let g2_max = p.recip_cutoff * p.recip_cutoff;
        let pref = 2.0 * PI / v;
        for h in -bounds[0]..=bounds[0] {
            for k in -bounds[1]..=bounds[1] {
                for l in -bounds[2]..=bounds[2] {
                    if h == 0 && k == 0 && l == 0 {
                        continue;
                    }
                    let g = b.col[0] * h as f64 + b.col[1] * k as f64 + b.col[2] * l as f64;
                    let g2 = g.norm2();
                    if g2 > g2_max || g2 <= 0.0 {
                        continue;
                    }
                    let (mut sre, mut sim) = (0.0, 0.0);
                    for j in 0..n {
                        let phase = g.dot(pos[j]);
                        sre += q[j] * phase.cos();
                        sim += q[j] * phase.sin();
                    }
                    let weight = (-g2 / (4.0 * alpha * alpha)).exp() / g2;
                    e_ref += pref * weight * (sre * sre + sim * sim);
                    for i in 0..n {
                        let phase = g.dot(pos[i]);
                        let (c, s) = (phase.cos(), phase.sin());
                        phi_ref[i] += 2.0 * pref * weight * (sre * c + sim * s);
                        let im = sim * c - sre * s;
                        grad_ref[i] += g * (2.0 * pref * weight * q[i] * im);
                    }
                }
            }
        }
        // --- self energy, verbatim ---
        e_ref += -alpha / PI.sqrt() * q.iter().map(|x| x * x).sum::<f64>();
        for i in 0..n {
            phi_ref[i] -= 2.0 * alpha / PI.sqrt() * q[i];
        }
        // --- neutralising background: this cell carries net charge, deliberately, so the
        // charged path is exercised too. A closed-form scalar, untouched by any of this.
        let q_tot: f64 = q.iter().sum();
        e_ref += -PI * q_tot * q_tot / (2.0 * v * alpha * alpha);
        for phi in &mut phi_ref {
            *phi -= PI * q_tot / (v * alpha * alpha);
        }

        let got = ewald(&pos, &q, &cell, &params, ChargedCellCorrection::Background).unwrap();
        let mut worst_phi = 0.0_f64;
        let mut worst_grad = 0.0_f64;
        for i in 0..n {
            worst_phi = worst_phi.max((got.potential[i] - phi_ref[i]).abs());
            worst_grad = worst_grad.max((got.gradient[i] - grad_ref[i]).norm());
        }
        let de = (got.energy - e_ref).abs();
        eprintln!(
            "vs the serial loops: |Δφ| = {worst_phi:.3e}, |Δ∇| = {worst_grad:.3e}, \
             |ΔE| = {de:.3e} ({:.1e} relative)",
            de / e_ref.abs().max(1.0e-300)
        );
        // The site quantities are bit-identical, and that is asserted at exactly zero
        // rather than at a tolerance: parallelising over atoms preserves each atom's own
        // summation order, and seeding the reciprocal accumulators from the real-space
        // totals preserves it across the two halves. A tolerance here would let a real
        // reordering through.
        assert_eq!(worst_phi, 0.0, "the site potentials were reordered");
        assert_eq!(worst_grad, 0.0, "the forces were reordered");
        // The energy is regrouped, so it is checked at the rounding level rather than at
        // zero — even though on this fixture it comes out at zero.
        assert!(
            de / e_ref.abs() < 1.0e-14,
            "the energy moved by {de:.3e} ({:.1e} relative), which is more than regrouping \
             a sum can explain",
            de / e_ref.abs()
        );

        // Determinism: the parallel sum must give the same answer every time, or a phonon
        // spectrum computed twice in one process would differ.
        for _ in 0..4 {
            let again = ewald(&pos, &q, &cell, &params, ChargedCellCorrection::Background).unwrap();
            assert_eq!(
                again.energy, got.energy,
                "the parallel Ewald sum is not reproducible"
            );
            for i in 0..n {
                assert_eq!(again.potential[i], got.potential[i]);
                assert_eq!(again.gradient[i].x, got.gradient[i].x);
                assert_eq!(again.gradient[i].y, got.gradient[i].y);
                assert_eq!(again.gradient[i].z, got.gradient[i].z);
            }
        }
    }

    #[test]
    fn neutral_cell_is_translation_invariant_and_has_no_background() {
        let cell = Cell::cubic(8.0);
        let pos = vec![
            Vec3::new(1.0, 2.0, 3.0),
            Vec3::new(5.0, 1.0, 6.0),
            Vec3::new(2.0, 7.0, 1.0),
            Vec3::new(6.0, 4.0, 4.0),
        ];
        let q = vec![1.0, -1.0, 1.0, -1.0];
        let base = ewald(
            &pos,
            &q,
            &cell,
            &EwaldParams::default(),
            ChargedCellCorrection::Background,
        )
        .unwrap();
        assert_eq!(base.background_energy, 0.0);
        for shift in [
            Vec3::new(0.37, -1.1, 0.4),
            Vec3::new(8.0, 0.0, 0.0), // a whole lattice vector
        ] {
            let moved: Vec<Vec3> = pos.iter().map(|p| *p + shift).collect();
            let e = ewald(
                &moved,
                &q,
                &cell,
                &EwaldParams::default(),
                ChargedCellCorrection::Background,
            )
            .unwrap()
            .energy;
            assert!(
                (e - base.energy).abs() < 1.0e-9,
                "translation by {shift:?} changed the Ewald energy by {:.3e}",
                e - base.energy
            );
        }
    }

    /// The answer must not depend on the splitting parameter — that is the whole
    /// point of the decomposition, and the sharpest test that the three pieces
    /// are individually right.
    #[test]
    fn energy_is_independent_of_alpha() {
        let cell = Cell::cubic(7.0);
        let pos = vec![
            Vec3::new(0.0, 0.0, 0.0),
            Vec3::new(3.5, 3.5, 0.0),
            Vec3::new(3.5, 0.0, 3.5),
            Vec3::new(0.0, 3.5, 3.5),
        ];
        let q = vec![1.5, -0.5, -0.5, -0.5];
        let mut reference = None;
        for alpha in [0.35_f64, 0.5, 0.7, 0.9] {
            // Both sums must be converged to the *same* accuracy at every alpha,
            // or this test measures the cutoffs rather than the decomposition:
            // erfc(alpha·r_c) is negligible for alpha·r_c > 6, and
            // exp(-G²/4alpha²) for G > 12·alpha.
            let params = EwaldParams {
                alpha: Some(alpha),
                real_cutoff: 7.0 / alpha,
                recip_cutoff: 13.0 * alpha,
                wire_cutoff: 0.0,
                accuracy: 1.0e-12,
            };
            let e = ewald(&pos, &q, &cell, &params, ChargedCellCorrection::Background)
                .unwrap()
                .energy;
            match reference {
                None => reference = Some(e),
                Some(r) => assert!(
                    (e - r).abs() < 1.0e-7,
                    "alpha = {alpha} gave {e}, alpha-independent value should be {r}"
                ),
            }
        }
    }

    /// The gradient must be the derivative of the energy.
    #[test]
    fn gradient_matches_finite_differences() {
        let cell = Cell::new(
            Vec3::new(7.0, 0.0, 0.0),
            Vec3::new(1.5, 6.5, 0.0),
            Vec3::new(0.8, 1.2, 8.0),
        );
        let pos = vec![
            Vec3::new(0.3, 0.4, 0.5),
            Vec3::new(3.1, 2.2, 1.0),
            Vec3::new(1.7, 4.9, 5.5),
        ];
        let q = vec![0.8, -0.3, -0.5];
        let params = EwaldParams {
            alpha: Some(0.45),
            real_cutoff: 18.0,
            recip_cutoff: 4.0,
            wire_cutoff: 0.0,
            accuracy: 1.0e-12,
        };
        let r = ewald(&pos, &q, &cell, &params, ChargedCellCorrection::Background).unwrap();
        let h = 1.0e-5;
        let mut worst = 0.0_f64;
        for i in 0..pos.len() {
            for k in 0..3 {
                let mut plus = pos.clone();
                let mut minus = pos.clone();
                plus[i] = set_component(plus[i], k, pos[i].get(k) + h);
                minus[i] = set_component(minus[i], k, pos[i].get(k) - h);
                let ep = ewald(&plus, &q, &cell, &params, ChargedCellCorrection::Background)
                    .unwrap()
                    .energy;
                let em = ewald(
                    &minus,
                    &q,
                    &cell,
                    &params,
                    ChargedCellCorrection::Background,
                )
                .unwrap()
                .energy;
                let fd = (ep - em) / (2.0 * h);
                worst = worst.max((r.gradient[i].get(k) - fd).abs());
            }
        }
        assert!(
            worst < 1.0e-7,
            "Ewald gradient disagrees with finite differences by {worst:.3e}"
        );
    }

    /// `E = ½ Σ q_i φ_i` plus the background must reproduce the energy, which
    /// checks the site potentials against the energy expression.
    ///
    /// **In every dimensionality.** This ran on a 3-D cubic cell alone until 0.2.6, which left
    /// the slab and wire site potentials with no test at all: `slab_2d_agrees_with_vacuum_padded_3d`
    /// pins the slab *energy*, and nothing pinned the array of per-site potentials that
    /// `pbc::fock::long_range_potential` — and so the Fock diagonal of every 2-D cell — is built
    /// from. An energy can be right while the potentials it is not actually computed from are
    /// wrong, and that is exactly what had happened.
    #[test]
    fn site_potentials_reproduce_the_energy() {
        let pos = vec![
            Vec3::new(0.0, 0.0, 0.0),
            Vec3::new(3.0, 3.0, 3.0),
            Vec3::new(1.0, 4.0, 2.0),
        ];
        let q = vec![1.0, -0.6, -0.4];
        for (label, cell) in [
            ("3-D ", Cell::cubic(6.0)),
            ("slab", Cell::cubic(6.0).with_pbc([true, true, false])),
            ("wire", Cell::cubic(6.0).with_pbc([true, false, false])),
        ] {
            let r = ewald(
                &pos,
                &q,
                &cell,
                &EwaldParams::default(),
                ChargedCellCorrection::Background,
            )
            .unwrap();
            let from_phi: f64 = 0.5
                * q.iter()
                    .zip(&r.potential)
                    .map(|(qi, phi)| qi * phi)
                    .sum::<f64>();
            let want = r.energy - r.background_energy;
            assert!(
                (from_phi - want).abs() < 1.0e-9,
                "{label}: 1/2 sum q phi = {from_phi}, energy without background = {want}"
            );
        }
    }

    /// A charged cell must be finite, must carry a background term, and must
    /// show the expected `1/L` size dependence rather than hiding it.
    #[test]
    fn charged_cell_energy_scales_as_one_over_length() {
        let mut previous: Option<(f64, f64)> = None;
        for l in [6.0_f64, 8.0, 10.0, 12.0] {
            let cell = Cell::cubic(l);
            let r = ewald(
                &[Vec3::zero()],
                &[1.0],
                &cell,
                &EwaldParams::default(),
                ChargedCellCorrection::Background,
            )
            .unwrap();
            assert!(r.energy.is_finite());
            assert!(
                r.background_energy < 0.0,
                "a charged cell needs a background"
            );
            // E should be -alpha_M/(2L) for a simple cubic lattice of unit charge.
            let scaled = r.energy * l;
            if let Some((_, prev_scaled)) = previous {
                assert!(
                    (scaled - prev_scaled).abs() < 1.0e-6,
                    "E*L should be size independent: {scaled} vs {prev_scaled}"
                );
            }
            previous = Some((l, scaled));
        }
    }

    #[test]
    fn forbid_rejects_a_charged_cell_but_allows_a_neutral_one() {
        let cell = Cell::cubic(5.0);
        assert!(ewald(
            &[Vec3::zero()],
            &[1.0],
            &cell,
            &EwaldParams::default(),
            ChargedCellCorrection::Forbid
        )
        .is_none());
        assert!(ewald(
            &[Vec3::zero(), Vec3::new(2.5, 2.5, 2.5)],
            &[1.0, -1.0],
            &cell,
            &EwaldParams::default(),
            ChargedCellCorrection::Forbid
        )
        .is_some());
    }

    /// A neutral, dipole-free slab evaluated by the 2D (Parry) sum must agree
    /// with the 3D sum of the same slab in a cell with enough vacuum — the two
    /// are physically the same system, computed by completely different
    /// reciprocal expressions.
    #[test]
    fn slab_2d_agrees_with_vacuum_padded_3d() {
        // Four alternating charges with **zero net dipole along the normal**.
        // That matters: with a non-zero M_z, a vacuum-padded 3D sum converges to
        // a different answer than the true slab (the replicas keep a dipole
        // interaction, which is what the Yeh–Berkowitz correction exists to
        // remove), so the comparison would be measuring the test system rather
        // than the implementation.
        let a = 6.0_f64;
        let pos = vec![
            Vec3::new(0.0, 0.0, -0.8),
            Vec3::new(3.0, 0.0, 0.8),
            Vec3::new(0.0, 3.0, -0.8),
            Vec3::new(3.0, 3.0, 0.8),
        ];
        let q = vec![1.0, -1.0, -1.0, 1.0];
        let m_z: f64 = q.iter().zip(&pos).map(|(qi, p)| qi * p.z).sum();
        assert!(
            m_z.abs() < 1.0e-12,
            "test slab must be dipole free, got M_z = {m_z}"
        );

        let slab = Cell::orthorhombic(a, a, 400.0).with_pbc([true, true, false]);
        let e2d = ewald(
            &pos,
            &q,
            &slab,
            &EwaldParams::default(),
            ChargedCellCorrection::Background,
        )
        .expect("2D ewald")
        .energy;

        // 3D with a large vacuum gap converges to the isolated-slab answer.
        let mut previous = f64::NAN;
        for gap in [200.0_f64, 400.0, 800.0] {
            let boxed = Cell::orthorhombic(a, a, gap);
            let e3d = ewald(
                &pos,
                &q,
                &boxed,
                &EwaldParams {
                    wire_cutoff: 0.0,
                    accuracy: 1.0e-12,
                    ..EwaldParams::default()
                },
                ChargedCellCorrection::Background,
            )
            .expect("3D ewald")
            .energy;
            previous = e3d;
        }
        assert!(
            (e2d - previous).abs() < 1.0e-6,
            "2D slab sum gave {e2d}, vacuum-padded 3D gave {previous} (difference {:.3e})",
            e2d - previous
        );
    }

    /// The 2D energy must not depend on the splitting parameter either.
    #[test]
    fn slab_2d_energy_is_independent_of_alpha() {
        let a = 5.0_f64;
        let slab = Cell::orthorhombic(a, a, 300.0).with_pbc([true, true, false]);
        let pos = vec![
            Vec3::new(0.0, 0.0, -0.5),
            Vec3::new(2.5, 2.5, 0.5),
            Vec3::new(1.0, 3.0, 0.2),
        ];
        let q = vec![1.0, -0.6, -0.4];
        let mut reference = None;
        for alpha in [0.4_f64, 0.6, 0.8] {
            let params = EwaldParams {
                alpha: Some(alpha),
                real_cutoff: 7.0 / alpha,
                recip_cutoff: 13.0 * alpha,
                wire_cutoff: 0.0,
                accuracy: 1.0e-12,
            };
            let e = ewald(&pos, &q, &slab, &params, ChargedCellCorrection::Background)
                .unwrap()
                .energy;
            match reference {
                None => reference = Some(e),
                Some(r) => assert!(
                    (e - r).abs() < 1.0e-7,
                    "2D alpha = {alpha} gave {e}, expected {r}"
                ),
            }
        }
    }

    /// 2D gradient against finite differences.
    #[test]
    fn slab_2d_gradient_matches_finite_differences() {
        let a = 5.5_f64;
        let slab = Cell::orthorhombic(a, a, 300.0).with_pbc([true, true, false]);
        let pos = vec![
            Vec3::new(0.3, 0.7, -0.6),
            Vec3::new(2.6, 1.4, 0.9),
            Vec3::new(1.1, 3.9, 0.1),
        ];
        let q = vec![0.7, -0.3, -0.4];
        let params = EwaldParams {
            alpha: Some(0.55),
            real_cutoff: 14.0,
            recip_cutoff: 7.0,
            wire_cutoff: 0.0,
            accuracy: 1.0e-12,
        };
        let r = ewald(&pos, &q, &slab, &params, ChargedCellCorrection::Background).unwrap();
        let h = 1.0e-5;
        let mut worst = 0.0_f64;
        for i in 0..pos.len() {
            for k in 0..3 {
                let mut plus = pos.clone();
                let mut minus = pos.clone();
                plus[i] = set_component(plus[i], k, pos[i].get(k) + h);
                minus[i] = set_component(minus[i], k, pos[i].get(k) - h);
                let ep = ewald(&plus, &q, &slab, &params, ChargedCellCorrection::Background)
                    .unwrap()
                    .energy;
                let em = ewald(
                    &minus,
                    &q,
                    &slab,
                    &params,
                    ChargedCellCorrection::Background,
                )
                .unwrap()
                .energy;
                worst = worst.max((r.gradient[i].get(k) - (ep - em) / (2.0 * h)).abs());
            }
        }
        assert!(
            worst < 1.0e-6,
            "2D Ewald gradient disagrees with finite differences by {worst:.3e}"
        );
    }

    /// A 1D wire: the direct sum must agree with an independent, much longer
    /// explicit sum, and must be translation invariant.
    #[test]
    fn wire_1d_matches_a_long_explicit_sum() {
        let l = 4.0_f64;
        let wire = Cell::orthorhombic(l, 400.0, 400.0).with_pbc([true, false, false]);
        let pos = vec![Vec3::new(0.0, 0.0, 0.0), Vec3::new(2.0, 0.9, 0.0)];
        let q = vec![1.0, -1.0];
        let cutoff = 400.0 * l;
        let got = ewald(
            &pos,
            &q,
            &wire,
            &EwaldParams {
                wire_cutoff: cutoff,
                ..EwaldParams::default()
            },
            ChargedCellCorrection::Background,
        )
        .expect("1D sum")
        .energy;

        // Independent reference: sum images explicitly, much further out.
        let mut reference = 0.0;
        for nimg in -40_000..=40_000i64 {
            let shift = Vec3::new(nimg as f64 * l, 0.0, 0.0);
            for i in 0..2 {
                for j in 0..2 {
                    if nimg == 0 && i == j {
                        continue;
                    }
                    let r = (pos[j] + shift - pos[i]).norm();
                    reference += 0.5 * q[i] * q[j] / r;
                }
            }
        }
        assert!(
            (got - reference).abs() < 1.0e-9,
            "1D wire energy {got} vs explicit sum {reference} (difference {:.3e})",
            got - reference
        );
    }

    /// The wire truncation is a controlled approximation: the cell–cell tail is
    /// dipole–dipole, so the residual falls as `(L/cutoff)²`. This pins that the
    /// default range is wide enough to be converged.
    #[test]
    fn wire_1d_is_converged_at_the_default_cutoff() {
        let l = 4.0_f64;
        let wire = Cell::orthorhombic(l, 400.0, 400.0).with_pbc([true, false, false]);
        let pos = vec![Vec3::new(0.0, 0.0, 0.0), Vec3::new(2.0, 0.9, 0.0)];
        let q = vec![1.0, -1.0];
        let at = |cutoff: f64| {
            ewald(
                &pos,
                &q,
                &wire,
                &EwaldParams {
                    wire_cutoff: cutoff,
                    ..EwaldParams::default()
                },
                ChargedCellCorrection::Background,
            )
            .unwrap()
            .energy
        };
        let default = ewald(
            &pos,
            &q,
            &wire,
            &EwaldParams::default(),
            ChargedCellCorrection::Background,
        )
        .unwrap()
        .energy;
        let generous = at(40_000.0);
        assert!(
            (default - generous).abs() < 1.0e-6,
            "default wire cutoff is not converged: {default} vs {generous} \
             (difference {:.3e})",
            default - generous
        );
        // And the residual really does shrink quadratically in the cutoff.
        let e1 = (at(500.0) - generous).abs();
        let e2 = (at(1000.0) - generous).abs();
        assert!(
            e2 < e1 * 0.5,
            "truncation error should fall at least as fast as 1/cutoff^2: \
             {e1:.3e} at 500 Bohr, {e2:.3e} at 1000 Bohr"
        );
    }

    #[test]
    fn wire_1d_is_translation_invariant() {
        let l = 4.0_f64;
        let wire = Cell::orthorhombic(l, 400.0, 400.0).with_pbc([true, false, false]);
        let pos = vec![Vec3::new(0.2, 0.0, 0.0), Vec3::new(2.1, 0.8, 0.3)];
        let q = vec![1.0, -1.0];
        let base = ewald(
            &pos,
            &q,
            &wire,
            &EwaldParams::default(),
            ChargedCellCorrection::Background,
        )
        .unwrap()
        .energy;
        for shift in [Vec3::new(0.7, -1.3, 0.4), Vec3::new(l, 0.0, 0.0)] {
            let moved: Vec<Vec3> = pos.iter().map(|p| *p + shift).collect();
            let e = ewald(
                &moved,
                &q,
                &wire,
                &EwaldParams::default(),
                ChargedCellCorrection::Background,
            )
            .unwrap()
            .energy;
            assert!(
                (e - base).abs() < 1.0e-8,
                "1D translation by {shift:?} changed the energy by {:.3e}",
                e - base
            );
        }
        // Another image of one atom is the same wire.
        for repeats in [1.0, -3.0, 30.0] {
            let other = vec![pos[0], pos[1] + Vec3::new(repeats * l, 0.0, 0.0)];
            let e = ewald(
                &other,
                &q,
                &wire,
                &EwaldParams::default(),
                ChargedCellCorrection::Background,
            )
            .unwrap()
            .energy;
            assert!(
                (e - base).abs() < 1.0e-8,
                "the atom {repeats} repeats away changed the energy by {:.3e}",
                e - base
            );
        }
    }

    /// The gradient must be checked in **every** dimensionality, not just 3D.
    /// The 1D sign error this catches survived a passing 3D gradient test and a
    /// passing 2D one, and only showed up once a periodic SCF gradient was
    /// compared against finite differences.
    #[test]
    fn gradient_matches_finite_differences_in_every_dimensionality() {
        let pos = vec![
            Vec3::new(0.3, 0.4, 0.5),
            Vec3::new(3.1, 1.2, 0.9),
            Vec3::new(1.7, 2.9, 2.2),
        ];
        let q = vec![0.8, -0.3, -0.5];
        let cases = [
            (
                "1D wire",
                Cell::orthorhombic(7.0, 400.0, 400.0).with_pbc([true, false, false]),
            ),
            (
                "2D slab",
                Cell::orthorhombic(7.0, 8.0, 400.0).with_pbc([true, true, false]),
            ),
            ("3D", Cell::orthorhombic(7.0, 8.0, 9.0)),
        ];
        for (label, cell) in cases {
            let params = EwaldParams {
                alpha: Some(0.5),
                real_cutoff: 16.0,
                recip_cutoff: 7.0,
                wire_cutoff: 0.0,
                accuracy: 1.0e-12,
            };
            let r = ewald(&pos, &q, &cell, &params, ChargedCellCorrection::Background)
                .unwrap_or_else(|| panic!("{label} ewald"));
            let h = 1.0e-5;
            let mut worst = 0.0_f64;
            for i in 0..pos.len() {
                for k in 0..3 {
                    let mut plus = pos.clone();
                    let mut minus = pos.clone();
                    plus[i] = set_component(plus[i], k, pos[i].get(k) + h);
                    minus[i] = set_component(minus[i], k, pos[i].get(k) - h);
                    let ep = ewald(&plus, &q, &cell, &params, ChargedCellCorrection::Background)
                        .unwrap()
                        .energy;
                    let em = ewald(
                        &minus,
                        &q,
                        &cell,
                        &params,
                        ChargedCellCorrection::Background,
                    )
                    .unwrap()
                    .energy;
                    worst = worst.max((r.gradient[i].get(k) - (ep - em) / (2.0 * h)).abs());
                }
            }
            assert!(
                worst < 1.0e-6,
                "{label}: Ewald gradient disagrees with finite differences by {worst:.3e}"
            );
        }
    }

    /// The strain derivative must match a finite difference of the energy in
    /// **every** dimensionality — and, critically, when the caller supplies
    /// *unresolved* parameters, which is how every real caller supplies them.
    ///
    /// That last clause is the whole point. `ewald_strain_derivative` resolves
    /// the parameters before differentiating, so that α and the cutoffs stay
    /// fixed across the strain and the result is the derivative of the energy
    /// rather than of the convergence settings. But resolving also filled in a
    /// real-space cutoff of half a cell width — correct for a screened `erfc`
    /// sum, and a single cell's worth for the unscreened 1D lattice sum, which
    /// then differentiated a badly truncated quantity. The energy was never
    /// wrong, because nothing resolves parameters on that path; only the stress
    /// was, by 3% of the total, and only in 1D. Hence: unresolved parameters,
    /// all three dimensionalities.
    #[test]
    fn strain_derivative_matches_finite_differences_in_every_dimensionality() {
        let pos = vec![
            Vec3::new(0.3, 0.4, 0.5),
            Vec3::new(3.1, 1.2, 0.9),
            Vec3::new(1.7, 2.9, 2.2),
        ];
        let q = vec![0.8, -0.3, -0.5];
        let cases = [
            (
                "1D wire",
                Cell::orthorhombic(7.0, 400.0, 400.0).with_pbc([true, false, false]),
            ),
            (
                "2D slab",
                Cell::orthorhombic(7.0, 8.0, 400.0).with_pbc([true, true, false]),
            ),
            ("3D", Cell::orthorhombic(7.0, 8.0, 9.0)),
        ];
        for (label, cell) in cases {
            let params = EwaldParams::default();
            let analytic = ewald_strain_derivative(
                &pos,
                &q,
                &cell,
                &params,
                ChargedCellCorrection::Background,
                1.0e-5,
            )
            .unwrap_or_else(|| panic!("{label} strain derivative"));

            let h = 1.0e-6;
            let mut worst = 0.0_f64;
            for a in 0..3 {
                for b in 0..3 {
                    let strained = |sign: f64| {
                        let mut eps = Mat3::zero();
                        let half = 0.5 * sign * h;
                        eps.col[b] += basis(a) * half;
                        eps.col[a] += basis(b) * half;
                        let m = Mat3::identity() + eps;
                        let moved: Vec<Vec3> = pos.iter().map(|p| m.mul_vec(*p)).collect();
                        ewald(
                            &moved,
                            &q,
                            &cell.strained(eps),
                            &params,
                            ChargedCellCorrection::Background,
                        )
                        .unwrap()
                        .energy
                    };
                    let fd = (strained(1.0) - strained(-1.0)) / (2.0 * h);
                    let d = (analytic.row(a).get(b) - fd).abs();
                    if d > 1.0e-6 {
                        eprintln!(
                            "  {label} ({a},{b}): analytic {:+.9} fd {:+.9} d {d:.3e}",
                            analytic.row(a).get(b),
                            fd
                        );
                    }
                    worst = worst.max(d);
                }
            }
            eprintln!("{label}: worst strain-derivative deviation {worst:.3e}");
            assert!(
                worst < 1.0e-6,
                "{label}: strain derivative disagrees with finite differences by {worst:.3e}"
            );
        }
    }

    /// A charged wire has no finite energy per unit length — that must be
    /// reported, not papered over with an arbitrary transverse box.
    ///
    /// The energy of a charged wire moves as `−(Q²/L)·ln(R⊥)` with the transverse
    /// box size, and that is the physics rather than an artefact — so the test is
    /// not that the number is stable, which it cannot be, but that it moves at
    /// exactly the predicted rate.
    #[test]
    fn a_charged_wire_follows_the_logarithmic_law() {
        let q = 1.0_f64;
        let repeat = 4.0_f64;
        let mut previous: Option<(f64, f64)> = None;
        let mut worst = 0.0_f64;
        for width in [100.0_f64, 200.0, 400.0, 800.0] {
            let wire = Cell::orthorhombic(repeat, width, width).with_pbc([true, false, false]);
            let r = ewald(
                &[Vec3::zero()],
                &[q],
                &wire,
                &EwaldParams::default(),
                ChargedCellCorrection::Background,
            )
            .expect("a charged wire must be evaluated, with its reference reported");
            assert!(r.energy.is_finite());
            assert_eq!(
                wire_log_coefficient(&[q], &wire),
                q * q / repeat,
                "the reported coefficient must be +Q²/L"
            );
            if let Some((w0, e0)) = previous {
                let predicted = (q * q / repeat) * (width / w0).ln();
                let observed = r.energy - e0;
                eprintln!(
                    "  R⊥ {w0:6.0} -> {width:6.0}: dE observed {observed:+.9}, \
                     predicted {predicted:+.9}"
                );
                worst = worst.max((observed - predicted).abs());
            }
            previous = Some((width, r.energy));
        }
        assert!(
            worst < 1.0e-12,
            "the transverse-size dependence must follow +(Q²/L)·ln(R⊥) exactly, \
             worst deviation {worst:.3e}"
        );
    }

    /// `Forbid` still refuses a charged wire, for the caller who would rather
    /// have an error than a number carrying a reference length.
    #[test]
    fn forbid_still_refuses_a_charged_wire() {
        let wire = Cell::orthorhombic(4.0, 400.0, 400.0).with_pbc([true, false, false]);
        assert!(ewald(
            &[Vec3::zero()],
            &[1.0],
            &wire,
            &EwaldParams::default(),
            ChargedCellCorrection::Forbid
        )
        .is_none());
    }

    /// A charged wire must reduce to the neutral answer as the charge goes to
    /// zero — the regularisation must not leave a discontinuity behind.
    #[test]
    fn the_charged_wire_path_is_continuous_at_zero_charge() {
        let wire = Cell::orthorhombic(5.0, 300.0, 300.0).with_pbc([true, false, false]);
        let pos = vec![Vec3::new(0.0, 0.0, 0.0), Vec3::new(1.4, 0.3, 0.0)];
        let neutral = ewald(
            &pos,
            &[0.5, -0.5],
            &wire,
            &EwaldParams::default(),
            ChargedCellCorrection::Background,
        )
        .unwrap()
        .energy;
        let mut previous = f64::INFINITY;
        for eps in [1.0e-3_f64, 1.0e-5, 1.0e-7] {
            let e = ewald(
                &pos,
                &[0.5 + eps, -0.5],
                &wire,
                &EwaldParams::default(),
                ChargedCellCorrection::Background,
            )
            .unwrap()
            .energy;
            let gap = (e - neutral).abs();
            eprintln!("  net charge {eps:.0e}: |E − E_neutral| = {gap:.3e}");
            assert!(gap < previous, "the gap must close as the charge vanishes");
            previous = gap;
        }
        assert!(
            previous < 1.0e-5,
            "at a net charge of 1e-7 the charged and neutral paths should be \
             indistinguishable, gap {previous:.3e}"
        );
    }

    /// Simple cubic Madelung constant, a second independent lattice.
    #[test]
    fn simple_cubic_madelung_constant() {
        let m = madelung_constant(&Cell::cubic(1.0)).unwrap();
        // The simple-cubic Madelung (Wigner) constant for a jellium-neutralised
        // point charge, in the E = -alpha/(2L) convention with L = V^(1/3).
        assert!(
            (m - 2.837_297_479_5).abs() < 1.0e-6,
            "simple cubic Madelung constant came out {m}, expected 2.8372975"
        );
    }
}
