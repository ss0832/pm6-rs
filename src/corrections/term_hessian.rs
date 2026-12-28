// SPDX-License-Identifier: GPL-3.0-or-later

//! Second derivatives of the classical corrections, one **term** at a time.
//!
//! # The cost this exists to remove
//!
//! `correction_hessian` used to differentiate the *whole* correction energy five times for
//! every one of its `O(N²)` atom pairs, so the total was `O(N²)` blocks × `O(N²)` terms. That
//! made it the slowest path in the library — on the 102-atom benchmark, a 34-water cluster,
//! it was most of the wall clock.
//!
//! But every classical term is few-body. The H–H repulsion and the halogen term are pair
//! terms; hbsimple is a three-atom term; and an H4 hydrogen bond depends on the donor,
//! acceptor and bridging hydrogen plus their **covalently bonded** neighbours — which is a
//! handful of atoms, not the 20 Bohr neighbourhood the code used to walk. Differentiating each
//! term over its own atoms and scattering the result is `O(N_terms)`.
//!
//! # Why automatic differentiation rather than closed form
//!
//! The D3 dispersion Hessian is closed form ([`super::d3_hessian`]) because its structure — a
//! coefficient times a damped power law — makes the derivation tractable and checkable. The
//! hydrogen-bond terms are not like that: an H4 term is a product of seven factors, three of
//! which are sums of covalent-valence contributions carrying piecewise branches. Differentiating
//! a term over its own coordinates costs the same `O(N_terms)` and is exact by construction,
//! with no derivation to get wrong.
//!
//! # The seeding
//!
//! `Dual2` tracks three variables and its cost does not depend on how many are non-constant, so
//! a `3 × 3` block comes from **five** evaluations rather than nine — seed two coordinates of
//! one atom and one of the other, and read two mixed partials per pass. This is the same
//! repacking the old per-atom-pair loop used, applied to a term's own atoms instead of to every
//! pair in the system.
//!
//! The scratch position array is built **once per term** and mutated in place, then restored.
//! Rebuilding it per evaluation would put an `O(N)` factor straight back into the inner loop.

use crate::dual::Dual;
use crate::dual2::Dual2;
use crate::linalg::Matrix;

/// Seed the scratch array, evaluate, and restore — the one place that touches `scratch`.
#[inline]
fn seeded<F>(
    scratch: &mut [[Dual2; 3]],
    base: &[[f64; 3]],
    seeds: &[(usize, usize)],
    eval: &F,
) -> Dual2
where
    F: Fn(&[[Dual2; 3]]) -> Dual2,
{
    for (slot, &(atom, axis)) in seeds.iter().enumerate() {
        scratch[atom][axis] = Dual2::var(base[atom][axis], slot);
    }
    let e = eval(scratch);
    for &(atom, axis) in seeds {
        scratch[atom][axis] = Dual2::constant(base[atom][axis]);
    }
    e
}

/// Add a few-body term's second derivatives into `h`, over `atoms` only.
///
/// `atoms` must be a **superset** of what the term depends on: an extra atom costs evaluations
/// and contributes exact zeros, a missing one is silently wrong. `scratch` is a full-length
/// constant position array, reused across terms.
pub fn scatter_term<F>(
    h: &mut Matrix,
    atoms: &[usize],
    base: &[[f64; 3]],
    scratch: &mut [[Dual2; 3]],
    eval: F,
) where
    F: Fn(&[[Dual2; 3]]) -> Dual2,
{
    for (ia, &a) in atoms.iter().enumerate() {
        for &b in &atoms[ia..] {
            let mut blk = [[0.0f64; 3]; 3];
            if a == b {
                // Diagonal block: all three coordinates of one atom in one pass.
                let e = seeded(scratch, base, &[(a, 0), (a, 1), (a, 2)], &eval);
                for (k, row) in blk.iter_mut().enumerate() {
                    for (l, v) in row.iter_mut().enumerate() {
                        *v = e.h[k][l];
                    }
                }
            } else {
                // Nine mixed partials from five evaluations, two per pass.
                //
                // `l` is the seeded *axis* of atom `b`, not merely a column index, so the
                // range loop is the honest form here.
                #[allow(clippy::needless_range_loop)]
                for l in 0..3 {
                    let e = seeded(scratch, base, &[(a, 0), (a, 1), (b, l)], &eval);
                    blk[0][l] = e.h[0][2];
                    blk[1][l] = e.h[1][2];
                }
                let e = seeded(scratch, base, &[(a, 2), (b, 0), (b, 1)], &eval);
                blk[2][0] = e.h[0][1];
                blk[2][1] = e.h[0][2];
                blk[2][2] = seeded(scratch, base, &[(a, 2), (b, 2)], &eval).h[0][1];
            }

            for (k, row) in blk.iter().enumerate() {
                for (l, &v) in row.iter().enumerate() {
                    if a == b {
                        h[(3 * a + k, 3 * a + l)] += v;
                    } else {
                        h[(3 * a + k, 3 * b + l)] += v;
                        h[(3 * b + l, 3 * a + k)] += v;
                    }
                }
            }
        }
    }
}

/// The classical correction Hessian, excluding the D3 dispersion.
///
/// Dispersion is assembled in closed form by [`super::d3_hessian::dispersion_hessian`]; every
/// other term is scattered here. Together they are the whole correction Hessian, **exact
/// everywhere** — the distance screen the old per-atom-pair loop needed is gone, and with it
/// the last approximation in this path.
pub fn scattered_correction_hessian(
    numbers: &[u8],
    positions: &[[f64; 3]],
    opts: super::CorrectionOptions,
    nb: &super::CorrectionNeighbors,
) -> Matrix {
    use super::Variant;
    let n = numbers.len();
    let mut h = Matrix::zeros(3 * n, 3 * n);
    if opts.is_empty() {
        return h;
    }
    let mut scratch: Vec<[Dual2; 3]> = positions
        .iter()
        .map(|p| {
            [
                Dual2::constant(p[0]),
                Dual2::constant(p[1]),
                Dual2::constant(p[2]),
            ]
        })
        .collect();

    match opts.variant {
        Variant::Pm6 => {}
        Variant::Pm6D3 => {
            for t in &super::d3::hbsimple_terms(numbers, nb) {
                let atoms = dedup(t.atoms());
                scatter_term(&mut h, &atoms, positions, &mut scratch, |p| {
                    super::d3::hbsimple_term_energy_g(p, t) * crate::constants::HARTREE_TO_EV
                });
            }
        }
        Variant::Pm6D3H4 | Variant::Pm6D3H4X => {
            for t in &super::h4::h4_terms(numbers, positions, nb) {
                let atoms = t.atoms();
                scatter_term(&mut h, &atoms, positions, &mut scratch, |p| {
                    super::h4::h4_term_energy_g(numbers, p, t, opts.h4_smoothing)
                        * crate::constants::KCAL_TO_EV
                });
            }
            for t in &super::h4::hh_rep_terms(numbers, nb) {
                let atoms = dedup(t.atoms());
                scatter_term(&mut h, &atoms, positions, &mut scratch, |p| {
                    super::h4::hh_rep_term_energy_g(p, t) * crate::constants::KCAL_TO_EV
                });
            }
        }
    }
    if opts.variant.wants_x() {
        for t in &super::hx::hx_terms(numbers, positions, nb) {
            let atoms = dedup(t.atoms());
            scatter_term(&mut h, &atoms, positions, &mut scratch, |p| {
                super::hx::hx_term_energy_g(p, t) * crate::constants::KCAL_TO_EV
            });
        }
    }
    if opts.heat_terms {
        for t in &super::heat::triple_terms(numbers, nb) {
            let atoms = dedup(t.atoms());
            scatter_term(&mut h, &atoms, positions, &mut scratch, |p| {
                super::heat::triple_term_energy_g(p, t) * crate::constants::KCAL_TO_EV
            });
        }
        for t in &super::heat::planar_n_terms(numbers, positions, nb) {
            let atoms = dedup(t.atoms());
            scatter_term(&mut h, &atoms, positions, &mut scratch, |p| {
                super::heat::planar_n_term_energy_g(p, t) * crate::constants::KCAL_TO_EV
            });
        }
    }
    if opts.mm_correction {
        for t in &super::amide::amide_terms(numbers, positions, nb) {
            let atoms = dedup(t.atoms());
            scatter_term(&mut h, &atoms, positions, &mut scratch, |p| {
                super::amide::amide_term_energy_g(p, t) * crate::constants::KCAL_TO_EV
            });
        }
    }
    h
}

/// Add a few-body term's **first** derivatives into `gradient`, over `atoms` only.
///
/// The first-order twin of [`scatter_term`], and it exists for the same reason: a term that
/// involves four atoms should be differentiated four times, not once for every atom in the
/// system. [`Dual`] carries three derivative slots, which is exactly one atom's worth, so a
/// term with `k` participants costs `k` evaluations *of that term* — against the `N`
/// evaluations *of the whole correction energy* the per-atom loop used to cost.
///
/// `atoms` must be a **superset** of what the term depends on, and free of duplicates: an
/// extra atom contributes exact zeros, a missing one is silently wrong, and a repeated one
/// double-counts.
pub fn scatter_term_gradient<F>(
    gradient: &mut [crate::math::Vec3],
    atoms: &[usize],
    base: &[[f64; 3]],
    scratch: &mut [[Dual; 3]],
    eval: F,
) where
    F: Fn(&[[Dual; 3]]) -> Dual,
{
    for &a in atoms {
        for axis in 0..3 {
            scratch[a][axis] = Dual::var(base[a][axis], axis);
        }
        let e = eval(scratch);
        for axis in 0..3 {
            scratch[a][axis] = Dual::constant(base[a][axis]);
        }
        gradient[a] += crate::math::Vec3::new(e.d[0], e.d[1], e.d[2]);
    }
}

/// The classical correction gradient, excluding the D3 dispersion.
///
/// The first-order mirror of [`scattered_correction_hessian`], term for term and variant for
/// variant — deliberately so, because the two must agree about which terms exist and a second
/// list would be a second chance to disagree. Dispersion is assembled in closed form by
/// [`super::d3_hessian::dispersion_gradient`].
pub fn scattered_correction_gradient(
    numbers: &[u8],
    positions: &[[f64; 3]],
    opts: super::CorrectionOptions,
    nb: &super::CorrectionNeighbors,
    gradient: &mut [crate::math::Vec3],
) {
    use super::Variant;
    if opts.is_empty() {
        return;
    }
    let mut scratch: Vec<[Dual; 3]> = positions
        .iter()
        .map(|p| {
            [
                Dual::constant(p[0]),
                Dual::constant(p[1]),
                Dual::constant(p[2]),
            ]
        })
        .collect();

    match opts.variant {
        Variant::Pm6 => {}
        Variant::Pm6D3 => {
            for t in &super::d3::hbsimple_terms(numbers, nb) {
                let atoms = dedup(t.atoms());
                scatter_term_gradient(gradient, &atoms, positions, &mut scratch, |p| {
                    super::d3::hbsimple_term_energy_g(p, t) * crate::constants::HARTREE_TO_EV
                });
            }
        }
        Variant::Pm6D3H4 | Variant::Pm6D3H4X => {
            for t in &super::h4::h4_terms(numbers, positions, nb) {
                let atoms = t.atoms();
                scatter_term_gradient(gradient, &atoms, positions, &mut scratch, |p| {
                    super::h4::h4_term_energy_g(numbers, p, t, opts.h4_smoothing)
                        * crate::constants::KCAL_TO_EV
                });
            }
            for t in &super::h4::hh_rep_terms(numbers, nb) {
                let atoms = dedup(t.atoms());
                scatter_term_gradient(gradient, &atoms, positions, &mut scratch, |p| {
                    super::h4::hh_rep_term_energy_g(p, t) * crate::constants::KCAL_TO_EV
                });
            }
        }
    }
    if opts.variant.wants_x() {
        for t in &super::hx::hx_terms(numbers, positions, nb) {
            let atoms = dedup(t.atoms());
            scatter_term_gradient(gradient, &atoms, positions, &mut scratch, |p| {
                super::hx::hx_term_energy_g(p, t) * crate::constants::KCAL_TO_EV
            });
        }
    }
    if opts.heat_terms {
        for t in &super::heat::triple_terms(numbers, nb) {
            let atoms = dedup(t.atoms());
            scatter_term_gradient(gradient, &atoms, positions, &mut scratch, |p| {
                super::heat::triple_term_energy_g(p, t) * crate::constants::KCAL_TO_EV
            });
        }
        for t in &super::heat::planar_n_terms(numbers, positions, nb) {
            let atoms = dedup(t.atoms());
            scatter_term_gradient(gradient, &atoms, positions, &mut scratch, |p| {
                super::heat::planar_n_term_energy_g(p, t) * crate::constants::KCAL_TO_EV
            });
        }
    }
    if opts.mm_correction {
        for t in &super::amide::amide_terms(numbers, positions, nb) {
            let atoms = dedup(t.atoms());
            scatter_term_gradient(gradient, &atoms, positions, &mut scratch, |p| {
                super::amide::amide_term_energy_g(p, t) * crate::constants::KCAL_TO_EV
            });
        }
    }
}

/// A term's atom list, deduplicated.
///
/// A self-image pair has `i == j`, and scattering the same index twice would double-count the
/// block rather than describe two atoms.
fn dedup<const N: usize>(atoms: [usize; N]) -> Vec<usize> {
    let mut v = atoms.to_vec();
    v.sort_unstable();
    v.dedup();
    v
}

// ----------------------------------------------------------------------------------------
// Localised terms: the same second derivatives, resolved by lattice image
// ----------------------------------------------------------------------------------------

use super::h4::Instance;

/// One classical term, differentiated over its own participants and ready to be scattered at
/// any wavevector.
///
/// # Why the participants are instances rather than atoms
///
/// [`scatter_term`] differentiates over **home atom indices**, so seeding atom `a` moves every
/// periodic image of `a` at once. That is exactly `∂/∂u_a(q=0)`, and exactly wrong at any other
/// `q`, where two images of the same atom carry different phases `e^{iq·T}`.
///
/// So a term is first expanded into its own little molecule — one slot per distinct
/// `(atom, image)` — differentiated there, and only then scattered back onto home atoms with
/// the phase each image earns. Summing the block over all `(m, n)` with no phase reproduces
/// the `q = 0` answer, which is what
/// [`the_localised_terms_reproduce_the_home_cell_hessian`](crate::corrections::term_hessian)
/// checks.
pub(crate) struct LocalTermBlock {
    /// Slot order: the home atom index and the lattice shift (Bohr) that places this image.
    pub(crate) participants: Vec<Instance>,
    /// `∂²E/∂u_m∂u_n` over the participants, `3k × 3k`, in eV/Bohr².
    pub(crate) block: Matrix,
}

/// Assigns each distinct `(atom, image)` a slot.
///
/// Keyed on the **exact bits** of the shift rather than on a rounded lattice translation, so
/// two instances are merged only when their positions are bit-identical. Merging on a rounded
/// key would risk substituting one instance's shift for another's and moving the energy in its
/// last bits; splitting one instance into two only costs an extra slot, and both copies then
/// carry the same phase anyway.
#[derive(Default)]
struct Slots {
    map: std::collections::HashMap<(usize, [u64; 3]), usize>,
    list: Vec<Instance>,
}

impl Slots {
    fn of(&mut self, inst: Instance) -> usize {
        let key = (
            inst.index,
            [
                inst.shift[0].to_bits(),
                inst.shift[1].to_bits(),
                inst.shift[2].to_bits(),
            ],
        );
        if let Some(&slot) = self.map.get(&key) {
            return slot;
        }
        let slot = self.list.len();
        self.list.push(inst);
        self.map.insert(key, slot);
        slot
    }
}

/// Differentiate one localised term over its participants.
fn block_over<F>(slots: Slots, numbers: &[u8], positions: &[[f64; 3]], eval: F) -> LocalTermBlock
where
    F: Fn(&[u8], &[[Dual2; 3]]) -> Dual2,
{
    let participants = slots.list;
    let k = participants.len();
    let local_pos: Vec<[f64; 3]> = participants
        .iter()
        .map(|p| {
            let base = positions[p.index];
            [
                base[0] + p.shift[0],
                base[1] + p.shift[1],
                base[2] + p.shift[2],
            ]
        })
        .collect();
    let local_numbers: Vec<u8> = participants.iter().map(|p| numbers[p.index]).collect();
    let mut scratch: Vec<[Dual2; 3]> = local_pos
        .iter()
        .map(|p| {
            [
                Dual2::constant(p[0]),
                Dual2::constant(p[1]),
                Dual2::constant(p[2]),
            ]
        })
        .collect();
    let atoms: Vec<usize> = (0..k).collect();
    let mut block = Matrix::zeros(3 * k, 3 * k);
    scatter_term(&mut block, &atoms, &local_pos, &mut scratch, |p| {
        eval(&local_numbers, p)
    });
    LocalTermBlock {
        participants,
        block,
    }
}

/// Every classical correction term except the D3 dispersion, each differentiated over its own
/// lattice images.
///
/// The enumeration is the same as [`scattered_correction_hessian`]'s, term for term and in the
/// same order; only the differentiation frame differs. Dispersion is not here because it is not
/// few-body — its coordination-number coupling reaches every atom — and is handled in closed
/// form by [`super::d3_hessian`].
pub(crate) fn localised_correction_terms(
    numbers: &[u8],
    positions: &[[f64; 3]],
    opts: super::CorrectionOptions,
    nb: &super::CorrectionNeighbors,
) -> Vec<LocalTermBlock> {
    use super::Variant;
    let mut out = Vec::new();
    if opts.is_empty() {
        return out;
    }

    match opts.variant {
        Variant::Pm6 => {}
        Variant::Pm6D3 => {
            for t in &super::d3::hbsimple_terms(numbers, nb) {
                let mut slots = Slots::default();
                let i = slots.of(Instance::home(t.i));
                let j = slots.of(Instance {
                    index: t.j,
                    shift: t.j_shift,
                });
                let h = slots.of(Instance {
                    index: t.h,
                    shift: t.h_shift,
                });
                let local = super::d3::HbSimpleTerm {
                    i,
                    j,
                    h,
                    j_shift: [0.0; 3],
                    h_shift: [0.0; 3],
                    shortcut: t.shortcut,
                    cab: t.cab,
                };
                out.push(block_over(slots, numbers, positions, |_, p| {
                    super::d3::hbsimple_term_energy_g(p, &local) * crate::constants::HARTREE_TO_EV
                }));
            }
        }
        Variant::Pm6D3H4 | Variant::Pm6D3H4X => {
            for t in &super::h4::h4_terms(numbers, positions, nb) {
                let mut slots = Slots::default();
                let local = t.localise(|inst| slots.of(inst));
                let smoothing = opts.h4_smoothing;
                out.push(block_over(slots, numbers, positions, move |nums, p| {
                    super::h4::h4_term_energy_g(nums, p, &local, smoothing)
                        * crate::constants::KCAL_TO_EV
                }));
            }
            for t in &super::h4::hh_rep_terms(numbers, nb) {
                let mut slots = Slots::default();
                let i = slots.of(Instance::home(t.i));
                let j = slots.of(Instance {
                    index: t.j,
                    shift: t.shift,
                });
                let local = super::h4::HhRepTerm {
                    i,
                    j,
                    shift: [0.0; 3],
                };
                out.push(block_over(slots, numbers, positions, |_, p| {
                    super::h4::hh_rep_term_energy_g(p, &local) * crate::constants::KCAL_TO_EV
                }));
            }
        }
    }

    if opts.variant.wants_x() {
        for t in &super::hx::hx_terms(numbers, positions, nb) {
            let mut slots = Slots::default();
            let i = slots.of(Instance::home(t.i));
            let j = slots.of(Instance {
                index: t.j,
                shift: t.shift,
            });
            let local = super::hx::HxTerm {
                i,
                j,
                shift: [0.0; 3],
                a_x: t.a_x,
                b_x: t.b_x,
            };
            out.push(block_over(slots, numbers, positions, |_, p| {
                super::hx::hx_term_energy_g(p, &local) * crate::constants::KCAL_TO_EV
            }));
        }
    }
    if opts.heat_terms {
        for t in &super::heat::triple_terms(numbers, nb) {
            let mut slots = Slots::default();
            let i = slots.of(Instance::home(t.i));
            let j = slots.of(Instance {
                index: t.j,
                shift: t.shift,
            });
            let local = super::heat::TripleTerm {
                i,
                j,
                shift: [0.0; 3],
            };
            out.push(block_over(slots, numbers, positions, |_, p| {
                super::heat::triple_term_energy_g(p, &local) * crate::constants::KCAL_TO_EV
            }));
        }
        for t in &super::heat::planar_n_terms(numbers, positions, nb) {
            let mut slots = Slots::default();
            let n = slots.of(Instance::home(t.n));
            let ligands = t
                .ligands
                .map(|(index, shift)| (slots.of(Instance { index, shift }), [0.0; 3]));
            let local = super::heat::PlanarNTerm { n, ligands };
            out.push(block_over(slots, numbers, positions, |_, p| {
                super::heat::planar_n_term_energy_g(p, &local) * crate::constants::KCAL_TO_EV
            }));
        }
    }
    if opts.mm_correction {
        for t in &super::amide::amide_terms(numbers, positions, nb) {
            let mut slots = Slots::default();
            let images = t
                .images
                .map(|(index, shift)| (slots.of(Instance { index, shift }), [0.0; 3]));
            let local = super::amide::AmideTerm { images };
            out.push(block_over(slots, numbers, positions, |_, p| {
                super::amide::amide_term_energy_g(p, &local) * crate::constants::KCAL_TO_EV
            }));
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::corrections::{CorrectionNeighbors, CorrectionOptions, Variant};
    use crate::pbc::Cell;

    /// A water chain: hydrogen bonds that cross the cell boundary, so the terms genuinely
    /// involve more than one lattice image and the localisation has something to do.
    fn water_chain() -> (Vec<u8>, Vec<[f64; 3]>, Cell) {
        let ang = 1.0 / crate::constants::BOHR_TO_ANGSTROM;
        let numbers = vec![8, 1, 1, 8, 1, 1];
        let positions: Vec<[f64; 3]> = [
            [0.000, 0.000, 0.000],
            [0.958, 0.000, 0.000],
            [-0.240, 0.927, 0.000],
            [2.800, 0.300, 0.000],
            [3.758, 0.300, 0.000],
            [2.560, 1.227, 0.000],
        ]
        .iter()
        .map(|p| [p[0] * ang, p[1] * ang, p[2] * ang])
        .collect();
        (
            numbers,
            positions,
            Cell::orthorhombic(5.6 * ang, 12.0 * ang, 12.0 * ang),
        )
    }

    /// Summed with no phase, the per-image blocks must reproduce the home-cell Hessian.
    ///
    /// This is the `q = 0` limit, and it is the check that the localisation is a change of
    /// *frame* and not of physics: differentiating a term over its images and adding the
    /// results back onto the home atoms is the chain rule for `∂/∂u_a(q=0)`, which moves every
    /// image of `a` together — exactly what [`scattered_correction_hessian`] computes directly.
    ///
    /// The two differ only in summation order, so the tolerance is rounding, not physics.
    #[test]
    fn the_localised_terms_reproduce_the_home_cell_hessian() {
        let (numbers, positions, cell) = water_chain();
        let n = numbers.len();
        for variant in [Variant::Pm6D3, Variant::Pm6D3H4, Variant::Pm6D3H4X] {
            let mut opts = CorrectionOptions::new(variant);
            opts.cell = Some(cell);
            let nb = CorrectionNeighbors::from_triples(&positions, Some(&cell), opts.cutoffs);

            let direct = scattered_correction_hessian(&numbers, &positions, opts, &nb);

            let mut summed = Matrix::zeros(3 * n, 3 * n);
            let terms = localised_correction_terms(&numbers, &positions, opts, &nb);
            assert!(!terms.is_empty(), "{variant:?} produced no localised terms");
            for term in &terms {
                let k = term.participants.len();
                for m in 0..k {
                    for p in 0..k {
                        let (a, b) = (term.participants[m].index, term.participants[p].index);
                        for al in 0..3 {
                            for be in 0..3 {
                                summed[(3 * a + al, 3 * b + be)] +=
                                    term.block[(3 * m + al, 3 * p + be)];
                            }
                        }
                    }
                }
            }

            let worst = direct
                .as_slice()
                .iter()
                .zip(summed.as_slice())
                .fold(0.0_f64, |w, (x, y)| w.max((x - y).abs()));
            let scale = direct
                .as_slice()
                .iter()
                .fold(0.0_f64, |w, x| w.max(x.abs()));
            assert!(
                worst < 1.0e-9 * scale.max(1.0),
                "{variant:?}: localised terms differ from the home-cell Hessian by {worst:.3e} \
                 (largest element {scale:.3e})"
            );
        }
    }

    /// The localisation must actually be resolving images, otherwise the test above would pass
    /// on a system where every term sits inside one cell and proves nothing.
    #[test]
    fn the_chain_really_has_terms_spanning_more_than_one_image() {
        let (numbers, positions, cell) = water_chain();
        let mut opts = CorrectionOptions::new(Variant::Pm6D3H4X);
        opts.cell = Some(cell);
        let nb = CorrectionNeighbors::from_triples(&positions, Some(&cell), opts.cutoffs);
        let terms = localised_correction_terms(&numbers, &positions, opts, &nb);
        let spanning = terms
            .iter()
            .filter(|t| t.participants.iter().any(|p| p.shift != [0.0; 3]))
            .count();
        assert!(
            spanning > 0,
            "no correction term reaches a periodic image, so the phase would never be exercised"
        );
        eprintln!("{spanning} of {} terms span an image", terms.len());
    }
}
