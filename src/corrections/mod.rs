// SPDX-License-Identifier: GPL-3.0-or-later

//! Post-SCF classical corrections for the PM6 derived methods:
//! **D3** dispersion, **H4** hydrogen-bond, and **X** halogen-bond terms,
//! composable into PM6-D3, PM6-D3H4 and PM6-D3H4X.
//!
//! All three are classical functions of the geometry only (no SCF coupling), so they are added
//! to the total energy after the SCF converges. They are written **generic over
//! [`crate::dual::Scalar`]**, so the same source yields the energy (`f64`), the gradient
//! ([`crate::dual::Dual`]) and the exact **analytic** Hessian ([`crate::dual2::Dual2`]) — the D3
//! coordination-number coupling included, since the coordination numbers are computed in the same
//! generic arithmetic.

pub mod amide;
pub mod d3;
pub mod d3_hessian;
pub mod h4;
pub mod heat;
pub mod hx;
pub mod term_hessian;

use crate::dual::Scalar;
use crate::system::Molecule;

/// Extract `(atomic numbers, Bohr positions)` from a molecule, for callers that
/// drive the generic kernels themselves (the periodic gradient, for one).
pub fn geometry_f64_pub(mol: &Molecule) -> (Vec<u8>, Vec<[f64; 3]>) {
    geometry_f64(mol)
}

/// Extract `(atomic numbers, Bohr positions)` from a molecule for the generic energy kernels.
pub(crate) fn geometry_f64(mol: &Molecule) -> (Vec<u8>, Vec<[f64; 3]>) {
    let numbers = mol.atoms.iter().map(|a| a.z).collect();
    let pos = mol
        .atoms
        .iter()
        .map(|a| [a.position.x, a.position.y, a.position.z])
        .collect();
    (numbers, pos)
}

/// Squared interatomic distance for a generic geometry.
#[inline]
pub(crate) fn dist2_g<S: Scalar>(a: &[S; 3], b: &[S; 3]) -> S {
    let (dx, dy, dz) = (a[0] - b[0], a[1] - b[1], a[2] - b[2]);
    dx * dx + dy * dy + dz * dz
}
/// Interatomic distance for a generic geometry.
///
/// Kept alongside [`dist2_g`] for kernels that need the distance directly; the
/// neighbour-list kernels build displacements from `pos[j] + shift - pos[i]`
/// instead, so this is currently used only by the pairwise helpers.
#[inline]
#[allow(dead_code)]
pub(crate) fn dist_g<S: Scalar>(a: &[S; 3], b: &[S; 3]) -> S {
    dist2_g(a, b).sqrt()
}

/// Real-space cutoffs (Bohr) for the classical correction lattice/pair sums.
///
/// Every correction term decays at least as fast as `1/R⁶`, so all of them
/// converge absolutely and a real-space cutoff is exact to any chosen tolerance
/// — unlike the electrostatics, none of these needs Ewald summation.
///
/// The defaults are the DFT-D3 reference values, which put the truncation error
/// well below 1 µeV (see `d3::tests::energy_is_converged_at_the_default_cutoff`).
/// They matter for periodic systems, where an uncapped sum has no meaning, and
/// for large molecules, where the uncapped `O(N²)` pair set is the cost.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CorrectionCutoffs {
    /// D3 dispersion pair sum (DFT-D3 `rthr`, 9000 Bohr² → 94.9 Bohr).
    pub dispersion: f64,
    /// D3 coordination numbers (DFT-D3 `cn_thr`, 1600 Bohr² → 40 Bohr).
    pub coordination: f64,
    /// H4 / H–H / halogen-bond terms. The H4 donor–acceptor range is 5.5 Å and
    /// the covalent-valence probe reaches ~1.6 × the covalent-radius sum, so
    /// 20 Bohr (10.6 Å) covers every contributing triple with room to spare.
    pub short_range: f64,
}

impl Default for CorrectionCutoffs {
    fn default() -> Self {
        Self {
            dispersion: 9000.0_f64.sqrt(),
            coordination: 1600.0_f64.sqrt(),
            short_range: 20.0,
        }
    }
}

/// Options controlling how the classical corrections are evaluated.
///
/// The default is bit-exact with MOPAC. [`h4_smoothing`](Self::h4_smoothing) is
/// the one knob that trades a controlled, narrow energy deviation for a
/// differentiable surface — see [`h4::H4Smoothing`] for why the MOPAC surface is
/// not differentiable everywhere.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CorrectionOptions {
    pub variant: Variant,
    /// Not a setting: every PM6 energy has the terms of [`heat`], and only the internal routines
    /// that difference the electronic part alone leave them out.
    #[doc(hidden)]
    pub heat_terms: bool,
    /// MOPAC's correction to the barrier of a `CO–NH` bond; see [`amide`]. Off by default.
    pub mm_correction: bool,
    pub h4_smoothing: h4::H4Smoothing,
    pub cutoffs: CorrectionCutoffs,
    /// Periodic cell, or `None` for a molecule. When set, every correction is
    /// evaluated as a lattice sum over images.
    pub cell: Option<crate::pbc::Cell>,
}

impl Default for CorrectionOptions {
    fn default() -> Self {
        Self {
            variant: Variant::default(),
            heat_terms: true,
            mm_correction: false,
            h4_smoothing: h4::H4Smoothing::default(),
            cutoffs: CorrectionCutoffs::default(),
            cell: None,
        }
    }
}

impl CorrectionOptions {
    pub fn new(variant: Variant) -> Self {
        Self {
            variant,
            ..Self::default()
        }
    }

    /// Nothing at all to add.
    pub fn is_empty(&self) -> bool {
        self.variant == Variant::Pm6 && !self.heat_terms && !self.mm_correction
    }
}

/// Pair topology for the correction kernels, built once per geometry and reused
/// by the energy, the gradient and the Hessian.
///
/// Three lists because the terms have very different ranges, and pair count
/// grows as the cube of the cutoff: sharing one 95 Bohr list with the 20 Bohr
/// H4 terms would cost ~100× more pairs than they need.
///
/// The lists are **image aware**, so the same code evaluates a molecule (no
/// cell, home images only) and a periodic system (a lattice sum over images).
/// The lists are behind `Arc` because the correction Hessian builds a variant of this struct for
/// each of `N²/2` atom pairs, swapping one list and keeping the other two. Owning them made that
/// two full list copies per pair, which is `O(N³)` of pure copying and was measurably worse than
/// the walk it was meant to save.
#[derive(Clone, Debug)]
pub struct CorrectionNeighbors {
    /// D3 dispersion pairs.
    pub dispersion: std::sync::Arc<crate::neighbors::NeighborList>,
    /// D3 coordination-number pairs.
    pub coordination: std::sync::Arc<crate::neighbors::NeighborList>,
    /// H4 / H–H / halogen-bond pairs.
    pub short_range: std::sync::Arc<crate::neighbors::NeighborList>,
}

impl CorrectionNeighbors {
    /// Build the three lists for a geometry, optionally periodic.
    pub fn build(
        positions: &[crate::math::Vec3],
        cell: Option<&crate::pbc::Cell>,
        cutoffs: CorrectionCutoffs,
    ) -> Self {
        use crate::neighbors::NeighborList;
        use std::sync::Arc;
        Self {
            dispersion: Arc::new(NeighborList::build(positions, cell, cutoffs.dispersion)),
            coordination: Arc::new(NeighborList::build(positions, cell, cutoffs.coordination)),
            short_range: Arc::new(NeighborList::build(positions, cell, cutoffs.short_range)),
        }
    }

    /// Build from Bohr position triples (the form the kernels carry).
    pub fn from_triples(
        pos: &[[f64; 3]],
        cell: Option<&crate::pbc::Cell>,
        cutoffs: CorrectionCutoffs,
    ) -> Self {
        let v: Vec<crate::math::Vec3> = pos
            .iter()
            .map(|p| crate::math::Vec3::new(p[0], p[1], p[2]))
            .collect();
        Self::build(&v, cell, cutoffs)
    }
}

impl CorrectionNeighbors {
    /// The lists the terms of `opts` read. Plain PM6 needs only pairs within bonding reach, so
    /// it does not pay for the 95 Bohr dispersion list.
    pub fn for_options(pos: &[[f64; 3]], opts: &CorrectionOptions) -> Self {
        let mut cutoffs = opts.cutoffs;
        if opts.variant == Variant::Pm6 {
            cutoffs.dispersion = 0.0;
            cutoffs.coordination = 0.0;
            cutoffs.short_range = heat::REACH;
        } else {
            cutoffs.short_range = cutoffs.short_range.max(heat::REACH);
        }
        Self::from_triples(pos, opts.cell.as_ref(), cutoffs)
    }
}

impl From<Variant> for CorrectionOptions {
    fn from(variant: Variant) -> Self {
        Self::new(variant)
    }
}

/// Total correction energy (eV), **generic over the scalar** — the single source used for the
/// energy (`f64`), gradient (`Dual`) and analytic Hessian (`Dual2`). `pos` is the Bohr geometry.
pub fn correction_energy_g<S: Scalar>(
    numbers: &[u8],
    pos: &[[S; 3]],
    opts: impl Into<CorrectionOptions>,
) -> S {
    let opts = opts.into();
    if opts.is_empty() {
        return S::cst(0.0);
    }
    // The neighbour topology is fixed by the reference geometry; AD perturbs it
    // only infinitesimally, so it is safe (and much cheaper) to build the list
    // from the scalar *values*. Callers that evaluate repeatedly at one geometry
    // should build it once and use `correction_energy_nb_g`.
    let values: Vec<[f64; 3]> = pos
        .iter()
        .map(|p| [p[0].val(), p[1].val(), p[2].val()])
        .collect();
    let nb = CorrectionNeighbors::for_options(&values, &opts);
    correction_energy_nb_g(numbers, pos, opts, &nb)
}

/// Total correction energy (eV) with a prebuilt neighbour topology.
///
/// Separated from [`correction_energy_g`] because the gradient and Hessian
/// evaluate the same geometry many times over; rebuilding the lists per
/// evaluation would dominate the cost.
pub fn correction_energy_nb_g<S: Scalar>(
    numbers: &[u8],
    pos: &[[S; 3]],
    opts: CorrectionOptions,
    nb: &CorrectionNeighbors,
) -> S {
    dispersion_energy_g(numbers, pos, opts, nb)
        + correction_energy_no_dispersion_g(numbers, pos, opts, nb)
}

/// The D3 dispersion term alone.
pub fn dispersion_energy_g<S: Scalar>(
    numbers: &[u8],
    pos: &[[S; 3]],
    opts: CorrectionOptions,
    nb: &CorrectionNeighbors,
) -> S {
    match dispersion_params(opts.variant) {
        Some(p) => d3::d3_energy_g(numbers, pos, &p, nb),
        None => S::cst(0.0),
    }
}

/// The D3 parameter set a variant uses, or `None` for plain PM6.
pub fn dispersion_params(variant: Variant) -> Option<d3::D3Params> {
    match variant {
        Variant::Pm6 => None,
        Variant::Pm6D3 => Some(d3::D3Params::pm6_d3()),
        Variant::Pm6D3H4 | Variant::Pm6D3H4X => Some(d3::D3Params::pm6_d3h4()),
    }
}

/// Everything **except** the D3 dispersion.
///
/// Split out because the dispersion Hessian is now assembled in closed form
/// ([`d3_hessian::dispersion_hessian`]), and the automatic-differentiation path that handles the
/// rest should not keep paying for it. The difference is not marginal: dispersion is the only
/// term that walks the 94.87 Bohr pair list and the 40 Bohr coordination list — everything here
/// reads the 20 Bohr short-range list alone — and the AD path evaluates this function five times
/// for every atom pair.
pub fn correction_energy_no_dispersion_g<S: Scalar>(
    numbers: &[u8],
    pos: &[[S; 3]],
    opts: CorrectionOptions,
    nb: &CorrectionNeighbors,
) -> S {
    let mut e = S::cst(0.0);
    match opts.variant {
        Variant::Pm6 => {}
        Variant::Pm6D3 => {
            e = e + d3::hbsimple_energy_g(numbers, pos, nb);
        }
        Variant::Pm6D3H4 | Variant::Pm6D3H4X => {
            e = e + h4::h4_energy_smoothed_g(numbers, pos, opts.h4_smoothing, nb);
            e = e + h4::hh_rep_energy_g(numbers, pos, nb);
        }
    }
    if opts.variant.wants_x() {
        e = e + hx::hx_energy_g(numbers, pos, nb);
    }
    if opts.heat_terms {
        e = e + heat::heat_energy_g(numbers, pos, nb);
    }
    if opts.mm_correction {
        e = e + amide::amide_energy_g(numbers, pos, nb);
    }
    e
}

/// PM6 method variant selecting which post-SCF corrections are applied.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum Variant {
    /// Plain PM6 (no corrections).
    #[default]
    Pm6,
    /// PM6-D3: Grimme D3 dispersion.
    Pm6D3,
    /// PM6-D3H4: D3 dispersion + H4 hydrogen-bond correction.
    Pm6D3H4,
    /// PM6-D3H4X: D3 + H4 + halogen-bond correction.
    Pm6D3H4X,
}

impl Variant {
    /// Parse a method string ("PM6", "PM6-D3", "PM6-D3H4", "PM6-D3H4X").
    pub fn parse(s: &str) -> Option<Self> {
        match s.to_ascii_uppercase().replace([' ', '_'], "-").as_str() {
            "PM6" => Some(Self::Pm6),
            "PM6-D3" => Some(Self::Pm6D3),
            "PM6-D3H4" => Some(Self::Pm6D3H4),
            "PM6-D3H4X" => Some(Self::Pm6D3H4X),
            _ => None,
        }
    }

    fn wants_x(self) -> bool {
        matches!(self, Self::Pm6D3H4X)
    }
}

/// Individual correction energies (eV).
#[derive(Clone, Copy, Debug, Default)]
pub struct CorrectionEnergies {
    pub d3_ev: f64,
    /// Hydrogen-bond term: `hbsimple` for PM6-D3, the full H4 model for the
    /// D3H4 family.
    pub h4_ev: f64,
    /// H–H repulsion (`energy_corr_hh_rep`), added for the D3H4 family.
    pub hh_ev: f64,
    pub hx_ev: f64,
    /// The C≡C and planar-nitrogen terms of [`heat`], present in every variant.
    pub heat_ev: f64,
    /// The `CO–NH` term of [`amide`]; zero unless it is asked for.
    pub mm_ev: f64,
}

impl CorrectionEnergies {
    pub fn total(&self) -> f64 {
        self.d3_ev + self.h4_ev + self.hh_ev + self.hx_ev + self.heat_ev + self.mm_ev
    }
}

/// Compute the post-SCF correction energies (eV) for a variant, matching
/// MOPAC's `dftd3` driver: PM6-D3 = D3 dispersion (Grimme's hard-wired set) +
/// the simple `hbsimple` hydrogen-bond term; the D3H4 family = D3 dispersion
/// (the `v_par6` set, no C8) + the full H4 model, plus X for D3H4X.
pub fn correction_energies(
    mol: &Molecule,
    opts: impl Into<CorrectionOptions>,
) -> CorrectionEnergies {
    let opts = opts.into();
    let (numbers, pos) = geometry_f64(mol);
    let nb = CorrectionNeighbors::for_options(&pos, &opts);
    let mut c = CorrectionEnergies::default();
    match opts.variant {
        Variant::Pm6 => {}
        Variant::Pm6D3 => {
            c.d3_ev = d3::d3_energy_g::<f64>(&numbers, &pos, &d3::D3Params::pm6_d3(), &nb);
            c.h4_ev = d3::hbsimple_energy_g::<f64>(&numbers, &pos, &nb);
        }
        Variant::Pm6D3H4 | Variant::Pm6D3H4X => {
            c.d3_ev = d3::d3_energy_g::<f64>(&numbers, &pos, &d3::D3Params::pm6_d3h4(), &nb);
            c.h4_ev = h4::h4_energy_smoothed_g::<f64>(&numbers, &pos, opts.h4_smoothing, &nb);
            c.hh_ev = h4::hh_rep_energy_g::<f64>(&numbers, &pos, &nb);
        }
    }
    if opts.variant.wants_x() {
        c.hx_ev = hx::hx_energy_g::<f64>(&numbers, &pos, &nb);
    }
    if opts.heat_terms {
        c.heat_ev = heat::heat_energy_g::<f64>(&numbers, &pos, &nb);
    }
    if opts.mm_correction {
        c.mm_ev = amide::amide_energy_g::<f64>(&numbers, &pos, &nb);
    }
    c
}

/// Total correction energy (eV) for the variant, with the default (MOPAC) gate.
pub fn correction_energy(mol: &Molecule, variant: Variant) -> f64 {
    correction_energies(mol, variant).total()
}

/// Total correction energy (eV) for explicit [`CorrectionOptions`].
pub fn correction_energy_opts(mol: &Molecule, opts: CorrectionOptions) -> f64 {
    correction_energies(mol, opts).total()
}

/// Distance (Å) below the H4 covalent gate within which a derivative is
/// considered unreliable under [`h4::H4Smoothing::Mopac`].
const H4_GATE_ALERT: f64 = 0.05;

/// A human-readable warning when the geometry sits on the H4 gate discontinuity
/// and the hard MOPAC gate is in force, otherwise `None`.
///
/// At such a geometry the correction energy jumps by O(1 kcal/mol) across an
/// infinitesimal displacement, so the gradient contains a delta function and the
/// Hessian does not exist. Forward-mode AD returns a finite number regardless —
/// this is what makes the failure silent, and why it is worth reporting rather
/// than leaving to the caller to notice.
pub fn h4_discontinuity_warning(mol: &Molecule, opts: CorrectionOptions) -> Option<String> {
    if !matches!(opts.variant, Variant::Pm6D3H4 | Variant::Pm6D3H4X) {
        return None;
    }
    if opts.h4_smoothing != h4::H4Smoothing::Mopac {
        return None;
    }
    let (numbers, pos) = geometry_f64(mol);
    // `h4_gate_margin` returns +inf when no triple is in range; the explicit
    // finiteness test also rejects a NaN geometry rather than warning about it.
    let margin = h4::h4_gate_margin(&numbers, &pos);
    if !margin.is_finite() || margin.abs() >= H4_GATE_ALERT {
        return None;
    }
    Some(format!(
        "H4 covalent gate: a donor-H bond is {margin:.4} A from the {rah:.2} A cutoff, where the \
         PM6-D3H4 energy jumps discontinuously (MOPAC does the same). The gradient and Hessian \
         are undefined here, so the values reported at this geometry are not trustworthy. Use \
         H4Smoothing::C2 for a differentiable surface.",
        rah = h4::RAH
    ))
}
