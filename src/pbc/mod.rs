// SPDX-License-Identifier: GPL-3.0-or-later

//! Periodic boundary conditions for PM6.
//!
//! # Why the long-range part needs care
//!
//! The NDDO two-electron integrals and the PM6 core–core repulsion are both
//! *screened* Coulomb forms,
//!
//! ```text
//! (ss|ss) = e² / sqrt(R² + (ρ_A + ρ_B)²)
//! ```
//!
//! which look short-ranged but are not: as `R → ∞` they approach `e²/R`. A
//! lattice sum of `1/R` is only conditionally convergent, so truncating it at a
//! real-space cutoff gives an answer that depends on how the truncation was
//! done — badly wrong for polar or charged cells. The fix is to split every
//! two-centre channel as
//!
//! ```text
//! f(R) = [ f(R) − e²/R ]  +  e²/R
//!          \__________/      \___/
//!        decays like 1/R³     Ewald
//!        -> real-space cutoff
//! ```
//!
//! Only the **monopole–monopole** channel needs Ewald treatment: the dipole and
//! quadrupole channels of the Dewar–Sabelli–Klopman multipole model fall off as
//! `1/R³` and `1/R⁵` and converge absolutely, so a real-space cutoff is exact
//! for them to any desired tolerance. The exponential and Gaussian pieces of the
//! core–core term are strictly short-ranged.
//!
//! # Dimensionality
//!
//! [`Cell`] carries a per-axis periodicity mask, so 1D polymers, 2D slabs and 3D
//! crystals are one type rather than three code paths. A molecule is the same
//! type with no periodic axis, which keeps the molecular and periodic
//! Hamiltonians on a single implementation.

pub mod cell;
pub mod dfpt;
pub mod ewald;
pub mod fock;
pub mod gradient;
pub mod hamiltonian;
pub mod hessian;
pub mod kgradient;
pub mod kpoints;
pub mod kscf;
pub mod phonon;
pub mod relax;
pub mod response;
pub mod scf;

pub use cell::Cell;
// The perturbation-theory phonon path. `pub mod dfpt` alone left every caller writing
// `pm6_rs::pbc::dfpt::…` while every neighbouring module was re-exported here.
pub use dfpt::{
    dynamical_matrix_dfpt, force_constants_at_q, frequencies_dfpt, modes_dfpt, DfptContext,
    DfptOptions, DfptResult, LongRange, PhononModes,
};
pub use ewald::{ewald, ChargedCellCorrection, EwaldParams, EwaldResult};
pub use fock::{build_fock_periodic, long_range_potential, net_atomic_charges};
pub use gradient::{periodic_gradient, PeriodicGradient};
pub use hamiltonian::{build_core_periodic, PeriodicCore, PeriodicPairs, DEFAULT_INTEGRAL_CUTOFF};
pub use hessian::{
    dielectric_tensor, kpoint_hessian, periodic_hessian, polarizability_origin_sensitivity,
    KpointHessian, PeriodicHessian, Tensor3,
};
pub use kgradient::{kpoint_gradient, KpointGradient};
pub use kpoints::{KMesh, KPoint};
pub use kscf::{run_pm6_kpoints, KpointOptions, KpointResult, RealSpaceBlocks, Smearing};
pub use phonon::{force_constants, ForceConstants, LoToTerm};
pub use relax::{relax_periodic, PeriodicRelaxResult, RelaxMode, RelaxOptions};
pub use response::{born_charge_sum_rule, born_charges, polarizability, polarizability_asymmetry};
pub use scf::{run_pm6_periodic, PeriodicOptions, PeriodicResult};
