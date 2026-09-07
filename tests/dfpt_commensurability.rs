// SPDX-License-Identifier: GPL-3.0-or-later
//! `q` must lie on the k-mesh, and a `q` that does not is refused rather than iterated.
//!
//! # What this is guarding
//!
//! The self-consistent response carries wavevector `q` and is represented by a Bloch sum over the
//! **k-mesh**: the kernel reads `Δp(T) = Σ_k w_k e^{−ik·T} ΔP(k)` and re-applies `e^{iq·T}`. That
//! round trip closes only when `k → k + q` maps the mesh onto itself.
//!
//! When it does not, the fixed-point map is not the physical one and the iteration **diverges**.
//! Measured on the fixture below with a `[2,1,1]` mesh at `q = 1/4`:
//!
//! | mixing | outcome |
//! |---|---|
//! | 0.5 | `2.8e40 cm⁻¹` after 400 iterations |
//! | 0.2 | `1.1e14` |
//! | 0.05 | `6.4e5` |
//! | 0.01 | `4.9e3`, still not converged |
//!
//! Damping slows the blow-up and never stops it, which is what distinguishes a wrong fixed point
//! from a merely stiff one. On a `[4,1,1]` mesh the same `q` converges in 48 iterations.
//!
//! # Why it survived to 0.2.1
//!
//! The module documented the requirement — "the response needs `k` and `k+q` from the same
//! unfolded set" — and never enforced it, and every existing test used `q ∈ {0, ½}` on a
//! `[2,1,1]` mesh, which are exactly the two commensurate values. The failure was reported as
//! `converged: false` while the frequencies were returned anyway, so nothing downstream noticed.

use pm6_rs::params::Pm6Parameters;
use pm6_rs::pbc::dfpt::{dynamical_matrix_dfpt, DfptOptions};
use pm6_rs::pbc::kscf::KpointOptions;
use pm6_rs::pbc::{Cell, KMesh};
use pm6_rs::system::Molecule;

/// Two inequivalent, tilted H₂ in a 1-D cell. Non-polar, so the low-dimensional long-range
/// refusal does not apply and the response itself is what is being tested.
fn chain() -> (Molecule, Cell) {
    let ang = 1.0 / pm6_rs::constants::PM6_A0;
    let mol = Molecule::from_xyz_str(
        "4\nh2 chain\nH 0.0 0.0 0.0\nH 0.74 0.1 0.0\nH 3.0 0.0 0.2\nH 3.70 -0.1 0.0\n",
        0.0,
    )
    .unwrap();
    let cell = Cell::new(
        pm6_rs::math::Vec3::new(6.0 * ang, 0.0, 0.0),
        pm6_rs::math::Vec3::new(0.0, 12.0 * ang, 0.0),
        pm6_rs::math::Vec3::new(0.0, 0.0, 12.0 * ang),
    )
    .with_pbc([true, false, false]);
    (mol, cell)
}

fn options(cell: &Cell, grid: [usize; 3]) -> KpointOptions {
    KpointOptions::new(KMesh::monkhorst_pack(cell, grid, true))
}

/// A `q` between mesh points is refused, and the message says how to fix it.
///
/// Every `q` here lies **along the periodic axis**, so being off the mesh is its only defect.
/// Two of these used to carry components on the chain's non-periodic axes as well; that is a
/// separate and more fundamental error, it is now diagnosed separately (see
/// `an_integer_q_on_a_non_periodic_axis_is_refused_rather_than_treated_as_gamma`), and a
/// fixture with two defects cannot say which one the message was for.
///
/// The mesh is `[4, 1, 1]` for the same reason. On the `[2, 1, 1]` this used to use, 0.2.6's
/// under-sampling guard refuses the cell *before* `q` is ever examined — and its message also
/// mentions "k-mesh" and "kpts", so the assertions below passed while testing the wrong
/// refusal entirely. Every `q` here is off a 4-point mesh.
#[test]
fn a_q_off_the_mesh_is_refused() {
    let (mol, cell) = chain();
    let params = Pm6Parameters::standard().unwrap();
    let opts = options(&cell, [4, 1, 1]);
    for q in [
        [0.125, 0.0, 0.0],
        [0.137, 0.0, 0.0],
        [0.3, 0.0, 0.0],
        [0.31, 0.0, 0.0],
    ] {
        let err = dynamical_matrix_dfpt(&mol, &params, &cell, &opts, q, &DfptOptions::default())
            .unwrap_err()
            .to_string();
        assert!(
            err.contains("k-mesh"),
            "q = {q:?} should be refused as off-mesh, got: {err}"
        );
        // The message must be actionable, not merely a refusal.
        assert!(
            err.contains("kpts") || err.contains("supercell"),
            "the error should say what to do instead: {err}"
        );
    }
}

/// The same `q` on a mesh that contains it converges, and to the same physics.
///
/// Without this the guard above could be satisfied by refusing everything.
#[test]
fn the_same_q_converges_on_a_mesh_that_contains_it() {
    let (mol, cell) = chain();
    let params = Pm6Parameters::standard().unwrap();
    let dfpt = DfptOptions::default();

    let quarter = dynamical_matrix_dfpt(
        &mol,
        &params,
        &cell,
        &options(&cell, [4, 1, 1]),
        [0.25, 0.0, 0.0],
        &dfpt,
    )
    .unwrap();
    assert!(quarter.converged);
    let f = quarter.frequencies_cm().unwrap();
    let biggest = f.iter().fold(0.0_f64, |m, v| m.max(v.abs()));
    assert!(
        (3000.0..1.0e4).contains(&biggest),
        "physically implausible spectrum: max |freq| = {biggest} cm^-1"
    );

    // And the eighth point needs a finer mesh again — the rule is `q * N` integral, not a
    // property of the q alone.
    assert!(dynamical_matrix_dfpt(
        &mol,
        &params,
        &cell,
        &options(&cell, [4, 1, 1]),
        [0.125, 0.0, 0.0],
        &dfpt
    )
    .is_err());
    assert!(dynamical_matrix_dfpt(
        &mol,
        &params,
        &cell,
        &options(&cell, [8, 1, 1]),
        [0.125, 0.0, 0.0],
        &dfpt
    )
    .is_ok());
}

/// A non-periodic axis admits only `q = 0` along it.
///
/// It carries a single k-point, so there is no mesh vector to be commensurate with.
#[test]
fn a_non_periodic_axis_admits_only_zero() {
    let (mol, cell) = chain();
    let params = Pm6Parameters::standard().unwrap();
    let opts = options(&cell, [4, 1, 1]);
    let err = dynamical_matrix_dfpt(
        &mol,
        &params,
        &cell,
        &opts,
        [0.25, 0.3, 0.0],
        &DfptOptions::default(),
    )
    .unwrap_err()
    .to_string();
    assert!(
        err.contains("non-periodic axis"),
        "the message should name what is actually wrong, got: {err}"
    );
}

/// An **integer** component on a non-periodic axis is refused too.
///
/// This is the case the commensurability guard let through: `q·n` is trivially integral when
/// `n = 1`, so `q = [0, 0, 1]` on a chain passed the mesh test, and every lattice translation
/// has a zero component along a non-periodic axis, so the phase `e^{iq·T}` never saw it. The
/// request was silently answered as if it were Γ — a different question from the one asked.
#[test]
fn an_integer_q_on_a_non_periodic_axis_is_refused_rather_than_treated_as_gamma() {
    let (mol, cell) = chain();
    let params = Pm6Parameters::standard().unwrap();
    let opts = options(&cell, [4, 1, 1]);
    let err = dynamical_matrix_dfpt(
        &mol,
        &params,
        &cell,
        &opts,
        [0.0, 0.0, 1.0],
        &DfptOptions::default(),
    )
    .unwrap_err()
    .to_string();
    assert!(
        err.contains("non-periodic axis"),
        "an integer component is still a component, got: {err}"
    );
}

/// `LongRange::Off` measures the long-range term rather than arguing about it.
///
/// The option exists so the difference between including and excluding the monopole lattice
/// sum is an experiment a caller can run. This asserts both halves: that the switch reaches
/// the result at all, and that what it switches off is not nothing.
#[test]
fn the_long_range_term_can_be_switched_off_and_its_size_measured() {
    use pm6_rs::pbc::dfpt::LongRange;
    let (mol, cell) = chain();
    let params = Pm6Parameters::standard().unwrap();
    let opts = options(&cell, [4, 1, 1]);
    let q = [0.25, 0.0, 0.0];

    let with = dynamical_matrix_dfpt(&mol, &params, &cell, &opts, q, &DfptOptions::default())
        .unwrap()
        .force_constants;
    let without = dynamical_matrix_dfpt(
        &mol,
        &params,
        &cell,
        &opts,
        q,
        &DfptOptions {
            long_range: LongRange::Off,
            ..Default::default()
        },
    )
    .unwrap()
    .force_constants;

    let mut worst = 0.0_f64;
    for i in 0..with.n {
        for j in 0..with.n {
            let (ar, ai) = with.get(i, j);
            let (br, bi) = without.get(i, j);
            worst = worst.max((ar - br).hypot(ai - bi));
        }
    }
    eprintln!("the long-range term contributes {worst:.3e} eV/Bohr^2 at q = 1/4");
    assert!(
        worst > 1.0e-9,
        "switching the long-range term off changed nothing, so the option is not wired through"
    );
}

/// Non-convergence is an error, not a flag beside a returned spectrum.
///
/// Starved of iterations, the solver must refuse rather than hand back what it had. That was the
/// second half of the original defect: the divergence *was* detected and reported as
/// `converged: false`, and the frequencies came back regardless.
///
/// On `[4, 1, 1]` rather than the `[2, 1, 1]` it used to use: 0.2.6's under-sampling guard
/// refuses that mesh outright, so the solver was never reached and the test was asserting that
/// *some* error came back rather than this one. `q = ½` is on a 4-point mesh either way.
#[test]
fn an_unconverged_response_is_an_error() {
    let (mol, cell) = chain();
    let params = Pm6Parameters::standard().unwrap();
    let starved = DfptOptions {
        max_iterations: 2,
        ..DfptOptions::default()
    };
    let err = dynamical_matrix_dfpt(
        &mol,
        &params,
        &cell,
        &options(&cell, [4, 1, 1]),
        [0.5, 0.0, 0.0],
        &starved,
    )
    .unwrap_err();
    assert!(
        matches!(err, pm6_rs::error::Pm6Error::CphfNotConverged { .. }),
        "expected a non-convergence error, got: {err}"
    );
}
