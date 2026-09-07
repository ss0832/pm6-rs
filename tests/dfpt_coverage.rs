// SPDX-License-Identifier: GPL-3.0-or-later
//! DFPT over the regimes the original six identities never entered.
//!
//! Those six all ran on 1-D H/F or H₂ chains with a `[2,1,1]` mesh at `q ∈ {0, ½}`. That left
//! whole branches unexecuted: the `spd` one-centre path in the response kernel, the 3-D
//! long-range term end to end, meshes finer than two points, and smeared occupations. Two
//! defects hid in exactly that gap — the off-mesh divergence (`tests/dfpt_commensurability.rs`)
//! and the chemical potential being refitted rather than taken from the SCF.
//!
//! The assertions here are mostly *identities* rather than reference numbers, because an
//! identity does not need an oracle: a Hermitian matrix must be Hermitian, `D(−q)` must be
//! `D(q)*`, and the acoustic branches must vanish at Γ whatever the elements are.

use pm6_rs::params::Pm6Parameters;
use pm6_rs::pbc::dfpt::{dynamical_matrix_dfpt, DfptOptions};
use pm6_rs::pbc::kpoints::KMesh;
use pm6_rs::pbc::kscf::{KpointOptions, Smearing};
use pm6_rs::pbc::Cell;
use pm6_rs::system::Molecule;

const ANG: f64 = 1.0 / pm6_rs::constants::PM6_A0;

/// A zinc-oxide-like 1-D cell: Zn carries d orbitals, O does not, so `spd`–`spd`, `spd`–`sp`
/// and `sp`–`sp` pairs all appear. Same fixture shape as `tests/periodic_d_orbitals.rs`.
fn zinc_oxide() -> (Molecule, Cell) {
    let mol = Molecule::from_xyz_str(
        "4\nzno\n\
         Zn 0.0000 0.0000 0.0000\n\
         O  1.9800 0.0000 0.0000\n\
         Zn 0.0000 3.2500 0.0000\n\
         O  1.9800 3.2500 0.0000\n",
        0.0,
    )
    .unwrap();
    // 34 Bohr, past the 30 Bohr integral cutoff — the same box `periodic_d_orbitals.rs` uses, and
    // the reason that fixture's SCF is well behaved. A tighter cell puts images inside the cutoff
    // and the ground-state SCF diverges before DFPT is ever reached.
    let cell = Cell::orthorhombic(34.0, 34.0, 34.0);
    (mol, cell)
}

/// Two tilted H₂ per cell, 3-D periodic. Non-polar, so the long-range term is present but small.
fn h2_3d() -> (Molecule, Cell) {
    let mol = Molecule::from_xyz_str(
        "4\nh2 3d\nH 0.0 0.0 0.0\nH 0.74 0.1 0.0\nH 2.6 2.7 2.8\nH 3.30 2.6 2.8\n",
        0.0,
    )
    .unwrap();
    let cell = Cell::orthorhombic(5.6 * ANG, 5.7 * ANG, 5.8 * ANG);
    (mol, cell)
}

/// Options with the under-sampling guard **overridden**, which is what this file wants.
///
/// 0.2.6 made an explicit k-mesh that does not clear the integral cutoff an error rather than a
/// quiet 28 eV difference. That is right for a user asking for an energy and wrong for the
/// tests here, every one of which is about a *property of the method* — Hermiticity, conjugate
/// symmetry, the smeared limit joining the unsmeared one — measured on the smallest and
/// cheapest mesh that exercises it. The mesh being coarse is the point; the number it produces
/// is never compared to a converged one.
///
/// This is the same override, for the same reason, that `tests/crystal_derivatives.rs` takes.
/// `a_gamma_only_mesh_on_a_small_cell_is_refused` deliberately does **not** use this helper —
/// it is the test of the guard itself.
fn opts(cell: &Cell, grid: [usize; 3]) -> KpointOptions {
    let mut o = KpointOptions::new(KMesh::monkhorst_pack(cell, grid, true));
    o.allow_undersampled_cell = true;
    o
}

/// Options with the guard left armed, for the one test that is about the guard.
fn guarded_opts(cell: &Cell, grid: [usize; 3]) -> KpointOptions {
    KpointOptions::new(KMesh::monkhorst_pack(cell, grid, true))
}

/// Largest deviation from Hermiticity, and from `D(−q) = D(q)*`.
fn hermiticity(m: &pm6_rs::pbc::dfpt::CxMat) -> f64 {
    m.hermiticity_error()
}

/// Acoustic sum rule: `max_{a,α,β} |Σ_b D[aα, bβ]|`.
///
/// Translating every atom by the same vector cannot change the energy, so each row of the `q = 0`
/// force-constant matrix must sum to zero. This is the assertion to make rather than "the three
/// lowest frequencies vanish": at an unrelaxed geometry the spectrum contains genuine imaginary
/// modes, and the three *smallest* eigenvalues are those, not the acoustic ones. The sum rule is
/// exact, holds at any geometry, and does not need the modes to be identified at all.
fn acoustic_sum_rule(d: &pm6_rs::pbc::dfpt::CxMat, natoms: usize) -> f64 {
    let mut worst = 0.0f64;
    for a in 0..natoms {
        for al in 0..3 {
            for be in 0..3 {
                let (re, im) = (0..natoms).fold((0.0, 0.0), |(r, i), b| {
                    let (x, y) = d.get(3 * a + al, 3 * b + be);
                    (r + x, i + y)
                });
                worst = worst.max(re.abs()).max(im.abs());
            }
        }
    }
    worst
}

/// A Γ-only k-mesh on an undersampled cell is refused, not answered.
///
/// This is a safety net that a *performance* change removed. The k-point SCF used plain damped
/// mixing, and on a cell this small it simply never converged — so the caller got an error. Giving
/// it a Pulay mixer made the iteration settle, on a fixed point that is wrong by thousands of eV:
/// a `[1,1,1]` mesh is Γ-only sampling, `P^T = P^Γ` for every translation, and an atom exchanges
/// with its own image through the full on-site density.
///
/// Measured on this cell: `[1,1,1]` reaches −3777.7 eV where a converged mesh gives −485.2 eV.
/// Accelerating an SCF is allowed to change how fast it converges; it is not allowed to turn a
/// loud failure into a quiet wrong answer, so the criterion is now checked rather than left to
/// emerge from a convergence failure.
#[test]
fn a_gamma_only_mesh_on_a_small_cell_is_refused() {
    let params = Pm6Parameters::standard().unwrap();
    let mol = Molecule::from_xyz_str("2\nfh\nF 0.0 0.0 0.0\nH 0.95 0.0 0.0\n", 0.0).unwrap();
    let cell = Cell::orthorhombic(3.0 * ANG, 3.0 * ANG, 3.0 * ANG);

    let mut o = guarded_opts(&cell, [1, 1, 1]);
    o.smearing = Smearing::FermiDirac { width_ev: 0.2 };
    let err = pm6_rs::pbc::kscf::run_pm6_kpoints(&mol, &params, &cell, &o).unwrap_err();
    let message = err.to_string();
    // The wording moved in 0.2.6, when the Γ-only special case was generalised to any mesh
    // whose Born–von Kármán supercell fails to clear the integral cutoff. What is asserted is
    // the *content* that makes the message actionable — which mesh was refused, what it is
    // equivalent to, and what to do instead — rather than a phrase that only the old special
    // case would produce.
    for needed in ["undersamples", "Born-von Karman", "integral cutoff", "kpts"] {
        assert!(
            message.contains(needed),
            "the undersampling refusal does not mention {needed:?}: {message}"
        );
    }

    // The override still returns the (wrong) number, for anyone who wants it deliberately.
    o.allow_undersampled_cell = true;
    let forced = pm6_rs::pbc::kscf::run_pm6_kpoints(&mol, &params, &cell, &o).unwrap();

    // And a mesh that clears the cutoff gives something entirely different — which is the point.
    let mut dense = opts(&cell, [8, 8, 8]);
    dense.smearing = Smearing::FermiDirac { width_ev: 0.2 };
    let converged = pm6_rs::pbc::kscf::run_pm6_kpoints(&mol, &params, &cell, &dense).unwrap();
    let gap = (forced.total_ev - converged.total_ev).abs();
    eprintln!(
        "Gamma-only {:.3} eV vs 8x8x8 {:.3} eV, difference {gap:.1} eV",
        forced.total_ev, converged.total_ev
    );
    assert!(
        gap > 100.0,
        "if Gamma-only were within {gap:.3} eV of converged here, the refusal would be \
         unjustified and this test would be the thing to change"
    );
}

/// The `spd` branch of the response kernel runs, and gives a Hermitian `D(q)`.
///
/// `fock_response_q`'s one-centre block has a `spd` arm that no previous DFPT test executed —
/// every fixture was H, F or both.
#[test]
fn a_d_block_cell_runs_through_the_response() {
    let (mol, cell) = zinc_oxide();
    let params = Pm6Parameters::standard().unwrap();
    let mut o = opts(&cell, [1, 1, 2]);
    // A transition-metal cell has a small gap; smearing keeps the occupations differentiable.
    o.smearing = Smearing::FermiDirac { width_ev: 0.05 };
    let dfpt = DfptOptions::default();

    for q in [[0.0, 0.0, 0.0], [0.0, 0.0, 0.5]] {
        let d = dynamical_matrix_dfpt(&mol, &params, &cell, &o, q, &dfpt).unwrap();
        assert!(d.converged, "q = {q:?} did not converge");
        assert!(
            hermiticity(&d.force_constants) < 1.0e-8,
            "q = {q:?}: D(q) is not Hermitian, error {}",
            hermiticity(&d.force_constants)
        );
        let f = d.frequencies_cm().unwrap();
        assert!(
            f.iter().all(|v| v.is_finite()),
            "q = {q:?}: non-finite frequencies"
        );
    }
}

/// A 3-D cell, end to end — the branch that carries the long-range monopole term.
///
/// Test 5 of the original set probed `phased_kernel_hessian` directly and never went through
/// `dynamical_matrix_dfpt`, so the 3-D arm of `at_q` was unexecuted. The existing zone-centre
/// reduction test runs a **1-D** chain on a `[1,1,1]` mesh, so neither did it.
#[test]
fn a_three_dimensional_cell_runs_end_to_end() {
    let (mol, cell) = h2_3d();
    let params = Pm6Parameters::standard().unwrap();
    let dfpt = DfptOptions::default();

    // No `[1,1,1]`: on a 5.6 Å cell that is Γ-only sampling of a cell far inside the 30 Bohr
    // integral cutoff, which `run_pm6_kpoints` refuses outright — the density matrix cannot decay
    // there, so the number it would produce is not a coarse answer but a wrong one.
    for grid in [[2, 2, 2], [3, 3, 3]] {
        let o = opts(&cell, grid);
        let d = dynamical_matrix_dfpt(&mol, &params, &cell, &o, [0.0, 0.0, 0.0], &dfpt).unwrap();
        assert!(d.converged, "grid {grid:?} did not converge");
        assert!(hermiticity(&d.force_constants) < 1.0e-8);
        assert!(
            acoustic_sum_rule(&d.force_constants, mol.len()) < 1.0e-9,
            "grid {grid:?}: translational invariance is broken by {}",
            acoustic_sum_rule(&d.force_constants, mol.len())
        );

        // And against the independent route: the direct analytic Hessian at Γ. One solves a
        // coupled-perturbed problem in the occupied–virtual block, the other a `k` to `k + q`
        // linear response at `q = 0`; they share only the pair integrals.
        let reference = pm6_rs::pbc::hessian::kpoint_hessian(&mol, &params, &cell, &o)
            .unwrap()
            .hessian;
        let n = d.force_constants.n;
        let mut worst = 0.0f64;
        let mut scale = 0.0f64;
        for i in 0..n {
            for j in 0..n {
                let (re, im) = d.force_constants.get(i, j);
                worst = worst.max((re - reference[(i, j)]).abs()).max(im.abs());
                scale = scale.max(reference[(i, j)].abs());
            }
        }
        assert!(
            worst / scale < 1.0e-6,
            "grid {grid:?}: DFPT and the analytic Hessian differ by {worst:.3e} eV/Bohr^2 \
             ({:.2e} relative)",
            worst / scale
        );
    }
}

/// `D(−q) = D(q)*`, through the **full** solver rather than the skeleton alone.
///
/// The existing conjugate-symmetry test called `skeleton_q` directly, so it never exercised the
/// self-consistent response, the band pairing or the long-range term.
#[test]
fn the_full_dynamical_matrix_is_conjugate_symmetric() {
    let (mol, cell) = h2_3d();
    let params = Pm6Parameters::standard().unwrap();
    let o = opts(&cell, [4, 1, 1]);
    let dfpt = DfptOptions::default();

    for q in [[0.25, 0.0, 0.0], [0.5, 0.0, 0.0]] {
        let neg = [-q[0], -q[1], -q[2]];
        let a = dynamical_matrix_dfpt(&mol, &params, &cell, &o, q, &dfpt).unwrap();
        let b = dynamical_matrix_dfpt(&mol, &params, &cell, &o, neg, &dfpt).unwrap();
        let n = a.force_constants.n;
        let mut worst = 0.0f64;
        for i in 0..n {
            for j in 0..n {
                let (ar, ai) = a.force_constants.get(i, j);
                let (br, bi) = b.force_constants.get(i, j);
                worst = worst.max((ar - br).abs()).max((ai + bi).abs());
            }
        }
        assert!(worst < 1.0e-8, "q = {q:?}: D(-q) != D(q)*, worst {worst}");
    }
}

/// A finer mesh gives the same physics, and every `q` it admits converges.
///
/// Nothing previously ran DFPT with more than two k-points, so the mesh loop, the band pairing
/// and the Fermi filling were all exercised only in the degenerate `N_k = 2` case.
#[test]
fn a_finer_mesh_agrees_with_a_coarser_one() {
    let (mol, cell) = h2_3d();
    let params = Pm6Parameters::standard().unwrap();
    let dfpt = DfptOptions::default();

    let coarse = dynamical_matrix_dfpt(
        &mol,
        &params,
        &cell,
        &opts(&cell, [2, 1, 1]),
        [0.5, 0.0, 0.0],
        &dfpt,
    )
    .unwrap();
    let fine = dynamical_matrix_dfpt(
        &mol,
        &params,
        &cell,
        &opts(&cell, [6, 1, 1]),
        [0.5, 0.0, 0.0],
        &dfpt,
    )
    .unwrap();
    assert!(coarse.converged && fine.converged);

    // A well-separated molecular crystal is nearly dispersionless, so the two meshes must agree
    // closely; this is a convergence statement, not an identity, hence the looser bound.
    let a = coarse.frequencies_cm().unwrap();
    let b = fine.frequencies_cm().unwrap();
    let worst = a
        .iter()
        .zip(&b)
        .map(|(x, y)| (x - y).abs())
        .fold(0.0_f64, f64::max);
    assert!(
        worst < 25.0,
        "coarse and fine meshes differ by {worst} cm^-1"
    );
}

/// Smearing changes the answer smoothly and reaches the unsmeared one as `σ → 0`.
///
/// The occupation machinery — the SCF's own `µ`, and the `∂f/∂ε` limit of the difference
/// quotient — is only exercised when the occupations are fractional. It previously never was.
#[test]
fn the_smeared_response_joins_the_unsmeared_one() {
    let (mol, cell) = h2_3d();
    let params = Pm6Parameters::standard().unwrap();
    let dfpt = DfptOptions::default();

    let at = |smearing: Smearing| {
        let mut o = opts(&cell, [2, 1, 1]);
        o.smearing = smearing;
        dynamical_matrix_dfpt(&mol, &params, &cell, &o, [0.5, 0.0, 0.0], &dfpt)
            .unwrap()
            .frequencies_cm()
            .unwrap()
    };

    let sharp = at(Smearing::None);
    let mut previous = f64::INFINITY;
    for width in [0.2, 0.05, 0.01] {
        let smeared = at(Smearing::FermiDirac { width_ev: width });
        let worst = sharp
            .iter()
            .zip(&smeared)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f64, f64::max);
        assert!(
            worst <= previous + 1.0e-6,
            "narrowing the smearing to {width} eV moved the spectrum further from the \
             unsmeared one ({worst} vs {previous} cm^-1), which is the wrong direction"
        );
        previous = worst;
    }
    // A wide-gap system should be essentially unaffected by a narrow smearing.
    assert!(
        previous < 1.0,
        "at 0.01 eV the smeared spectrum still differs by {previous} cm^-1"
    );
}
