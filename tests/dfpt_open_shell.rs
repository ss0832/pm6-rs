// SPDX-License-Identifier: GPL-3.0-or-later
//! Open-shell (UHF) DFPT, against a supercell that knows nothing about perturbation theory.
//!
//! The response solver refused `scf.unrestricted` outright until now. Generalizing it is three
//! separate changes, and each of them is a place a plausible wrong answer could come from:
//!
//! * **Coulomb sees `Δp^α + Δp^β`, exchange only its own spin**, and exchange loses the
//!   closed-shell ½. Get the weight wrong and the response is off by a factor that a Hermiticity
//!   or sum-rule check will not notice.
//! * **The two channels are coupled**, so they must be iterated together. Converging α against a
//!   frozen β and then β against the new α converges perfectly well, to the wrong fixed point.
//! * **Each channel fills from its own `µ`.** Under a fixed `M_s` the spins have different
//!   electron counts and so different chemical potentials.
//!
//! None of those is visible in a closed-shell test, and none of them is visible in an internal
//! identity either — a wrong-by-a-factor response still gives a Hermitian `D(q)` obeying the
//! acoustic sum rule. So the check here is an external one: the same frequencies, computed by
//! finite differences of the analytic forces in a doubled cell.

use pm6_rs::params::Pm6Parameters;
use pm6_rs::pbc::dfpt::{dynamical_matrix_dfpt, DfptOptions};
use pm6_rs::pbc::kpoints::KMesh;
use pm6_rs::pbc::kscf::KpointOptions;
use pm6_rs::pbc::phonon::{atomic_mass, eigenvalue_to_cm, PhononSampling};
use pm6_rs::pbc::Cell;
use pm6_rs::scf::Reference;
use pm6_rs::system::Molecule;

/// A 1-D chain with an odd electron count: H₂ plus a well-separated H radical per cell.
///
/// Three electrons, so `M_s = ½` and the two spin channels genuinely differ — which is the whole
/// point. An even-electron cell forced into UHF would collapse back onto the RHF solution and
/// test nothing.
fn radical_chain() -> (Molecule, Cell) {
    let ang = 1.0 / pm6_rs::constants::PM6_A0;
    let mol = Molecule::from_xyz_str(
        "3\nradical chain\n\
         H 0.00 0.00 0.00\n\
         H 0.74 0.00 0.00\n\
         H 0.35 2.60 0.40\n",
        0.0,
    )
    .unwrap();
    let cell = Cell::orthorhombic(20.0 * ang, 400.0, 400.0).with_pbc([true, false, false]);
    (mol, cell)
}

fn unrestricted(mesh: KMesh) -> KpointOptions {
    let mut o = KpointOptions::new(mesh);
    o.scf.multiplicity = 2;
    o.scf.reference = Reference::Uhf;
    o
}

/// The `q = 0` and `q = ½` open-shell spectra are the doubled cell's Γ spectrum.
///
/// A `2×1×1` supercell at Γ carries exactly the primitive cell's `q ∈ {0, ½}` modes, so the union
/// of the two DFPT frequency sets must be the supercell's set. Frequencies rather than matrices,
/// because the two routes order their degrees of freedom differently and only the spectrum is
/// basis independent.
///
/// The supercell side is finite differences of the **analytic periodic forces**, which have no
/// closed-shell restriction and share no code with the response solver beyond the SCF itself.
#[test]
fn the_open_shell_response_reproduces_an_open_shell_supercell() {
    let params = Pm6Parameters::standard().unwrap();
    let (mol, cell) = radical_chain();

    let mesh = unrestricted(KMesh::monkhorst_pack(&cell, [2, 1, 1], true));
    let mut from_dfpt: Vec<f64> = Vec::new();
    for q in [[0.0, 0.0, 0.0], [0.5, 0.0, 0.0]] {
        let out =
            dynamical_matrix_dfpt(&mol, &params, &cell, &mesh, q, &DfptOptions::default()).unwrap();
        assert!(out.converged, "q = {q:?}: the response did not converge");
        from_dfpt.extend(out.frequencies_cm().unwrap());
    }

    // The doubled cell, sampled at Γ of its own (halved) zone — the same Brillouin-zone content.
    let (sc_mol, sc_cell, _) = pm6_rs::pbc::phonon::build_supercell(&mol, &cell, [2, 1, 1]);
    let mut sc_opts = unrestricted(KMesh::monkhorst_pack(&sc_cell, [1, 1, 1], true));
    // Two radicals per supercell, so four unpaired-electron bookkeeping changes: `M_s` doubles.
    sc_opts.scf.multiplicity = 3;
    let fc = pm6_rs::pbc::phonon::force_constants_sampled(
        &sc_mol,
        &params,
        &sc_cell,
        &PhononSampling::Kpoints(Box::new(sc_opts)),
        [1, 1, 1],
        0.005,
    )
    .unwrap();
    let (re, _im) = fc.dynamical_matrix([0.0, 0.0, 0.0]);
    let (vals, _) = pm6_rs::linalg::symmetric_eigen(&re).unwrap();
    let mut from_supercell: Vec<f64> = vals.into_iter().map(eigenvalue_to_cm).collect();
    let _ = atomic_mass(1);

    from_dfpt.sort_by(f64::total_cmp);
    from_supercell.sort_by(f64::total_cmp);
    assert_eq!(from_dfpt.len(), from_supercell.len());
    let worst = from_dfpt
        .iter()
        .zip(&from_supercell)
        .fold(0.0_f64, |m, (a, b)| m.max((a - b).abs()));
    eprintln!("UHF: worst |dv| {worst:.4} cm^-1");
    eprintln!("  dfpt      {from_dfpt:?}");
    eprintln!("  supercell {from_supercell:?}");
    // What is left is the supercell's own central-difference truncation at this step — it sits on
    // the 5630 cm⁻¹ stretch, the stiffest mode and so the one most sensitive to it, while every
    // low-frequency mode agrees to four figures.
    //
    // This bound is only meaningful because the periodic **UHF gradient** was fixed first: it
    // contracted the total density in the exchange term where it needed the two spin channels
    // (see `tests/open_shell_gradients.rs`), and differencing that gradient put this comparison at
    // 6.7 cm⁻¹ with the error concentrated in the soft modes. The response was right throughout;
    // the reference was not.
    assert!(
        worst < 0.5,
        "open-shell perturbation theory and the supercell disagree by {worst:.4} cm^-1"
    );
}

/// A closed-shell cell forced through the unrestricted path gives the restricted answer.
///
/// With `M_s = 0` and no spin symmetry breaking, `P^α = P^β = P/2`, and the open-shell weights
/// (`exchange_scale = 1` against `P^σ`) must then collapse onto the closed-shell ones
/// (`½` against the total). That algebraic identity is the cheapest possible check on the
/// factor-of-two conventions, and it does not need an oracle.
#[test]
fn the_unrestricted_path_reduces_to_the_restricted_one() {
    let params = Pm6Parameters::standard().unwrap();
    let ang = 1.0 / pm6_rs::constants::PM6_A0;
    let mol = Molecule::from_xyz_str(
        "4\nchain\n\
         H 0.00 0.00 0.00\n\
         H 0.74 0.00 0.00\n\
         H 0.30 2.90 0.50\n\
         H 0.88 3.25 0.90\n",
        0.0,
    )
    .unwrap();
    let cell = Cell::orthorhombic(20.0 * ang, 400.0, 400.0).with_pbc([true, false, false]);

    let restricted = KpointOptions::new(KMesh::monkhorst_pack(&cell, [2, 1, 1], true));
    let mut forced = restricted.clone();
    forced.scf.reference = Reference::Uhf;

    for q in [[0.0, 0.0, 0.0], [0.5, 0.0, 0.0]] {
        let a = dynamical_matrix_dfpt(
            &mol,
            &params,
            &cell,
            &restricted,
            q,
            &DfptOptions::default(),
        )
        .unwrap();
        let b = dynamical_matrix_dfpt(&mol, &params, &cell, &forced, q, &DfptOptions::default())
            .unwrap();
        assert!(a.converged && b.converged);
        let n = a.force_constants.n;
        let mut worst = 0.0f64;
        let mut scale = 0.0f64;
        for i in 0..n {
            for j in 0..n {
                let (ar, ai) = a.force_constants.get(i, j);
                let (br, bi) = b.force_constants.get(i, j);
                worst = worst.max((ar - br).abs()).max((ai - bi).abs());
                scale = scale.max(ar.abs());
            }
        }
        eprintln!("q = {q:?}: RHF vs forced-UHF worst |dPhi| {worst:.3e} eV/Bohr^2");
        assert!(
            worst / scale < 1.0e-7,
            "q = {q:?}: the unrestricted path does not reduce to the restricted one \
             ({worst:.3e} eV/Bohr^2, {:.2e} relative)",
            worst / scale
        );
    }
}
