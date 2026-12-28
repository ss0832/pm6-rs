// SPDX-License-Identifier: GPL-3.0-or-later
//! SCF stability analysis: does it agree with what is already known to be true?
//!
//! The analysis returns one number — the lowest eigenvalue of the orbital Hessian — and that
//! number is only worth having if it can be checked. Three ways here:
//!
//! * against a **dense diagonalisation** of the same operator, built column by column from the
//!   same `A[U]`. That checks the Davidson, not the physics.
//! * against **cases whose answer is known**: a closed-shell molecule at equilibrium is a
//!   minimum, and a stretched bond's RHF solution is not.
//! * against the **energy**, which is the only test that matters: when the analysis says
//!   "saddle" and hands back a direction, rotating along it and re-converging must find a
//!   *lower* solution. A stability analysis that cannot do that is decoration.

use pm6_rs::params::Pm6Parameters;
use pm6_rs::scf::{run_pm6, Pm6Options};
use pm6_rs::stability::{
    analyse, analyse_triplet, run_pm6_stable, FollowOptions, StabilityOptions,
};
use pm6_rs::system::Molecule;

fn solve(
    xyz: &str,
    charge: f64,
    mult: usize,
) -> (Molecule, Pm6Parameters, Pm6Options, pm6_rs::scf::Pm6Result) {
    let mol = Molecule::from_xyz_str(xyz, charge)
        .unwrap()
        .with_multiplicity(mult);
    let params = Pm6Parameters::standard().unwrap();
    let options = Pm6Options {
        charge,
        multiplicity: mult,
        // A stability analysis of a loosely converged solution measures the convergence.
        e_tol: 1.0e-12,
        p_tol: 1.0e-11,
        max_scf: 400,
        // The plain iteration: what the SCF's own search returns has no saddle left to find.
        check_stability: false,
        ..Pm6Options::default()
    };
    let scf = run_pm6(&mol, &params, &options).unwrap();
    assert!(scf.converged, "the reference SCF did not converge");
    (mol, params, options, scf)
}

const WATER: &str = "3\nwater\nO 0.0 0.0 0.0\nH 0.9584 0.0 0.0\nH -0.24 0.9278 0.0\n";
const ETHENE: &str = "6\nethene\nC 0.0 0.0 0.668\nC 0.0 0.0 -0.668\n\
                      H 0.923 0.0 1.232\nH -0.923 0.0 1.232\n\
                      H 0.923 0.0 -1.232\nH -0.923 0.0 -1.232\n";

/// Ordinary closed-shell molecules at ordinary geometries are minima.
#[test]
fn equilibrium_closed_shells_are_stable() {
    for (name, xyz) in [("water", WATER), ("ethene", ETHENE)] {
        let (mol, params, options, scf) = solve(xyz, 0.0, 1);
        let s = analyse(&mol, &params, &options, &scf, &StabilityOptions::default()).unwrap();
        eprintln!(
            "{name:8} lowest eigenvalue {:+.6} eV  stable {}  ({} iterations, converged {})",
            s.lowest_ev, s.stable, s.iterations, s.converged
        );
        assert!(s.converged, "{name}: the Davidson did not converge");
        assert!(
            s.stable,
            "{name} is a minimum by every other measure, but the analysis calls it a saddle \
             ({:+.6} eV)",
            s.lowest_ev
        );
        assert!(
            s.direction.is_none(),
            "{name}: a stable solution must not hand back a downhill direction"
        );
    }
}

/// The default Davidson tolerance actually converges the eigenvalue.
///
/// Not a check of the operator — that is the crate's own unit test, where the dense form of
/// `A[U]` is reachable. This asks the narrower question a default has to answer: does tightening
/// the solver move the number it reports?
#[test]
fn the_default_tolerance_converges_the_eigenvalue() {
    let (mol, params, options, scf) = solve(WATER, 0.0, 1);
    let s = analyse(&mol, &params, &options, &scf, &StabilityOptions::default()).unwrap();

    let tight = StabilityOptions {
        tolerance: 1.0e-10,
        max_iterations: 200,
        max_subspace: 40,
        ..StabilityOptions::default()
    };
    let s2 = analyse(&mol, &params, &options, &scf, &tight).unwrap();
    eprintln!(
        "water: default {:+.9} eV in {} iterations, tightened {:+.9} eV in {}",
        s.lowest_ev, s.iterations, s2.lowest_ev, s2.iterations
    );
    assert!(s2.converged);
    assert!(
        (s.lowest_ev - s2.lowest_ev).abs() < 1.0e-6,
        "the eigenvalue moves by {:.3e} eV when the Davidson is tightened, so the default \
         tolerance is not converging it",
        (s.lowest_ev - s2.lowest_ev).abs()
    );
}

/// The eigenvalue is bounded below by the smallest orbital-energy gap.
///
/// `A = gap + G`, and `G` is the two-electron response — for a closed shell at a minimum it is
/// positive semidefinite in this space, so the lowest eigenvalue cannot be far below the
/// smallest gap. A number wildly outside that range would mean the operator, not the solver, is
/// wrong.
#[test]
fn the_eigenvalue_sits_near_the_orbital_gap() {
    let (mol, params, options, scf) = solve(WATER, 0.0, 1);
    let s = analyse(&mol, &params, &options, &scf, &StabilityOptions::default()).unwrap();
    let homo = scf.homo_ev.expect("water has a HOMO");
    let lumo = scf.lumo_ev.expect("water has a LUMO");
    let gap = lumo - homo;
    eprintln!(
        "water: HOMO-LUMO gap {gap:.4} eV, lowest orbital-Hessian eigenvalue {:.4} eV",
        s.lowest_ev
    );
    assert!(gap > 0.0, "water should be gapped");
    assert!(
        s.lowest_ev > -1.0e-3 && s.lowest_ev < 3.0 * gap,
        "the lowest eigenvalue is {:.4} eV against a {gap:.4} eV gap, which is outside any \
         range the operator `gap + G` can produce",
        s.lowest_ev
    );
}

/// An open-shell system reaches the analysis through the unrestricted operator.
///
/// The two spin channels have different shapes and are coupled through the Coulomb kernel, so
/// this is a different code path from the closed-shell one and not merely the same test twice.
#[test]
fn an_open_shell_is_analysed_through_the_unrestricted_operator() {
    let (mol, params, options, scf) = solve(
        "4\nmethyl radical\nC 0.0 0.0 0.0\nH 0.0 1.078 0.0\n\
         H 0.9336 -0.539 0.0\nH -0.9336 -0.539 0.0\n",
        0.0,
        2,
    );
    assert!(
        scf.beta.is_some(),
        "a doublet must take the unrestricted path"
    );
    let s = analyse(&mol, &params, &options, &scf, &StabilityOptions::default()).unwrap();
    eprintln!(
        "methyl radical: lowest eigenvalue {:+.6} eV, stable {} ({} iterations)",
        s.lowest_ev, s.stable, s.iterations
    );
    assert!(s.converged, "the unrestricted Davidson did not converge");
    assert!(
        s.lowest_ev.is_finite(),
        "the unrestricted analysis returned a non-finite eigenvalue"
    );
}

/// Square H₄: the plain SCF finds a saddle, and following the instability finds a real minimum.
///
/// This is the end-to-end test of the whole feature. The plain SCF converges to a solution the
/// analysis calls a saddle (curvature −4.6 eV); `run_pm6_stable` must rotate along the downhill
/// direction, re-converge to something **lower**, and the analysis of that new solution must
/// come back stable. All three parts are asserted, because any one of them passing alone would
/// be consistent with the fix doing nothing useful.
#[test]
fn following_an_instability_reaches_a_lower_stable_solution() {
    const H4: &str = "4\nH4 square\nH 0.0 0.0 0.0\nH 1.0 0.0 0.0\nH 1.0 1.0 0.0\nH 0.0 1.0 0.0\n";
    let (mol, params, options, plain) = solve(H4, 0.0, 1);
    let before = analyse(
        &mol,
        &params,
        &options,
        &plain,
        &StabilityOptions::default(),
    )
    .unwrap();
    assert!(
        !before.stable,
        "this test needs a saddle to start from; the plain SCF gave curvature {:+.4} eV",
        before.lowest_ev
    );

    let out = run_pm6_stable(&mol, &params, &options, &FollowOptions::default()).unwrap();
    eprintln!(
        "H4 square: plain {:.6} eV (curvature {:+.4}) -> stable {:.6} eV (curvature {:+.4}), \
         {} follow(s), lowered {:.6} eV",
        plain.total_ev,
        before.lowest_ev,
        out.scf.total_ev,
        out.stability.lowest_ev,
        out.follows,
        out.lowered_ev
    );

    assert!(out.follows >= 1, "no instability was followed");
    assert!(
        out.scf.total_ev < plain.total_ev - 1.0e-6,
        "following the instability did not lower the energy: {:.9} vs {:.9} eV",
        out.scf.total_ev,
        plain.total_ev
    );
    assert!(
        (out.lowered_ev - (plain.total_ev - out.scf.total_ev)).abs() < 1.0e-9,
        "the reported lowering does not match the energies"
    );
    assert!(
        out.stability.stable,
        "the solution it settled on is still a saddle ({:+.4} eV)",
        out.stability.lowest_ev
    );
}

/// A solution that is already a minimum is returned untouched.
///
/// The follow path must be inert where there is nothing to fix — the same energy, no rotations
/// applied, and no spurious "improvement" from restarting the SCF.
#[test]
fn a_stable_solution_is_left_alone() {
    let (mol, params, options, plain) = solve(WATER, 0.0, 1);
    let out = run_pm6_stable(&mol, &params, &options, &FollowOptions::default()).unwrap();
    assert_eq!(
        out.follows, 0,
        "water is a minimum; nothing should be followed"
    );
    assert!(out.stability.stable);
    assert!(
        (out.scf.total_ev - plain.total_ev).abs() < 1.0e-12,
        "the energy moved on a solution that needed no fixing: {:.12} vs {:.12}",
        out.scf.total_ev,
        plain.total_ev
    );
    assert!(out.lowered_ev.abs() < 1.0e-12);
}

/// A stretched bond is triplet-unstable while remaining a perfectly good singlet minimum.
///
/// This is the distinction the two channels exist to draw, and asserting both halves is the
/// point: stretched H₂'s RHF solution is stable against singlet rotations (there is no lower
/// *closed-shell* solution) and unstable against the triplet ones (there is a lower UHF one).
/// A single number could not say that.
#[test]
fn a_stretched_bond_is_triplet_unstable_but_singlet_stable() {
    const H2: &str = "2\nH2 stretched\nH 0.0 0.0 0.0\nH 0.0 0.0 2.4\n";
    let (mol, params, options, scf) = solve(H2, 0.0, 1);
    let singlet = analyse(&mol, &params, &options, &scf, &StabilityOptions::default()).unwrap();
    let triplet =
        analyse_triplet(&mol, &params, &options, &scf, &StabilityOptions::default()).unwrap();
    eprintln!(
        "H2 at 2.4 A: singlet {:+.4} eV ({}), triplet {:+.4} eV ({})",
        singlet.lowest_ev,
        if singlet.stable { "stable" } else { "SADDLE" },
        triplet.lowest_ev,
        if triplet.stable { "stable" } else { "SADDLE" }
    );
    assert!(
        singlet.stable,
        "no lower closed-shell solution should exist here, but the singlet channel found one \
         ({:+.4} eV)",
        singlet.lowest_ev
    );
    assert!(
        !triplet.stable,
        "a bond stretched to 2.4 A must be unstable towards breaking spin symmetry; the triplet \
         channel says {:+.4} eV",
        triplet.lowest_ev
    );
}

/// The triplet test is refused on a solution that has already broken spin symmetry.
#[test]
fn the_triplet_test_is_refused_for_an_unrestricted_reference() {
    let (mol, params, options, scf) = solve(
        "4\nmethyl radical\nC 0.0 0.0 0.0\nH 0.0 1.078 0.0\n\
         H 0.9336 -0.539 0.0\nH -0.9336 -0.539 0.0\n",
        0.0,
        2,
    );
    let err = analyse_triplet(&mol, &params, &options, &scf, &StabilityOptions::default())
        .expect_err(
            "asking a UHF solution whether it would like to break spin symmetry is not a \
                     question with a number for an answer",
        );
    let msg = err.to_string();
    assert!(
        msg.contains("closed-shell") || msg.contains("unrestricted"),
        "the refusal should say why, got: {msg}"
    );
}

/// Following the external instability switches to UHF, lowers the energy, and says so.
#[test]
fn the_external_follow_switches_to_uhf_and_warns() {
    const H2: &str = "2\nH2 stretched\nH 0.0 0.0 0.0\nH 0.0 0.0 2.4\n";
    let (mol, params, options, plain) = solve(H2, 0.0, 1);

    // Default: the external channel is not even looked at.
    let inert = run_pm6_stable(&mol, &params, &options, &FollowOptions::default()).unwrap();
    assert!(
        inert.triplet.is_none(),
        "the external test ran without being asked"
    );
    assert!(!inert.switched_to_uhf);
    assert!(inert.warnings.is_empty());

    let opts = FollowOptions {
        external: true,
        ..FollowOptions::default()
    };
    let out = run_pm6_stable(&mol, &params, &options, &opts).unwrap();
    eprintln!(
        "H2 stretched: RHF {:.6} eV -> {:.6} eV, switched {}, <S^2> {:?}, warnings {}",
        plain.total_ev,
        out.scf.total_ev,
        out.switched_to_uhf,
        out.scf.spin_squared,
        out.warnings.len()
    );
    for w in &out.warnings {
        eprintln!("  [{}] {}", w.check, w.detail);
    }

    assert!(
        out.triplet.is_some(),
        "the external test did not run when asked"
    );
    assert!(!out.triplet.as_ref().unwrap().stable);
    assert!(
        out.switched_to_uhf,
        "a lower UHF solution exists and was not taken"
    );
    assert!(
        out.scf.total_ev < plain.total_ev - 1.0e-6,
        "the switch did not lower the energy: {:.9} vs {:.9}",
        out.scf.total_ev,
        plain.total_ev
    );
    assert!(
        out.warnings
            .iter()
            .any(|w| w.check == "stability::switched_to_uhf"),
        "the reference changed under the caller with no warning recorded"
    );
    assert!(out.scf.unrestricted);
}

/// `⟨S²⟩` is zero for a closed shell, exact for a well-behaved radical, and contaminated for a
/// broken-symmetry singlet.
///
/// The third case is the one that matters: a broken-symmetry solution is *deliberately* not a
/// spin eigenfunction, and the contamination is how a caller knows that is what they have.
#[test]
fn spin_squared_reports_the_contamination() {
    // A closed shell does not report it at all — it is zero by construction.
    let (_, _, _, water) = solve(WATER, 0.0, 1);
    assert!(water.spin_squared.is_none());

    // A well-behaved doublet: close to the exact 0.75.
    let (_, _, _, methyl) = solve(
        "4\nmethyl radical\nC 0.0 0.0 0.0\nH 0.0 1.078 0.0\n\
         H 0.9336 -0.539 0.0\nH -0.9336 -0.539 0.0\n",
        0.0,
        2,
    );
    let s2 = methyl.spin_squared.expect("a doublet must report <S^2>");
    let exact = methyl.spin_squared_exact.unwrap();
    eprintln!("methyl radical: <S^2> = {s2:.6}, exact {exact:.6}");
    assert!(
        (exact - 0.75).abs() < 1.0e-12,
        "S_z(S_z+1) for a doublet is 0.75"
    );
    assert!(
        (s2 - 0.75).abs() < 0.05,
        "a methyl radical should be a clean doublet, got <S^2> = {s2:.6}"
    );

    // The broken-symmetry singlet: contaminated, by construction.
    const H2: &str = "2\nH2 stretched\nH 0.0 0.0 0.0\nH 0.0 0.0 2.4\n";
    let (mol, params, options, _) = solve(H2, 0.0, 1);
    let out = run_pm6_stable(
        &mol,
        &params,
        &options,
        &FollowOptions {
            external: true,
            ..FollowOptions::default()
        },
    )
    .unwrap();
    let s2 = out
        .scf
        .spin_squared
        .expect("the switched solution is unrestricted");
    eprintln!("H2 broken symmetry: <S^2> = {s2:.6} (exact 0 for a singlet)");
    assert!(
        s2 > 0.1,
        "a broken-symmetry singlet is contaminated by construction; <S^2> = {s2:.6} says it is \
         not broken at all"
    );
}

/// Systems whose closed-shell solution is expected to be a saddle.
///
/// Square H₄ and square cyclobutadiene are the textbook cases: a partly filled degenerate
/// frontier level makes the symmetric closed-shell solution a maximum along the rotation that
/// breaks the symmetry. Stretched bonds are the other family. Reported rather than asserted —
/// which of these PM6 actually makes unstable is the finding, not the assumption.
#[test]
#[ignore = "diagnostic: searches for a genuinely unstable closed-shell solution"]
fn diagnostic_search_for_an_unstable_solution() {
    let cases: &[(&str, &str, f64, usize)] = &[
        (
            "h4_square",
            "4\nH4\nH 0.0 0.0 0.0\nH 1.0 0.0 0.0\nH 1.0 1.0 0.0\nH 0.0 1.0 0.0\n",
            0.0,
            1,
        ),
        (
            "h4_square_wide",
            "4\nH4\nH 0.0 0.0 0.0\nH 1.6 0.0 0.0\nH 1.6 1.6 0.0\nH 0.0 1.6 0.0\n",
            0.0,
            1,
        ),
        (
            "cyclobutadiene_square",
            "8\nC4H4\nC 0.0 0.0 0.0\nC 1.45 0.0 0.0\nC 1.45 1.45 0.0\nC 0.0 1.45 0.0\n\
             H -0.77 -0.77 0.0\nH 2.22 -0.77 0.0\nH 2.22 2.22 0.0\nH -0.77 2.22 0.0\n",
            0.0,
            1,
        ),
        (
            "h2_stretched",
            "2\nH2\nH 0.0 0.0 0.0\nH 0.0 0.0 3.0\n",
            0.0,
            1,
        ),
        (
            "f2_stretched",
            "2\nF2\nF 0.0 0.0 0.0\nF 0.0 0.0 3.2\n",
            0.0,
            1,
        ),
        (
            "o3_bent",
            "3\nO3\nO 0.0 0.0 0.0\nO 1.278 0.0 0.0\nO -0.32 1.237 0.0\n",
            0.0,
            1,
        ),
        ("be_atom", "1\nBe\nBe 0.0 0.0 0.0\n", 0.0, 1),
        (
            "h6_ring",
            "6\nH6\nH 1.0 0.0 0.0\nH 0.5 0.866 0.0\nH -0.5 0.866 0.0\n\
                     H -1.0 0.0 0.0\nH -0.5 -0.866 0.0\nH 0.5 -0.866 0.0\n",
            0.0,
            1,
        ),
    ];
    for (name, xyz, charge, mult) in cases {
        let mol = Molecule::from_xyz_str(xyz, *charge)
            .unwrap()
            .with_multiplicity(*mult);
        let params = Pm6Parameters::standard().unwrap();
        let options = Pm6Options {
            charge: *charge,
            multiplicity: *mult,
            e_tol: 1.0e-12,
            p_tol: 1.0e-11,
            max_scf: 400,
            ..Pm6Options::default()
        };
        match crate_run(&mol, &params, &options) {
            Some(scf) => match analyse(&mol, &params, &options, &scf, &StabilityOptions::default())
            {
                Ok(s) => eprintln!(
                    "{name:22} HoF {:11.4}  curvature {:+9.4} eV  {}",
                    scf.heat_of_formation_kcal,
                    s.lowest_ev,
                    if s.stable { "MINIMUM" } else { "SADDLE" }
                ),
                Err(e) => eprintln!("{name:22} analysis failed: {e}"),
            },
            None => eprintln!("{name:22} SCF failed or did not converge"),
        }
    }
}

fn crate_run(
    mol: &Molecule,
    params: &Pm6Parameters,
    options: &Pm6Options,
) -> Option<pm6_rs::scf::Pm6Result> {
    run_pm6(mol, params, options).ok().filter(|r| r.converged)
}

/// What the analysis says about the molecules the MOPAC oracle declares as disagreements.
///
/// This is what the feature was built for. Where pm6-rs and MOPAC converge to different
/// solutions, comparing energies says which is *lower*; only this says whether pm6-rs's is a
/// **minimum**. Reported rather than asserted, because the answer is the finding.
#[test]
#[ignore = "diagnostic: reports what stability says about each oracle disagreement"]
fn diagnostic_stability_of_the_oracle_disagreements() {
    let cases: &[(&str, &str, f64, usize)] = &[
        (
            "ni_co_4",
            "9\nNi(CO)4\nNi 0.0 0.0 0.0\nC 1.061 1.061 1.061\nO 1.723 1.723 1.723\n\
             C -1.061 -1.061 1.061\nO -1.723 -1.723 1.723\n\
             C -1.061 1.061 -1.061\nO -1.723 1.723 -1.723\n\
             C 1.061 -1.061 -1.061\nO 1.723 -1.723 -1.723\n",
            0.0,
            1,
        ),
        (
            "thiophene",
            "9\nthiophene\nS 0.0 1.190 0.0\nC 1.234 -0.001 0.0\nC 0.714 -1.234 0.0\n\
             C -0.714 -1.234 0.0\nC -1.234 -0.001 0.0\nH 2.280 0.259 0.0\n\
             H 1.323 -2.128 0.0\nH -1.323 -2.128 0.0\nH -2.280 0.259 0.0\n",
            0.0,
            1,
        ),
        (
            "nitromethane",
            "7\nnitromethane\nN 0.0 0.0 0.0\nO 1.10 0.53 0.0\nO -1.10 0.53 0.0\n\
             C 0.0 -1.49 0.0\nH 0.0 -1.87 1.02\nH 0.89 -1.87 -0.51\nH -0.89 -1.87 -0.51\n",
            0.0,
            1,
        ),
        (
            "ethyne",
            "4\nethyne\nH 0.0 0.0 0.0\nC 0.0 0.0 1.061\nC 0.0 0.0 2.264\nH 0.0 0.0 3.325\n",
            0.0,
            1,
        ),
    ];
    for (name, xyz, charge, mult) in cases {
        let mol = Molecule::from_xyz_str(xyz, *charge)
            .unwrap()
            .with_multiplicity(*mult);
        let params = Pm6Parameters::standard().unwrap();
        let options = Pm6Options {
            charge: *charge,
            multiplicity: *mult,
            e_tol: 1.0e-12,
            p_tol: 1.0e-11,
            max_scf: 400,
            ..Pm6Options::default()
        };
        let Ok(scf) = run_pm6(&mol, &params, &options) else {
            eprintln!("{name:14} SCF failed");
            continue;
        };
        if !scf.converged {
            eprintln!("{name:14} SCF did not converge");
            continue;
        }
        match analyse(&mol, &params, &options, &scf, &StabilityOptions::default()) {
            Ok(s) => eprintln!(
                "{name:14} HoF {:12.5} kcal/mol   lowest {:+10.5} eV   {}  ({} iters, converged {})",
                scf.heat_of_formation_kcal,
                s.lowest_ev,
                if s.stable { "MINIMUM" } else { "SADDLE " },
                s.iterations,
                s.converged
            ),
            Err(e) => eprintln!("{name:14} analysis failed: {e}"),
        }
    }
}
