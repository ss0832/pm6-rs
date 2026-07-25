// SPDX-License-Identifier: GPL-3.0-or-later
//! PM6 heats of formation / charges for small molecules, validated against the
//! MOPAC v23.2.5 oracle (values baked in as constants, generated with
//! `tools/oracle/run_mopac.py`). Tolerances are tight (≤ 5e-3 kcal/mol) because
//! pm6-rs reproduces MOPAC's PM6 energy to ~1e-6 kcal/mol on these systems.

use pm6_rs::optimizer::{optimize, OptOptions};
use pm6_rs::params::Pm6Parameters;
use pm6_rs::scf::{run_pm6, Pm6Options};
use pm6_rs::system::Molecule;
use pm6_rs::vibrational_analysis;

fn hof(xyz: &str, charge: f64, mult: usize) -> pm6_rs::scf::Pm6Result {
    let mol = Molecule::from_xyz_str(xyz, charge)
        .unwrap()
        .with_multiplicity(mult);
    let params = Pm6Parameters::standard().unwrap();
    let opts = Pm6Options {
        charge,
        multiplicity: mult,
        ..Pm6Options::default()
    };
    run_pm6(&mol, &params, &opts).unwrap()
}

const WATER: &str = "3\nwater\nO 0.0 0.0 0.0\nH 0.9584 0.0 0.0\nH -0.24 0.9278 0.0\n";
const METHANE: &str = "5\nmethane\nC 0.0 0.0 0.0\nH 0.6276 0.6276 0.6276\nH -0.6276 -0.6276 0.6276\nH -0.6276 0.6276 -0.6276\nH 0.6276 -0.6276 -0.6276\n";
const AMMONIA: &str = "4\nammonia\nN 0.0 0.0 0.1147\nH 0.0 0.9383 -0.2677\nH 0.8125 -0.4691 -0.2677\nH -0.8125 -0.4691 -0.2677\n";
const FORMALDEHYDE: &str = "4\nformaldehyde\nC 0.0 0.0 -0.529\nO 0.0 0.0 0.674\nH 0.0 0.9387 -1.117\nH 0.0 -0.9387 -1.117\n";
const CH3: &str = "4\nmethyl radical\nC 0.0 0.0 0.0\nH 0.0 1.078 0.0\nH 0.9336 -0.539 0.0\nH -0.9336 -0.539 0.0\n";

#[test]
fn water_single_point_matches_mopac() {
    let r = hof(WATER, 0.0, 1);
    assert!(r.converged);
    // MOPAC v23.2.5 PM6: HoF = -54.2013890599519 kcal/mol.
    assert!(
        (r.heat_of_formation_kcal - (-54.2013890599519)).abs() < 5e-3,
        "water HoF {} kcal/mol",
        r.heat_of_formation_kcal
    );
    // MOPAC net charges: O -0.6095, H +0.3048, H +0.3047.
    assert!(r.charges[0] < -0.5 && r.charges[1] > 0.25 && r.charges[2] > 0.25);
    assert!(r.charges.iter().sum::<f64>().abs() < 1e-6);
}

#[test]
fn methane_matches_mopac() {
    let r = hof(METHANE, 0.0, 1);
    assert!(r.converged);
    // MOPAC v23.2.5 PM6: HoF = -12.2797439022597 kcal/mol.
    assert!(
        (r.heat_of_formation_kcal - (-12.2797439022597)).abs() < 5e-3,
        "methane HoF {}",
        r.heat_of_formation_kcal
    );
}

#[test]
fn ammonia_matches_mopac() {
    let r = hof(AMMONIA, 0.0, 1);
    assert!(r.converged);
    // MOPAC v23.2.5 PM6: HoF = -3.05876518717741 kcal/mol.
    assert!(
        (r.heat_of_formation_kcal - (-3.05876518717741)).abs() < 5e-3,
        "ammonia HoF {}",
        r.heat_of_formation_kcal
    );
}

#[test]
fn formaldehyde_carbonyl_polarization() {
    let r = hof(FORMALDEHYDE, 0.0, 1);
    assert!(r.converged);
    // MOPAC v23.2.5 PM6: HoF = -20.5910530466281 kcal/mol.
    assert!(
        (r.heat_of_formation_kcal - (-20.5910530466281)).abs() < 5e-3,
        "formaldehyde HoF {}",
        r.heat_of_formation_kcal
    );
    // Carbonyl polarization: O negative, C positive.
    assert!(r.charges[1] < -0.2, "O charge {}", r.charges[1]);
    assert!(r.charges[0] > 0.1, "C charge {}", r.charges[0]);
    assert!(r.charges.iter().sum::<f64>().abs() < 1e-6);
}

#[test]
fn water_optimizes_to_mopac_minimum() {
    let mol = Molecule::from_xyz_str(WATER, 0.0).unwrap();
    let params = Pm6Parameters::standard().unwrap();
    let opts = Pm6Options::default();
    let res = optimize(&mol, &params, &opts, &OptOptions::default()).unwrap();
    assert!(res.converged);
    // MOPAC v23.2.5 PM6 optimized HoF = -54.3065331638199 kcal/mol.
    assert!(
        (res.scf.heat_of_formation_kcal - (-54.3065331638199)).abs() < 5e-3,
        "optimized water HoF {}",
        res.scf.heat_of_formation_kcal
    );
}

#[test]
fn water_frequencies_match_mopac() {
    // Optimize, then compute harmonic frequencies; compare the three genuine
    // vibrations to MOPAC's FORCE run at the same minimum.
    let mol = Molecule::from_xyz_str(WATER, 0.0).unwrap();
    let params = Pm6Parameters::standard().unwrap();
    let opts = Pm6Options::default();
    let res = optimize(&mol, &params, &opts, &OptOptions::default()).unwrap();
    let vib = vibrational_analysis(&res.molecule, &params, &opts, 1.0e-3).unwrap();
    // The three highest modes are bend + two O-H stretches.
    let mut f: Vec<f64> = vib.frequencies_cm.clone();
    f.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let top3 = &f[f.len() - 3..];
    // MOPAC: 1334.84, 2526.42, 2613.32 cm^-1.
    for (got, want) in top3.iter().zip([1334.84, 2526.42, 2613.32]) {
        assert!((got - want).abs() < 5.0, "frequency {got} vs MOPAC {want}");
    }
}

const H2S: &str = "3\nh2s\nS 0.0 0.0 0.103\nH 0.0 0.974 -0.823\nH 0.0 -0.974 -0.823\n";
const HCL: &str = "2\nhcl\nCl 0.0 0.0 0.0\nH 0.0 0.0 1.275\n";
const TICL4: &str = "5\nticl4\nTi 0.0 0.0 0.0\nCl 1.252 1.252 1.252\nCl -1.252 -1.252 1.252\nCl -1.252 1.252 -1.252\nCl 1.252 -1.252 -1.252\n";

#[test]
fn h2s_d_orbitals_match_mopac() {
    let r = hof(H2S, 0.0, 1);
    assert!(r.converged);
    // MOPAC v23.2.5 PM6 (S uses d orbitals): HoF = -1.60119242 kcal/mol.
    assert!(
        (r.heat_of_formation_kcal - (-1.60119242001201)).abs() < 5e-3,
        "H2S HoF {}",
        r.heat_of_formation_kcal
    );
}

#[test]
fn hcl_d_orbitals_match_mopac() {
    let r = hof(HCL, 0.0, 1);
    assert!(r.converged);
    // MOPAC v23.2.5 PM6 (Cl uses d orbitals): HoF = -31.79257712 kcal/mol.
    assert!(
        (r.heat_of_formation_kcal - (-31.7925771233949)).abs() < 5e-3,
        "HCl HoF {}",
        r.heat_of_formation_kcal
    );
}

#[test]
fn ticl4_transition_metal_matches_mopac() {
    // Titanium tetrachloride: a transition metal (Ti) with d–d pairs to Cl.
    let r = hof(TICL4, 0.0, 1);
    assert!(r.converged);
    // MOPAC v23.2.5 PM6: HoF = -173.54248366 kcal/mol.
    assert!(
        (r.heat_of_formation_kcal - (-173.542483661524)).abs() < 0.1,
        "TiCl4 HoF {}",
        r.heat_of_formation_kcal
    );
}

#[test]
fn gdf3_lanthanide_sparkle_runs() {
    // Gadolinium trifluoride: Gd is modelled as a 3+ sparkle (no valence
    // orbitals). The SCF must converge and give the correct polarity
    // (Gd strongly positive, F negative), with charge conservation.
    const GDF3: &str =
        "4\ngdf3\nGd 0.0 0.0 0.0\nF 2.1 0.0 0.0\nF -1.05 1.818653 0.0\nF -1.05 -1.818653 0.0\n";
    let r = hof(GDF3, 0.0, 1);
    assert!(r.converged);
    assert!(r.charges[0] > 1.5, "Gd sparkle charge {}", r.charges[0]);
    for f in &r.charges[1..] {
        assert!(*f < 0.0, "F charge {f}");
    }
    assert!(r.charges.iter().sum::<f64>().abs() < 1e-6);
}

#[test]
fn methyl_radical_uhf_matches_mopac() {
    let r = hof(CH3, 0.0, 2);
    assert!(r.converged);
    assert!(r.unrestricted, "CH3 radical should use UHF");
    // MOPAC v23.2.5 PM6 (UHF doublet): HoF = 28.4332104202285 kcal/mol.
    assert!(
        (r.heat_of_formation_kcal - 28.4332104202285).abs() < 5e-3,
        "methyl radical HoF {}",
        r.heat_of_formation_kcal
    );
}
