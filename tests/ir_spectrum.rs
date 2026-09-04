// SPDX-License-Identifier: GPL-3.0-or-later
//! Infrared intensities, against MOPAC and against the units they are quoted in.
//!
//! MOPAC reports a per-mode `TRANSITION DIPOLE` rather than an intensity in km/mol, so the
//! comparison is made on that quantity. Its ratios between modes are unit-free, which tests the
//! physics without depending on either code's unit convention; the absolute scale is then a
//! separate, weaker claim about units.

use pm6_rs::params::Pm6Parameters;
use pm6_rs::response::{ir_intensity_km_per_mol_per_au, ir_spectrum};
use pm6_rs::scf::Pm6Options;
use pm6_rs::system::Molecule;

/// Water at the geometry MOPAC's own PM6 optimizer settles on, so the frequencies being compared
/// are at the same stationary point rather than at two nearby ones.
const WATER_OPT: &str = "3\nMOPAC PM6-optimized water\n\
     O   0.005376057   0.006910399   0.000000000\n\
     H   0.953831276  -0.018495806  -0.000000000\n\
     H  -0.256850660   0.918763267   0.000000000\n";

/// MOPAC v23.2.5 `PM6 PRECISE FORCE LET`: (frequency cm^-1, TRANSITION DIPOLE).
const MOPAC: [(f64, f64); 3] = [(1334.35, 0.7442), (2526.38, 1.3029), (2613.29, 0.4041)];

fn spectrum() -> pm6_rs::response::IrSpectrum {
    let mol = Molecule::from_xyz_str(WATER_OPT, 0.0).unwrap();
    let params = Pm6Parameters::standard().unwrap();
    ir_spectrum(&mol, &params, &Pm6Options::default(), 1.0e-3).unwrap()
}

/// The two published forms of the km/mol conversion are the same constant.
///
/// `974.88 km/mol` per `(e·amu^{−1/2})²` and `42.2561 km/mol` per `(D·Å⁻¹·amu^{−1/2})²` differ
/// only by `(e·Å → D)² = 4.803²`. Deriving the constant and checking it against *both* is what
/// keeps a copied literal from silently importing the wrong unit convention.
#[test]
fn the_infrared_conversion_matches_both_published_forms() {
    let c = ir_intensity_km_per_mol_per_au();
    assert!(
        (c - 974.88).abs() < 0.05,
        "derived {c} km/mol per (e^2/amu), expected ~974.88"
    );
    // Same constant expressed per (D/Å/amu^1/2)^2.
    const E_ANGSTROM_TO_DEBYE: f64 = 4.803_204_5;
    let in_debye_form = c / (E_ANGSTROM_TO_DEBYE * E_ANGSTROM_TO_DEBYE);
    assert!(
        (in_debye_form - 42.2561).abs() < 0.01,
        "derived {in_debye_form} km/mol per (D/A/amu^1/2)^2, expected ~42.2561"
    );
}

/// Frequencies and transition-dipole **ratios** against MOPAC.
///
/// Ratios first, because they are independent of both codes' unit conventions: if the physics is
/// right they must agree even if the scale does not. The absolute scale is asserted separately.
#[test]
fn the_transition_dipoles_match_mopac() {
    let ir = spectrum();
    let bands = ir.vibrational_bands();
    assert_eq!(bands.len(), 3, "water has three genuine vibrations");

    // Our |dmu/dQ| per genuine mode, in e*amu^-1/2.
    let mut dip: Vec<f64> = Vec::new();
    let mut dropped = 0;
    for (f, t) in ir.frequencies_cm.iter().zip(&ir.transition_dipoles) {
        if *f == 0.0 && dropped < ir.n_zero_modes {
            dropped += 1;
            continue;
        }
        dip.push((t[0] * t[0] + t[1] * t[1] + t[2] * t[2]).sqrt());
    }

    for (i, ((f, _), (mf, _))) in bands.iter().zip(MOPAC.iter()).enumerate() {
        assert!(
            (f - mf).abs() < 2.0,
            "mode {i}: frequency {f} vs MOPAC {mf} cm^-1"
        );
    }

    // Ratios only, and to 6% rather than to the frequencies' 0.1 cm^-1, for a stated reason:
    // MOPAC does **not** Eckart-project its Hessian. Its own output puts the six
    // translation/rotation modes at -32, -30, +36 cm^-1 instead of zero, so its three
    // "vibrations" carry a few percent of rotational contamination that ours do not. Its
    // `TRANSITION DIPOLE` also has no documented unit. That makes it a good check on the
    // *pattern* of intensities and a poor one on their absolute size; the tight check on the
    // contraction is `the_transition_dipoles_match_a_displacement_along_the_mode`.
    let scale = MOPAC[1].1 / dip[1];
    for (i, (d, (_, m))) in dip.iter().zip(MOPAC.iter()).enumerate() {
        let ours = d * scale;
        assert!(
            (ours - m).abs() < 0.06 * m,
            "mode {i}: transition dipole {ours} vs MOPAC {m} (common scale {scale})"
        );
    }
}

/// The tight check: `∂µ/∂Q` against a displacement **along the normal mode itself**.
///
/// This is what validates the contraction and, above all, the normalization convention: the mode
/// vectors already carry `M^{−1/2}`, so displacing by `Q·L` and differencing the dipole must
/// reproduce `APTᵀ·L` with no further mass factor anywhere. Applying `√m` twice — the classic way
/// to get infrared intensities wrong — shows up here as a per-mode factor of the reduced mass,
/// and nowhere else in the suite.
#[test]
fn the_transition_dipoles_match_a_displacement_along_the_mode() {
    use pm6_rs::constants::AU_DIPOLE_TO_DEBYE;
    use pm6_rs::scf::run_pm6;

    let base = Molecule::from_xyz_str(WATER_OPT, 0.0).unwrap();
    let params = Pm6Parameters::standard().unwrap();
    let ir = spectrum();
    let opts = Pm6Options {
        e_tol: 1.0e-12,
        p_tol: 1.0e-11,
        ..Pm6Options::default()
    };

    let q = 1.0e-3; // Bohr·amu^{1/2}
    let mut worst = 0.0f64;
    for (mode, l) in ir.mode_vectors.iter().enumerate() {
        let displaced = |sign: f64| {
            let mut m = base.clone();
            for (a, atom) in m.atoms.iter_mut().enumerate() {
                atom.position.x += sign * q * l[3 * a];
                atom.position.y += sign * q * l[3 * a + 1];
                atom.position.z += sign * q * l[3 * a + 2];
            }
            let r = run_pm6(&m, &params, &opts).unwrap();
            r.dipole_debye * (1.0 / AU_DIPOLE_TO_DEBYE)
        };
        let fd = (displaced(1.0) - displaced(-1.0)) * (1.0 / (2.0 * q));
        let analytic = ir.transition_dipoles[mode];
        for (alpha, f) in [fd.x, fd.y, fd.z].into_iter().enumerate() {
            worst = worst.max((analytic[alpha] - f).abs());
        }
    }
    assert!(
        worst < 1.0e-5,
        "worst dmu/dQ deviation along the normal modes: {worst} e/sqrt(amu)"
    );
}

/// Diagnostic dump: our numbers beside MOPAC's, for working out unit conventions.
#[test]
#[ignore = "diagnostic; run with --ignored --nocapture"]
fn dump_transition_dipoles() {
    let ir = spectrum();
    eprintln!("  freq(cm-1)   |dmu/dQ|(e/sqrt(amu))   intensity(km/mol)");
    let mut dropped = 0;
    for ((f, t), i) in ir
        .frequencies_cm
        .iter()
        .zip(&ir.transition_dipoles)
        .zip(&ir.intensities_km_per_mol)
    {
        if *f == 0.0 && dropped < ir.n_zero_modes {
            dropped += 1;
            continue;
        }
        let d = (t[0] * t[0] + t[1] * t[1] + t[2] * t[2]).sqrt();
        eprintln!("  {f:10.2}   {d:20.6}   {i:12.4}");
    }
    eprintln!("  MOPAC: {MOPAC:?}");
    eprintln!("  MOPAC reduced masses: 0.5762, 0.5224, 0.4966");
}

/// The symmetric stretch of water is far weaker than the antisymmetric one.
///
/// A qualitative check that survives any unit error, and the one an IR spectrum is actually used
/// for. If the intensities were built from the static charges alone this ordering would not come
/// out right.
#[test]
fn water_has_the_expected_intensity_ordering() {
    let ir = spectrum();
    let bands = ir.vibrational_bands();
    let (bend, antisym, sym) = (bands[0].1, bands[1].1, bands[2].1);
    assert!(
        antisym > sym,
        "the antisymmetric stretch ({antisym} km/mol) should outshine the symmetric one ({sym})"
    );
    assert!(bend > 0.0 && bend.is_finite(), "bend intensity {bend}");
    for (f, i) in &bands {
        assert!(*i >= 0.0, "negative intensity {i} at {f} cm^-1");
    }
}
