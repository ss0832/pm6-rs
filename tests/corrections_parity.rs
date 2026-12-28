// SPDX-License-Identifier: GPL-3.0-or-later

//! MOPAC parity for the PM6 correction variants.
//!
//! The values below are the **correction contribution** — the derived method's
//! heat of formation minus plain PM6's — as reported by MOPAC v23.2.5. Freezing
//! the difference rather than the absolute heat of formation isolates the
//! D3/H4/X terms: the SCF part cancels, so a failure here points at the
//! corrections and not at the Hamiltonian.
//!
//! Regenerate with `python tools/oracle/compare_corrections.py <xyz>...`
//! (requires the oracle; see `tools/oracle/fetch_mopac.py`).
//!
//! These previously disagreed with MOPAC by up to ~4e-3 kcal/mol because the
//! Gaussian-weighted `C6` interpolation was **not symmetric** under exchanging
//! the two coordination numbers of a homonuclear pair — the reference table is
//! tabulated as a triangle, and only one ordering was stored. The dispersion
//! energy therefore depended on the arbitrary order in which a pair happened to
//! be enumerated. `d3::load_data` now stores the transpose as well, which is
//! what DFTD3's own `copyc6` does.

use pm6_rs::{run_pm6, Molecule, Pm6Options, Pm6Parameters, Variant};

/// `(file, MOPAC PM6 heat of formation, [D3, D3H4, D3H4X] contributions)`, kcal/mol.
const CASES: &[(&str, f64, [f64; 3])] = &[
    (
        "examples/ethanol.xyz",
        -53.683_181_18,
        [-1.049_427_15, 7.967_307_06, 7.967_307_06],
    ),
    (
        "examples/methane.xyz",
        -12.279_743_90,
        [-0.054_481_23, 11.197_850_61, 11.197_850_61],
    ),
    (
        "tools/oracle/molecules/water_dimer.xyz",
        -112.318_517_60,
        [-2.083_669_65, 9.022_427_82, 9.022_427_82],
    ),
    (
        "examples/formaldehyde.xyz",
        -20.591_053_05,
        [-0.144_596_47, 1.221_372_71, 1.221_372_71],
    ),
    // Halogen bonds, where the X term is not zero, and the dispersion of a sparkle.
    (
        "tools/oracle/molecules/chloromethane_water.xyz",
        -69.38126670,
        [-0.71631817, 10.14385903, 10.52284310],
    ),
    (
        "tools/oracle/molecules/bromomethane_ammonia.xyz",
        -16.36481387,
        [-1.02811531, 14.97415208, 21.05983214],
    ),
    (
        "tools/oracle/molecules/iodomethane_water.xyz",
        -49.83901708,
        [-0.90437793, 10.10790469, 11.88657827],
    ),
    (
        "tools/oracle/molecules/gdf3_water.xyz",
        -80.38216131,
        [-1.46763606, 4.34741504, 4.34741504],
    ),
];

fn hof(path: &str, variant: Variant) -> f64 {
    let mol = Molecule::from_xyz_file(path, 0.0).expect("read XYZ");
    let params = Pm6Parameters::standard().expect("parameters");
    let options = Pm6Options {
        variant,
        ..Pm6Options::default()
    };
    run_pm6(&mol, &params, &options)
        .expect("SCF")
        .heat_of_formation_kcal
}

#[test]
fn correction_contributions_match_mopac() {
    // 1e-5 kcal/mol is four orders below chemical significance and two below
    // the pre-fix error, so this catches a regression without being brittle.
    const TOL: f64 = 1.0e-5;
    let mut worst = 0.0_f64;
    for (path, mopac_pm6, contributions) in CASES {
        let base = hof(path, Variant::Pm6);
        assert!(
            (base - mopac_pm6).abs() < 1.0e-4,
            "{path}: plain PM6 heat of formation {base} vs MOPAC {mopac_pm6}"
        );
        for (variant, expect) in [Variant::Pm6D3, Variant::Pm6D3H4, Variant::Pm6D3H4X]
            .into_iter()
            .zip(contributions)
        {
            let got = hof(path, variant) - base;
            let delta = (got - expect).abs();
            worst = worst.max(delta);
            assert!(
                delta < TOL,
                "{path} {variant:?}: correction contribution {got:.8} kcal/mol, \
                 MOPAC {expect:.8}, difference {delta:.3e}"
            );
        }
    }
    eprintln!("worst correction-contribution difference vs MOPAC: {worst:.3e} kcal/mol");
}

/// The 102-atom benchmark: the same parity at a size where a per-pair error
/// would accumulate rather than cancel.
#[test]
fn correction_contributions_match_mopac_for_a_large_molecule() {
    let path = "examples/bench102.xyz";
    let base = hof(path, Variant::Pm6);
    // MOPAC v23.2.5, PM6 and PM6-D3 / PM6-D3H4 single points.
    let expect = [-81.673_850, 176.136_663, 176.136_663];
    for (variant, want) in [Variant::Pm6D3, Variant::Pm6D3H4, Variant::Pm6D3H4X]
        .into_iter()
        .zip(expect)
    {
        let got = hof(path, variant) - base;
        assert!(
            (got - want).abs() < 1.0e-4,
            "{variant:?}: contribution {got:.6} kcal/mol vs MOPAC {want:.6}"
        );
    }
}
