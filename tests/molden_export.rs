// SPDX-License-Identifier: GPL-3.0-or-later
//! Molden export, checked by reading the file back.
//!
//! The acceptance criterion is a round trip in this repository, not "it opens in a viewer":
//! `[STO]` is read by Molden itself and ignored by most other viewers, so a viewer test would
//! measure the viewer. Parsing the file back and comparing against the values that went in
//! measures the writer.
//!
//! The `[STO]` block itself is checked structurally — one line per basis function, in Molden's
//! `atom kx ky kz kr alfa norm` primitive form — because a file whose basis-function count
//! disagreed with its coefficient count would still parse.

// Since 0.2.6 the default block is `[GTO]` and the coefficients are transformed by `S^{-1/2}`
// so they belong to it. The round-trip tests below therefore ask for `raw_coefficients`: what
// they check is that the writer preserves the numbers it was handed, and mixing that question
// with the transformation's would test neither cleanly. The transformation has its own test in
// `src/molden.rs`, which is where the overlap matrix it needs already is.
use pm6_rs::molden::{to_molden, to_molden_with, MoldenBasis, MoldenOptions};
use pm6_rs::params::Pm6Parameters;
use pm6_rs::scf::{run_pm6, Pm6Options};
use pm6_rs::system::Molecule;
use pm6_rs::{vibrational_analysis, Matrix};

const WATER: &str = "3\nwater\nO 0.0 0.0 0.0\nH 0.9584 0.0 0.0\nH -0.24 0.9278 0.0\n";
const CH3: &str =
    "4\nmethyl radical\nC 0.0 0.0 0.0\nH 0.0 1.078 0.0\nH 0.9336 -0.539 0.0\nH -0.9336 -0.539 0.0\n";

/// Pull the `[MO]` block back out: (energy in Hartree, spin, occupancy, coefficients).
fn parse_mos(text: &str) -> Vec<(f64, String, f64, Vec<f64>)> {
    let mut out = Vec::new();
    let mut lines = text.lines().skip_while(|l| !l.starts_with("[MO]")).skip(1);
    let mut current: Option<(f64, String, f64, Vec<f64>)> = None;
    for line in lines.by_ref() {
        if line.starts_with('[') {
            break;
        }
        let t = line.trim();
        if t.starts_with("Sym=") {
            if let Some(c) = current.take() {
                out.push(c);
            }
            current = Some((0.0, String::new(), 0.0, Vec::new()));
        } else if let Some(rest) = t.strip_prefix("Ene=") {
            if let Some(c) = current.as_mut() {
                c.0 = rest.trim().parse().unwrap();
            }
        } else if let Some(rest) = t.strip_prefix("Spin=") {
            if let Some(c) = current.as_mut() {
                c.1 = rest.trim().to_string();
            }
        } else if let Some(rest) = t.strip_prefix("Occup=") {
            if let Some(c) = current.as_mut() {
                c.2 = rest.trim().parse().unwrap();
            }
        } else if !t.is_empty() {
            let mut it = t.split_whitespace();
            let _idx: usize = it.next().unwrap().parse().unwrap();
            let v: f64 = it.next().unwrap().parse().unwrap();
            if let Some(c) = current.as_mut() {
                c.3.push(v);
            }
        }
    }
    if let Some(c) = current {
        out.push(c);
    }
    out
}

/// The options that make a round trip a round trip: the writer's own numbers, in the block
/// whose lines map one-to-one onto them.
fn raw(basis: MoldenBasis) -> MoldenOptions {
    MoldenOptions {
        basis,
        raw_coefficients: true,
    }
}

fn coeff_max_delta(written: &[Vec<f64>], reference: &Matrix) -> f64 {
    let mut worst = 0.0f64;
    for (k, col) in written.iter().enumerate() {
        for (mu, v) in col.iter().enumerate() {
            worst = worst.max((v - reference[(mu, k)]).abs());
        }
    }
    worst
}

/// Closed shell: geometry, orbital energies, coefficients and occupancies survive the round trip.
#[test]
fn a_closed_shell_wavefunction_round_trips() {
    let mol = Molecule::from_xyz_str(WATER, 0.0).unwrap();
    let params = Pm6Parameters::standard().unwrap();
    let scf = run_pm6(&mol, &params, &Pm6Options::default()).unwrap();
    let text = to_molden_with(&mol, &params, &scf, None, &raw(MoldenBasis::Sto)).unwrap();

    assert!(text.starts_with("[Molden Format]"));
    assert!(text.contains("[Atoms] Angs"));
    assert!(text.contains("[STO]"));
    // ...and the default writes the other one, which is what a viewer will actually read.
    let gto = to_molden(&mol, &params, &scf, None).unwrap();
    assert!(gto.contains("[GTO]"), "the default block should be [GTO]");
    assert!(!gto.contains("[STO]"), "both blocks would be ambiguous");

    let mos = parse_mos(&text);
    assert_eq!(mos.len(), scf.mo_energies.len(), "one record per orbital");

    // Energies: written in Hartree, compared against the eV the SCF produced.
    for (k, (ene, spin, occ, _)) in mos.iter().enumerate() {
        let expect = scf.mo_energies[k] * pm6_rs::constants::EV_TO_HARTREE;
        assert!(
            (ene - expect).abs() < 1.0e-9,
            "orbital {k}: {ene} vs {expect} Hartree"
        );
        assert_eq!(spin, "Alpha");
        let want = if k < scf.n_occ { 2.0 } else { 0.0 };
        assert!((occ - want).abs() < 1.0e-9, "orbital {k} occupancy {occ}");
    }

    let cols: Vec<Vec<f64>> = mos.iter().map(|m| m.3.clone()).collect();
    assert!(cols.iter().all(|c| c.len() == scf.mo_coeff.rows));
    let worst = coeff_max_delta(&cols, &scf.mo_coeff);
    // The file carries ten decimals, so this is the format's precision, not the writer's.
    assert!(worst < 1.0e-9, "worst coefficient round-trip error {worst}");

    // The electron count the file implies must be the one the SCF solved for.
    let electrons: f64 = mos.iter().map(|m| m.2).sum();
    assert!(
        (electrons - 2.0 * scf.n_occ as f64).abs() < 1.0e-9,
        "molden file describes {electrons} electrons"
    );
}

/// Open shell: **both** spin channels are written, and they are genuinely different.
///
/// The beta orbitals used to be discarded inside the UHF loop, so this file would have carried
/// the alpha set twice — or, before that, once — while looking perfectly well-formed.
#[test]
fn an_open_shell_wavefunction_carries_both_spins() {
    let mol = Molecule::from_xyz_str(CH3, 0.0)
        .unwrap()
        .with_multiplicity(2);
    let params = Pm6Parameters::standard().unwrap();
    let opts = Pm6Options {
        multiplicity: 2,
        ..Pm6Options::default()
    };
    let scf = run_pm6(&mol, &params, &opts).unwrap();
    assert!(scf.unrestricted);
    let beta = scf.beta.as_ref().expect("UHF must report beta orbitals");

    let text = to_molden_with(&mol, &params, &scf, None, &raw(MoldenBasis::Sto)).unwrap();
    let mos = parse_mos(&text);
    let n_alpha = mos.iter().filter(|m| m.1 == "Alpha").count();
    let n_beta = mos.iter().filter(|m| m.1 == "Beta").count();
    assert_eq!(n_alpha, scf.mo_energies.len());
    assert_eq!(n_beta, beta.mo_energies.len());

    // A doublet has one more alpha electron than beta.
    let occ_a: f64 = mos.iter().filter(|m| m.1 == "Alpha").map(|m| m.2).sum();
    let occ_b: f64 = mos.iter().filter(|m| m.1 == "Beta").map(|m| m.2).sum();
    assert!(
        (occ_a - occ_b - 1.0).abs() < 1.0e-9,
        "alpha {occ_a} vs beta {occ_b} electrons"
    );

    // And the two channels must actually differ: a spin-polarized radical whose alpha and beta
    // orbitals were identical would mean the beta set was never really computed.
    let beta_cols: Vec<Vec<f64>> = mos
        .iter()
        .filter(|m| m.1 == "Beta")
        .map(|m| m.3.clone())
        .collect();
    let spread = coeff_max_delta(&beta_cols, &scf.mo_coeff);
    assert!(
        spread > 1.0e-3,
        "beta orbitals differ from alpha by only {spread}; are they the same matrix?"
    );
    // ...while still being the beta set that the SCF returned.
    let worst = coeff_max_delta(&beta_cols, &beta.mo_coeff);
    assert!(worst < 1.0e-9, "beta coefficient round-trip error {worst}");
}

/// With a vibrational analysis attached, the frequency sections appear and agree.
#[test]
fn vibrations_are_written_when_supplied() {
    let mol = Molecule::from_xyz_str(WATER, 0.0).unwrap();
    let params = Pm6Parameters::standard().unwrap();
    let opts = Pm6Options::default();
    let scf = run_pm6(&mol, &params, &opts).unwrap();
    let modes = vibrational_analysis(&mol, &params, &opts, 1.0e-3).unwrap();
    let text = to_molden(&mol, &params, &scf, Some(&modes)).unwrap();

    assert!(text.contains("[FREQ]"));
    assert!(text.contains("[FR-NORM-COORD]"));

    let freqs: Vec<f64> = text
        .lines()
        .skip_while(|l| !l.starts_with("[FREQ]"))
        .skip(1)
        .take_while(|l| !l.starts_with('['))
        .filter_map(|l| l.trim().parse::<f64>().ok())
        .collect();
    // The **vibrations**, not all 3N. Writing the six translations and rotations at 0.0
    // alongside the real modes gave a viewer's mode list six entries that animate as nothing.
    let want = modes.vibrational_frequencies_cm();
    assert_eq!(
        freqs.len(),
        want.len(),
        "[FREQ] should carry the {} vibrations, not all {} modes",
        want.len(),
        modes.frequencies_cm.len()
    );
    for (a, b) in freqs.iter().zip(&want) {
        assert!((a - b).abs() < 1.0e-3, "frequency {a} vs {b} cm^-1");
    }
    // One displacement block per mode, each with one line per atom, and the two sections must
    // describe the same set — a mismatch here is what pairs a frequency with another mode's
    // displacement.
    let blocks = text.matches("vibration ").count();
    assert_eq!(blocks, want.len());
}

/// One `[STO]` line per basis function, and each in the documented primitive form.
///
/// The coefficient rows in `[MO]` index basis functions `1..nao`, so a `[STO]` block of a
/// different length is a corrupt file that every parser would still read.
#[test]
fn the_sto_block_describes_exactly_the_basis() {
    let mol = Molecule::from_xyz_str(WATER, 0.0).unwrap();
    let params = Pm6Parameters::standard().unwrap();
    let scf = run_pm6(&mol, &params, &Pm6Options::default()).unwrap();
    let text = to_molden_with(&mol, &params, &scf, None, &raw(MoldenBasis::Sto)).unwrap();

    let sto: Vec<&str> = text
        .lines()
        .skip_while(|l| !l.starts_with("[STO]"))
        .skip(1)
        .take_while(|l| !l.starts_with('['))
        .filter(|l| !l.trim().is_empty())
        .collect();
    assert_eq!(
        sto.len(),
        scf.mo_coeff.rows,
        "[STO] has {} lines for {} basis functions",
        sto.len(),
        scf.mo_coeff.rows
    );
    for line in &sto {
        // atom kx ky kz kr alfa norm
        let f: Vec<&str> = line.split_whitespace().collect();
        assert_eq!(f.len(), 7, "malformed [STO] line: {line:?}");
        let atom: usize = f[0].parse().unwrap();
        assert!(atom >= 1 && atom <= mol.atoms.len());
        let k: Vec<i32> = f[1..5].iter().map(|v| v.parse().unwrap()).collect();
        // Exactly one Cartesian power set, and a positive exponent and norm.
        assert!(k[0] + k[1] + k[2] <= 1, "not a single monomial: {line:?}");
        let alfa: f64 = f[5].parse().unwrap();
        let norm: f64 = f[6].parse().unwrap();
        assert!(alfa > 0.0 && norm > 0.0, "bad exponent/norm: {line:?}");
    }
}

/// A d-block element is refused **by `[STO]`** and written by the default `[GTO]`.
///
/// Two of the five real d functions are sums of Cartesian monomials, and a `[STO]` line is one
/// monomial. Emitting that file anyway would give it fewer basis functions than coefficients —
/// which is exactly what the structural test above would then catch, but only for someone who
/// ran it. `[GTO]` has no such limitation, which is why it is the default: through 0.2.5 every
/// transition metal, and S, P and Cl, could not be exported at all.
#[test]
fn a_d_block_element_is_refused_by_sto_and_written_by_gto() {
    const H2S: &str = "3\nh2s\nS 0.0 0.0 0.103\nH 0.0 0.974 -0.823\nH 0.0 -0.974 -0.823\n";
    let mol = Molecule::from_xyz_str(H2S, 0.0).unwrap();
    let params = Pm6Parameters::standard().unwrap();
    let scf = run_pm6(&mol, &params, &Pm6Options::default()).unwrap();

    let err = to_molden_with(&mol, &params, &scf, None, &raw(MoldenBasis::Sto))
        .unwrap_err()
        .to_string();
    assert!(
        err.contains('S'),
        "the error should name the element: {err}"
    );
    assert!(
        err.contains("monomial"),
        "the error should say why, not just that: {err}"
    );

    let text = to_molden(&mol, &params, &scf, None).unwrap();
    assert!(text.contains("[GTO]"));
    assert!(
        text.contains("[5D]"),
        "a d shell must be declared spherical, or a reader will assume six Cartesian functions"
    );
    // One coefficient row per basis function, in every orbital record.
    let mos = parse_mos(&text);
    assert_eq!(mos.len(), scf.mo_energies.len());
    assert!(
        mos.iter().all(|m| m.3.len() == scf.mo_coeff.rows),
        "a [MO] record has the wrong number of coefficient rows"
    );
}
