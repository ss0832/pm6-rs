// SPDX-License-Identifier: GPL-3.0-or-later

//! The optional correction to the rotation about `CO–NH` bonds, against MOPAC.
//!
//! `tests/data/mopac_mm_correction.tsv` holds what MOPAC v23.2.5 gives with the keyword `NOMM`
//! and without it (`tools/oracle/build_mm_reference.py`). The first is what pm6-rs gives by
//! default, the second what it gives with `mm_correction`.

use pm6_rs::gradient::closed_form_gradient;
use pm6_rs::hessian::analytic_hessian;
use pm6_rs::params::Pm6Parameters;
use pm6_rs::scf::{run_pm6, Pm6Options};
use pm6_rs::system::Molecule;
use pm6_rs::Variant;

const KCAL: f64 = 23.060_547_8;
const BOHR: f64 = 0.529_177_210_903;

struct Case {
    name: String,
    molecule: Molecule,
    hof_nomm: f64,
    hof: f64,
    /// Without `NOMM` less with it, kcal/mol/Å.
    gradient: Vec<f64>,
}

fn cases() -> Vec<Case> {
    include_str!("data/mopac_mm_correction.tsv")
        .lines()
        .skip(1)
        .map(|line| {
            let f: Vec<&str> = line.split('\t').collect();
            let atoms: Vec<&str> = f[1].split('|').collect();
            let xyz = format!("{}\n{}\n{}\n", atoms.len(), f[0], atoms.join("\n"));
            Case {
                name: f[0].to_string(),
                molecule: Molecule::from_xyz_str(&xyz, 0.0).unwrap(),
                hof_nomm: f[2].parse().unwrap(),
                hof: f[3].parse().unwrap(),
                gradient: f[4].split(',').map(|x| x.parse().unwrap()).collect(),
            }
        })
        .collect()
}

fn options(on: bool, variant: Variant) -> Pm6Options {
    Pm6Options {
        mm_correction: on,
        variant,
        e_tol: 1.0e-11,
        p_tol: 1.0e-10,
        ..Pm6Options::default()
    }
}

#[test]
fn it_is_off_unless_asked_for() {
    assert!(!Pm6Options::default().mm_correction);
    let params = Pm6Parameters::standard().unwrap();
    for case in cases() {
        let heat = |o: &Pm6Options| {
            run_pm6(&case.molecule, &params, o)
                .unwrap()
                .heat_of_formation_kcal
        };
        let off = heat(&Pm6Options::default());
        assert!(
            (off - case.hof_nomm).abs() < 1.0e-3,
            "{}: {off} by default, MOPAC with NOMM gives {}",
            case.name,
            case.hof_nomm
        );
    }
}

#[test]
fn energies_and_gradients_are_those_of_mopac_without_nomm() {
    let params = Pm6Parameters::standard().unwrap();
    for case in cases() {
        let solve =
            |on| closed_form_gradient(&case.molecule, &params, &options(on, Variant::Pm6)).unwrap();
        let (off, on) = (solve(false), solve(true));
        let heat = on.scf.heat_of_formation_kcal;
        assert!(
            (heat - case.hof).abs() < 1.0e-3,
            "{}: {heat} with the correction, MOPAC gives {}",
            case.name,
            case.hof
        );
        let added = heat - off.scf.heat_of_formation_kcal;
        assert!(
            (added - (case.hof - case.hof_nomm)).abs() < 1.0e-6,
            "{}: the correction is {added} kcal/mol, in MOPAC {}",
            case.name,
            case.hof - case.hof_nomm
        );
        for (a, want) in case.gradient.chunks(3).enumerate() {
            let d = on.gradient[a] - off.gradient[a];
            for (got, want) in d.to_array().iter().zip(want) {
                let got = got * KCAL / BOHR;
                assert!(
                    (got - want).abs() < 2.0e-3,
                    "{}: atom {a}: {got:.4} kcal/mol/Å, in MOPAC {want:.4}",
                    case.name
                );
            }
        }
    }
}

/// The derivatives, against differences, with and without the terms of a `-D3H4X` method.
#[test]
fn gradient_and_hessian_match_differences() {
    let params = Pm6Parameters::standard().unwrap();
    let case = cases()
        .into_iter()
        .find(|c| c.name == "nma_cis_pyramidal")
        .unwrap();
    let h = 1.0e-3;
    for variant in [Variant::Pm6, Variant::Pm6D3H4X] {
        let o = options(true, variant);
        let g = closed_form_gradient(&case.molecule, &params, &o).unwrap();
        let hessian = analytic_hessian(&case.molecule, &params, &o, h).unwrap();
        let away = |dof: usize, step: f64| {
            let mut m = case.molecule.clone();
            let p = &mut m.atoms[dof / 3].position;
            *[&mut p.x, &mut p.y, &mut p.z][dof % 3] += step;
            closed_form_gradient(&m, &params, &o).unwrap()
        };
        // The atoms of the bond itself: C, O, N, H and the methyl carbon.
        for dof in 3..18 {
            let (up, down) = (away(dof, h), away(dof, -h));
            let slope = (up.energy_ev - down.energy_ev) / (2.0 * h);
            let got = g.gradient[dof / 3].to_array()[dof % 3];
            assert!(
                (slope - got).abs() < 2.0e-5,
                "{variant:?}: gradient {dof}: {got} analytic, {slope} by differences"
            );
            for other in 0..3 * case.molecule.atoms.len() {
                let of = |r: &pm6_rs::gradient::GradientResult| {
                    r.gradient[other / 3].to_array()[other % 3]
                };
                let curvature = (of(&up) - of(&down)) / (2.0 * h);
                assert!(
                    (curvature - hessian[(dof, other)]).abs() < 2.0e-4,
                    "{variant:?}: Hessian {dof},{other}: {} analytic, {curvature} by differences",
                    hessian[(dof, other)]
                );
            }
        }
    }
}

/// Divide-and-conquer adds the same number and the same forces.
#[test]
fn divide_and_conquer_has_it_too() {
    use pm6_rs::dc::{gradient::dc_gradient, DcOptions};
    let params = Pm6Parameters::standard().unwrap();
    let case = cases()
        .into_iter()
        .find(|c| c.name == "dipeptide_strand")
        .unwrap();
    let solve = |on| {
        dc_gradient(
            &case.molecule,
            &params,
            &options(on, Variant::Pm6),
            &DcOptions::default(),
        )
        .unwrap()
    };
    let (off, on) = (solve(false), solve(true));
    let added = on.scf.heat_of_formation_kcal - off.scf.heat_of_formation_kcal;
    assert!((added - (case.hof - case.hof_nomm)).abs() < 1.0e-6);
    for (a, want) in case.gradient.chunks(3).enumerate() {
        let d = (on.gradient[a] - off.gradient[a]).to_array();
        for (got, want) in d.iter().zip(want) {
            assert!((got * KCAL / BOHR - want).abs() < 2.0e-3);
        }
    }
}
