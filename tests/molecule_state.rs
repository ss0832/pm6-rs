// SPDX-License-Identifier: GPL-3.0-or-later

//! A charge and a multiplicity set on the molecule hold in every calculation, as those of the
//! options do. Divide-and-conquer, the periodic code and the unrestricted Hessian once read the
//! options alone and answered for the neutral singlet.

use pm6_rs::dc::gradient::dc_gradient;
use pm6_rs::dc::{run_pm6_dc, DcOptions};
use pm6_rs::hessian::{analytic_hessian, vibrational_analysis};
use pm6_rs::pbc::kgradient::kpoint_gradient;
use pm6_rs::pbc::kscf::{run_pm6_kpoints, KpointOptions};
use pm6_rs::pbc::scf::{run_pm6_periodic, PeriodicOptions};
use pm6_rs::pbc::{Cell, KMesh};
use pm6_rs::{run_pm6, Molecule, Pm6Options, Pm6Parameters};

#[test]
fn the_state_of_the_molecule_is_that_of_the_calculation() {
    let params = Pm6Parameters::standard().unwrap();
    let water = "3\n\nO 0 0 0\nH 0.96 0 0\nH -0.24 0.93 0\n";
    let methylene = "3\n\nC 0 0 0\nH 1.0 0 0.3\nH -1.0 0 0.35\n";
    let cell = Cell::orthorhombic(60.0, 60.0, 60.0);
    for (xyz, charge, multiplicity) in [(water, 1.0, 2), (methylene, 0.0, 3)] {
        let plain = Molecule::from_xyz_str(xyz, 0.0).unwrap();
        let state = plain
            .clone()
            .with_charge(charge)
            .with_multiplicity(multiplicity);
        let set = Pm6Options {
            charge,
            multiplicity,
            ..Default::default()
        };
        let results = |mol: &Molecule, scf: &Pm6Options| -> Vec<f64> {
            let dc = DcOptions::default();
            let mut k = KpointOptions::new(KMesh::gamma());
            k.scf = scf.clone();
            let gamma = PeriodicOptions {
                scf: scf.clone(),
                ..Default::default()
            };
            vec![
                run_pm6(mol, &params, scf).unwrap().total_ev,
                run_pm6_dc(mol, &params, scf, &dc).unwrap().total_ev,
                dc_gradient(mol, &params, scf, &dc).unwrap().scf.total_ev,
                run_pm6_kpoints(mol, &params, &cell, &k).unwrap().total_ev,
                kpoint_gradient(mol, &params, &cell, &k)
                    .unwrap()
                    .scf
                    .total_ev,
                run_pm6_periodic(mol, &params, &cell, &gamma)
                    .unwrap()
                    .total_ev,
                analytic_hessian(mol, &params, scf, 1e-3).unwrap()[(0, 0)],
                vibrational_analysis(mol, &params, scf, 1e-3)
                    .unwrap()
                    .vibrational_frequencies_cm()[2],
            ]
        };
        let (on_molecule, in_options) = (
            results(&state, &Pm6Options::default()),
            results(&plain, &set),
        );
        for (i, (a, b)) in on_molecule.iter().zip(&in_options).enumerate() {
            assert!((a - b).abs() < 1.0e-6, "{i}: {a} and {b}");
        }
    }
}
