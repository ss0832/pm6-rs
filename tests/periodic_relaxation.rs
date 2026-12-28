// SPDX-License-Identifier: GPL-3.0-or-later

//! Relaxing a periodic cell: ions, lattice, and the two together.
//!
//! Until 0.2.6 the crate could compute an analytic stress and could not use it — every
//! surface refused a periodic relaxation and pointed at ASE's `FrechetCellFilter`. These
//! check the new path against things that do not depend on it:
//!
//! * a relaxation lowers the energy and drives its own convergence criterion to zero, which
//!   is a statement about the optimizer and the gradient agreeing;
//! * an ion-only relaxation leaves the lattice exactly where it was, and a cell mask leaves
//!   the masked components exactly where they were — both exact, not approximate;
//! * polyethylene's `c` axis lands where the README's ASE route puts it, which is the same
//!   physics reached through code this file does not touch.

use pm6_rs::params::Pm6Parameters;
use pm6_rs::pbc::kscf::KpointOptions;
use pm6_rs::pbc::relax::{relax_periodic, RelaxMode, RelaxOptions};
use pm6_rs::pbc::{Cell, KMesh};
use pm6_rs::system::Molecule;

/// One C2H4 unit per cell, periodic along z only — the README's example system.
fn polyethylene(c_angstrom: f64) -> (Molecule, Cell) {
    let xyz = "6\npolyethylene\n\
               C  0.000  0.635  0.000\n\
               C  0.000 -0.635  1.275\n\
               H  0.876  1.235  0.000\n\
               H -0.876  1.235  0.000\n\
               H  0.876 -1.235  1.275\n\
               H -0.876 -1.235  1.275\n";
    let ang = 1.0 / pm6_rs::constants::PM6_A0;
    let cell =
        Cell::orthorhombic(20.0 * ang, 20.0 * ang, c_angstrom * ang).with_pbc([false, false, true]);
    (Molecule::from_xyz_str(xyz, 0.0).unwrap(), cell)
}

fn options(cell: &Cell) -> KpointOptions {
    // 8 x 2.55 A = 38.5 Bohr, past the 30 Bohr integral cutoff.
    KpointOptions::new(KMesh::monkhorst_pack(cell, [1, 1, 10], true))
}

#[test]
fn relaxing_the_ions_lowers_the_energy_and_leaves_the_lattice_alone() {
    let params = Pm6Parameters::standard().unwrap();
    let (mol, cell) = polyethylene(2.55);
    let out = relax_periodic(
        &mol,
        &params,
        &cell,
        &options(&cell),
        &RelaxOptions::default(),
    )
    .unwrap();

    eprintln!(
        "  ions: converged={} in {} steps, |F|max {:.2e} eV/Bohr",
        out.converged, out.iterations, out.max_force
    );
    assert!(out.converged, "the ion relaxation did not converge");
    assert!(
        out.trajectory.last().unwrap().energy_ev < out.trajectory[0].energy_ev,
        "the relaxation did not lower the energy"
    );
    // Exactly, not approximately: `RelaxMode::Ions` masks every strain component off, so the
    // lattice vectors are the ones passed in and not a strained copy that happens to be close.
    for i in 0..3 {
        for j in 0..3 {
            assert_eq!(
                out.cell.vectors.col[j].get(i),
                cell.vectors.col[j].get(i),
                "the lattice moved during an ion-only relaxation"
            );
        }
    }
    assert!(
        !out.cutoff_shell_crossed,
        "a fixed cell cannot cross a shell"
    );
}

#[test]
fn a_cell_mask_holds_the_components_it_masks() {
    let params = Pm6Parameters::standard().unwrap();
    let (mol, cell) = polyethylene(2.55);
    let out = relax_periodic(
        &mol,
        &params,
        &cell,
        &options(&cell),
        &RelaxOptions {
            mode: RelaxMode::All,
            // The c axis alone, as the README's `FrechetCellFilter(mask=[0,0,1,0,0,0])` does.
            cell_mask: [false, false, true, false, false, false],
            ..RelaxOptions::default()
        },
    )
    .unwrap();

    let a0 = cell.vectors;
    let a1 = out.cell.vectors;
    assert_eq!(
        a1.col[0].x, a0.col[0].x,
        "the a axis moved under a c-only mask"
    );
    assert_eq!(
        a1.col[1].y, a0.col[1].y,
        "the b axis moved under a c-only mask"
    );
    assert!(
        (a1.col[2].z - a0.col[2].z).abs() > 1.0e-6,
        "the c axis did not move at all, so the mask let nothing through"
    );

    // The README reports 2.529 A for the same system through ASE's FrechetCellFilter at
    // fmax = 0.05, and the experimental polyethylene c axis is 2.53 A. This route is tighter
    // (it converges the stress too), so it need only land in the same place.
    let c = a1.col[2].z * pm6_rs::constants::PM6_A0;
    eprintln!(
        "  c = {c:.4} A (ASE route reports 2.529, experiment 2.53), stress {:.2e} eV/Bohr^3, \
         converged={} in {} steps",
        out.max_stress, out.converged, out.iterations
    );
    assert!(
        (c - 2.53).abs() < 0.03,
        "the relaxed c axis is {c:.4} A, nowhere near the 2.53 A both the ASE route and \
         experiment give"
    );
    assert!(out.converged, "the cell relaxation did not converge");
}

#[test]
fn relaxing_from_a_stretched_cell_arrives_at_the_same_place() {
    // The optimizer's own consistency: two different starting lattices, one minimum. If the
    // strain parametrization were wrong, or the stress had the wrong sign or scale, these
    // would land apart -- or the stretched one would walk away.
    let params = Pm6Parameters::standard().unwrap();
    let mut relaxed = Vec::new();
    for start in [2.45_f64, 2.65] {
        let (mol, cell) = polyethylene(start);
        let out = relax_periodic(
            &mol,
            &params,
            &cell,
            &options(&cell),
            &RelaxOptions {
                mode: RelaxMode::All,
                cell_mask: [false, false, true, false, false, false],
                ..RelaxOptions::default()
            },
        )
        .unwrap();
        let c = out.cell.vectors.col[2].z * pm6_rs::constants::PM6_A0;
        eprintln!("  from {start:.2} A -> {c:.4} A ({} steps)", out.iterations);
        relaxed.push(c);
    }
    let spread = (relaxed[0] - relaxed[1]).abs();
    assert!(
        spread < 5.0e-3,
        "relaxing from 2.45 and 2.65 A gave {:.4} and {:.4} A, {spread:.1e} apart",
        relaxed[0],
        relaxed[1]
    );
}

#[test]
fn a_molecule_is_refused() {
    let params = Pm6Parameters::standard().unwrap();
    let (mol, cell) = polyethylene(2.55);
    let isolated = cell.with_pbc([false, false, false]);
    let err = relax_periodic(
        &mol,
        &params,
        &isolated,
        &options(&cell),
        &RelaxOptions::default(),
    )
    .unwrap_err()
    .to_string();
    assert!(
        err.contains("periodic direction"),
        "unexpected refusal: {err}"
    );
}
