// SPDX-License-Identifier: GPL-3.0-or-later
//! Debug: energy-partition comparison for H2S vs MOPAC ENPART.

use pm6_rs::basis::Basis;
use pm6_rs::hamiltonian::build_core;
use pm6_rs::params::Pm6Parameters;
use pm6_rs::scf::{run_pm6, Pm6Options};
use pm6_rs::system::Molecule;

const H2S: &str = "3\nh2s\nS 0.0 0.0 0.103\nH 0.0 0.974 -0.823\nH 0.0 -0.974 -0.823\n";

#[test]
fn h2s_energy_partition() {
    let mol = Molecule::from_xyz_str(H2S, 0.0).unwrap();
    let params = Pm6Parameters::standard().unwrap();
    let opts = Pm6Options::default();
    let basis = Basis::build(&mol, &params).unwrap();
    let core = build_core(&mol, &basis, &params).unwrap();
    let r = run_pm6(&mol, &params, &opts).unwrap();
    let p = &r.density;

    // Resonance energy = Σ over inter-atomic off-diagonal blocks P_μν · H_core_μν.
    let mut resonance = 0.0;
    for a in 0..mol.atoms.len() {
        for b in 0..mol.atoms.len() {
            if a == b {
                continue;
            }
            let (oa, na) = (basis.atom_offset[a], basis.atom_norb[a]);
            let (ob, nb) = (basis.atom_offset[b], basis.atom_norb[b]);
            for i in 0..na {
                for j in 0..nb {
                    resonance += p[(oa + i, ob + j)] * core.h_core[(oa + i, ob + j)];
                }
            }
        }
    }
    println!("pm6-rs resonance energy   = {resonance:.4} eV   (MOPAC -19.0532)");
    println!("pm6-rs electronic energy  = {:.4} eV", r.electronic_ev);
    println!(
        "pm6-rs core-core energy   = {:.4} eV   (MOPAC 107.6243)",
        r.core_ev
    );
    println!(
        "pm6-rs HoF                = {:.5} kcal (MOPAC -1.6011)",
        r.heat_of_formation_kcal
    );

    // S d-orbital population (should be small but nonzero).
    let off_s = basis.atom_offset[0];
    let mut d_pop = 0.0;
    for k in 4..9 {
        d_pop += p[(off_s + k, off_s + k)];
    }
    println!("pm6-rs S d-population     = {d_pop:.4}");
}
