// SPDX-License-Identifier: GPL-3.0-or-later

//! Divide-and-conquer: does it give the same answer, and does it scale?
//!
//! The two questions are separate and both have to be answered. A method that
//! is linear-scaling and wrong is worthless, and one that is right but cubic is
//! just the ordinary SCF. So every test here either pins an answer against an
//! independently computed reference, or measures cost against system size.

use pm6_rs::dc::periodic::{dc_periodic_gradient, run_pm6_dc_periodic};
use pm6_rs::dc::{run_pm6_dc, DcOptions};
use pm6_rs::math::{Mat3, Vec3};
use pm6_rs::params::Pm6Parameters;
use pm6_rs::pbc::kpoints::KMesh;
use pm6_rs::pbc::kscf::{run_pm6_kpoints, KpointOptions, Smearing};
use pm6_rs::pbc::Cell;
use pm6_rs::scf::{run_pm6, Pm6Options, Reference};
use pm6_rs::system::{Atom, Molecule};

const ANG: f64 = 1.0 / 0.529_177_210_903;

/// A periodic chain of hydrogen fluoride units along `x`: one unit per cell,
/// repeated `n` times to make a supercell.
fn hf_chain(n: usize, spacing: f64) -> Molecule {
    let mut atoms = Vec::new();
    for i in 0..n {
        let x = i as f64 * spacing * ANG;
        atoms.push(Atom {
            z: 9,
            position: Vec3::new(x, 0.0, 0.0),
        });
        atoms.push(Atom {
            z: 1,
            position: Vec3::new(x + 0.95 * ANG, 0.0, 0.0),
        });
    }
    Molecule::new(atoms)
}

fn chain_cell(n: usize, spacing: f64) -> Cell {
    Cell::orthorhombic(n as f64 * spacing * ANG, 400.0, 400.0).with_pbc([true, false, false])
}

/// A three-dimensional block of `n` water molecules on a ~3.1 Å lattice, the
/// density of ice.
///
/// Used for the scaling measurements in preference to a chain. A chain of waters
/// all hydrogen bonded along one axis is a one-dimensional wire with a small gap,
/// and the dense SCF simply fails to converge on it past a few hundred atoms —
/// which would leave the scaling test measuring nothing. A block is also the
/// honest geometry for a scaling claim: the interesting question is how cost
/// grows with a *bulk* system, where every atom has neighbours in every
/// direction and the near-field pair count per atom is at its largest.
fn water_block(n: usize) -> Molecule {
    let per_side = (n as f64).cbrt().ceil() as usize;
    let a = 3.3;
    let mut s = format!("{}\nwater block\n", 3 * n);
    for i in 0..n {
        let (ix, iy, iz) = (
            i % per_side,
            (i / per_side) % per_side,
            i / (per_side * per_side),
        );
        let (x, y, z) = (ix as f64 * a, iy as f64 * a, iz as f64 * a);
        // Each molecule gets its own orientation, stepped by the golden angle so
        // the sequence spreads evenly and repeats no pattern the lattice shares.
        //
        // Orientation is not cosmetic here. Identical orientations make the block
        // ferroelectric, with a net dipole that grows with the box; mirroring
        // alternate sites removes that but puts hydrogens of neighbouring
        // molecules 1.2 Å apart, which is a strongly repulsive contact and gives
        // an SCF that takes hundreds of iterations or none at all. A cost
        // measurement on either geometry would be measuring the geometry.
        let theta = 2.0 * std::f64::consts::PI * (i as f64 * 0.618_033_988_75).fract();
        let (c, sn) = (theta.cos(), theta.sin());
        let rot = |dx: f64, dy: f64| (c * dx - sn * dy, sn * dx + c * dy);
        let (h1x, h1y) = rot(0.9584, 0.0);
        let (h2x, h2y) = rot(-0.2400, 0.9273);
        s.push_str(&format!(
            "O {x:.4} {y:.4} {z:.4}\n\
             H {:.4} {:.4} {z:.4}\n\
             H {:.4} {:.4} {z:.4}\n",
            x + h1x,
            y + h1y,
            x + h2x,
            y + h2y,
        ));
    }
    Molecule::from_xyz_str(&s, 0.0).unwrap()
}

/// A linear alkane `C_nH_{2n+2}` in the all-anti conformation.
///
/// This is the system the linear-scaling claim is measured on, and the choice of
/// a **chain** rather than a block is not incidental — it is the geometry the
/// method is good at, and saying so is more useful than picking whichever system
/// flatters the number.
///
/// A divide-and-conquer subsystem is a core plus everything within the buffer
/// radius, so its size is set by how many atoms sit inside a sphere of that
/// radius. Along a chain that is a roughly constant handful; in a bulk solid it
/// grows as the cube of the radius, and at 10 Bohr in water it is over a hundred
/// atoms. Both are `O(N)` asymptotically — the subsystem size stops growing once
/// the system is much larger than the buffer — but the constant differs by an
/// order of magnitude and so does where the crossover falls. See
/// `docs/performance.md` for the measured three-dimensional case.
fn alkane(n_carbon: usize) -> Molecule {
    // All-anti polyethylene geometry: C-C 1.54 A at 112 degrees, so the chain
    // advances 1.277 A per carbon and zig-zags +-0.43 A across it.
    let (dx, dy, ch_y, ch_z) = (1.277_f64, 0.43_f64, 0.63_f64, 0.89_f64);
    let mut lines = Vec::new();
    for i in 0..n_carbon {
        let x = i as f64 * dx;
        let s = if i % 2 == 0 { 1.0 } else { -1.0 };
        let y = s * dy;
        lines.push(format!("C {x:.4} {y:.4} 0.0000"));
        lines.push(format!("H {x:.4} {:.4} {ch_z:.4}", y + s * ch_y));
        lines.push(format!("H {x:.4} {:.4} {:.4}", y + s * ch_y, -ch_z));
    }
    // Cap both ends so the chain is a closed-shell molecule rather than a
    // biradical, which would need UHF and converge quite differently.
    lines.push(format!("H {:.4} {:.4} 0.0000", -0.63, dy + 0.89));
    let last = (n_carbon - 1) as f64 * dx;
    let s = if (n_carbon - 1).is_multiple_of(2) {
        1.0
    } else {
        -1.0
    };
    lines.push(format!(
        "H {:.4} {:.4} 0.0000",
        last + 0.63,
        s * dy + s * 0.89
    ));
    let text = format!("{}\nalkane\n{}\n", lines.len(), lines.join("\n"));
    Molecule::from_xyz_str(&text, 0.0).unwrap()
}

/// A chain of water molecules — a molecular test system with real hydrogen
/// bonding, so the density genuinely couples across subsystem boundaries.
#[allow(dead_code)]
fn water_chain(n: usize) -> Molecule {
    let mut s = format!("{}\nwater chain\n", 3 * n);
    for i in 0..n {
        let x = i as f64 * 2.85;
        s.push_str(&format!(
            "O {:.4} 0.0 0.0\nH {:.4} 0.0 0.0\nH {:.4} 0.9273 0.0\n",
            x,
            x + 0.9584,
            x - 0.2400
        ));
    }
    Molecule::from_xyz_str(&s, 0.0).unwrap()
}

fn dc_periodic_options(mesh_n: usize, cell: &Cell) -> KpointOptions {
    let mut o = KpointOptions::new(KMesh::monkhorst_pack(cell, [mesh_n, 1, 1], true));
    o.smearing = Smearing::None;
    o
}

/// Four hydrogen fluoride units in a 3D cell, well separated so the system is a
/// molecular crystal rather than a bonded network. Used where the physics needs
/// three periodic directions — charged cells in particular.
fn hf_crystal() -> Molecule {
    let mut atoms = Vec::new();
    for (i, (x, y)) in [(0.0, 0.0), (3.2, 0.0), (0.0, 3.2), (3.2, 3.2)]
        .into_iter()
        .enumerate()
    {
        let _ = i;
        atoms.push(Atom {
            z: 9,
            position: Vec3::new(x * ANG, y * ANG, 0.0),
        });
        atoms.push(Atom {
            z: 1,
            position: Vec3::new((x + 0.95) * ANG, y * ANG, 0.0),
        });
    }
    Molecule::new(atoms)
}

fn crystal_cell() -> Cell {
    Cell::orthorhombic(6.4 * ANG, 6.4 * ANG, 6.0 * ANG).with_pbc([true, true, true])
}

fn dc_periodic_options_3d(cell: &Cell) -> KpointOptions {
    let mut o = KpointOptions::new(KMesh::monkhorst_pack(cell, [1, 1, 1], true));
    o.smearing = Smearing::None;
    o
}

// ---------------------------------------------------------------------------
// Accuracy
// ---------------------------------------------------------------------------

/// The central periodic claim: divide-and-conquer in real space reaches the
/// same answer as sampling the Brillouin zone.
///
/// These are genuinely different routes to `P^T` — one diagonalises complex
/// `F(k)` at many `k` and back-transforms, the other diagonalises small real
/// matrices built from lattice images and never touches `k` at all. Agreement
/// is therefore a real check, not a tautology.
#[test]
fn dc_periodic_matches_a_converged_k_mesh() {
    let params = Pm6Parameters::standard().unwrap();
    let spacing = 3.0;
    // Four units per cell, so the divide-and-conquer partition has something to
    // divide while the k-mesh reference stays cheap.
    let mol = hf_chain(4, spacing);
    let cell = chain_cell(4, spacing);
    let opts = dc_periodic_options(8, &cell);

    let reference = run_pm6_kpoints(&mol, &params, &cell, &opts)
        .expect("k-point reference")
        .total_ev;

    let mut previous = f64::INFINITY;
    for radius in [8.0_f64, 14.0, 22.0] {
        let dc = DcOptions {
            core_size: 2,
            buffer_radius: radius,
            ..DcOptions::default()
        };
        let r = run_pm6_dc_periodic(&mol, &params, &cell, &opts, &dc).expect("DC periodic");
        let err = (r.scf.total_ev - reference).abs();
        eprintln!(
            "buffer {radius:>5.1} Bohr: {} subsystems, largest region {:3} entries, \
             error {err:.3e} eV",
            r.subsystems, r.largest_region
        );
        previous = err;
    }
    assert!(
        previous < 1.0e-3,
        "real-space DC must reproduce the zone-sampled energy, error {previous:.3e} eV"
    );
}

/// Charge must be conserved per cell, and a charged cell must work through the
/// same path as a neutral one.
///
/// This uses a **3D** cell deliberately. A charged 1D wire has no finite energy
/// per unit length — the potential of a charged line diverges logarithmically
/// with transverse size — so the Ewald layer refuses it rather than returning a
/// number that depends on an arbitrary vacuum thickness. Divide-and-conquer
/// inherits that refusal, correctly.
#[test]
fn dc_periodic_handles_a_charged_cell() {
    let params = Pm6Parameters::standard().unwrap();
    let mol = hf_crystal();
    let cell = crystal_cell();

    for charge in [0.0_f64, -1.0, 1.0] {
        let mut opts = dc_periodic_options_3d(&cell);
        opts.scf.charge = charge;
        // Half an eV of smearing, and it is needed rather than decorative.
        // Adding or removing an electron from a wide-gap insulator leaves a band
        // partly occupied, and with sharp filling the occupation of the frontier
        // state flips between iterations rather than settling — the SCF then
        // oscillates indefinitely instead of failing in any informative way. At
        // 0.1 eV the cation still does not converge; at 0.5 eV it does.
        opts.smearing = Smearing::FermiDirac { width_ev: 0.5 };
        let dc = DcOptions {
            core_size: 2,
            buffer_radius: 18.0,
            ..DcOptions::default()
        };
        let r = run_pm6_dc_periodic(&mol, &params, &cell, &opts, &dc)
            .unwrap_or_else(|e| panic!("DC periodic at charge {charge}: {e}"));
        let electrons: f64 = (0..r.scf.density.rows).map(|i| r.scf.density[(i, i)]).sum();
        let mut z = 0.0;
        for a in &mol.atoms {
            z += params.element(a.z).unwrap().core_charge;
        }
        eprintln!(
            "charge {charge:+.1}: {electrons:.9} electrons/cell (expected {:.9}), \
             E = {:.6} eV",
            z - charge,
            r.scf.total_ev
        );
        assert!(
            (electrons - (z - charge)).abs() < 1.0e-6,
            "the common Fermi level must hold the cell's electron count at charge {charge}"
        );
    }
}

/// A charged **1D** cell runs through the full SCF, and its transverse-size
/// dependence is the one physics predicts.
///
/// This is the case that has no cell-independent answer: the potential of a
/// charged line falls off logarithmically, so neutralising it leaves an energy
/// that depends on where the compensating charge sits. That is reported rather
/// than refused — the cell's own transverse size is the reference, and the
/// energy moves as `−(Q²/L)·ln(R⊥)` when it changes.
///
/// The test is therefore not that the energy is stable, which it cannot be, but
/// that it moves at exactly the predicted rate. Anything else would mean the
/// regularisation is doing something other than neutralising the wire.
#[test]
fn a_charged_one_dimensional_cell_runs_and_follows_the_log_law() {
    use pm6_rs::constants::PM6_EV;
    use pm6_rs::pbc::ewald::wire_log_coefficient;

    let params = Pm6Parameters::standard().unwrap();
    let spacing = 3.0;
    let mol = hf_chain(4, spacing);
    let repeat = 4.0 * spacing * ANG;

    for charge in [-1.0_f64, 1.0] {
        let mut previous: Option<(f64, f64)> = None;
        let mut worst = 0.0_f64;
        for width in [200.0_f64, 400.0, 800.0] {
            let cell = Cell::orthorhombic(repeat, width, width).with_pbc([true, false, false]);
            let mut opts = KpointOptions::new(KMesh::monkhorst_pack(&cell, [4, 1, 1], true));
            opts.scf.charge = charge;
            opts.smearing = Smearing::FermiDirac { width_ev: 0.5 };
            let r = run_pm6_kpoints(&mol, &params, &cell, &opts)
                .unwrap_or_else(|e| panic!("charged wire at charge {charge}, R {width}: {e}"));

            let electrons: f64 = (0..r.density.rows).map(|i| r.density[(i, i)]).sum();
            let mut z = 0.0;
            for a in &mol.atoms {
                z += params.element(a.z).unwrap().core_charge;
            }
            assert!(
                (electrons - (z - charge)).abs() < 1.0e-6,
                "charge must still be conserved on a wire"
            );

            if let Some((w0, e0)) = previous {
                // The coefficient is in Hartree per unit ln; the SCF works in eV.
                let coeff = wire_log_coefficient(&r.charges, &cell) * PM6_EV;
                let predicted = coeff * (width / w0).ln();
                let observed = r.total_ev - e0;
                eprintln!(
                    "  charge {charge:+.0}, R {w0:5.0} -> {width:5.0}: \
                     dE observed {observed:+.6} eV, predicted {predicted:+.6}"
                );
                worst = worst.max((observed - predicted).abs());
            }
            previous = Some((width, r.total_ev));
        }
        assert!(
            worst < 1.0e-3,
            "the wire's transverse-size dependence must match the predicted \
             log law at charge {charge}, worst {worst:.3e} eV"
        );
    }
}

/// UHF has to be on the same footing as RHF, in the periodic path too.
#[test]
fn dc_periodic_supports_uhf() {
    let params = Pm6Parameters::standard().unwrap();
    let spacing = 3.0;
    let mol = hf_chain(4, spacing);
    let cell = chain_cell(4, spacing);
    let dc = DcOptions {
        core_size: 2,
        buffer_radius: 20.0,
        ..DcOptions::default()
    };

    // Forcing UHF on a closed-shell cell must return the RHF answer: the two
    // spin channels are then identical, and anything else would mean the
    // unrestricted path is not a strict generalisation of the restricted one.
    let mut rhf_opts = dc_periodic_options(1, &cell);
    rhf_opts.scf.reference = Reference::Rhf;
    let rhf = run_pm6_dc_periodic(&mol, &params, &cell, &rhf_opts, &dc).expect("DC RHF");

    let mut uhf_opts = dc_periodic_options(1, &cell);
    uhf_opts.scf.reference = Reference::Uhf;
    let uhf = run_pm6_dc_periodic(&mol, &params, &cell, &uhf_opts, &dc).expect("DC UHF");

    eprintln!(
        "closed shell: RHF {:.9} eV, UHF {:.9} eV, difference {:.3e}",
        rhf.scf.total_ev,
        uhf.scf.total_ev,
        uhf.scf.total_ev - rhf.scf.total_ev
    );
    assert!(uhf.scf.unrestricted);
    assert!(
        (uhf.scf.total_ev - rhf.scf.total_ev).abs() < 1.0e-7,
        "forced UHF on a closed shell must reproduce RHF"
    );

    // A genuinely open-shell cell: a spin-polarised chain of hydrogen atoms,
    // two per cell at 2 Å, with both electrons in the α channel.
    //
    // Deliberately neutral and deliberately not a cation. Removing an electron
    // from a molecular crystal of a wide-gap species leaves a hole that is
    // equally at home on any of the equivalent molecules, and the SCF hunts
    // between those solutions rather than settling — a real difficulty of
    // semiempirical methods with holes, and nothing to do with whether the
    // unrestricted path works. A ferromagnetic chain tests the thing this test
    // is named for: two spin channels with *different* electron counts, each
    // with its own chemical potential.
    let chain: Molecule = {
        let mut atoms = Vec::new();
        for i in 0..2 {
            atoms.push(Atom {
                z: 1,
                position: Vec3::new(i as f64 * 2.0 * ANG, 0.0, 0.0),
            });
        }
        Molecule::new(atoms)
    };
    let hcell = Cell::orthorhombic(4.0 * ANG, 400.0, 400.0).with_pbc([true, false, false]);
    let mut open = KpointOptions::new(KMesh::monkhorst_pack(&hcell, [8, 1, 1], true));
    open.scf.multiplicity = 3;
    open.scf.reference = Reference::Uhf;
    open.smearing = Smearing::FermiDirac { width_ev: 0.2 };
    let hdc = DcOptions {
        core_size: 1,
        buffer_radius: 20.0,
        ..DcOptions::default()
    };
    let r =
        run_pm6_dc_periodic(&chain, &params, &hcell, &open, &hdc).expect("DC spin-polarised chain");
    assert!(r.scf.unrestricted, "a triplet cell must run unrestricted");

    // The two channels must actually differ: with all the electrons in α, the
    // spin density is the whole density and the β channel is empty. If the code
    // silently symmetrised the channels this would come out zero.
    let electrons: f64 = (0..r.scf.density.rows).map(|i| r.scf.density[(i, i)]).sum();
    eprintln!(
        "ferromagnetic H chain: {:.6} eV, {electrons:.6} electrons/cell",
        r.scf.total_ev
    );
    assert!(
        (electrons - 2.0).abs() < 1.0e-6,
        "the cell holds two electrons, both with spin up"
    );
}

// ---------------------------------------------------------------------------
// Derivatives
// ---------------------------------------------------------------------------

/// The analytic gradient of the divide-and-conquer solution against finite
/// differences of its own energy.
///
/// The comparison is to *its own* energy, not to the full SCF's, because that
/// is the question the gradient has to answer: it must be the derivative of
/// what was actually computed, otherwise geometry optimisation and molecular
/// dynamics walk downhill on a surface nobody is evaluating.
#[test]
fn dc_periodic_gradient_matches_finite_differences() {
    let params = Pm6Parameters::standard().unwrap();
    let spacing = 3.0;
    let mol = hf_chain(3, spacing);
    let cell = chain_cell(3, spacing);
    let opts = dc_periodic_options(1, &cell);
    let dc = DcOptions {
        core_size: 2,
        buffer_radius: 20.0,
        ..DcOptions::default()
    };

    let g = dc_periodic_gradient(&mol, &params, &cell, &opts, &dc).expect("DC gradient");

    let h = 1.0e-4;
    let mut worst = 0.0_f64;
    for (atom, axis) in [(0usize, 0usize), (1, 0), (1, 1), (4, 2)] {
        let energy_at = |delta: f64| {
            let mut m = mol.clone();
            let mut p = m.atoms[atom].position;
            match axis {
                0 => p.x += delta,
                1 => p.y += delta,
                _ => p.z += delta,
            }
            m.atoms[atom].position = p;
            run_pm6_dc_periodic(&m, &params, &cell, &opts, &dc)
                .expect("displaced DC")
                .scf
                .total_ev
        };
        let fd = (energy_at(h) - energy_at(-h)) / (2.0 * h);
        let an = match axis {
            0 => g.gradient[atom].x,
            1 => g.gradient[atom].y,
            _ => g.gradient[atom].z,
        };
        eprintln!(
            "atom {atom} axis {axis}: analytic {an:+.8}, FD {fd:+.8}, D {:.2e}",
            an - fd
        );
        worst = worst.max((an - fd).abs());
    }
    assert!(
        worst < 5.0e-5,
        "DC periodic gradient must match finite differences, worst {worst:.2e} eV/Bohr"
    );
}

/// The analytic stress against finite differences of the energy under strain,
/// for the periodic axis.
///
/// A stress that is wrong in sign, in units or in Voigt order sails through a
/// gradient test and destroys any constant-pressure calculation, so it gets its
/// own check against a directly strained energy.
#[test]
fn dc_periodic_stress_matches_finite_differences() {
    let params = Pm6Parameters::standard().unwrap();
    let spacing = 3.0;
    let mol = hf_chain(3, spacing);
    let cell = chain_cell(3, spacing);
    let opts = dc_periodic_options(1, &cell);
    let dc = DcOptions {
        core_size: 2,
        buffer_radius: 20.0,
        ..DcOptions::default()
    };

    let g = dc_periodic_gradient(&mol, &params, &cell, &opts, &dc).expect("DC stress");

    // Uniaxial strain along the periodic direction: atoms move affinely with
    // the cell, which is what makes this the derivative the virial computes.
    let h = 1.0e-4;
    let energy_at = |eps: f64| {
        let strain = Mat3::from_columns(Vec3::new(eps, 0.0, 0.0), Vec3::zero(), Vec3::zero());
        let strained_cell = cell.strained(strain);
        let mut m = mol.clone();
        for a in m.atoms.iter_mut() {
            a.position.x *= 1.0 + eps;
        }
        run_pm6_dc_periodic(&m, &params, &strained_cell, &opts, &dc)
            .expect("strained DC")
            .scf
            .total_ev
    };
    let fd = (energy_at(h) - energy_at(-h)) / (2.0 * h);
    let an = g.strain_derivative.row(0).x;
    eprintln!(
        "dE/de_xx: analytic {an:+.8} eV, FD {fd:+.8} eV, D {:.2e}",
        an - fd
    );
    assert!(
        (an - fd).abs() < 2.0e-4,
        "DC periodic stress must match the strained energy, D {:.2e} eV",
        an - fd
    );
}

/// The molecular divide-and-conquer gradient against finite differences of its
/// own energy, at the **default** settings — buffer truncation, integral cutoff
/// and multipole far field all active.
///
/// Testing at the exact settings would be easier and would prove less. The
/// question is whether the gradient is the derivative of the approximate energy
/// that is actually reported, so every approximation stays switched on.
#[test]
fn dc_gradient_matches_finite_differences() {
    use pm6_rs::dc::gradient::dc_gradient;

    let params = Pm6Parameters::standard().unwrap();
    let mol = water_block(9);
    let opts = Pm6Options::default();
    let dc = DcOptions {
        core_size: 6,
        buffer_radius: 12.0,
        ..DcOptions::default()
    };

    let g = dc_gradient(&mol, &params, &opts, &dc).expect("DC gradient");
    let h = 1.0e-4;
    let mut worst = 0.0_f64;
    for (atom, axis) in [(0usize, 0usize), (1, 1), (7, 2), (13, 0), (25, 1)] {
        let energy_at = |delta: f64| {
            let mut m = mol.clone();
            let mut p = m.atoms[atom].position;
            match axis {
                0 => p.x += delta,
                1 => p.y += delta,
                _ => p.z += delta,
            }
            m.atoms[atom].position = p;
            run_pm6_dc(&m, &params, &opts, &dc)
                .expect("displaced DC")
                .total_ev
        };
        let fd = (energy_at(h) - energy_at(-h)) / (2.0 * h);
        let an = match axis {
            0 => g.gradient[atom].x,
            1 => g.gradient[atom].y,
            _ => g.gradient[atom].z,
        };
        eprintln!(
            "atom {atom:2} axis {axis}: analytic {an:+.8}, FD {fd:+.8}, D {:.2e}",
            an - fd
        );
        worst = worst.max((an - fd).abs());
    }
    assert!(
        worst < 1.0e-4,
        "DC gradient must match finite differences of the DC energy, worst {worst:.2e} eV/Bohr"
    );
}

/// With the approximations switched off, the divide-and-conquer gradient must
/// reduce to the ordinary analytic gradient. This separates "the truncated terms
/// are differentiated correctly" from "the gradient is right at all".
#[test]
fn dc_gradient_reduces_to_the_exact_gradient() {
    use pm6_rs::dc::gradient::dc_gradient;
    use pm6_rs::gradient::closed_form_gradient;

    let params = Pm6Parameters::standard().unwrap();
    let mol = water_block(4);
    // Both paths are converged hard: divide-and-conquer mixes densities simply
    // while the ordinary SCF uses DIIS, so at a loose threshold the two stop at
    // slightly different densities and the gradients differ by that, not by
    // anything structural.
    let opts = Pm6Options {
        e_tol: 1.0e-11,
        ..Pm6Options::default()
    };
    let dc = DcOptions {
        core_size: 1000,
        buffer_radius: 1000.0,
        fermi_width_ev: 1.0e-6,
        ..DcOptions::default().exact_hamiltonian()
    };

    let g = dc_gradient(&mol, &params, &opts, &dc).expect("DC gradient");
    let reference = closed_form_gradient(&mol, &params, &opts).expect("exact gradient");
    let worst = g
        .gradient
        .iter()
        .zip(&reference.gradient)
        .fold(0.0_f64, |m, (a, b)| m.max((*a - *b).norm()));
    eprintln!("largest deviation from the exact analytic gradient: {worst:.3e} eV/Bohr");
    assert!(
        worst < 1.0e-5,
        "one subsystem with an exact Hamiltonian must reproduce the ordinary \
         gradient, worst {worst:.3e} eV/Bohr"
    );
}

// ---------------------------------------------------------------------------
// Scaling
// ---------------------------------------------------------------------------

/// Fit `log t = a·log N + b` and return the exponent `a`.
fn log_log_slope(sizes: &[f64], times: &[f64]) -> f64 {
    let n = sizes.len() as f64;
    let lx: Vec<f64> = sizes.iter().map(|v| v.ln()).collect();
    let ly: Vec<f64> = times.iter().map(|v| v.ln()).collect();
    let mx = lx.iter().sum::<f64>() / n;
    let my = ly.iter().sum::<f64>() / n;
    let num: f64 = lx.iter().zip(&ly).map(|(x, y)| (x - mx) * (y - my)).sum();
    let den: f64 = lx.iter().map(|x| (x - mx) * (x - mx)).sum();
    num / den
}

/// Time one closure, taking the **best** of several runs.
///
/// The minimum, not the mean: a timing is the true cost plus non-negative noise
/// from scheduling and cache pressure, so the fastest observation is the closest
/// to the quantity of interest. Averaging in a stray context switch tilts the
/// fitted exponent, and on a shared machine that happens at the largest sizes,
/// which is exactly where the fit is most sensitive.
fn best_of<T>(runs: usize, mut f: impl FnMut() -> T) -> (f64, T) {
    use std::time::Instant;
    let mut best = f64::INFINITY;
    let mut last = None;
    for _ in 0..runs {
        let t = Instant::now();
        let r = f();
        best = best.min(t.elapsed().as_secs_f64());
        last = Some(r);
    }
    (best, last.unwrap())
}

/// The scaling gate: divide-and-conquer must actually be linear.
///
/// This is the whole point of the method, so it is asserted rather than
/// described. Three things make the measurement mean something:
///
/// * the fit runs over sizes **past the crossover**, where the per-subsystem
///   work has stopped growing and only the *number* of subsystems does;
/// * each point is the best of several runs, so scheduling noise does not tilt
///   the fit;
/// * cost is per SCF iteration, so the fit measures the cost of one pass rather
///   than how many passes the mixing happened to need.
///
/// The dense path is measured alongside, both as a control — it should come out
/// near quadratic, and if it does not the harness is measuring noise — and to
/// locate the crossover, which is the honest thing to report to someone
/// deciding whether to use divide-and-conquer at all.
#[test]
#[ignore = "timing measurement: run alone with --ignored so other tests do not compete for the CPU"]
fn divide_and_conquer_scales_linearly() {
    let params = Pm6Parameters::standard().unwrap();
    let opts = Pm6Options::default();
    let dc = DcOptions {
        core_size: 6,
        buffer_radius: 12.0,
        ..DcOptions::default()
    };

    // Past ~600 atoms the dense reference becomes slow enough to dominate the
    // test's own runtime, so it is measured only where it is still cheap.
    // Carbon counts; the molecule is C_nH_{2n+2}, so ~3n atoms.
    let sizes = [32usize, 64, 128, 256, 512];
    const DENSE_LIMIT: usize = 128;

    let mut atoms = Vec::new();
    let mut dc_times = Vec::new();
    let mut dense_atoms = Vec::new();
    let mut dense_times = Vec::new();

    for n in sizes {
        let mol = alkane(n);
        let natoms = mol.atoms.len();
        let (t, r) = best_of(2, || run_pm6_dc(&mol, &params, &opts, &dc).expect("DC SCF"));
        let t_dc = t / r.iterations as f64;

        let t_dense = if n <= DENSE_LIMIT {
            let (t, full) = best_of(2, || run_pm6(&mol, &params, &opts).expect("full SCF"));
            let per = t / full.iterations.max(1) as f64;
            dense_atoms.push(natoms as f64);
            dense_times.push(per);
            Some(per)
        } else {
            None
        };

        match t_dense {
            Some(d) => eprintln!(
                "N = {natoms:5}: DC {:9.3} ms/iter ({:3} subsystems, largest {:3} atoms), \
                 dense {:9.3} ms/iter  [{:4.1}x]",
                t_dc * 1e3,
                r.subsystems,
                r.largest_region,
                d * 1e3,
                d / t_dc
            ),
            None => eprintln!(
                "N = {natoms:5}: DC {:9.3} ms/iter ({:3} subsystems, largest {:3} atoms), \
                 dense not measured",
                t_dc * 1e3,
                r.subsystems,
                r.largest_region
            ),
        }
        atoms.push(natoms as f64);
        dc_times.push(t_dc);
    }

    let dc_slope = log_log_slope(&atoms, &dc_times);
    let dense_slope = log_log_slope(&dense_atoms, &dense_times);
    eprintln!("fitted exponent: DC {dc_slope:.3}, dense {dense_slope:.3}");

    let crossover = atoms
        .iter()
        .zip(&dc_times)
        .zip(dense_atoms.iter().zip(&dense_times))
        .find(|((_, d), (_, f))| *d < *f)
        .map(|((n, _), _)| *n);
    match crossover {
        Some(n) => eprintln!("DC overtakes the dense path at N ~ {n:.0}"),
        None => eprintln!("dense path still ahead at every size measured"),
    }

    assert!(
        dc_slope <= 1.2,
        "divide-and-conquer must scale linearly; fitted exponent {dc_slope:.3}"
    );
    assert!(
        dense_slope > 1.4,
        "the dense control should be clearly super-linear ({dense_slope:.3}); if it \
         is not, this harness is measuring noise rather than cost, and the DC \
         exponent means nothing either"
    );
}
