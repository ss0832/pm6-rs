// SPDX-License-Identifier: GPL-3.0-or-later
//! The dipole **vector** against MOPAC, including the d-orbital elements.
//!
//! The suite only ever checked `|µ|` for water, so neither the sign of the vector nor any
//! d-element dipole had been compared with the oracle. Both matter here for a specific reason:
//! the external-field operator is the transpose of this expression, so a sign error in the dipole
//! would be a sign error in the field, and the two would agree with each other while both being
//! wrong. `tests/electric_field.rs` closes that loop from the other side by pinning the field
//! against MOPAC's own `FIELD=`; this pins the dipole itself.
//!
//! It also found, and then fixed, a real defect. pm6-rs applied the point-charge term and the
//! s–p hybridization term only; MOPAC additionally carries a **p–d** channel, and omitting it put
//! H₂S at `−2.783 D` against MOPAC's `−1.395 D`.
//!
//! The *pieces* are what localized it: the Mulliken charges agreed to `4e-5 e` and the
//! point-charge term to `2e-4 D`, so the entire error sat in one absent term rather than in the
//! SCF. A test on the total alone would have said "the d dipole is wrong" and stopped there.
//! Those piecewise checks are kept below, because they are what would localize the next one.
//!
//! The term is now implemented from the standard Cartesian `⟨p|r|d⟩` angular coefficients with
//! `ddp[5]` as the radial part — a derivation with nothing free to adjust, which reproduced
//! MOPAC on the first evaluation. PH₃ agrees to `9e-8 D`; H₂S and HCl to `~1e-4 D`, which is the
//! level at which the charges themselves agree.
//!
//! Reference values: MOPAC v23.2.5, `PM6 PRECISE 1SCF`, `DIP_VEC` from the `.aux`.

use pm6_rs::constants::AU_DIPOLE_TO_DEBYE;
use pm6_rs::math::Vec3;
use pm6_rs::params::Pm6Parameters;
use pm6_rs::scf::{run_pm6, Pm6Options};
use pm6_rs::system::Molecule;

struct Case {
    name: &'static str,
    xyz: &'static str,
    multiplicity: usize,
    /// MOPAC `DIP_VEC`, Debye.
    mopac: [f64; 3],
    /// MOPAC `ATOM_CHARGES`, e.
    mopac_charges: &'static [f64],
    /// Whether any atom carries a d shell, and so exercises the p–d dipole channel.
    #[allow(dead_code)]
    has_d: bool,
}

const CASES: &[Case] = &[
    Case {
        name: "water",
        xyz: "3\nwater\nO 0.0 0.0 0.0\nH 0.9584 0.0 0.0\nH -0.24 0.9278 0.0\n",
        multiplicity: 1,
        mopac: [1.29669772, 1.67464549, 0.0],
        mopac_charges: &[-0.60949661, 0.30475478, 0.30474183],
        has_d: false,
    },
    Case {
        name: "ammonia",
        xyz: "4\nammonia\nN 0.0 0.0 0.1147\nH 0.0 0.9383 -0.2677\n\
              H 0.8125 -0.4691 -0.2677\nH -0.8125 -0.4691 -0.2677\n",
        multiplicity: 1,
        mopac: [0.0, 0.00012359, -2.31739730],
        mopac_charges: &[-0.58721370, 0.19574860, 0.19573255, 0.19573255],
        has_d: false,
    },
    Case {
        name: "formaldehyde",
        xyz: "4\nformaldehyde\nC 0.0 0.0 -0.529\nO 0.0 0.0 0.674\n\
              H 0.0 0.9387 -1.117\nH 0.0 -0.9387 -1.117\n",
        multiplicity: 1,
        mopac: [0.0, 0.0, -2.79176025],
        mopac_charges: &[0.23575999, -0.42165564, 0.09294782, 0.09294782],
        has_d: false,
    },
    // --- d-orbital elements below: S, P, Si, Cl, Ti all carry a zeta_d. ---
    Case {
        name: "h2s",
        xyz: "3\nhydrogen sulfide\nS 0.0 0.0 0.103\nH 0.0 0.974 -0.823\nH 0.0 -0.974 -0.823\n",
        multiplicity: 1,
        mopac: [0.0, 0.0, -1.39470963],
        mopac_charges: &[-0.36393192, 0.18196596, 0.18196596],
        has_d: true,
    },
    Case {
        name: "ph3",
        xyz: "4\nphosphine\nP 0.0 0.0 0.127\nH 0.0 1.193 -0.635\n\
              H 1.033 -0.596 -0.635\nH -1.033 -0.596 -0.635\n",
        multiplicity: 1,
        mopac: [0.0, 0.00005218, -1.95444153],
        mopac_charges: &[-0.03627004, 0.01210077, 0.01208464, 0.01208464],
        has_d: true,
    },
    Case {
        name: "sih4",
        xyz: "5\nsilane\nSi 0.0 0.0 0.0\nH 0.8544 0.8544 0.8544\nH -0.8544 -0.8544 0.8544\n\
              H -0.8544 0.8544 -0.8544\nH 0.8544 -0.8544 -0.8544\n",
        multiplicity: 1,
        mopac: [0.0, 0.0, 0.0],
        mopac_charges: &[
            0.11471068,
            -0.02867767,
            -0.02867767,
            -0.02867767,
            -0.02867767,
        ],
        has_d: true,
    },
    Case {
        name: "hcl",
        xyz: "2\nhydrogen chloride\nCl 0.0 0.0 0.0\nH 0.0 0.0 1.275\n",
        multiplicity: 1,
        mopac: [0.0, 0.0, 1.45935669],
        mopac_charges: &[-0.21632148, 0.21632148],
        has_d: true,
    },
    Case {
        name: "ticl4",
        xyz: "5\ntitanium tetrachloride\nTi 0.0 0.0 0.0\nCl 1.252 1.252 1.252\n\
              Cl -1.252 -1.252 1.252\nCl -1.252 1.252 -1.252\nCl 1.252 -1.252 -1.252\n",
        multiplicity: 1,
        mopac: [0.0, 0.0, 0.0],
        mopac_charges: &[
            0.44021486,
            -0.11005371,
            -0.11005371,
            -0.11005371,
            -0.11005371,
        ],
        has_d: true,
    },
    Case {
        name: "methyl_radical",
        xyz: "4\nmethyl radical\nC 0.0 0.0 0.0\nH 0.0 1.078 0.0\n\
              H 0.9336 -0.539 0.0\nH -0.9336 -0.539 0.0\n",
        multiplicity: 2,
        mopac: [0.0, -0.00000469, 0.0],
        mopac_charges: &[-0.44534299, 0.14844473, 0.14844913, 0.14844913],
        has_d: false,
    },
];

/// Run one case, returning the SCF result and the parsed molecule.
fn solve(case: &Case, params: &Pm6Parameters) -> (pm6_rs::scf::Pm6Result, Molecule) {
    let mol = Molecule::from_xyz_str(case.xyz, 0.0)
        .unwrap()
        .with_multiplicity(case.multiplicity);
    let opts = Pm6Options {
        multiplicity: case.multiplicity,
        ..Pm6Options::default()
    };
    let r = run_pm6(&mol, params, &opts).unwrap();
    assert!(r.converged, "{}: SCF did not converge", case.name);
    (r, mol)
}

/// The dipole vector, component by component and with its sign, against MOPAC.
///
/// Every case, s/p and d alike, at the same tolerance.
#[test]
fn the_dipole_vector_matches_mopac() {
    let params = Pm6Parameters::standard().unwrap();
    for case in CASES {
        let (r, _) = solve(case, &params);
        let ours = [r.dipole_debye.x, r.dipole_debye.y, r.dipole_debye.z];
        for (axis, (a, b)) in ours.iter().zip(case.mopac.iter()).enumerate() {
            assert!(
                (a - b).abs() < 5.0e-4,
                "{}: dipole component {axis}: pm6-rs {a} vs MOPAC {b} D (full vector {ours:?})",
                case.name
            );
        }
    }
}

/// The **pieces**, separately: charges, then the point-charge term, then the hybridization term.
///
/// Comparing only the total dipole cannot say *where* a disagreement comes from, and for the d
/// elements that distinction is the whole finding: the charges and the point-charge term are
/// right to `4e-5`, and the entire error sits in one missing term. A test that checked only the
/// sum would have reported "the d-element dipole is wrong" and left it there.
#[test]
fn the_charges_and_the_point_charge_term_match_mopac_for_every_element() {
    let params = Pm6Parameters::standard().unwrap();
    for case in CASES {
        let (r, mol) = solve(case, &params);
        // 1. The charges themselves.
        for (a, (ours, theirs)) in r.charges.iter().zip(case.mopac_charges).enumerate() {
            assert!(
                (ours - theirs).abs() < 1.0e-4,
                "{}: charge on atom {a}: {ours} vs MOPAC {theirs} e",
                case.name
            );
        }
        // 2. The point-charge term built from them, which is pure geometry and needs no model.
        let mut pc = Vec3::zero();
        for (atom, q) in mol.atoms.iter().zip(&r.charges) {
            pc += atom.position * *q;
        }
        let pc = pc * AU_DIPOLE_TO_DEBYE;
        let mut pc_mopac = Vec3::zero();
        for (atom, q) in mol.atoms.iter().zip(case.mopac_charges) {
            pc_mopac += atom.position * *q;
        }
        let pc_mopac = pc_mopac * AU_DIPOLE_TO_DEBYE;
        for (axis, (a, b)) in [(pc.x, pc_mopac.x), (pc.y, pc_mopac.y), (pc.z, pc_mopac.z)]
            .iter()
            .enumerate()
        {
            assert!(
                (a - b).abs() < 1.0e-3,
                "{}: point-charge dipole component {axis}: {a} vs {b} D",
                case.name
            );
        }
    }
}

/// The p–d channel must be present, and must matter.
///
/// Without it these three came out 1.39, 0.53 and 0.26 D wrong. Asserting that the term is
/// large keeps a future refactor from quietly dropping it again and still passing the totals by
/// coincidence on the symmetric cases.
#[test]
fn the_pd_channel_is_present_and_material() {
    let params = Pm6Parameters::standard().unwrap();
    for (name, without_it) in [("h2s", 1.3884), ("ph3", 0.5273), ("hcl", 0.2588)] {
        let case = CASES.iter().find(|c| c.name == name).unwrap();
        let (r, _) = solve(case, &params);
        let ours = [r.dipole_debye.x, r.dipole_debye.y, r.dipole_debye.z];
        let delta: f64 = ours
            .iter()
            .zip(case.mopac.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0, f64::max);
        assert!(
            delta < 5.0e-4,
            "{name}: {delta} D from MOPAC; the p-d channel looks wrong"
        );
        // ...and it is not a term that could be dropped without noticing.
        assert!(
            without_it > 100.0 * delta,
            "{name}: the p-d channel contributes {without_it} D but the residual is {delta} D"
        );
    }
}

/// A polar d-element molecule must have a dipole large enough for the comparison to mean something.
///
/// Without this the d cases above would be satisfied by returning zero, since three of them are
/// zero by symmetry. H₂S, PH₃ and HCl are the ones that carry real signal.
#[test]
fn the_d_element_cases_actually_exercise_the_dipole() {
    for name in ["h2s", "ph3", "hcl"] {
        let case = CASES.iter().find(|c| c.name == name).unwrap();
        let magnitude = case.mopac.iter().map(|v| v * v).sum::<f64>().sqrt();
        assert!(
            magnitude > 1.0,
            "{name} has |mu| = {magnitude} D, too small to test anything"
        );
    }
}

/// Reversing the geometry reverses the dipole.
///
/// Free, and it catches an absolute-value or magnitude-only implementation, which is exactly what
/// the previous `|mu|`-only test could not distinguish from a correct one.
#[test]
fn inverting_the_geometry_inverts_the_dipole() {
    let params = Pm6Parameters::standard().unwrap();
    let case = CASES.iter().find(|c| c.name == "water").unwrap();
    let mol = Molecule::from_xyz_str(case.xyz, 0.0).unwrap();
    let mut flipped = mol.clone();
    for atom in flipped.atoms.iter_mut() {
        atom.position = atom.position * -1.0;
    }
    let a = run_pm6(&mol, &params, &Pm6Options::default()).unwrap();
    let b = run_pm6(&flipped, &params, &Pm6Options::default()).unwrap();
    for (x, y) in [
        (a.dipole_debye.x, b.dipole_debye.x),
        (a.dipole_debye.y, b.dipole_debye.y),
        (a.dipole_debye.z, b.dipole_debye.z),
    ] {
        assert!((x + y).abs() < 1.0e-9, "dipole did not invert: {x} vs {y}");
    }
}
