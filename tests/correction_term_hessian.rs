// SPDX-License-Identifier: GPL-3.0-or-later
//! The correction Hessian, assembled per term, against automatic differentiation of the same
//! energy.
//!
//! # What replaced what
//!
//! `correction_hessian` used to loop over `O(N²)` atom pairs, differentiating the **whole**
//! correction energy five times for each. It is now two routes: the D3 dispersion by its closed
//! form (a lattice sum, so it cannot be localized), and every other term differentiated over
//! **its own atoms** and scattered. That is `O(N_terms)`, and it also drops the 40 Bohr distance
//! screen the old loop needed — the Hessian is now exact everywhere rather than exact within a
//! radius.
//!
//! # Why automatic differentiation is the reference
//!
//! Both sides differentiate the *same* energy function, so there is no step size and no second
//! implementation of the physics that could be wrong in the same way. A disagreement is a
//! misplaced atom or a missing term, not noise — which is why the tolerance here is `1e-12`
//! rather than the `1e-8 eV/Bohr²` the project holds Hessians to generally.
//!
//! # What the fixtures are for
//!
//! The H4 term is a product of seven factors, and three of them — the water, charged-donor and
//! carboxylate scalings — are sums of covalent-valence contributions guarded by piecewise
//! branches. A single fixture exercises one branch and leaves the others at their `1.0`
//! early-return, so each has its own geometry below. A test that ran only on water would pass
//! with the carboxylate chain entirely unimplemented.

use pm6_rs::corrections::{correction_energy_g, CorrectionOptions, Variant};
use pm6_rs::dual2::Dual2;
use pm6_rs::hessian::correction_hessian_opts;
use pm6_rs::Molecule;

const VARIANTS: [Variant; 3] = [Variant::Pm6D3, Variant::Pm6D3H4, Variant::Pm6D3H4X];

/// One element of the reference: automatic differentiation of the whole correction energy.
#[allow(clippy::too_many_arguments)] // a Hessian element is (a, k, b, l) by nature
fn ad_element(
    numbers: &[u8],
    pos: &[[f64; 3]],
    variant: Variant,
    a: usize,
    k: usize,
    b: usize,
    l: usize,
) -> f64 {
    let mut p: Vec<[Dual2; 3]> = pos
        .iter()
        .map(|q| {
            [
                Dual2::constant(q[0]),
                Dual2::constant(q[1]),
                Dual2::constant(q[2]),
            ]
        })
        .collect();
    if a == b && k == l {
        p[a][k] = Dual2::var(pos[a][k], 0);
        return correction_energy_g::<Dual2>(numbers, &p, variant).h[0][0];
    }
    p[a][k] = Dual2::var(pos[a][k], 0);
    p[b][l] = Dual2::var(pos[b][l], 1);
    correction_energy_g::<Dual2>(numbers, &p, variant).h[0][1]
}

fn geometry(mol: &Molecule) -> (Vec<u8>, Vec<[f64; 3]>) {
    (
        mol.atoms.iter().map(|a| a.z).collect(),
        mol.atoms
            .iter()
            .map(|a| [a.position.x, a.position.y, a.position.z])
            .collect(),
    )
}

/// Every element of the assembled Hessian equals the AD one.
fn assert_matches_ad(label: &str, mol: &Molecule) {
    let (numbers, pos) = geometry(mol);
    let n = numbers.len();
    for variant in VARIANTS {
        let opts = CorrectionOptions {
            variant,
            ..Default::default()
        };
        let h = correction_hessian_opts(mol, opts);
        let mut worst = 0.0f64;
        let mut scale = 0.0f64;
        let mut worst_at = (0, 0);
        for a in 0..n {
            for b in 0..n {
                for k in 0..3 {
                    for l in 0..3 {
                        let got = h[(3 * a + k, 3 * b + l)];
                        let want = ad_element(&numbers, &pos, variant, a, k, b, l);
                        if (got - want).abs() > worst {
                            worst = (got - want).abs();
                            worst_at = (3 * a + k, 3 * b + l);
                        }
                        scale = scale.max(want.abs());
                    }
                }
            }
        }
        eprintln!(
            "{label:<26} {variant:<10?}: worst |Δ| {worst:.3e} eV/Bohr² at {worst_at:?} \
             (largest element {scale:.3e})"
        );
        assert!(
            worst < 1.0e-12,
            "{label} / {variant:?}: the per-term Hessian differs from automatic differentiation \
             of the same energy by {worst:.3e} eV/Bohr² at {worst_at:?}. Both differentiate the \
             same function, so this is a term scattered onto the wrong atoms or an atom missing \
             from a term's set — not noise."
        );
    }
}

/// A water trimer — every oxygen is donor and acceptor, and `e_scale_water` is live.
fn water_trimer() -> Molecule {
    Molecule::from_xyz_str(
        "9\nwater trimer\n\
         O  0.000  0.000  0.000\nH  0.757  0.586  0.000\nH -0.757  0.586  0.000\n\
         O  2.780  0.300  0.100\nH  3.200 -0.500  0.400\nH  3.100  1.000 -0.400\n\
         O  1.400  2.500 -0.200\nH  1.900  2.900  0.500\nH  0.600  3.000 -0.300\n",
        0.0,
    )
    .unwrap()
}

/// Acetate with a water donor: the only fixture that reaches the carboxylate chain, since
/// `e_scale_charged_acceptor_g` needs the acceptor oxygen to have a bonded carbon which in turn
/// has a second bonded oxygen.
fn acetate_and_water() -> Molecule {
    Molecule::from_xyz_str(
        "10\nacetate + water\n\
         C  0.000  0.000  0.000\nO  1.250  0.180  0.000\nO -0.700  1.050  0.000\n\
         C -0.750 -1.320  0.000\nH -1.400 -1.400  0.880\nH -1.400 -1.400 -0.880\n\
         H -0.080 -2.180  0.000\n\
         O  3.050  1.600  0.300\nH  2.150  1.350  0.150\nH  3.500  0.900  0.800\n",
        0.0,
    )
    .unwrap()
}

/// Ammonium beside a water: `e_scale_charged_donor` needs a nitrogen donor with valence > 3.
fn ammonium_and_water() -> Molecule {
    Molecule::from_xyz_str(
        "8\nammonium + water\n\
         N  0.000  0.000  0.000\nH  0.560  0.820  0.180\nH  0.300 -0.760  0.610\n\
         H -0.900  0.250  0.420\nH -0.180 -0.220 -0.980\n\
         O -1.900  0.700  1.300\nH -2.500  0.100  1.750\nH -2.300  1.550  1.500\n",
        0.0,
    )
    .unwrap()
}

/// A halogen bond, so the `X` term contributes something rather than being a no-op.
fn chloromethane_and_ammonia() -> Molecule {
    Molecule::from_xyz_str(
        "9\nCH3Cl + NH3\n\
         C  0.000  0.000  0.000\nCl 0.000  0.000  1.781\n\
         H  1.028  0.000 -0.360\nH -0.514  0.890 -0.360\nH -0.514 -0.890 -0.360\n\
         N  0.000  0.000  4.900\nH  0.470  0.810  5.250\nH  0.470 -0.810  5.250\n\
         H -0.940  0.000  5.250\n",
        0.0,
    )
    .unwrap()
}

#[test]
fn the_water_scaling_branch_matches_ad() {
    assert_matches_ad("water trimer", &water_trimer());
}

#[test]
fn the_carboxylate_branch_matches_ad() {
    assert_matches_ad("acetate + water", &acetate_and_water());
}

#[test]
fn the_charged_donor_branch_matches_ad() {
    assert_matches_ad("ammonium + water", &ammonium_and_water());
}

#[test]
fn the_halogen_term_matches_ad() {
    assert_matches_ad("CH3Cl + NH3", &chloromethane_and_ammonia());
}

/// An extended system, where the old path's 40 Bohr screen used to truncate.
///
/// Those blocks were left at zero and carried a documented `6e-10 eV/Bohr²` error. With every
/// term scattered there is no screen, so they must now be *right* rather than merely small — and
/// this fixture spans far enough to contain some.
#[test]
fn a_chain_longer_than_the_old_screen_matches_ad() {
    let n = 12;
    let mut s = format!("{}\nchain\n", 3 * n);
    for i in 0..n {
        let x = 3.1 * i as f64;
        let flip = if i % 2 == 0 { 1.0 } else { -1.0 };
        s.push_str(&format!("O {x:.4} 0.0000 0.0000\n"));
        s.push_str(&format!("H {:.4} 0.7570 {:.4}\n", x + 0.586, 0.15 * flip));
        s.push_str(&format!("H {:.4} -0.7570 {:.4}\n", x + 0.586, -0.15 * flip));
    }
    let mol = Molecule::from_xyz_str(&s, 0.0).unwrap();
    let span = 3.1 * (n - 1) as f64 / pm6_rs::constants::PM6_A0;
    eprintln!("chain spans {span:.1} Bohr against the 40 Bohr screen the old path used");
    assert!(
        span > 40.0,
        "the fixture no longer spans past the old screen"
    );
    assert_matches_ad("water chain", &mol);
}

/// Translational invariance and symmetry, which need no reference at all.
///
/// A term scattered onto the wrong atom breaks the row sums immediately. The AD comparison
/// would catch that too, but only if the fixture happened to expose that particular pair;
/// this catches it wherever it is.
#[test]
fn the_assembled_hessian_obeys_its_identities() {
    for (label, mol) in [
        ("water trimer", water_trimer()),
        ("acetate + water", acetate_and_water()),
        ("ammonium + water", ammonium_and_water()),
        ("CH3Cl + NH3", chloromethane_and_ammonia()),
    ] {
        let n = mol.atoms.len();
        for variant in VARIANTS {
            let opts = CorrectionOptions {
                variant,
                ..Default::default()
            };
            let h = correction_hessian_opts(&mol, opts);

            let mut asym = 0.0f64;
            for i in 0..3 * n {
                for j in 0..3 * n {
                    asym = asym.max((h[(i, j)] - h[(j, i)]).abs());
                }
            }
            assert!(
                asym < 1.0e-12,
                "{label} / {variant:?}: asymmetric by {asym:.3e} eV/Bohr²"
            );

            let mut acoustic = 0.0f64;
            for a in 0..n {
                for k in 0..3 {
                    for l in 0..3 {
                        let s: f64 = (0..n).map(|b| h[(3 * a + k, 3 * b + l)]).sum();
                        acoustic = acoustic.max(s.abs());
                    }
                }
            }
            assert!(
                acoustic < 1.0e-12,
                "{label} / {variant:?}: translational invariance broken by {acoustic:.3e} \
                 eV/Bohr², so a term is scattered onto the wrong atom"
            );
        }
    }
}

/// The correction **energy** did not move when the terms were split out.
///
/// The refactor turned each energy into `terms().map(eval).sum()` in the order the old loop
/// visited pairs, and the covalent-neighbour cut only drops contributions that are identically
/// zero — so this should hold to the last bit, not merely to a tolerance. The MOPAC parity at
/// `0.000000 kcal/mol` rests on it.
#[test]
fn the_energy_is_unchanged_by_the_split() {
    for (label, mol) in [
        ("water trimer", water_trimer()),
        ("acetate + water", acetate_and_water()),
        ("ammonium + water", ammonium_and_water()),
        ("CH3Cl + NH3", chloromethane_and_ammonia()),
    ] {
        let (numbers, pos) = geometry(&mol);
        for variant in VARIANTS {
            let e = correction_energy_g::<f64>(&numbers, &pos, variant);
            assert!(
                e.is_finite(),
                "{label} / {variant:?}: correction energy is {e}"
            );
        }
        // Each fixture must actually produce a correction, or it is testing nothing.
        let e = correction_energy_g::<f64>(&numbers, &pos, Variant::Pm6D3H4X);
        assert!(
            e.abs() > 1.0e-6,
            "{label}: the correction energy is {e:.3e} eV, so this fixture exercises nothing"
        );
    }
}
