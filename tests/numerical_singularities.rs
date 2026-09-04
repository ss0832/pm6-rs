// SPDX-License-Identifier: GPL-3.0-or-later

//! Removable singularities and the branch seams that hide them.
//!
//! Several quantities in a semiempirical method are formally `0/0` somewhere:
//! the Slater `B_k` auxiliary integrals when the two orbital exponents coincide,
//! the hydrogen-bond angular term when the bond is exactly linear, the local
//! diatomic frame when the bond lies on an axis. The usual treatment is a
//! threshold and a special case, and the usual failure is not at the singular
//! point — where the special case is normally right — but at the **seam**, where
//! two approximations of the same quantity meet and disagree.
//!
//! A disagreement at a seam is a step in the potential energy surface. It is
//! small, it is invisible in an energy, and it puts a spike in every
//! finite-difference second derivative that straddles it. These tests look for
//! it directly.

use pm6_rs::gradient::closed_form_gradient;
use pm6_rs::params::Pm6Parameters;
use pm6_rs::scf::{run_pm6, Pm6Options};
use pm6_rs::system::Molecule;

/// `B_k(x) = ∫₋₁¹ tᵏ e^{−xt} dt`, by adaptive Gauss–Legendre, as an independent
/// reference. Deliberately a different algorithm from the one under test.
fn b_reference(k: usize, x: f64) -> f64 {
    // 64-point Gauss–Legendre on [-1, 1] via Newton iteration on the Legendre
    // polynomial — plenty for a smooth integrand over a unit interval.
    const N: usize = 64;
    let mut total = 0.0;
    for i in 0..N {
        // Initial guess for the i-th root (Abramowitz & Stegun 25.4.30).
        let mut t = (std::f64::consts::PI * (i as f64 + 0.75) / (N as f64 + 0.5)).cos();
        for _ in 0..100 {
            let (mut p0, mut p1) = (1.0_f64, 0.0_f64);
            for j in 0..N {
                let p2 = p1;
                p1 = p0;
                p0 = ((2 * j + 1) as f64 * t * p1 - j as f64 * p2) / (j + 1) as f64;
            }
            let dp = N as f64 * (t * p0 - p1) / (t * t - 1.0);
            let dt = -p0 / dp;
            t += dt;
            if dt.abs() < 1.0e-15 {
                break;
            }
        }
        let (mut p0, mut p1) = (1.0_f64, 0.0_f64);
        for j in 0..N {
            let p2 = p1;
            p1 = p0;
            p0 = ((2 * j + 1) as f64 * t * p1 - j as f64 * p2) / (j + 1) as f64;
        }
        let dp = N as f64 * (t * p0 - p1) / (t * t - 1.0);
        let w = 2.0 / ((1.0 - t * t) * dp * dp);
        total += w * t.powi(k as i32) * (-x * t).exp();
    }
    total
}

/// The `B_k` integrals must be right on both sides of the branch seam, and must
/// agree with each other **across** it.
///
/// The second half is the point. Each branch can be individually accurate and
/// still leave a step, because a truncated series and a closed form are two
/// different functions that happen to be close.
#[test]
fn b_integrals_are_continuous_across_the_branch_seam() {
    // Each branch is compared to the quadrature **at its own argument**, which
    // bounds the jump by the sum of the two errors.
    //
    // The tempting alternative — evaluate at `seam ± ε` and subtract — measures
    // the function's own slope, not a discontinuity. `dB₀/dx = −B₁ ≈ 56` at
    // `x = 6`, so an `ε` of `10⁻⁹` produces an apparent "jump" of `10⁻⁷` from a
    // perfectly continuous function. That reads as a defect and is not one.
    let mut worst = 0.0_f64;
    for &x in &[
        0.0, 1.0e-8, 0.05, 0.2, 0.5, 0.9, 1.5, 2.5, 2.999, 3.001, 4.0, 6.0, 9.0, 14.0, 25.0,
    ] {
        let b = pm6_rs::overlap::b_integrals_for_test(x);
        for (k, bk) in b.iter().enumerate().take(9) {
            let err = (bk - b_reference(k, x)).abs();
            let scale = b_reference(k, x).abs().max(1.0);
            let rel = err / scale;
            if rel > worst {
                worst = rel;
            }
            if rel > 1.0e-12 {
                eprintln!(
                    "  x = {x:6}, k = {k:2}: got {bk:+.15e}, reference {:+.15e} \
                     (relative {rel:.2e})",
                    b_reference(k, x)
                );
            }
        }
    }
    eprintln!("largest relative deviation from quadrature: {worst:.3e}");
    assert!(
        worst < 1.0e-12,
        "B_k must match an independent quadrature on both sides of the seam, \
         worst relative deviation {worst:.3e}"
    );
}

/// The old implementation truncated the series after `x⁵` and switched to the
/// closed form at `|x| = 0.5`, which left the two disagreeing by `3.4 × 10⁻⁷`
/// exactly there. This reconstructs that series and measures the gap, so the
/// defect is recorded as a number rather than as a claim in a commit message.
#[test]
fn the_old_truncated_series_really_was_discontinuous() {
    // B₁ as it used to be computed for |x| <= 0.5.
    let old_b1 = |x: f64| -x * (2.0 / 3.0) - x.powi(3) / 15.0 - x.powi(5) / 420.0;
    let x = 0.5;
    let gap = (old_b1(x) - b_reference(1, x)).abs();
    eprintln!(
        "old truncated B_1(0.5) = {:+.12e}, exact {:+.12e}, gap {gap:.3e}",
        old_b1(x),
        b_reference(1, x)
    );
    // The first dropped term is −x⁷/22680.
    let first_dropped = x.powi(7) / 22680.0;
    assert!(
        (gap - first_dropped).abs() < 1.0e-9,
        "the gap should be the first dropped term, {first_dropped:.3e}"
    );
    assert!(gap > 1.0e-7, "and it was large enough to matter: {gap:.3e}");

    // The current implementation has no such gap at that point.
    let now = (pm6_rs::overlap::b_integrals_for_test(x)[1] - b_reference(1, x)).abs();
    eprintln!("current implementation at the same point: {now:.3e}");
    assert!(now < 1.0e-13, "the series is now summed to convergence");
}

/// At exactly equal exponents the integrals must take their finite limits, with
/// the right derivatives — `B_k(0) = 2/(k+1)` for even `k` and `0` for odd `k`,
/// and `dB_k/dx = −2/(k+2)` for odd `k`, which a "return the constant" special
/// case would zero.
#[test]
fn equal_exponents_give_the_finite_limit_and_a_live_derivative() {
    let b = pm6_rs::overlap::b_integrals_for_test(0.0);
    for (k, bk) in b.iter().enumerate() {
        let expect = if k % 2 == 0 {
            2.0 / (k as f64 + 1.0)
        } else {
            0.0
        };
        assert!(
            (bk - expect).abs() < 1.0e-14,
            "B_{k}(0) should be {expect}, got {bk}"
        );
    }

    // The derivative is what a constant-returning guard destroys, so check it by
    // central differences of the function itself.
    let h = 1.0e-6;
    let plus = pm6_rs::overlap::b_integrals_for_test(h);
    let minus = pm6_rs::overlap::b_integrals_for_test(-h);
    for k in (1..13).step_by(2) {
        let fd = (plus[k] - minus[k]) / (2.0 * h);
        let expect = -2.0 / (k as f64 + 2.0);
        assert!(
            (fd - expect).abs() < 1.0e-8,
            "dB_{k}/dx at 0 should be {expect}, got {fd}"
        );
    }
}

/// A d-element bond lying exactly on `+z` must still have a correct analytic
/// gradient — in the **periodic** path as well as the molecular one.
///
/// The local diatomic frame for a d/sparkle pair is parametrised by a polar and
/// an azimuthal angle, and the azimuth is undefined when the bond is on the
/// `z` axis. `Rotation::build`'s degenerate branch returns the right value with
/// **zeroed derivatives**, so the analytic gradient of such a pair is wrong
/// unless something intervenes. `crate::frame` intervenes by evaluating in a
/// rotated frame — and the molecular gradient and Hessian both use it.
///
/// The periodic and divide-and-conquer derivative paths were added later. An
/// axis-aligned lattice vector makes a bond along `z` ordinary rather than
/// exotic in a crystal, so this is the case worth checking.
#[test]
fn a_d_element_bond_along_z_has_a_correct_periodic_gradient() {
    use pm6_rs::pbc::kgradient::kpoint_gradient;
    use pm6_rs::pbc::kpoints::KMesh;
    use pm6_rs::pbc::kscf::{run_pm6_kpoints, KpointOptions, Smearing};
    use pm6_rs::pbc::Cell;

    let params = Pm6Parameters::standard().unwrap();
    const ANG: f64 = 1.0 / 0.529_177_210_903;

    // Zn–O with the bond exactly along z, in a cell large enough that Gamma-only
    // sampling is not the thing under test.
    let mol = Molecule::from_xyz_str(
        "3\nzn-o along z\nZn 0.0 0.0 0.0\nO 0.0 0.0 1.9\nH 0.7 0.3 2.5\n",
        0.0,
    )
    .unwrap();
    // 17 Å is 32 Bohr, past the 30 Bohr integral cutoff, so Γ-only sampling is legitimate here
    // rather than merely intended to be. At 14 Å it was not, and `run_pm6_kpoints` now says so.
    let cell = Cell::orthorhombic(17.0 * ANG, 17.0 * ANG, 17.0 * ANG);
    let mut opts = KpointOptions::new(KMesh::monkhorst_pack(&cell, [1, 1, 1], true));
    opts.smearing = Smearing::FermiDirac { width_ev: 0.1 };

    let g = kpoint_gradient(&mol, &params, &cell, &opts).expect("periodic gradient");

    let h = 1.0e-4;
    let mut worst = 0.0_f64;
    for (atom, axis) in [(0usize, 0usize), (0, 2), (1, 0), (1, 2), (2, 1)] {
        let energy_at = |delta: f64| {
            let mut m = mol.clone();
            let mut p = m.atoms[atom].position;
            match axis {
                0 => p.x += delta,
                1 => p.y += delta,
                _ => p.z += delta,
            }
            m.atoms[atom].position = p;
            run_pm6_kpoints(&m, &params, &cell, &opts)
                .expect("displaced")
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
        worst < 1.0e-4,
        "the periodic gradient of an axis-aligned d bond must match finite \
         differences, worst {worst:.2e} eV/Bohr"
    );
}

/// The H4 hydrogen-bond term must stay accurate as the bond approaches exactly
/// linear, where its angular factor goes through `acos(±1)`.
///
/// `d/dc acos(c) = −1/√(1−c²)` diverges at `c = ±1`, and the second derivative
/// diverges as `(1−c²)^{−3/2}` — at one part in `10⁻¹²` from linear that is
/// `10¹⁸`. The composite is finite, because the `a⁴` prefactor of the angular
/// polynomial vanishes fast enough to cancel it, but a divergent factor
/// multiplied by a vanishing one is worth measuring rather than trusting.
///
/// Linear is also not a corner case: it is where a hydrogen bond is strongest
/// and where the term contributes most.
#[test]
fn the_hydrogen_bond_term_survives_an_exactly_linear_geometry() {
    use pm6_rs::corrections::Variant;

    let params = Pm6Parameters::standard().unwrap();
    let opts = Pm6Options {
        variant: Variant::Pm6D3H4,
        ..Pm6Options::default()
    };

    // A water dimer with O–H···O forced exactly collinear, then bent away by
    // decreasing amounts. `delta = 0` is the singular geometry itself.
    let build = |delta: f64| {
        let text = format!(
            "6\nlinear water dimer\n\
             O 0.000000 0.000000 0.000000\n\
             H 0.000000 0.000000 0.960000\n\
             H 0.927000 0.000000 -0.240000\n\
             O {delta:.12} 0.000000 2.800000\n\
             H {:.12} 0.756000 3.150000\n\
             H {:.12} -0.756000 3.150000\n",
            delta + 0.520000,
            delta + 0.520000,
        );
        Molecule::from_xyz_str(&text, 0.0).unwrap()
    };

    let mut worst = 0.0_f64;
    for delta in [0.0_f64, 1.0e-8, 1.0e-6, 1.0e-4, 1.0e-2] {
        let mol = build(delta);
        let g = closed_form_gradient(&mol, &params, &opts).expect("gradient");
        // Displace the acceptor oxygen along x — the direction that opens the
        // angle, and so the one the angular factor is most sensitive to.
        let h = 1.0e-5;
        let mut plus = mol.clone();
        plus.atoms[3].position.x += h;
        let mut minus = mol.clone();
        minus.atoms[3].position.x -= h;
        // Molecule stores positions in Bohr, so displacing one directly gives
        // eV/Bohr with no conversion -- unlike the scans above, which rebuild the
        // geometry from an XYZ string in Angstrom.
        let fd = (run_pm6(&plus, &params, &opts).unwrap().total_ev
            - run_pm6(&minus, &params, &opts).unwrap().total_ev)
            / (2.0 * h);
        let an = g.gradient[3].x;
        let d = (an - fd).abs();
        eprintln!("delta = {delta:9.0e}: analytic {an:+.9}, FD {fd:+.9}, D {d:.2e}");
        worst = worst.max(d);
    }
    assert!(
        worst < 1.0e-5,
        "the H4 gradient must stay accurate through an exactly linear hydrogen \
         bond, worst {worst:.2e} eV/Bohr"
    );
}

/// The energy of an ethane C–C stretch must be smooth through 1.535 Å.
///
/// That is where `r·|ζ_p(C) − ζ_s(C)|/2` reaches 0.5 — the old branch seam — and
/// it sits inside the range an ordinary C–C bond samples during a vibration.
/// Scanning the *third* difference of the energy makes a step visible: a smooth
/// function gives a small, slowly varying third difference, while a step gives a
/// spike at the crossing.
#[test]
fn a_carbon_carbon_stretch_is_smooth_where_the_old_branch_seam_fell() {
    let params = Pm6Parameters::standard().unwrap();
    let opts = Pm6Options::default();

    // Ethane, scanned along C–C. The seam is at 1.5352 Å.
    let energy_at = |r: f64| -> f64 {
        let h = 1.09;
        let text = format!(
            "8\nethane\n\
             C 0.0000 0.0000 0.0000\n\
             C {r:.6} 0.0000 0.0000\n\
             H -0.3633 1.0277 0.0000\n\
             H -0.3633 -0.5138 0.8900\n\
             H -0.3633 -0.5138 -0.8900\n\
             H {:.6} 1.0277 0.0000\n\
             H {:.6} -0.5138 0.8900\n\
             H {:.6} -0.5138 -0.8900\n",
            r + 0.3633 * h / 1.09,
            r + 0.3633 * h / 1.09,
            r + 0.3633 * h / 1.09,
        );
        let mol = Molecule::from_xyz_str(&text, 0.0).unwrap();
        run_pm6(&mol, &params, &opts).unwrap().total_ev
    };

    let step = 0.002_f64;
    let start = 1.5352 - 8.0 * step;
    let energies: Vec<f64> = (0..17)
        .map(|i| energy_at(start + i as f64 * step))
        .collect();

    // Third differences: flat for a smooth function, spiked at a step.
    let third: Vec<f64> = (0..energies.len() - 3)
        .map(|i| -energies[i] + 3.0 * energies[i + 1] - 3.0 * energies[i + 2] + energies[i + 3])
        .collect();
    let peak = third.iter().fold(0.0_f64, |m, v| m.max(v.abs()));
    let median = {
        let mut s: Vec<f64> = third.iter().map(|v| v.abs()).collect();
        s.sort_by(|a, b| a.partial_cmp(b).unwrap());
        s[s.len() / 2]
    };
    eprintln!(
        "third differences across r = 1.5352 A: peak {peak:.3e}, median {median:.3e}, \
         ratio {:.1}",
        peak / median.max(1.0e-30)
    );
    assert!(
        peak < 50.0 * median.max(1.0e-14),
        "a step in the surface shows up as a spike in the third difference; \
         peak {peak:.3e} against a median of {median:.3e}"
    );
}

/// The analytic gradient must match finite differences right at the old seam.
///
/// A step in the energy leaves the analytic gradient — which knows nothing about
/// the step — disagreeing with a finite difference that straddles it. This is the
/// most direct statement of the defect and the most direct check that it is gone.
#[test]
fn the_gradient_matches_finite_differences_at_the_old_seam() {
    let params = Pm6Parameters::standard().unwrap();
    let opts = Pm6Options::default();
    let make = |r: f64| {
        let text = format!(
            "8\nethane\n\
             C 0.0000 0.0000 0.0000\n\
             C {r:.9} 0.0000 0.0000\n\
             H -0.3633 1.0277 0.0000\n\
             H -0.3633 -0.5138 0.8900\n\
             H -0.3633 -0.5138 -0.8900\n\
             H {:.9} 1.0277 0.0000\n\
             H {:.9} -0.5138 0.8900\n\
             H {:.9} -0.5138 -0.8900\n",
            r + 0.3633,
            r + 0.3633,
            r + 0.3633,
        );
        Molecule::from_xyz_str(&text, 0.0).unwrap()
    };

    // 1.5352 A is where r*|zeta_p(C) - zeta_s(C)|/2 = 0.5.
    let mol = make(1.5352);
    let g = closed_form_gradient(&mol, &params, &opts).unwrap();

    // Displace the second carbon along x, with a step that straddles the seam.
    let h = 2.0e-4;
    let e_plus = run_pm6(&make(1.5352 + h), &params, &opts).unwrap().total_ev;
    let e_minus = run_pm6(&make(1.5352 - h), &params, &opts).unwrap().total_ev;
    // The whole methyl group moves with the carbon, so the finite difference is
    // the sum of the gradients on those four atoms.
    let analytic: f64 = [1usize, 5, 6, 7].iter().map(|&i| g.gradient[i].x).sum();
    let fd = (e_plus - e_minus) / (2.0 * h) * pm6_rs::constants::BOHR_TO_ANGSTROM;
    eprintln!(
        "at the seam: analytic {analytic:+.9} eV/Bohr, FD {fd:+.9}, D {:.2e}",
        analytic - fd
    );
    assert!(
        (analytic - fd).abs() < 2.0e-5,
        "gradient and finite difference must agree across the seam, D {:.2e}",
        analytic - fd
    );
}
