// SPDX-License-Identifier: GPL-3.0-or-later

//! Derivative correctness of the classical PM6 corrections (D3 / H4 / X / H–H).
//!
//! These terms feed the analytic gradient (`Dual`) and the analytic Hessian
//! (`Dual2`) by differentiating the *same* scalar-generic energy kernel. That is
//! only sound where the kernel is smooth, so the tests below pin the derivatives
//! at the geometries the H4 model actually cares about — a **linear** hydrogen
//! bond, a carboxylate, an ammonium — rather than at generic off-axis points
//! where accidental smoothness hides a defect.
//!
//! Every check is analytic-vs-central-difference on the identical kernel, so a
//! failure means the derivative is wrong, not that the energy is.

use pm6_rs::corrections::h4::{h4_gate_margin, H4Smoothing, DEFAULT_H4_TAPER};
use pm6_rs::corrections::{correction_energy_g, CorrectionOptions, Variant};
use pm6_rs::dual::Dual;
use pm6_rs::dual2::Dual2;
use pm6_rs::system::Molecule;

const BOHR: f64 = 1.0 / 0.529177210903;

/// Bohr geometry + atomic numbers for a molecule given as an Ångström XYZ block.
fn geometry(xyz: &str) -> (Vec<u8>, Vec<[f64; 3]>) {
    let mol = Molecule::from_xyz_str(xyz, 0.0).expect("parse XYZ");
    let numbers = mol.atoms.iter().map(|a| a.z).collect();
    let pos = mol
        .atoms
        .iter()
        .map(|a| [a.position.x, a.position.y, a.position.z])
        .collect();
    (numbers, pos)
}

fn energy(numbers: &[u8], pos: &[[f64; 3]], variant: Variant) -> f64 {
    correction_energy_g::<f64>(numbers, pos, variant)
}

/// Analytic gradient (eV/Bohr) by forward-mode AD, one seeded atom per pass —
/// the same construction `gradient::add_correction_gradient` uses.
fn analytic_gradient(numbers: &[u8], pos: &[[f64; 3]], variant: Variant) -> Vec<[f64; 3]> {
    (0..pos.len())
        .map(|a| {
            let mut p: Vec<[Dual; 3]> = pos
                .iter()
                .map(|q| {
                    [
                        Dual::constant(q[0]),
                        Dual::constant(q[1]),
                        Dual::constant(q[2]),
                    ]
                })
                .collect();
            p[a] = [
                Dual::var(pos[a][0], 0),
                Dual::var(pos[a][1], 1),
                Dual::var(pos[a][2], 2),
            ];
            correction_energy_g::<Dual>(numbers, &p, variant).d
        })
        .collect()
}

/// Central-difference gradient of the identical f64 kernel.
fn fd_gradient(numbers: &[u8], pos: &[[f64; 3]], variant: Variant, h: f64) -> Vec<[f64; 3]> {
    (0..pos.len())
        .map(|a| {
            let mut g = [0.0; 3];
            for (k, gk) in g.iter_mut().enumerate() {
                let mut plus = pos.to_vec();
                let mut minus = pos.to_vec();
                plus[a][k] += h;
                minus[a][k] -= h;
                *gk = (energy(numbers, &plus, variant) - energy(numbers, &minus, variant))
                    / (2.0 * h);
            }
            g
        })
        .collect()
}

/// One mixed second derivative `d2E/dR[a][k] dR[b][l]` by AD, as
/// `hessian::correction_hessian` builds its off-diagonal blocks.
fn analytic_d2(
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

/// Central-difference mixed second derivative of the f64 kernel.
#[allow(clippy::too_many_arguments)] // direct transcription of d2E/dR[a][k]dR[b][l]
fn fd_d2(
    numbers: &[u8],
    pos: &[[f64; 3]],
    variant: Variant,
    a: usize,
    k: usize,
    b: usize,
    l: usize,
    h: f64,
) -> f64 {
    let shift = |da: f64, db: f64| {
        let mut p = pos.to_vec();
        p[a][k] += da;
        p[b][l] += db;
        energy(numbers, &p, variant)
    };
    if a == b && k == l {
        return (shift(h, 0.0) - 2.0 * shift(0.0, 0.0) + shift(-h, 0.0)) / (h * h);
    }
    (shift(h, h) - shift(h, -h) - shift(-h, h) + shift(-h, -h)) / (4.0 * h * h)
}

fn max_abs(v: &[[f64; 3]]) -> f64 {
    v.iter().flatten().fold(0.0_f64, |m, x| m.max(x.abs()))
}

fn max_gradient_delta(a: &[[f64; 3]], b: &[[f64; 3]]) -> f64 {
    a.iter()
        .zip(b)
        .flat_map(|(x, y)| x.iter().zip(y))
        .fold(0.0_f64, |m, (x, y)| m.max((x - y).abs()))
}

// ---------------------------------------------------------------------------
// Geometries. Each is chosen so that a specific branch of the H4 model is live.
// ---------------------------------------------------------------------------

/// **Exactly linear** O–H···O water dimer: ∠D–H–A = 180°, cos = −1 exactly.
/// This is the H4 angular term's maximum, i.e. the configuration the correction
/// exists to describe, and the one where an `acos`-based angle is singular.
const LINEAR_WATER_DIMER: &str = "\
6
linear O-H...O, D-H-A = 180 degrees exactly
O   0.000000   0.000000   0.000000
H   0.000000   0.000000   0.960000
H   0.927000   0.000000  -0.248000
O   0.000000   0.000000   2.860000
H   0.812000   0.000000   3.180000
H  -0.812000   0.000000   3.180000
";

/// Near-linear (∠D–H–A ≈ 175°): still in the singular neighbourhood of `acos`,
/// but off the exact branch cut, so a naive implementation fails here by
/// catastrophic cancellation rather than by returning a hard zero.
const NEAR_LINEAR_WATER_DIMER: &str = "\
6
near-linear O-H...O, D-H-A about 175 degrees
O   0.000000   0.000000   0.000000
H   0.000000   0.083700   0.956300
H   0.927000  -0.100000  -0.248000
O   0.000000   0.000000   2.860000
H   0.812000   0.000000   3.180000
H  -0.812000   0.000000   3.180000
";

/// Bent hydrogen bond (∠D–H–A ≈ 140°), far from every singular branch. This is
/// the "easy" geometry a generic smoke test would pick; it is included so a
/// failure of the linear cases cannot be dismissed as the kernel being broken
/// everywhere.
const BENT_WATER_DIMER: &str = "\
6
bent O-H...O hydrogen bond
O  -1.551007  -0.114520   0.000000
H  -1.934259   0.762503   0.000000
H  -0.599677   0.040712   0.000000
O   1.350625   0.111469   0.000000
H   1.680398  -0.373741  -0.758561
H   1.680398  -0.373741   0.758561
";

// ---------------------------------------------------------------------------
// Gradient
// ---------------------------------------------------------------------------

fn assert_gradient_matches_fd(label: &str, xyz: &str, variant: Variant, tol: f64) {
    let (numbers, pos) = geometry(xyz);
    let e = energy(&numbers, &pos, variant);
    let an = analytic_gradient(&numbers, &pos, variant);
    let fd = fd_gradient(&numbers, &pos, variant, 1.0e-5);
    let delta = max_gradient_delta(&an, &fd);
    let scale = max_abs(&fd).max(1.0e-6);
    eprintln!(
        "{label} [{variant:?}]: E = {e:.9} eV, |g|max = {:.3e}, analytic-vs-FD maxD = {delta:.3e} ({:.2e} relative)",
        max_abs(&an),
        delta / scale
    );
    assert!(
        delta < tol,
        "{label}: correction gradient disagrees with finite differences by {delta:.3e} eV/Bohr \
         (tolerance {tol:.1e}); analytic |g|max = {:.3e}, FD |g|max = {:.3e}",
        max_abs(&an),
        max_abs(&fd)
    );
}

#[test]
fn h4_gradient_bent_hydrogen_bond() {
    assert_gradient_matches_fd(
        "bent water dimer",
        BENT_WATER_DIMER,
        Variant::Pm6D3H4,
        1.0e-7,
    );
}

#[test]
fn h4_gradient_linear_hydrogen_bond() {
    // The H4 angular term peaks at 180 degrees. If the angle is built through
    // acos(cos), the derivative there is -1/sqrt(1-cos^2) -> infinity and the
    // implementation must either cancel it analytically or clamp -- clamping
    // silently drops the entire angular contribution to the gradient.
    assert_gradient_matches_fd(
        "linear water dimer",
        LINEAR_WATER_DIMER,
        Variant::Pm6D3H4,
        1.0e-7,
    );
}

#[test]
fn h4_gradient_near_linear_hydrogen_bond() {
    assert_gradient_matches_fd(
        "near-linear water dimer",
        NEAR_LINEAR_WATER_DIMER,
        Variant::Pm6D3H4,
        1.0e-7,
    );
}

// ---------------------------------------------------------------------------
// Hessian
// ---------------------------------------------------------------------------

fn assert_hessian_matches_fd(label: &str, xyz: &str, variant: Variant, tol: f64) {
    let (numbers, pos) = geometry(xyz);
    let n = pos.len();
    let h = 1.0e-4;
    let mut worst = 0.0_f64;
    let mut worst_at = (0usize, 0usize, 0usize, 0usize);
    let mut magnitude = 0.0_f64;
    for a in 0..n {
        for k in 0..3 {
            for b in 0..n {
                for l in 0..3 {
                    let an = analytic_d2(&numbers, &pos, variant, a, k, b, l);
                    let fd = fd_d2(&numbers, &pos, variant, a, k, b, l, h);
                    magnitude = magnitude.max(fd.abs());
                    let d = (an - fd).abs();
                    if d > worst {
                        worst = d;
                        worst_at = (a, k, b, l);
                    }
                }
            }
        }
    }
    eprintln!(
        "{label} [{variant:?}]: Hessian |H|max = {magnitude:.3e}, analytic-vs-FD maxD = {worst:.3e} \
         at (atom {}, axis {}) x (atom {}, axis {})",
        worst_at.0, worst_at.1, worst_at.2, worst_at.3
    );
    assert!(
        worst < tol,
        "{label}: correction Hessian disagrees with finite differences by {worst:.3e} eV/Bohr^2 \
         (tolerance {tol:.1e}) at (atom {}, axis {}) x (atom {}, axis {}); |H|max = {magnitude:.3e}",
        worst_at.0,
        worst_at.1,
        worst_at.2,
        worst_at.3
    );
}

#[test]
fn h4_hessian_bent_hydrogen_bond() {
    assert_hessian_matches_fd(
        "bent water dimer",
        BENT_WATER_DIMER,
        Variant::Pm6D3H4,
        1.0e-5,
    );
}

#[test]
fn h4_hessian_linear_hydrogen_bond() {
    assert_hessian_matches_fd(
        "linear water dimer",
        LINEAR_WATER_DIMER,
        Variant::Pm6D3H4,
        1.0e-5,
    );
}

#[test]
fn h4_hessian_near_linear_hydrogen_bond() {
    assert_hessian_matches_fd(
        "near-linear water dimer",
        NEAR_LINEAR_WATER_DIMER,
        Variant::Pm6D3H4,
        1.0e-5,
    );
}

// ---------------------------------------------------------------------------
// D3 and X in isolation (no H4), to localize any failure.
// ---------------------------------------------------------------------------

#[test]
fn d3_gradient_and_hessian_are_smooth() {
    // Plain PM6-D3 uses the hbsimple hydrogen-bond term, which is written in
    // cos directly and has no acos branch -- so this must pass regardless of
    // the H4 angular formulation, isolating D3 from H4.
    assert_gradient_matches_fd(
        "linear water dimer",
        LINEAR_WATER_DIMER,
        Variant::Pm6D3,
        1.0e-7,
    );
    assert_hessian_matches_fd(
        "linear water dimer",
        LINEAR_WATER_DIMER,
        Variant::Pm6D3,
        1.0e-5,
    );
}

// ---------------------------------------------------------------------------
// The H4 covalent selection gate: a real discontinuity, and its taper.
// ---------------------------------------------------------------------------

/// Ammonium donating to water. Sliding H1 along +z walks rNH through the H4
/// covalent gate at RAH = 1.15 Å.
fn ammonium_water_at(rnh: f64) -> String {
    format!(
        "8\nNH4+ ... OH2\n\
         N   0.000000   0.000000   0.000000\n\
         H   0.000000   0.000000   {rnh:.6}\n\
         H   0.970000   0.000000  -0.343000\n\
         H  -0.485000   0.840000  -0.343000\n\
         H  -0.485000  -0.840000  -0.343000\n\
         O   0.000000   0.000000   2.800000\n\
         H   0.760000   0.000000   3.130000\n\
         H  -0.760000   0.000000   3.130000\n"
    )
}

/// Largest jump in the correction energy across a walk through the gate,
/// measured against the trapezoid of the analytic gradient. For a smooth term
/// this is O(step³); at a jump it is the size of the jump.
fn worst_energy_jump(opts: CorrectionOptions, lo: f64, hi: f64, n: usize) -> (f64, f64) {
    let mut prev: Option<(f64, f64, f64)> = None;
    let mut worst = (0.0_f64, 0.0_f64);
    for i in 0..=n {
        let rnh = lo + (hi - lo) * (i as f64) / (n as f64);
        let (numbers, pos) = geometry(&ammonium_water_at(rnh));
        let e = correction_energy_g::<f64>(&numbers, &pos, opts);
        let g = {
            let mut p: Vec<[Dual; 3]> = pos
                .iter()
                .map(|q| {
                    [
                        Dual::constant(q[0]),
                        Dual::constant(q[1]),
                        Dual::constant(q[2]),
                    ]
                })
                .collect();
            p[1] = [
                Dual::var(pos[1][0], 0),
                Dual::var(pos[1][1], 1),
                Dual::var(pos[1][2], 2),
            ];
            correction_energy_g::<Dual>(&numbers, &p, opts).d[2]
        };
        if let Some((rp, ep, gp)) = prev {
            let pred = ep + 0.5 * (g + gp) * ((rnh - rp) * BOHR);
            let resid = (e - pred).abs();
            if resid > worst.0 {
                worst = (resid, rnh);
            }
        }
        prev = Some((rnh, e, g));
    }
    worst
}

/// The MOPAC gate is genuinely discontinuous — this pins the defect so it can
/// never be mistaken for a smooth surface, and documents its size.
///
/// Verified against the oracle: MOPAC's own PM6-D3H4 minus PM6 jumps by
/// 3.58 kcal/mol across rNH = 1.15 Å on this system, so the discontinuity is a
/// property of the published H4 model as MOPAC implements it, not of pm6-rs.
#[test]
fn h4_mopac_gate_is_discontinuous_by_design() {
    let opts = CorrectionOptions::new(Variant::Pm6D3H4);
    assert_eq!(
        opts.h4_smoothing,
        H4Smoothing::Mopac,
        "MOPAC parity is default"
    );
    let (jump, at) = worst_energy_jump(opts, 1.05, 1.25, 400);
    let kcal = jump * 23.060_547_830_619_03;
    eprintln!("MOPAC gate: energy jump {jump:.4e} eV ({kcal:.3} kcal/mol) at rNH = {at:.4} A");
    assert!(
        kcal > 1.0,
        "expected the documented multi-kcal/mol jump at the RAH gate, saw {kcal:.4} kcal/mol"
    );
    assert!(
        (at - 1.15).abs() < 0.01,
        "the jump must sit at RAH = 1.15 A, saw {at:.4}"
    );
}

/// The C2 taper removes it. Same walk, same tolerance the smooth D3 path meets.
#[test]
fn h4_c2_taper_removes_the_discontinuity() {
    let opts = CorrectionOptions {
        variant: Variant::Pm6D3H4,
        h4_smoothing: H4Smoothing::C2 {
            width: DEFAULT_H4_TAPER,
        },
        ..CorrectionOptions::default()
    };
    let (jump, at) = worst_energy_jump(opts, 1.05, 1.25, 400);
    eprintln!("C2 taper: worst |E - trapz(g)| = {jump:.4e} eV at rNH = {at:.4} A");
    assert!(
        jump < 1.0e-6,
        "C2-tapered H4 must be smooth, saw {jump:.3e} eV at rNH = {at:.4} A"
    );
}

/// The taper is confined to its window: outside it the energy is bit-identical
/// to MOPAC, so enabling smoothing cannot quietly shift ordinary results.
#[test]
fn h4_c2_taper_is_confined_to_its_window() {
    let mopac = CorrectionOptions::new(Variant::Pm6D3H4);
    let smooth = CorrectionOptions {
        variant: Variant::Pm6D3H4,
        h4_smoothing: H4Smoothing::C2 {
            width: DEFAULT_H4_TAPER,
        },
        ..CorrectionOptions::default()
    };
    // Equilibrium N-H is ~1.03 A, far below RAH - width = 1.10 A.
    for rnh in [0.98, 1.02, 1.05, 1.09] {
        let (numbers, pos) = geometry(&ammonium_water_at(rnh));
        let a = correction_energy_g::<f64>(&numbers, &pos, mopac);
        let b = correction_energy_g::<f64>(&numbers, &pos, smooth);
        assert_eq!(
            a, b,
            "taper must not touch rNH = {rnh} (outside the window)"
        );
    }
    // Beyond the gate both are off entirely.
    for rnh in [1.20, 1.40] {
        let (numbers, pos) = geometry(&ammonium_water_at(rnh));
        let a = correction_energy_g::<f64>(&numbers, &pos, mopac);
        let b = correction_energy_g::<f64>(&numbers, &pos, smooth);
        assert_eq!(a, b, "past the gate both variants drop the triple");
    }
}

/// The margin diagnostic must actually locate the gate, so callers can warn
/// instead of silently returning a Hessian that does not exist.
#[test]
fn h4_gate_margin_locates_the_discontinuity() {
    // The margin is the minimum over *every* donor-H-acceptor triple, so the
    // three spectator ammonium hydrogens (~1.029 A from N) also count. Derive
    // the expectation from the geometry rather than assuming H1 dominates.
    let spectator = {
        let (_, pos) = geometry(&ammonium_water_at(1.03));
        let d = pos[2]; // one of the spectator hydrogens, N is at the origin
        (d[0] * d[0] + d[1] * d[1] + d[2] * d[2]).sqrt() / BOHR
    };
    for rnh in [1.00_f64, 1.10, 1.1499] {
        let (numbers, pos) = geometry(&ammonium_water_at(rnh));
        let m = h4_gate_margin(&numbers, &pos);
        let expect = (1.15 - rnh).min(1.15 - spectator);
        assert!(
            (m - expect).abs() < 1.0e-6,
            "margin at rNH={rnh} was {m}, expected {expect} \
             (spectator N-H is {spectator:.5} A)"
        );
    }
    // Right at the gate the margin must go to zero, whatever else is nearby.
    let (numbers, pos) = geometry(&ammonium_water_at(1.1499));
    assert!(h4_gate_margin(&numbers, &pos) < 1.0e-3);
    // No hydrogen bond in range -> no gate to be near.
    let (numbers, pos) = geometry("2\nn2\nN 0 0 0\nN 0 0 1.1\n");
    assert!(h4_gate_margin(&numbers, &pos).is_infinite());
}

#[test]
fn halogen_bond_gradient_and_hessian() {
    const CL_N: &str = "\
4
Cl...N halogen bond with a bent approach
Cl  0.000000  0.000000  0.000000
C   0.000000  0.000000  1.760000
N   0.310000  0.000000 -3.050000
H   1.100000  0.400000 -3.400000
";
    assert_gradient_matches_fd("Cl...N", CL_N, Variant::Pm6D3H4X, 1.0e-7);
    assert_hessian_matches_fd("Cl...N", CL_N, Variant::Pm6D3H4X, 1.0e-5);
}
