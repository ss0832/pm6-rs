// SPDX-License-Identifier: GPL-3.0-or-later

//! Cost of the classical correction Hessian.
//!
//! Ignored by default (it is a timing measurement, not a correctness check).
//! Run with:
//!
//! ```text
//! cargo test --release --test correction_hessian_cost -- --ignored --nocapture
//! ```

use pm6_rs::{analytic_hessian, Molecule, Pm6Options, Pm6Parameters, Variant};
use std::time::Instant;

fn timed(path: &str, variant: Variant) -> (f64, usize) {
    let mol = Molecule::from_xyz_file(path, 0.0).expect("read XYZ");
    let params = Pm6Parameters::standard().expect("parameters");
    let options = Pm6Options {
        variant,
        ..Pm6Options::default()
    };
    let t = Instant::now();
    let h = analytic_hessian(&mol, &params, &options, 1.0e-3).expect("hessian");
    (t.elapsed().as_secs_f64(), h.rows / 3)
}

#[test]
#[ignore = "timing measurement"]
fn report_correction_hessian_cost() {
    println!(
        "\n{:<24} {:>6} {:>12} {:>12} {:>10}",
        "molecule", "atoms", "PM6 (s)", "D3H4 (s)", "ratio"
    );
    for path in [
        "examples/water.xyz",
        "examples/ethanol.xyz",
        "examples/bench102.xyz",
    ] {
        let (t_plain, n) = timed(path, Variant::Pm6);
        let (t_corr, _) = timed(path, Variant::Pm6D3H4);
        println!(
            "{:<24} {n:>6} {t_plain:>12.3} {t_corr:>12.3} {:>10.1}",
            path.rsplit('/').next().unwrap(),
            t_corr / t_plain.max(1.0e-9)
        );
    }
}
