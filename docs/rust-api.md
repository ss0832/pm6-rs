<!-- SPDX-License-Identifier: GPL-3.0-or-later -->
# pm6-rs — Rust API

The crate exposes the full PM6 model as a library (`pm6_rs`). Add it to a project:

```toml
[dependencies]
pm6-rs = "0.1"
```

## Units

Positions are stored internally in **Bohr** (`Molecule::from_xyz_*` reads Ångström
and converts). Energies are in **eV**; the nuclear gradient is **eV/Bohr**, the
Hessian **eV/Bohr²**, and the heat of formation is reported in **kcal/mol**.
Vibrational frequencies are **cm⁻¹**.

## Building a molecule

```rust
use pm6_rs::system::Molecule;

// From an XYZ string (Ångström); the second argument is the total charge.
let mol = Molecule::from_xyz_str("3\nwater\nO 0 0 0\nH 0.96 0 0\nH -0.24 0.93 0\n", 0.0)?;

// …or from a file, or built directly:
let mol = Molecule::from_xyz_file("water.xyz", 0.0)?;
let mol = Molecule::new(atoms).with_charge(1.0).with_multiplicity(2);
```

`Molecule { atoms: Vec<Atom>, charge: f64, multiplicity: usize }`, where
`Atom { z: u8, position: Vec3 /* Bohr */ }`.

`run_pm6` uses charge and multiplicity from `Molecule` when the corresponding
option remains at its default. Setting either value explicitly in
`Pm6Options` is also supported; conflicting non-default molecule/option values
return `Pm6Error::InvalidInput` rather than silently choosing one.

## Parameters and options

```rust
use pm6_rs::params::Pm6Parameters;
use pm6_rs::scf::{Pm6Options, Reference};
use pm6_rs::corrections::Variant;

let params = Pm6Parameters::standard()?;   // embedded MOPAC v23.2.5 parameter set

let options = Pm6Options {
    charge: 0.0,
    multiplicity: 1,
    reference: Reference::Auto,             // Auto | Rhf | Uhf
    variant: Variant::Pm6D3H4,              // Pm6 | Pm6D3 | Pm6D3H4 | Pm6D3H4X
    ..Pm6Options::default()
};
```

`Variant::parse("pm6-d3h4")` maps method strings to the enum. Other notable
`Pm6Options` fields: `max_scf`, `e_tol`, `p_tol`, `level_shift_ev`, `damping`,
`hessian_cutoff`, and `hessian_memory_mb`. The latter is a soft workspace
budget (1024 MiB by default) used to bound Hessian concurrency and reject a
calculation before allocating an oversized CPHF occupied-virtual workspace;
set it to `0` only when an external memory limit is already enforced.

## Single point

```rust
use pm6_rs::scf::run_pm6;

let r = run_pm6(&mol, &params, &options)?;   // -> Pm6Result
println!("ΔHf = {} kcal/mol", r.heat_of_formation_kcal);
println!("E   = {} eV", r.total_ev);
println!("charges = {:?}", r.charges);       // Mulliken (e)
```

`Pm6Result` carries `total_ev`, `electronic_ev`, `core_ev`,
`heat_of_formation_kcal`, `charges`, `dipole_debye`, `mo_energies`, `mo_coeff`,
`density`, `homo_ev`, `lumo_ev`, `n_occ`, `iterations`, `converged`,
`unrestricted`.

A convenience wrapper bundles parameters + options:

```rust
use pm6_rs::scf::Pm6Calculator;
let calc = Pm6Calculator::with_options(params.clone(), options.clone());
let r = calc.calculate(&mol)?;
```

## Analytic gradient

```rust
use pm6_rs::gradient::closed_form_gradient;

let g = closed_form_gradient(&mol, &params, &options)?;   // -> GradientResult
for f in &g.forces  { /* eV/Bohr, = −gradient */ }
for d in &g.gradient { /* eV/Bohr */ }
println!("|g|_max = {}", g.max_gradient);
```

The gradient is fully analytic (Hellmann–Feynman + closed-form integral
derivatives), including the analytic D3/H4/X correction gradient for the
correction variants. Open-shell systems use the spin-resolved path automatically.

## Analytic Hessian and frequencies

```rust
use pm6_rs::hessian::{analytic_hessian, projected_hessian, vibrational_analysis};

// RAW 3N × 3N Cartesian Hessian (eV/Bohr²) — translations/rotations NOT removed.
// This is what an external geometry/saddle optimizer expects.
let h = analytic_hessian(&mol, &params, &options, 1.0e-3)?;

// Same Hessian with the translation/rotation subspace projected out (Eckart).
let hp = projected_hessian(&mol, &params, &options, 1.0e-3)?;

// Harmonic analysis — projects internally, so the mode counts are trustworthy.
let modes = vibrational_analysis(&mol, &params, &options, 1.0e-3)?;
for f in modes.vibrational_frequencies_cm() { /* genuine vibrations, cm^-1 */ }
assert_eq!(modes.n_imaginary, 1);       // 0 = minimum, 1 = transition state
assert!(modes.is_transition_state());
```

The Hessian combines the closed-form CPHF (coupled-perturbed SCF) response with
the exact analytic D3/H4/X second derivatives for the correction variants. A
`numerical_hessian` (central differences of the analytic gradient) is available
as an independent reference.

**Raw vs projected.** `analytic_hessian` returns the true Cartesian second-derivative
matrix. `vibrational_analysis` applies the **Eckart projection** before diagonalizing, so
overall translations and rotations come back as exactly `0.0` rather than as small
*imaginary* frequencies — without it, the rotational modes pick up eigenvalues proportional
to the residual gradient and the imaginary-mode count cannot be trusted (this was the
v0.1.2 transition-state fix).

`VibrationalModes { hessian, frequencies_cm, eigenvalues, n_imaginary, n_zero_modes }`,
where `n_zero_modes` is 6 (5 for a linear molecule) and `n_imaginary` counts only genuine
vibrations.

**CPHF solver.** The response equations are solved by a preconditioned conjugate gradient
(orbital-gap preconditioner), with a DIIS fixed-point fallback if the orbital Hessian is not
positive definite; set `PM6_CPHF_SOLVER=diis` to force the fallback. A solve that fails to
converge raises `Pm6Error::CphfNotConverged` rather than returning a wrong Hessian.

## Transition-state search (P-RFO)

```rust
use pm6_rs::saddle::{optimize_saddle, SaddleOptions};

// The input geometry must already be a reasonable transition-state guess.
let res = optimize_saddle(&guess, &params, &options, &SaddleOptions::default())?;
println!("converged={} in {} steps", res.converged, res.iterations);
println!("negative eigenvalues: {}", res.n_negative);   // 1 = transition state
let ts = res.molecule;
```

Partitioned rational-function optimization on the analytic Hessian: it **ascends** the
selected Hessian mode (`follow_mode`, default 0 = lowest) while **minimizing** along all
others, with translations/rotations projected out at every step and a trust-radius
controller. Confirm the result with `vibrational_analysis` (`n_imaginary == 1`).

`SaddleOptions { max_iter, gtol, trust_radius, max_trust_radius, min_trust_radius,
follow_mode, hessian_every }`; `SaddleResult { molecule, scf, converged, iterations,
n_negative, trajectory }`.

## Geometry optimization (L-BFGS)

```rust
use pm6_rs::optimizer::{optimize, OptOptions};

let res = optimize(&mol, &params, &options, &OptOptions::default())?;  // -> OptResult
let opt_mol = res.molecule;                 // optimised geometry (Bohr)
println!("converged in {} steps", res.iterations);
println!("ΔHf = {} kcal/mol", res.scf.heat_of_formation_kcal);
```

`OptOptions { max_iter, gtol /* eV/Bohr */, grad_step, history }`.
`OptResult { molecule, scf, converged, iterations, trajectory }`.

## Errors

All fallible entry points return `pm6_rs::error::Result<T>` (alias for
`Result<T, pm6_rs::error::Pm6Error>`), covering XYZ parse errors, missing
parameters, and non-convergence.

## Command-line interface

The crate also ships a CLI (`pm6_rs_cli`):

```bash
pm6_rs_cli energy      water.xyz --method pm6-d3h4 --charge 0 --multiplicity 1
pm6_rs_cli gradient    water.xyz
pm6_rs_cli charges     water.xyz          # Mulliken charges + dipole
pm6_rs_cli optimize    water.xyz          # writes water.pm6opt.xyz
pm6_rs_cli hessian     water.xyz          # Cartesian Hessian
pm6_rs_cli frequencies water.xyz --method pm6-d3h4
```

Flags: `--charge <q>`, `--multiplicity <m>`, `--method <pm6|pm6-d3|pm6-d3h4|pm6-d3h4x>`,
`--no-diis`. Coordinates in the XYZ input/output are Ångström.
