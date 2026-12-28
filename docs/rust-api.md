<!-- SPDX-License-Identifier: GPL-3.0-or-later -->
# pm6-rs — Rust API

The crate exposes the full PM6 model as a library (`pm6_rs`). Add it to a project:

```toml
[dependencies]
pm6-rs = "1.0"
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

pm6-rs corresponds to MOPAC with the keyword `NOMM`. `mm_correction: true` adds the
molecular-mechanics term for CO–NH bonds that MOPAC adds without it, to the energy and
everything derived from it; it is off by default.

`Variant::parse("pm6-d3h4")` maps method strings to the enum. Other notable
`Pm6Options` fields: `max_scf`, `e_tol`, `p_tol`, `level_shift_ev`, `damping`,
`hessian_cutoff` (closed shells only; an open shell is always solved in full), and
`hessian_memory_mb`. The latter is a soft workspace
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

`VibrationalModes { hessian, frequencies_cm, eigenvalues, mode_vectors, n_imaginary,
n_zero_modes }`, where `n_zero_modes` is 6 (5 for a linear molecule), `n_imaginary` counts
only genuine vibrations, and `mode_vectors` holds the mass-weighted normal-mode
displacements.

**CPHF solver.** The response equations are solved by a preconditioned conjugate gradient
(orbital-gap preconditioner), with a DIIS fixed-point fallback if the orbital Hessian is not
positive definite; set `PM6_CPHF_SOLVER=diis` to force the fallback. Since 0.2.4 the
**k-point** CPHF (`pbc::hessian::solve_cphf_k`) uses the same method and honours the same
variable — it was a damped Pulay fixed point, and switching it to CG cut the periodic Hessian
suite from 284 iterations to 224 over 36 solves, on a stricter residual. A solve that fails to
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
println!("ΔHf = {} kcal/mol", res.heat_of_formation_kcal);
```

`OptOptions { max_iter, gtol /* eV/Bohr */, history, stability_every, stability }`.
`OptResult { molecule, scf, converged, iterations, trajectory, stability,
stability_unstable_checks }`, plus `OptResult::max_gradient()`. (`grad_step` was
removed in 0.2.6: it was a finite-difference step for a gradient that has been
analytic throughout, and nothing read it.)

`stability_every: n` runs a stability analysis every `n` energy evaluations; `0`,
the default, runs none. It **reports** rather than repairs — swapping to a lower SCF
solution part-way through moves the energy surface discontinuously under the L-BFGS
history and line search, so the repair belongs before the optimization. See
`OptOptions::stability_every` for the full reasoning.

## SCF stability analysis

An SCF iteration finds a *stationary* point of the energy with respect to
occupied–virtual orbital rotations, and cannot tell a minimum from a saddle. This
diagonalizes the orbital Hessian — the same operator the coupled-perturbed solver
inverts — and reports the lowest curvature `d²E/dt²` along a real rotation.

```rust
use pm6_rs::stability::{analyse, run_pm6_stable, FollowOptions, StabilityOptions};

// Just the verdict, on a solution you already have.
let scf = run_pm6(&mol, &params, &options)?;
let s = analyse(&mol, &params, &options, &scf, &StabilityOptions::default())?;
println!("curvature {:+.4} eV, stable {}", s.lowest_ev, s.stable);

// Verdict and repair: follow the downhill direction and re-converge.
let out = run_pm6_stable(&mol, &params, &options, &FollowOptions::default())?;
println!("{} follow(s), lowered {:.4} eV, now stable {}",
         out.follows, out.lowered_ev, out.stability.stable);
```

`Stability { lowest_ev, stable, direction, iterations, converged }` — `lowest_ev` is
the curvature in eV, scaled so a closed-shell and an unrestricted number mean the
same thing (`4λ` and `2λ` respectively, since the closed-shell density carries
occupation 2). `StableScf { scf, stability, follows, lowered_ev }`; a follow is kept
only when it reaches a **lower** solution, so this never returns a worse one than the
plain SCF.

Three channels of the Seeger–Pople classification are available:

| channel | rotation | operator | entry point |
|---|---|---|---|
| singlet, real | RHF → RHF | `A + B`, full `G` | `analyse` on a closed shell |
| triplet, real | RHF → UHF (`κ_α = −κ_β`) | `A + B`, **exchange only** | `analyse_triplet` |
| UHF internal | UHF → UHF | `A + B`, both spin blocks | `analyse` on an open shell |
| real → complex | — | `A − B` | not implemented |

`analyse_triplet` is Seeger–Pople's *external* test. Only exchange appears because the
rotation moves the spin channels oppositely, making the perturbation a pure spin density
that the Coulomb term cannot see. It takes a closed-shell solution only; an unrestricted
one has already broken that symmetry, and asking is an error rather than a number.

`FollowOptions::external` (default `false`) runs that test and takes the UHF solution
when it is lower, setting `StableScf::switched_to_uhf` and pushing a `sanity::Finding`
onto `StableScf::warnings`. A negative triplet curvature is *ordinary* — every stretched
bond has one — so this is opt-in rather than automatic.

`Pm6Result::spin_squared` / `spin_squared_exact` carry `⟨S²⟩` and `S_z(S_z+1)` for an
unrestricted solution (`None` for a closed shell, where `⟨S²⟩` is zero by construction).
NDDO's orthonormal working basis makes the α/β MO overlap `Cᵀα Cβ` directly.

`run_pm6` itself leaves saddle points of the singlet and the internal unrestricted channel
(`Pm6Options::check_stability`, on by default); the external test runs only when asked.

## Errors

All fallible entry points return `pm6_rs::error::Result<T>` (alias for
`Result<T, pm6_rs::error::Pm6Error>`), covering XYZ parse errors, missing
parameters, and non-convergence.

## Periodic systems

`Pm6Options` carries `cell: Option<Cell>`, default `None`. Setting it makes the *corrections* into
lattice sums; the periodic Hamiltonian has its own entry points below.

```rust
use pm6_rs::pbc::{Cell, KMesh, kscf::{KpointOptions, run_pm6_kpoints}};

// A 1D chain along z: only the third axis is periodic. Lengths are in Bohr.
let cell = Cell::orthorhombic(40.0, 40.0, 4.82).with_pbc([false, false, true]);
let mut opts = KpointOptions::new(KMesh::monkhorst_pack(&cell, [1, 1, 8], true));
opts.scf = Pm6Options::default();
let scf = run_pm6_kpoints(&molecule, &params, &cell, &opts)?;
```

| entry point | gives |
|---|---|
| `pbc::scf::run_pm6_periodic` | Γ-only SCF (refuses a cell smaller than the integral cutoff) |
| `pbc::kscf::run_pm6_kpoints` | zone-sampled SCF, RHF or UHF, with smearing |
| `pbc::gradient::periodic_gradient` | Γ gradient, strain derivative and stress |
| `pbc::kgradient::kpoint_gradient` | the same over a k-mesh |
| `pbc::hessian::periodic_hessian` | Γ analytic Hessian via periodic CPHF |
| `pbc::hessian::kpoint_hessian` | complex CPHF Hessian at `q = 0` |
| `pbc::phonon::force_constants` | `Φ(T)` from a supercell at Γ |
| `pbc::phonon::force_constants_sampled` | `Φ(T)` with the supercell's zone sampling chosen by the caller |
| `pbc::dfpt::dynamical_matrix_dfpt` | `D(q)` at any `q` **of the k-mesh**, by perturbation theory from the primitive cell |
| `pbc::born_charges` | `Z*_{a,αβ} = ∂µ_α/∂u_{aβ}`, from the `q = 0` response |
| `pbc::born_charge_sum_rule` | `max\|Σ_a Z*_a − δ_αβ Q\|`, reported not imposed |
| `pbc::polarizability` | clamped-ion `α` in Bohr³, any dimensionality |
| `pbc::polarizability_asymmetry` | `max\|α_αβ − α_βα\|` before symmetrisation |
| `pbc::polarizability_origin_sensitivity` | how far `α` is converged against a move of the origin |
| `pbc::dielectric_tensor` | `(α, ε∞)`; 3-D only, and says so |
| `ForceConstants::frequencies_at_gamma_along` | the LO–TO-split Γ spectrum, from `Z*` and `ε∞` |
| `pbc::kscf::bands_along_path` | eigenvalues along a k-path |
| `pbc::ewald::madelung_constant` | the lattice's Madelung constant |
| `pbc::ewald::wire_log_coefficient` | the coefficient of the charged-1D log divergence |

Energies are per cell in eV; `heat_of_formation_kcal` is `None`, because ΔH_f is
not defined per cell. See [`pbc.md`](pbc.md).

## Divide-and-conquer

```rust
use pm6_rs::dc::{DcOptions, run_pm6_dc};

let options = Pm6Options::default();
let dc = DcOptions { buffer_radius: 12.0, ..DcOptions::default() };
let result = run_pm6_dc(&molecule, &params, &options, &dc)?;
```

`dc::run_pm6_dc` (molecular), `dc::periodic::run_pm6_dc_periodic`, and the
matching `dc::gradient::dc_gradient` / `dc::periodic::dc_periodic_gradient`.
Below ~98 atoms for a chain and a few thousand for a bulk solid the dense path
is both faster and exact — see [`dc.md`](dc.md) and
[`performance.md`](performance.md).

## Command-line interface

The crate ships a CLI (`pm6_rs_cli`), and `pip install pm6-rs-python` installs a
`pm6-rs` console script. They are independent implementations over the same
library, so the command sets are close but not identical — `pm6-rs` alone has `phonons-dfpt`,
`response`, `orbitals`, `molden` and `ir`, and relaxes a cell. The
prefix in each example below says which one is meant.

If `pip` put the console script somewhere off `PATH` — which a `--user` install
routinely does — `python -m pm6_rs <command>` runs exactly the same entry point
and needs no `PATH` at all.

```bash
pm6_rs_cli energy      water.xyz --method pm6-d3h4 --charge 0 --multiplicity 1
pm6_rs_cli gradient    water.xyz
pm6_rs_cli charges     water.xyz          # Mulliken charges + dipole
pm6_rs_cli optimize    water.xyz          # writes water.pm6opt.xyz
pm6_rs_cli hessian     water.xyz          # Cartesian Hessian
pm6_rs_cli frequencies water.xyz --method pm6-d3h4
pm6_rs_cli energy      water.xyz --field 0.01,0,0   # uniform field, V/Angstrom
pm6-rs     orbitals    water.xyz          # MO energies, occupations, HOMO/LUMO
pm6-rs     ir          water.xyz          # frequencies + intensities (km/mol)
pm6-rs     molden      water.xyz          # writes water.molden
```

> **`--field` is the physical electric field.** MOPAC's `FIELD=` keyword is the
> *negative* of it, so a triple copied from a MOPAC input must be negated.

Periodic runs read the cell from an extended-XYZ `Lattice="..."` header, or take
it on the command line:

```bash
pm6_rs_cli energy   chain.xyz --pbc FFT --kpts 1,1,8
pm6_rs_cli stress   chain.xyz --pbc FFT --kpts 1,1,8
pm6_rs_cli bands    chain.xyz --pbc FFT --kpts 1,1,8 --path "0,0,0;0,0,0.5"
pm6_rs_cli phonons  chain.xyz --pbc FFT --kpts 1,1,8 --supercell 1,1,4
pm6-rs     phonons-dfpt chain.xyz --pbc FFT --kpts 1,1,8 --qpoints "0,0,0;0,0,0.5"
pm6_rs_cli energy   big.xyz   --dc --dc-buffer 12.0
```

Flags: `--charge <q>`, `--multiplicity <m>`,
`--method <pm6|pm6-d3|pm6-d3h4|pm6-d3h4x>`, `--mm-correction`, `--no-diis`, `--cell <9 numbers>`,
`--pbc <TFF>`, `--kpts <n1,n2,n3>`, `--smearing <none|fermi-dirac|gaussian>`,
`--smearing-width <eV>`, `--charged-cell <background|makov-payne|none>`,
`--supercell <n1,n2,n3>`, `--qpoints <"a,b,c;...">`, `--path <"a,b,c;...">`,
`--dc`, `--dc-core-size <n>`, `--dc-buffer <Bohr>`. Coordinates in the XYZ
input/output are Ångström.
