<!-- SPDX-License-Identifier: GPL-3.0-or-later -->
# Changelog

## 0.1.2

Transition-state release: fixes a vibrational-analysis defect that made saddle-point searches
unreliable, adds a native transition-state optimizer, and strengthens the CPHF solver.

### Fixed — spurious imaginary modes (the transition-state bug)
`vibrational_analysis` diagonalized the mass-weighted Hessian **without projecting out overall
translations and rotations**. Away from a perfect stationary point the rotational modes acquire
eigenvalues proportional to the residual gradient, so they surfaced as small **imaginary**
frequencies — e.g. `−6.5` and `−5.2 cm⁻¹` at an *optimized* water minimum. Consequences:

- the imaginary-mode count could never be trusted, so a transition state could not be confirmed;
- during a saddle search — where the gradient is by construction not small — a mode-following
  optimizer could lock onto a contaminated **rotation** instead of the reaction coordinate.

The Eckart/Sayvetz projection is now applied before diagonalization. Translations/rotations come
back as exactly `0.0`, and `VibrationalModes` gained `n_imaginary` (0 = minimum, 1 = transition
state), `n_zero_modes` (6, or 5 when linear), `vibrational_frequencies_cm()` and
`is_transition_state()`. The Hessian itself was verified correct — including at stretched,
non-stationary, TS-like geometries — and satisfies the acoustic sum rule to `<1e-6 eV/Bohr²`.

### Added
- **P-RFO transition-state optimizer** (`pm6_rs::saddle`, CLI `saddle`, Python
  `optimize_transition_state`, ASE `PM6.optimize_transition_state`): partitioned rational-function
  optimization on the analytic Hessian, ascending one mode while minimizing the rest, with
  translations/rotations projected out at every step and a trust-radius controller. Locates the
  HCN → HNC saddle in 5 steps to `|g|max ≈ 1e-7 eV/Bohr` with exactly one imaginary mode.
- `projected_hessian` (Rust), `hessian(..., projected=True)` (Python),
  `PM6.get_projected_hessian` (ASE) — the Hessian with the translation/rotation subspace removed.
  **`analytic_hessian` / `get_hessian` still return the raw Cartesian Hessian**, which is what
  external optimizers expect; this is now stated explicitly in the API docs.
- `PM6.get_vibrations()` (ASE) returning the full projected analysis, and CLI `frequencies` now
  reports the projected-mode count, the imaginary count and the stationary-point character.

### Changed — CPHF convergence
The coupled-perturbed equations are linear with a symmetric positive-definite orbital Hessian, so
the damped fixed-point + DIIS iteration was replaced by a **preconditioned conjugate gradient**
(orbital-gap preconditioner); same cost per iteration, monotone convergence. Measured: 102-atom
Hessian 4491 → 3657 CPHF iterations (2.65 s → 2.13 s); stretched/stiff geometries 352 → 284 and
188 → 179. The DIIS path is retained as an automatic fallback when the orbital Hessian is not
positive definite (non-aufbau reference), and can be forced with `PM6_CPHF_SOLVER=diis`.
A CPHF solve that fails to converge now raises `Pm6Error::CphfNotConverged` instead of **silently
returning an unconverged response and a wrong Hessian**.

### Other
- The classical D3/H4/X correction Hessian is now computed in parallel over atom pairs.
- Documentation and attribution cleanup: the PySEQM credit for the s/p two-center integral closed
  forms (BSD-3-Clause) is now stated directly in `THIRD_PARTY_NOTICES.md`.

### Known cost
The correction-variant Hessian evaluates the classical correction energy over all atom pairs and
scales as O(N⁴) — 102 atoms takes ~51 s for PM6-D3H4 versus ~2.6 s for plain PM6 (the D3
coordination-number coupling is long-range, so an exact sparse form is a larger rewrite). For
iterative saddle searches on larger systems, run the search with plain PM6 and apply the
correction variant for the final characterization.

## 0.1.1

Correctness, robustness, and memory-focused maintenance release.

- Honor charge and multiplicity stored on `Molecule` when the corresponding
  `Pm6Options` field is left at its default; reject conflicting non-default
  metadata instead of silently calculating a different electronic state.
- Add a configurable Hessian workspace budget (`hessian_memory_mb`, 1024 MiB
  by default). It limits concurrent finite-difference/CPHF work and fails with
  a resource-limit error before oversized occupied-virtual storage is allocated.
- Build two-center integral caches in bounded batches so temporary overlap
  blocks do not scale with the total number of atom pairs.
- Remove dense temporary copies from SCF density construction, faer
  eigendecomposition/LU input, CPHF MO projection, and response symmetrization.
- Make malformed embedded numeric CSV values fail loudly while preserving
  intentionally blank parameter fields as zero.
- Apply standard Rust formatting and add regressions for molecular charge,
  multiplicity, metadata conflicts, and Hessian memory batching.

## 0.1.0

First release. A pure-Rust (faer + rayon, no LAPACK) implementation of the **PM6**
semiempirical NDDO method, with a Python (native + ASE) API. Parameters are
extracted from MOPAC v23.2.5 (Apache-2.0; see `THIRD_PARTY_NOTICES.md`).

### Methods & properties
- **PM6** for all supported elements, including d-orbital transition metals and
  lanthanide sparkles; RHF and UHF (`reference = auto | rhf | uhf`).
- Non-PBC **energy**, fully **analytic gradient** (Hellmann–Feynman + closed-form
  integral derivatives), and **analytic Hessian** (coupled-perturbed SCF).
- **Correction variants** PM6-D3, PM6-D3H4, PM6-D3H4X (Grimme D3 dispersion,
  Řezáč H4 hydrogen-bond, X halogen-bond). The corrections contribute to the
  energy, the **analytic gradient**, and the **analytic Hessian** — the latter by
  forward-mode AD of the scalar-generic correction energy (D3 coordination-number
  coupling included), with no finite differences.
- L-BFGS geometry optimization; harmonic vibrational frequencies.

### Interfaces
- Rust library `pm6_rs` and CLI `pm6_rs_cli`
  (`energy | gradient | charges | optimize | frequencies | hessian`).
- Python native API `pm6_rs.native` (Hartree/Bohr) and ASE calculator
  `pm6_rs.ase.PM6` (eV/Å). Both expose `charge`, `multiplicity`, `reference` and
  `method`. The ASE Hessian is a declared but **lazy** property (`get_hessian()`).
- Units: internal eV/Bohr; Rust/Python-native APIs return atomic units
  (Hartree/Bohr) alongside eV/kcal; ASE uses eV/Å.

### Validation
- Agreement with MOPAC v23.2.5 within the stated per-test tolerances across the frozen set (organics,
  hypervalent, transition-metal complexes at equilibrium, lanthanide sparkles,
  radicals, and the D3/H4/X corrections). Analytic gradients/Hessians verified
  against finite differences with the expected `h²` finite-difference scaling.

### Known limitations
A systematic all-element-pair diatomic sweep vs. MOPAC leaves a small set of
edge-case discrepancies, none affecting equilibrium/real-chemistry results:
- **Open-shell diatomics at unphysically short (sweep) distances** where the SCF
  converges to a different valid solution than MOPAC (a convergence/state-selection
  matter, not the energy expression).
- **Noble-gas pairs deep in the compressed repulsive wall** — a tiny residual from
  SCF symmetry-breaking (homonuclear) and a subtle two-center detail (heteronuclear);
  all element parameters verified to match MOPAC.
- **Lanthanide-sparkle + d-orbital-partner** electron-core term (~1–10 kcal/bond).

These are documented in the project memory and do not affect bonded molecules.
