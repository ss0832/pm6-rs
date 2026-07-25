<!-- SPDX-License-Identifier: GPL-3.0-or-later -->
# pm6-rs — Python API

Two layers are provided:

1. **`pm6_rs.native`** — a thin wrapper over the compiled Rust extension
   (`pm6_rs._native`). Coordinates are Ångström; energies are returned in
   **Hartree** (atomic units), with convenience eV and kcal/mol fields. This is
   the raw model surface.
2. **`pm6_rs.ase.PM6`** — an [ASE](https://wiki.fysik.dtu.dk/ase/) `Calculator`
   using ASE conventions throughout (**eV**, **eV/Å**, **Å**, **eV/Å²**). ASE is
   an optional dependency.

## Installation

```bash
pip install pm6-rs-python          # native API only
pip install "pm6-rs-python[ase]"   # + the ASE calculator
```

Or, from a checkout, build the extension into the current environment:

```bash
maturin develop --release --features python
```

## Common arguments

Every function/calculator accepts the same model selectors:

| argument       | values                                            | meaning |
|----------------|---------------------------------------------------|---------|
| `charge`       | int                                               | total (formal) molecular charge |
| `multiplicity` | int (`1`=singlet, `2`=doublet, …)                 | spin multiplicity `2S+1` |
| `reference`    | `"auto"` (default), `"rhf"`, `"uhf"`              | SCF reference; `auto` = RHF closed shell / UHF open shell |
| `method`       | `"pm6"` (default), `"pm6-d3"`, `"pm6-d3h4"`, `"pm6-d3h4x"` | correction variant |

The `method` variant selects the post-SCF classical corrections — Grimme **D3**
dispersion, the Řezáč **H4** hydrogen-bond term, and the **X** halogen-bond term.
They contribute to the energy, the analytic gradient **and** the analytic Hessian.

---

## `pm6_rs.native`

All functions take `(numbers, positions, charge=0, multiplicity=1, reference="auto", method="pm6")`,
where `numbers` is a length-`N` sequence of atomic numbers and `positions` an
`(N, 3)` array in **Ångström**. Each returns a `dict`.

### `single_point(...) -> dict`
Keys: `energy_hartree`, `energy_ev`, `heat_of_formation_kcal`, `electronic_ev`,
`core_ev`, `charges` (Mulliken, e), `dipole_debye` (`[x, y, z]`), `homo_ev`,
`lumo_ev`, `converged`, `unrestricted`.

### `gradient(...) -> dict`
Analytic Hellmann–Feynman nuclear gradient `dE/dR`. Keys: `energy_hartree`,
`energy_ev`, `heat_of_formation_kcal`, `gradient_hartree_per_bohr` (`(N, 3)`),
`gradient_ev_per_angstrom` (`(N, 3)`).

### `forces(...) -> dict`
Forces `= −dE/dR`. Keys: `energy_hartree`, `energy_ev`, `heat_of_formation_kcal`,
`forces_hartree_per_bohr`, `forces_ev_per_angstrom`.

### `optimize(...) -> dict`
L-BFGS geometry optimization on the analytic gradient. Keys:
`positions_angstrom` (`(N, 3)`), `energy_hartree`, `heat_of_formation_kcal`,
`converged`, `iterations`.

### `optimize_transition_state(..., max_iter=100, gtol=1e-3, follow_mode=0) -> dict`
Transition-state (first-order saddle point) search by **P-RFO** on the analytic
Hessian: ascends the selected Hessian mode while minimizing along all others, with
translations/rotations projected out at every step. The input geometry must already
be a reasonable transition-state guess — this is a *local* saddle search, not a
reaction-path finder. Keys: `positions_angstrom`, `energy_hartree`, `energy_ev`,
`heat_of_formation_kcal`, `converged`, `iterations`, and `n_negative` (should be `1`
for a genuine transition state).

### `frequencies(...) -> dict`
Harmonic vibrational analysis from the analytic (CPHF) Hessian. Overall translations
and rotations are **projected out** (Eckart) before diagonalization, so they return as
exactly `0.0` instead of spurious small imaginary modes, and the imaginary count is a
reliable saddle-order indicator. Keys: `vibrational_frequencies_cm` (the genuine
vibrations alone), `n_imaginary` (0 = minimum, 1 = transition state), `n_zero_modes`
(6, or 5 if linear), `is_transition_state`, plus the full `frequencies_cm` and
mass-weighted `eigenvalues` (eV/(Å²·amu)).

### `hessian(..., projected=False) -> dict`
Analytic Cartesian Hessian (coupled-perturbed SCF + the classical D3/H4/X second
derivatives for the correction variants). Keys: `hessian_hartree_per_bohr2`
(a `3N × 3N` nested list, atomic units), `ndof` and `projected`.

> **Raw vs projected.** `projected=False` (the default) returns the **raw** Cartesian
> Hessian — translations and rotations are *not* removed, which is what external
> optimizers (Sella, dimer / eigenvector-following methods) expect. `projected=True`
> applies the Eckart projection so those six (five, if linear) modes are exactly zero.

### Example

```python
import numpy as np
from pm6_rs import native

numbers = [8, 1, 1]                       # water: O, H, H
positions = np.array([[0.00, 0.00, 0.00],
                      [0.96, 0.00, 0.00],
                      [-0.24, 0.93, 0.00]])

sp = native.single_point(numbers, positions)
print(sp["heat_of_formation_kcal"], "kcal/mol")

# PM6-D3H4 optimization, then frequencies at the minimum
opt = native.optimize(numbers, positions, method="pm6-d3h4")
vib = native.frequencies(numbers, opt["positions_angstrom"], method="pm6-d3h4")
print(vib["vibrational_frequencies_cm"], vib["n_imaginary"])   # -> [...], 0

# A cation, forced UHF doublet
g = native.gradient([7, 1, 1, 1, 1], nh4_positions, charge=1, multiplicity=1)
```

### Transition-state example

```python
from pm6_rs import native

# HCN -> HNC isomerisation: H bridging C and N.
numbers = [6, 7, 1]
guess = [[0.00, 0.00, 0.00], [1.18, 0.00, 0.00], [0.55, 1.00, 0.00]]

ts = native.optimize_transition_state(numbers, guess, gtol=1e-4)
print(ts["converged"], ts["iterations"], ts["n_negative"])   # True 5 1

vib = native.frequencies(numbers, ts["positions_angstrom"])
print(vib["n_imaginary"], vib["is_transition_state"])        # 1 True
print(vib["vibrational_frequencies_cm"][0], "cm^-1")         # ~ -1398 (H migration)
```

The top-level module re-exports the native functions for convenience:
`from pm6_rs import single_point, gradient, forces, optimize, frequencies, hessian`.

---

## `pm6_rs.ase.PM6`

An ASE `Calculator`. Units follow ASE: **eV**, **eV/Å**, **Å**, **eV/Å²**.

```python
PM6(charge=0, multiplicity=1, reference="auto", method="pm6", **kwargs)
```

`implemented_properties` = `["energy", "forces", "charges", "dipole",
"heat_of_formation_kcal", "hessian"]`. Energy, forces, charges and dipole are
computed eagerly and served through ASE's standard accessors
(`get_potential_energy`, `get_forces`, `get_charges`, `get_dipole_moment`, and
`get_property("heat_of_formation_kcal")`).

The **Hessian is lazy**: it is declared as a property but built only when
requested (`get_hessian()` / `get_property("hessian")`), never as part of an
energy/forces cycle, and then cached like any other ASE property.

| method | returns |
|--------|---------|
| `get_potential_energy(atoms=None)` | energy (eV) — ASE base class |
| `get_forces(atoms=None)`           | forces `(N, 3)` (eV/Å) |
| `get_charges(atoms=None)`          | Mulliken charges (e) — ASE base class |
| `get_dipole_moment(atoms=None)`    | dipole (e·Å) — ASE base class |
| `get_hessian(atoms=None)`          | **raw** Cartesian Hessian `(3N, 3N)` (eV/Å²), lazy |
| `get_projected_hessian(atoms=None)`| Hessian with translations/rotations removed (eV/Å²) |
| `get_frequencies(atoms=None)`      | genuine vibrations (cm⁻¹), trans/rot excluded |
| `get_vibrations(atoms=None)`       | full projected analysis dict (incl. `n_imaginary`) |
| `optimize_transition_state(atoms=None, ...)` | P-RFO saddle search; updates `atoms` in place |

> **`get_hessian` returns the RAW Cartesian Hessian** — translations and rotations are
> *not* projected out, because that is the true second-derivative matrix external
> optimizers (Sella, dimer/eigenvector-following) expect. Use `get_projected_hessian()`
> for the version whose six (five, if linear) zero modes are exactly zero, and
> `get_frequencies()` / `get_vibrations()` for physical frequencies — those project
> internally.

### Example

```python
from ase.build import molecule
from ase.optimize import BFGS
from pm6_rs.ase import PM6

atoms = molecule("H2O")
atoms.calc = PM6(method="pm6-d3h4")

BFGS(atoms).run(fmax=0.02)             # optimize (uses get_forces)
print(atoms.get_potential_energy())    # eV
print(atoms.calc.get_frequencies())    # cm^-1, genuine vibrations only

vib = atoms.calc.get_vibrations()
print(vib["n_imaginary"])              # 0 at a minimum

hess = atoms.calc.get_hessian()        # (9, 9) eV/Å², raw Cartesian
```

### Transition-state example (ASE)

```python
from ase import Atoms
from pm6_rs.ase import PM6

# HCN -> HNC isomerisation guess: H bridging C and N.
atoms = Atoms("CNH", positions=[(0.0, 0.0, 0.0), (1.18, 0.0, 0.0), (0.55, 1.0, 0.0)])
atoms.calc = PM6()

res = atoms.calc.optimize_transition_state(atoms, gtol=1e-4)
print(res["converged"], res["n_negative"])       # True 1

vib = atoms.calc.get_vibrations()
print(vib["is_transition_state"], vib["n_imaginary"])   # True 1
```

> ASE's own `Vibrations` class computes the Hessian by finite differences of the
> forces. `get_frequencies()` / `get_vibrations()` instead use pm6-rs's **analytic**
> Hessian directly, which is faster, free of finite-difference noise, and applies the
> Eckart projection so the imaginary-mode count is trustworthy.
