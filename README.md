# pm6-rs

Rust-native implementation of the **PM6** semiempirical NDDO method
(J. J. P. Stewart, *J. Mol. Model.* **13**, 1173 (2007)). Heats of formation,
fully analytic nuclear gradients and Hessians, L-BFGS geometry optimization,
P-RFO transition-state search, and the PM6-D3 / PM6-D3H4 / PM6-D3H4X post-SCF
corrections, with Rust, Python-native, ASE and command-line interfaces.

**Feature-complete.** pm6-rs is feature-complete as of 1.0.0. No further features will be added.

- Author: ss0832
- License: GPL-3.0-or-later
- Pure Rust linear algebra (`faer` + `rayon`); **no LAPACK/BLAS**.

## Scope and validation status

Validated against the **MOPAC v23.2.5** oracle (openmopac/mopac, Apache-2.0);
parameters are extracted from the same release.

| Capability | Checked against |
|---|---|
| SCF energy (RHF + UHF), heats of formation | MOPAC, 246 molecules, ions and radicals with elements up to Bi, s, p and d: 230 agree to 2e-3 kcal/mol or better. In the other 16 pm6-rs finds a state of lower or, for a degenerate one, equal energy; see below |
| Analytic gradient | MOPAC, and finite differences of the energy |
| Analytic Hessian, frequencies, IR intensities | finite differences of the gradient; MOPAC `FORCE` |
| L-BFGS optimization, P-RFO transition-state search | MOPAC minima |
| Mulliken charges, dipole vector, `⟨S²⟩` | MOPAC, all of the molecules above |
| Uniform electric field (molecules): energy, gradient, Hessian | MOPAC `FIELD=`, both signs, for s and p elements; with d orbitals the dipole and finite differences, since MOPAC's field leaves the p–d dipole out |
| Orbitals, molden export, orbital response | round trip through the file |
| SCF stability analysis | finite differences of the energy |
| Lanthanide sparkles | MOPAC, energies and gradients |
| D3 dispersion, H4 and X corrections; optional MM correction | MOPAC, ≤1e-5 kcal/mol |
| Periodic SCF at Γ and on a k-mesh, RHF + UHF, 1D/2D/3D | supercell at Γ ⇔ k-mesh; isolated molecule in a large cell |
| Periodic gradient, stress, Hessian, relaxation of ions and lattice | finite differences of the energy and the forces |
| Phonons from supercells and from perturbation theory (DFPT) | each other, and the analytic Hessian |
| Born charges, clamped-ion polarizability, `ε∞`, LO–TO splitting | molecular limits, sum rules, supercells |
| Charged cells, 1D/2D/3D | Madelung constants, size dependence |
| Divide-and-conquer (molecules and crystals): energy, gradient, stress | the full SCF |

MOPAC's own periodic mode (`Tv`) is a Γ-point calculation with its own treatment of the
long-range terms, so the periodic code is checked mainly by identities between independent
routes. `docs/scope.md` has the full list of capabilities *and limitations*.

### What to know when comparing with MOPAC

- **pm6-rs corresponds to MOPAC with the keyword `NOMM`.** Without that keyword MOPAC adds an
  empirical molecular-mechanics term to every peptide-like CO–NH bond, which stiffens its
  rotation. pm6-rs leaves it out by default, so energies, heats of formation, forces and
  frequencies of amides, peptides and proteins can differ from a MOPAC run without `NOMM`. The
  same term can be switched on: `mm_correction=True` in Python and ASE, `--mm-correction` on
  both command lines, `Pm6Options::mm_correction` in Rust. It is then part of the energy, the
  gradient, the Hessian, the stress and everything made from them.
- **Helium beside an element with d orbitals differs.** MOPAC's result then changes with the order of
  the atoms, by some kcal/mol; that of pm6-rs does not.
- **The lowest SCF state is searched for.** Where symmetry or a small gap lets the
  self-consistent iteration settle on a saddle point or an excited state, pm6-rs goes on to a
  lower one. For some radicals and transition-metal compounds MOPAC reports the higher state;
  `tests/mopac_oracle.rs` lists those that were found. `check_stability=False` switches the
  check of the result off. Neither program can prove that a state is the lowest, and a crystal
  has no such search.
- MOPAC's printed gradient is not the slope of its energy for the planar-nitrogen term and for D3.
  The gradient here is, so forces can differ a little where the energies agree.
- Elements are those that PM6 has parameters for; Ce–Yb without La and Lu are sparkles, that
  is, trivalent cores without orbitals.

### The H4 covalent gate is discontinuous

PM6-D3H4 selects a donor–H–acceptor triple only while the donor–H bond is
covalent (`rDH < 1.15 Å`), and drops the whole triple the instant that cutoff is
crossed. That is a genuine **jump discontinuity in the potential energy
surface** — 2.3–3.7 kcal/mol on an ammonium/water pair, a water dimer and a
formic acid dimer — and MOPAC behaves identically, so it belongs to the H4 model
rather than to this implementation. Where the energy jumps the gradient contains
a delta function and the Hessian does not exist, but automatic differentiation
cannot see a branch it did not take and returns a plausible number regardless.

- Default (`H4Smoothing::Mopac`): bit-exact MOPAC energies, discontinuous surface.
- `H4Smoothing::C2` / CLI `--h4-smoothing c2`: tapers the gate over the last
  0.05 Å with the C² switch the model already uses elsewhere, giving a
  differentiable surface for optimization, MD, Hessians and phonons. Outside
  that window the energy is bit-identical to MOPAC.

`pm6_rs::h4_discontinuity_warning` reports proximity to the gate; `pm6_rs_cli` warns
automatically for `gradient`, `optimize`, `saddle`, `frequencies` and `hessian`.

## Units

Internal computation uses **eV** and **Bohr** with MOPAC's 2018-CODATA model
constants (`src/constants.rs`). At the boundaries:

- The Rust API takes and returns **eV and Bohr**, with ΔH_f in kcal/mol.
- The Python-native API returns **atomic units** (Hartree, Bohr), plus convenience eV fields and
  ΔH_f in kcal/mol.
- The ASE calculator uses **eV / Å** (PM6 is natively eV, so no round-trip).

## Build

```sh
cargo build --release        # library + pm6_rs_cli
cargo test                   # unit + MOPAC-oracle regression tests
```

## CLI

```sh
pm6_rs_cli energy      water.xyz
pm6_rs_cli gradient    water.xyz
pm6_rs_cli optimize    water.xyz            # writes water.pm6opt.xyz
pm6_rs_cli frequencies water.pm6opt.xyz
pm6_rs_cli charges     water.xyz --charge 0 --multiplicity 1
pm6_rs_cli energy      dimer.xyz --method PM6-D3H4X   # PM6 | PM6-D3 | PM6-D3H4 | PM6-D3H4X
pm6_rs_cli energy      peptide.xyz --mm-correction    # as MOPAC without NOMM
```

```sh
# These two are in the Python command line only.
pm6-rs orbitals water.xyz --coefficients --window 3
pm6-rs molden   h2s.xyz                       # [GTO]; d elements included
pm6-rs molden   water.xyz --molden-basis sto  # the exact Slater primitives
```

`pip install pm6-rs-python` installs a command line of the same kind as `pm6-rs`. Periodic
runs read the cell from an extended-XYZ `Lattice="..."` header, or from `--cell`:

```sh
pm6-rs energy   examples/polyethylene.xyz --kpts 1,1,8
pm6-rs stress   examples/polyethylene.xyz --kpts 1,1,8
pm6-rs bands    examples/polyethylene.xyz --kpts 1,1,8 --path "0,0,0;0,0,0.5"
pm6-rs phonons  examples/polyethylene.xyz --kpts 1,1,8 --supercell 1,1,8
pm6-rs phonons-dfpt examples/polyethylene.xyz --kpts 1,1,8 --qpoints "0,0,0"
pm6-rs response examples/nacl.xyz --properties born,dielectric   # takes minutes
pm6-rs energy   big.xyz --dc --dc-buffer 12.0        # divide-and-conquer
```

Relaxing a cell — ions, lattice, or both:

```sh
pm6-rs optimize examples/polyethylene.xyz --kpts 1,1,8 --relax ions
pm6-rs optimize examples/polyethylene.xyz --kpts 1,1,8 \
       --relax all --cell-mask 0,0,1,0,0,0     # the c axis only
```

`optimize` and `saddle` that stop short print `Converged: False` (`false` in `pm6_rs_cli`), write
the last geometry and still end with exit status 0.

Which axes are periodic can be said in whichever way reads best, and a single `--kpts N`
means N points per periodic axis:

```sh
pm6-rs energy chain.xyz --cell "20 20 2.55" --pbc z       --kpts 8
pm6-rs energy chain.xyz --cell "20 20 2.55" --pbc FFT     --kpts 1,1,8
pm6-rs energy slab.xyz  --cell "4 4 30"     --pbc-z false --kpts 6
```

Every SCF control the library has is reachable too — `--max-scf`, `--e-tol`, `--p-tol`,
`--no-diis`, `--level-shift`, `--damping`, `--h4-smoothing`, `--projected`, `--strict`,
`--sanity`.

## Rust API

```rust
use pm6_rs::{Molecule, Pm6Parameters, Pm6Options, run_pm6};

let mol = Molecule::from_xyz_file("water.xyz", 0.0)?;
let params = Pm6Parameters::standard()?;
let r = run_pm6(&mol, &params, &Pm6Options::default())?;
println!("ΔHf = {} kcal/mol", r.heat_of_formation_kcal);
```

## Python

```sh
pip install maturin
maturin develop --release --features python   # or: pip install pm6-rs-python
```

```python
import pm6_rs
import numpy as np

numbers = [8, 1, 1]
positions = np.array([[0.0, 0.0, 0.0], [0.9584, 0.0, 0.0], [-0.24, 0.9278, 0.0]])

# charge, multiplicity and reference ("auto"/"rhf"/"uhf") are per-call arguments.
out = pm6_rs.single_point(numbers, positions, charge=0.0, multiplicity=1, reference="auto")
print(out["heat_of_formation_kcal"], out["charges"])

g = pm6_rs.gradient(numbers, positions)          # dE/dR (Hartree/Bohr and eV/Å)
f = pm6_rs.forces(numbers, positions)            # −dE/dR
h = pm6_rs.hessian(numbers, positions)           # Hartree/Bohr², 3N×3N
w = pm6_rs.frequencies(numbers, positions)       # cm⁻¹ (evaluate at a minimum)

# With MOPAC's correction for CO-NH bonds (MOPAC without NOMM); off by default.
out = pm6_rs.single_point(numbers, positions, scf={"mm_correction": True})
```

### Periodic

```python
cell = [[20.0, 0.0, 0.0], [0.0, 20.0, 0.0], [0.0, 0.0, 2.55]]   # Å
pbc = (False, False, True)                                       # a 1D chain

r = pm6_rs.calculate(numbers, positions, cell=cell, pbc=pbc, kpts=(1, 1, 8))
print(r["energy_ev"], r["stress_voigt_ev_per_angstrom3"])   # Voigt: xx yy zz yz xz xy

ph = pm6_rs.phonons(numbers, positions, cell, pbc=pbc,
                    supercell=(1, 1, 8), kpts=(1, 1, 8))
print(ph["frequencies_cm"][0], ph["decay_ratio"])

# Relax the ions, or the lattice, or both.
out = pm6_rs.relax_cell(numbers, positions, cell, pbc=pbc, kpts=(1, 1, 8),
                        relax="all", cell_mask=[0, 0, 1, 0, 0, 0])
print(out["cell_angstrom"][2][2], out["max_stress_ev_per_angstrom3"])
print(out["cutoff_shell_crossed"])   # did it walk over the lattice-parameter step?
```

An explicitly given `kpts` is **checked**: a mesh whose Born–von Kármán supercell does not clear
the integral cutoff by the extent of a bonded group is refused rather than answered. Methane in a 6 Å
cell at `kpts=(2,2,2)` would return −205.86 eV against a converged −177.17. `allow_undersampled_cell=True` overrides it, which is the right choice
when the mesh is deliberately coarse (comparing an analytic derivative against a finite
difference of its own energy, say).

`charge` is the net charge **per cell**, and `heat_of_formation_kcal` is `None` —
ΔH_f is not defined per cell. `kpts=None` picks a mesh from the cell rather than
defaulting to Γ, which is *wrong* (not merely coarse) on a small cell.

### ASE

```python
from ase.build import molecule
from pm6_rs.ase import PM6

atoms = molecule("H2O")
atoms.calc = PM6(charge=0, multiplicity=1, reference="auto")   # mm_correction=False
print(atoms.get_potential_energy())   # eV
print(atoms.get_forces())             # eV/Å
print(atoms.calc.get_gradient())      # eV/Å  (= −forces)
print(atoms.calc.get_hessian())       # eV/Å², 3N×3N
```

The calculator reads `atoms.cell` and `atoms.pbc`, so a periodic system needs no
extra arguments, and `get_stress()` returns ASE's six-component Voigt vector in
eV/Å³ — enough for `StrainFilter`, `FrechetCellFilter` and `ase.md.npt.NPT`:

```python
from ase import Atoms
from ase.filters import FrechetCellFilter
from ase.optimize import BFGS

# Polyethylene: one C2H4 unit per cell, periodic along z only.
atoms = Atoms("C2H4",
              positions=[[0.000, 0.635, 0.000], [0.000, -0.635, 1.275],
                         [0.876, 1.235, 0.000], [-0.876, 1.235, 0.000],
                         [0.876, -1.235, 1.275], [-0.876, -1.235, 1.275]],
              cell=[20.0, 20.0, 2.55], pbc=(False, False, True))
atoms.calc = PM6(kpts=(1, 1, 8))

# mask relaxes the c axis only, which is the one that is periodic.
BFGS(FrechetCellFilter(atoms, mask=[0, 0, 1, 0, 0, 0])).run(fmax=0.05)
print(atoms.cell[2, 2])          # 2.529 A  (experiment: 2.53 A)
print(atoms.get_stress()[2])     # -2.6e-4 eV/A^3, i.e. relaxed
```

Ten BFGS steps, 7 s. The relaxed repeat lands on the experimental polyethylene
*c*-axis, which nothing in the calculation was fitted to.

## Attribution

`pm6-rs` is an independent Rust implementation, but the science in it is not
original to this project. Four upstreams are involved, each with its license
text and a notice naming the exact files here that came from it:

| upstream | license | what came from it | notice |
|---|---|---|---|
| [MOPAC](https://github.com/openmopac/mopac) v23.2.5 | Apache-2.0 | the PM6 parameter tables in `src/data/`, the reference algorithms reimplemented across `src/`, and the oracle every numeric claim on this page is measured against | [`third_party/mopac/NOTICE`](third_party/mopac/NOTICE) |
| [PySEQM](https://github.com/lanl/PYSEQM) | BSD-3-Clause | the closed forms and frame convention for the s/p two-centre integrals in `src/integrals.rs` | [`third_party/pyseqm/NOTICE`](third_party/pyseqm/NOTICE) |
| `dftd3` (through MOPAC) | see notice | the D3 model and its `C6` / `r0ab` / `r2r4` reference tables | [`third_party/dftd3/NOTICE`](third_party/dftd3/NOTICE) |
| `h_bonds4` (through MOPAC) | see notice | the H4 hydrogen-bond and X halogen-bond corrections | [`third_party/h_bonds4/NOTICE`](third_party/h_bonds4/NOTICE) |

MOPAC is not vendored here and is not required to run `pm6-rs`; it is required
to re-run the oracle in `tools/oracle/`. Its copyright notice — *Molecular
Orbital PACkage (MOPAC), Copyright 2021 Virginia Polytechnic Institute and
State University* — is retained in full at
[`third_party/mopac/NOTICE`](third_party/mopac/NOTICE), and every licence text
and notice under `third_party/` ships inside the wheel as well as the source
distribution. See
[`third_party/README.md`](third_party/README.md) for the index and
[`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md) for the same material
organised by what it is rather than where it came from.

## References

- J. J. P. Stewart, *J. Mol. Model.* **13**, 1173 (2007) — PM6.
- W. Thiel, A. A. Voityuk, *J. Phys. Chem.* **100**, 616 (1996) — MNDO-d.
- S. Grimme et al., *J. Chem. Phys.* **132**, 154104 (2010) — D3.
- J. Řezáč, P. Hobza, *J. Chem. Theory Comput.* **8**, 141 (2012) — H4.
- J. Řezáč, P. Hobza, *Chem. Phys. Lett.* **506**, 286 (2011) — X (halogen).
- G. Zhou et al., *J. Chem. Theory Comput.* **16**, 4951 (2020) — PySEQM.
- J. E. Moussa, J. J. P. Stewart, *J. Open Source Softw.* **11**(119), 8025 (2026) — MOPAC.
