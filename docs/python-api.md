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

## External electric field

Every molecular entry point takes `electric_field=[Fx, Fy, Fz]` in **V/Å**, or `None`
(the default). The field enters the SCF, so the energy, the analytic gradient and the
analytic Hessian all carry it, and so do `optimize`, `optimize_transition_state`,
`frequencies` and the divide-and-conquer engine.

The convention is `E = −µ·F`, so the induced dipole is parallel to the field and the
polarizability comes out positive.

> **MOPAC's `FIELD=` keyword is the negative of this vector.** Measured on water,
> `dE/dF_MOPAC = +µ` to six significant figures. A triple copied from a MOPAC input must
> be negated. Passing the same numbers to both codes reverses the linear term while the
> quadratic (polarizability) term still agrees — so a one-sided comparison will not
> notice.

A field on a **periodic** cell raises `ValueError` rather than being ignored: a uniform
potential `−F·r` is not lattice-periodic, and a cell's dipole depends on its surface
termination, so there is nothing to compute. For a **charged** molecule the energy is
origin-dependent — physics, not a defect — and the origin is the coordinate origin, as
in MOPAC.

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

**pm6-rs corresponds to MOPAC with the keyword `NOMM`**: it leaves out the molecular-mechanics
term that MOPAC otherwise adds to every CO–NH bond, so results for amides and peptides can differ
from a MOPAC run without `NOMM`. To add it, pass `scf={"mm_correction": True}` to any function
here, `PM6(mm_correction=True)` in ASE, or `--mm-correction` on the command line. It combines with
every `method`, and with crystals and divide-and-conquer, and is part of the energy, forces,
stress, Hessian and phonons.

```python
r = pm6_rs.single_point(numbers, positions, scf={"mm_correction": True})
```

### Periodic and divide-and-conquer arguments

Which engine runs is decided by the arguments, not by a mode flag. Not every periodic entry
point takes every argument, and the last column says which — the table used to claim they all
did:

| argument | values | meaning | taken by |
|---|---|---|---|
| `cell` | `None` (default) or a 3×3 array in Å | lattice vectors; `None` = molecule | all |
| `pbc` | `(True, True, True)` | which axes are periodic | all |
| `kpts` | `None` (auto) or `(n1, n2, n3)` | Monkhorst–Pack mesh, Γ-centred | all |
| `allow_undersampled_cell` | `False` (default) | override the refusal of a mesh that is too coarse | all |
| `smearing` | `None`, `"fermi-dirac"`, `"gaussian"` | fractional occupation | all |
| `smearing_width_ev` | float, default `0.01` | smearing width | all |
| `charged_cell` | `"background"` (default), `"makov-payne"`, `"none"` | finite-size treatment when `charge ≠ 0`; Makov–Payne for three periodic axes only | all |
| `dc` | `None` or a dict | divide-and-conquer settings | `calculate`, `stress` |
| `scf` | `None` or a dict | SCF and Hessian settings | all |

| `cell` | `dc` | engine |
|---|---|---|
| `None` | `None` | molecular |
| `None` | set | linear-scaling molecular |
| set | `None` | zone-sampled periodic (`kpts=(1,1,1)` is Γ) |
| set | set | periodic divide-and-conquer |

For a periodic system `charge` is the net charge **per cell**, and
`heat_of_formation_kcal` is `None` — ΔH_f is not defined per cell.

`kpts=None` does *not* mean Γ. Γ is wrong, not merely coarse, on a cell smaller
than the integral cutoff: with one k-point an atom exchanges with its own image
using the full on-site density, an error of electron volts. Left unset, the mesh
is chosen from the cell so that it is dense enough, and a denser one is taken where the atoms turn
out to share electrons over a longer distance. This keeps atoms from meeting the images of their
partners, and no more: **for a metal or a small gap the automatic mesh is not converged** (0.05 to
0.3 eV per atom for chains, 0.02 for Al), and a chain without a gap can come out with one. Converge
`kpts` there yourself. The mesh can also change with the
geometry: name one for molecular dynamics, a scan, a relaxation, or `phonons_dfpt` at a zone
boundary. `pm6_rs_cli energy` prints the mesh it took. A given mesh that is too
coarse is refused. In `phonons` a given mesh is still that of the primitive cell and is
folded onto the supercell; `None` means the Γ point of the supercell.

Divide-and-conquer fills all levels from one Fermi energy. It refuses a system where that leaves a
level partly filled, as in a crystal of atoms or radicals like OH with a degenerate level (a molecule
that fits into one region gets the full SCF), and a crystal whose
levels around that energy are less than 2.5 eV apart. A metal can slip through: see
[`scope.md`](scope.md).

The `dc` dict accepts `core_size`, `buffer_radius`, `integral_cutoff`,
`far_field_theta`, `fermi_width_ev` and `damping`. Below ~98 atoms (chains) or a
few thousand (bulk) the dense path is both faster and exact — see
[`dc.md`](dc.md).

---

## `pm6_rs.native`

Every function takes `numbers` — a length-`N` sequence of atomic numbers — and `positions`,
an `(N, 3)` array in **Ångström**, and returns a `dict`.

The **molecular** entry points then take
`(charge=0, multiplicity=1, reference="auto", method="pm6")` in that order. The **periodic**
ones — `stress`, `phonons`, `band_structure`, `phonons_dfpt`, `periodic_hessian` — take the
required `cell` (and `path` or `qpoints` where they need one) *before* `charge`, so the
positional order is not the same. Pass them by keyword; a positional call written from the
molecular order misbinds silently.

`scf=None` is accepted by every entry point, molecular and periodic alike: a dict of SCF and
Hessian settings — `max_scf`, `e_tol`, `p_tol`, `use_diis`, `level_shift_ev`, `damping`,
`check_stability` (molecules only; on by default), `mm_correction`, `hessian_memory_mb`,
`hessian_cutoff`, `h4_smoothing`, `cphf_max_iterations`, `cphf_tolerance`. An unknown key raises and names the valid ones, so a typo does not leave the default quietly in
place. It was reachable only from `calculate` before 0.2.4.

The last two are new in 0.2.6 and govern the **coupled-perturbed** solve that every Hessian,
polarizability and Born charge runs — four compile-time constants in two files until then, so a
stiff reference could exhaust the cap with no way to ask for more:

```python
pm6_rs.hessian(numbers, positions, scf={"cphf_max_iterations": 600})
```

`cphf_tolerance` defaults to `None`, meaning *each solver's own default*, because the molecular
and k-point solvers measure different residuals (`‖r‖ ≤ tol·max(‖b‖,1)` on the occupied–virtual
amplitudes at `1e-9`, against `‖r‖ < tol·‖g‖` over all `k` at `1e-10`). Passing a number
overrides both. `phonons_dfpt` has its own `max_iterations` and `tolerance` and
does not read these two. The polarizability and the Born charges of a crystal stop at an absolute
change of the density, so a tolerance above 1e-6 costs accuracy there. `hessian_cutoff` is for
molecules and has no effect in `periodic_hessian`.

### `single_point(...) -> dict`
Keys: `energy_hartree`, `energy_ev`, `heat_of_formation_kcal`, `electronic_ev`,
`core_ev`, `charges` (Mulliken, e), `dipole_debye` (`[x, y, z]`), `homo_ev`,
`lumo_ev`, `converged`, `unrestricted`. The dipole of an ion is about its centre of mass, while
the energy in a field, `E = −µ·F`, takes it about the origin of the coordinates.

### `gradient(...) -> dict`
Analytic Hellmann–Feynman nuclear gradient `dE/dR`. Keys: `energy_hartree`,
`energy_ev`, `heat_of_formation_kcal`, `gradient_hartree_per_bohr` (`(N, 3)`),
`gradient_ev_per_angstrom` (`(N, 3)`).

### `forces(...) -> dict`
Forces `= −dE/dR`. Keys: `energy_hartree`, `energy_ev`, `heat_of_formation_kcal`,
`forces_hartree_per_bohr`, `forces_ev_per_angstrom`.

### `optimize(...) -> dict`
L-BFGS geometry optimization on the analytic gradient. Keys:
`positions_angstrom` (`(N, 3)`), `energy_hartree`, `energy_ev`,
`heat_of_formation_kcal`, `max_gradient_ev_per_bohr`, `converged`, `iterations`,
`engine`.

`stability_every=n` runs an SCF stability analysis every `n` energy evaluations, beginning with the first
(`0`, the default, runs none) and adds `stability_curvature_ev`,
`stability_stable`, `stability_converged` and `stability_unstable_checks`.

> **It reports; it does not repair.** A geometry optimization is a search on *one*
> energy surface, and which SCF solution the wavefunction sits in is what defines
> that surface. Switching to a lower solution part-way through moves the surface
> discontinuously: the L-BFGS curvature history was built on the old one, and the
> line search compares energies across the jump. The optimizer would still converge
> to something, with nothing in the output to say it had. So the check reports, and
> the repair — `stability(..., follow=True)` — belongs *before* the optimization.
> A non-zero `stability_unstable_checks` means part of the relaxation ran on a
> wavefunction that is not a minimum.

### `stability(..., follow=False, external=False, max_follows=4, tolerance=1e-6, max_iterations=60, negative_threshold=1e-4) -> dict`
**SCF stability analysis: is the converged solution a minimum, or a saddle?**

An SCF iteration finds a *stationary* point of the energy with respect to
occupied–virtual orbital rotations, and has no way to tell a minimum from a saddle.
Where several solutions lie within a few eV — an open-shell transition metal is the
standard case — which one it lands in is decided by the initial guess and the mixer
rather than by the physics.

This diagonalizes the **orbital Hessian**, the same operator the coupled-perturbed
solver inverts, and returns its lowest eigenvalue scaled to the energy: the curvature
`d²E/dt²` along the softest real occupied–virtual rotation. Positive is a minimum,
negative a saddle.

`follow=True` does something about it — rotate the orbitals along the downhill
eigenvector, re-converge, repeat up to `max_follows` times. A follow is kept only when
it lands somewhere **lower**, so this can never return a worse solution than the plain
SCF.

Keys: `curvature_ev`, `stable`, `converged` (whether the *eigenvalue* converged),
`iterations`, `follows`, `lowered_ev`, `energy_ev`, `heat_of_formation_kcal`,
`charges`, `unrestricted`.

```python
import pm6_rs
H4 = ([1, 1, 1, 1], [[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0]])

plain = {"check_stability": False}      # or the calculation leaves the saddle by itself
pm6_rs.stability(*H4, scf=plain)
# curvature_ev = -4.636197, stable = False, energy_ev = -50.435620

pm6_rs.stability(*H4, scf=plain, follow=True)
# curvature_ev = +4.628260, stable = True, energy_ev = -51.015139,
# follows = 1, lowered_ev = 0.579519
```

**Channels.** This is the classification of Seeger and Pople (*J. Chem. Phys.* **66**,
3045, 1977):

| channel | rotation | operator | available |
|---|---|---|---|
| singlet, real | RHF → RHF | `A + B`, full `G` | ✅ default for a closed shell |
| triplet, real | RHF → UHF (`κ_α = −κ_β`) | `A + B`, **exchange only** | ✅ `external=True` |
| UHF internal | UHF → UHF | `A + B`, both spin blocks | ✅ default for an open shell |
| real → complex | — | `A − B` | ❌ not implemented |

Only exchange survives in the triplet channel because the rotation moves the two spin
channels oppositely: the perturbation is then a pure *spin* density, `ΔP_total = 0`, and
the Coulomb operator cannot see it. That cancellation is why an RHF solution can be a
perfectly good minimum against singlet rotations and still sit on a hill with respect to
breaking spin symmetry.

`external=True` adds `triplet_curvature_ev` and `triplet_stable` (closed-shell input
only; the result for an unrestricted solution comes without them).
Combined with `follow=True` it will **switch to an unrestricted reference** when that
reaches a lower solution, setting `switched_to_uhf` and recording it in `warnings`.

```python
H2 = ([1, 1], [[0, 0, 0], [0, 0, 2.4]])          # a stretched bond

pm6_rs.stability(*H2, external=True)
# stable = True            <- no lower *closed-shell* solution exists
# triplet_stable = False, triplet_curvature_ev = -31.86

pm6_rs.stability(*H2, follow=True, external=True)
# switched_to_uhf = True, energy_ev = -22.533257 (3.561 eV lower)
# spin_squared = 0.9888, spin_contamination = 0.9888
```

> **A negative triplet curvature is ordinary, not a defect.** Every stretched bond has
> one; it is the textbook failure of restricted Hartree–Fock to dissociate correctly,
> not a flaw in the solution the SCF found. That is why `external` is off by default and
> why taking the switch is warned about: an unrestricted energy is not comparable with a
> restricted one, and the returned solution is no longer a spin eigenfunction. Check
> `spin_contamination`.

A molecular calculation leaves saddles by itself, and looks for lower states where the
gap is small or the shell open, so `stable` is `False` here only after
`scf={"check_stability": False}`. Without that option this adds the curvature and the
triplet channel.

Also reachable from the ASE calculator as
`PM6.get_stability(atoms, follow=False, external=False)`, which caches per geometry
like the other extras. It does **not** change what the calculator reports: take
`energy_ev` from the returned dict to use a solution that `external=True` led to. A periodic cell is refused.

### `⟨S²⟩` and spin contamination
The result of an **unrestricted** run on a molecule carries `spin_squared`,
`spin_squared_exact` (`S_z(S_z+1)` for the requested multiplicity) and
`spin_contamination` (the difference). A closed-shell run omits them — `⟨S²⟩` is
exactly zero there by construction, and a key that is always zero invites being read as
a measurement.

A UHF determinant is not an eigenfunction of `S²`, and the contamination is the standard
measure of how far the answer is from the spin state that was asked for: a methyl radical
gives `0.7541` against an exact `0.75`, while a broken-symmetry singlet gives `0.9888`
against an exact `0`. In NDDO the computation is unusually direct — the working basis is
orthonormal, so the α/β MO overlap is `Cᵀα Cβ` with no overlap matrix in the middle.

### `optimize_transition_state(..., max_iter=100, gtol=1e-3, follow_mode=0) -> dict`
Transition-state (first-order saddle point) search by **P-RFO** on the analytic
Hessian: ascends the selected Hessian mode while minimizing along all others, with
translations/rotations projected out at every step. The input geometry must already
be a reasonable transition-state guess — this is a *local* saddle search, not a
reaction-path finder. Keys: `positions_angstrom`, `energy_hartree`, `energy_ev`,
`heat_of_formation_kcal`, `converged`, `iterations`, and `n_negative` (should be `1`
for a genuine transition state; of an unconverged search it is that of the step before the geometry
returned).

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

### `calculate(..., cell=None, pbc=(True,True,True), kpts=None, smearing=None, smearing_width_ev=0.01, charged_cell="background", allow_undersampled_cell=False, dc=None, forces=True, electric_field=None, scf=None, strict=False) -> dict`
Energy, forces and — for a periodic cell — stress, through one entry point.
Keys: `engine` (which of the four ran), `energy_ev`, `energy_hartree`,
`forces_ev_per_angstrom`, `charges`, `iterations`, `converged`, `unrestricted`,
`sanity` (see below), plus `stress_voigt_ev_per_angstrom3` (Voigt,
`xx yy zz yz xz xy`), `fermi_ev`, `electronic_entropy_ev`,
`electronic_free_energy_ev` and `energy_zero_broadening_ev` when periodic, and
`subsystems` when divide-and-conquer ran.

### `stress(numbers, positions, cell, ...) -> dict`
The energy and the stress, which it requires where `calculate` has it as an option. Without
`sanity` and `gradient_ev_per_angstrom`, and with `stress_ev_per_bohr3` beside the Voigt vector.

A stress is a force over a face of the cell. In a chain or a slab the vacuum is part of that face,
so give all three lattice vectors if the number is to mean something; a missing one is replaced by
a vector that does not change the energy.

### `relax_cell(numbers, positions, cell, pbc=..., relax="ions", cell_mask=None, ..., max_iter=200, fmax=1e-3, smax=1e-5) -> dict`
Relaxes the ions, the lattice (`"cell"`) or both (`"all"`) of a crystal. `cell_mask` is six
booleans in the order `xx yy zz yz xz xy`. `fmax` is in eV/Bohr and `smax` in eV/Bohr³. For a chain
or a slab `smax` and `max_stress_ev_per_angstrom3` count the space that the atoms fill and not the
vacuum, so they are larger than the components of `stress_voigt_ev_per_angstrom3`. The keys
of the result name their units: `positions_angstrom`, `cell_angstrom`, `energy_ev`,
`max_force_ev_per_angstrom`, `max_stress_ev_per_angstrom3`, `stress_voigt_ev_per_angstrom3`,
`converged`, `iterations`, `cutoff_shell_crossed` (see [`scope.md`](scope.md)) and `kpts_needed`,
which is `None` or the mesh that the relaxed cell would need.

### `phonons(numbers, positions, cell, pbc=..., supercell=(2,2,2), qpoints=None, kpts=None, displacement_bohr=0.01, temperature_k=298.15, eigenvectors=False) -> dict`
Force constants from supercell finite differences of the analytic periodic
forces, then `D(q)` by Fourier transform. Keys: `frequencies_cm` (one list per
`q`), `qpoints`, `qmesh`, `decay_ratio`, `acoustic_residual_cm`,
`zero_point_energy_ev`, `vibrational_free_energy_ev`, and for the imaginary modes that those two
leave out `n_imaginary_skipped` and `lowest_imaginary_cm`.

`supercell` sets the range of `Φ(T)`; `kpts` sets how well the electronic
structure is converged at each displacement. They are independent — see
[`pbc.md`](pbc.md#supercell-size-and-zone-sampling-are-separate-choices).
Check `decay_ratio`: it says whether `Φ` decayed inside the supercell, and a
value near 1 means the branches between commensurate `q` are not to be believed.

`eigenvectors=True` adds `eigenvectors_real` and `eigenvectors_imag`: the mass-weighted
polarization vectors, one **column** per mode, indexed `[q][row][mode]` — the same convention
[`phonons_dfpt`](#phonons_dfpt) uses. Off by default because they are `3N × 3N` per `q`. Before
0.2.6 this route returned frequencies only, so animating a supercell mode meant going through
DFPT or rebuilding `D(q)` by hand. `PM6.get_phonons(..., eigenvectors=True)` takes the same
argument.

```python
r = pm6_rs.phonons(z, x, cell, qpoints=[[0, 0, 0]], eigenvectors=True)
v = np.array(r["eigenvectors_real"][0])          # (3N, 3N), columns are modes
displacement = v[:, mode].reshape(-1, 3) / np.sqrt(masses)[:, None]
```

### `phonons_dfpt(numbers, positions, cell, qpoints, pbc=..., kpts=None, ...) -> dict`
Phonons by perturbation theory, computed from the primitive cell at a cost that does
not depend on `q` — where [`phonons`](#phonons) is exact only at the `q` commensurate
with its supercell and interpolates between them.

> **`q` must lie on the k-mesh**: every component of `q · kpts` must be an integer, so
> `q = [0.25, 0, 0]` needs `kpts = [4, 1, 1]` or a multiple. A `q` between mesh points
> is refused — the self-consistent response is not defined there and the iteration
> diverges rather than degrading. Use a finer mesh, or `phonons` for a free choice of `q`.

`qpoints` is a sequence of fractional reciprocal coordinates. Keys: `modes` (one
entry per `q`, each with `q`, `frequencies_cm`, `acoustic_residual_cm`, `iterations`,
`converged`), `converged` and `residual` for the set, and `engine`.

> **Check `acoustic_residual_cm` before trusting a spectrum.** At `q = 0` translational
> invariance puts the acoustic modes at exactly zero for *any* geometry, so this measures the
> approximations rather than the physics — and it is by far the most sensitive thing in the
> result to an error in the derivatives. It does not tell whether the k-mesh is dense enough:
> compare two meshes for that. It is `None` away from `q = 0`, where there is no acoustic
> branch at zero to compare against.
>
> The guard of the SCF refuses a mesh whose supercell does not clear the integrals. A mesh that
> passes it can still be too coarse for a spectrum.

RHF and UHF, in 1D, 2D and 3D. The long-range monopole term has a kernel per
dimension — 3D Ewald, the Parry bracket for a slab, a direct sum for a wire — and only
in 3D does it open at the zone centre. A slab closes linearly in `|q|` and a wire as
`q² ln(1/q)`, so neither has LO–TO splitting; asserting one there would be asserting
false physics. See [`pbc.md`](pbc.md#perturbation-theory-at-arbitrary-q).

`long_range="off"` switches off **both** halves of that term: the classical
`q_a q_b ∇∇v` force constants at frozen charges, and the response channel — a displacement
changes the Madelung potential even at frozen charges, and the response density changes the
charges that make it. Only the first existed before 0.2.6, and the classical half double
counted every pair inside the integral cutoff. At the zone centre of a polar chain the two
corrections together move `D(0)` from `3.9e-2` to `1.6e-3 eV/Bohr²` against the analytic
k-point Hessian, which is that reference's own finite-difference noise.

### `response_properties(numbers, positions, cell, pbc=..., kpts=None, properties=None, origin_sensitivity=False, ...) -> dict`
Born effective charges, the clamped-ion polarizability, and the high-frequency dielectric
tensor of a cell.

`properties` picks what to compute — any of `"born"`, `"polarizability"`, `"dielectric"` —
and defaults to `["born", "dielectric"]`. Each costs its own set of coupled-perturbed solves,
so asking for all three when you wanted one is a threefold bill.

| key | meaning |
|---|---|
| `born_charges` | `Z*_{a,αβ} = ∂µ_α/∂u_{aβ}`, indexed `[atom][α][β]`, in electrons |
| `born_charge_sum_rule_e` | `max\|Σ_a Z*_a − δ_αβ Q\|`; zero for an exact response |
| `polarizability_bohr3` | `α_{αβ} = ∂µ_α/∂F_β`, clamped-ion, in Bohr³ |
| `polarizability_asymmetry_bohr3` | `max\|α_αβ − α_βα\|` before symmetrisation |
| `dielectric_tensor` | `ε∞ = 1 + 4πα/Ω` |
| `origin_sensitivity` | only with `origin_sensitivity=True`; see below |

`Z*` is **not** the Mulliken charge and is **not** symmetric in `αβ`. The difference is the
charge that flows when the atom moves, which is the whole content of the quantity — for a
rigid-ion model it would be `δ_αβ Q_a` and there would be nothing to compute.

The two residuals are reported rather than imposed. Both are exactly zero for a perfectly
solved response, so what comes back measures how well it was solved; a routine that quietly
subtracted them would destroy the cheapest available check on its own output.

> **`dielectric_tensor` is 3-D only.** For a slab or a chain the depolarizing field of a
> longitudinal mode is not `4πP/Ω` — it depends on the field's orientation relative to the
> vacuum — and no single tensor expresses that. The call raises there, naming
> `properties=["polarizability"]`, which is well defined in any dimensionality because it is a
> property of the cell's contents rather than of the array.

> **Open shell**: all three work for an unrestricted cell. Every one of them is
> the dipole of a response density from the same spin-resolved solver — `Z*` on the
> response to a displacement, `α` on the response to a field — so Coulomb sees `Δp^α + Δp^β`,
> exchange sees only its own spin, and the two channels are iterated as the one coupled fixed
> point they are. `α` on a methyl radical matches an unrestricted finite-field calculation to
> 8e-7 Bohr³.
>
> One caveat that is about the *system* and not the code: a radical whose singly-occupied
> orbital is one of a **degenerate** pair (OH, NO, …) has no well-defined UHF field response
> perpendicular to the axis — the solution has to pick one of the degenerate orbitals and the
> response runs through a vanishing energy denominator. Expect disagreement with any other code
> there, including between two runs of this one.

**The position operator, and what `origin_sensitivity` measures.** A uniform field is not a
periodic perturbation: `F·r` grows without bound, so it has no representation on a lattice. Its
matrix elements between occupied and empty bands do, through the commutator of the Hamiltonian
with the position, and those are what is used. They hold the positions of the atoms and the
dipoles between the orbitals of one atom, as the molecular dipole does, and only differences of
positions enter. So neither the image given for an atom nor the size of the cell matters.
`origin_sensitivity=True` moves the origin, wraps the atoms back into the cell and reports the
largest relative change in `α`; it measures convergence and is next to zero. Up to 0.2.7 the
operator was cut at the cell boundary, and `α`, `ε∞` and `Z*` of any crystal that is bonded
across it were wrong.

A metal is refused, because it screens a static field completely.

For the **LO–TO splitting** built from these, see [`pbc.md`](pbc.md#lo-to-splitting). It
belongs to the supercell route in [`phonons`](#phonons) and must never be applied on top of
`phonons_dfpt`, whose `D(q)` already carries the long-range term.

### Physical validity checks

Every result from `single_point` carries a `sanity` list. Each entry has `check`,
`severity` and `detail`:

```python
r = pm6_rs.single_point(numbers, positions)
for finding in r["sanity"]:
    print(finding["severity"], finding["check"], finding["detail"])
```

A **violation** breaks an exact identity and raises rather than being reported — no
physically odd system produces one, so it means something is wrong. A **suspicion** is a
bounded quantity outside its plausible range and is reported; pass `strict=True` to raise
on either.

The checks live in `pm6_rs::sanity` on the Rust side and run at the API boundary rather
than inside the solvers, because a solver knows only whether its own iteration converged.
See `docs/scope.md` for what the layer can and cannot catch.

### `orbitals(...) -> dict`
Converged molecular orbitals. Keys: `mo_energies_ev`, `mo_energies_hartree`,
`mo_coefficients` (`[ao][mo]`), `n_occupied`, `homo_ev`, `lumo_ev`,
`homo_lumo_gap_ev`, `unrestricted`, `converged`. An open shell repeats the first
four under a `beta_` prefix, and `homo_ev`/`lumo_ev` are the frontier orbitals over
**both** spins — not the alpha channel alone.

Coefficients are in NDDO's orthonormal minimal basis; see `molden` for what that
does and does not mean.

### `molden(..., vibrations=False, step=1e-3) -> str`
The wavefunction as a molden-format string: `[Atoms]`, the basis, `[MO]` (both spins), and —
with `vibrations=True`, which costs an analytic Hessian — `[FREQ]`, `[FR-COORD]` and
`[FR-NORM-COORD]`.

By default the basis is written as `[GTO]`, a Gaussian expansion of PM6's Slater functions that
is computed for each exponent; Jmol, Avogadro and VMD read it and d shells are included. The
`[STO]` form holds the Slater functions exactly, but few programs read it and it cannot hold a d
shell, which is refused there.

> NDDO works in an **orthonormal** basis. The coefficients are transformed by `S^{−1/2}`, so
> that they belong to the basis that the file declares.

### `dipole_derivatives(...) -> dict`
The atomic polar tensor `∂µ/∂R`, uncontracted. Keys: `dipole_derivatives_e`
(`3N × 3`, units of `e`, row `3a+β`), `charges`, `charge_sum_rule_residual_e`.

Computed by the interchange theorem — **three** coupled-perturbed solves in the
field rather than `3N` over the nuclei — so it costs far less than a Hessian.

Closed **and** open shell; the unrestricted case solves the coupled α/β response,
for s and p elements only.

### `ir_spectrum(..., step=1e-3) -> dict`
Infrared spectrum in both forms. Keys: `vibrational_frequencies_cm` and
`vibrational_intensities_km_per_mol` (genuine vibrations, translations/rotations
dropped); `frequencies_cm`, `intensities_km_per_mol`, `transition_dipoles` and
`mode_vectors` over all `3N` modes; `dipole_derivatives_e` for the dense raw
tensor; `n_zero_modes`.

`mode_vectors` are Cartesian displacements `L = M^{−1/2} v`, normalized so that
`Σ_i m_i |L_i|² = 1`, one mode per row (`[mode][coordinate]`). `step` has no effect: the
one case with a finite-difference Hessian, open shells with d elements, is refused here, because
their dipole derivatives are not available. That is the convention in which `∂µ/∂Q = APTᵀ·L` needs **no
further mass factor**.

**Expensive and lazy**: an analytic Hessian plus three field solves, never computed
as part of an energy or force evaluation.

### `orbital_response(...) -> dict`
First-order orbital response `U^b`, one matrix per nuclear coordinate — the
coupled-perturbed amplitudes the analytic Hessian contracts and then discards.
Keys: `u` (`3N` matrices, `n_virtual × n_occupied`), `n_occupied`, `n_virtual`,
`mo_energies_ev`, `mo_coefficients` (the orbitals that `u` refers to: their signs are those of
this run).

**Expensive in memory rather than time.** The Hessian deliberately streams these in
chunks so the full `O(3N·n_occ·n_vir)` set is never resident; asking for all of them
undoes that. The size is checked against the Hessian memory budget and refused up
front rather than discovered by an allocation failure. Closed shell only.

### `band_structure(numbers, positions, cell, path, ...) -> dict`
Eigenvalues along a list of fractional `q` points. Keys: `path`, `bands_ev` (one
list per point), `fermi_ev`, `band_gap_ev`.

### `periodic_hessian(numbers, positions, cell, pbc=..., kpts=None, ...) -> dict`
The analytic periodic Hessian at `q = 0`, in `hessian_hartree_per_bohr2`, closed or open shell.
This is what `get_property("hessian")` returns for a periodic system, and what
`pm6-rs hessian --cell …` prints.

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

# A radical cation
g = native.gradient(numbers, positions, charge=1, multiplicity=2)
```

### Transition-state example

```python
from pm6_rs import native

# HCN -> HNC isomerisation: H bridging C and N.
numbers = [6, 7, 1]
guess = [[0.00, 0.00, 0.00], [1.18, 0.00, 0.00], [0.55, 1.00, 0.00]]

ts = native.optimize_transition_state(numbers, guess, gtol=1e-4)
print(ts["converged"], ts["n_negative"])                    # True 1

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
PM6(charge=0, multiplicity=1, reference="auto", method="pm6",
    kpts=None, smearing=None, smearing_width_ev=0.01,
    charged_cell="background", allow_undersampled_cell=False, dc=None,
    electric_field=None, scf=None, strict=False, mm_correction=False, **kwargs)
```

`implemented_properties` = `["energy", "free_energy", "forces", "stress",
"charges", "dipole", "heat_of_formation_kcal", "hessian"]`. Energy, forces,
charges and dipole are computed eagerly and served through ASE's standard
accessors (`get_potential_energy`, `get_forces`, `get_charges`,
`get_dipole_moment`, and `get_property("heat_of_formation_kcal")`).

**The cell is read from the `Atoms` object.** A non-zero `atoms.cell` with any
`atoms.pbc` true selects the periodic path; there is no separate `cell` argument
to keep in step. `charge` is then the net charge per cell.

`get_stress()` returns the six-component Voigt vector in eV/Å³ in ASE's
`xx yy zz yz xz xy` order, so `StrainFilter`, `FrechetCellFilter`,
`ase.md.npt.NPT` (Nosé–Hoover + Parrinello–Rahman) and `nptberendsen` all work
directly — each of those is exercised in `tests/test_ase_npt.py`, checking not
only that the run completes but that the conserved quantity does not drift and
the equilibrium pressure matches the target.

`free_energy` is the smeared functional whose gradient is the force; `energy` is
the `E₀` extrapolation. With `smearing=None` they coincide unless levels are partly filled, as in a metal. Use `free_energy` for
anything that must be consistent with the forces, which is what ASE's optimizers
and dynamics take.

### Two free energies, and which is which

The smeared periodic SCF minimises the **Mermin** functional of the *electrons*,

```text
F_el = E_el − T·S_el
```

with `S_el` the entropy of the fractional orbital occupations the smearing produces. That is
what ASE receives as `free_energy`, and the native result reports its pieces as
`electronic_entropy_ev` (`−T·S_el`), `electronic_free_energy_ev` and
`energy_zero_broadening_ev` (`E₀ = E_el + ½(−T·S_el)`, what ASE receives as `energy`).

`phonons(...)` reports a **different** free energy: `vibrational_free_energy_ev`, the harmonic
free energy of the *nuclei*, summed over phonon modes at `temperature_k`, alongside
`zero_point_energy_ev`. It is a thermal correction on top of a converged electronic structure,
not a replacement for it, and the two are independent contributions to a thermodynamic total.

The prefixes are there because the names would otherwise differ by one word in the middle. A
test pins that an SCF result carries no vibrational free energy and a phonon result carries no
electronic one, so the distinction cannot quietly erode.

Before 0.2.4 neither `electronic_entropy_ev` nor `energy_zero_broadening_ev` crossed the
binding boundary at all, and ASE was handed `E_el` under both names — so `free_energy` was
short by the whole `−T·S_el` and inconsistent with the forces derived from it.

The **Hessian is lazy**: it is declared as a property but built only when
requested (`get_hessian()` / `get_property("hessian")`), never as part of an
energy/forces cycle, and then cached like any other ASE property.

| method | returns |
|--------|---------|
| `get_potential_energy(atoms=None)` | energy (eV) — ASE base class |
| `get_forces(atoms=None)`           | forces `(N, 3)` (eV/Å) |
| `get_charges(atoms=None)`          | Mulliken charges (e) — ASE base class |
| `get_dipole_moment(atoms=None)`    | dipole (e·Å) — ASE base class |
| `get_gradient(atoms=None)`         | `∂E/∂R` `(N, 3)` (eV/Å) — the negative of `get_forces` |
| `get_stress(atoms=None)`           | Voigt stress `(6,)` (eV/Å³), periodic only |
| `get_phonons(atoms=None, supercell=(2,2,2), qpoints=None, temperature_k=298.15, displacement_bohr=0.01)` | phonon dict, periodic only |
| `get_band_structure(path, atoms=None)` | eigenvalues along a k-path, periodic only |
| `get_hessian(atoms=None)`          | **raw** Cartesian Hessian `(3N, 3N)` (eV/Å²), lazy |
| `get_projected_hessian(atoms=None)`| Hessian with translations/rotations removed (eV/Å²) |
| `get_frequencies(atoms=None)`      | genuine vibrations (cm⁻¹), trans/rot excluded |
| `get_vibrations(atoms=None)`       | full projected analysis dict (incl. `n_imaginary`) |
| `optimize_transition_state(atoms=None, ...)` | P-RFO saddle search; updates `atoms` in place |
| `optimize(atoms=None, relax="ions", cell_mask=None)` | L-BFGS relaxation; updates `atoms` in place. For a crystal `relax` and `cell_mask` are those of `relax_cell` |
| `get_phonons_dfpt(qpoints, atoms=None, ...)` | phonons at any `q` of the k-mesh, periodic only |
| `get_orbitals(atoms=None)` | MO energies, coefficients, occupations, HOMO/LUMO |
| `get_molden(atoms=None, vibrations=False)` | molden-format string |
| `write_molden(path, atoms=None, vibrations=False)` | the same, straight to a UTF-8 file |
| `get_dipole_derivatives(atoms=None)` | atomic polar tensor `∂µ/∂R` (`3N × 3`, `e`), **lazy** |
| `get_ir_spectrum(atoms=None)` | IR intensities + the raw tensor, **lazy** |
| `get_orbital_response(atoms=None)` | first-order `U^b`, **lazy** |
| `get_stability(atoms=None, follow=False, external=False)` | SCF stability; molecular only. Does **not** change what the calculator reports |

These take `atoms` explicitly, or use the ones a previous calculation supplied. A
calculator that has not run yet has no atoms of its own and says so.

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
