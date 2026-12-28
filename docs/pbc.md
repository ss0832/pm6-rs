# Periodic boundary conditions

Γ point and k-point PM6 in one, two and three periodic dimensions, with analytic
gradients, analytic stress and phonons at arbitrary wavevector.

## Why the long-range part needs care

The NDDO two-electron integrals and the PM6 core–core repulsion are both
*screened* Coulomb forms,

```text
(ss|ss) = e² / √(R² + (ρ_A + ρ_B)²)
```

which look short ranged but are not: as `R → ∞` they approach `e²/R`. A lattice
sum of `1/R` is only conditionally convergent, so truncating it at a real-space
cutoff gives an answer that depends on how the truncation was done — badly wrong
for polar or charged cells. Every two-centre channel is therefore split as

```text
f(R) = [ f(R) − e²/R ]  +  e²/R
         \__________/      \___/
       decays like 1/R³     Ewald
       -> real-space cutoff
```

Only the **monopole–monopole** channel needs Ewald treatment. The dipole and
quadrupole channels of the Dewar–Sabelli–Klopman multipole model fall off as
`1/R³` and `1/R⁵` among themselves and are cut off with the integrals. The dipole of an atom
and the net charge of another interact as `1/R²`, which a cutoff does not sum exactly: in polar
slabs and crystals that leaves an error of some 10 meV per molecule at the default 30 Bohr (see
[`scope.md`](scope.md#limitations--what-is-not-there-stated-plainly)). The exponential and Gaussian pieces of the
core–core term are strictly short ranged.

### The monopole sum uses *net* charges, once

It is tempting to Ewald-sum the `Z_A Z_B / R` tail of the core–core term on its
own. That is wrong twice over, and both failures were measured before this was
settled:

* The cell is not neutral in *core* charge — water carries `ΣZ = 8` — so a
  core-charge Ewald invents a neutralising background that does not exist. The
  periodic total energy of an isolated water came out 41.2 / 20.6 / 10.3 eV above
  the molecular value for cells of 60 / 120 / 240 Bohr: an exact `1/L` signature.
* The remainder `Z_A Z_B[1/√(R²+ρ²) − 1/R] ≈ −Z_A Z_B ρ²/2R³` diverges
  logarithmically over a 3D lattice, at a steady ≈13.5 eV per cutoff doubling.

PM6 uses the **same** `ρ_AB` for the core–core, electron–core and
electron–electron monopole channels, so inside the integral cutoff they combine
to `q_A q_B · g(R, ρ_AB)` with `q = Z − n` the *net* atomic charge. The
long-range tail is therefore `q_A q_B / R` with net charges and belongs to a
single Ewald sum over the whole electrostatics. Both problems disappear: a
neutral cell has no background, and the residual `1/R³` coefficient is built from
`q ≈ 0.3` rather than `Z ≈ 6`.

## Dimensionality

`Cell` carries a per-axis periodicity mask, so 1D polymers, 2D slabs and 3D
crystals are one type rather than three code paths, and a molecule is the same
type with no periodic axis.

| dimension | method | notes |
|---|---|---|
| 3D | standard Ewald + neutralising background | |
| 2D | Parry slab Ewald | `G = 0` term has its own form |
| 1D | direct lattice sum | no screening; see below |

The 1D sum is deliberately **not** Ewald. Between two *neutral* cells separated
by `nL` the monopole term vanishes and the dipole–dipole term leads, so the
direct sum falls off as `1/n³`, converges absolutely, and a cutoff is a
controlled approximation. The correct 1D reciprocal form is an incomplete-Bessel
expression that is easy to get subtly wrong; a direct sum that can be checked
against its own convergence is the more trustworthy implementation.

Two consequences of that choice are worth knowing:

* Truncation is on **whole images**, counted from the nearest image of each pair, never on
  individual pair distances. A spherical pair cutoff would slice an image cell in half and
  leave a net charge. The rest of the sum is added in closed form, so that charged wires come
  out right too.
* The wire sum has its own range setting, `EwaldParams::wire_cutoff`, separate
  from `real_cutoff`. They mean different things: `real_cutoff` bounds a
  *screened* `erfc(αr)/r` sum, so half a cell width is generous, while the wire
  sum is unscreened and needs hundreds of cells. Sharing one field truncated the
  1D sum to a single cell whenever the parameters were resolved — which the
  energy never did, but the strain derivative did, and it was wrong by 3% of the
  total in 1D only.

## Charged cells

`Pm6Options::charge` is the **net charge per cell** for a periodic calculation
(and the molecular charge for a molecule). The electron count is
`N = Σ core_charge − charge`, so a charged cell needs no special handling in the
Fermi-level search — a neutral cell is just `charge = 0`.

A charged periodic cell has no finite Coulomb energy on its own; something must
neutralise it. `ChargedCellCorrection` says what:

| variant | meaning |
|---|---|
| `Background` (default) | uniform neutralising jellium. Finite and well defined, but keeps the `q²α_M/2L` monopole term, so it changes with cell size. |
| `MakovPayne` | background plus the Makov–Payne monopole correction, removing that leading finite-size term. 3D only. |
| `Forbid` | refuse to evaluate a charged cell, for when a silent background would be a modelling error. |

The cell-size dependence under `Background` is reported rather than hidden:
`EwaldResult::background_energy` carries it separately.

**The energy of a charged 1D wire needs a reference.** The potential of a charged line diverges
logarithmically with the transverse size of the system, so its energy is reported against a
stated transverse extent, the vacuum of the cell. Compare only wires with the same one, or remove
the dependence with `wire_log_coefficient`. Forces, and energies at fixed vacuum, are not affected.

The background and correction terms depend on the volume, so they **contribute to
the stress** even though they do not move atoms at fixed cell. That distinction
matters for elastic constants.

## Γ point versus k points

`run_pm6_periodic` (Γ only) is valid **only when no periodic image of any atom
lies within the integral cutoff.** This is a sharp criterion, not a guideline: at
Γ the real-space density matrix cannot decay, and violating the condition costs
eV rather than meV. Undersampled cells are therefore rejected rather than
answered, unless `allow_undersampled_cell` is set deliberately.

`run_pm6_kpoints` takes a primitive cell: sampling the zone is precisely what lets
the real-space density matrix decay. The supercell that the mesh stands for has to
clear the same distance, and a mesh that is too coarse for it is refused. A
reduced five-point mesh on the primitive cell reproduces the six-cell supercell Γ
energy to 2.8 × 10⁻¹⁰ eV.

Implementation notes that are easy to get wrong:

* Only `T = 0` and lexicographically positive translations are stored, since
  `H^{−T} = (H^T)ᵀ`. The Bloch sum is built from `H^T + (H^T)ᵀ` for the real part
  and `H^T − (H^T)ᵀ` for the imaginary part, so it is Hermitian **by
  construction**.
* NDDO integrals are `(μ_a ν_a | λ_b σ_b)` with both members of each charge
  distribution on the same atom *in the same cell*. So the Coulomb term reads the
  on-site block `P⁰_bb` while the exchange term reads `P^T`. The distinction is
  invisible at Γ, where the two coincide.
* The complex Hermitian eigenproblem is solved by a native complex solver. The
  embedding in a real symmetric `2N × 2N` matrix that it replaced is kept to check
  it against.

### Smearing

`Smearing::{None, FermiDirac, Gaussian}`, with the electronic entropy reported so
the free energy and the total energy stay distinguishable. Sharp filling needs
its own branch in the Fermi search: the electron count is a step function there,
and bisection converges onto a step edge where the count evaluates to the value
*below* the target. Sharp filling therefore fills levels in order and places the
level mid-gap, which is also where the band gap is read from.

#### Divide-and-conquer reports no entropy, and says so

On the **k-point** path an explicit smearing gives a real Mermin free energy: `entropy_ev`
carries `−TS`, ASE's `free_energy` is `E − TS`, and `energy` is the zero-broadening
extrapolation `E₀ = E + ½(−TS)`.

On the **divide-and-conquer periodic** path it does not. An explicit smearing request still
governs the occupations there — a caller asking for 0.1 eV gets 0.1 eV — but `entropy_ev` is
reported as `0.0`, so `free_energy` equals `energy`.

The reason is that the divide-and-conquer entropy is not the same sum. `S = Σ_k w_k Σ_i s(f_i)`
works because the k-mesh partitions the system's states exactly once; divide-and-conquer's
subsystems **overlap**, so every buffer atom's states appear in several of them. The density
handles that with per-atom partition weights, but a subsystem eigenvalue is delocalised across
its whole subsystem and has no atom whose weight it could inherit. Any choice would be an
invention, and a plausible wrong entropy is worse than an absent one.

Use `run_pm6_kpoints` (Python: `calculate(..., kpts=...)` without `dc=`) when the Mermin free
energy matters.

## Heat of formation is not defined

ΔH_f is a molecular quantity. Periodic results report total energy per cell and
per atom; `heat_of_formation_kcal` is absent from `PeriodicResult` and
`KpointResult` rather than being filled with something meaningless.

## Corrections under PBC

`Pm6D3`, `Pm6D3H4` and `Pm6D3H4X` all work periodically. Every correction decays
at least as fast as `1/R⁶` or exponentially, so no Ewald is needed — a real-space
image sum with a cutoff is exact to any tolerance. What does need care:

* **D3** requires periodic coordination numbers, `CN_i = Σ_{j,T} f(|R_ij + T|)`,
  with separate (shorter) cutoffs for CN and (longer) for the dispersion sum. The
  `C6(CN)` dependence means gradients, stress and Hessians all run their chain
  rule through the periodic CN.
* **H4** hydrogen-bond triples cross cell boundaries, so triple enumeration is
  image-aware — including the shared valence count, which if missed would
  under-count valence and wrongly collapse the water and charged-donor scalings
  to 1.
* **Double counting** is unified as `E = ½ Σ_{i,j,T}` excluding `(i, i, 0)`, and
  tested to agree with the molecular `i < j` loop.

Corrections are classical and geometry-only, so they do **not** depend on the
k-mesh; `E_corr(Γ) == E_corr(4×4×4)` is asserted. What "k-point support" means
concretely is that they are added to the k-point energy, gradient and stress
rather than left in a Γ-only branch, and that they enter the dynamical matrix as
`D_corr(q) = Σ_T e^{iq·T} ∂²E/∂R_i(0)∂R_j(T)` — the one place where q does
matter.

## Stress

The virial identity `∂E/∂ε_αβ = Σ_pairs (∂E/∂d)_α d_β`, with `d` including the
lattice translation. Strain acts on both the atomic positions and the lattice
vectors, and both contributions are analytic.

Verified against finite differences of `E(ε)` for all three dimensionalities. It
is worth testing 1D specifically: the wire-cutoff bug above produced a 3% stress
error that passed every 2D and 3D check.

## Phonons

The dynamical matrix is the Fourier transform of the real-space force constants,

```text
D_{aα,bβ}(q) = (1/√(m_a m_b)) Σ_T e^{iq·T} Φ_{aα,bβ}(T)
```

so **one** set of force constants gives every `q`. `Φ(T)` comes from central
differences of the **analytic** periodic forces in a supercell: the
differentiated quantity is analytic, only the outer derivative is numerical.

Exact at every `q` commensurate with the supercell, and an interpolation between
them. The interpolation is good precisely when `Φ(T)` has decayed within the
supercell — which is checkable, and `ForceConstants::decay_ratio` reports it
rather than leaving it to trust.

### Supercell size and zone sampling are separate choices

The supercell fixes the **range** of `Φ(T)`. The Brillouin-zone sampling fixes
how well the **electronic structure** is converged at each displacement. They are
independent, and conflating them is expensive: a small primitive cell would
otherwise need a supercell large enough to make Γ legitimate — 30 Bohr across —
purely to get the electrons right, when a k-mesh does that for a fraction of the
cost.

So `phonons(...)` takes `kpts` and uses it. A mesh chosen for the primitive cell
is folded onto the supercell: a supercell repeated `n` times along an axis folds
that axis of the zone by `n`, so `n_k` primitive points are already covered by
`⌈n_k / n⌉` supercell points. Rounding up keeps the sampling at least as fine as
asked for.

```python
# 4 primitive k-points along z, over a 2-cell supercell -> 2 supercell k-points.
phonons(numbers, positions, cell, pbc=(False, False, True),
        supercell=(1, 1, 2), kpts=(1, 1, 4))
```

The identity behind this is checked in the test suite: force constants from a
two-cell supercell with two k-points, and from a four-cell supercell at Γ, give
dynamical matrices agreeing to **1e-4 cm⁻¹** at `q = 0` and `q = ½` — the two `q`
commensurate with the smaller supercell, where both routes are exact.

They agree on `D(q)` but *not* on `Φ(T)` block by block; there they differ by
2e-4 eV/Bohr². That is not an error. A supercell aliases force constants
longer-ranged than itself onto the translations it does carry, and the two
supercells alias differently. What survives is `Σ_T e^{iq·T} Φ(T)` at
commensurate `q`, because there the phase factor is periodic over the fold —
which is the property every supercell phonon calculation rests on.

The acoustic sum rule `Σ_{b,T} Φ_{aα,bβ}(T) = 0` is imposed explicitly and then
verified; acoustic modes come out at 0.0000 cm⁻¹ at Γ.

An independent check of the whole chain: a periodic chain of widely separated H–F
units is physically a set of isolated molecules, and its Γ optical mode comes out
4138.86 cm⁻¹ against the isolated molecule's 4139.17 cm⁻¹ from the separately
validated molecular Hessian. Nothing in that comparison reuses the periodic
machinery.

## Perturbation theory at any `q` of the k-mesh

The supercell route above is exact at the `q` commensurate with the supercell and
interpolates between them, and enlarging the supercell costs cubically.
`pbc::dfpt::dynamical_matrix_dfpt` instead computes `D(q)` at any `q` directly
from the primitive cell, at a cost that does not depend on `q`.

Displace atom `A` along `α` with a phase, `u_{Aα}(T) = ε e^{iq·T}`. Every
real-space block is translation-covariant, so the Bloch transform couples exactly
the pair `(k+q, k)` — that is the whole content of "a phonon at `q` mixes `k` with
`k+q`".

### The phase bookkeeping is the difficulty

Every contribution lands in a block `H(T)` whose **row** atom sits in cell 0, and
carries `e^{iq·S}` where `S` is the cell of the atom being displaced, measured
from that row atom's cell. For a pair `(a, b, T)` that is four cases:

| displaced | sign | its cell, from the row atom | phase |
|---|---|---|---|
| `a` | `−1` | 0 | `1` |
| `b` | `+1` | `T` | `e^{iq·T}` |
| `b` | `+1` | 0 | `1` |
| `a` | `−1` | `−T` | `e^{−iq·T}` |

The Coulomb/exchange split matters just as much. Coulomb couples the **on-site**
block of one atom to that of another in cell `T`, and it is that second block
which carries the phase; exchange couples the `(0, T)` block, whose perturbation
prefactor is `e^{iq·0} = 1` and which therefore takes **no** phase. Swapping the
two produces a plausible and wrong dispersion.

Bands come from the **full** mesh, not the time-reversal-reduced one the SCF uses:
folding pairs `k` with `−k`, while a `q ≠ 0` response relates `k` to `k+q`. Both
sets are filled from one common Fermi level at half weight each.

### LO–TO splitting

`D(q)` is genuinely **discontinuous** at the zone centre in 3D, and that is the
point rather than a defect. Away from `q = 0` the reciprocal sum has a `G = 0`
member at `|G + q| = |q|`, whose Hessian contribution is

```text
−(4π/V) · (q_a q_b / |q|²) · e²  ⟶  −(4π/V) · q̂_a q̂_b · e²
```

— finite, but dependent on the **direction** of approach and unequal to the value
at `q = 0`, where that member is excluded. That direction dependence is exactly
why the longitudinal and transverse optic modes of a polar crystal do not meet at
Γ. The test asserts the opening equals the predicted dipole term, and it converges
to it as `O(q²)`: 5.2e-7 → 5.2e-9 → 5.2e-11 eV/Bohr² over three decades of `q`.

#### The two routes, and why you must not combine them

There are two ways to a split spectrum, and **exactly one of them takes an explicit
correction**. They agree to a few cm⁻¹, not exactly, because the field at finite `q` comes from
the net charges and `Z*` holds the dipoles of the atoms too:

| route | how the macroscopic field gets in | what you call |
|---|---|---|
| **DFPT** (`phonons_dfpt`) | already there — the Ewald kernel is evaluated at finite `q` | nothing extra |
| **supercell** (`phonons`) | not there — finite differences in a finite supercell cannot see it | `ForceConstants::frequencies_at_gamma_along` |

Adding the non-analytic term on top of DFPT's `D(q)` counts the same physics twice. The
separation is structural — the method lives on `ForceConstants` and `DfptResult` has no
equivalent — and it is pinned by a test rather than by this paragraph:
`the_dfpt_route_already_carries_the_long_range_term` runs the DFPT spectrum with
`LongRange::Off` against `Auto` and measures **265 cm⁻¹** between them, so if the term ever
went missing from that path the guard would fail.

#### The supercell correction (0.2.4)

```text
D^NA_{aα,bβ} = (4π/Ω) (q̂·Z*_a)_α (q̂·Z*_b)_β / (q̂·ε∞·q̂) / √(M_a M_b)
```

built from [`born_charges`](python-api.md#response_propertiesnumbers-positions-cell-pbc-kptsnone-propertiesnone-origin_sensitivityfalse---dict)
and `dielectric_tensor` — `Z*` and `ε∞`, not unscreened point charges. It is a rank-one outer
product, so it lifts exactly the longitudinal branch and leaves the transverse pair where they
were, and its null space contains the acoustic eigenvector `(√m_a)` precisely because
`Σ_a Z*_a = 0`. Both of those are asserted: on a bound pair the term splits the degenerate
optical triplet by 13.30 cm⁻¹, moves the transverse modes by less than 1e-6 cm⁻¹, leaves the
acoustic residual at 1.4e-5 cm⁻¹ where it started, and matches the closed-form LO eigenvalue to
1e-6 cm⁻¹.

Born charges that do **not** sum to zero would split the acoustic branches, which is
unphysical and is the usual sign of an under-converged response rather than of an interesting
crystal. The routine refuses them rather than returning a plausible-looking spectrum.

Three dimensions only, for the same reason `dielectric_tensor` is: `4π/Ω` is the depolarizing
field of a 3-D array, and a slab or a chain has no direction-independent `ε∞` to screen it
with.

### Validation

| identity | agreement |
|---|---|
| `q = 0` perturbation ⇔ the Γ derivative Fock | **exact** (0.0) |
| `q = 0` skeleton ⇔ the Γ skeleton | **exact** (0.0) |
| `q = 0` `D(q)` ⇔ the analytic k-point Hessian | 9.0e-9 relative |
| `q = 0` and `q = ½` ⇔ a 2× supercell at Γ | **0.0018 cm⁻¹** |
| `D(q)` Hermitian, `D(−q) = D(q)*` | ≤ 1e-10 |
| zone-centre opening ⇔ `−(4π/V) q̂q̂ e²` | 5.2e-11 at `q ~ 1e-5` |
| `Z*` ⇔ the molecular atomic polar tensor, vs box size | residual `1/L^3.01` |
| `α` ⇔ a molecular finite-field `∂µ/∂F`, vs box size | residual `1/L^3.00` |
| `Σ_a Z*_a` on a neutral cell | 2.3e-13 e |
| `α_αβ − α_βα` (two separate CPHF solves) | 3.5e-14 Bohr³ |
| `α` under a rigid translation | 9.3e-15 Bohr³ |
| LO–TO splitting ⇔ its closed form | 1e-6 cm⁻¹ |

The fourth is the one the module exists to pass: a `2×1×1` supercell at Γ carries
exactly the primitive cell's `q = 0` and `q = ½` modes, so the union of the two
perturbation-theory spectra must be the supercell's spectrum — the same physics
reached two entirely different ways, one never leaving the primitive cell.

### Scope

RHF and UHF, in 1D, 2D and 3D. If the Ewald splitting cannot be formed at all for a
cell, that is an error: it used to be dropped silently, which returns a dispersion
missing the whole long-range electrostatics while looking entirely ordinary.

**The classical corrections are Fourier-transformed like everything else** (0.2.4). They used
to be added as their `q = 0` lattice sum `Σ_T Φ^corr(T)` at every `q`, where the contribution
at a wavevector is `Σ_T e^{iq·T} Φ^corr(T)`; the two agree at the zone centre and nowhere else,
so every `pm6-d3*` dispersion was wrong away from Γ. The few-body terms are expanded into
their own periodic images and scattered back with the phase each image earns; the D3
dispersion is not few-body — its coordination-number coupling reaches every atom — so it keeps
its closed form and gains a phased twin in which the phase factorises through the chain rule's
products. The differentiation still happens once per dispersion curve; only the phase repeats.

**The long-range term can be switched off** (`LongRange::Off`, or `long_range="off"` from
Python), so its size is something to measure rather than argue about: on a polar HF crystal at
`q = ¼` it moves the spectrum by 269 cm⁻¹. `LongRange::Require` makes a cell with no periodic
direction an error instead of a quiet difference.

The switch turns off **both halves** (0.2.6). The long-range monopole enters `D(q)` twice: as
the classical `q_a q_b ∇∇v` force constants at frozen charges, and as a channel of the
*response* — a displacement changes `φ` even at frozen charges, and the response density
changes the charges that make `φ`. Only the first was ever present. Adding the second brought
the zone-centre `D(0)` of a polar chain from `3.9e-2` to `1.6e-3 eV/Bohr²` against the analytic
k-point Hessian, which is that reference's own finite-difference noise. See the changelog entry
for the measurement, and `pbc::dfpt::monopole_channel` for the two quantities involved.

Both halves also make the same **subtraction**: the bare `1/R` of every pair inside the
integral cutoff comes off, because those pairs are already described — far better than by a
point charge — by the NDDO two-centre integrals. `pbc::fock::long_range_potential` has always
made it; the classical `D(q)` term did not, and double counted every near neighbour by
`1.06 eV/Bohr²` on a 3 Å H–F chain. That double count is why the term appeared to be unusable
at `q = 0` and had to be switched off there in an earlier 0.2.6 draft, which then lost the
Madelung force constants of every ionic cell. With the subtraction it is correct at every `q`,
`q = 0` included, and nothing is switched off.

**Polarization vectors** come back beside the frequencies (`DfptResult::modes`,
`eigenvectors=True`), complex because `D(q)` is Hermitian away from Γ — a travelling wave
carries a phase between atoms, and the real part alone is a standing wave.

**The long-range monopole term now has a kernel per dimension**, because none is a
limit of another — 3D Ewald, the Parry bracket for a slab, and a direct sum for a
wire. A lower-dimensional cell carrying real atomic charges used to be refused at
`q ≠ 0` rather than answered without it.

The wire kernel is summed directly, with no Ewald splitting, for the same reason the
wire *energy* is — and one better. `∇∇(1/r)` falls off as `1/r³` and `Σ 1/n³` converges
absolutely, unlike the energy's `Σ 1/n`; the screened split would be machinery bolted
onto a series that does not need it, in exchange for an incomplete-Bessel expression
that is easy to get subtly wrong.

**The zone-centre behaviour is dimension-dependent.** In 3D the `G = 0` member tends to
a finite, direction-dependent `−(4π/V) q̂_a q̂_b e²`: the kernel opens, and that opening
is LO–TO splitting. In 2D and 1D there is no opening at all. Asserting one downward, by
analogy, would be asserting false physics — and would certify a wrong implementation as
correct — so the tests pin the *rate* instead:

| dimension | small-`q` behaviour | what the test measures |
|---|---|---|
| 3D | finite, direction-dependent | the opening equals `−(4π/V) q̂q̂ e²` to `5.2e-11` |
| 2D | linear in `\|q\|`, vanishing at Γ | halving `\|q\|` halves it: `1.997 → 1.998 → 1.999` |
| 1D | `q² ln(1/q)`, slope also vanishing | ratio `3.51 → 3.72 → 3.91`, approaching the pure-`q²` value of 4 from below |

The 1D ratios approaching 4 from below are the logarithm.

**Occupations (0.2.1).** The response is built on the **SCF's own** chemical
potential. It previously refitted `µ` to the union of the `k` and `k+q` band sets,
which is harmless in a gapped system — `µ` is arbitrary within the gap, so the
occupations come out the same, and that is why the existing tests passed either way —
but in a metal it produces occupations inconsistent with the ground-state density the
response is built on.

The occupation difference quotient `(f_n − f_m)/(ε_n − ε_m)` now takes its degenerate
limit, `∂f/∂ε`, rather than skipping the transition. The old code skipped `df == 0.0`
— an exact float comparison on *smeared* occupations — and `|Δε| < 1e-8`, discarding
Fermi-surface contributions that are finite, not negligible, without any diagnostic.

**Multiple `q` are prepared once.** `DfptContext::prepare` runs the SCF and builds the
pair list, the core and Fock real-space blocks and the classical correction Hessian;
`at_q` then evaluates each wavevector against it. None of those depend on `q`, and the
correction Hessian is the slowest single computation in the library, so a dispersion
curve used to repeat it once per point. The Python and CLI entry points do this
automatically.

**Open shell (0.2.1).** The unrestricted response is implemented. Coulomb sees the
total response density `Δp^α + Δp^β` while exchange sees only its own spin and loses the
closed-shell ½, so the two channels are **coupled** and are iterated together —
converging α against a frozen β and then β against the new α converges perfectly well,
to the wrong fixed point. Each channel fills from its own chemical potential, since a
fixed `M_s` gives the spins separate electron counts.

Two checks, because they fail differently: a closed-shell cell forced through the
unrestricted path reproduces the restricted answer to `1.8e-15 eV/Bohr²` (the
factor-of-two conventions, which need no oracle), and a spin-polarised cell matches a
UHF supercell to `0.106 cm⁻¹`.

That second check is what found a **pre-existing bug in the periodic UHF gradient**:
every periodic gradient contracted the total density in the exchange term where it
needed the two spin channels. See the 0.2.1 changelog; `tests/open_shell_gradients.rs`
keeps it out.

```python
r = pm6_rs.phonons_dfpt(numbers, positions, cell,
                        qpoints=[[0, 0, 0], [0.25, 0, 0], [0.5, 0, 0]],
                        pbc=(True, False, False), kpts=(4, 1, 1))
for mode in r["modes"]:
    print(mode["q"], mode["frequencies_cm"])
```

```bash
pm6-rs phonons-dfpt chain.xyz --kpts 4,1,1 --qpoints "0,0,0;0.5,0,0"
```
