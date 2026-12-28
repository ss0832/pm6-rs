# pm6-rs — scope

**Feature-complete.** pm6-rs is feature-complete as of 1.0.0. No further features will be added.

Canonical capability list for pm6-rs. The oracle for every numeric claim is
**MOPAC v23.2.5** (openmopac/mopac, Apache-2.0); PM6 parameters are extracted
from the same release (`tools/extract_pm6_params.py`).

## In scope

### Molecular

- **PM6 Hamiltonian** (Stewart 2007).
- **SCF**: RHF (closed shell) and UHF (open shell / radicals), automatic choice
  from charge & multiplicity; SAD initial guess; A-DIIS → CDIIS acceleration. The solution is
  tested for being a minimum and left if it is a saddle point, and other occupations are tried
  where the gap is small or the shell open (`check_stability`, on by default).
- **Energies**: total electronic + PM6 core-core repulsion, heats of formation, with the
  terms that MOPAC adds for C≡C bonds and for the planarity of nitrogen.
- **This is MOPAC with `NOMM`.** MOPAC without that keyword also adds a molecular-mechanics
  term, `2.5 sin²φ` kcal/mol per torsion, to every CO–NH bond. pm6-rs does not by default, so
  results for amides and peptides can differ from a MOPAC run without `NOMM`. The option
  `mm_correction` adds the same term, found by the same rule as in MOPAC 23.2.5
  (`setup_nhco`), to the energy and all its derivatives, also in crystals and with
  divide-and-conquer. As in MOPAC the rule visits the atoms in the order given, so for a
  carbon with two amide nitrogens (urea) the term can depend on that order.
- **Analytic nuclear gradient** via forward-mode dual numbers through the
  integral kernels (Hellmann–Feynman; NDDO uses an orthonormal AO basis, so
  there is no Pulay term).
- **Analytic Hessian** via hyper-dual skeleton + coupled-perturbed SCF
  (CPHF/UCPHF) in the occupied–virtual MO subspace; harmonic frequencies.
- **L-BFGS geometry optimization** and a **P-RFO transition-state optimizer**.
- **Properties**: Mulliken charges, dipole (point-charge, s–p **and** p–d channels),
  HOMO/LUMO per spin and overall, molecular orbital energies, coefficients and AO labels
  (both spins), molden export.

  Molden writes `[GTO]` by default (0.2.6) — an STO-nG expansion of PM6's own Slater
  functions, computed rather than tabulated, with the achieved overlap against the exact
  Slater function reported (≥ 0.9995 at six primitives). This is what Jmol, Avogadro and VMD
  read, where they ignore `[STO]` entirely, and it is the only form that can carry a **d
  shell** (written with `[5D]` in Molden's ordering). `[STO]` remains available and still
  refuses d, because a `[STO]` line is a single Cartesian monomial and two of the five real d
  functions are sums of monomials.

  The `[MO]` coefficients are transformed by `S^{−1/2}`, so they belong to the basis the file
  declares: NDDO works in an implicitly orthogonalized basis and the two differ. `C^T S C = I`
  to 1e-15 with the Slater functions of `[STO]`, where the untransformed coefficients are off by
  0.57, and to 1e-3 with the six Gaussians that stand for each of them in `[GTO]`.
- **Uniform external electric field**: energy, analytic gradient and
  analytic Hessian, RHF and UHF, dense and divide-and-conquer. `E = −µ·F`, field in
  V/Å. Molecular only — a periodic cell is refused, not ignored.
- **Response properties**: the atomic polar tensor `∂µ/∂R` by
  coupled-perturbed theory in the field (three solves, not `3N`), infrared
  intensities in km/mol on the normal modes, and the first-order orbital response
  coefficients `U^b`. The last two are lazy: never computed during an energy or
  force evaluation. The polar tensor and the intensities of an open shell are for s and p
  elements only.
- **Elements**: all PM6-parametrized elements. s/p elements are fully validated;
  d-orbital elements (Al, Si, P, S, Cl, Sc–Cu, As, Br, Y–Ag, Sb, I, La, Lu,
  Hf–Au) use the one-center spd Slater–Condon integrals and the MNDO-d
  two-center multipole model. Lanthanide **sparkles** (Ce–Yb) are trivalent cores
  without orbitals, with energies and gradients as in MOPAC.
- **Derived methods**: PM6-D3, PM6-D3H4, PM6-D3H4X (composable D3 dispersion,
  H4 hydrogen-bond, X halogen-bond corrections), all classical post-SCF terms.

### Periodic boundary conditions

- **Dimensionality**: 1D (wire), 2D (slab) and 3D, selected by `Cell.pbc`.
- **Γ-point SCF** (real matrices) and **k-point SCF** over a Monkhorst–Pack
  mesh, Γ-centred or shifted, reduced by time-reversal symmetry.
- **RHF and UHF at both Γ and k**, with the same `Reference` semantics as the
  molecular path. `M_s` is fixed; each spin has its Fermi level.
- **Fractional occupation**: Fermi–Dirac and Gaussian smearing with the
  electronic entropy term, the free energy and the `E₀` extrapolation.
- **Analytic gradient** and **analytic stress** (all six Voigt components) at Γ
  and at k, including the strain derivative of the Ewald and charged-cell terms.
- **Geometry relaxation** of a periodic system: ions, lattice, or both, driven
  by that stress. Ions move in fractional coordinates so they ride with the lattice; the
  lattice moves through a symmetric strain, with a six-component Voigt mask so "relax the c
  axis only" is expressible. Convergence is on the largest force **and** the largest stress
  component. Polyethylene relaxes to `c = 2.5361 Å` from starting points of 2.45 and 2.65 Å
  (5e-3 Å apart), against ASE's `FrechetCellFilter` at 2.529 and experiment at 2.53. ASE's
  filters remain a perfectly good alternative; this exists so the stress the crate already
  computes can be used without one.
- **Analytic Hessian** at Γ (periodic CPHF) and at k (complex CPHF, `q = 0`).
- **Charged cells** in every dimension, with `ChargedCellCorrection`:
  `Background` (neutralising jellium), `MakovPayne` (3D, the monopole term),
  or `None` (an error rather than a silent divergence).
- **d-orbital elements** throughout the periodic path — the periodic multipole
  model, gradient, stress and Hessian all carry `spd`.
- **D3 / H4 / X corrections** with periodic image sums, periodic coordination
  numbers, and image-aware H4 triples and valence counting.
- **Phonons**, by two independent routes: supercell finite differences of the
  analytic periodic forces with `D(q)` by Fourier transform, and **perturbation
  theory** computed directly from the primitive cell at a cost independent of `q`,
  for RHF and UHF and in every dimension.
  Band paths, ZPE and the harmonic free energy, with the acoustic sum rule
  imposed explicitly. The two routes agree to 0.0018 cm⁻¹ on a commensurate `q`,
  and to 0.0016 cm⁻¹ with the classical corrections switched on.

  Frequencies **and polarization vectors**; the long-range monopole term can be
  switched off (`LongRange::Off`) so its contribution is measurable rather than
  arguable; and the first-order response densities can be retained
  (`keep_response`) for anything that needs them.

  The perturbation route requires `q` to be a **vector of the k-mesh** — every
  component of `q · kpts` integral — and refuses anything else. A `q` with a
  component along a **non-periodic** axis is refused separately and by name; an
  integer component there used to pass the mesh test and then vanish from the
  phase, answering a different question silently. See the limitation below.
- **Born effective charges** `Z*_{a,αβ} = ∂µ_α/∂u_{aβ}`, from the `q = 0`
  phonon response rather than a separate solver, with the s–p **and** p–d hybridization
  channels. Validated against the molecular atomic polar tensor, which
  reaches the same tensor by differentiating in the **field** instead: the residual falls
  as `1/L^3.01` with the box, which is the dipole–dipole interaction between images and
  not a disagreement. The sum rule `Σ_a Z* = δ_αβ Q_total` closes to 2.3e-13 e.
- **Clamped-ion polarizability** `α` and the **high-frequency dielectric tensor** `ε∞`
 . `α` reuses the phonon CPHF and is
  validated against a molecular **finite-field** `∂µ/∂F`, which shares no linear-response
  code at all: the residual falls as `1/L^3.00`. `ε∞` is 3-D only and says so, naming
  `polarizability` for lower dimensionality rather than returning a number that is right
  along one axis. The position operator holds the atoms and the one-centre dipoles, as the
  molecular dipole does, and reads only differences of positions, so the result does not depend
  on which image of an atom is given or on the size of the cell.
- **LO–TO splitting** on the supercell route, from `Z*` and `ε∞` rather
  than unscreened point charges. Never applied on top of DFPT's `D(q)`, which already
  carries the long-range term — a separation enforced by where the method lives and
  checked by a test that measures 265 cm⁻¹ between `LongRange::Off` and `Auto`.
- **Band structure** along a k-path.

### Divide-and-conquer

- Yang-type DC-SCF for **molecular, periodic Γ, and periodic k** systems:
  energy, analytic gradient, analytic stress.
- RHF and UHF, cores plus buffers, a common Fermi level from a bisection on the
  total electron count, Pulay mixing on the density support, and a Barnes–Hut
  cell-multipole tree (monopole + dipole + quadrupole) for the far field.

### Physical validity checks

- A **guardrail layer** (`pm6_rs::sanity`) that takes a finished result as data and is run
  by the API boundary, deliberately **not** by the solvers. A solver knows whether its own
  iteration converged; it does not know whether the fixed point it reached describes a real
  system.
- Two tiers, kept apart: a **violation** breaks an exact identity (`tr(P)` ≠ the electron
  count, charges not summing to the system charge, an atomic population outside what its
  minimal basis can hold) and raises, since no physically odd system produces one; a
  **suspicion** is a bounded quantity far outside its plausible range and is reported in
  `result["sanity"]`, with `strict=True` to escalate.
- The orbital-energy window is **derived from the parameter set in use** — the deepest
  `U_ss`/`U_pp`/`U_dd` of the elements present, less a stated margin — rather than being a
  constant. It is the check that catches a Hamiltonian which has lost its scale, which is
  what an undersampled periodic cell produces.
- Geometry is checked **before** the SCF, so a coincident pair is named rather than
  surfacing as `error=NaN`.
- `sanity::verify_gradient_directional` differences the energy along one direction — two
  extra evaluations, independent of system size — for the class of bug no result-inspection
  can catch.

### Interfaces

- **Rust** (eV and Bohr), **Python-native** (atomic units), an **ASE
  calculator** (eV/Å, with `stress` and `free_energy`), and a **CLI** — both as
  a Rust binary and as a `pm6-rs` console script installed by `pip`.
- The expensive products — Hessian, frequencies, IR spectrum, dipole derivatives, orbital
  response, molden, phonons, band structure — are **lazy** (never computed during an energy
  or force cycle) *and* **cached** (computed once per system and settings). Both are
  enforced by tests that count calls into the native layer rather than by inspection.

## Out of scope

- Hamiltonians other than PM6.
- Charge models and atom typing that are not part of PM6.
- **The real→complex branch of SCF stability.** `pm6_rs::stability` covers three of the four
  Seeger–Pople channels — singlet-real (RHF→RHF), triplet-real (RHF→UHF), and UHF internal. The
  fourth needs `A − B` and is not implemented; the orbitals here are real throughout.

## Limitations — what is *not* there, stated plainly

- **The analytic k-point response needs integer occupations, and now says so.** `kpoint_hessian`,
  the clamped-ion polarizability, `ε∞` and the Born charges all sort bands into occupied and
  virtual **by index**, which is the coupled-perturbed problem for an insulator and a different
  problem for a metal. Bands that cross the Fermi level between the k-points are refused; a partially filled band that stays
  the highest at every `k` was not, and the response came back looking ordinary. 0.2.6 checks
  the occupations the SCF actually produced and refuses with the offending band and `k`-point
  named. The test is on the *occupations*, not on whether smearing was requested — a smeared run
  on a gapped cell fills integrally and is accepted. `phonons_dfpt` has no such restriction: its
  occupation difference quotient carries the Fermi-surface terms and its derivative limit covers
  the degenerate ones, so that is where a metal should go.

- **The LO–TO term at `q = 0`** is the non-analytic term and has no value at the point; what
  `D(0)` carries is the analytic (transverse) part, which is what the reciprocal sum's exclusion
  of `G + q = 0` produces. For the directional limit use
  `ForceConstants::frequencies_at_gamma_along`, which takes `q̂` explicitly and builds the term
  from Born charges and `ε∞` rather than bare point charges.

- **A periodic SCF can fail to converge, and says which way.** Three measured shapes, each
  reported with numbers rather than a ratio-to-tolerance: silicon on a 6×6×6 mesh is *stiff*
  (residual × 0.9937 per step, no charge sloshing, not metallic) and still misses tolerance at
  4000 iterations because the decay is punctuated; zinc-blende ZnS is *level crossing* and a
  0.2 eV smearing width takes it from 224 iterations to 25; rocksalt NaCl genuinely *sloshes*
  (1.1 electrons, 12 eV of `µ`) and converges anyway. A stalled run
  goes on with a Kerker-like damping of the charge transfer and, for a while, a wider smearing.

- **The energy of a crystal has steps.** The integral sum runs to a fixed radius of 30 Bohr, so the
  energy steps when a shell of images crosses it as the cell changes (0.517 eV on cubic SrTiO₃), and
  by some meV when one pair of atoms in a polar crystal does so at a fixed cell. Supercell phonons
  and `relax_cell` keep the pairs in range fixed while they displace atoms, and `cutoff_shell_crossed`
  says that the relaxed geometry has others; forces calculated there afresh can exceed `fmax` by some
  0.01 eV/Å. Molecular dynamics, other optimizers and finite differences of your own see the steps.
  The cure is a tapered cutoff, which changes every periodic number in the library.
- **Some radicals in small cells do not converge** (OH in an 8 Å box), which is an error. A larger
  box or another geometry helps.
- **`use_diis` and `level_shift_ev` are for the molecular SCF.** The periodic one and
  divide-and-conquer have their own way to converge; `damping`, `max_scf`, `e_tol` and `p_tol` count there, but `p_tol` not in divide-and-conquer.
- **Wrap the atoms of a crystal into its cell now and then.** Atoms many cells apart give the same
  result, but the time grows with the cells between them, and too many are refused.

- **A metallic cell has no independent validation.** The occupation machinery a metal
  needs is in place — the SCF's own chemical potential, the degenerate limit of the
  occupation difference quotient, and the `Δµ` that enforces charge conservation at
  `q = 0` — and the smeared response is checked against its own `σ → 0` limit. What is
  missing is a comparison against a supercell using the same `E − σS` functional and
  the same `σ`.

- **The hydrogen-bond terms are differentiated automatically, not in closed form.** Since
  0.2.3 each is differentiated over its own atoms and scattered, so the cost is `O(N_terms)` —
  the same order a closed form would give, and exact by construction. A hand-derived closed
  form would buy a constant factor and cost a large derivation through three piecewise scaling
  factors; the D3 dispersion is closed form because its structure made that tractable.


- **`q` must be a vector of the k-mesh.** Every component of `q · kpts` must be an
  integer. The response density carries wavevector `q` and is represented by a Bloch
  sum over the k-mesh, which closes only when `k → k + q` maps that mesh onto itself.
  Off the mesh the self-consistent iteration **diverges** — measured at `1e40 cm⁻¹`,
  not a slightly wrong answer — and it is refused with a message saying which mesh
  would accept the `q`. This was unenforced before 0.2.1 and returned the divergence
  as a result with `converged: false` beside it.

- **A mesh that is too coarse is refused**, not only a single k-point. The supercell that the mesh
  stands for has to clear the 30 Bohr of the integrals and the length of a bonded group, or bonded
  atoms interact a second time with their images. The message names the mesh that would do, and
  `allow_undersampled_cell` overrides the check. How much denser it should be is a question of
  convergence that the caller owns.
- **Charge–dipole terms of crystals are cut off, not summed.** Only the interaction of net charges
  is summed over the whole lattice; that of a charge with the dipole of an atom, which falls off
  as `1/R²`, ends with the integrals at 30 Bohr. In a polar slab or crystal the energy is off by
  some 10 meV per molecule (a layer of NH₃ 4.2 Å apart: 29 meV, 0.7 kcal/mol; of HF: 4 meV; a
  chain: 3 meV), much the same for similar geometries. For the same reason the LO–TO splitting
  from DFPT at small `q`, which has charges only, and the one from Born charges and `ε∞` differ by
  a few cm⁻¹ (4299 and 4292 for an HF crystal). Divide-and-conquer of molecules has the same cut:
  30 H₂O around Na⁺ are off by 0.03 eV, and the energy steps by some meV where an ion and a polar atom
  pass 30 Bohr. `dc={"integral_cutoff": 500, "far_field_theta": 0}` removes it.
- **Divide-and-conquer needs a gap.** It fills all levels from one Fermi energy. Where that
  leaves a degenerate level partly filled, as in a crystal of OH, NO or O, it refuses, and so it does
  a crystal whose regions have a gap below 2.5 eV; use the full SCF for them. Some metals pass for insulators, because
  a finite region has a gap: evenly spaced chains of H or C come out 0.05 to 0.13 eV per atom too low.
- **Stresses of the classical terms** (D3, H4, X, the MM correction and the terms in the heat of
  formation) are central differences of their energy with the strain, good to 1e-7 eV/Å³. The
  stress of the SCF energy is analytic.
- **Γ-only sampling is not always valid.** Γ is correct only when no periodic
  image lies inside the integral cutoff; on a small cell it is not an
  approximation but a different Hamiltonian. The library checks this and refuses
  rather than returning a plausible wrong number — see `docs/pbc.md`.
- **The charged 1D wire is size-dependent by physics, not by defect.** The
  energy per unit length diverges logarithmically with the transverse cell
  dimension. The result is returned against a stated reference transverse
  extent, and `wire_log_coefficient` gives the coefficient of the divergence so
  the dependence can be removed by the caller.
- **`heat_of_formation_kcal` is `None` for periodic systems.** ΔH_f is not
  defined per cell; total energy per cell and per atom are returned instead.
- **No program proves that an SCF state is the lowest.** pm6-rs looks for lower states of
  molecules and often finds one where MOPAC does not, but a still lower one can exist. Crystals
  have no such search and no stability analysis: `check_stability` has no effect there. Radicals
  and atoms that lie in the cell as separate molecules are the exception: the calculation is repeated
  from the state of the molecules alone and from whole electrons in their orbitals, and the lowest
  result counts. Where a state more than 0.1 eV lower is found and does not converge, the calculation
  is an error; OH, NO, PO, or atoms with p or d electrons often end so, depending on their orientation. For closed shells the
  higher state can be far off: Li₂ in a box is 5 to 6 eV above the state that the molecular code finds
  (as MOPAC is). The default smearing of 0.01 eV can also leave a stretched bond (H₂ beyond 4.3 Å,
  F₂ at 3.2 Å) in a box some hundredths of an eV above the molecule, which `smearing="none"` avoids,
  and separate atoms or radicals in closed shells some tenths. **The automatic k-mesh of a metal is not a converged
  one**: it only keeps atoms from meeting the images of their partners (see `kpts` in python-api.md). With a smearing of more than 0.02 eV that was asked for, their degenerate levels
  stay shared, some eV higher. A cell with an odd number of electrons and no multiplicity is taken
  for a metal; `sanity` says `odd_electrons` where it holds separate molecules, and `shared_level`
  where such molecules in closed shells share electrons between levels, as singlet O₂ can. Phonons from
  perturbation theory do not check whether the state they start from is stable either: an H chain
  with little smearing gives wild frequencies. Nor has
  divide-and-conquer such a search, once a molecule is larger than its buffer. Molecules near their
  equilibrium come out as in the full SCF; radicals, ions and stretched bonds (C₂F₄ stretched by
  10 % in water: 4.3 eV) can end in a higher state. `calculate`, the ASE calculator (as a
  Python warning) and the command lines say `divided_state` with every such result; `stress` and
  `optimize` do not.
- **Divide-and-conquer cuts conjugated systems badly.** With the default buffer of 10 Bohr the energy
  of 8 water molecules is right to about 5e-5 eV, that of 30 to 6e-3 eV and that of alkanes to 0.03 eV, but that of polyenes and
  acenes is off by 0.1 to 0.2 eV, and a larger buffer does not help steadily. Use the full SCF there.
- **Forces of divide-and-conquer are not exactly the derivative of its energy.** The density of
  overlapping regions is not quite stationary. With the default buffer the difference is about
  1e-2 eV/Å for a chain of 38 carbon atoms and 3e-3 eV/Å for benzene molecules, so an optimization can stop
  above the default `gtol` with `converged=False`. A larger `buffer_radius` or a looser `gtol` helps.
- **Dispersion reaches further than MOPAC's.** MOPAC ends the D3 sum at 15 Å, pm6-rs at 50 Å. Below
  15 Å across the two agree to 1e-5 kcal/mol; for 76 atoms they differ by 4e-3 kcal/mol.
- **Elements 90, 98 and 102** are special atoms in MOPAC's table, not elements, and are refused.
- **The H4 covalent gate at `rDH = 1.15 Å` is a jump discontinuity** in the
  potential energy surface, 2.3–3.7 kcal/mol on ordinary systems, present in
  MOPAC itself. The gradient and Hessian do not exist there.
  `H4Smoothing::C2` tapers it for optimization, MD, Hessians and phonons.
- **Divide-and-conquer pays off by geometry, not by atom count.** Since 0.2.1 the
  crossover is ~98 atoms for a chain and a few thousand for a bulk solid; below it
  the dense path is both faster and exact.

## What is proven

`src/proofs.rs` holds statements about the integer bookkeeping that the model checker
[Kani](https://model-checking.github.io/kani/) (0.69.0) proves for **every** input in a range, not
for samples of it. Run them with
`cargo kani -Z unstable-options --ignore-global-asm`.

| Statement | Range |
|---|---|
| Two orbital pairs share a place in packed storage only if they are the same pair, and no place is out of bounds | indices below 4096 |
| Both numberings of the 45 pairs of an spd shell use each number once | all 9 orbitals |
| The neighbour list keeps exactly one of a lattice translation and its opposite | every 32-bit component but `i32::MIN` |
| A block of a periodic divide-and-conquer density and its transpose have one slot, which nothing else shares | every atom index, translations as above |
| The points of a Monkhorst–Pack mesh lie in one cell, differ, and have their negatives in the mesh | up to 24 points per axis |
| Folded translations stay apart, and each is no longer than half the supercell | up to 1024 cells per axis |
| The size of a workspace is counted exactly, and one that does not fit counts as too large | three factors, exact below 2¹⁶ |
| Packing a symmetric or antisymmetric matrix and unpacking it changes nothing | 2×2 and 3×3 |
| The blocks of the coupled-perturbed equations keep to the memory budget | budgets to 3 MB, 255 coordinates |

Nothing is proven about the chemistry or about rounding.

## Validation status (vs MOPAC v23.2.5)

| System | Quantity | Agreement |
|---|---|---|
| 246 molecules, ions and radicals (`tests/data/mopac_pm6_reference.tsv`) | ΔH_f | ≤ 2e-3 kcal/mol for 230; the other 16 are lower or degenerate |
| 14 amides, peptides and ureas | MM correction, energy and gradient | ≤ 1e-6 kcal/mol |
| H₂O, CH₄, NH₃, H₂CO, ethanol | ΔH_f | ≤ 1e-4 kcal/mol |
| H₂O | Mulliken charges / dipole | ≤ 6e-6 e / ≤ 2e-5 D |
| H₂O, NH₃, H₂CO | dipole **vector**, all three components | ≤ 2e-4 D |
| H₂S, PH₃, SiH₄, HCl, TiCl₄ | dipole vector, d elements (p–d channel) | ≤ 3e-4 D; PH₃ 9e-8 |
| H₂S, PH₃, SiH₄, HCl, TiCl₄, CH₃· | Mulliken charges | ≤ 1e-4 e |
| H₂O | `dE/dF` in a field vs `−µ` | ≤ 1e-6 (finite field); exact by transpose |
| H₂O | field energy vs MOPAC `FIELD=`, both signs | ≤ 5e-3 kcal/mol |
| H₂O, CH₃· | field gradient / Hessian vs finite difference | ≤ 1e-5 eV/Bohr, ≤ 5e-4 eV/Bohr² |
| H₂O, H₂CO | `∂µ/∂R` three ways (CPHF, FD-dipole, `∂g/∂F`) | ≤ 4.4e-8 e |
| H₂O, H₂CO | APT charge sum rule `Σ_A APT_A = q·1` | ≤ 1e-6 e |
| H₂O | `∂µ/∂Q` vs displacement along the normal mode | ≤ 1e-5 e·amu^−½ |
| H₂O, H₂S, CH₃·, O(³P), H₂ | orbital Hessian `A[U]` vs FD of `E` under `C→C exp(tκ)` | ≤ 1e-6 relative; singlet, triplet **and** UHF |
| H₄ (square) | stability: saddle → minimum by following the eigenvector | −4.636 → +4.628 eV, 0.580 eV lower |
| H₂ at 2.4 Å | singlet vs triplet channel | +39.40 eV stable / −31.86 eV unstable; UHF switch 3.561 eV lower |
| CH₃·, broken-symmetry H₂ | `⟨S²⟩` | 0.7541 vs exact 0.75; 0.9888 vs exact 0 |
| H₂O | IR frequencies vs MOPAC `FORCE` | ≤ 0.12 cm⁻¹ |
| CH₃· (UHF doublet) | ΔH_f | ≤ 1.4e-7 kcal/mol |
| H₂O | analytic gradient | ≤ 0.003 kcal/mol/Å vs MOPAC; ≤ 1e-4 eV/Bohr vs FD |
| H₂O | L-BFGS optimized ΔH_f | ≤ 1.2e-6 kcal/mol |
| H₂O | harmonic frequencies | ≤ 0.1 cm⁻¹ |
| H₂S, PH₃, SiH₄ (hypervalent d) | ΔH_f | ≤ 2e-4 kcal/mol |
| HCl (Cl d) | ΔH_f | ≤ 1e-8 kcal/mol |
| TiCl₄ (transition metal, d–d) | ΔH_f | ≤ 2e-5 kcal/mol |
| H₂S | analytic d-gradient | matches MOPAC & FD; frequencies ≤ 1 cm⁻¹ |

MOPAC's own periodic mode (`Tv`) is a Γ-point calculation with its own treatment of the
long-range terms, so energies of crystals are not comparable digit by digit. The periodic code is
validated against **internal identities** instead — each of which is a statement that two
independently-coded routes must agree:

| Identity | Agreement |
|---|---|
| `n×n×n` supercell at Γ ⇔ `n×n×n` k mesh | ≤ 1e-8 eV/atom |
| analytic stress ⇔ `E(ε)` finite difference, 6 components, 1D/2D/3D | ≤ 1e-6 |
| analytic periodic Hessian ⇔ finite difference of analytic forces | ≤ 1e-6 |
| `D(q)` at a commensurate `q` ⇔ supercell Γ Hessian | ≤ 1e-6 |
| perturbation theory at `q = 0` and `q = ½` ⇔ 2× supercell spectrum | 0.0018 cm⁻¹ |
| the same with `pm6-d3` / `pm6-d3h4x` corrections | 0.0016 cm⁻¹ |
| the phased classical correction at `q = 0` ⇔ the `q = 0` routine | **exactly 0** |
| the correction at `q ∈ {0, ½}` ⇔ a 2× supercell's, folded | 1.4e-17 |
| the k-point Hessian's correction ⇔ `correction_hessian_opts` | 1.7e-15 |
| long-range acoustic sum rule as `q → 0`, 3-D / slab / wire | closes as `q^1.000` |
| diamond Γ optical mode ⇔ the experimental Raman line | 1325.3 vs 1332 cm⁻¹ |
| diamond / NaCl / SrTiO₃ acoustic residual at Γ | ≤ 1e-4 cm⁻¹ |
| diamond / NaCl / SrTiO₃ force at the ideal symmetric geometry | ≤ 2.5e-12 eV/Å |
| diamond / NaCl / SrTiO₃ cubic stress anisotropy | 0 (shear ≤ 1e-9) |
| Born charges ⇔ the molecular atomic polar tensor, vs box size | residual `1/L^3.01` |
| Born charge sum rule `Σ_a Z*_a` on a neutral cell | 2.3e-13 e |
| polarizability ⇔ a molecular finite-field `∂µ/∂F`, vs box size | residual `1/L^3.00` |
| `α_αβ − α_βα` before symmetrisation (two separate solves) | 3.5e-14 Bohr³ |
| `α` under a rigid translation (an algebraic identity) | 9.3e-15 Bohr³ |
| LO–TO splitting ⇔ its closed form | 1e-6 cm⁻¹ |
| perturbation theory at `q = 0` ⇔ analytic k-point Hessian | 9.0e-9 relative |
| zone-centre opening of `D(q)` ⇔ `−(4π/V) q̂q̂ e²` (LO–TO) | 5.2e-11 |
| acoustic sum rule, Γ acoustic branches | → 0 |
| isolated molecule in a large cell ⇔ molecular path | ≤ 1e-8 eV |
| `charge → 0` ⇔ the neutral cell | continuous |
| NaCl Madelung constant | matches the literature value |
| `E(L)` for a charged 3D cell | follows `q²α_M/(2L)`; flat after Makov–Payne |
| DC energy vs buffer radius | → full SCF, 4.7e-9 eV |
| `cell = None` results | **bit-identical** to 0.1.2 |

d-orbital energies and analytic gradients are validated across hypervalent
main-group, halogens and transition metals (oracle molecules frozen in
`tools/oracle/molecules/`), and separately in the periodic path
(`tests/periodic_d_orbitals.rs`).

The **D3/H4/X corrections match MOPAC to <1e-5 kcal/mol** on the frozen set
(`tests/corrections_parity.rs`), including the 102-atom benchmark. The former
~0.25 kcal/mol D3 gap was an order-dependent `C6` interpolation: the Grimme
reference table lists homonuclear pairs as a triangle, and `getc6` weights the
two coordination numbers positionally, so the dispersion energy depended on
which partner of a pair happened to be enumerated first (up to 55% on `C6(H,H)`).

## Units at the boundary

- **Internal**: eV, Bohr, MOPAC 2018-CODATA model constants
  (`ev = 27.211386245988`, `a0 = 0.529177210903`), `src/constants.rs`.
- **Rust**: eV, Bohr. **Python-native**: Hartree, Bohr; ΔH_f additionally in kcal/mol.
- **ASE**: eV, Å (PM6 is natively eV — exact, no round-trip). Stress is the
  six-component Voigt vector in eV/Å³, in ASE's `xx yy zz yz xz xy` order.
