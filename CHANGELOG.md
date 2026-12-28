<!-- SPDX-License-Identifier: GPL-3.0-or-later -->
# Changelog

## 1.0.0

pm6-rs is feature-complete as of this version. No further features will be added. Every number
that was compared, was compared with MOPAC 23.2.5.

**pm6-rs corresponds to MOPAC with the keyword `NOMM`.** MOPAC otherwise adds a
molecular-mechanics term to every CO–NH bond, so results for amides and peptides can differ from
a MOPAC run without `NOMM`. The new option `mm_correction` (off by default; `--mm-correction` on
the command lines) adds that term to the energy and all of its derivatives.

### Results that change

Molecules:

* The attraction between the core of an atom with d orbitals and the electrons of another left
  out a term, which moved compounds of Sc, Fe, Ni, Y, La, Lu and others by up to several eV.
* The heats of formation of molecules with C≡C bonds, and of those with a planar or nearly planar
  nitrogen, now include the terms that MOPAC adds.
* Lanthanide sparkles, noble gases and Tl now agree with MOPAC. The halogen parameters of
  PM6-D3H4X were corrected.
* The SCF leaves a solution that is a saddle point, and tries other occupations where the gap is
  small or the shell open. Symmetric molecules (C2F4, thiophene, CH3) and many compounds of
  transition metals come out lower than before. `scf={"check_stability": False}` turns it off.
* Open shells converge with DIIS, and an unconverged result is no longer reported as converged.
* The dipole of an ion is taken about its centre of mass, as in MOPAC.
* Molecules that are linear but for rounding have 3N−5 vibrations.
* d elements whose bond lies along the z axis no longer lose a part of their derivatives. This
  was the cause of the wrong perturbation-theory phonons of NaCl or SrTiO3.
* Compounds of N with Li, Na, Mg, K, Ca, Rb, Sr, Cs and Ba do not count these metals as neighbours
  in the term for planar nitrogen, and compounds of Tl start from its occupied s shell, as in MOPAC.
* IR intensities and dipole derivatives of open shells without β electrons, or with a full α shell
  (LiH⁺, triplet HF), include the response of the other spin. They were off by up to 30 times.
* The Hessian of an open shell with d elements stays on one electronic state; it could hop between
  two of the same energy.
* A nitrogen between two exactly opposite ligands no longer gives results that are not numbers.
* Divide-and-conquer of a molecule that fits into one region finds the ground state of the full
  SCF. Every larger one carries the remark `divided_state` that a lower state may exist. A level that is left
  partly filled is an error: it was up to several eV wrong. `homo_ev`, `lumo_ev` and `band_gap_ev`
  are `None` there.
* Elements 90, 98 and 102, which are not elements in MOPAC's table, are refused.

Crystals, chains and slabs:

* The energy, forces and stress no longer depend on which image of an atom is given, on the
  basis chosen for the lattice, or on a third lattice vector that is not used.
* The automatic k-mesh, and the check of a given one, leave room for the length of a bond. A
  coarser mesh had bonded atoms interact twice. `allow_undersampled_cell` overrides it. Where no mesh
  is named and atoms share electrons over a longer distance, as in a metal, a denser one is taken.
* The Hessian and the response properties of a metal whose bands cross the Fermi level between the
  k-points are refused. They were those of an insulator that is not there.
* `charged_cell="none"` accepts a neutral crystal whose charges cancel but for rounding.
* `ε∞`, the polarizability and the Born charges use the position operator of the crystal. They
  were wrong for any crystal that is bonded across the boundary of its cell.
* Charged chains and slabs, the Makov–Payne correction, the entropy of Gaussian smearing, the
  gap of open-shell cells and of metals, and the charge and multiplicity of phonon supercells
  were wrong and are fixed. The smearing width asked for is the one used.
* The H4 correction counted hydrogen bonds of crystals twice wherever a sum of two lattice vectors
  was rounded differently from the direct one: 0.1 eV per cell for most urea cells.
* Periodic divide-and-conquer has the right forces and stress for open shells, and refuses levels
  that are partly filled, gaps below 2.5 eV, and Gaussian smearing. Its results carry `divided_state`.
* Response properties of a metal are refused, where some meshes gave a number.
* Phonons of charged or polar chains at q ≠ 0 have the closed form of the long-range potential.
* Supercell phonons keep the pairs in range during a displacement: one that crossed the cutoff
  could shift a frequency by tens of cm⁻¹.
* The energy of a charged chain is measured against the cross-section of its cell, not the lengths
  of the vacuum vectors; for vacuum vectors perpendicular to the chain and to each other nothing changes.
* Radicals and atoms that lie in the cell as separate molecules have whole electrons in the same
  orbitals at every k-point, and the state of the molecules alone is tried too. They were 1 to 5 eV
  too high, depending on the mesh.
* A lower state that such a run finds and does not converge is an error where it is more than 0.1 eV
  lower. Molecules in closed shells that share a level are remarked as `shared_level` in `sanity`.
* Atoms that share electrons over more than the length of a bond, as in a stretched bond, are looked
  for after the SCF, and a mesh or box that lets them meet their own images is refused. H₂ at 1.2 Å in
  a box of 17 Å was 0.46 eV too low, C₁₀H₂ in one of 20 Å 0.1 eV. The automatic mesh has room for them.
* A cell exactly as long as the integral cutoff, or a mesh that repeats after exactly that length,
  counts as too short. Argon in a box of 30 Bohr was 16 eV too low.
* `fermi_ev` of an insulator is the middle of the gap. It was any level in the gap.
* The relaxation of ions in polar and molecular crystals no longer stops where a pair of atoms passes
  the cutoff.
* The vibrational free energy of supercells with one repeat along an axis does not count rounding
  errors as acoustic vibrations.
* The relaxation of a cell follows its strain correctly far from the start, takes no step that
  flattens the cell, and measures the stress of a chain or slab without the vacuum. Soft chains
  passed for relaxed in a wide box. A cell that shrinks past what its k-mesh can sample ends the run. `max_stress` is reported for `relax="ions"` too.
* The relaxation of a cell with smearing follows the free energy, `relax="cell"` converges, and
  `cell_mask` means Cartesian Voigt components for every orientation of the cell.

### Interfaces

* The ASE calculator uses the cell in all of its methods and passes the `scf` settings on; the
  command lines do too, and read `pbc=` from an extended XYZ file.
* Wrongly shaped positions, truncated XYZ files, too many electrons, atoms on top of each other
  or on their own image, a field on a crystal and divide-and-conquer settings that cannot work
  are errors with a message.
* Rust: a charge and a multiplicity set on `Molecule` hold in every calculation. Divide-and-conquer,
  the periodic code and the unrestricted Hessian ignored them. `PeriodicOptions` and `KpointOptions`
  have a new field `pairs_as_at`, and `OrbitalResponse` has `mo_coeff`.
* `orbital_response` returns the orbitals it refers to, `phonons` the number of imaginary modes that
  its energies leave out, and `calculate` `spin_squared` for unrestricted molecules.
* Calculations release the interpreter, stop on Ctrl-C, and work in forked processes. A panic is a
  `RuntimeError`.
* Options that a command or a method cannot honour are errors: `--relax` or `--cell-mask` for a
  molecule, `kpts`, `smearing` or `charged_cell` without a lattice, a smearing width without a
  smearing, `pbc="FFT"` where three flags are due, masses set on ASE atoms for vibrations,
  `--dc-buffer` without `--dc`, `--supercell` for `energy` (both command lines), `--cell-mask`
  without a relaxing cell, a count such as `max_iter=2.9`.
* Optimizing an ion in an electric field is an error: it has no minimum.
* Two atoms in one place and a coordinate that is not a number are named in every calculation.
* What the checks notice (`sanity`) is a Python warning of the ASE calculator, and a note of
  `pm6_rs_cli` on stderr. `PM6.optimize` leaves the cell alone where only the ions move.
* `cphf_max_iterations` and `cphf_tolerance` reach the response of crystals, and `damping` reaches
  the divide-and-conquer SCF of molecules.
* Rust: `analytic_gradient` left out the corrections, and mixed the spins of open shells. It includes
  the former and refuses the latter; `closed_form_gradient` was right. `pbc::kscf::denser_mesh` is new.
* pyo3 0.30.

## 0.2.7

### Added — SCF stability analysis, and the repair that follows from it

An SCF iteration finds a *stationary* point of the energy with respect to occupied–virtual
orbital rotations. It does not find a minimum, and it has no way to tell the two apart. That
distinction is exactly what the oracle work below kept running into: where pm6-rs and MOPAC
disagree, they have usually converged to *different solutions*, and comparing energies says which
is lower without saying whether either is a minimum.

`pm6_rs::stability::analyse` answers that. It diagonalises the **orbital Hessian** — the same
operator the coupled-perturbed solver already inverts, so no new integrals and no new
derivatives — and returns the lowest curvature `d²E/dt²` along a real rotation. Positive is a
minimum; negative is a saddle, and the eigenvector is the way down.

`run_pm6_stable` then does something about it: rotate along that eigenvector, re-converge, repeat.
A follow is kept only when it lands somewhere **lower**, so it can never return a worse solution
than the plain SCF. On square H₄ the plain SCF converges to a saddle at −50.4356 eV (curvature
−4.636 eV); one follow reaches −51.0151 eV with curvature +4.628, a genuine minimum 0.580 eV
lower.

Reachable from both APIs, and **off by default everywhere** — `run_pm6` is unchanged by any of
this:

* Rust: `stability::{analyse, run_pm6_stable, Stability, StabilityOptions, FollowOptions}`.
* Python: `pm6_rs.stability(..., follow=False)`.
* `OptOptions::stability_every` / `optimize(..., stability_every=n)` runs a check every `n`
  energy evaluations. It **reports** rather than repairs, and that is deliberate: a geometry
  optimization is a search on one energy surface, and which SCF solution the wavefunction sits in
  is what defines that surface. Switching solutions part-way through moves it discontinuously
  under an L-BFGS history and line search built on the old one — the run would still converge to
  something, with nothing in the output to say it had. The repair belongs before the optimization.

Three of the four Seeger–Pople channels (*J. Chem. Phys.* **66**, 3045, 1977) are available:

| channel | rotation | operator |
|---|---|---|
| singlet, real | RHF → RHF | `A + B`, full `G` |
| triplet, real | RHF → UHF (`κ_α = −κ_β`) | `A + B`, **exchange only** |
| UHF internal | UHF → UHF | `A + B`, both spin blocks |
| real → complex | — | `A − B`, *not implemented* |

The triplet channel keeps only exchange because the rotation moves the two spin channels
oppositely: the perturbation is a pure spin density, `ΔP_total = 0`, and the Coulomb operator
cannot see it. That cancellation is why stretched H₂ is **stable** in the singlet channel
(+39.40 eV — there is no lower closed-shell solution) and **unstable** in the triplet one
(−31.86 eV), which is the textbook failure of restricted Hartree–Fock to dissociate rather than
a defect in the solution the SCF found.

Because a negative triplet curvature is ordinary rather than exceptional, the external test is
opt-in (`FollowOptions::external`, `stability(..., external=True)`). Taking the resulting UHF
solution — 3.561 eV lower for stretched H₂ — sets `switched_to_uhf` and records a warning: an
unrestricted energy is not comparable with a restricted one, and the returned solution is no
longer a spin eigenfunction. Starting that UHF run from the restricted density would have been
pointless, since `α = β` is a stationary point of the unrestricted equations; the guess rotates
the two channels apart.

### Added — `⟨S²⟩` and spin contamination on every unrestricted result

`Pm6Result::spin_squared` and `spin_squared_exact`, and `spin_squared` /
`spin_squared_exact` / `spin_contamination` in the Python dicts. A closed-shell run omits them:
`⟨S²⟩` is exactly zero there by construction, and a key that is always zero invites being read as
a measurement.

A UHF determinant is not an eigenfunction of `S²`, and how far it is from one is the standard
measure of whether the answer describes the spin state that was asked for. In NDDO the
computation is unusually direct — the working basis is orthonormal, which is what zero
differential overlap means, so the α/β MO overlap is `Cᵀα Cβ` with no `S` in the middle. (The
same assumption is why the molden writer has to put `S^{-1/2}` back in.)

A methyl radical gives `0.7541` against an exact `0.75`. The broken-symmetry singlet above gives
`0.9889` against an exact `0` — heavily contaminated, which is precisely what a broken-symmetry
solution *is*, and reporting it is what keeps that visible instead of implicit.

**What the analysis says about the oracle disagreements: they are not saddles.** Ni(CO)₄,
thiophene, nitromethane and ethyne all come back as genuine minima (curvature +17.9, +9.2, +16.0,
+21.1 eV). So the charge-separated Ni(CO)₄ solution is a real minimum that happens to be lower
than MOPAC's, and stability analysis is not the tool that reconciles those rows. That is a
finding, not a shortfall — it rules out a whole class of explanation.

### Fixed — every orbital-Hessian operator, checked against the energy it differentiates

`cphf_apply_a`, `ucphf_apply_a` and the new `triplet_apply_a` are all verified against finite
differences of the energy under an orbital rotation `C → C exp(tκ)` — the triplet one under the
*opposed* rotation `κ_α = +tκ`, `κ_β = −tκ`, since that is what makes it the triplet channel. The
derived relations

    RHF:  d²E/dt² = 4 ⟨U, A[U]⟩    UHF:  2 ⟨U, A[U]⟩    triplet:  4 ⟨U, ³A[U]⟩

hold to a part in 10⁶ on water, H₂S (d shell), stretched H₂, the methyl radical and the
oxygen-atom triplet. The differences are Richardson-extrapolated over `h` and `h/2`: a plain
central second difference carries an `O(h²)` error that, on a curvature of ~30 eV, is the same
size as the agreement being asserted, so the test would otherwise have been measuring its own
step size.

The operators were correct; nothing about response properties or Hessians changes. What the
derivation *did* surface is that the factors differ between references — the closed-shell density
carries occupation 2 where each unrestricted spin density carries 1 — so a raw eigenvalue would
mean two different things depending on the reference while being compared against one shared
threshold. The reported `lowest_ev` is therefore the energy curvature, scaled per reference.

Three defects in the eigensolver were found and fixed by tests written to break it, all of the
same family — **a Davidson that reports an interior eigenvalue as the lowest one, which turns a
saddle into a reported minimum**:

* A single starting vector converges to the lowest eigenvalue whose eigenvector it *overlaps*. In
  a symmetric molecule one amplitude can be orthogonal by symmetry to the mode the analysis
  exists to find. Water's raw eigenvalue moved 8.5927 → 8.5485 eV once the soft end of the
  spectrum was seeded instead; the space is only 8-dimensional there, so the new value is exact
  and the old one was wrong.
* The residual test alone cannot see a lower eigenvalue the subspace has not reached. Where the
  lowest Ritz vector is an exact eigenvector of the operator restricted to one symmetry block its
  residual is *exactly zero* while the true minimum sits in another block — and the preconditioned
  correction, computed from that same residual, keeps expanding inside the block it started in.
  The subspace is now also grown along an independent Krylov sequence from a dense seed, whose
  extremal Ritz values converge to the extremes of the whole spectrum, and convergence is not
  declared until that sequence has run. A regression test builds an operator whose lowest
  eigenvalue (−41) hides behind the largest diagonal entries; the old solver returned +1.
* Two expansion vectors orthogonalised against the same earlier basis are not orthogonal to *each
  other*, and the subspace matrix is a Rayleigh quotient only for an orthonormal basis. The
  skewed version produced Ritz values *below* the true lowest eigenvalue — inventing instabilities
  rather than missing them. Expansion is now strictly sequential.

### Fixed — two UTF-8 BOMs and a stale type stub

`src/lib.rs` and `tools/oracle/build_reference_set.py` had acquired a UTF-8 BOM, which makes
`ast.parse` refuse the Python file outright. `tests/test_packaging.py` already asserts against
both, and `tests/test_stubs.py` caught `python/pm6_rs/_native.pyi` having drifted from the
extension it describes — which is what that test is for.

### Added — the MOPAC oracle goes from 31 values to 200 molecules over five quantities

The oracle was 31 numbers, spread across five test files, each pasted into an assertion as a
literal with its provenance in a comment beside it. It covered 12 elements, one charge state and
two multiplicities. It is now `tests/data/mopac_pm6_reference.tsv`: **200 molecules, 83
elements, charges −3 to +3, multiplicities 1 to 6, and 1030 atomic charges** alongside the heats
of formation, ionization potentials, HOMO and LUMO energies and dipoles.

Nothing in that file is written by hand. `tools/oracle/build_reference_set.py` runs MOPAC
v23.2.5 on every molecule and records what comes back; the geometry column is what was *sent* to
MOPAC, so the test compares two programs at the same geometry rather than against a transcribed
constant. `--check` fails when the file is stale.

**Element coverage is complete by construction, not by recollection.** The sweep reads
`src/data/pm6_parameters.csv` and `pm6_sparkles.csv` — the crate's own tables — and gives every
element not otherwise present the simplest molecule that exercises its parameters: a hydride at
the sum of the two covalent radii, or a trifluoride for the lanthanide sparkles, which have no
valence orbitals to bond with hydrogen. `every_parameterised_element_is_covered` asserts the two
lists agree. Three names are excluded and each says why: At and Fr are placeholder rows
(`uss = betas = 0`, and MOPAC refuses them), and MOPAC declines thorium with "MISSING VAN DER
WAALS RADIUS FOR TH" — a COSMO table, not a PM6 parameter. `Cb` and `Mi` are not elements at all;
the table's own header records that `Z ≥ 97` holds MOPAC input labels, and `Cb` is the capped
bond (`β = −10⁷`).

**The references are taken with `NOMM`.** MOPAC applies MMOK — a molecular-mechanics correction
to the *amide rotation barrier* — by default. It is not part of the PM6 Hamiltonian, it is a
classical patch on top of one, and pm6-rs does not implement it; leaving it on would make the
reference a different model from the thing under test. It is worth 0.511 kcal/mol on a twisted
N-methylacetamide and exactly zero on every planar amide, so the flag changes none of today's
numbers — regenerating with it produced a byte-identical file — and exists so that the twisted
amide now in the set measures the Hamiltonian instead of reporting MMOK as a 0.5 kcal/mol defect.

### Found — 150 of 200 agree everywhere, and most of the rest are pm6-rs being *right*

The disagreements are declared in `KNOWN`, with a reason each. A miss on a molecule in that list
is reported; a miss on anything else fails the run. The list cannot rot in either direction.

**28 of the 41 heat-of-formation disagreements are pm6-rs finding a *lower* energy than MOPAC.**
Both programs minimise the same functional over the same electron count at the same geometry, so
a lower heat of formation is a better solution, not a worse one — pm6-rs reached an SCF minimum
MOPAC's iteration did not. Calling those "disagreements with the oracle" would be wrong, and the
test now prints the direction so the distinction is visible rather than inferred.

What is left, by group:

* **Open-shell transition metals** (23). pm6-rs settles on a charge-separated solution: −3.02 e
  on the nickel of Ni(CO)₄ where MOPAC has −0.36. This is the unphysical metal-anion collapse
  `Pm6Options::d_penalty_start` exists for. `PM6_ORACLE_SCF=steer` turns on the level shift and
  the d-penalty for the whole set and does move several — it also fixes thiophene and two
  non-convergences, and breaks FeCl₃ and the benzene cation, so it is measured and reported
  rather than made the default.
* **Lanthanide sparkles** (14). The obvious fix is wrong, and the oracle is what showed that:
  `src/repulsion.rs` hard-codes a core-core decay rate of 3.0 for every lanthanide while the
  parameter file gives each its own `alp` (Gd 2.1346), which looks like a bug. Substituting the
  per-element value moves GdF₃ from 2.8 kcal/mol off MOPAC to **891**. The constant reproduces
  the core-core; the residual is electronic. That result is now a comment where the constant is,
  so the next person does not spend the same afternoon.
* **Noble-gas hydrides** (5). HeH, NeH, ArH, KrH, XeH are not bound molecules and are present
  only because their elements are parameterised.
* **Degenerate open shells** (2). The benzene radical cation's charges are the same six numbers
  permuted around the ring — pm6-rs localises the Jahn–Teller hole on atoms 0 and 3, MOPAC on 1
  and 4 — and the heats of formation agree. There is nothing to fix. CH₃O• is the same on a
  threefold axis.
* **Five individually unexplained**: thiophene, ethyne, and nitromethane / imidazole / nitrate,
  which sit **0.500 kcal/mol above** MOPAC while their charges and frontier orbitals agree, plus
  the twisted amide at 0.200. Ruled out for those: convergence (bit-identical at `e_tol = 1e-12`)
  and the heat-of-formation bookkeeping (no per-element constant fits 1 N, 2 N and 1 N at the
  same offset). The difference is in the electronic energy, with a density that matches to
  2e-4 e.

## 0.2.6

### Fixed — the analytic k-point response accepted a metal and answered a different question

`kpoint_hessian`, the clamped-ion polarizability, `ε∞` and the Born charges all sort bands into
occupied and virtual **by index** — the lowest `n_elec/2` at every `k`, doubly occupied. That is
the coupled-perturbed problem for an insulator. For a partially filled band it is a different
problem, solved against a reference the SCF never converged.

The comment above that code said "sharp filling only … saying so is better than solving a
different one quietly", and the check underneath it tested that the *electron count* was even —
which says nothing about how the bands actually filled. A band crossing was caught (an occupied
band at or above a virtual one makes the orbital-Hessian denominator non-negative and was
already refused); a partially filled band that stays the highest at every `k` was not, and the
answer came back looking entirely ordinary.

It now measures the occupations the SCF produced and refuses with the band, the `k`-point and
the electron count named. The test is on the occupations rather than on whether smearing was
requested, so a smeared run on a gapped cell — which fills integrally to machine precision, and
is the common case — still goes through. `phonons_dfpt` is unrestricted here and the message
says so: its occupation difference quotient carries the Fermi-surface terms and its derivative
limit covers the degenerate ones.

### Fixed — the binaries shipped without the licences they are obliged to carry

Three separate gaps, all of them in what leaves this repository rather than in what is in it.

**The wheel carried no third-party licence text at all.** `third_party/` was listed under
`[tool.maturin] include` as `format = "sdist"`, so the notices reached the source distribution
and not the wheel — and the wheel is what `pip install` fetches. That wheel contains
`_native.pyd`, into which `include_str!` compiles the PM6 parameter tables extracted from
MOPAC, so it is a redistribution of Apache-2.0 material in object form and §4(a) applies to it.
`license-files` (PEP 639) now places every text under `<dist-info>/licenses/`; the built wheel
was opened and its contents listed, rather than the glob being trusted to have worked.

**MOPAC's copyright notice was nowhere in the repository.** Apache-2.0 §4(c) requires the
copyright notices in the source form to be retained in a derivative work. What was here was a
*citation*, which is a different thing: the holder is **Virginia Polytechnic Institute and
State University**, not either author. The notice its source files carry is now
reproduced verbatim in `third_party/mopac/NOTICE`, together with the statements that
openmopac/mopac ships no `NOTICE` of its own (so §4(d) adds nothing) and that no MOPAC file is
modified here (so §4(b) has nothing to attach to — what stands in its place is the per-module
provenance already in the doc comments).

**No Rust dependency was named anywhere.** `faer`, `rayon`, `pyo3`, `libm` and the ~120 crates
they pull in are linked **statically** into `pm6_rs_cli` and into the extension module in the
wheel. They are all permissive — MIT, Apache-2.0, BSD-2-Clause, Unlicense, Zlib; none copyleft,
none GPL-incompatible — but MIT requires its copyright notice and permission notice to
accompany "the Software or any substantial portion" of it, and a static link is exactly that.
`third_party/rust-crates/` now holds the index and the verbatim texts, deduplicated by exact
content so every distinct copyright line survives, generated by `tools/collect_rust_notices.py`
from `cargo metadata` and the sources cargo itself vendored. Generated, not transcribed, so it
cannot drift from what is actually linked; `--check` fails when it is stale.

While correcting the above: the MOPAC citation read "J. J. P. Moussa" — Stewart's initials on
Moussa's name — in `third_party/mopac/NOTICE` and in `README.md`. It is J. E. Moussa and
J. J. P. Stewart, *J. Open Source Softw.* **11**(119), 8025, doi:10.21105/joss.08025.
And `tools/extract_pm6_params.py` — the script that does the extracting — was the one source
file in the repository with no SPDX header.

`tests/attribution.rs` asserts all of it: that each upstream has a notice and a licence text,
that MOPAC's copyright holder is named in both the notice and `THIRD_PARTY_NOTICES.md`, that
the citation is right, that `license-files` covers every text, that every package in
`Cargo.lock` appears in the Rust index, that the MIT permission notice is actually present in
the shipped texts, and — walked rather than listed, so a new file cannot slip through — that
every `.rs` and `.py` file carries an SPDX header.

### Added — the coupled-perturbed solver's budget is settable, and supercell phonons return their eigenvectors

**`cphf_max_iterations` and `cphf_tolerance`**, on `Pm6Options` and through the `scf={...}` dict
that every Python entry point already takes. Four compile-time constants in two files
(`CPHF_MAX_ITER`/`CPHF_TOL` molecular, `MAX_ITERATIONS`/`TOLERANCE` k-point) meant a stiff
reference — a small gap, a stretched bond, the geometries a transition-state search walks
through — could exhaust the cap with no way to ask for more short of editing the source.

`cphf_tolerance` is an `Option` and defaults to `None`, meaning "each solver's own default",
because the two measure different residuals: the molecular one tests `‖r‖ ≤ tol·max(‖b‖, 1)` on
the occupied–virtual amplitudes at `1e-9`, the k-point one tests `‖r‖ < tol·‖g‖` over all `k` at
`1e-10`. One number would have meant two things and quietly changed one of them; `Some` now
overrides both, and the iteration cap — genuinely the same quantity — is a plain `usize` with
one shared default.

**`phonons(eigenvectors=True)`**, on the native call and on `PM6.get_phonons`. The supercell
route returned frequencies and nothing else, so anything that needed to know *what moves* — an
animation, a mode assignment, a symmetry label — had to go through `phonons_dfpt` or rebuild the
dynamical matrix by hand. It now returns `eigenvectors_real` / `eigenvectors_imag` in the same
shape `phonons_dfpt` uses: one **column** per mode, indexed `[q][row][mode]`.
`ForceConstants::modes` is the Rust side, and `frequencies_cm` is now that with the vectors
dropped, so the two cannot disagree about ordering or about the zone-centre projection — which
matters, because at Γ the spectrum is built in the complement of the translation subspace and
the eigenvectors have to be mapped back through it.

### Fixed — `pm6-rs optimize` died with a `KeyError` after doing the work

The command wrote its output geometry, printed `Converged: True after 5 steps`, and then
raised `KeyError: 'energy_ev'`. The CLI reads that key; `python.rs`'s `optimize` never set it.
`optimize_transition_state`, ten lines away, does — which is why `saddle` worked and
`optimize` did not.

It shipped because **no test had ever run the `optimize` subcommand**. The CLI's entire
end-to-end coverage was `--help`, `charges` and `energy` on one water molecule. A defect of
this shape is invisible to unit tests by construction: every layer underneath was correct and
the only thing wrong was the name of a key at the seam between them.

Two neighbours of the same kind went with it: `orbitals` formatted `homo_ev`/`lumo_ev` — both
`Option<f64>` — with `:.8f`, a `TypeError` on any system with no frontier orbital; and
`phonons` printed the label `Supercell:` above the value of `qmesh`, which is the
thermodynamic q-mesh and not the supercell. `_entry` now also catches `KeyError`/`TypeError`
and reports them as internal errors rather than tracebacks, though the real protection is the
matrix below rather than the catch.

### Added — every command, mechanically, against every kind of system

`tests/test_cli_matrix.py` runs the product of command × system × method × reference × option
group as subprocesses. Two assertions: **`Traceback` never appears in stderr**, whatever the
combination; and the outcome matches an explicit table of which combinations are meant to be
refused and with what message — so a case that should have worked and did not, *and* one that
should have been refused and quietly returned a number, both fail.

The default tier is pairwise (~90 cases, 30 s); `--runslow` adds the full cartesian product
(~1100 cases). `tests/conftest.py` gives the `slow` marker teeth — it had been in use in
`tests/test_ase_npt.py` for two releases without being registered, so it warned on every run
and deselected nothing.

It found things on its first run: `saddle` on H₂S walks uphill from a minimum into a geometry
whose SCF does not converge (a correct loud refusal, now in the table), and every periodic CLI
path — none of which had ever been executed by a test.

`examples/polyethylene.xyz` and `examples/nacl.xyz` are new. Both CLIs have advertised reading
a cell from an extended-XYZ `Lattice="…"` comment since 0.2.0, the README shows
`pm6-rs stress chain.xyz`, and **no example file carried a lattice and `chain.xyz` did not
exist**.

### Fixed — the long-range monopole term double counted, and its response half was missing

Two defects in the same place, found by bisecting a zone-centre disagreement between
perturbation theory and the analytic k-point Hessian — the identity the module's own test
asserts, run on systems the test's H₂-chain fixture cannot reach.

**The classical term double counted every near neighbour.** `long_range_q` summed the full
Ewald monopole kernel `q_a q_b ∇∇v` over the whole lattice. But the SCF's long-range potential
is `pbc::fock::long_range_potential`, which is the Ewald sum **minus the bare `1/R` of every
pair inside the integral cutoff** — those pairs are already described, far better than by a
point charge, by the NDDO two-centre integrals that `skeleton_q` differentiates. The same
subtraction has to be made in the second derivative and was not. On a 3 Å H–F chain the double
count is **1.06 eV/Bohr²** against a largest force constant of 16.6.

That is what made the term unusable at the zone centre, and an earlier 0.2.6 draft responded by
switching it off there — which fixed methane in a box (where the true term is nothing) and lost
the Madelung force constants of every ionic cell (where it is a great deal). With the
subtraction the term is correct at every `q`, `q = 0` included, and nothing is switched off:
the reciprocal half excludes `G + q = 0`, which *is* the statement that what comes back at Γ is
the analytic, transverse part rather than the direction-dependent non-analytic one. For the
`q → 0` limit along a stated direction — the LO–TO opening — `frequencies_at_gamma_along` still
takes the direction explicitly and builds it from Born charges and `ε∞`.

**The response had no long-range channel at all.** The monopole enters `D(q)` twice: once as
the classical force constants above, and once through the *response* — a displacement changes
`φ` at frozen charges, and the response density changes the charges that make `φ`. The analytic
k-point Hessian has had both since 0.1.2 (`long_range_potential_derivatives` and
`monopole_coupling`); DFPT had neither. Proven rather than argued: disabling the analytic path's
copy of the channel brought the two responses to **2.2e-8 eV/Bohr²** of each other.

Supplying it needed a phased Ewald **potential and gradient** — the same lattice sum
`phased_kernel_hessian` takes two derivatives of, taken zero and one times — in all three
dimensionalities. `MonopoleChannel` is the result. At `q = 0` it is pinned against two
independent references it shares no code with: `pbc::ewald` with the same near-pair
subtraction, and central differences of `long_range_potential` itself. It reproduces both to
**nine significant figures** in 3-D and in 1-D.

Measured at Γ against the analytic k-point Hessian, which is itself pinned to finite
differences:

| system | before | after |
|---|---|---|
| H–F chain, 3 Å repeat | 12.52 cm⁻¹ | **1.08 cm⁻¹** |
| polyethylene chain | 50.91 cm⁻¹ | **2.76 cm⁻¹** |
| `D(0)` worst element, H–F chain | 3.92e-2 eV/Bohr² | **1.61e-3 eV/Bohr²** |

The remaining `1.61e-3` is the reference's own noise: its skeleton is a finite difference of the
analytic gradient at step `1e-4`, and that half alone contributes `1.14e-3`.

`LongRange::Off` now switches off **both** halves, so the difference between `Auto` and `Off`
remains exactly "what the long-range physics contributes" rather than one half of it. The field
response carries the channel too, which is physics the clamped-ion polarizability and `ε∞` were
missing: `born_charges_reproduce_the_molecular_atomic_polar_tensor` sees its image residual grow
from 4.4e-5 to 6.2e-5 e at an 80 Bohr box while the fitted exponent stays at 3.00 and 3.01 —
`1/L³` is a dipole array, which is what the new term is.

### Fixed — a slab's site potentials were missing their whole reciprocal-space half

`recip_2d` took `energy` and `gradient` and **not `potential`**. So for a 2-D cell the array of
per-site potentials carried the real-space sum and the self term and nothing else — no
reciprocal sum, no `G = 0` term. `pbc::fock::long_range_potential` puts that array on the Fock
diagonal of every slab, so it reached slab SCF energies, forces, and everything built on them.
On a neutral water molecule in a 6 Å cell the missing part is **8.1 eV**.

It survived because the slab *energy* is right and is tested — `slab_2d_agrees_with_vacuum_padded_3d`
pins it against a vacuum-padded 3-D calculation — while the identity that would have caught
this, `site_potentials_reproduce_the_energy` (`E = ½ Σ q φ`), ran on a 3-D cubic cell **only**.
An energy computed by one route can be right while the potentials it is not computed from are
wrong. That test now runs in all three dimensionalities, and fails by a factor of eighteen on
the old code.

Found from the other side: the perturbation theory's new phased potential kernel disagreed with
`pbc::ewald` by 8 eV on a slab while agreeing to nine figures in 3-D and 1-D. A direct real-space
lattice sum was brought in to arbitrate and sided with the kernel;
`diagnostic_slab_potential_by_direct_summation` keeps that third opinion. With `recip_2d` fixed
the two constructions agree, and the zone-centre kernel test now asserts all three
dimensionalities instead of excusing the slab.

### Fixed — the long-range force constants had the wrong sign

`long_range_q` returned **minus** `∂²E_LR/∂R∂R`. `d = R_b + T − R_a`, so `∂/∂R_a = −∇_d` while
`∂/∂R_b = +∇_d`: the mixed second derivative carries one factor of `−1` and the on-site one
carries two. The sum was written without either.

Nothing caught it, and it is worth saying why, because all three existing tests look like they
would. `the_long_range_acoustic_sum_rule_stays_finite_at_the_zone_centre` checks **row sums**,
which any overall sign satisfies. `the_slab_kernel_closes_linearly_in_q` and its wire twin check
the **rate** at which the kernel opens as `q → 0`. `the_long_range_term_can_be_switched_off_and_its_size_measured`
checks that the term has a **size**. A matrix negated throughout passes all three.

What catches it is a reference with a sign in it:
`the_long_range_force_constants_match_finite_differences_of_the_ewald_force` central-differences
the Ewald force at frozen charges, minus the near pairs, and compares element by element. On a
LiH rocksalt cell the old code was out by `7.648e-1` on a term of size `3.824e-1` — exactly
twice, the signature of a pure negation — and the fixed code agrees to `4.9e-10`.

Combined with the two corrections above it, the zone-centre picture on a 3-D ionic crystal is:

| LiH rocksalt, `D(0)` vs the analytic k-point Hessian | worst element |
|---|---|
| 0.2.5 | 5.46e-1 eV/Bohr² (the long-range term simply absent) |
| with `long_range_q` re-enabled but still negated | 1.09e0 eV/Bohr² |
| 0.2.6 | **3.9e-9 eV/Bohr²** |

and the response half of that split is **7.8e-10**, at every integral cutoff from 12 to 30 Bohr.

### Fixed — perturbation theory now reproduces its own supercell at `q ≠ 0`

The `−T` exchange block of the response kernel was written as the **complex conjugate** of the
`+T` block. `ΔF` is the derivative of a symmetric matrix along the complexified displacement
pattern `u e^{iq·R}`, so it stays *symmetric* rather than becoming Hermitian:
`ΔF_{λR',μR} = ΔF_{μR,λR'}`, which in the convention where the row cell carries the phase reads

```text
Δf_{λμ}(−T) = e^{−iq·T} Δf_{μλ}(T)
```

— a phase, not a conjugation. The two coincide exactly when `Δf(T)` is real, which is the zone
centre and nowhere else. `bare_perturbation` had always used the phase; only the kernel
disagreed, which is why the fixed-density skeleton folded onto its supercell at `q = ½` to
`0.000 cm⁻¹` with all nine glide degeneracies intact while the full response returned eighteen
distinct values, every one too high, by up to **128.1 cm⁻¹**.

`tests/dfpt_zone_boundary.rs` measures it without a second method: a `2×` cell at `q = 0`
carries exactly the primitive cell's `q = 0` and `q = ½` modes, so stripping the `q = 0` half
out of the supercell spectrum leaves the true `q = ½` one. It now folds to **0.000 cm⁻¹ with
9 of 9 degenerate pairs**, and both tests in that file run by default instead of being
`#[ignore]`d reports of a defect.

The bisection is worth recording, because its first conclusion was wrong. "The skeleton folds
and the response does not, so the defect is in the response" was true at `q = ½` and said
nothing about `q = 0`, where a *different* defect — the two above — sat in the skeleton. Reading
the folding test as though it localised both cost a pass. The zone-centre split
(`diagnostic_is_the_degeneracy_breaking_born_von_karman_aliasing`, which also rules out the
aliasing its name asks about) is what separated them.

### Found, not fixed — the perturbation theory's bare Fock derivative is wrong on a d shell

What is left after the four corrections above, and the reason cubic SrTiO₃ still splits its
symmetry-required degeneracies. `bare_perturbation` disagrees with a **finite difference of the
Fock builder** — the SCF's own, sharing no derivative code with it, and what the analytic
k-point Hessian uses — by 90% of the term on a Na p × Cl d(z²) element:

| cell | d shell | `bare_perturbation` vs the FD Fock derivative |
|---|---|---|
| NaF | no | 8.7e-8 of 1.25 eV/Bohr |
| NaCl | on Cl | **3.66e-1 of 4.09e-1** |

Same structure, same mesh, only the shell moves. At the zone centre it costs 1.30 cm⁻¹ on
NaCl, 1.80 on LiCl, 44.8 on cubic SrTiO₃, and a 1+2 break of every 3-fold degeneracy; cells
with no d shell are exact (LiH rocksalt, 3.9e-9). It is not a convergence artefact — the split
is unchanged over four decades of response tolerance and over meshes of 6, 8 and 10 — and not
Born–von Kármán aliasing, which the diagnostic above rules out.

**The blast radius is bounded, and the new `tests/d_element_derivatives.rs` is what bounds it.**
The molecular analytic Hessian agrees with finite differences of its own gradient to 4.0e-8 on
H₂S, 1.4e-6 on CH₃Cl and 1.0e-6 on ZnCl₂ — so the shared `pair_dual` machinery is right, the
molecular path is unaffected, and so is `periodic_hessian`, which differences the Fock builder
rather than differentiating it. That file did not exist before: PM6's d shell was covered by
the oracle for energies, gradients and dipoles and by nothing that differentiates twice.

**For a periodic cell containing Si, P, S, Cl, Br, I, Zn, Cd, Hg or a transition metal, prefer
`periodic_hessian` at Γ and the supercell route elsewhere.** The evidence is kept in
`the_bare_perturbation_matches_a_finite_difference_of_the_fock_builder`, `#[ignore]`d.

### Found, not fixed — perturbation theory does not reproduce its own supercell at `q ≠ 0`

`tests/dfpt_zone_boundary.rs`, both `#[ignore]`d, in the manner of
`report_the_lattice_cutoff_discontinuity`.

A 2× cell at `q = 0` carries exactly the primitive cell's `q = 0` and `q = ½` modes, and DFPT
at `q = 0` is independently verified. So `DFPT(2× cell, q=0)` minus `DFPT(1× cell, q=0)` is the
true `q = ½` spectrum, obtained from DFPT at the `q` where DFPT is trusted — no second route,
no finite differences. On polyethylene the `q = 0` half folds in to **1e-4 cm⁻¹**, the true
`q = ½` spectrum is **nine exact degenerate pairs** (the glide requires them), and
`DFPT(1× cell, q = ½)` returns **eighteen distinct values**, every one **too high**, by up to
**128 cm⁻¹**. Diamond splits its X-point TA and TO degeneracies the same way (880.7/902.3 and
1269.8/1284.1).

The bisection **localizes it**: the fixed-density skeleton folds onto its own supercell at
`q = ½` to **0.000 cm⁻¹** with all nine degeneracies intact, so the bare perturbation, its
phases, the pair enumeration and the mass weighting are all correct at the zone boundary and
the whole defect is in the **self-consistent response**.

Ruled out along the way: time-reversal reduction of the k-mesh (`band_pairs` rebuilds the
*full* mesh, and an HF chain long enough for a 2-point mesh gives identical answers on meshes
of 2, 4, 6 and 8, where only the first folds nothing); k-mesh convergence (identical at 16, 24
and 32); and — now — **the long-range monopole term**, both halves of it. The two fixes above
leave this number *bit-identical* at 128.129 cm⁻¹, which is a stronger statement than the
earlier "same size with it off": the term has since been corrected and completed, and it still
makes no difference here.

The same fingerprint appears at Γ on cubic SrTiO₃, where the analytic k-point Hessian holds its
symmetry-required 3-fold degeneracies to 0.004 cm⁻¹ and DFPT splits them. That split **tracks
the Born–von Kármán aliasing of the response density**: `Δp(T) = Σ_k w_k e^{−ik·T} ΔP(k)` is
periodic on the supercell of the k-mesh, while the kernel reads it at *pair* translations that
run out to the integral cutoff, so any pair beyond that supercell reads an aliased block.
Shrinking how far the cutoff reaches, at a fixed 5×5×5 mesh and a fixed point group:

| lattice constant | cutoff spans | analytic split | DFPT split |
|---|---|---|---|
| 3.905 Å | 4.1 cells | 0.004 cm⁻¹ | **76.1 cm⁻¹** |
| 6.000 Å | 2.6 cells | 0.003 cm⁻¹ | **7.1 cm⁻¹** |

A tenfold fall for a 1.6× reduction in reach. That is not proof — the analytic path performs
the same replicating transform over the same translation set and is unaffected, so the
asymmetry between them is not yet located — but it is where the next attempt should start, and
it is a sharper statement than "somewhere in the response".

The repo's own `at_a_commensurate_wavevector_it_reproduces_the_supercell` passes because its
fixture is an H₂ chain on a 2-point mesh — two atoms, one bond, no symmetry to break.
**Use the supercell route away from Γ, and at Γ prefer `periodic_hessian` on any cell whose
integral cutoff reaches past the k-mesh's Born–von Kármán supercell.**

### Fixed — frequencies stopped guessing which modes are the translations and rotations

`vibrational_analysis` projected the rigid-body subspace out of the mass-weighted Hessian,
diagonalized the full `3N × 3N` result, then sorted the eigenvalues by magnitude and set the
`n_zero_modes` smallest to zero. That rule says "the smallest modes are the translations and
rotations", which is true of ordinary molecules and is not a fact about the mathematics.

It now diagonalizes **in the complement** of that subspace: `eckart_null_space` gains a
Householder-QR complement, `Qᵀ H Q` is `(3N−6) × (3N−6)`, and its eigenvalues are the
vibrations by construction. Nothing is ranked and nothing is pinned. `vibrational_indices`
records which entries of the `3N` arrays are which, so `vibrational_frequencies_cm` and
`IrSpectrum::vibrational_bands` index instead of testing `f == 0.0` — a value test that a
genuinely zero vibration would defeat.

`frequencies_cm` keeps its `3N` length. The CLI prints the vibrations with a one-line summary
(`3 vibrational modes; 0 imaginary; 6 translations/rotations removed`) rather than nine rows
including six zeros; `--all-modes` restores the old listing.

**The Hessian itself is untouched.** `analytic_hessian`, `pm6_rs.hessian(...)` and the
`hessian` CLI command return the raw Cartesian second-derivative matrix exactly as before —
translations and rotations are not projected out, which is what an external optimizer expects.

### Fixed — the periodic acoustic branches, the mass table, and the thermodynamics

* **Acoustic modes at Γ are exactly zero.** After the acoustic sum rule is imposed, a uniform
  translation is a null vector of `D(0)` by construction, and what an eigensolver returns for
  it is roundoff — reported as `−0.002128 cm⁻¹`, which reads as an imaginary frequency.
  `frequencies_cm` now diagonalizes in the complement of the translation subspace at Γ,
  licensed by an `acoustic_sum_rule_imposed` flag rather than by a tolerance on a measured
  residual: "is this zero by construction" is a fact about how the object was built.
  `acoustic_residual_cm` becomes the Rayleigh quotient `tᵀ D(0) t` measured *before* the
  projection — the diagnostic it was meant to be, where it used to be "the largest of the
  `dimensionality()` frequencies smallest in magnitude", which identified the acoustic branches
  by size and under-counted them (a wire and a slab have three, not one and two).
* **One mass table.** The periodic code carried a hard-coded `[f64; 87]` while the molecular
  vibrational analysis read `Pm6Element::mass`, and they disagreed — Ti 47.90 vs 47.867, H
  1.00790 vs 1.008. The array also ran out at `Z = 87` and returned a **1e-6 amu** floor past
  it, which would have produced frequencies larger by ~7000× with nothing to say so. Both
  arrays are gone; an element the parameter set does not cover is an error.
* **The zero-point energy and free energy say what they skipped.** Imaginary branches are
  undefined in the harmonic partition function and were dropped silently, turning "this
  structure is not a minimum" into a plausible number. `SkippedModes` travels with them.

### Added — periodic geometry relaxation, ions and lattice

`pbc::relax::relax_periodic`, `pm6_rs.relax_cell(...)`, and `pm6-rs optimize` on a cell.
`RelaxMode::{Ions, Cell, All}` with a six-component `cell_mask` in ASE's Voigt order.

Ions move in **fractional** coordinates so they ride with the lattice; the lattice moves
through a symmetric **strain**, because `∂E/∂ε` is exactly what `pbc::kgradient` already
computes and because strain cannot rotate the cell (a rotation costs no energy, so leaving it
in gives the optimizer three flat directions to wander along). The two blocks are scaled to
comparable magnitudes by `V^{1/3}` before reaching L-BFGS.

The optimizer itself moved to `src/lbfgs.rs` and is now shared: the molecular path and the
periodic one run the same two-loop recursion, uphill guard, Armijo backtracking and curvature
filter rather than two copies that could drift.

Measured on polyethylene: `c = 2.5361 Å` from starting points of both 2.45 and 2.65 Å (5e-3 Å
apart), against the README's ASE `FrechetCellFilter` route at 2.529 Å and experiment at 2.53.

**The cutoff discontinuity is reported, not smoothed.** The periodic energy is not continuous
in the lattice parameter — a shell of images crosses the fixed integral radius and the energy
steps, 0.517 eV on cubic SrTiO₃ as measured in 0.2.5 — and a cell relaxation walks into it.
`image_shifts(cutoff).len()` is a pure function of the cell, so `cutoff_shell_crossed` says
whether it happened during the run. A stalled relaxation with a large residual stress and a
crossed shell has stalled *on the step*.

### Fixed — an explicitly-given k-mesh was never checked, and was 28 eV wrong

`automatic_mesh` has documented the criterion since 0.2.0 — "the mesh needs `n_i · w_i ≥
cutoff` along each periodic axis" — and applied it only when `kpts` was `None`. An explicit
`--kpts` bypassed it. Methane in a cubic cell, converged value −177.169 eV:

| cell | 2×2×2 | 3×3×3 | 4×4×4 | 5×5×5 |
|---|---|---|---|---|
| 6 Å | **−205.862** | −177.169 | −177.169 | −177.169 |
| 8 Å | **−182.579** | −177.167 | −177.167 | −177.167 |
| 10 Å | −177.168 | −177.168 | −177.168 | −177.168 |

`n = 2` is not a coarse answer, it is a different one, and `n = 3` is already exact. It is
honest undersampling rather than a k-mesh bug: the 2×2×2 mesh reproduces a 2×2×2 supercell at
Γ to every printed digit (−1646.89206 / 8 = −205.86151), and *that* supercell is undersampled
by the criterion the Γ path already applies.

0.2.5 declined to extend the check past `n = 1`, reasoning that demanding the Born–von Kármán
supercell clear the cutoff "would refuse a great deal of legitimate work to catch a case that
is a convergence error rather than a categorical one". The measurement says otherwise. The
cost is real and `allow_undersampled_cell` is the answer to it: a finite-difference test
compares an analytic derivative against **its own** energy, so a coarse mesh is right there
and `tests/crystal_derivatives.rs` now says so explicitly. It is a threshold on a decaying
quantity, so it is necessary and not sufficient — 8 Å at `n = 2` clears 30 Bohr by 0.24 and is
still 5.4 eV out. It catches the cliff, not the tail.

Two consequences worth stating, because both are visible from outside:

**The message changed.** The Γ-only special case became the same rule stated for any mesh, so a
refusal now names the mesh, the Born–von Kármán supercell it is equivalent to, the cutoff it
fails to clear, and a mesh that would pass. Anything matching on the old phrase `Gamma-only`
matches nothing now — `tests/test_lazy_and_parity.py` and `tests/test_ase_npt.py` were doing
exactly that, and match on the rule instead.

**It refused several of this repository's own tests**, which is the guard working: they use
coarse meshes deliberately, to exercise a property of the method rather than to converge a
number. `tests/dfpt_coverage.rs` takes the override in its shared helper (and keeps a
guard-armed one for the test that is *about* the guard); `tests/dfpt_commensurability.rs`
moves to a 4-point mesh, where it turned out one test had been passing on the wrong refusal —
the undersampling message also contains "k-mesh" and "kpts", so `a_q_off_the_mesh_is_refused`
had stopped testing off-mesh `q` entirely.

### Fixed — `level_shift` and `damping` did nothing on the closed-shell path

`rhf_loop` never read `options.level_shift_ev`, `options.damping`, `d_penalty_start` or
`d_penalty_iters`; only `uhf_loop` did. Confirmed by measurement: water's energy and LUMO were
bit-identical with `level_shift_ev = 5.0`, `damping = 0.5` and `use_diis = False`.

This also retires a supporting observation in the 0.2.5 changelog. The SrTiO₃ investigation
noted, while ruling out a second SCF solution, that "`level_shift_ev` and `damping` alter
nothing, to five decimals". They altered nothing because SrTiO₃ is closed-shell and the
options were no-ops. The cutoff-discontinuity conclusion stands on its own evidence — a
0.517 eV step with identical slopes either side and an unchanged iteration count — but that
sentence was measuring this bug.

### Fixed — a convergence aid was moving the reported orbital energies

`F' = F + shift(I − P)` leaves the occupied eigenvalues alone and raises every virtual one by
exactly `shift`, and `uhf_loop` returned the **shifted** eigenvalues. Measured on the methyl
radical: `level_shift_ev = 5.0` moved the reported LUMO from 0.787419 to 5.787419 eV, exactly
the shift. It contaminated `lumo_ev`, `homo_lumo_gap_ev` and the molden `Ene=` line. Undoing
it is a subtraction, not a second diagonalization.

### Fixed — `e_tol = 0.0` converged instantly, in all four periodic and DC loops

`tolerance_ratio(de, 0.0, 0.0, 0.0)` returned `0.0`, and every periodic loop tests
`ratio < 1.0`, so iteration 1 "converged". The molecular loop was immune only because it also
tests `de < e_tol` directly. With no criterion active at all the honest answer is that
convergence cannot be established, so it returns infinity. Both periodic loops also gained a
**`ΔP` criterion**: an energy-only test passes a density that is sloshing between two
arrangements of nearly equal energy, which is exactly the failure mode a small-gap cell has.

### Added — a periodic SCF that fails says what it was doing

"did not converge after 400 iterations (worst criterion 1.2e4x its tolerance)" is where every
periodic SCF failure ended. The loops now keep a per-iteration record — energy, density
residual, fractionally-occupied level count, `µ`, and the spread of the net atomic charges —
and a failure reports the **convergence ratio**, fitted from `log(residual)` against iteration
number, over the whole run *and* over the last 30 iterations. Reporting both is deliberate:
they disagree, and the disagreement is the finding.

What the three observed failures actually are, measured rather than assumed:

* **Silicon on a 6×6×6 mesh is stiff, not unstable.** The residual falls at **0.9937 per step**
  over 400 iterations with the charge spread swinging **0.000 e** — no sloshing at all — and
  6..8 of 2016 levels fractionally occupied, so it is not metallic either. But the decay is
  *punctuated*: any given 30-iteration window may show it rising (1.05/step), and it still
  misses tolerance at **4000** iterations. So the honest report is the rate, the projected
  iteration count, and the fact that the two windows disagree — the mixer is being disturbed
  rather than the iteration diverging. A first draft of this message called it charge sloshing
  on the strength of a sign-pattern test, and that was wrong.
* **Zinc-blende ZnS is level crossing**, and a wider smearing width cures it: 224 iterations
  down to 25. The 0.01 eV default had additionally converged it to a **different solution**
  (band gap 2.635 eV against 3.942 at every width ≥ 0.05).
* **Rocksalt NaCl really does slosh** — 1.1 electrons between Na and Cl with `µ` swinging
  12 eV — with the **charge moving first and `µ` following**, not the other way round. And it
  **still arrives**. An oscillating SCF here is not necessarily a lost one, and the message
  says so rather than pronouncing it doomed.

`PM6_SCF_TRACE=1` prints the same record per iteration, in the manner of `PM6_TIMING`, which
is how each of the above was measured.

### Added — a fallback ladder, with Kerker-style preconditioning

One mixing scheme cannot serve every system, so the k-point SCF escalates instead of running a
single setting into the iteration cap. Assessed on a 40-iteration window, because one step says
nothing — these residuals fall for a stretch and then jump:

1. **Pulay** at the requested damping. Where every run starts, and where a gapped insulator
   stays: diamond still converges in 16 iterations, untouched.
2. **Kerker-preconditioned mixing**, entered when the residual stops falling or falls slower
   than 0.99 per step. History reset, step cut to 0.1.
3. **A widened smearing width** on top, entered if that is still not enough.

Kerker's preconditioner multiplies the reciprocal-space density residual by `q²/(q² + q₀²)`,
suppressing the long-wavelength component because that component is a bulk transfer of charge
and is what sloshes. There is no plane-wave density here to transform — but that channel has an
exact counterpart in a minimal atomic basis: the **net atomic charges**, which are the traces
of the home-cell diagonal blocks, and which are precisely what was measured swinging by 1.1
electrons on NaCl. So the residual is split into the part that changes them and the part that
does not, and only the first is scaled. The traceless part — the bonding — is untouched, which
is what makes it preconditioning rather than damping.

Measured: **ZnS 224 → 85 iterations, NaCl → 80, diamond unchanged at 16.**

**Every escalation is reported**, in the result and in the failure message. A number obtained
under settings the caller did not choose should not look like one obtained under settings they
did — and the smearing rung changes the functional being minimised (`E − TS` at a wider width),
which is not a detail to leave implicit.

**Silicon still fails**, and now says what was tried: both rungs ran, the residual is at
0.9983 per step over 600 iterations, and it does not arrive. That is reported rather than
papered over.

### Found — perturbation theory is wrong at Γ too, on cubic SrTiO₃

The `q = 0` verification that the zone-boundary bisection above rests on holds for
polyethylene, methane and the H₂ chain. It does **not** hold everywhere. On cubic SrTiO₃ the
analytic k-point Hessian gives acoustic modes of 0.001 cm⁻¹, an acoustic sum rule closing to
9.5e-11 Hartree/Bohr², and a spectrum of clean cubic 3-fold degeneracies
(−191.46×3, −133.44×3, 0×3, 48.02×3, 640.18×3). DFPT gives
−191.88, −187.07×2, −84.98, 0×3, 11.84×2, 169.19×2, 176.45, 645.6, 653.71×2 —
**every degeneracy broken**, and modes wrong by up to 133 cm⁻¹.

`long_range="auto"` and `"off"` give bit-identical answers here, so the long-range term is not
involved. Broken degeneracies are the same fingerprint as the zone-boundary defect, and the
same subsystem — the self-consistent response — is the remaining suspect. The `q = 0` claim in
`docs/scope.md` is bounded accordingly.

### Added — a `-inf` in the perturbation response cannot escape silently

Every division in the response assembly is guarded except the occupation difference quotient
`(f_n − f_m)/(ε_n − ε_m)`, which is evaluated whenever `|Δε| > 1e-8` eV and is bounded only by
`Δf / 1e-8` just above that cut. With smearing it is naturally bounded by `1/(4σ)`; with sharp
occupations it is unbounded, which is the response of an unsmeared metal failing to exist
rather than a numerical accident. A non-finite `D(q)` is now an error naming the worst level
pair, its separation and its occupation difference. (HgF₂ in the fluorite structure was checked
across smearing, mesh and long-range settings and is finite in all of them.)

### Added — molden that other viewers can read, with coefficients that match the basis

`[GTO]` is now the default basis block and `[STO]` is `--molden-basis sto`. Both halves of the
old choice were wrong: `[STO]` represents PM6's Slater basis exactly and is **ignored by most
viewers** (Jmol, Avogadro, VMD show the geometry and no orbitals), and a `[STO]` line is a
single Cartesian monomial while two of the five real d functions are sums of monomials — so
**every d-block molecule was refused**, including S, P, Cl and every transition metal.

The expansion is of PM6's own Slater functions, at PM6's own `ζ` and principal quantum
numbers, and it is **computed rather than transcribed** (`src/gto.rs`). The published STO-nG
tables are numbers, and a wrong digit in the fourth place produces orbital pictures that look
entirely plausible; here the exponents are even-tempered, the contraction coefficients follow
in closed form from a Gaussian overlap matrix and quadratures against the exact Slater
function, and the achieved overlap is a value the caller can read. It reaches 0.9998 at six
primitives, which is what the tables reach.

**The coefficients now belong to the basis the file declares.** NDDO works in an implicitly
orthogonalized basis, so its coefficients and the listed Slater functions differ by `S^{−1/2}`
— a fact the file used to carry as a four-line apology. `S` is the crate's own overlap, and
`C_AOᵀ S C_AO = I` to 1.3e-15 where the raw coefficients are off by 0.57.

`[FREQ]` and `[FR-NORM-COORD]` carry the vibrations rather than all `3N`, so a viewer's mode
list no longer begins with six entries that animate as nothing.

### Added — orbital output worth reading

`orbitals` gains `ao_labels` (`"1 O 2px"`) — a comment in `python.rs` had referred to "the
order `ao_labels` reports" since the function was written, and no such thing existed — plus
per-spin `homo_alpha_ev`/`lumo_beta_ev`. `pm6-rs orbitals --coefficients` prints the labelled
coefficient matrix and `--window N` restricts it to the N orbitals either side of the gap.

### Added — per-axis periodicity, and a k/q surface that says what it means

`--pbc` accepts `TFF`, `T F F`, `T,F,T`, `110`, axis names (`--pbc z`, `--pbc xy`) and `none`;
`--pbc-x/--pbc-y/--pbc-z` override one axis without restating the others. `--pbc` on a system
with no lattice is now an error rather than silently ignored. `--kpts` takes a single integer
meaning "N per periodic axis", and forces a non-periodic axis to one point. `--qpoints`
documents that `q · kpts` must be integral for `phonons-dfpt`.

### Added — divide-and-conquer reaches the optimizer, and has an off switch

`--dc` was accepted by `optimize` and **silently ignored**: the optimizer called
`closed_form_gradient` unconditionally, so a caller who asked for divide-and-conquer got the
dense `O(N²)` relaxation and no indication of it. A system large enough to want
divide-and-conquer is exactly a system one wants to relax.

`optimizer::optimize_with_dc`, `pm6_rs.optimize(dc={...})` and `pm6-rs optimize --dc` now
relax on the divide-and-conquer energy and its analytic gradient. The **same** L-BFGS runs
either way — only the closure that evaluates a point differs — so the two cannot converge to
different criteria or take different steps for the same gradient. The result reports which
engine ran.

`--dc` and `--no-dc` are now an explicit pair. `--dc-core-size` and `--dc-buffer` used to
*imply* `--dc`, so a script could not pass tuning parameters and leave the choice of engine to
a separate switch; they only tune now.

`OptResult` gains `energy_ev` and `heat_of_formation_kcal` directly, and its `scf` becomes
`Option<Pm6Result>` — the divide-and-conquer path does not produce one, and a field that is
sometimes meaningless is better spelled that way than filled with a placeholder.

### Fixed — the optimizer solved every SCF twice

The Armijo line search ran `run_pm6`, and `closed_form_gradient` then re-ran the same SCF at
the same accepted geometry. The line search now asks for the gradient directly: NDDO's is
Hellmann–Feynman over the converged density and costs a few percent on top of the SCF that
produced it. `OptOptions::grad_step` — declared, defaulted, documented and read nowhere, for a
gradient that has been analytic throughout — is gone, and `optimize`'s `max_iter`/`gtol`/
`history` are reachable from Python for the first time.

### Added — attribution that says which lines

`third_party/mopac/NOTICE` and `third_party/pyseqm/NOTICE` (the other two upstreams already
had one), `third_party/README.md` as an index, and an Attribution table in the README. A bare
license text says what the terms are and nothing about which lines of this repository they
cover; `third_party/mopac/` and `third_party/pyseqm/` held an Apache-2.0 and a BSD-3-Clause
text a reader had no way to connect to anything. A test now fails if a directory there lacks a
notice or is missing from the index, and the sdist carries them.

## 0.2.5

### Fixed — the D3 `C6` interpolation returned a finite energy with NaN forces

Found by running the 0.2.0–0.2.4 feature set over three real crystals. Periodic **titanium**
and rocksalt **NaCl** came back with a perfectly ordinary dispersion energy and forces of
`NaN`. Diamond was clean, which is why nothing caught it earlier.

`getc6_g` interpolates `C6` over reference coordination numbers with Gaussian weights
`exp(−4[(ΔCN_i)² + (ΔCN_j)²])`. An atom whose coordination sits far from every reference point
drives all of those to **subnormals** — fcc titanium has twelve neighbours, putting `CN ≈ 12`
where the reference set stops far short, so `ΔCN > 10`.

The value survived that: a ratio of two subnormals is an ordinary number, and the guard
`den > 0` passed. The **derivative** did not. `Dual`'s division forms

```rust
let inv = 1.0 / o.v;
let inv2 = inv * inv;   // +inf once o.v < √f64::MIN_POSITIVE ≈ 1.5e-154
```

so `inv2` overflowed to infinity and `0 · ∞` gave `NaN`. A finite energy with NaN forces is
precisely the failure an energy-only check cannot see, and it reached production because the
existing gradient comparison ran on a **molecule** — a periodic cell brings the high
coordination numbers that trigger it.

Fixed by shifting every exponent by the largest before exponentiating, so the biggest weight is
exactly `1` and the denominator can never fall below it. The shift cancels between numerator and
denominator, so this is the same quantity — arithmetic hygiene rather than an approximation, and
the subtracted constant carries no derivative. Tightening the old `den > 0` guard instead would
have returned `C6 = 0` — no dispersion at all — where the physics is that the interpolation
saturates at the highest-coordination reference, which is what this gives.

**Not a 0.2.4 regression.** The per-atom automatic-differentiation path that 0.2.4 replaced
produces the same `NaN`, and the two agree to 1e-16 on every cell now. Every D3 and MOPAC parity
test is unchanged.

`the_scattered_correction_gradient_matches_the_per_atom_one_under_pbc` covers the gap that let
it through: the same comparison as the molecular one, on a light covalent cell, a heavy metal
and an ionic pair, asserting finiteness on **both** routes before comparing them.

### Added — finite-difference tests on **dense crystals**, and what they settled

The periodic gradient, stress and Hessian have had finite-difference tests since 0.2.0, and
every fixture was a sparse one: hydrogen-fluoride chains, a molecular water crystal, cells whose
atoms barely see their own images. That is why a `NaN` needing high coordination numbers, and a
cutoff discontinuity needing a deep lattice sum, both walked past them.

`tests/crystal_derivatives.rs` runs the same identities on diamond, rocksalt NaCl and cubic
SrTiO₃ — covalent, ionic and polar — shaken off their symmetric sites so the derivatives are
not zero, and with the classical corrections on.

**The reference checks itself.** A finite difference is only valid where the energy is smooth,
and on a dense crystal it often is not (see below). So the step is halved until two successive
estimates agree; if no window can be cleared, the component is reported as having **no usable
reference** rather than counted as an error in the analytic routine. That distinction mattered
immediately: diamond's `(atom 1, z)` gradient looked 9.0e-3 eV/Bohr wrong at a fixed 2e-3 Bohr
step and agrees to every digit printed once the reference settles.

Result: the analytic k-point gradient matches finite differences of its own energy on **all
twelve** components tested, and the Hessian on every component with a valid reference, with
acoustic sum rules of 5.8e-10 and 4.1e-9 eV/Bohr².

### Investigated — two findings from the crystal sweep, resolved and reclassified

**Divide-and-conquer on diamond: the method's assumption, not a defect.** The first measurement
said DC was 20 eV/atom out on diamond and 0.045–0.053 out on NaCl and SrTiO₃. With an adequate
buffer the ionic pair agree to **0.0003 and 0.0004 eV/atom** — the earlier gap was a buffer of
8 Å being too small — while diamond stays at 20.03 eV/atom however large the buffer grows
(20.66 at 5 Å, 20.03 at 20 Å, largest region 26 → 990 atoms). An error that does not shrink
with the buffer is a broken assumption, not a truncation: divide-and-conquer rests on
nearsightedness, and every subsystem boundary in a **covalent network** severs sp³ bonds.

It is deliberately **not** guarded. The obvious criterion, `image < integral_cutoff`, is the
Γ-only one, and it refuses the NaCl and SrTiO₃ cases that are right to 0.0004 eV/atom — a guard
written and reverted on the way to this release. There is no cheap a-priori test for
nearsightedness. The bound is documented on the module instead, with the numbers.

Also settled by this: divide-and-conquer is **not** Γ sampling under another name. A Γ-only
calculation on diamond's primitive cell gives −4087 eV/atom against a converged −142.59.

**The SrTiO₃ "two SCF solutions" was a hard-cutoff discontinuity.** A finer scan shows a single
**0.517 eV** step between scale factors 1.0008 and 1.0010, with the slope identical either side
(−0.0018 per step) and the iteration count unchanged at 18. A basin change would move both.
`level_shift_ev` and `damping` alter nothing, to five decimals. It is a shell of periodic images
crossing the fixed integral-sum radius.

That makes the periodic energy **discontinuous in the lattice parameter**, which breaks cell
optimisation, equations of state, and any numerical `dE/dV` that straddles a step — the analytic
stress is the correct derivative of the smooth branch either side, and the 27× disagreement was
the finite difference being wrong, not the stress.

`report_the_lattice_cutoff_discontinuity` measures it (ignored by default: it reports a defect
rather than confirming its absence). The fix is a tapered cutoff, and
`repulsion::screening_switch` is already written and tested for exactly this — but applying it
across the periodic Hamiltonian changes every periodic number in the library and needs the whole
oracle set re-validated. That is a release of its own, not a line in this one.

**One more, found while adding the tests**: the periodic CPHF **stalls** on a shaken rocksalt
NaCl cell — a residual of 8.4e-2 after 200 iterations, not a slow approach to tolerance. It
refuses rather than returning an unconverged Hessian, which is the designed behaviour and is now
asserted rather than merely hoped for.

## 0.2.4

### Fixed — the classical corrections were added to `D(q)` without their phase

**The most consequential defect in this round.** `DfptContext::at_q` added the D3/H4/X second
derivatives to the dynamical matrix as a single real matrix, unchanged at every `q`. That
matrix is `Σ_T Φ^corr(T)` — the **`q = 0`** lattice sum — and the contribution at a wavevector
is `Σ_T e^{iq·T} Φ^corr(T)`. The two agree at the zone centre and nowhere else, so every
`pm6-d3`, `pm6-d3h4` and `pm6-d3h4x` phonon dispersion was wrong away from `q = 0`.

The comment that justified caching it said the matrix is "geometry-only, so it is the same at
every `q`". That is true of `Φ^corr(T)` and false of its Fourier transform, and the distance
between those two sentences is the whole bug.

It survived because **every DFPT test used `Variant::Pm6`**, for which the correction is
identically zero — the branch that added it was never executed at all.

Two shapes of term, two treatments:

* The **few-body** terms — H4, the H–H repulsion, the halogen term, hbsimple — are now expanded
  into their own little molecule, one slot per distinct `(atom, image)`, differentiated there
  once per geometry, and scattered back onto home atoms carrying `e^{iq·(T_n − T_m)}`. The
  expansion is what makes each image an independent variable: differentiating a home
  coordinate moves every image of that atom together, which *is* the `q = 0` derivative and is
  precisely wrong anywhere else.
* The **D3 dispersion** is not few-body — its coordination-number coupling reaches every atom —
  so it keeps its closed form and gains a phased twin. The phase does not distribute over the
  chain rule's products; it factorises, and the two non-local terms become `G(q)† K(q) G(q)`
  and `S(q)† G(q) + G(q)† S(q)` over complex intermediates built with the same four-case rule
  the electronic part uses.

The expensive part — the differentiation — still happens once per dispersion curve, not once
per `q`. What repeats is the phase.

Measured: the phase moves the dispersion Hessian alone by `2.1e-2 eV/Bohr²` at `q = ½` on a
water chain. Pinned by six identities rather than by one number:

| identity | agreement |
|---|---|
| localised terms summed with no phase ⇔ the home-cell Hessian | ≤ 1e-9 relative |
| phased dispersion at `q = 0` ⇔ the Γ dispersion Hessian | **exactly 0** |
| the whole phased correction at `q = 0` ⇔ `correction_hessian_opts` | **exactly 0**, all variants |
| `Φ^corr(q)` Hermitian, `Φ^corr(−q) = Φ^corr(q)*` | ≤ 1e-9 |
| `q = 0` and `q = ½` correction ⇔ a 2× supercell's, folded | **1.4e-17** |
| a corrected variant at `q ∈ {0, ½}` ⇔ the 2× supercell spectrum | 0.0016 cm⁻¹ |

The last is the same check the module exists to pass, run with the corrections switched on; the
supercell builds its correction over the doubled cell and so shares no phase convention with
the primitive-cell route.

### Fixed — the k-point Hessian counted the classical correction twice

Found while building the test above, and older than it. `kpoint_hessian` builds its skeleton by
central-differencing `kpoint_gradient_from_scf`, and that gradient **already** adds the D3/H4/X
contribution (`pbc::kgradient`). The analytic `correction_hessian_opts` was then added on top,
so every `pm6-d3*` periodic k-point Hessian — and every phonon computed through it — carried
double the classical correction.

Invisible for the same reason as the defect above: every test of the routine used plain PM6.

The finite-differenced copy is dropped and the analytic one kept, that being the more accurate
of the two. A corrected variant now reproduces the 2× supercell to **0.0016 cm⁻¹**, the same
agreement plain PM6 reaches, where it was out by **47.9 cm⁻¹**.

### Fixed — the ASE free energy was missing its entropy term

`KpointResult` has carried `entropy_ev` (`−T·S`) and `energy_zero_broadening_ev` (`E₀`) since
smearing was added, and **neither crossed the PyO3 boundary**. The ASE calculator then set both
`energy` and `free_energy` to `E`, so `free_energy` was short by the whole `−T·S`.

That is not a cosmetic mismatch. ASE optimizers and MD integrators read `free_energy` precisely
because the forces are its gradient, and the smeared SCF minimises the Mermin functional
`F_el = E_el − T·S_el`. Reporting `E` there hands them a potential inconsistent with its own
forces. Three documents already described the intended behaviour.

Now reported as `electronic_entropy_ev`, `electronic_free_energy_ev` and
`energy_zero_broadening_ev`, and mapped to ASE's `free_energy` and `energy`. The names carry
"electronic" because a second free energy already lives in this API: `phonons` reports
`vibrational_free_energy_ev`, the harmonic free energy of the *nuclei*. They are independent
contributions with the same two words in their names, and a test now pins that they stay
distinct.

Measured on a metallic hydrogen chain: `−T·S` = `−0.0173`, `−0.0693`, `−0.1733 eV` at
`σ = 0.05`, `0.2`, `0.5 eV` — linear in the width, as a half-filled band requires. A gapped
cell has zero electronic entropy at any width, so nothing moves for an insulator.

### Fixed — three arguments that were accepted and ignored

* **`allow_undersampled_cell` never reached `phonons_dfpt`.** `native.py` accepted it and did
  not forward it; the extension had always taken it. The ASE calculator passed it in good
  faith. A guard whose documented escape hatch does not open.
* **`calc.set(...)` did nothing.** The ASE calculator kept its settings as attributes, and
  ASE's `set` writes to `self.parameters`; `check_state` compares only the `Atoms`, so a
  settings change between two calls on the same geometry returned the first answer.
  `set(method="pm6-d3h4")` gave `−319.06844821 eV`, the stale `pm6` value, where the
  constructor gave `−318.85839247`. Settings now live in both places, `set` normalises through
  one table, and `check_state` compares the values — so assigning the attribute directly works
  too, which a recorded-change check would not have caught.
* **`PM6(dc={})` disabled divide-and-conquer.** An empty dict means "DC with its defaults"
  everywhere else — `parse_dc` reads it that way and the CLI's bare `--dc` builds exactly it —
  and a falsy test inverted the request. Unknown settings are now refused rather than absorbed,
  which is what the Rust side already does in `apply_scf_options` and `parse_dc`.

`tests/test_api_wiring.py` adds an AST guard that fails if any `native.py` wrapper accepts an
argument it never uses — the hole the first of these fell through, and the second time this
class of defect has been fixed here.

### Changed — the periodic Hessian loses an order in the basis size

Four routines in `pbc::hessian` were hand-rolled quadruple loops: `response_density`,
`project_ov`, `project_ov_complex` and `response_density_k`. Each is `O(M⁴)` where the
molecular routine it mirrors is `O(M³)`, and each runs once per application of the CPHF
operator — so the order was the periodic Hessian's, not just theirs.

They are matrix products now, using helpers already in `linalg` and with the correct molecular
implementations sitting in the same crate as a reference. Measured against literal copies of
the loops they replaced:

| `nao` | matmul | quadruple loop | speed-up |
|---:|---:|---:|---:|
| 40 | 0.099 ms | 0.475 ms | 4.8× |
| 80 | 0.039 ms | 6.03 ms | 153× |
| 160 | 0.126 ms | 94.0 ms | **747×** |

The old loop grows **15.6× per doubling** of the basis, which is `2⁴` — the order, measured
rather than asserted. The replacements are pinned against those copies at machine precision,
with the Hermiticity of the complex ones asserted rather than assumed.

### Changed — two SCF loops stopped rebuilding every pair integral

`long_range_potential` and `monopole_coupling` took a `&PeriodicCore` and read only its pair
list. Two SCF loops paid for that: each iteration fabricated a core by cloning `h_core` and
rebuilding **every image pair integral from scratch**, for functions that wanted `a`, `b` and
`r`. `pbc::scf` did it correctly by reference, which is what makes these oversights rather than
design.

Both now take `&PeriodicPairs`, so the dependency is in the type rather than in a comment, and
`DfptContext::prepare` no longer builds a second core Hamiltonian just to reach a pair list.

### Changed — the DFPT bare perturbation is sparse, and the `3N` solves run in parallel

`bare_perturbation` returned one **dense** `N_t × nao × nao` complex object per degree of
freedom and held all `3N` of them at once — `O(n_ch · 3N · N_t · nao²)`, about 480 MB at twenty
atoms and a wall not far beyond. Almost all of it was structurally zero: displacing an atom
changes the Hamiltonian only where that atom appears, which is a handful of `norb × norb`
blocks.

Stored as its nonzeros now. Contracting `D^resp` costs `ndof² · nnz` instead of
`ndof² · N_t · nao²`, and the resident set is `O(ndof · nnz)`. Measured on a chain at fixed
density:

| atoms | nnz | dense | ratio |
|---:|---:|---:|---:|
| 4 | 46 | 112 | 2.4× |
| 8 | 56 | 320 | 5.7× |

`nnz ~ N^0.28` against a dense `N^1.51`, so the saving doubles as the system doubles. The
counters are on `DfptResult` (`bare_nonzeros`, `bare_dense_elements`) and in the Python result,
for the same reason `DcResult` returns its operation counters: a claim about scaling should be
checkable from a result rather than believed.

The `3N` response solves now run in **parallel** — they do not couple, each contributing one
column of `D^resp` against the same read-only ground state. Columns are collected in `jp` order
and merged in that order, so the arithmetic is the serial arithmetic and repeated runs are
bit-identical; `repeated_runs_are_bit_identical` pins that, because the sparse builder
accumulates into a `HashMap` whose iteration order is seeded per run — which is exactly how a
phonon spectrum comes to differ between identical calls in one process.

Also: `Δh_bare(k)` was rebuilt on every CPSCF iteration although only the kernel changes; it is
hoisted. And `pbc::kscf` resolved a translation slot by **linear scan over the translation
list, per matrix element**, from inside the innermost orbital loops of the resonance and
exchange builds — an `N_t` factor on work that is already `O(N_pairs · norb⁴)`. It is resolved
once per pair. `pbc::dfpt` documents fixing the same mistake; this was the other half.

### Added — `#![forbid(unsafe_code)]`

The crate has never contained `unsafe`, and an audit confirms it: zero `unsafe` blocks or
functions, zero `static mut`, `transmute`, `from_raw`/`into_raw`, `mem::forget` or `Box::leak`,
and no `todo!`/`unimplemented!`. It has never needed any — the linear algebra is `faer` and
plain slices, the parallelism is rayon's safe scoping, and the FFI surface is generated by PyO3
rather than written here.

That was an audit result; it is a compile-time guarantee now. `forbid` rather than `deny`
because `forbid` cannot be lifted by an inner `#[allow]`, and unconditional rather than
feature-gated because it holds with the `python` feature on too — PyO3's `#[pymodule]` and
`#[pyfunction]` are the one place `unsafe` could arrive without anyone typing it, and they do
not bring any.

Also removed: a dead `usage()` in the CLI, superseded by the `cli_usage()` that actually
handles `--help` and every error path but left behind with an `#[allow(dead_code)]` on it. Its
text was stale as well as unreachable.

Warnings across the whole build remain at zero: `cargo build --all-targets` and
`cargo clippy --all-targets -- -D warnings` on **both** feature sets, `cargo doc`, and
`cargo fmt --check`.

### Validated — three real crystals end to end, and what it found

Diamond, rocksalt NaCl and cubic SrTiO₃ were run through the whole periodic stack — ground
state, forces, stress, band structure, phonons, Born charges and `ε∞`. Every code-level
invariant held on all three:

| invariant | diamond | NaCl | SrTiO₃ |
|---|---|---|---|
| charge sum on a neutral cell | 1.7e-14 e | 1.2e-14 e | 9.6e-15 e |
| max force at the ideal symmetric geometry | 6.1e-13 | 6.9e-14 | 2.5e-12 eV/Å |
| stress diagonal spread (cubic ⇒ 0) | 0 | 0 | 0 |
| stress shear (cubic ⇒ 0) | 3e-13 | 1e-9 | 6e-11 eV/Å³ |
| acoustic residual at Γ | 0.0000 | 0.0000 | 0.0001 cm⁻¹ |
| Born charge sum rule | 2.0e-9 e | 1.2e-14 e | 4.2e-8 e |

Diamond's zone-centre optical mode comes out **triply degenerate at 1325.3 cm⁻¹** against the
experimental Raman line at 1332 — 0.5%. NaCl's Born charges are ±0.70 e (experiment ≈ 1.1) and
its `ε∞` 2.33 (experiment 2.3). The **gaps** are badly overestimated everywhere (diamond 18 eV
against 5.5, NaCl 12.7 against 8.5) — PM6 is a molecular parameterisation with a minimal basis
and no conduction-band fitting, and that is a property of the method rather than of this code.

Three things came out of it, all now fixed: the iteration cap below, `band_gap_ev` and
`energy_per_atom_ev` not crossing into Python, and the `ε∞` guard below.

**A false alarm worth recording.** The first pass reported NaCl's acoustic modes at −139.6 cm⁻¹
with nine imaginary modes. That was an **under-sampled mesh**, not a defect: a `[3,3,3]` mesh on
the conventional 8-atom cell gives a Born–von Kármán supercell of 32 Bohr against a 30 Bohr
integral cutoff. On a properly sampled primitive cell the residual is 0.000 at every mesh from
`[6,6,6]` up. `phonons_dfpt` now reports `acoustic_residual_cm` at Γ so this is visible rather
than having to be suspected — see below.

### Added — `phonons_dfpt` reports its own acoustic sum-rule residual

Translational invariance puts the acoustic modes at exactly zero at Γ for **any** geometry, so
the residual measures the approximations rather than the physics — and it is by far the most
sensitive thing in the result to an under-sampled k-mesh.

The SCF's under-sampling guard deliberately stops at a Γ-only mesh, and its reasoning is sound:
demanding that the Born–von Kármán supercell clear the whole integral cutoff would refuse a
great deal of legitimate energy work to catch what is a convergence question. But that is the
right call for an **energy** and the wrong one for a **spectrum**, where the same mesh turns
nine modes imaginary. So the spectrum reports its own residual instead of the SCF refusing on
its behalf.

### Fixed — `ε∞` could come back below vacuum

`dielectric_tensor` returned `ε∞ = 0.5875` for cubic SrTiO₃ — a **negative** polarizability,
`α ≈ −13 Bohr³`, on a perfectly converged gapped SCF. No material does that.

It is the position-operator approximation breaking down rather than a solver defect. A uniform
field has no periodic representation, so `F·R_A` is evaluated in the home cell and repeated,
which describes only a cell whose contents behave as one polarizable unit. A perovskite is a
covalent Ti–O–Ti network spanning every boundary and is not such a cell; water in a box,
diamond and NaCl all come out above vacuum.

Returning it silently was the defect. `dielectric_tensor` now refuses, naming the cause, the
axis, the offending `α`, and `polarizability_origin_sensitivity` as the way to measure how far
the approximation is off — with `polarizability` still available for the raw response.

### Fixed — the DFPT iteration cap refused ordinary crystals

`DfptOptions::max_iterations` defaulted to 80. The conventional 8-atom cell of **diamond**
needs 95: at 80 it refused with a residual of `5.913e-10` against a `1.0e-10` target — a solve
that had all but arrived. Cubic SrTiO₃ refused the same way at `3.122e-9`. Neither is an exotic
system, and both are the first thing anyone tries. Given the iterations, diamond's zone-centre
optical mode comes out at **1318.9 cm⁻¹** against the experimental Raman line at 1332 — 1% —
so the physics was right and only the cap was wrong. The default is 250.

Raising a cap is only safe because hitting it is an **error** rather than a quietly returned
iterate: too high costs time on a genuinely divergent case, too low costs a correct answer on a
routine one.

The message was also misleading in exactly this situation. It said "try a tighter SCF or the
numerical Hessian" — neither of which is the remedy when a solve ran out of iterations one
decade from its target, and `phonons_dfpt` has no numerical fallback to offer. `CphfNotConverged`
now carries the **tolerance** alongside the residual, and the advice branches on the distance
between them: within two decades it names `max_iterations`, further out it says the solve
stalled and points at the SCF.

### Fixed — `ScfNotConverged` never said how far off it was

`Pm6Error::ScfNotConverged` carries an `error` field whose entire purpose is to answer "by how
much". It was constructed with a **hardcoded `f64::NAN` at all five places it is raised** —
molecular, periodic Γ, k-point, and both divide-and-conquer paths — so the answer was always
the same non-answer, whatever had gone wrong.

The defect was known and worked around rather than fixed: two comments in the Python layer said
in as many words that the SCF "fails with `error=NaN` — true, and useless", and added a separate
geometry pre-check to compensate.

Every loop already computed the quantity it tested; none of them kept it. They do now, as a
**ratio to the tolerance** rather than a raw residual — the molecular loops test two things in
different units (an energy change against `e_tol`, a density change against `p_tol`) and no
single raw number covers both. Below 1 on every criterion is convergence; the reported value is
how many times over the worst one still sits. The message reads
`(worst criterion 4.152e10x its tolerance)` instead of `(error=NaN)`.

`a_refused_scf_reports_how_far_it_got` caps the iteration count at 1 and asserts the result is
finite and greater than 1, on both RHF and UHF.

A crate-wide audit for the same defect class — a diagnostic field that is a literal constant at
every construction site — found no others.

### Fixed — `band_gap_ev` and `energy_per_atom_ev` never crossed into Python

Both are computed by the periodic engines and neither reached `Computed`, so the result dict
from `calculate` had `homo_ev`, `lumo_ev` and `fermi_ev` but no gap — the first number a
solid-state caller reaches for. `band_gap_ev` is now carried from the engine rather than
subtracted from the band edges here, because the engine knows whether a gap exists at all: a
smeared metal has none, and `None` says that where a subtraction would invent a small positive
number. Divide-and-conquer reports `None` for the same reason — a common chemical potential is
not a pair of band edges.

### Documented — divide-and-conquer reports no electronic entropy, and now says so

`dc/periodic.rs` reported `entropy_ev: 0.0` unconditionally, with a comment explaining that its
Fermi smoothing is a numerical device rather than a temperature. True of the *internal* width —
but an **explicit** smearing request from the caller also governs the occupations there, and
that one is a temperature. So on that path `free_energy` silently equals `energy`, which is the
same defect 0.2.4 fixed for the k-point path.

It is not fixed, because the divide-and-conquer entropy is not the same sum: `S = Σ_k w_k Σ_i
s(f_i)` works on a k-mesh because the mesh partitions the states exactly once, and
divide-and-conquer's subsystems **overlap**, so buffer-atom states appear in several of them.
The density handles that with per-atom partition weights; a subsystem eigenvalue is delocalised
across its subsystem and has no atom whose weight it could inherit. Choosing one would be
inventing a definition, and a plausible wrong entropy is worse than an absent one. The
limitation is now stated in the code and in `docs/pbc.md`, with the k-point path named as the
route to a Mermin free energy.

### Changed — the correction gradient drops an order

`add_correction_gradient` seeded one atom at a time and differentiated the **entire** classical
correction energy, once per atom: `N` evaluations of an `O(N_terms)` expression. With a
dispersion list reaching ~94.9 Bohr, `N_terms` is `O(N²)` on a compact system, so the corrected
gradient was **`O(N³)`** — and it runs on every optimisation step and every MD step.

It is now assembled the way the correction *Hessian* has been since 0.2.3, in two halves:

- **The few-body terms** — H4, H–H repulsion, halogen, the D3 hydrogen-bond term — are
  differentiated over their **own participants** by `term_hessian::scattered_correction_gradient`.
  `Dual` carries three derivative slots, exactly one atom's worth, so a four-atom term costs
  four evaluations *of that term* rather than contributing to `N` evaluations of everything.
- **The dispersion** is not few-body: every coordination number couples to every neighbour, so
  no per-term decomposition reaches it. It gets a closed-form chain rule,
  `d3_hessian::dispersion_gradient`, sharing `d3_hessian_pieces`, the sign convention and the
  per-atom `λ_m = −Σ_{P∋m} g_P ∂C6_P/∂CN_m` folding with `dispersion_hessian`. Sharing them is
  the point — a separately derived first derivative would be a second place for the sign of the
  coordination term to be wrong, and that term is invisible in any internal identity.

Both halves are linear in the list lengths, so the whole thing is `O(N_terms)`: one order below
what it replaced.

The old per-atom loop is **kept**, as `add_correction_gradient_per_atom` under `cfg(test)`, and
`the_scattered_correction_gradient_matches_the_per_atom_one` checks the new assembly against it
on all three corrected variants, on a cluster carrying hydrogen bonds, a halogen and a close
H–H contact so every branch is exercised. Agreement is **2.3e-16 relative** — machine precision.
A rewrite compared only against itself proves nothing, which is why the slow path survives.

### Fixed — `keep_response` returned one spin channel and called it the density

`DfptOptions::keep_response` retained `delta_real.into_iter().next()` — the **first** channel.
A closed-shell solve has one channel and it carries the total density, so that was right; an
unrestricted one has two, each a single spin, and the caller was handed `Δp^α` labelled as the
density response. Roughly half the answer, for `Z*` and for anything else taking a dipole from
the response.

Nothing internal would have caught it. The Born-charge sum rule still closes on `Δp^α` alone,
because α is itself translationally invariant; only the magnitude is wrong. The channels are
summed on the way out now, and
`open_shell_born_charges_reproduce_the_unrestricted_polar_tensor` pins it against
`response::dipole_derivatives` on a hydroxyl radical — two spin treatments, two perturbations
(displacement against field), one answer, agreeing to 4.6e-5 e at 60 Bohr with the residual
falling as the box grows.

DFPT itself has been unrestricted since 0.2.1 and is validated against an open-shell supercell
(`tests/dfpt_open_shell.rs`); this was a defect in the 0.2.4 retention path, not in the response.

### Changed — the Fock build and the Ewald sums are parallel, and still bit-identical

**`fock.rs`'s two-centre loop** — the molecular SCF's hot loop, deliberately left serial earlier
in this release — is parallel now. The obstacle was that a pair `(a, b)` adds into atom `a`'s
diagonal block and atom `b`'s, and every other pair touching either atom adds into the same
blocks; the usual answers are per-thread `O(nao²)` accumulators (gigabytes at 1500 atoms) or a
row-atom decomposition that visits every pair twice. Neither is needed: the per-pair
*contributions* are independent, so they are computed in parallel into fixed `9 × 9` blocks,
collected **in pair order**, and scattered serially. The scatter performs exactly the additions
the serial loop performed, in exactly its order, so the Fock matrix is bit-identical — which
matters because the SCF energy is compared against MOPAC to 1e-8 kcal/mol. Chunked at 2048
pairs so the scratch stays a few megabytes whatever the system size.

**`pbc/ewald.rs`** is parallel in both sums. The real-space sum splits over atoms with the image
and partner loops kept inside in their original order; the reciprocal sum runs in two passes,
the structure factors `S(G)` over `G` and then the site potentials and forces over atoms. The
second pass seeds its accumulators from the real-space totals rather than from zero — not
decoration, since `(real + g₁) + g₂ + …` is not `real + (g₁ + g₂ + …)` in floating point.
`the_parallel_real_space_sum_matches_the_serial_one` compares against a verbatim copy of all
four serial loops and finds `|Δφ| = 0`, `|Δ∇| = 0`, `|ΔE| = 0`.

**`pbc/hessian.rs`** projects the `3N` skeleton Fock derivatives in parallel, consuming them so
each `N_t · nao²` set is dropped as soon as it is projected instead of being held alongside the
whole of `gov`.

**`pbc/dfpt.rs`** no longer keeps a `2 · n_k · nao²` scratch buffer that only `PM6_DFPT_TRACE`
ever read: it was written by cloning `ΔP(k)` for every `k`, every channel and every iteration,
of which exactly one entry was ever looked at. The clone is now conditional on the flag.

### Changed — the pair integral stops storing what it can derive

`PairTwoElecG` is the crate's hottest and most numerous object: one per atom pair, retained
for the gradient and Hessian to reuse. It carried

```rust
pub e1b: [[S; 9]; 9],
pub e2a: [[S; 9]; 9],
pub w:   Vec<Vec<S>>,
```

`e1b` and `e2a` were a fixed `9 × 9` regardless of how many orbitals the two atoms have, so an
H–H pair stored 162 zeros — and in the `Dual2` Hessian path, 162 of a type many times the size
of an `f64`. They were also **redundant**: every branch of `pair_two_electron_g` fills them
with `w[pack(a,b)][0] · (−Z_j)` and `w[0][pack(c,d)] · (−Z_i)`. They are now computed on read
by that same expression, through `e1b(a, b)` / `e2a(c, d)` accessors.

The MNDO-d path is the exception, and getting that right is the whole subtlety: there `e1b`
comes from the d-multipole kernel and is genuinely independent of `w`, with only the s/p
sub-block seeded from the s/p path. Deriving it there would have returned wrong integrals for
every d element — quietly, since it would still be a plausible number. So the field survives as
an `Option`, set only on that path and right-sized to `n_i × n_i`.

`w` is one flat `Vec` with a stride instead of `Vec<Vec<S>>`, which removes eleven heap
allocations per s/p pair and a pointer chase from `two_e` — the innermost expression of the
Fock build.

| pair | stored scalars, before → after |
|---|---|
| H–H | 163 → 1 |
| heavy–H | 172 → 10 |
| heavy–heavy (s/p) | 262 → 100 |
| d-element | unchanged in `w`; attractions right-sized from `9 × 9` |

**No number in the library moves.** The arithmetic is the same multiply, done at read time
instead of build time, and the full suite — including the MOPAC oracle table and the 0.1.2
molecular fixtures — passes unchanged. This reduces the pair list's *constant*; it is still
`O(N²)`, and saying otherwise would be a claim the code does not support. What it does buy is
the accessor boundary: a screened far-pair representation would now be invisible to all 34 call
sites, which is the groundwork for the truncation described in
[`docs/performance.md`](docs/performance.md).

### Added — the periodic response-property family

`pm6-rs` could compute periodic phonons but not the things that live beside them. Four new
public routines, plus `response_properties` in Python and `pm6_rs.response_properties` in the
package namespace:

- **`pbc::born_charges`** — `Z*_{a,αβ} = ∂µ_α/∂u_{aβ}`, one `3 × 3` per atom.
- **`pbc::polarizability`** — the clamped-ion `α_{αβ} = ∂µ_α/∂F_β`, in Bohr³, any
  dimensionality.
- **`pbc::dielectric_tensor`** — `ε∞ = 1 + 4πα/Ω`. 3-D only; a slab or a chain is refused
  with a message naming `polarizability`, because the depolarizing field of a lower-dimensional
  array depends on direction and no single tensor describes it.
- **`ForceConstants::frequencies_at_gamma_along`** — the LO–TO splitting on the supercell
  route, from `Z*` and `ε∞` rather than from unscreened point charges.

**None of them is a second solver.** `Z*` is DFPT at `q = 0` with `keep_response`, fed through
`dipole::dipole_au` on the response density — so the s–p *and* p–d hybridization channels come
along for free, and `Z*` is consistent with this crate's own dipole by construction rather than
by a second implementation that could drift. `α` reuses the phonon CPHF unchanged: the field
operator is on-site, so it lives entirely in the `T = 0` block and carries no Bloch phase.
`kpoint_hessian`'s reference setup was factored into `prepare_kresponse` so the Hessian and the
field response share one converged state — two copies would be two chances to sample a
different reference, and a response taken at a state that is not the SCF state is wrong in a
way that still converges.

**Validated against routes that share no code past the SCF**, and by *rate* rather than by a
tolerance chosen after the fact:

| identity | result |
|---|---|
| `Z*` vs the molecular atomic polar tensor (a **field** derivative), vs box size | `1/L^3.01` |
| `α` vs a molecular **finite-field** `∂µ/∂F`, vs box size | `1/L^3.00`, `1/L^3.01` |
| `Σ_a Z*_a` on a neutral cell | 2.3e-13 e |
| `α_αβ − α_βα` before symmetrisation (two separate CPHF solves) | 3.5e-14 Bohr³ |
| `α` under a rigid translation | 9.3e-15 Bohr³ |
| LO–TO splitting vs the closed form | 1e-6 cm⁻¹ |

The `1/L³` rate is the point of those first two rows. A molecule repeated on a lattice is not
an isolated one — each cell sits in the field of every image — so the two routes cannot agree
to machine precision at any finite box, and a fixed tolerance at one box size could not tell a
converging image effect from a genuine disagreement. A dipole array falls off as `1/L³`; a
fitted exponent of 3.0 says the residual is the images.

**The position-operator approximation is stated and measured, not hidden.** A uniform field is
not a periodic perturbation, so the field operator evaluates `F·R_A` in the home cell and
repeats it. A *rigid translation* is then exactly invariant — it adds a multiple of the
identity, whose occupied–virtual projection vanishes because the bands are orthonormal, which
is why `the_polarizability_is_exactly_invariant_under_a_rigid_translation` holds to 9e-15 and
not merely to a tolerance. What is genuinely ambiguous is the **branch**: which image of each
atom is called the home cell. `polarizability_origin_sensitivity` probes exactly that, by
re-wrapping with the origin at the middle of each periodic axis — a translation probe would
have returned zero on every system ever given to it and measured nothing.

**LO–TO is not applied on top of DFPT, and that is a test rather than a comment.** DFPT's
`D(q)` already carries the long-range term through the Ewald kernel at finite `q`, so stacking
the non-analytic correction on it would count the same physics twice. The separation is
structural — the method lives on `ForceConstants`, and `DfptResult` has no equivalent — and
`the_dfpt_route_already_carries_the_long_range_term` measures the DFPT spectrum with
`LongRange::Off` against `Auto` and finds **265 cm⁻¹**, so if the term ever went missing from
that path the guard would notice.

`ε(q)` at general `q` is deliberately **not** shipped. Its `q → 0` limit is `ε∞`, which is
here; beyond that limit the `q`-dependence of the screening in a minimal-basis NDDO model with
a truncated position operator would be decoration, and there is nothing to validate it against.

### Changed — four more hot loops are parallel, and still bit-identical

`gradient::electronic_gradient_fixed_density` and its unrestricted twin,
`repulsion::core_core_energy` and `core_core_gradient`, and
`pbc::gradient::electronic_gradient_and_virial` were serial loops over `O(N²)` atom pairs, each
pair carrying `O(norb⁴)` of dual-number arithmetic. The *finite-difference reference* path in
`gradient` has been parallel since 0.2.0; the closed-form one that actually runs was not.

Each now collects its per-pair contributions **in pair order** and accumulates them serially,
rather than using a rayon `reduce`. That is the whole design: a parallel reduction associates
according to how the work happened to be scheduled, so the sum would move in its last bits from
run to run — and the core–core energy is compared against MOPAC to 1e-8 kcal/mol. Collecting in
order keeps the arithmetic the serial arithmetic, so these are bit-identical to before.

`fock.rs`'s two-centre loop is **not** among them, deliberately. Its pairs write into
overlapping atom blocks, so it needs either per-thread `O(nao²)` accumulators — gigabytes at
1500 atoms — or a row-atom decomposition that visits every pair twice. It is worth doing and it
is not the cheap win the other four were.

### Added — the DFPT surface: `LongRange`, eigenvectors, and validation

* **`LongRange::{Auto, Require, Off}`.** `Off` is not a shortcut but an instrument: the
  difference between `Auto` and `Off` *is* the long-range contribution, so its size becomes
  something to measure rather than argue about. On a polar HF crystal at `q = ¼` it moves the
  spectrum by **269 cm⁻¹**.
* **Phonon eigenvectors.** `hermitian_eigen` computed them and every frequency routine threw
  them away, so a caller could not ask what actually moves in a mode. `DfptResult::modes`
  returns them, complex — `D(q)` is Hermitian away from Γ, and the real part alone is a
  standing wave where the physics is a travelling one.
* **`keep_response`**, and `k_points`, `eigenvalues`, `occupations` on the result.
* **Entry points** `frequencies_dfpt`, `modes_dfpt`, `force_constants_at_q`,
  `dynamical_matrix_dfpt_default`, and a re-export block in `pbc::mod` — `pub mod dfpt` alone
  left every caller writing `pm6_rs::pbc::dfpt::…` while every neighbouring module was
  re-exported.
* **A `q` on a non-periodic axis is refused.** An *integer* component there used to pass the
  commensurability guard — `q·n` is trivially integral when `n = 1` — and then vanish from the
  phase, so the request was silently answered as if it were Γ.

The k-set is deliberately **not** an option here. The coupled-perturbed equations assume the
zeroth-order state satisfies the SCF condition, so a response sampled on a finer mesh than the
density it is built on would be the response of a different functional. The mesh lives in
`KpointOptions`, which is what the SCF runs on and what the response reads back, so there is one
mesh and nothing to keep in step; a second place to name it would create exactly that hazard.

### Added — Born effective charges

`pbc::response::born_charges` returns `Z*_{a,αβ} = ∂µ_α/∂u_{aβ}`, one `3 × 3` per atom. New
module, the periodic twin of `crate::response`, which carries the molecular atomic polar tensor
and infrared intensities.

Two things it deliberately does **not** do. It does not add a solver: a Born charge is a
displacement derivative, which is what the phonon response already computes, so this runs DFPT
at `q = 0` with `keep_response` and reads the origin block. And it does not re-derive the
dipole: `∂µ` is `dipole::dipole_au` evaluated on the *response* density, since the dipole is
linear in the density apart from the charges it is handed. Feeding it `(Δp, ΔQ)` gives
`Σ_b R_b ΔQ_b` and every hybridization moment — including the **p–d** channel, worth 1.39 D on
H₂S alone, and exactly the term a hand-written `Z*` would forget. `Z*` is therefore consistent
with this crate's own dipole by construction rather than by a second expression that could
drift from it.

Validated against a route that shares no code past the SCF: `response::dipole_derivatives`
reaches the same tensor by differentiating with respect to an **electric field** instead of a
displacement. For water they agree — but not to machine precision at any finite box, and they
should not, because a molecule repeated on a lattice carries the dipole field of its images and
an isolated one does not. So what is asserted is the **rate**:

| box | `max |Z* − APT|` |
|---|---|
| 40 Bohr | 2.316e-4 e |
| 60 Bohr | 6.828e-5 e |
| 80 Bohr | 2.875e-5 e |

`1/L^3.01` across both steps — a periodic array of dipoles interacts as `1/L³`, so the leftover
is the images and not a disagreement about the response. A fixed tolerance at one box size
could not tell those apart.

The sum rule `Σ_a Z*_a = δ_αβ Q_total` closes to **2.3e-13 e**, and is reported by
`born_charge_sum_rule` rather than imposed: the residual measures how well the
coupled-perturbed equations were solved, and subtracting it away would destroy the only cheap
check on the output. `Z*` differs from the Mulliken charge by up to 0.142 e on water, which is
the charge transfer the quantity exists to capture — a rigid-ion model would return `δ_αβ Q_a`
and there would be nothing to compute.

### Added — the acoustic sum rule at the zone centre is pinned

The Ewald kernel diverges at Γ in every dimensionality, so whether that divergence survives
into `D(q)` is a real question. It does not — the row sum is a *difference* of kernels, and
`Σ_b Q_b = 0` supplies one power of `q` — but "it does not" is worth a test rather than a
paragraph. Swept over six decades, the sum rule closes as **q^1.000** in 3-D, on a slab and on
a wire; `ASR · q²` falls by `10⁴` per step where a genuine `1/q²` would hold it constant.

Swept rather than bounded at one `q` on purpose: a `1/q²` term with a small coefficient is
invisible at `q = 0.1` and dominant at `q = 10⁻⁵`, and only an exponent tells them apart.

### Fixed — `calculate` ran no physical-validity checks at all

`single_point` has run the `sanity` layer since 0.2.1. `calculate` — the entry point the ASE
calculator uses, and so the one most results come through — ran none, and took no `strict`.
That inverts the design note the layer was written under: a guardrail is only worth having on
the path people take.

Every engine now produces its report on `Computed`, so the binding layer has nothing to
decide: `check_molecular` for the dense molecular paths, `check_periodic` for the periodic
ones (it existed and was referenced only by its own unit test), and the geometry checks for
divide-and-conquer, whose density matrix the rest of the checks are statements about and which
it never forms.

### Added — `scf` and `strict` on the ASE calculator

`h4_smoothing="c2"` is the setting `Pm6Options` documents as what you need for "optimization,
MD, Hessians or phonons" with `pm6-d3h4`, and the calculator that exists to do MD had no way to
ask for it — the whole `scf` dict was unreachable from ASE. Both are settings now, so
`check_state` invalidates on them like any other.

### Fixed — the release archive dropped a third-party licence

`make_release_zip.py` excludes the vendored MOPAC oracle by matching the path component
`mopac`, and that rule matches **any** component — so it also dropped
`third_party/mopac/LICENSE`, a file `THIRD_PARTY_NOTICES.md` points at and the Apache-2.0 terms
require shipping. A rule aimed at a build artefact reached a licence.

`third_party/` is now exempt outright, and the archive fails if any notice is missing, the way
it already did for the parameter tables. Anchoring the `mopac` rule to the top level instead
does *not* work — the oracle lives at `tools/oracle/mopac/`, and trying that shipped 3.5 MB of
`.exe`.

### Changed — the k-point CPHF is a conjugate gradient

`solve_cphf_k` was a damped Pulay fixed point while its Γ twin `solve_cphf` has always solved
the same operator by preconditioned conjugate gradient with the orbital-gap preconditioner. It
is CG now, on the same operator with the same preconditioner.

Pulay on the residual is *also* a Krylov method, which is why it was a large improvement over
plain damping when it was added. What CG adds is a short recurrence — no history to store, no
Gram matrix to go singular near convergence — and an optimality property per step. The damped
iteration is kept behind it for a reference that is not positive definite, which is a statement
about the reference rather than about the solver.

## 0.2.3

The correction Hessian stops being the slowest path in the library, by differentiating each
classical term over its own atoms instead of the whole energy over every atom pair.

### Changed — the correction Hessian is `O(N_terms)`

It used to loop over `O(N²)` atom pairs, differentiating the **entire** correction energy five
times for each, so the total was `O(N²)` blocks × `O(N²)` terms. But every classical term is
few-body: the H–H repulsion and the halogen term are pair terms, hbsimple is a three-atom term,
and an H4 hydrogen bond depends on its donor, acceptor and bridging hydrogen plus their
covalently bonded neighbours.

Each term is now enumerated once, differentiated over **its own atoms**, and scattered as `3 × 3`
blocks — the same shape `skeleton_hessian` uses. On the 102-atom benchmark, which is a 34-water
cluster and so the worst case for these terms:

| | 0.2.2 | 0.2.3 |
|---|---:|---:|
| PM6 Hessian | 2.6 s | 2.6 s |
| PM6-D3H4 Hessian | 30.2 s | **2.6 s** |
| ratio | 11.7× | **1.0×** |

The correction is no longer distinguishable from the plain Hessian it sits on.

Automatic differentiation rather than a hand-derived closed form, and deliberately: the D3
dispersion is closed form because a coefficient times a damped power law is tractable to derive
and check, whereas an H4 term is a product of seven factors, three of them sums of
covalent-valence contributions behind piecewise branches. Per-term differentiation costs the
same `O(N_terms)` and is exact by construction.

**The distance screen is gone.** The old loop skipped atom pairs beyond 40 Bohr, worth about
`6e-10 eV/Bohr²`; with every term scattered there is nothing to screen, so the correction
Hessian is now exact everywhere. That was the last approximation in it.

### Fixed — the covalent-valence sums walked the wrong neighbourhood

`cvalence_contribution_g` is **identically zero** beyond `1.6 × (covalent radii sum)` — about
1.55 Å for O–H. But `cvalence_total_g` and the three H4 scaling factors iterated the **20 Bohr**
short-range list, so on a water cluster they walked ~100 neighbours where 2 can contribute, on
every evaluation.

The term enumerator now resolves the covalent neighbourhood once and the evaluators read that.
Exact for the value *and* every derivative, since what is dropped is identically zero. Measured
back-to-back on the benchmark, one H4 energy evaluation went from **11.77 ms to 3.55 ms**, with
the untouched terms unmoved either side (dispersion 7.25 → 6.89, hbsimple 14.0 → 12.3 — run-to-run
noise) confirming the comparison was measuring what it claimed.

### Corrected — the 0.2.2 timing table was partly measuring dead-code elimination

The per-term measurement published in 0.2.2 discarded each result with `let _ = …`, which lets
the optimizer delete the work. Re-measured with `std::hint::black_box`:

| term | 0.2.2 published | actually |
|---|---:|---:|
| D3 dispersion | 2.6 ms | 7.3 ms |
| hbsimple | 11.4 ms | 14.0 ms |
| H4 | 9.5 ms | 11.8 ms |

The conclusion those numbers were used for — that the hydrogen-bond terms dominate and
dispersion is a minority share — survives, and the work it directed was the right work. The
figures themselves were wrong and are corrected here and in `docs/performance.md`.

### Fixed — latent issues found while reading

* **A dead branch in the dispersion Hessian.** `d3_hessian.rs` selected the owners of a
  coordination entry with `if k != i || cw.self_image`, but `self_image` is *defined* as
  `i == j`, so the condition is a tautology and the `else` never ran. Both partners always take
  the contribution, which is what `coordination_numbers_g` does. Simplified, and the
  `self_image` field dropped.
* **hbsimple's term set depends on the stored pair order.** Bridging hydrogens are enumerated
  from the neighbours of `pair.i` only, so which hydrogens are found depends on which way round
  the neighbour list happened to store the pair. `eabh_g` is symmetric under swapping the two
  heavy atoms, and a hydrogen near one end but not the other sits far from the pair's midpoint
  where the `dampm` sigmoid drives the term to zero — so it does not reach the answer. That was
  an argument; it is now a test that reverses the atom order and compares.
* The `N × 3N` intermediate in the dispersion Hessian is documented as `O(N²)` — smaller than
  the `3N × 3N` Hessian it feeds, so never the binding constraint.

### Added — the branch coverage the old tests did not have

An H4 term is a product of seven factors, and three of them return `1.0` immediately unless the
geometry is right: the water scaling needs two oxygens, the charged-donor scaling a nitrogen of
valence > 3, and the carboxylate scaling an acceptor oxygen bonded to a carbon that carries a
second oxygen. A suite that ran only on water would pass with the carboxylate chain entirely
unimplemented.

`tests/correction_term_hessian.rs` gives each branch its own geometry — water trimer, acetate,
ammonium, a chloromethane/ammonia halogen bond, and a chain spanning past the old 40 Bohr
screen — and holds every element to `1e-12 eV/Bohr²` against automatic differentiation of the
same energy, plus translational invariance and symmetry. Worst observed: `4.4e-14`.

Two claims the integration gate cannot see directly are pinned as unit tests: that an H4 term's
declared atom set really is everything it depends on (every atom outside it is displaced and the
term must not move — this is the assumption the whole scattering rests on), and the hbsimple
order-invariance above.

## 0.2.2

The D3 coordination-number chain rule in closed form, and a measurement that moves the
blame for the correction Hessian's cost off it.

### Added — the D3 dispersion Hessian in closed form

The coordination-number chain rule is now expanded analytically rather than left to
automatic differentiation. The dispersion energy is

```text
E = −Σ_P C6_P(CN_i, CN_j) · g_P(r_P)
```

and the difficulty is that `C6` reaches the geometry through both coordination numbers,
each itself a sum over that atom's neighbours — so displacing an atom changes a pair it
does not belong to. Writing that out gives four terms: the direct radial one, two
non-local chain-rule couplings, and the coordination Hessian. Every piece is derived —
the logistic coordination weight through `r_cov/r`, the zero-damping functions, and the
Gaussian-weighted `C6` ratio with the quotient rule at both orders.

The two non-local terms are assembled as **matrix triple products**, `−Gᵀ K G` and
`−(Sᵀ G + Gᵀ S)` with `G[m, aα] = ∂CN_m/∂R_aα`. Written as the nested loops they appear
to be, they cost `O(n_disp · n_cn²)` per atom, which on a compact molecule is `~10⁸`
scattered block updates and no faster than the AD it replaces.

Gated against automatic differentiation of the *same* energy — not a finite difference,
which would confound the derivation with truncation. It agrees to **1.8e-16 eV/Bohr²**,
with the acoustic sum rule at `4e-19` and symmetry at `2e-19`.

**It also removes an approximation.** The old path screened dispersion blocks at 40 Bohr
and left the rest at zero, a documented error of about `6e-10 eV/Bohr²`. The closed form
is assembled over the whole system, so those blocks are now exact — measured at
`3e-24` against the unfiltered reference. The screen that remains covers only H4, the
H–H repulsion and the halogen term, all of which read the 20 Bohr short-range list, so
two atoms sharing one are at most 40 Bohr apart: the screen now covers its entire
coupling range **exactly**, rather than by an argument about decay.

### Changed — where the correction Hessian's time actually goes

`docs/performance.md` and this project's own notes attributed the cost to the D3 term.
Measured per automatic-differentiation evaluation on the 102-atom benchmark, that is
wrong:

| term | ms per AD evaluation | in f64 |
|---|---:|---:|
| hbsimple (PM6-D3) | 11.4 | 0.41 |
| H4 (PM6-D3H4) | 9.5 | 2.0 |
| **D3 dispersion** | **2.6** | — |
| H–H repulsion | 0.42 | — |
| halogen | 0.04 | — |

So the dispersion was **about a fifth** of the work, and removing it is worth that much
and no more. The rest is the hydrogen-bond term, and the `Dual2`-to-`f64` ratio of 29×
for hbsimple says it is arithmetic rather than allocation.

The shape of the remaining cost is now clear and is recorded rather than guessed at: the
loop evaluates the **whole** correction energy five times for each of its `O(N²)` atom
pairs, so it is `O(N²)` blocks times `O(N²)` terms. Changing that order needs the same
treatment applied to the hydrogen-bond term — or, more cheaply, differentiating each
few-body term over its own atoms and scattering, which is `O(N_terms)` instead of
`O(N_blocks · N_terms)`. Neither is in this release, and `docs/performance.md` says so
with the numbers above rather than repeating the claim this measurement disproved.

### Changed — documentation

`docs/scope.md` no longer names other semiempirical methods when saying what is out of
scope; it states the scope positively instead.

### Compared against `pm6-rs_proto-0.2.1`

Every file differing between that archive and this tree was compared. It contains
**nothing this tree lacks**: no file exists only there, and every line present there and
absent here is code deliberately replaced — the closed-shell `−0.5` exchange factor that
made open-shell periodic gradients wrong, the CPHF loop that ran a fixed 60 iterations
and returned regardless, `.expect()` on user-reachable paths, the `O(N²)`
`vec![false; nao*nao]` bitmap in divide-and-conquer, and the "arbitrary `q`" /
"closed shell only" documentation claims since corrected. Nothing was adopted.

## 0.2.1

Perturbation theory on the k-mesh, a native complex eigensolver, an external
electric field with the response properties that follow from it, and a round of
scaling-order reductions found by reading rather than profiling.

### Added — a uniform external electric field

`Pm6Options::electric_field` (V/Å, `None` by default) enters the SCF, so the energy,
the analytic gradient and the analytic Hessian all carry it. RHF and UHF, dense and
divide-and-conquer. A periodic cell is **refused**, not ignored: a uniform potential
`−F·r` is not lattice-periodic, so it has no meaning there.

The dipole operator and the field perturbation now live in one module,
`src/dipole.rs`, because they are one thing seen twice — the field's one-electron
operator is the transpose of the dipole expression. Getting that identity right is
what makes `dE/dF = −µ` hold to round-off rather than to a finite-difference step,
and it is checked directly (`Tr[P·∂h/∂F] = −µ_elec` to `1e-12`) as well as through a
finite field (`1e-6`).

Two details that are easy to get wrong and are therefore pinned by tests:

* **Electrons and nuclei couple with opposite signs**, and the s–p hybridization
  matrix element is `+dd·F_α` on *each* of the symmetric pair, not `−2·dd·F_α` on one
  — the factor of two in the dipole comes from the trace, not from the operator.
* The field reaches the Hessian **only** through the CPHF right-hand side. Its
  fixed-density second derivative is identically zero, so an implementation that put
  the field in `h_core` and forgot `∂h/∂R` produces a symmetric, plausible, and
  entirely wrong Hessian. Deleting that term moves the answer by 0.116 eV/Bohr²,
  230× the test tolerance.

**MOPAC's `FIELD=` keyword is the negative of the physical field.** Measured on water,
`dE/dF_mopac = +µ` to six significant figures. Passing the same triple to both codes
reverses the linear term while the quadratic (polarizability) term still agrees, so a
one-sided comparison would not notice; the oracle test scans both signs.

### Added — response properties

* **Atomic polar tensor** `∂µ/∂R`, the dense uncontracted `3N × 3` tensor, by the
  interchange theorem: **three** coupled-perturbed solves in the field rather than
  `3N` over the nuclei, so the cost does not grow the way a Hessian does. Validated
  three independent ways — against a finite difference of the dipole, against
  `∂(analytic gradient)/∂F` (agreeing to `4.4e-8 e`, with the error scaling as `h²`
  across a decade of step), and against the charge sum rule `Σ_A APT_A = q·1`.
* **Infrared spectrum**, in both requested forms: intensities in km/mol on the normal
  modes, and the raw tensor above. The km/mol constant is derived from SI rather than
  pasted in, and asserted against both published forms (`974.88` per `e²/amu` and
  `42.2561` per `D²Å⁻²amu⁻¹`, the same number under different units).
* **First-order orbital response** `U^b` — the coupled-perturbed amplitudes the
  Hessian contracts and discards. Opt-in and lazy, and refused up front when the
  `O(3N·n_occ·n_vir)` set would exceed the Hessian memory budget, since the Hessian
  streams them in chunks precisely to avoid holding them all.
* **Normal-mode vectors** on `VibrationalModes`, Cartesian `L = M^{−1/2}v` normalized
  so `Σ_i m_i|L_i|² = 1` — the convention in which `∂µ/∂Q = APTᵀ·L` needs no further
  mass factor. Eigenvalues and eigenvectors are now sorted *together*; sorting the
  values alone was harmless while the vectors were discarded and would have silently
  mismatched every mode the moment they were returned.
* **Molden export** (`src/molden.rs`): `[Atoms]`, `[STO]`, `[MO]` for both spins, and
  optionally `[FREQ]`/`[FR-NORM-COORD]`. Stated plainly in the docs: NDDO treats its
  basis as orthonormal, so the coefficients are not a variationally exact expansion in
  the Slater functions the file declares, and `[STO]` is ignored by most viewers other
  than Molden itself.
* **Molecular orbitals** out of the API at last — energies, coefficients and
  occupations, both spin channels.

All of it reaches Rust, `pm6_rs.native`, the ASE calculator and the `pm6-rs` CLI;
the expensive products are lazy everywhere.

### Fixed — UHF discarded its beta orbitals

`uhf_loop` diagonalized the beta Fock and threw the result away, so an open-shell
molden file had no beta orbitals to write and `homo_ev`/`lumo_ev` reported the alpha
frontier even when the beta one was higher. `Pm6Result` gains `beta:
Option<SpinOrbitals>` — **a breaking change to a public struct** — and the reported
frontier orbitals are now `max(HOMO_α, HOMO_β)` and `min(LUMO_α, LUMO_β)`.

### Fixed — every d-element dipole was wrong

Validating the dipole *vector* against MOPAC for the first time — the suite had only
ever checked `|µ|` for water, which has no d shell — found that every d-element dipole
was missing MOPAC's **p–d hybridization channel**. The error was not small: H₂S came
out at −2.783 D against MOPAC's −1.395 D.

What localized it was comparing the **pieces** rather than the total. The Mulliken
charges agreed to `4e-5 e` and the point-charge term to `2e-4 D`, so the whole error
sat in one absent term rather than in the SCF. A test on the summed dipole would only
have said "the d dipole is wrong".

The term is now implemented from the standard Cartesian `⟨p|r_α|d⟩` angular
coefficients — `±1/√3` and `+2/√3` for the `d_{z²}` couplings, unity for the rest —
with `ddp[5]`, the MNDO-d p–d charge separation, as the radial part. That is a
derivation with nothing free to adjust, and it reproduced MOPAC on the first
evaluation:

| molecule | before | after | MOPAC |
|---|---:|---:|---:|
| H₂S | −2.783 D | −1.394 D | −1.395 D |
| PH₃ | −2.482 D | −1.954 D | −1.954 D |
| HCl | 1.718 D | 1.459 D | 1.459 D |

PH₃ agrees to `9e-8 D`; H₂S and HCl to `~1e-4 D`, which is the level at which the
charges themselves agree. Symmetric d systems (SiH₄, TiCl₄) were and remain exactly
zero.

The same term is added to the **field operator**, or `Tr[P·h] = −µ_elec·F` would break
for every d element — silently, since that identity's own test used water. It is now
checked on H₂S as well.

Everything built on the dipole is corrected with it: the atomic polar tensor, infrared
intensities, and the external-field energy of a d-block molecule.

### Fixed — the DFPT response diverged for any `q` off the k-mesh

**The most serious defect in this release, and it predates it.** The self-consistent
response carries wavevector `q` and is represented by a Bloch sum over the k-mesh:
the kernel reads `Δp(T) = Σ_k w_k e^{−ik·T} ΔP(k)` and re-applies `e^{iq·T}`. That
round trip closes only when `k → k + q` maps the mesh onto itself — when `q` is a
vector *of* the mesh.

Off it the fixed-point map is not the physical one and the iteration diverges. On a
`[2,1,1]` mesh at `q = ¼`:

| mixing | after 400 iterations |
|---|---|
| 0.5 | `2.8e40 cm⁻¹` |
| 0.2 | `1.1e14` |
| 0.05 | `6.4e5` |
| 0.01 | `4.9e3`, still not converged |

Damping slows the blow-up and never stops it, which is what distinguishes a wrong
fixed point from a stiff one. The same `q` on a `[4,1,1]` mesh converges in 48
iterations.

The module **documented** the requirement — "the response needs `k` and `k+q` from the
same unfolded set" — and never enforced it. Every existing test used `q ∈ {0, ½}` on a
`[2,1,1]` mesh, which are exactly the two commensurate values, so nothing exercised the
failing regime. And the divergence *was* detected: it was reported as
`converged: false` while the frequencies were returned beside it, so no caller stopped.

Both halves are closed. `q` off the mesh is refused with a message naming the mesh that
would accept it, and a response that fails to converge is now an error rather than a
flag. `tests/dfpt_commensurability.rs` covers the refusal, the acceptance, the
non-periodic axis, and the unconverged case.

**The "arbitrary `q`" claim in 0.2.1's own release notes was therefore wrong** and is
corrected throughout: perturbation theory computes `D(q)` at any `q` *of the k-mesh*,
at a cost independent of `q`. That is still a real advantage over the supercell route —
which needs a supercell large enough for `Φ` to decay, growing cubically — but it is not
an arbitrary wavevector.

The same "iterate a fixed number of times and return whatever we have" pattern was in
the **periodic CPHF** (`pbc::hessian`), which ran 60 iterations and returned regardless.
It now errors, as the molecular CPHF already did.

### Fixed — latent bugs

* `vibrational_analysis` sorted eigenvalues with `partial_cmp(..).unwrap()`, which
  panics on a NaN. A non-finite eigenvalue is now a diagnosed error.
* `pbc::dfpt::full_mesh` ignored `KMesh::gamma_centred` and hard-coded the Γ-centred
  convention, so a shifted Monkhorst–Pack mesh gave a response built on one sampling
  of the zone and a density built on another — converging perfectly well and wrong.
* The long-range term of `D(q)` was dropped **silently** when the Ewald splitting
  could not be formed (`if let Some(..)` with no `else`). It is an error now: without
  it the dispersion is missing the whole LO–TO physics while looking ordinary.
* The DFPT response used a chemical potential refitted to the union of the `k` and
  `k+q` band sets. In a gapped system `µ` is arbitrary within the gap so this was
  harmless — which is why every existing test passed either way — but in a metal it
  produces occupations inconsistent with the ground-state density. The SCF's own `µ`
  is used now.
* The occupation difference quotient skipped `df == 0.0` (an exact float compare on
  *smeared* occupations) and `|Δε| < 1e-8`, discarding real Fermi-surface
  contributions without a diagnostic. The degenerate limit `∂f/∂ε` is taken instead;
  `Smearing::occupation_derivative` supplies it analytically for Fermi–Dirac and
  Gaussian.
* Six `.expect()` calls on user-reachable paths in `python_pbc.rs` are gone —
  `compute` now takes `Option<(Cell, KpointOptions)>`, so "a cell without k-point
  options" is unrepresentable rather than a panic.
* `pm6-rs optimize --cell` silently ignored the cell and returned a molecular result.
  It errors, as the Rust CLI already did.
* `run_pm6_kpoints` lost its documentation to a mis-attached doc comment.

### Added — packaging and portability

`python -m pm6_rs` runs the CLI without needing the console script on `PATH`, which a
`--user` install routinely fails to arrange.

An encoding audit, prompted by the observation that a Unicode problem breaks
`pip install` on some platforms and not others:

* Eight `open()` calls in `tools/` had no explicit encoding, so they decoded with the
  **locale codepage** — cp1252 on a Western Windows box, cp932 on a Japanese one,
  UTF-8 on Linux. `tools/oracle/run_mopac.py`, the harness this release's validation
  depends on, was among them.
* A UTF-8 BOM in `.gitignore`.
* `tests/test_packaging.py` now enforces all of it: no locale-dependent text `open()`,
  nothing non-ASCII reaching `print()` in the shipped package, every tracked file valid
  UTF-8 without a BOM, and the console script exercised end-to-end under an ASCII-only
  stdout. Verified separately by building the sdist, installing it into a clean venv,
  and running it under cp932, cp1252 and ascii.
* `tests/test_stubs.py` compares `_native.pyi` against the extension's own
  `__text_signature__`. It found a real mismatch on its first run.

### Changed — scaling orders

Measured wall-clock on a shared machine is too noisy to attribute, so this round
targeted complexity found by reading. `docs/performance.md` has the full table; the
headline entries:

* Divide-and-conquer lost two surviving quadratic terms — a dense `n_ao × n_ao`
  bitmap in `density_support` and a full-matrix `P_tot` sum per iteration — and its
  geometry-only per-subsystem setup is now built once instead of per iteration. With
  the subsystem solve parallelized (deterministically, so results stay
  bit-reproducible) it is **4.5× faster at 98 atoms and 3.5× at 1538**, and it
  overtakes the dense path at ~98 atoms instead of ~390.
* The DFPT second-order contraction is done in real space using an identity the code
  already had the pieces for, removing an `N_k` factor and every Bloch transform from
  that stage, and dropping peak response memory from `O(N³·N_k)` to `O(N_t·n_ao²)`.
* Two linear scans of the translation list, both called from inside `n_ao²` or
  `norb⁴` loops, became `O(1)` lookups.
* `phonons_dfpt` prepares once per dispersion rather than once per `q`; the SCF, pair
  list, Fock rebuild and correction Hessian do not depend on `q`.
* `Pm6Parameters::standard()` is parsed once per process instead of on every call —
  eight embedded CSVs including the 855 kB D3 table, previously re-tokenized on every
  energy evaluation.
* The ASE calculator ran **two** SCF solves per energy+forces step, the second only to
  fetch the dipole. Measured 1.81× on a 102-atom step.
* The correction Hessian's off-diagonal blocks need five `Dual2` evaluations per atom
  pair instead of nine, at identical per-evaluation cost. Its *order* is still `O(N⁴)`.

### Fixed — every periodic gradient used the closed-shell exchange expression

**The most consequential defect found in this round, and it predates the release.**
The NDDO exchange energy is `−Σ_σ P^σ·P^σ`. For a closed shell that collapses to
`−½ P·P` with the *total* density, and every periodic derivative path was written only
in that form: `pbc::gradient`, `pbc::kgradient`, and through the latter the
divide-and-conquer gradient. Nothing gated it on the reference, so an unrestricted cell
contracted the total density where it needed the two spin channels. (`pbc::hessian` has
the same expression but explicitly refuses UHF, so it was never wrong.)

It fails **quietly**. The energy is right, the SCF converges, the gradient is smooth,
the forces point in sensible directions, and a geometry optimiser walks downhill.

| doublet H₃ chain | analytic vs finite difference of its own energy |
|---|---|
| before | `2.9e-5 eV/Bohr` |
| after | `6.9e-8 eV/Bohr` |
| the same test, closed shell | `6.9e-8 eV/Bohr` |

Differencing that gradient again to build phonons moved a soft mode by **7 cm⁻¹**
(`−105.7` against a true `−112.4`).

It survived because comparing one analytic derivative against another shares whatever
assumption both were written under. `tests/open_shell_gradients.rs` differences the
**energy** instead, across all three paths and both references at the same tolerance —
the energy path and the gradient path have no code in common past the density.

### Added — open-shell (UHF) DFPT

`dynamical_matrix_dfpt` refused `scf.unrestricted` outright. The response is now
spin-resolved throughout: `skeleton_q`, `bare_perturbation` and `fock_response_q` take
the exchange density and its weight as arguments rather than assuming the closed-shell
pair, and `solve_one` iterates the channels **together** — they are coupled, since
Coulomb sees `Δp^α + Δp^β` while exchange sees only its own spin. Each channel fills
from its own `µ`; `KpointResult` gains `fermi_beta_ev` for it, since the β chemical
potential was previously computed and discarded.

Two checks, because they fail differently:

* A closed-shell cell forced through the unrestricted path reproduces the restricted
  answer to `1.8e-15 eV/Bohr²`. That is the factor-of-two conventions, and it needs no
  oracle — the open-shell weights *must* collapse onto the closed-shell ones.
* A genuinely spin-polarised cell against a UHF supercell: `0.106 cm⁻¹`, the residue
  being the supercell's own finite-difference truncation on the stiffest mode.

The second of those is what found the gradient bug above. It first read 6.7 cm⁻¹, and a
third opinion — the *molecular* UHF Hessian, agreeing with DFPT to `0.007 cm⁻¹` —
identified the supercell rather than the response as the wrong side.

### Added — the long-range term in 2-D and 1-D

`phased_kernel_hessian` was 3-D only, and a lower-dimensional cell carrying real charges
was refused at `q ≠ 0` rather than answered without it. Both dimensions are now
implemented, each on its own terms:

* **2-D**, from the Parry bracket `pbc::ewald` already uses for the energy, with `G`
  replaced by `K = G + q` throughout and the `G = 0` term kept only at Γ. The
  `z`-derivatives are written out rather than differentiated naively: the Gaussian
  pieces cancel in `f′` and reinforce in `f″`.
* **1-D**, summed directly with no Ewald splitting — for the same reason the wire
  *energy* is summed directly, and one better: `∇∇(1/r)` falls as `1/r³` and `Σ 1/n³`
  converges absolutely, unlike the energy's `Σ 1/n`. A screened split here would be
  machinery bolted onto a series that does not need it.

**The zone-centre behaviour is dimension-dependent, and the tests say so.** In 3-D the
`G = 0` member tends to a finite direction-dependent `−(4π/V) q̂_a q̂_b e²` and the
kernel genuinely opens — that is LO–TO splitting. In 2-D and 1-D there is no such
opening, and mirroring the 3-D assertion downward would assert false physics and
certify a wrong implementation as correct. So what is asserted is the *rate*:

| cell | predicted small-`q` behaviour | measured, halving `\|q\|` |
|---|---|---|
| 3-D | finite, direction-dependent | opening matches `−(4π/V) q̂q̂` to `5.2e-11` |
| 2-D slab | linear in `\|q\|` | ratio `1.997 → 1.998 → 1.999` (linear = 2) |
| 1-D wire | `q² ln(1/q)` | ratio `3.51 → 3.72 → 3.91` (pure `q²` = 4) |

The wire ratios approaching 4 *from below* are the logarithm.

### Fixed — a Γ-only k-mesh on an undersampled cell is refused

A `[1,1,1]` k-mesh **is** Γ-only sampling and inherits the Γ pathology exactly:
`P^T = P^Γ` for every translation, so the density matrix cannot decay and an atom
exchanges with its own image through the full on-site density. `run_pm6_periodic`
refuses that; reaching the same sampling through `run_pm6_kpoints` did not.

This was a safety net removed by a **performance** change. The k-point SCF used plain
damped mixing and simply never converged on such a cell, so the caller got an error for
free. Giving it a Pulay mixer (below) made it converge — on a 3 Å FH cell to
**−3777.7 eV against a converged −485.2 eV**. Accelerating an SCF is allowed to change
how fast it converges; it is not allowed to turn a loud failure into a quiet wrong
answer. `KpointOptions::allow_undersampled_cell` overrides, matching the Γ path.

The bound stops at `n = 1`, deliberately. Beyond one point the phases do cancel and how
fast is a convergence question the caller owns — demanding the Born–von Kármán supercell
clear the whole 30 Bohr integral cutoff would mean a 6×6×6 mesh on a 5 Å crystal.

### Changed — Pulay mixing in the three solvers that lacked it

The repo already contained a shape-independent Pulay mixer, written for
divide-and-conquer and documented as serving "the periodic path". Three iterations were
not using it:

| solver | was | now |
|---|---|---|
| `pbc::kscf` k-point SCF | damped mixing only | Pulay over both spin channels as one vector |
| `pbc::hessian` periodic CPHF | damping 0.4, stalled at 200 iterations (residual `1.8e-10` against a `1e-10` tolerance) | converges |
| `pbc::dfpt` response | 135 iterations at mixing 0.5, and a default cap of 80 | **9** |

Worth doing in the last two specifically because those equations are **linear** —
`(1 − K)Δp = Δp_bare`. Pulay on a linear fixed-point map is a Krylov method, so it
converges in a number of steps set by the spectrum of `K` rather than by `‖K‖ⁿ`. The
fixed point is unchanged either way: it is defined by the residual falling below the
tolerance, not by the path taken to reach it.

This is *not* ADIIS, and ADIIS would not help here: it models a nonlinear SCF energy
over the convex hull of previous densities, and a linear response equation has no such
functional and no wrong stationary point to be steered away from.

The DFPT response also now measures the **true** residual `‖G(x) − x‖` rather than the
change between successive iterates. The two differ by a factor of the mixing weight
times the kernel norm, so the old measure reported convergence the equation had not
reached — and extrapolated iterates need not be close to each other at all.

### Fixed — the `q = 0` chemical-potential shift

At `q = 0` the perturbation has a uniform component, so the diagonal occupation response
enters as `Δf_n = f′(ε_n)(⟨n|ΔV|n⟩ − Δµ)`. The `Δµ` is what enforces charge
conservation, `Σ_n Δf_n = 0`, and it was absent. Invisible in a gapped system, where
`f′ ≈ 0` makes both numerator and denominator vanish; it matters for anything with
weight at the Fermi level.

### Changed — the correction Hessian's coordination list is cut

Its off-diagonal blocks were already screened to `O(N·n_screen)` pairs, but each block's
evaluations still walked the **whole** coordination list, leaving the loop `O(N²)`.

The apparent obstacle was that `C6` is a nonlinear function of `CN`, so every `CN` that
is used has to keep its exact *value* and not merely its derivative. What makes the cut
safe is narrower than that: only D3 reads this list, and `d3_energy_g` reads the `CN`
vector at exactly two places — `cn[pair.i]` and `cn[pair.j]`, for the pairs left in the
*already filtered* dispersion list. Keeping the complete neighbourhoods of just those
atoms is therefore exact.

`tests/correction_hessian_filtering.rs` gates it against the unfiltered AD path on a
chain long enough to turn the filtering on — and separately pins that the chain *is*
long enough, so the test cannot quietly stop testing anything. Every computed element
agrees **bit-identically** (`worst |Δ| = 0.0`), which it should: the retained entries
keep both their terms and their order.

The same test states the screen's own approximation as a number rather than asserting it
away: blocks beyond the 40 Bohr coordination screen are left at zero, and the largest
term that drops is `5.9e-10 eV/Bohr²` against a `1e-8` Hessian tolerance.

### Added — DFPT coverage for the regimes that were never entered

The original six identities all ran on 1-D H/F chains with a `[2,1,1]` mesh at
`q ∈ {0, ½}` — which is exactly the gap the off-mesh divergence and the refitted
chemical potential hid in. `tests/dfpt_coverage.rs` adds a d-orbital cell (the `spd`
arm of the response kernel had never executed), a 3-D cell end to end against the direct
analytic Hessian, meshes finer than two points, smeared occupations joining the
unsmeared limit, and the acoustic sum rule on `D(0)`.

The sum rule is asserted on the **matrix**, not on the three lowest frequencies: at an
unrelaxed geometry the spectrum contains genuine imaginary modes and the three smallest
eigenvalues are those, not the acoustic ones.

### Added — a physical validity layer, outside the solvers

A solver knows whether its own iteration converged. It does not know whether the fixed
point it reached describes a real system, and those are different questions.

This release supplied the demonstration. Giving the k-point SCF a Pulay mixer made an
undersampled cell *converge* — to −3777.7 eV against a true −485.2 eV — where it had
previously failed to settle and so returned an error. **An improvement to the numerics
removed the only thing standing between a caller and a meaningless number**, because the
check was a side effect of a failure rather than a check.

Anything living inside a solver is exposed to that, so `pm6_rs::sanity` takes a finished
result as data and is run by the API boundary. It has two tiers, and keeping them apart is
most of the design:

| tier | what it means | default |
|---|---|---|
| **violation** | an exact identity is broken — `tr(P)` ≠ the electron count, charges not summing to the system charge, an atomic population outside what its minimal basis can hold | raises: no physically odd system produces one |
| **suspicion** | a bounded quantity is far outside its plausible range | reported in `result["sanity"]`; `strict=True` raises |

The measured pathology says which tier matters. In that FH cell `tr(P)` was `8.000000`,
the charges summed to `1e-15`, every occupation was in range — **every exact identity
held**. What screamed was the band structure, its deepest level at `−864.9 eV`.

So the orbital-energy window is the load-bearing check, and it is **derived from the
parameter set in use** rather than written down. PM6 is a valence-only minimal-basis
method, so the one-centre energies `U_ss`/`U_pp`/`U_dd` set the scale of every diagonal
Fock element; the floor is the deepest of them for the elements present, less a stated
margin. That puts H₂ at `−161 eV` and HF at `−290 eV` — below any real PM6 orbital, far
above the `−865 eV` the pathology produced.

Geometry is checked *before* the SCF, because a coincident pair makes the two-centre
integrals diverge and the SCF then fails with `error=NaN` — true, and useless. The failure
now names the atoms.

**What the layer cannot do** is certify a result, and the docs say so. A quantity inside
its bounds has failed to be caught, which is not the same as being right: the
closed-shell exchange bug above produced energies, charges and orbital energies that were
all perfectly ordinary. For that class the tool is `sanity::verify_gradient_directional`,
which differences the *energy* along one direction — two extra evaluations, whatever the
system size — because the energy path shares no code with the gradient past the density.

### Fixed — the derived products were lazy but not cached

Two different guarantees, and only the first held. Every expensive product was correctly
never computed during an energy cycle; but only `hessian` reached ASE's `results`, so
every other derived getter called straight through on each invocation. Asking twice cost
twice, and `get_frequencies` and `get_ir_spectrum` each built a full analytic Hessian, so
asking for both built two.

The ASE calculator now memoizes them, keyed on the system's **contents** plus every
setting that reaches the native layer — not on ASE's `system_changes`, because these
getters accept an explicit `atoms` that need not be the one ASE last ran, so there is no
invalidation signal to listen to. Only the most recent fingerprint is retained: a derived
product is `O(N²)` or worse in memory, and keeping one per geometry an optimizer visits
would turn a cache into a leak. Results are deep-copied on the way out, so a caller who
edits the array they were handed cannot corrupt the next caller's.

The double Hessian is gone too, and honestly rather than by aliasing: `ir_spectrum` now
reports `eigenvalues`, `n_imaginary` and `is_transition_state`, which it computed and
discarded, making it a strict superset of `frequencies`. The frequency list is served
from a cached spectrum. The reverse does not hold — a spectrum additionally needs the
atomic polar tensor — so asking for frequencies *first* still builds two Hessians, and
that asymmetry is documented rather than hidden.

`tests/test_lazy_and_parity.py` enforces both properties by counting calls into the
native layer, not by reading comments: tripwires that raise if an energy cycle touches
anything expensive, and call counters for the caching.

### Fixed — the undersampling override was unreachable from Python

`PeriodicOptions::allow_undersampled_cell` has existed since 0.2.0 and `KpointOptions`
gained one this release, and **neither was reachable from Python**. So the surface most
people use could be refused a calculation with no documented way to say "I know — do it
anyway", while the Rust surface could. A guard with no escape hatch is one people work
around by editing the library. It is now a parameter on every periodic entry point and a
constructor argument on the ASE calculator.

### Added — a complete derivative audit

Every analytic gradient in the library is now checked against a finite difference of the
**energy** it reports, for RHF and UHF at the same tolerance, across all four engines and
all four method variants:

| | PM6 | D3 | D3H4 | D3H4X |
|---|---|---|---|---|
| molecular | ✓ | ✓ | ✓ | ✓ |
| divide-and-conquer | ✓ | | | |
| periodic Γ | ✓ | | | |
| periodic k-point | ✓ | | | |

Fourteen checks, every one agreeing to `6.8e-8 eV/Bohr` — RHF and UHF indistinguishable.
Comparing one analytic derivative against another shares whatever assumption both were
written under, which is how the closed-shell exchange bug survived; differencing the
energy does not.

### Not done

Stated so the gaps are not mistaken for oversights, and enumerated in
`docs/scope.md`:

* The **analytic `CN` chain-rule expansion** of the D3 dispersion Hessian. The
  quadratic factor it was meant to remove is gone by other means (above), so what
  remains is a constant-factor win over automatic differentiation rather than a
  scaling one.
* A **metallic** cell validated against a supercell using the same `E − σS` functional
  and the same `σ`. The machinery is in place and the smeared response is checked
  against its own `σ → 0` limit, but not against an independent route.


### Added — phonons on the k-mesh without a supercell

`pbc::dfpt::dynamical_matrix_dfpt` computes `D(q)` at any k-mesh wavevector directly
from the primitive cell, at a cost that does not depend on `q`. The supercell
route remains, and is exact only at the `q` commensurate with its supercell.

Displace atom `A` along `α` with a phase, `u_{Aα}(T) = ε e^{iq·T}`; every
real-space block is translation-covariant, so the Bloch transform couples exactly
`(k+q, k)`. Two pieces of bookkeeping carry the whole implementation:

* Every contribution lands in a block whose **row** atom sits in cell 0 and
  carries `e^{iq·S}` for the cell `S` of the displaced atom, measured from that
  row atom — four cases per pair, tabulated in the module docs.
* **Coulomb takes a phase, exchange does not.** Coulomb couples the on-site block
  of one atom to that of another in cell `T`, and it is that second block which
  carries the perturbation phase; exchange couples the `(0, T)` block, whose
  prefactor is `e^{iq·0} = 1`.

Bands come from the **full** mesh rather than the time-reversal-reduced one the
SCF uses: folding pairs `k` with `−k`, while a `q ≠ 0` response relates `k` to
`k+q`.

Validated by six identities, the decisive one being that `q = 0` and `q = ½`
together reproduce a 2× supercell's entire spectrum to **0.0018 cm⁻¹**:

| identity | agreement |
|---|---|
| `q = 0` perturbation ⇔ Γ derivative Fock | exact (0.0) |
| `q = 0` skeleton ⇔ Γ skeleton | exact (0.0) |
| `q = 0` `D(q)` ⇔ analytic k-point Hessian | 9.0e-9 relative |
| `q = 0` and `q = ½` ⇔ 2× supercell spectrum | 0.0018 cm⁻¹ |
| `D(q)` Hermitian, `D(−q) = D(q)*` | ≤ 1e-10 |
| zone-centre opening ⇔ `−(4π/V) q̂q̂ e²` | 5.2e-11 |

**`D(q)` is discontinuous at the zone centre in 3D, and that is the physics.**
Away from `q = 0` the reciprocal sum has a `G = 0` member at `|G+q| = |q|` whose
Hessian contribution tends to `−(4π/V) q̂_a q̂_b e²` — finite, but dependent on
the *direction* of approach. That is LO–TO splitting. The test asserts the
opening equals the predicted dipole term, and it converges as `O(q²)`.

Exposed as `pm6_rs.phonons_dfpt` and `pm6-rs phonons-dfpt --qpoints ...`.

### Changed — the Hermitian eigensolver is now native

faer's `c64` `self_adjoint_eigen` turns out to be available in the pinned 0.24,
so the real `2N × 2N` embedding is gone: **1.7× at N=32, rising to 4.8× at
N=256**. The embedding survives as `hermitian_eigen_embedded`, used as the
independent reference a test checks the fast path against.

### Changed — the correction Hessian, and a baseline worth correcting

The neighbour lists are now shared by `Arc` rather than copied into a per-pair
struct — that copying was `O(N³)` of memcpy for no benefit. The dispersion filter
added in 0.2.0 is applied only when a one-off probe says it pays: it helps an
extended system (34.4 → 28.3 s on a 104-atom alkane) and does nothing on a compact
one, where the influence set is the whole molecule and the rebuild is pure
overhead.

On the 102-atom benchmark, **0.1.2 and 0.2.1 built and run on the same machine**:
bare PM6 Hessian 5.15 → **2.77 s** (1.86×), PM6-D3H4 100.6 → 95.8 s.

CHANGELOG 0.1.2 records 51 s for that D3H4 case, and it is **not reproducible
here** — 0.1.2's own source rebuilt on this machine takes 100.6 s. That figure was
measured on faster hardware, and taken at face value it makes the current code
look like a 2× regression when it is a small improvement.

Dispersion is the whole of that cost; H4 and X add nothing measurable on top.
`docs/performance.md` records what was tried, including two approaches that look
right and are not — and a caution that the `CN` weight floors at `1.1e-7` rather
than decaying to zero, so the 40 Bohr cutoff is justified by the decay of its
*derivative*, not of the weight. A comment claiming the weight reached `1e-13` by
10 Bohr was wrong by six orders of magnitude and is fixed.

### Fixed — a UTF-8 BOM broke XYZ reading

Both readers rejected a file carrying a UTF-8 BOM, which is what every Windows
editor writes by default. The BOM lands on the atom count, so it surfaced as
"invalid atom count" rather than as an encoding problem.

### Fixed — `phonons()` ignored the `kpts` it accepted

The supercell fixes the range of `Φ(T)`; the zone sampling fixes how well the
electronic structure is converged at each displacement. They are independent, and
`phonons()` was silently discarding `kpts` and then failing the Γ validity check
with advice it did not support.

### Investigated — the element-pair sweep discrepancy

A 933-diatomic sweep against MOPAC reports `439 match / 113 "REAL BUG" / 152
non-convergence`. The 113 are **not** integral or parameter errors: of 19 where
both codes' orbital energies could be compared, **none** had matching HOMO/LUMO.
The two codes converge to different SCF stationary points. The sweep's classifier
calls a mismatch a bug when Mulliken charges agree, and charges are far too coarse
— a symmetric diatomic has zero charges in every solution.

Supporting evidence: isolated atoms match exactly; the water dimer matches to
1e-6 at every separation from 3 to 20 Å; H₂, N₂, O₂, Be₂, Mg₂, Ne₂, Na₂, Al₂, P₂,
Ar₂, K₂, Ca₂, Zn₂, Br₂, Kr₂ and Xe₂ all match at long range; and Si₂ differs by
64 kcal/mol at **10 Å**, where the atoms cannot interact. The mismatches cluster
as 51 noble-gas, 40 transition-metal and 13 lanthanide — onto the three deviations
CHANGELOG 0.1.0 already lists.

Reducing the count means improving SCF *solution selection*, not the integrals.
That is deliberately not done here: molecular results being bit-identical to
0.1.2 is an acceptance criterion, and a stability-and-restart search would change
them.

## 0.2.0

Periodic release. PM6 gains periodic boundary conditions in one, two and three
dimensions — energy, analytic gradient, analytic stress and analytic Hessian, at
Γ and over a k-point mesh — plus a divide-and-conquer path for linear scaling.
Every molecular result is **bit-identical to 0.1.2**; that is a test, not a
claim.

### Added — periodic boundary conditions

`Molecule` gains `cell: Option<Cell>`, default `None`. With `None` the code
takes exactly the 0.1.2 path.

- **Γ-point and k-point SCF**, RHF and UHF, 1D/2D/3D. Monkhorst–Pack meshes,
  Γ-centred or shifted, reduced by time-reversal symmetry. Fermi–Dirac and
  Gaussian smearing with the entropy term, the free energy and `E₀`.
- **Analytic gradient and analytic stress** at Γ and at k, all six Voigt
  components, in every dimension. Strain acts on both the atomic positions and
  the lattice vectors, and the Ewald and charged-cell terms carry their own
  strain derivatives.
- **Analytic Hessian**: periodic CPHF at Γ, and complex CPHF at `q = 0` over a
  k mesh. Phonons at arbitrary `q` via supercell force constants, with band
  paths, DOS, ZPE, free energy, and the acoustic sum rule imposed explicitly.
  The supercell and the zone sampling are independent choices — `kpts` converges
  the electronic structure of each displaced supercell, so a small primitive cell
  does not need a supercell large enough to make Γ legitimate. Checked against
  the identity it rests on: a two-cell supercell with two k-points and a
  four-cell supercell at Γ agree to **1e-4 cm⁻¹** at the `q` both represent
  exactly, while their `Φ(T)` blocks differ by 2e-4 eV/Bohr² — which is aliasing,
  not error.
- **Charged cells** in every dimension. `ChargedCellCorrection::{None,
  Background, MakovPayne}`; `charge` means net charge *per cell* for a periodic
  system. `None` returns an error rather than letting the `G = 0` term diverge.
- **d-orbital elements** across the whole periodic path.
- **D3 / H4 / X corrections** periodised: image sums, periodic coordination
  numbers, image-aware H4 triples and valence counting, and analytic strain
  derivatives so dispersion reaches the lattice constant.
- **Band structure** along a k-path.

Long-range Coulomb is handled by splitting the Klopman–Ohno kernel as
`[f(R) − e²/R] + e²/R`: the bracket decays as `R⁻³` and is summed in real space,
and only the monopole channel goes through Ewald — 3D with a neutralising
background, 2D by Parry, 1D by direct lattice sum. The multipole channels
converge absolutely and need no Ewald at all.

### Added — divide-and-conquer

Yang-type DC-SCF for molecular, periodic Γ and periodic k systems: energy,
analytic gradient, analytic stress, RHF and UHF. Cores plus buffers, a common
Fermi level from a bisection on the total electron count, Pulay mixing on the
density support, and a Barnes–Hut cell-multipole tree for the far field.

Measured scaling exponent **1.05** against the dense path's **1.99** on alkane
chains, crossing over at ~390 atoms. In bulk water the crossover is a few
thousand atoms, because the buffer sphere grows as its cube — `docs/dc.md`
carries both tables rather than only the flattering one.

### Added — interfaces

- Python-native `calculate`, `stress`, `phonons`, `band_structure`; `cell`,
  `pbc`, `kpts`, `smearing`, `charged_cell` and `dc` arguments throughout.
- The ASE calculator reads `atoms.cell` / `atoms.pbc` automatically, implements
  `stress` and `free_energy`, and adds `get_gradient`, `get_stress`,
  `get_phonons`, `get_band_structure`. Verified under `ase.md.npt.NPT`
  (Nosé–Hoover + Parrinello–Rahman) and `FrechetCellFilter`.
- A `pm6-rs` console script is now installed by `pip`, alongside the Rust
  binary. Both gained `--cell`, `--pbc`, `--kpts`, `--smearing`,
  `--charged-cell`, `--supercell`, `--qpoints`, `--path`, `--dc` and the
  `stress`, `phonons` and `bands` subcommands, and both read the extended-XYZ
  `Lattice="..."` header.

### Fixed — `B_k` auxiliary integrals were truncated

`overlap::bintgs` used a fixed-length series for small arguments that disagreed
with the closed form by 3.4e-7 at `|x| = 0.5` — which is a C–C bond at 1.535 Å,
not an exotic corner. The result was a small step in the potential energy
surface right where ordinary organic chemistry sits. The series is now summed to
machine precision.

### Fixed — `Dual2::powi` returned a zero second derivative at `v = 0`

The `v == 0` guard zeroed both derivatives for every exponent. For `n = 2` the
correct `φ''` is `2`; `d1 = 0` is right only for `n ≥ 2` and `d2 = 0` only for
`n ≥ 3`. `Dual::powi`, `sqrt` and `powf` had the same over-broad guard.

### Fixed — the H4 bond-switch term was dead code

`h4_energy_g` skipped every triple with `rdh ≥ 1.15 Å` and then tested
`rdh > 1.15 Å` to decide whether to apply `e_bond_switch`, so the proton-sharing
switch never once fired. MOPAC's `H_bonds4.F90` keeps the covalent cutoff and
the switch threshold as separate quantities; they are separate here now.

### Fixed — H4's `acos` at a linear hydrogen bond

`e_angular_g` built its angle with `acos`, whose derivatives carry
`(1 − v²)^{−1/2}` and `(1 − v²)^{−3/2}`. At ∠D–H–A → 180° — the configuration
where H4 contributes most — `cos → −1` and both blow up; the guard then set them
to zero, so the first derivative lost digits and the second collapsed. The term
is now a direct function of `cos θ`, with no `acos` in the path.

### Fixed — the correction Hessian was quietly non-smooth

`f_dev`, `e_scale_water_g` and `e_scale_charged_donor_g` had kinks — and in one
case a jump — at exactly the physical points they exist to describe:
carboxylate O, ammonium N, neutral NH₃. `H4Smoothing::{Mopac, C2}` now selects
between bit-compatible energies and a C² path for gradients, Hessians and
phonons, and a warning flag is raised when a kink lands inside the smoothing
window instead of a silently wrong zero being returned.

### Changed — performance

- Divide-and-conquer went from an exponent of 1.75 to **1.05** by mixing only
  the density support instead of the full dense `N_AO²` history, and by reusing
  the per-iteration scratch buffers.
- A Pulay mixer on the DC fixed-point residual cut 28–57 SCF iterations to
  **18–20**. The commutator the molecular SCF accelerates on is unavailable
  here: the DC density comes from separate local diagonalisations and does not
  commute with the global Fock matrix even at convergence.
- The k-point loop is parallel over k; the marginal cost per k-point roughly
  halved.
- The correction Hessian restricts the dispersion neighbour list to pairs that
  can depend on both ends of each atom pair — exact, and 34.4 s → 28.3 s at 104
  atoms. It remains the slowest path in the library; `docs/performance.md`
  records what else was tried and why it was rejected.

### Changed — packaging and distribution

- PEP 639 licence expression and `license-files`, plus classifiers, keywords and
  project URLs; metadata now comes out as Metadata-Version 2.4.
- The version has **one** source of truth, `version` in `Cargo.toml`.
  `pyproject.toml` declares it dynamic and `__init__` reads it back from the
  installed metadata, so the three-way drift between `Cargo.toml`,
  `pyproject.toml` and `__init__.py` cannot happen.
- `py.typed` and `_native.pyi` stubs, so the compiled extension is typed rather
  than opaque.
- The sdist is verified to carry all eight `src/data/*.csv` tables —
  `include_str!` compiles them into the extension, so an sdist without them
  cannot build, and only for people installing from source.
- CI on Linux/macOS/Windows: fmt, clippy under `-D warnings` on both feature
  sets, the Rust suite, Python 3.9 and 3.13, and an sdist round-trip. A release
  workflow builds abi3 wheels for manylinux x86_64/aarch64, musllinux, macOS
  x86_64/arm64 and Windows, and publishes by PyPI Trusted Publishing.
- `tools/make_release_zip.py` replaces the last PowerShell script, so a release
  can be cut from any platform.

### Fixed — a UTF-8 BOM broke XYZ reading

Both the Rust and Python readers rejected a file carrying a UTF-8 BOM, which is
what every Windows editor writes by default. The BOM lands on the atom count, so
it surfaced as "invalid atom count" rather than as an encoding problem.

### Known limitations

Enumerated in `docs/scope.md`. The headline ones: no perturbation theory at
finite `q` (supercell force constants instead — **lifted in 0.2.1**), Γ-only
sampling is refused when an image lies inside the integral cutoff, the charged 1D
wire is transverse-size dependent by physics, and ΔH_f is not defined for a
periodic cell.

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
