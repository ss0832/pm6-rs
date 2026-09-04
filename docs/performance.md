# Performance

Measured on a 16-core Windows machine, release build. Every number here is from
a benchmark in the test suite, not an estimate.

## The short version

| system | use |
|---|---|
| under ~400 atoms | the dense path — it is faster, and exact |
| above ~400 atoms, chain-like | divide-and-conquer |
| above a few thousand atoms, bulk | divide-and-conquer |
| periodic, small cell | k-points (the mesh parallelises) |
| periodic, large supercell | Γ, or divide-and-conquer |

## Divide-and-conquer scaling

Alkane chains, cost per SCF iteration, best of several runs. Run it with:

```bash
cargo test --release --test dc divide_and_conquer_scales -- --ignored --nocapture
```

| atoms | DC | dense | DC advantage |
|---:|---:|---:|---:|
| 98 | 70 ms | 29 ms | 0.4× |
| 194 | 145 ms | 109 ms | 0.7× |
| 386 | 316 ms | 450 ms | 1.4× |
| 770 | 604 ms | — | — |
| 1538 | 1279 ms | — | — |

Fitted log-log exponent: **1.05** for divide-and-conquer against **1.99** for the
dense path. Crossover at about 390 atoms.

The subsystem size is constant at 33 atoms across the whole range, which is the
point: the number of subsystems grows and their cost does not.

### Why the geometry matters more than the size

A subsystem is a core plus everything within the buffer radius. Along a chain
that is a constant handful of atoms; in a bulk solid it grows as the cube of the
radius, and at the default 10 Bohr in water it is over a hundred atoms.

Both are `O(N)` asymptotically — the subsystem stops growing once the system is
much larger than the buffer — but the constants differ by an order of magnitude,
and so does the crossover. Measured on three-dimensional water blocks:

| atoms | DC per iteration | dense per iteration |
|---:|---:|---:|
| 24 | 22.6 ms | 13.9 ms |
| 81 | 475 ms | 24.2 ms |
| 192 | 1624 ms | 198 ms |
| 375 | 4294 ms | 310 ms |

Divide-and-conquer is *slower* over that whole range, and the reason is visible
in the numbers rather than mysterious: at 375 atoms the buffer sphere still
reaches most of the box, so each "subsystem" is nearly the whole system and there
is nothing to decompose. The crossover in three dimensions is at a few thousand
atoms.

Reporting only the chain would have been reporting the case the method is good
at.

## Scaling orders removed in 0.2.1

Timings on a shared machine are noisy enough to hide a real change, so this round
targeted **complexity found by reading the code** rather than by profiling. Each row
below is an asymptotic factor removed, not a constant-factor tune. `N` is atoms,
`N_t` the translation-set size, `N_k` the k-mesh size, `n_ao` the AO count.

| where | was | now | what the factor was |
|---|---|---|---|
| `dc::density_support` | `O(N²)` memory | `O(N)` | a dense `n_ao × n_ao` seen-bitmap to deduplicate `O(N)` pairs |
| `dc` per-iteration `P_tot` | `O(N²)`/iter | `O(N)`/iter | adding zero to zero outside the density support |
| `dc::common_fermi` | `O(200·N·n_band·n_ao)` | `O(200·N·n_band)` | a µ-independent core-weighted norm recomputed on every bisection step |
| `dc::solve_subsystems` | rebuilt per iteration | built once | `partition_weights`, `aos`, `is_core`, `norb` are geometry-only |
| `dc` core membership | `O(\|core\|)` per lookup | `O(1)` | `Vec::contains` inside a per-region loop |
| `dfpt::CxBlocks::add` | `O(N_t)` per element | `O(1)` | a linear scan of the translation list, called from inside `n_ao²` loops |
| `dfpt::block_at` | `O(N_t)` per element | `O(1)` | the same, from inside the `O(norb⁴)` two-electron loops |
| `dfpt` 2nd-order contraction | `O(ndof²·N_k·N_t·n_ao²)` | `O(ndof²·N_t·n_ao²)` | `at_k` recomputed inside the inner loop; see below |
| `dfpt` response storage | `O(N³·N_k)` memory | `O(N_t·n_ao²)` | all `3N` per-`k` responses held until the end |
| `dfpt::full_translations` | `O(N_t²)` | `O(N_t)` | `contains` on a growing vector |
| `phonons_dfpt` over `N_q` | `N_q ×` setup | `1 ×` setup | the SCF, pair list, Fock rebuild and correction Hessian do not depend on `q` |
| `Pm6Parameters::standard` | per call | once per process | eight embedded CSVs, including the 855 kB D3 table, re-parsed on every energy |
| ASE energy+forces step | two SCF solves | one | a second `single_point` run only to fetch the dipole |

### The contraction identity

The largest of these came from an identity the code already had the pieces for.
`solve_one` builds the real-space back-transform of its response,
`Δp(T) = Σ_k w_k e^{−ikT} ΔP(k)`, because the two-electron kernel needs it; and
`bare[j].at_k(k)` is by definition `Σ_T Δh_j(T) e^{+ikT}`. So

```text
Σ_T Tr[Δh_j(T)† Δp_j'(T)]  =  Σ_k w_k Tr[Δh_j(k)† ΔP_j'(k)]
```

exactly, as long as both sides use the same translation set — which they do. The
right-hand side is what the second-order energy used to evaluate, with `at_k` called
inside the `j'` loop, so it performed `ndof² · N_k` Bloch transforms where `ndof · N_k`
would have sufficed. The left-hand side needs no transforms at all, drops the `N_k`
factor, and lets each perturbation's response be contracted and discarded instead of
retained — which is what removes the memory ceiling.

The six DFPT identities are unchanged by it, including the two that would catch an
error here: `q = 0` against the analytic k-point Hessian, and `q ∈ {0, ½}` against a
2× supercell's whole spectrum.

### Divide-and-conquer, measured

Same benchmark as the table further down, on this machine, after the changes above:

| atoms | 0.2.0 | 0.2.1 | DC vs dense, 0.2.0 | DC vs dense, 0.2.1 |
|---:|---:|---:|---:|---:|
| 98 | 70 ms | **15.7 ms** | 0.4× | **1.5×** |
| 194 | 145 ms | **33.1 ms** | 0.7× | **2.5×** |
| 386 | 316 ms | **71.0 ms** | 1.4× | **4.1×** |
| 770 | 604 ms | **152.9 ms** | — | — |
| 1538 | 1279 ms | **361.9 ms** | — | — |

The DC-versus-dense column is the honest comparison: both were measured in the same
run, so it does not depend on what else the machine was doing. **The crossover moved
from ~390 atoms to ~98.**

The fitted exponent went from 1.05 to 1.13, and that is not a regression — it is what
happens when the constant falls by 4× and the residual quadratic terms stop being
hidden by it. Removing `density_support`'s `O(N²)` allocation and the full-matrix
`P_tot` sum took it from 1.23 back to 1.13.

## Where the time goes, and what was done about it

### The density mixer was the whole remaining `O(N²)`

With subsystems at constant size and every other stage linear, divide-and-conquer
still scaled at 1.75. The mixer kept eight history vectors of the full dense
`N_AO²` density — over a gigabyte at 1500 atoms, and 2.7 s of a 7 s iteration.

Mixing only the density's **support** — the orbital pairs that share a subsystem,
`O(N)` of them — took the exponent to 1.22, and reusing the per-iteration
`N_AO²` scratch buffers took it to 1.05.

### Divide-and-conquer needs its own SCF accelerator

Plain damping needed 28–57 iterations against the dense path's 10–12. It cannot
use the `[F, P]` commutator the molecular SCF accelerates on: the divide-and-
conquer density is assembled from separate local diagonalisations and does not
commute with the global Fock matrix even at the fixed point.

What does go to zero is the fixed-point residual, so the Pulay mixer extrapolates
on that instead: **18–20 iterations, a 4.5× cut in total time**.

The mixer drops its oldest vectors when the fit goes singular rather than falling
back to damping. As an SCF converges the residuals become nearly parallel, so the
fit degenerates exactly when the extrapolation is most valuable; without the drop
it accelerates for two iterations and then crawls — which looks like a working
mixer until someone counts iterations.

### k-points are solved in parallel

Each `k` is an independent Bloch sum and complex diagonalisation; only the Fermi
search that follows needs them all, and that is `O(bands)`. The marginal cost per
k-point roughly halved.

| irreducible k-points | before | after |
|---:|---:|---:|
| 1 | 0.72 ms/iter | 0.80 ms/iter |
| 5 | 0.85 | 0.99 |
| 9 | 1.12 | 1.06 |
| 17 | 1.66 | 1.33 |

At one k-point the parallel version is marginally slower — thread overhead on a
tiny problem — and the gain grows with both the mesh and the system size, which
is the shape you want.

### The Hermitian eigensolver is now native (0.2.1)

The eigensolver behind that was paying for a real `2N × 2N` embedding standing in
for a native complex solver, because faer's complex API was believed unavailable
in the pinned 0.24. It is available. Removing the embedding:

| N | native | embedded | speedup |
|---:|---:|---:|---:|
| 32 | 0.60 ms | 1.65 ms | 2.75× |
| 64 | 3.92 | 6.84 | 1.74× |
| 128 | 15.5 | 31.4 | 2.02× |
| 256 | 48.2 | 232.6 | **4.82×** |

The gain grows with size, which is what matters: the embedding's extra cost is
the `2N`-cubed term, so it hurts most exactly where the eigensolve dominates.

The embedding is kept as `linalg::hermitian_eigen_embedded` — not dead code, but
the independent second implementation that
`the_native_and_embedded_hermitian_solvers_agree` checks the fast path against.
That check compares eigenvectors through the matrix they reconstruct rather than
element by element, because a degenerate pair may be rotated arbitrarily within
its own subspace and both answers are correct.

```bash
cargo test --release --lib hermitian_eigen_cost -- --ignored --nocapture
```

### The correction Hessian is still the slowest thing in the library

The 102-atom benchmark, **0.1.2 and 0.2.1 built and run on the same machine**:

| | 0.1.2 | 0.2.1 |
|---|---:|---:|
| bare PM6 Hessian | 5.15 s | **2.77 s** (1.86×) |
| PM6-D3H4 Hessian | 100.6 s | 95.8 s (1.05×) |

CHANGELOG 0.1.2 records 51 s for the D3H4 case. That number is **not reproducible
here** — 0.1.2's own source, rebuilt and measured on this machine, takes 100.6 s.
It was measured on faster hardware. Quoting it as a baseline would have made the
current code look like a 2× regression when it is a small improvement, which is
why the comparison above is against a rebuild rather than against the changelog.

Splitting by variant on the same benchmark: `Pm6` 2.8 s, `Pm6D3` ~95–130 s,
`Pm6D3H4` 95 s, `Pm6D3H4X` 93 s. **Dispersion is the whole cost**; H4 and X add
nothing measurable on top of it. (The spread on `Pm6D3` across runs is larger than
the difference between the three correction variants, so treat these as one
number, not four.)

The structure is `N²/2` atom pairs, each needing nine evaluations of the
correction energy with two coordinates seeded, and each evaluation walking the
whole neighbour topology — `O(N⁴)`, as CHANGELOG 0.1.2 already noted.

Three things were tried. What helped:

* **Sharing the neighbour lists by `Arc`** instead of copying two of them into a
  per-pair struct. That copying was `O(N³)` of memcpy for no benefit.

What did not, and is recorded so it is not tried again:

* **Restricting the dispersion list to pairs depending on both ends** of the atom
  pair is exact, and helps an *extended* system (34.4 → 28.3 s on a 104-atom
  alkane chain). On a **compact** molecule it does nothing: the influence set is
  built from the 40 Bohr coordination list, which on a 15 Å molecule is every
  atom, so nothing is filtered and the rebuild is pure overhead. It is now
  applied only when a one-off probe says it pays.
* **Filtering the short-range list** cannot be done at all without changing the
  answer. H4's scaling factors count shared valence from it, so dropping a
  neighbour changes a count rather than just a cost.
* **Seeding six variables at once** so one evaluation yields a whole `3 × 3`
  block looks like it would remove the factor of nine. It would not: a
  second-order dual's cost grows as the *square* of the seeded variable count, so
  one evaluation at ~9× the cost replaces nine at 1×. A wash.

**0.2.1 removed the factor of nine.** `Dual2` tracks three variables whatever is
seeded, and its cost does not depend on how many are non-constant — but the
off-diagonal loop seeded only two and read a single mixed partial, `h[0][1]`,
discarding the third slot on every one of the nine passes. Seeding two coordinates
of `a` and one of `b` yields **two** mixed partials per pass:

```text
pass 0..3:  (a_x, a_y, b_l)  ->  h[0][2] = d2/da_x db_l,  h[1][2] = d2/da_y db_l
pass 3:     (a_z, b_x, b_y)  ->  h[0][1] = d2/da_z db_x,  h[0][2] = d2/da_z db_y
pass 4:     (a_z, b_z,  - )  ->  h[0][1] = d2/da_z db_z
```

`ceil(9/2) = 5`, so the dominant term costs 1.8× less at identical per-evaluation
cost. This is **not** the "seed six variables at once" idea rejected above: that needs
a six-variable dual whose cost grows as the square of the seed count. Here the seed
count stays at three.

### Cutting the coordination list (0.2.1)

The block loop was already screened to `O(N·n_screen)` atom pairs by the 40 Bohr
coordination cutoff, but each block's five evaluations still walked the **whole**
coordination list — leaving a factor of `N` inside a loop that already ran `O(N)` times.

The apparent obstacle to cutting it is that `C6` is a nonlinear function of `CN`, so
every `CN` that is *used* has to keep its exact value and not merely its derivative;
truncating a neighbourhood changes the answer rather than the cost. What makes the cut
safe is narrower than that:

* only D3 reads this list — H4 and the halogen term do not;
* `d3_energy_g` reads the `CN` vector at exactly two places, `cn[pair.i]` and
  `cn[pair.j]`, for the pairs left in the **already filtered** dispersion list;
* every other atom's `CN` is computed and discarded.

So keeping the *complete* neighbourhoods of just the atoms that survive in the
dispersion list is exact — and bit-identical, since `coordination_numbers_g` is a plain
accumulation and a subsequence filter preserves both the terms and their order.

`tests/correction_hessian_filtering.rs` gates this against the unfiltered
automatic-differentiation path on a water chain long enough to turn the filtering on,
and separately pins that the chain *is* long enough, so the test cannot quietly stop
testing anything. Every computed element agrees to `0.0`.

The same test states the screen's own approximation as a number rather than asserting it
away: blocks beyond the 40 Bohr coordination screen are left at zero, and the largest
term that drops is `5.9e-10 eV/Bohr²` against the `1e-8 eV/Bohr²` tolerance this project
holds Hessians to.

### The `CN` chain rule, in closed form (0.2.2)

The dispersion Hessian is no longer differentiated automatically. `E = −Σ_P C6_P(CN_i,
CN_j) g_P(r_P)` expands into four terms — the direct radial one, two non-local
chain-rule couplings, and the coordination Hessian — and every piece is derived: the
logistic coordination weight through `r_cov/r`, the zero-damping functions, and the
Gaussian-weighted `C6` ratio with the quotient rule at both orders.

The two non-local terms are **matrix triple products**, `−Gᵀ K G` and `−(Sᵀ G + Gᵀ S)`
with `G[m, aα] = ∂CN_m/∂R_aα`. That detail is the difference between an optimisation and
a rewrite for its own sake: written as the nested loops they look like, they cost
`O(n_disp · n_cn²)` per atom, which on a compact molecule is `~10⁸` scattered block
updates and no faster than the automatic differentiation being replaced.

It also **removes an approximation**. Blocks beyond the 40 Bohr screen used to be left at
zero, worth about `6e-10 eV/Bohr²`; the closed form is assembled over the whole system,
and those blocks now agree with the unfiltered reference to `3e-24`.

### Where the time actually goes, measured properly

0.2.2 published a per-term breakdown here that was **partly measuring dead-code elimination**:
the benchmark discarded each result with `let _ = …`, and the optimizer is entitled to delete
work whose result is unused. Re-measured with `std::hint::black_box`:

| term | 0.2.2 published | actually | after 0.2.3 |
|---|---:|---:|---:|
| D3 dispersion | 2.6 ms | 7.3 ms | (closed form, not evaluated) |
| hbsimple | 11.4 ms | 14.0 ms | scattered per term |
| H4 | 9.5 ms | 11.8 ms | **3.6 ms** per energy evaluation |
| H–H repulsion | 0.42 ms | 0.52 ms | scattered per term |

The conclusion the wrong numbers were used for — that the hydrogen-bond terms dominate and
dispersion is a minority share — survives, and the work it directed was the right work. The
figures were still wrong. **Anything timed by discarding its result is timing the optimizer**;
`black_box` is not optional in a microbenchmark.

### `O(N_terms)` scattering (0.2.3)

The correction Hessian looped over `O(N²)` atom pairs, differentiating the entire correction
energy five times for each — `O(N²)` blocks × `O(N²)` terms, and the slowest path in the
library. Every classical term is few-body, so each is now differentiated over **its own atoms**
and scattered as `3 × 3` blocks.

Measured on the 102-atom benchmark, a 34-water cluster and so the worst case for the
hydrogen-bond terms:

| | 0.2.2 | 0.2.3 |
|---|---:|---:|
| PM6 Hessian | 2.6 s | 2.6 s |
| PM6-D3H4 Hessian | 30.2 s | **2.6 s** |
| ratio | 11.7× | **1.0×** |

The correction is no longer distinguishable from the Hessian it sits on.

It also **removed the distance screen**: the old loop skipped pairs beyond 40 Bohr, worth about
`6e-10 eV/Bohr²`, and there is now nothing to screen.

### The covalent-valence neighbourhood (0.2.3)

`cvalence_contribution_g` is identically zero beyond `1.6 × (covalent radii sum)` — about 1.55 Å
for O–H — but `cvalence_total_g` and the three H4 scaling factors iterated the **20 Bohr**
short-range list. On a water cluster that is ~100 neighbours of which 2 can contribute, walked
on every evaluation.

The term enumerator resolves the covalent neighbourhood once. Exact for the value and every
derivative, since what is dropped is identically zero. Back-to-back on the benchmark, one H4
energy evaluation went from **11.77 ms to 3.55 ms** — with the untouched terms unmoved either
side (dispersion 7.25 → 6.89 ms, hbsimple 14.0 → 12.3 ms, run-to-run noise), which is what makes
the comparison worth believing on a shared machine.

### What is left

A hand-derived closed form for the hydrogen-bond terms would buy a constant factor over the
per-term automatic differentiation, not a change of order — and would cost a large derivation
through three piecewise scaling factors. The D3 dispersion is closed form because a coefficient
times a damped power law is tractable to derive and check; H4 is a seven-factor product and is
not.

A covering design over each term's `3k` degrees of freedom would need roughly half the
evaluations the current five-per-`3×3`-block repacking uses. Not taken: the repacking is already
validated, and the correction Hessian is no longer where the time goes.

### The correction *gradient* had the same defect, three releases longer (0.2.4)

0.2.3 fixed the correction Hessian and left the gradient alone, which in hindsight is the
easier mistake to make: the Hessian was visibly the slowest thing in the library and the
gradient was not, so nobody looked at it. It had exactly the same shape.

`add_correction_gradient` seeded one atom and differentiated the **whole** correction energy,
once per atom — `N` evaluations of an `O(N_terms)` expression. With the dispersion list reaching
~94.9 Bohr, `N_terms` is `O(N²)` on a compact system, so the corrected gradient was `O(N³)`.
And unlike the Hessian, it runs on **every** optimisation step and every MD step.

The fix is the 0.2.3 fix, applied one order down:

| piece | before | after |
|---|---|---|
| H4, H–H, halogen, hbsimple | `N` × whole energy | `k` evaluations per `k`-atom term |
| D3 dispersion | `N` × whole energy | one closed-form pass over the two lists |

Dispersion needs the closed form rather than term scattering because it is not few-body: every
coordination number couples to every neighbour, so there is no small set of participants to
differentiate over. The chain rule is

```text
dE/dR_a = −Σ_P C6_P g′_P (∂r_P/∂R_a)  +  Σ_m λ_m (∂CN_m/∂R_a),
λ_m     = −Σ_{P ∋ m} g_P (∂C6_P/∂CN_m)
```

with `λ` folded per atom first, so the coordination list is walked once rather than once per
dispersion pair. It shares `d3_hessian_pieces`, the sign convention and the `λ` folding with the
dispersion **Hessian** — deliberately, because a separately derived first derivative would be a
second place for the sign of the coordination term to go wrong, and that term is invisible to
every internal identity: a wrong-signed `λ` still gives a translationally invariant gradient.

The old per-atom loop is kept under `cfg(test)` as the reference. The two agree to **2.3e-16
relative** on all three corrected variants.

## Parallelism (0.2.4)

The periodic stack contained no rayon at all before this release, and the molecular SCF's hot
loop was serial. Both are now parallel, and **every one of them is bit-identical to the serial
code it replaced**, which is the constraint that shaped how each was done.

| loop | split over | why it is still bit-identical |
|---|---|---|
| `fock.rs` two-centre | pairs, chunked | per-pair blocks collected in pair order, scattered serially |
| `gradient.rs`, `repulsion.rs`, `pbc/gradient.rs` | pairs | same pattern |
| `pbc/ewald.rs` real space | atoms | each atom's own accumulation order is preserved |
| `pbc/ewald.rs` reciprocal | `G`, then atoms | pass 2 seeds from the real-space totals, not from zero |
| `pbc/hessian.rs` skeleton projection | degrees of freedom | independent; `collect` restores the order |
| `pbc/dfpt.rs` `3N` response solves | perturbations | independent solves, merged in order |

The recurring device is **order-preserving collect plus serial scatter**, not a rayon `reduce`.
A parallel reduction associates the sum according to how the work happened to be scheduled, so
the result moves in its last bits between runs — and this library compares energies against
MOPAC to 1e-8 kcal/mol and ships a phonon path where a `HashMap` iteration order once cost
1798 cm⁻¹. Determinism is not a nicety here.

Two of these needed a specific care worth recording. `fock.rs` looks unparallelisable at first
because pairs collide on shared atom blocks; the way out is that the *contributions* are
independent even though the destinations are not. And the Ewald reciprocal pass has to seed its
per-atom accumulators with the values the real-space sum already left there, because
`(real + g₁) + g₂ + …` is not `real + (g₁ + g₂ + …)` — starting from zero would have moved the
forces in their last bits for no reason at all.

## Convergence, which is a cost too

Three iterations were converging linearly where a Krylov method was available. The repo
already contained a shape-independent Pulay mixer, written for divide-and-conquer and
documented as serving "the periodic path"; it was not wired into:

| solver | was | now |
|---|---|---|
| `pbc::kscf` k-point SCF | damped mixing only | Pulay over both spin channels as one vector |
| `pbc::hessian` periodic CPHF | damping 0.4, stalling at 200 iterations (residual `1.8e-10` against a `1e-10` tolerance) | converges |
| `pbc::dfpt` response | 135 iterations at mixing 0.5, against a default cap of 80 | **9** |

The last two are worth it specifically because those equations are **linear** —
`(1 − K)Δp = Δp_bare` — so Pulay on the residual is a Krylov method and converges in a
number of steps set by the spectrum of `K` rather than by `‖K‖ⁿ`. The fixed point is
unchanged: it is defined by the residual falling below the tolerance, not by the path
taken to reach it.

ADIIS would not help there and is not used: it models a nonlinear SCF energy over the
convex hull of previous densities, and a linear response equation has neither such a
functional nor a wrong stationary point to be steered away from. For the *k-point SCF*,
which is nonlinear, ADIIS→CDIIS remains a possible further step; what was missing there
was any DIIS at all.

**A speed-up that removed a safety net.** The k-point SCF's failure to converge on an
undersampled cell was, accidentally, the thing that stopped callers from using a
Γ-only mesh on a small cell. With the mixer it converges — on a 3 Å FH cell to
−3777.7 eV against a converged −485.2 eV. The sampling criterion is now checked
outright. Accelerating an SCF may change how fast it converges; it may not turn a loud
failure into a quiet wrong answer, and it is worth asking after any convergence
improvement what was relying on the failure.

## Bit-compatibility with 0.1.2, and what replaced it (0.2.4)

Through 0.2.3 this section said the molecular SCF and gradient enumerate all `N(N−1)/2`
pairs, and that truncating them would break bit-compatibility with 0.1.2 — an explicit
acceptance criterion at the time. **That criterion is retired in 0.2.4.** Retiring an
acceptance criterion is only defensible if something measurable takes its place, so the
rest of this section is what took its place, and it is deliberately specific about which
numbers moved and which did not.

### What did not change at all

Every arithmetic result in the molecular path. The 0.2.4 work on it is **representational**,
not numerical:

- `PairTwoElecG` stored `e1b: [[S; 9]; 9]` and `e2a: [[S; 9]; 9]` — 162 scalars, at a fixed
  `9 × 9` regardless of how many orbitals the atoms actually have, so an H–H pair carried
  162 stored zeros. In the s/p path those two blocks are **derived data**: every branch of
  `pair_two_electron_g` computes them as `w[pack(a,b)][0] · (−Z_j)` and
  `w[0][pack(c,d)] · (−Z_i)`. They are now computed at read time by the same expression, so
  the arithmetic is identical and the storage is gone. The MNDO-d path is the exception —
  there `e1b` comes from the d-multipole kernel and is genuinely independent of `w` — so it
  keeps them, right-sized to `n_i × n_i` rather than `9 × 9`.
- `w` was `Vec<Vec<S>>`: 11 heap allocations for an s/p pair and a pointer chase in
  `two_e`, which is the innermost expression of the Fock build. It is one flat `Vec<S>` with
  a stride.

Per s/p–s/p pair that is 262 stored scalars down to 100; per heavy–H pair 172 down to 10;
per H–H pair 163 down to 1. The pair list is still `O(N²)` — this reduces its constant, and
says so rather than claiming an order.

Because the arithmetic is untouched, the whole MOPAC oracle table in
[`scope.md`](scope.md) still passes at its original tolerances, and so does every
regression fixture. Bit-compatibility with 0.1.2 is *permitted* to break in 0.2.4; in the
molecular energy path it did not have to.

### What the accuracy contract is now

The criterion that replaces bit-compatibility is the one divide-and-conquer has always
used, applied to the whole library:

1. **An exact mode stays available and stays the default** for the molecular path. Nothing
   is truncated behind the caller's back, so any truncation error remains *measurable*
   against a reference this crate can still produce.
2. **Every truncation is named, has a knob, and has a measured error.** The periodic
   integral cutoff (`integral_cutoff`), the divide-and-conquer buffer and far-field
   multipole order, and the correction cutoffs are each swept to convergence in the tests
   rather than asserted.
3. **The MOPAC oracle table passes at stated tolerances**, not at bit-exactness — which is
   what makes it a physics check rather than a hash comparison.

### What is still not truncated, and why

Blanket screening of the molecular pair list — replacing a far pair's `10 × 10` block with
its single monopole `γ_AB` — is **not** in 0.2.4. The representation above is the half of
that change that carries no numerical risk; the screening itself changes every energy in
the library by a small amount, and shipping it would mean re-validating the entire oracle
set against a new set of tolerances chosen to accommodate it. The honest position is that
the groundwork is in (the accessors that would hide a screened representation from all 37
call sites now exist) and the truncation is not, rather than to ship a cutoff whose error
had been measured on one system.

Linear scaling in the molecular path remains divide-and-conquer, where truncation is opted
into and its error is measurable against the untruncated answer.
