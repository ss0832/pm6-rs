# Divide and conquer

Linear-scaling PM6, for molecules and for periodic systems.

## What it does

The conventional SCF diagonalises one `N_AO × N_AO` Fock matrix, which is
`O(N³)`. Divide-and-conquer replaces it with many small diagonalisations: the
system is cut into **core** regions, each core is grown by a **buffer** of
surrounding atoms, the local Fock matrix of core ∪ buffer is diagonalised on its
own, and the global density is reassembled from the core parts.

That alone is not enough to be linear-scaling, and the reason is worth stating
because it is the part that is easy to miss. NDDO's two-electron integrals look
short ranged but are not — `(ss|ss)` approaches `e²/R` — so building the core
Hamiltonian and every Fock matrix still enumerates all `N(N−1)/2` pairs. Cutting
up the diagonalisation while leaving that in place gives a measured exponent
around 1.4, not 1. Both halves are needed:

| what | cost without | cost with |
|---|---|---|
| diagonalisation | `O(N³)` | `O(N)` — subsystems |
| Hamiltonian and Fock | `O(N²)` | `O(N)` — integral cutoff |
| long-range electrostatics | `O(N²)` | `O(N log N)` — multipole tree |
| partition and weights | `O(N²)` | `O(N)` — cell lists, sparse weights |

## The three approximations

Each has its own knob, and each converges to the exact answer independently.
They are tested one at a time, because sweeping them together would hide a
failure of one behind another.

### Buffer radius — `DcOptions::buffer_radius`

Controls the **density**. An orbital pair whose density-matrix element has not
decayed within the buffer is described by a subsystem that cannot see all of its
environment. Convergence for a cluster of eight waters, with the Hamiltonian
exact:

| buffer (Bohr) | largest subsystem | error vs full SCF |
|---:|---:|---:|
| 5 | 9 atoms | 2.9 × 10⁻¹ eV |
| 8 | 12 atoms | 2.5 × 10⁻⁴ eV |
| 12 | 18 atoms | 6.0 × 10⁻⁷ eV |
| 18 | 21 atoms | 4.7 × 10⁻⁹ eV |

The default is 10 Bohr (~5.3 Å).

### Integral cutoff — `DcOptions::integral_cutoff`

Controls the **Hamiltonian**. Beyond it a pair interacts through its monopole
only. Past ~30 Bohr the Klopman–Ohno screening has died to a part in 10⁵ and the
term between two charges really is a bare `1/R`. What is left out there is the interaction of a
charge with the dipole of an atom, `1/R²`: 1e-3 eV for an ion and one polar molecule.

Convergence for ten waters, far field summed directly:

| cutoff (Bohr) | error vs untruncated |
|---:|---:|
| 12 | −7.0 × 10⁻² eV |
| 20 | 1.5 × 10⁻³ eV |
| 32 | −3.0 × 10⁻⁴ eV |
| 80 | 0 (exactly) |

The last row is the important one: once the cutoff exceeds the system diameter
nothing is truncated, and the truncated formulation reproduces the untruncated
energy **exactly**, not approximately. The default is 30 Bohr.

### Far-field opening angle — `DcOptions::far_field_theta`

Controls the multipole tree that carries the monopole interaction beyond the
cutoff. `θ = 0` makes it exact direct summation at `O(N²)`; the default is 0.35.

The expansion keeps monopole, dipole **and** quadrupole terms, and is taken about
each node's geometric centre. Both choices differ from the usual gravitational
Barnes–Hut and for the same underlying reason: a box of a neutral molecular
system has near-zero total charge, so a charge-weighted centroid is
ill-conditioned and the monopole is not the leading term. Observed convergence is
~θ⁴, which is the rate that keeping the quadrupole should give.

## Correctness

`Σ_α D^α = 1`. The global density is `P = Σ_α D^α ∘ P^α`, with the weights 1 when
both atoms are in the same core, ½ when one is core and one is buffer, 0
otherwise — then **normalised by their own sum**.

The normalisation is not cosmetic. Atom `b` lies in the buffer of `a`'s subsystem
when it is within the buffer radius of *some* core atom of that subsystem, not
necessarily of `a` itself. So `b` can see `a`'s subsystem without `a` seeing
`b`'s, and such a pair collects one ½ instead of two — silently halving those
density elements. Under periodic boundary conditions the same issue appears in a
second form: for `T ≠ 0`, four distinct entry pairs map to one stored element,
because blocks exist only for `T ≥ 0` and a pair at `−T` is written transposed
into block `+T`. Normalising per `(a, b, T)` rather than per stored slot doubles
every image block.

**A common Fermi level.** Subsystems are diagonalised independently, so nothing
stops charge sloshing between them unless they share one chemical potential. `μ`
is found by bisection on the total electron count — the one global quantity that
survives the partitioning — and the electron count per cell then comes out exact
to 10⁻⁹.

## Scope

| | molecules | PBC Γ | PBC k-points |
|---|---|---|---|
| energy | yes | yes | yes |
| analytic gradient | yes | yes | yes |
| analytic stress | n/a | yes | yes |
| RHF | yes | yes | yes |
| UHF | yes | yes | yes |
| charged systems | yes | yes | yes |

**The system needs a gap.** All levels are filled from one Fermi energy, with a width of 0.05 eV
that is no temperature. Where a degenerate level is not full, as in OH, NO or an oxygen atom, that
would put a fraction of an electron into each of its orbitals, electron volts above the state of the
full SCF. Such a result is refused where the system is larger than one region, and so is a crystal whose regions have levels less than 2.5 eV
apart at the Fermi energy, as sodium or aluminium. **This does not catch every metal**: a finite
region has a gap where the crystal has none. An evenly spaced chain of H atoms passes with a gap of
9 eV, and its energy is 0.07 eV per atom too low. The band edges and the gap of a crystal are not reported, since
the levels of a subsystem at the edge of its buffer are not levels of the crystal.

The energy of a charged **1D** cell is relative to the transverse size of the cell, as on the
dense path; see [`pbc.md`](pbc.md#charged-cells).

## Divide-and-conquer under PBC replaces k-point sampling

This is worth being explicit about. A periodic SCF needs the real-space density
blocks `P^T`. Zone sampling gets them by diagonalising complex `F(k)` at many `k`
and back-transforming, at `O(N_k · N³)`. Divide-and-conquer cuts subsystems out
of atoms *and their periodic images* in real space, so every local matrix is real
and small and `P^T` falls straight out of the local eigenvectors — no `k`, no
complex arithmetic, no back-transform.

`run_pm6_dc_periodic` therefore takes a `KpointOptions` for its cutoffs and
electrostatics, but the mesh inside it is **not used to sample anything**. The
two routes agreeing is a test, not an assumption: on a four-unit HF chain the
real-space answer converges to the zone-sampled one to 8 × 10⁻⁹ eV.

## Measured scaling

Cost per SCF iteration, best of three runs. See
`tests/dc.rs::divide_and_conquer_scales_linearly`, which asserts the fitted
exponent. Run it with:

```bash
cargo test --release --test dc divide_and_conquer_scales -- --ignored --nocapture
```

The dense path is measured alongside as a control. If it does not come out
clearly super-linear the harness is measuring noise rather than cost, and the
divide-and-conquer exponent would mean nothing either — so that is asserted too.

### Alkane chains

| atoms | DC | dense | DC advantage |
|---:|---:|---:|---:|
| 98 | 15.7 ms | 24.3 ms | 1.5× |
| 194 | 33.1 ms | 82.6 ms | 2.5× |
| 386 | 71.0 ms | 291.0 ms | 4.1× |
| 770 | 152.9 ms | — | — |
| 1538 | 361.9 ms | — | — |

Fitted log-log exponent **1.13**, against **1.81** for the dense path. Crossover at
about **98** atoms. The subsystem stays at 33 atoms across the whole range, which is
the point: the number of subsystems grows and their cost does not.

Before 0.2.1 these read 70 / 145 / 316 / 604 / 1279 ms, with the crossover at ~390
atoms. The exponent was 1.05 then and is 1.13 now — which is not a regression but the
consequence of the constant falling by about 4×: with the subsystem work that much
cheaper, the residual quadratic terms stop being hidden by it. Removing the last two
(a dense `n_ao × n_ao` bitmap in `density_support`, and a full-matrix density sum per
iteration) took the exponent from 1.23 back to 1.13. `docs/performance.md` lists the
orders removed.

The DC-versus-dense column is the comparison to trust: both halves are measured in the
same run, so it does not depend on what else the machine was doing.

### Three-dimensional water, at roughly ice density

3.3 Å lattice, each molecule independently oriented.

| atoms | DC | dense |
|---:|---:|---:|
| 24 | 22.6 ms | 13.9 ms |
| 81 | 475 ms | 24.2 ms |
| 192 | 1624 ms | 198 ms |
| 375 | 4294 ms | 310 ms |

Divide-and-conquer is **slower over that entire range**, and the reason is in the
numbers rather than mysterious. A subsystem is a core plus everything inside the
buffer radius: along a chain that is a constant handful of atoms, but in a bulk
solid it grows as the cube of the radius, and at the default 10 Bohr in water it
is over a hundred atoms. At 375 atoms the buffer sphere still reaches most of the
box, so each "subsystem" is nearly the whole system and there is nothing to
decompose.

Both cases are `O(N)` asymptotically — the subsystem stops growing once the
system is much larger than the buffer — but the constants differ by an order of
magnitude, and so does the crossover: ~98 atoms for a chain, a few thousand for
bulk. **Pick the engine by geometry, not by atom count.**

Reporting only the chain would have been reporting the case the method is good
at.

## Usage

```rust
use pm6_rs::dc::{run_pm6_dc, DcOptions};
use pm6_rs::dc::gradient::dc_gradient;
use pm6_rs::dc::periodic::{run_pm6_dc_periodic, dc_periodic_gradient};

let dc = DcOptions {
    core_size: 8,
    buffer_radius: 12.0,
    ..DcOptions::default()
};
let r = run_pm6_dc(&molecule, &params, &options, &dc)?;
let g = dc_gradient(&molecule, &params, &options, &dc)?;
```

To check that speed has not been bought with error, compare against
`DcOptions::exact_hamiltonian()`, which switches off the integral cutoff and sums
the far field directly.
