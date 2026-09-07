# Third-Party Notices

`pm6-rs` is licensed under GPL-3.0-or-later (see `LICENSE`). This file
records the provenance of every scientific parameter set and every ported
algorithm, and the licenses of the upstream projects they come from.

Each upstream also has its own directory under `third_party/`, holding its
license text **and** a `NOTICE` naming the specific files here that came from
it. `third_party/README.md` is the index. This file organises the same material
by what it *is* — parameters, algorithms, corrections — where the notices
organise it by where it came from; between them, every borrowed line should be
traceable in either direction.

| upstream | license | notice |
|---|---|---|
| MOPAC v23.2.5 | Apache-2.0 | `third_party/mopac/NOTICE` |
| PySEQM | BSD-3-Clause | `third_party/pyseqm/NOTICE` |
| `dftd3` (via MOPAC) | see notice | `third_party/dftd3/NOTICE` |
| `h_bonds4` (via MOPAC) | see notice | `third_party/h_bonds4/NOTICE` |
| Rust dependency crates | MIT / Apache-2.0 / BSD-2-Clause / Unlicense / Zlib | `third_party/rust-crates/NOTICE` |

The first four rows are scientific upstreams — parameters and algorithms. The last
is a *linking* obligation and is described in section 6.

## 1. PM6 model parameters (primary scientific sources)

The per-element parameters (`U_ss, U_pp, U_dd, ζ_s, ζ_p, ζ_d, β_s, β_p, β_d,
G_ss, G_sp, G_pp, G_p2, H_sp, ζ_sn, ζ_pn, ζ_dn, F0sd, G2sd`, the per-element
core-core Gaussians), the ~500 diatomic core-core pairs (`α_AB`, `x_AB`), the
lanthanide sparkle parameters, and the global parameter vector are published
scientific constants, not the creation of this project. Primary literature:

- J. J. P. Stewart, "Optimization of parameters for semiempirical methods V:
  Modification of NDDO approximations and application to 70 elements",
  *J. Mol. Model.* **13**, 1173–1213 (2007). (PM6)
- W. Thiel and A. A. Voityuk, "Extension of MNDO to d orbitals: parameters
  and results for the second-row elements and for the zinc group",
  *J. Phys. Chem.* **100**, 616 (1996), and *Theor. Chim. Acta* **81**, 391
  (1992). (MNDO-d spd-multipole NDDO formalism used by PM6)
- J. J. P. Stewart et al. — lanthanide sparkle parameterizations distributed
  with MOPAC (`parameters_for_PM6_Sparkles_C.F90`: `gss`, `alpha`, Gaussians).
  The sparkle heat-of-formation offset (the gaseous Ln³⁺ ΔH_f, = atomic ΔH_f +
  the first three ionization energies) is **not** in that file; pm6-rs derives
  it per element from isolated-Ln³⁺ MOPAC v23.2.5 reference runs
  (`sparkle_eheat_kcal` in `src/params.rs`), which is disclosed there as an
  oracle-derived value rather than a directly-extracted parameter.

## 2. MOPAC (Apache-2.0) — parameter tables and reference algorithms

The machine-readable tables under `src/data/` were extracted by
`tools/extract_pm6_params.py` from the open-source MOPAC v23.2.5 release:

- Repository: https://github.com/openmopac/mopac (tag `v23.2.5`)
- License: Apache License 2.0, retained at `third_party/mopac/LICENSE`.
- Copyright: **Molecular Orbital PACkage (MOPAC), Copyright 2021 Virginia
  Polytechnic Institute and State University** — the notice carried by every
  MOPAC source file drawn on below, retained under Apache-2.0 §4(c) and
  reproduced in full at `third_party/mopac/NOTICE`.
- Citation: J. E. Moussa, J. J. P. Stewart, "MOPAC: An open-source semiempirical
  molecular orbital program", *J. Open Source Softw.* **11**(119), 8025 (2026),
  doi:10.21105/joss.08025.
- Source files: `src/models/parameters_for_PM6_C.F90` (element + diatomic
  parameters, global vector), `src/models/parameters_for_PM6_Sparkles_C.F90`
  (sparkles), `src/models/parameters_C.F90` (shell occupancies, principal
  quantum numbers, atomic ΔH_f, masses, core charges), `src/conref_C.F90`
  (2018-CODATA fundamental constants used by `src/constants.rs`).

Algorithms ported (reimplemented in Rust from the Fortran reference, with
per-module doc-comment attribution):

- Derived NDDO multipole quantities (`calpar.F90`, MNDO-d `ddpo`/`poij`
  machinery) → `src/params.rs`
- One-center spd two-electron integrals (`inighd` + Slater–Condon radial
  integrals) → `src/onecenter.rs` (d milestone)
- Two-center spd multipole integrals and rotations (`repp`/`reppd`-family,
  `rotate.F90`) → `src/integrals*.rs`, `src/rotations.rs`
- PM6 pairwise core-core repulsion incl. special cases (`rotate.F90`,
  `ccrep.F90`) → `src/repulsion.rs`
- D3/H4/X post-SCF corrections (`corrections/dftd3.F90`, `H_bonds4.F90`,
  `disp_DnX.F90`) → `src/corrections/` (corrections milestone)

Apache-2.0 is a GPL-3.0-compatible license: this crate may incorporate and
redistribute the above under GPL-3.0-or-later while retaining the upstream
license text and this notice.

## 3. sp two-center integral closed forms: PySEQM (BSD-3-Clause)

The closed-form expressions for the s/p-block two-center (Dewar–Sabelli–Klopman
multipole) integrals in `src/integrals.rs` follow those used by PySEQM.

- PySEQM: https://github.com/lanl/PYSEQM — G. Zhou et al., *J. Chem. Theory
  Comput.* **16**, 4951 (2020). BSD 3-Clause, © 2020 Triad National Security,
  LLC. License retained at `third_party/pyseqm/LICENSE`.

## 4. D3 dispersion and H4/X hydrogen/halogen-bond corrections

- **D3**: S. Grimme, J. Antony, S. Ehrlich, H. Krieg, *J. Chem. Phys.* **132**,
  154104 (2010). The C6 reference table (`src/data/d3_c6_reference.csv`), the
  cutoff radii (`src/data/d3_r0ab.csv`) and the per-element `r2r4`/`rcov`
  (`src/data/d3_radii.csv`) are extracted by `tools/extract_d3_data.py` from
  MOPAC's `corrections/{copyc6,dftd3,dftd3_bits}.F90` (derived from the `dftd3`
  library and adapted with the permission of S. Grimme, per MOPAC's
  `corrections/README.md`). Provenance note: `third_party/dftd3/NOTICE`.
  Implemented in `src/corrections/d3.rs`.
- **H4**: J. Řezáč, P. Hobza, "Advanced Corrections of Hydrogen Bonding and
  Dispersion for Semiempirical Quantum Mechanical Methods", *J. Chem. Theory
  Comput.* **8**, 141 (2012). Ported from MOPAC `H_bonds4.F90` (derived from
  Řezáč's `h_bonds4` library) into `src/corrections/h4.rs`. Provenance note:
  `third_party/h_bonds4/NOTICE`.
- **X (halogen)**: J. Řezáč, P. Hobza, *Chem. Phys. Lett.* **506**, 286 (2011).
  Parameters ported from MOPAC `disp_DnX.F90` into `src/corrections/hx.rs`.

## 5. Rust dependency crates (statically linked)

Everything above concerns *science* — parameters, closed forms, correction models.
This section concerns *linking*, which is a separate obligation and was met by
nothing at all before 0.2.6.

`pm6-rs` builds `pm6_rs_cli` and the `_native` extension module as statically
linked artefacts: `faer` (dense linear algebra), `rayon` (parallelism), `pyo3`
(the Python binding), `libm`, and the ~120 crates those pull in transitively are
compiled *into* the binary that ships in the wheel and in the release archive.
They are MIT, Apache-2.0, BSD-2-Clause, Unlicense or Zlib — all permissive, none
copyleft, none GPL-incompatible — but MIT requires its copyright notice and
permission notice to accompany "the Software or any substantial portion of the
Software", and a static link is exactly that. Apache-2.0 §4 makes the same demand
of a redistribution "in Object form".

- Index, with each crate's version, SPDX expression and whether it is linked at
  runtime, used only at build time, or used only by the tests:
  `third_party/rust-crates/NOTICE`
- The verbatim texts, deduplicated by exact content so that every distinct
  copyright line survives: `third_party/rust-crates/LICENSES.txt`

Both are generated by `tools/collect_rust_notices.py` from `cargo metadata` and
the crate sources cargo itself vendored — not transcribed, so they cannot drift
from what is actually linked. `python tools/collect_rust_notices.py --check`
fails if they are stale, and `tests/attribution.rs` asserts that every package in
`Cargo.lock` appears in the index.

## 6. Note on parameter copyrightability and GPL compatibility

The numeric parameter values themselves are published scientific facts and
are not subject to copyright; the extraction tooling, file formats, and all
Rust code in this crate are original work licensed GPL-3.0-or-later.
Apache-2.0 (MOPAC) and BSD-3-Clause (PySEQM) materials are one-way
compatible with GPL-3.0-or-later; their license texts are retained under
`third_party/`.
