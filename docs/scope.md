# pm6-rs — scope

Canonical capability list for pm6-rs. The oracle for every numeric claim is
**MOPAC v23.2.5** (openmopac/mopac, Apache-2.0); PM6 parameters are extracted
from the same release (`tools/extract_pm6_params.py`).

## In scope

- **PM6 Hamiltonian** (Stewart 2007), non-periodic (molecular).
- **SCF**: RHF (closed shell) and UHF (open shell / radicals), automatic choice
  from charge & multiplicity; SAD initial guess; A-DIIS → CDIIS acceleration.
- **Energies**: total electronic + PM6 core-core repulsion, heats of formation.
- **Analytic nuclear gradient** via forward-mode dual numbers through the
  integral kernels (Hellmann–Feynman; NDDO uses an orthonormal AO basis, so
  there is no Pulay term).
- **Analytic Hessian** via hyper-dual skeleton + coupled-perturbed SCF
  (CPHF/UCPHF) in the occupied–virtual MO subspace; harmonic frequencies.
- **L-BFGS geometry optimization** on the analytic gradient.
- **Properties**: Mulliken charges, dipole, HOMO/LUMO.
- **Elements**: all PM6-parametrized elements. s/p elements are fully validated;
  d-orbital elements (Al, Si, P, S, Cl, Sc–Cu, As, Br, Y–Ag, Sb, I, La, Lu,
  Hf–Au) use the one-center spd Slater–Condon integrals and the MNDO-d
  two-center multipole model. Lanthanide **sparkles** are supported as
  parametrized point cores.
- **Derived methods**: PM6-D3, PM6-D3H4, PM6-D3H4X (composable D3 dispersion,
  H4 hydrogen-bond, X halogen-bond corrections), all classical post-SCF terms.
- **APIs**: Rust (native, atomic units), Python-native (atomic units), ASE
  calculator (eV/Å), and a CLI.

## Out of scope

- **Periodic boundary conditions** — PM6 is a molecular method here.
- Other Hamiltonians (AM1, PM3, PM7, MNDO).
- AM1-BCC charges / antechamber typing.

## Validation status (vs MOPAC v23.2.5)

| System | Quantity | Agreement |
|---|---|---|
| H₂O, CH₄, NH₃, H₂CO, ethanol | ΔH_f | ≤ 2e-7 kcal/mol |
| H₂O | Mulliken charges / dipole | ≤ 6e-6 e / ≤ 2e-5 D |
| CH₃· (UHF doublet) | ΔH_f | ≤ 1.4e-7 kcal/mol |
| H₂O | analytic gradient | ≤ 0.003 kcal/mol/Å vs MOPAC; ≤ 1e-4 eV/Bohr vs FD |
| H₂O | L-BFGS optimized ΔH_f | ≤ 1.2e-6 kcal/mol |
| H₂O | harmonic frequencies | ≤ 0.1 cm⁻¹ |
| H₂S, PH₃, SiH₄ (hypervalent d) | ΔH_f | ≤ 2e-4 kcal/mol |
| HCl (Cl d) | ΔH_f | ≤ 1e-8 kcal/mol |
| TiCl₄ (transition metal, d–d) | ΔH_f | ≤ 2e-5 kcal/mol |
| H₂S | analytic d-gradient | matches MOPAC & FD; frequencies ≤ 1 cm⁻¹ |

d-orbital energies and analytic gradients are validated across hypervalent
main-group, halogens and transition metals (oracle molecules frozen in
`tools/oracle/molecules/`).

**Approximate (implemented, not yet bit-exact):** lanthanide sparkles
(~10 kcal/mol/molecule; 0-orbital cores with oracle-derived ΔH_f), and the
D3/H4/X corrections (D3 ≈ 0.25 kcal/mol; full PM6-D3H4 parity pending).

## Units at the boundary

- **Internal**: eV, Bohr, MOPAC 2018-CODATA model constants
  (`ev = 27.211386245988`, `a0 = 0.529177210903`), `src/constants.rs`.
- **Rust / Python-native**: Hartree, Bohr; ΔH_f additionally in kcal/mol.
- **ASE**: eV, Å (PM6 is natively eV — exact, no round-trip).
