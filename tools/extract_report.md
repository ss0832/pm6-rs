# PM6 parameter extraction report

Source: MOPAC v23.2.5 (https://github.com/openmopac/mopac), license Apache-2.0.
Extraction script: `tools/extract_pm6_params.py`, run with Python 3.14.0.

## Parsed value counts per array

| array | count |
|---|---|
| uss6 | 72 |
| upp6 | 70 |
| udd6 | 37 |
| zs6 | 73 |
| zp6 | 70 |
| zd6 | 37 |
| betas6 | 73 |
| betap6 | 70 |
| betad6 | 37 |
| gss6 | 75 |
| gsp6 | 70 |
| gpp6 | 70 |
| gp26 | 70 |
| hsp6 | 70 |
| polvo6 | 11 |
| poc_6 | 6 |
| zsn6 | 37 |
| zpn6 | 37 |
| zdn6 | 37 |
| f0sd6 | 28 |
| g2sd6 | 28 |
| alp6 | 14 |
| cpe_zet6 | 4 |
| cpe_z06 | 4 |
| cpe_b6 | 4 |
| cpe_xlo6 | 4 |
| cpe_xhi6 | 4 |
| gues61 | 22 |
| gues62 | 22 |
| gues63 | 19 |
| v_par6 | 7 |
| gss6sp | 15 |
| alp6sp | 15 |
| gues6sp1 | 30 |
| gues6sp2 | 30 |
| gues6sp3 | 30 |
| alpb | 933 |
| xfac | 933 |
| ios | 107 |
| iop | 107 |
| iod | 107 |
| ndelec | 107 |
| main_group | 107 |
| ams | 107 |
| npq_s | 107 |
| npq_p | 107 |
| npq_d | 107 |
| eheat | 91 |

Self-check: every file was parsed via two independent regex paths and the two result sets were compared key-by-key and value-by-value (script raises on any mismatch). List-style data statements (`N*x` repeats, `&` continuations) were expanded by two independent tokenizers and compared element-wise; each list length was verified against the declared dimension (107).

## Elements with PM6 parameters

75 elements have at least one nonzero value among uss..hsp and appear in `pm6_parameters.csv`:

1(H), 2(He), 3(Li), 4(Be), 5(B), 6(C), 7(N), 8(O), 9(F), 10(Ne), 11(Na), 12(Mg), 13(Al), 14(Si), 15(P), 16(S), 17(Cl), 18(Ar), 19(K), 20(Ca), 21(Sc), 22(Ti), 23(V), 24(Cr), 25(Mn), 26(Fe), 27(Co), 28(Ni), 29(Cu), 30(Zn), 31(Ga), 32(Ge), 33(As), 34(Se), 35(Br), 36(Kr), 37(Rb), 38(Sr), 39(Y), 40(Zr), 41(Nb), 42(Mo), 43(Tc), 44(Ru), 45(Rh), 46(Pd), 47(Ag), 48(Cd), 49(In), 50(Sn), 51(Sb), 52(Te), 53(I), 54(Xe), 55(Cs), 56(Ba), 57(La), 71(Lu), 72(Hf), 73(Ta), 74(W), 75(Re), 76(Os), 77(Ir), 78(Pt), 79(Au), 80(Hg), 81(Tl), 82(Pb), 83(Bi), 85(At), 87(Fr), 90(Th), 98(Mi), 102(Cb)

## Elements with d orbitals (zd6 nonzero): 37

13(Al), 14(Si), 15(P), 16(S), 17(Cl), 21(Sc), 22(Ti), 23(V), 24(Cr), 25(Mn), 26(Fe), 27(Co), 28(Ni), 29(Cu), 33(As), 35(Br), 39(Y), 40(Zr), 41(Nb), 42(Mo), 43(Tc), 44(Ru), 45(Rh), 46(Pd), 47(Ag), 51(Sb), 53(I), 57(La), 71(Lu), 72(Hf), 73(Ta), 74(W), 75(Re), 76(Os), 77(Ir), 78(Pt), 79(Au)

## Pairwise core-core parameters

933 (zi,zj) pairs, each with both alpb and xfac (zi >= zj as stored; MOPAC symmetrizes at runtime).

## Sparkles

Lanthanide 3+ sparkles for Z=57..71 (15 elements): gss6sp, alp6sp and two Gaussians gues6sp1/2/3(z,1..2).

## Spot checks (Fortran source line vs CSV value)

| quantity | source line | CSV value |
|---|---|---|
| uss6(1) | `src/models/parameters_for_PM6_C.F90:26`: `data     uss6(  1)/       -11.246958D0/` | -11.246958 |
| betas6(1) | `src/models/parameters_for_PM6_C.F90:27`: `data   betas6(  1)/        -8.352984D0/` | -8.352984 |
| zs6(1) | `src/models/parameters_for_PM6_C.F90:28`: `data      zs6(  1)/         1.268641D0/` | 1.268641 |
| gss6(1) | `src/models/parameters_for_PM6_C.F90:29`: `data     gss6(  1)/        14.448686D0/` | 14.448686 |
| gues61(1,1) | `src/models/parameters_for_PM6_C.F90:36`: `data gues61(  1,1)/         0.024184D0/` | 0.024184 |
| uss6(6) | `src/models/parameters_for_PM6_C.F90:101`: `data     uss6(  6)/       -51.089653D0/` | -51.089653 |
| zd6(22) Ti | `src/models/parameters_for_PM6_C.F90:433`: `data      zd6( 22)/         1.418280D0/` | 1.418280 |
| f0sd6(26) Fe | `src/models/parameters_for_PM6_C.F90:531`: `data    f0sd6( 26)/         9.300165D0/` | 9.300165 |
| v_par6(1) | `src/models/parameters_for_PM6_C.F90:1449`: `data   v_par6(1)/    9.278465d0/  ! Used in ccrep for scalar correction of C-C triple bonds.` | 9.278465 |
| alpb(1,1) | `src/models/parameters_for_PM6_C.F90:1462`: `alpb( 1, 1) =     3.540942d0 !    Hydrogen -     Hydrogen` | 3.540942 |
| xfac(1,1) | `src/models/parameters_for_PM6_C.F90:1463`: `xfac( 1, 1) =     2.243587d0 !    Hydrogen -     Hydrogen` | 2.243587 |
| alpb(5,1) | `src/models/parameters_for_PM6_C.F90:1486`: `alpb( 5, 1) =     2.615231d0 !       Boron -     Hydrogen` | 2.615231 |
| gss6sp(57) La | `src/models/parameters_for_PM6_Sparkles_C.F90:23`: `data     gss6sp( 57)/        55.7614959637D0/` | 55.7614959637 |
| eheat(1) | `src/models/parameters_C.F90:224`: `data eheat(1) / 52.102d0 /` | 52.102 |
| ams(1) | `src/models/parameters_C.F90:331`: `data ams / 1.00790d0, ...` | 1.00790 |
| ios(24) Cr | `src/models/parameters_C.F90:108`: `data ios ... (row K-Kr: '1, 2, 2, 2, 2, 1, 2, ...' -> Cr=1)` | 1 |

## Anomalies and notes

- `tore` has no `data` statement anywhere in the source; MOPAC computes `tore = ios + iop + iod` (src/run_mopac.F90:129 and src/interface/mopac_api_initialize.F90:118). `element_data.csv` emits that derived value.
- switch.F90 `fractional_metal_ion` unconditionally overrides `tore(85) = -0.5` and `tore(87) = +0.5` at runtime (pseudo-halide / pseudo-alkali ions for transition metal work). The CSV keeps the base derived values (85 -> 7, 87 -> 1); apply the override in code if needed.
- `eheat` has no data statements for Z=84, 85, 87-89, 91-101; those rows are emitted as 0.
- v_par6 only has data statements for indices 1, 2, 7, 8, 9, 10, 11; all other indices are emitted as 0 (uninitialised in the Fortran module; static storage zero-fills them in practice).
- Element 98 in parameters_for_PM6_C.F90 is 'Mithril' (MOPAC internal test element, uss6/betas6/zs6/gss6 present) and element 102 is the capped bond 'Cb' with betas6 = -9999999.0. Elements 100/101/103-106 are sparkles with only alp6 = 1.5; none of these appear in pm6_parameters.csv unless they have a nonzero uss..hsp entry (98 and 102 do, sparkles do not).
- ios contains negative occupancies for the charged pseudo-elements (Z=101 '-3' -> -3, 105 '--' -> -2, 106 '-' -> -1), which propagate into the derived tore.
- ams(98) = 0.00005 (Mithril) and ams(102) = 1.0079 (capped bond) are intentional in the source.
- polvo6 and the CPE_* arrays were parsed (see counts) but are outside the requested pm6_parameters.csv schema and are not emitted.
- Z=97..107 symbols use MOPAC's elemts_C.F90 labels: Bk, Mi, XX, +3, -3, Cb, ++, +, --, -, Tv. Note MOPAC's cap_elemnt array disagrees at Z=98 ('CF' vs 'Mi'); the primary `elemnt` array was used.
- THIRD_PARTY_NOTICES.md is referenced by the CSV provenance headers as the canonical license notice location for these extracted constants.
