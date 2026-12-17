# OpenEA v1 - reference-orbital sensitivity of CCSD(T) (building block B3, 2026-12-17)

**Goal:** for molecules with a d metal, the CCSD(T) EA must not hinge on the HF orbitals.

Code: `reference_orbitals_stage.py`; default on, `--no-reference-orbitals` switches it off.

## Why

- 3d diatomics often have a large T1 on the (RO)HF reference. CCSD(T) then depends on the
  orbitals it starts from.
- Fang et al. (JCTC 12, 3583 (2016); JCTC 13, 1057 (2017)): Kohn-Sham orbitals of a pure
  functional (PW91) or Brueckner orbitals cut T1 (CrH 0.130 -> 0.023, VO 0.048 -> 0.020) and
  fix the large-T1 cases (TiCl, VH, VCl, MnS, MnCl, FeH, FeCl, ZnH, ZnCl); closed shells barely
  change.
- Route A keeps its HF-based CCSD(T) (CBS and every correction layer use it). The second
  reference measures how much the EA depends on that choice.

## Method

For the selected neutral and anion, at each state's Stage-3 equilibrium distance and in the
Stage-3 basis (def2-TZVPPD), with Route A's valence frozen core:

1. **HF reference:** symmetry-block (RO)HF in the state's irrep occupation, seeded from its
   high-level checkpoint (the determinant Stage 3 used; SOSCF rescue as in the post-CC layer).
2. **KS reference:** (RO)KS PW91 in the same symmetry block and irrep occupation, seeded from
   that HF density.
3. **CCSD(T) on each determinant** (`ccsd_t_on_determinant`):
   - the determinant's orbitals go into an (U)HF object;
   - occupied and virtual blocks are canonicalized with the HF Fock matrix of that
     determinant (semicanonical for an open shell);
   - reference energy = HF energy of the determinant;
   - PySCF's CCSD and (T) include the f_ov (non-Brillouin) terms of a non-HF reference.
   - On the HF determinant this is exactly Stage 3's semicanonical ROHF-UCCSD(T)
     (CN cc-pVDZ: 1e-8 Eh).
4. **Result:** delta_ref = EA[CCSD(T) @ PW91] - EA[CCSD(T) @ HF]. The central EA_0 is
   unchanged; |delta_ref| widens the EA_0 interval on both sides (`apply_reference_orbitals`),
   and the binding status is re-evaluated.
5. **Fail closed:** if a KS or CC point fails, the verdict is blocked
   (`NEED_MORE_EVIDENCE_REFERENCE_ORBITALS`).
6. **Applies to:** molecules with a d metal (Sc-Zn, Y-Cd, Hf-Hg; `tm_screen.d_row`). Light
   molecules with MR character (C2) are covered by the post-CCSD(T) layer (CCSDT(Q)).

## First results (verify_v1 states, def2-TZVPPD, single-basis CCSD(T))

| molecule | EA @HF (eV) | EA @PW91 (eV) | delta_ref (eV) | T1 neutral HF -> PW91 | T1 anion HF -> PW91 | time per state |
|---|---|---|---|---|---|---|
| VO | 1.081 | 1.098 | +0.017 | 0.090 -> 0.065 | 0.097 -> 0.078 | 2-3 min |
| FeO | 1.274 | 1.297 | +0.023 | 0.149 -> 0.062 | 0.086 -> 0.089 | 3 min |
| NiO | 1.215 | 1.319 | +0.104 | 0.180 -> 0.040 | 0.131 -> 0.049 | 3-4 min |
| CuO | 1.533 | 1.450 | -0.083 | 0.066 -> 0.066 | 0.052 -> 0.018 | 1-2 min |
| ScO | 1.329 | 1.251 | -0.078 | 0.055 -> 0.055 | 0.036 -> 0.038 | 1-2 min |
| Ag2 | 0.793 | 0.845 | +0.051 | 0.016 -> 0.023 | 0.040 -> 0.042 | 2-4 min |

- Where HF T1 is large (NiO 0.18, FeO 0.15), PW91 brings it to 0.04-0.06, as in Fang 2017.
- delta_ref reaches 0.10 eV (NiO): the HF-based EA is not reference-independent at that level.
- Two-electron check (H2, singlet and triplet): CCSD on the KS determinant equals CCSD on the
  HF determinant to 1e-9 Eh, so the non-Brillouin terms are handled correctly.
- Effect on finished verify_v1 intervals (validation only, measured values not used here):
  CuO EA_0 1.804 [1.712, 1.896] -> [1.629, 1.979] (exp. 1.777); ScO 1.340 [1.277, 1.403] ->
  [1.199, 1.481] (exp. 1.350). Both measured values lay inside before and stay inside.
  VO (1.229), FeO (1.495), NiO (1.455), Ag2 (1.023): final EA_0 pending.

## Limits

- Brueckner orbitals (the other fix in Fang 2016) are not computed.
- One functional (PW91, as in Fang 2017); the spread over functionals is not measured.
- Competitor states are not recomputed on KS orbitals; only the selected neutral and anion.
