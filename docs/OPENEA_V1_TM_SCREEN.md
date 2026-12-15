# OpenEA v1 - d-metal configuration screen (building block B2a, 2026-12-14)

**Goal:** no low-lying state of a transition-metal diatomic is lost.

Code:
- `tm_screen.py`: configurations, one SCF each, CCSD(T).
- `tm_screen_stage.py`: Route A stage, comparison with the candidates, EA widening.
- `state_funnel.py`: CASCI over the valence space. Used for light molecules and for the
  spin-coupled states of a configuration; not yet in the workflow.

Default on; `--no-tm-screen` switches it off.

## Why: three ways to lose a state, measured on FeO-

Literature for FeO-:
- Sakellaris 2011 (MRCI / RCCSD(T)): 6Sigma+, 4Delta and 6Delta lie within 0.12 eV, and theory
  puts 6Sigma+ lowest.
- Kim 2015 (experiment): X 4Delta, a 6Sigma+ at 0.117 eV.

| route | what happens | FeO- |
|---|---|---|
| Route A scout (C2v block SCF, real orbitals) | one irrep occupation holds several Lambda states; one SCF solution per occupation | 6Sigma+ never a candidate (merged with 6Delta, "relabelled") |
| EOM-CCSD from the selected state | misses near-degenerate states connected through the open shells | from 6Delta: second 6Delta component (0 eV) not found, lowest root 3.0 eV even with 12 roots; CCSD vs CCSD(T) move the quartet/sextet gap by 0.3 eV |
| CASCI over the valence space in one set of orbitals | eigenvalue problem, but no orbital relaxation between configurations | 3sigma^2 4Delta (CCSD(T) +0.07 eV) more than 5 eV up, not among the eight lowest 4Delta roots |

**Conclusion:**
- The list of valence configurations is finite.
- Each configuration converged with its own orbitals gives the complete set of
  single-configuration valence states.
- The SCF of a configuration can have several solutions (the MINAO and atomic guesses differ by
  4.6 eV for FeO- 6Delta). Hence the start from the free ion of that configuration, and the
  lowest of several starts where a reference is needed.

## Method (`tm_screen.screen`)

1. **Ionic model** (as Route B for the f elements).
   - The partner takes v electrons to its closed shell (O 2, F / H / Cl 1, N 3, ...).
   - The metal keeps [Ar] / [Kr] / [Xe]4f14.
   - n metal electrons occupy ns (m = 0) and (n-1)d (m = -2..2), 0-2 per orbital, high spin.
   - One pattern per mirror pair.
   - Counts: FeO 77, FeO- 68, VO- 50, NiO 50, ScO 4.
2. **SCF of each configuration.**
   - Free ion M^q+: (l, m)-blocked UHF in the molecule's metal basis.
   - Embedded into the molecule; the partner starts from its minimal-basis density.
   - Molecular axial UHF of the configuration's occupation per m, following the ion's valence
     orbitals (MOM).
   - Rescue chain: DIIS + MOM, then level shift 0.3 Eh + MOM (rescued NiO- 2Gamma), then
     square-gradient minimization.
   - A configuration that converges in none of them keeps its lowest end point as an approximate
     reference. Its energy agrees between the rescue variants to ~0.02 eV (NiO- 2Sigma+:
     +3.18 to +3.20 eV in four variants).
   - Configurations from different ions that converge to the same determinant (same label, SCF
     energy within 1e-6 Eh) are merged.
3. **CCSD(T) window.**
   - Axial CCSD(T) with Route A's valence frozen core, for every configuration within
     **4 eV** of the lowest SCF energy, including unconverged configurations on their approximate
     reference (flagged; the t1 guard max|t1| <= 0.5 rejects a broken reference).
   - NiO- 2Sigma+: accepted at max|t1| 0.44, +0.99 eV above 4Sigma-.
   - NiO- 4Pi (s2): rejected, max|t1| 0.97.
   - Correlation moves configurations by several eV: FeO- 3sigma^2 4Delta is +2.68 eV at UHF
     and +0.07 eV at CCSD(T).

## Stage (`tm_screen_stage.run_tm_screen_stage`)

1. **Screen per charge.** Run at the selected state's central distance and Stage-3 basis.
   Cached in `tm_screen/<role>.json`.
2. **States Route A did not have** (no Stage-3 candidate of that label):
   - gap relative to the screen state of the selected label;
   - interval +- (0.15 eV method / geometry allowance + first-order SO allowance: 0.10 eV for 3d,
     0.25 eV for 4d / 5d).
3. **EA widening.** A state whose interval reaches below zero can be the ground state of its
   charge.
   - EA_0 is shifted to the lowest such state and widened, as for the MR term gaps
     (`apply_screen_states`).
   - The corrections of the selected states (CV, SR, post-CCSD(T)) count as transfer
     uncertainty.
4. **States on an approximate reference** get 0.10 eV more allowance.
5. **Fail closed.** The verdict is blocked (`NEED_MORE_EVIDENCE_TM_SCREEN`) only by a configuration
   that meets all three conditions:
   - it lies within the SCF window;
   - it has no CCSD(T) energy at all;
   - it has no converged sibling of the same label within 0.3 eV, and its label is not a Route A
     candidate.
   - First version: FeO- (two 4Phi at SCF +3.5 eV) and NiO- (2Sigma+) were blocked by
     unconverged SCFs.
   - Correlation moves configurations by up to 3.2 eV (NiO 1Delta: SCF +3.46, CCSD(T) +0.27),
     so an energy bound on the SCF alone cannot clear them.

## FeO- at 1.68 A (def2-TZVPPD), vertical CCSD(T)

| state | UHF gap (eV) | CCSD(T) relative to 6Delta (eV) | Route A |
|---|---|---|---|
| 6Sigma+ | +0.08 | -0.17 | missing |
| 6Delta | 0 | 0 | selected |
| 4Delta (3sigma^2) | +2.68 | +0.07 | competitor (+0.006 at each R_e) |
| 4Pi | +0.98 | +0.58 | present |
| 6Pi | +0.79 | +0.88 | present (+0.835) |

The stage adds 6Sigma+ with -0.17 +- 0.25 eV.
- The anion can be 6Sigma+, so the EA rises by up to 0.42 eV at the upper end.
- The experimental ordering (4Delta) stays inside the interval.
- Cost: 71 min per charge (68 SCFs, 7 CCSD(T), 6 threads); with the 4 eV window about 1.5 h.

## Limits (stated in the record)

- **Not covered:**
  - Two d metals (`TWO_D_METALS`, building block B5).
  - Covalent partners outside the ionic model (C, B, Si, alkali: `PARTNER_X_NOT_IONIC`).
  - f elements (Route B).
- **Spin-coupled states of a configuration** (low-spin couplings of several open shells, e.g. a
  quartet of five open shells) are not single determinants. They are not enumerated yet; next
  step: `state_funnel` CASCI in the configuration's own orbitals.
- **Hund's rule** usually puts them above the high-spin state of the same configuration.
- **Charge-transfer configurations of another ionic model** (X with a hole) relax into the same
  determinants where they are lower; they are not enumerated separately.
