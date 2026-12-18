# OpenEA v1 - d-metal configuration screen (building block B2: B2a 2026-12-14, spin flip 2026-12-16)

**Goal:** no low-lying state of a transition-metal diatomic is lost.

Code:
- `tm_screen.py`: configurations, one SCF each, CCSD(T).
- `tm_screen_stage.py`: Route A stage, comparison with the candidates, EA widening.
- `axial/sf_eom.py`: spin-flip EOM-CCSD (CCpy `sfeomccsd`) on the axial Hamiltonian; the states
  of one spin less of each high-spin configuration.
- `state_funnel.py`: CASCI over the valence space. Used for light molecules; the screen uses its
  CAS Hamiltonian only for the spin-ladder diagnostic (`tm_screen.spin_ladder`).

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
   - ECP bases (def2: 28 / 46 / 60 core electrons) replace core shells: `closed_shells(core,
     n_ecp)` occupies only the explicit shells, and every occupation is checked against the
     molecule's electron count (`_check_electrons`). Without this AuO (Au ECP-60) asked for 88
     electrons in a 27-electron molecule; the SCF ended at +251 Eh and CCSD(T) crashed (exit 139).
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
4. **States of one spin less (spin flip, `_spin_flip_states`).** Steps 1-3 give the high-spin
   determinant of every configuration. A configuration with several open shells also has
   lower-spin couplings (e.g. FeO 7Sigma+ -> 5Sigma+ of the same occupation); they are not single
   determinants.
   - **Which parents:** every high-spin state (2S >= 2) with CCSD(T) within **1.0 eV** of the
     lowest CCSD(T) state of the screen. Hund's rule puts a lower-spin coupling above its
     high-spin parent, so a parent further up cannot give a ground state. Exception: a parent
     whose spin ladder (below) is non-Hund (some coupling below the high spin) gets the spin flip
     whatever its gap.
   - **SF-EOM-CCSD** from the parent's UHF (CCpy `sfeomccsd`, Route A's valence frozen core),
     6 roots. The guess is the SF-CIS of H-bar restricted to the parent's M_L (Delta m = 0
     between the flipped occupied and virtual orbital), so the roots keep Lambda.
   - **Spin of a root:** <S^2> of its singles with the UHF alpha / beta overlaps.
   - **Reference root:** the M_S = S - 1 component of the parent itself; the converged root with
     the largest overlap with S_-|Phi_0> (at least 0.5). Gap = omega(root) - omega(reference).
     Without a reference root the status is NO_REFERENCE_ROOT.
   - **Classes of roots** (`lower_spin_gaps`): `lower_spin` (multiplicity 2S - 1 within 0.5),
     `mixed` (between 2S - 1 and 2S + 1), `unconverged`, `unclear_spin` (singles weight < 0.5;
     double flips, not used).
   - **Memory:** estimated before the run (`sf_memory_mb`: 1.5 x (6 n^4 + 2 x subspace x
     dimension) x 8 bytes) and reserved at the production memory gate (`core_slot`). FeO / NiO /
     VO at def2-TZVPPD: 7.0-7.7 GB, 7-11 min per parent at 8 threads.
   - **CCpy quirk:** for sfeomccsd the driver sets `self.order` but builds R from
     `operator_params["order"]`, which the preceding CCSD left at 2. The flip order is one less
     than the R order, so R became a triples operator: 2.7 GB of zeros per vector for FeO-
     def2-TZVPPD, 378 GB in the Davidson subspace (a test run on 2026-12-16 that made the
     production memory watchdog kill 11 processes). `_fix_spin_flip_order` sets the order per
     method (sfeomccsd 1, sfeomcc23 2).
   - **Spin ladder (diagnostic only):** CASCI over the 2S natural orbitals closest to occupation
     1 (double occupation penalized), lowest energy per 2S' < 2S (`casci_ladder_ev`). It decides
     only whether a parent is non-Hund; its energies are not used.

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
5. **States of one spin less** (step 4 of the screen). Every `lower_spin`, `mixed` and
   `unconverged` root becomes a candidate:
   - energy = CCSD(T)(parent) - CCSD(T)(selected label) + SF gap;
   - label 2S - 1 with the parent's Lambda ("?" for Sigma: the +/- of a coupled state is not
     assigned);
   - interval +- (0.15 + SO allowance + **spin-flip allowance** 0.15 eV for 3d, 0.25 eV for
     4d / 5d); unconverged roots +0.10 eV;
   - Route A's candidate of the same label does not stand for it (another configuration); the
     match is only noted (`route_a_has_label`).
6. **Fail closed.** The verdict is blocked (`NEED_MORE_EVIDENCE_TM_SCREEN`) by:
   - a failed screen (`SCREEN_FAILED`, e.g. an exception in one charge);
   - a parent whose interval reaches below zero with a spin flip that did not complete, or whose
     spin ladder puts a double flip (2S - 4) lowest (not computed by SF-EOM-CCSD);
   - a configuration that meets all three conditions:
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

## Spin-flip allowance: triples study (theory only)

SF-EOM-CCSD lacks the triples of the gap. Measured as SF-EOMCC(2,3) - SF-EOMCCSD (CCpy) on the
lowest S - 1 root of the high-spin d^n s cations, def2-SVP (ECP for 4d / 5d), (n-1)s(n-1)p
correlated. Experiment is not used here.

| ion | parent | SF-EOMCCSD gap (eV) | SF-EOMCC(2,3) gap (eV) | triples effect (eV) |
|---|---|---|---|---|
| Sc+ | 3Delta | 0.347 | 0.311 | -0.037 |
| Ti+ | 4Phi | 0.585 | 0.578 | -0.007 |
| V+ | 5Phi | 0.776 | 0.773 | -0.004 |
| Cr+ | 6Delta | 0.893 | 0.893 | -0.000 |
| Mn+ | 7Sigma+ | 1.154 | 1.168 | +0.014 |
| Fe+ | 6Delta | 0.959 | 0.901 | -0.059 |
| Co+ | 5Phi | 0.329 | 0.212 | -0.117 |
| Ni+ | 4Phi | 0.569 | 0.587 | +0.017 |
| Cu+ | 3Delta | 0.319 | (reference root twice, singlet lost) | - |
| Y+ | 3Delta | 0.454 | 0.374 | -0.080 |
| Zr+ | 4Phi | 0.850 | 0.821 | -0.029 |
| Nb+ | 5Phi | 1.097 | 0.955 | -0.141 |
| Mo+ | 6Delta | 1.258 | 1.057 | -0.201 |
| Ru+ | 6Delta | -0.369 | -0.503 | -0.134 |
| Rh+ | 5Phi | -1.525 | -1.674 | -0.149 |
| Pd+ | 4Phi | 0.801 | 0.808 | +0.008 |
| Hf+ | 4Phi | 1.182 | 1.149 | -0.034 |
| Ta+ | 5Phi | 0.477 | 0.479 | +0.002 |
| W+ | 6Delta | 1.338 | 1.282 | -0.056 |
| Re+ | 7Sigma+ | 2.302 | 2.282 | -0.020 |
| Os+ | 6Delta | 1.408 | 1.202 | -0.207 |
| Ir+ | 5Phi | 0.581 | 0.397 | -0.184 |
| Pt+ | 4Phi | 1.202 | 1.185 | -0.017 |
| Au+ | 3Delta | 0.681 | 0.632 | -0.048 |

- Largest |effect|: 3d 0.117 eV (Co+), 4d 0.201 eV (Mo+), 5d 0.207 eV (Os+). Rounded up to the
  next 0.05 eV: **0.15 eV (3d), 0.25 eV (4d / 5d)** (`spin_flip_allowance_ev`,
  `heavy_spin_flip_allowance_ev`).
- The effect is mostly negative: SF-EOM-CCSD puts the lower spin too high, i.e. on the side
  where a state could be missed. The symmetric interval covers it.
- 5d (Hf+ - Au+, ECP-60, Davidson subspace 12 to fit 14 GB): all within 0.21 eV.
- Cu+: SF-EOMCC(2,3) converged the reference root twice and lost the singlet (also with 6 roots).
- Basis dependence (def2-SVP here, def2-TZVPPD in the screen) is not measured.
- Ru+ / Rh+ (and probably Fe+, Co+, Nb+, Mo+) have a d^(n+1) state in the same M_L sector as the
  lowest root; their effect is that of the s -> d spin flip.

## Validation against NIST atomic levels (not used to set anything)

Same-configuration exchange splittings (term averages, NIST ASD) where the lowest S - 1 root is
that coupling: the d^(n+1) states of Sc+-V+, Cr+, Ni+, Cu+, Y+, Zr+, Pd+ either lie above or have
no component in the parent's M_L sector.

| ion | NIST (eV) | SF-EOMCCSD - NIST | SF-EOMCC(2,3) - NIST |
|---|---|---|---|
| Sc+ 3d4s 3D -> 1D | 0.302 | +0.045 | +0.009 |
| Ti+ 3d2 4s 4F -> 2F | 0.565 | +0.020 | +0.013 |
| V+ 3d3 4s 5F -> 3F | 0.741 | +0.035 | +0.032 |
| Cr+ 3d4 4s 6D -> 4D | 0.936 | -0.043 | -0.043 |
| Mn+ 3d5 4s 7S -> 5S | 1.175 | -0.020 | -0.007 |
| Ni+ 3d8 4s 4F -> 2F | 0.597 | -0.028 | -0.010 |
| Cu+ 3d9 4s 3D -> 1D | 0.448 | -0.129 | - |
| Y+ 4d5s 3D -> 1D | 0.261 | +0.193 | +0.113 |
| Zr+ 4d2 5s 4F -> 2F | 0.670 | +0.180 | +0.151 |
| Pd+ 4d8 5s 4F -> 2F | 0.747 | +0.054 | +0.061 |

- SF-EOM-CCSD (def2-SVP) deviates by -0.13 to +0.19 eV, mean |dev| 0.075 eV. Every deviation
  lies inside the spin-flip interval of the stage (3d: 0.15 + 0.10 + 0.15 = 0.40 eV, 4d:
  0.15 + 0.25 + 0.25 = 0.65 eV); each is even smaller than the spin-flip allowance alone
  (largest: Cu+ 0.13 < 0.15 for 3d, Y+ 0.19 < 0.25 for 4d).
- Not compared: Fe+, Co+, Nb+, Mo+, Ru+, Rh+ (root identity with the d^(n+1) state unclear).
- The d^(n+1) roots reached by an s -> d spin flip need orbital relaxation between
  configurations and are probably less accurate. The screen does not depend on them: every
  d^(n+1) configuration is its own high-spin determinant with CCSD(T) in step 3.

## Spin flip on finished screens (FeO, NiO, VO from verify_v1, def2-TZVPPD)

Spin flip on the revision-2 screens and the new stage evaluation (3d allowance 0.15 eV):

| molecule | parents (n) | SF time | candidates that can be the ground state |
|---|---|---|---|
| FeO | 6 | 51 min | 5Sigma? +0.068 [-0.332, +0.468] from 7Sigma+ (+0.316); 5Sigma+ +0.122 (screen, as before) |
| FeO- | 5 | 52 min | 6Sigma+ -0.159 (screen, as before); 4Delta +0.083 [-0.317, +0.483] mixed root from 6Delta |
| NiO | 3 | 23 min | none |
| NiO- | 5 | 48 min | 2Pi +0.204 [-0.196, +0.604] from 4Pi (+0.645) |
| VO | 2 | 16 min | none |
| VO- | 3 | 24 min | none |

- All six evaluations CLEARED (no blocking spin flip, no non-Hund ladder below 1 eV).
- FeO 7Sigma+ -> 5Sigma: the lower-spin coupling lies 0.25 eV below its parent. The neutral
  interval reaches 0.33 eV below 5Delta, so the EA can be lower by that much.
- NiO- 2Pi: the anion interval reaches 0.20 eV below 4Sigma-; the EA can be higher by that much.
- Cost per molecule (both charges): 40 min (VO) to 1.7 h (FeO) at 8 threads, on top of the
  screen itself.

## Limits (stated in the record)

- **Not covered:**
  - Two d metals (`TWO_D_METALS`, building block B5).
  - Covalent partners outside the ionic model (C, B, Si, alkali: `PARTNER_X_NOT_IONIC`).
  - f elements (Route B).
- **States two or more spins below the parent** (2S - 4, double spin flip) are not computed.
  Hund's rule puts them above the S - 1 coupling; the spin ladder blocks where it says
  otherwise for a parent near the ground state.
- **Spin-flip parents more than 1.0 eV above the lowest state** are not flipped (Hund; the
  ladder catches non-Hund parents).
- **Charge-transfer configurations of another ionic model** (X with a hole) relax into the same
  determinants where they are lower; they are not enumerated separately.
