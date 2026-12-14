# OpenEA v1 - two-component spin-orbit increment at CC level (building block B1, 2026-12-14)

Route A molecules with an atom beyond Kr (`spin_orbit_multistate.applies`) get their spin-orbit
increment from a two-component (2c) coupled-cluster calculation instead of SO-XMS-CASPT2:

    Delta_SO(state) = E_CCSD(T)[h_X2CAMF] - E_CCSD(T)[scalar part of h_X2CAMF]
    Delta_EA_SO     = Delta_SO(neutral) - Delta_SO(anion)

Code: `spin_orbit_2c.py` (per state), `axial/amf.py` (X2CAMF Hamiltonian), `axial/soc.py`
(Omega-blocked GHF, Kramers-averaged GHF, GCCSD(T)), `spin_orbit_stage.run_two_component_states`
(stage, caching, common frozen core).  Default on; `--no-two-component-soc` restores the
multistate layer.

## Why

- **The spin-orbit increment of a heavy p-block EA is a correlated two-component effect.**
  - PbO (Ilias et al. 2005): spin-free CCSD(T) EA_e 0.47 eV, 2c/4c CCSD(T) 0.696 eV,
    experiment 0.714 eV.
  - CASPT2/RASSI-SO gives only +0.05 of the +0.23 eV.
  - Our SO-XMS-CASPT2 layer gave +0.10 eV. verify_v1 PbO EA_0 0.583 [0.448, 0.718] missed the
    measured 0.722.
- **X2C-1e alone overestimates spin-orbit.** It has no two-electron screening of the core
  (spin-same-orbit, spin-other-orbit).
  - OH X2Pi3/2: Delta_SO -97 cm-1 against A/2 = -69.6 cm-1 measured.
  - The X2CAMF scheme (Liu & Cheng 2018; Zhang & Cheng, JPCA 126, 4537 (2022)) adds the atomic
    mean-field Dirac-Coulomb(-Breit) terms.

## Method (per state, at the state's central distance)

1. **Basis and reference block UHF.**
   - Basis: all electrons, x2c-TZVPall-2c beyond Kr, aug-cc-pVTZ up to Kr.
   - sfX2C-1e block UHF (C2v / D2h) with the state's irrep occupation.
   - A Route A request of a PP-route element counts only the electrons outside the ECP core; the
     core is added per irrep (`all_electron_irrep_nelec`).
2. **Axial occupation from the block UHF.**
   - Per spin, a pair of components of an |m| family goes to m = +|m| and -|m|. The one unpaired
     component (Lambda) goes to +|m|.
   - The axial UHF of that occupation must lie in [-1, +10] mEh of the block UHF.
     - Real orbitals break the cylindrical symmetry of an open pi shell, so they lie lower:
       OH by 2.6 mEh, PbO- by 1.7 mEh.
3. **Hamiltonian.**
   - X2CAMF(DC) two-component hcore: `x2camf.amfi`, run in a thread with a 1 GB stack (the 8 MB
     main stack segfaults for I and Pb).
   - It is transformed to the axial spin-orbital basis. Imaginary and Omega-violating noise of
     PySCF's X2C up to 1e-8 relative is dropped (PbO contracted basis: 2e-10).
   - Its scalar part (h_aa + h_bb)/2 is the spin-free Hamiltonian of the increment.
4. **Reference (same type for both Hamiltonians of a state).**
   - Lowest Omega: regular open shell (less than half filled) gives Lambda - S, inverted gives
     Lambda + S.
   - Sigma states with S >= 1 and several open shells fail closed (multistate layer).
   - `GHF`: Omega-blocked GHF of the high-spin UHF determinant.
   - `KRAMERS_AVERAGED_GHF`: used for one unpaired electron when the axial UHF does not converge.
     - The open spinor and its Kramers partner get 1/2 electron each (average of configuration,
       as DIRAC).
     - PbO- 2Pi has no pure-Lambda UHF minimum. DIIS, MOM, level shift and square-gradient
       minimization all circle at grad ~1e-3. Direct energy minimization falls 0.58 eV lower into
       a spin-contaminated determinant (<S2> 1.57).
     - The averaged density has no spin polarization.
5. **Frozen core.**
   - Route A's valence core per atom when its spinors lie on one atom. Otherwise the outermost
     core shell is correlated too.
     - PbO: Pb 5d mixes with O 2s, so Pb [Xe]4f14 is frozen and 5d is correlated, as in Ilias.
   - Like nuclei: the lowest 4c spinors with a 0.1 Eh gap.
   - Neutral and anion use the same frozen core (the stage recomputes the one that froze more).
6. **Correlation.**
   - Semicanonical spinors per Omega block (the Kramers-averaged orbitals are not Brillouin).
   - Virtual spinors above 10 Eh dropped.
   - GCCSD(T); max|t1| > 0.5 is rejected.
7. **Bound and caching.**
   - Bound = 0.10 x |Delta_EA_SO| + |Delta_EA_SO(CCSD(T)) - Delta_EA_SO(CCSD)|.
   - Results: `spin_orbit/<role>/two_component.json`, reused for the same policy, job and distance.

## Validation (experiment only; 2026-12-13/14)

| test | X2CAMF(DC) 2c-CC | X2C-1e only | experiment |
|---|---|---|---|
| OH X2Pi3/2 Delta_SO (A/2), cm-1 | -69.9 | -97.3 | -69.6 |
| F atom EA SO increment, eV | -0.0175 | -0.0234 | -0.0167 (-Delta/3) |
| Cl | -0.0344 | -0.0402 | -0.0365 |
| Br | -0.1445 | -0.1564 | -0.1523 |
| I | -0.2917 | -0.3070 | -0.3142 |
| IO X2Pi1/2 - X2Pi3/2, eV (GHF ref.) | 0.256 | | 0.2593 |
| BrO X2Pi1/2 - X2Pi3/2, eV | 0.097 (GHF) / 0.101 (averaged) | | 0.1270 |

- **Flavor:** DCB (with Breit) is 3-12 % smaller than DC in every test. DC is the validated
  default.
- **BrO splitting:** single-reference CCSD(T) underestimates the excited Omega = 1/2 component.
  - The literature shows the same: Peterson 2006 CCSD(T) 0.106, EOM-IP 2c/4c 0.126-0.130
    (Shee 2018).
  - The ground component, which is what the EA needs, is not affected.

EA_0 of the verify_v1 Route A runs with the SO layer replaced (all other layers unchanged):

| molecule | Delta_EA_SO 2c-CC (old SO-XMS-CASPT2) | EA_0 new | experiment | error |
|---|---|---|---|---|
| PbO | +0.267 +- 0.057 (+0.102) | 0.747 [0.619, 0.875] | 0.7220(60) Polak 1993 | +0.025 |
| IO | -0.140 +- 0.022 (-0.124) | 2.396 [2.341, 2.451] | 2.3805(5) Wang 2020 | +0.016 |
| BrO | -0.051 +- 0.008 (-0.047) | 2.369 [2.336, 2.402] | 2.353 | +0.016 |

## Cost (TZ, 2026-12-14, 8 threads, idle machine)

- Per state, sf + so GHF and GCCSD(T): IO / BrO 7-10 min, PbO 25-55 min.
- 150-170 virtual spinors, <= 20 GB.

## Not covered (fail closed to the multistate layer)

- Sigma states with S >= 1 and states with several open shells: no single high-spin determinant
  of the lowest Omega.
- Pairs whose block UHF does not converge.
- Competitor states keep their spin-free CBS gap, as in the multistate layer.
