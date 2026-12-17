# OpenEA v1 - automated multireference layer (Patches 50, 51)

Two general tasks, both with full-valence CASSCF (ns, np of each atom; 1s for
H/He; noble-gas cores inactive) and strongly contracted NEVPT2 in def2-TZVPPD,
C2v symmetry blocks (homonuclear D2h labels mapped onto C2v).  Neither changes
the electronic EA, which stays CCSD(T)/CBS.

## Patch 50: multireference nuclear curve (`mr_nuclear_curve.py`)

Used by the zero-point layer only after both single-reference routes failed:
the selected CCSD(T) curve could not be extended and the reference-branch
fallback (Patch 45) did not help either.  AlO X2Sigma+ is the motivating case: the
seed ROHF branch ends at 1.69 A, the followed branch changes character at 1.46 A.

- Neutral and anion both get an MR curve (the nuclear solver requires one method).
- Each curve: state's spin and C2v block, lowest root, walk outward from the TZ
  equilibrium in 0.025 A steps, seeded from the neighbour (projected CASSCF
  orbitals; a fresh SCF start if that does not converge), until 0.6 eV above the
  minimum on both sides.  Every point runs a converged SCF first: NEVPT2 reads the
  SCF object, and an unconverged placeholder gave Hartree-sized errors.
- Continuity: each NEVPT2 energy within 0.5 mEh of the cubic through its four
  nearest neighbours; active natural occupations change by < 0.1 per step.
- Model term: relative harmonic-frequency difference to the selected CCSD(T)
  curve (quartic fit within +-0.08 A, second derivative at the fitted minimum),
  times that role's ZPE, added to the Delta_ZPE half-width.

## Patch 51: MR-only competitor states (`mr_competitors.py`)

The scout lists Wigner-Witmer states no single high-spin determinant represents
(1Delta, open-shell singlets, Sigma- from pi^2, Phi, Gamma).  They were an explicit
gap in every run.  Now:

- Each lies in a (charge, 2S+1, C2v irrep) block: Sigma+ -> A1, Sigma- -> A2,
  Delta/Gamma -> A2 (A1 also holds Sigma+), Pi/Phi -> B1.
- Per block: two-root SA-CASSCF + per-root NEVPT2 on an R window (-0.15 ... +0.25 A
  around the selected state's equilibrium).  The lowest root is a lower bound for
  every state in that block.  In the selected state's own block the second root is
  the bound.
- Excluded when the bound lies > 0.3 eV above the selected state at the same
  level; otherwise `UNRESOLVED_MR_COMPETITOR`.
- Robustness: a stalled 2-root average is retried with 3 roots, then 1 root (a
  block can hold fewer states than requested).  If CASSCF diverges entirely, CASCI
  on the SCF orbitals + NEVPT2 is used; that has no lower-bound property, so such a
  block needs > 1.0 eV.
- The run state lists only the candidates that remain open.

### CC route for the same blocks (`cc_competitors.py`, runs first)

- Same window, edge extensions and 0.3 eV exclusion test; block energies from
  CCSD / EOM-EE-CCSD (spin-adapted singlets from a closed shell, spin-keeping from an
  open shell, spin-flip for S <= 1/2 without a Stage-3 state of that spin). Roots with
  singles weight < 0.8 are lowered by 0.7 eV. Validation (2026-11-20): NH, SO, S2
  singlet blocks 0.06-0.13 eV above the measured T0.
- The NEVPT2 layer runs only if the CC layer leaves a block open; a block is excluded
  when either layer excludes it.
- **Homonuclear molecules (fixed 2026-12-17, B2b):** Stage 3 gives their occupations
  in D2h, the layer built the molecule in C2v, so every block failed ("Molecule does
  not have irrep Ag"; C2: 78 of 78 points) and only the NEVPT2 layer decided. Now the
  reference SCF runs in D2h and the orbital labels are collapsed onto the C2v blocks
  (Ag, B1u -> A1; B1g, Au -> A2; B3u, B2g -> B1; B2u, B3g -> B2). C2 cc-pVDZ: the
  roots of the D2h and of the summed C2v occupation agree to 1e-6 Eh.
- A failed block is cached only when its SCF / CCSD did not converge; a block that
  failed with any other exception (a code error) is recomputed on the next run.

## Patch 52: final verdict (`final_resolver.py`)

`outcome` of every run is now one of `EA` (EA_0 with interval), `UNBOUND`, or
`UNRESOLVED` with the full list of blocking reasons (`final_verdict.blocking`).
`EA` requires: state competition cleared for neutral and anion, MR-only states
excluded, CBS cleared, adiabatic assembly cleared with CV, SR, SOC and
post-CCSD(T) all included.  MR screening values above thresholds are warnings.
`UNBOUND` requires the CBS continuum/binding rule and a closed state question.
