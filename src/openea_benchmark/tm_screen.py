"""Configuration screen for d-metal diatomics M-X (building block B2a): every valence configuration
of the ionic model as its own pure-Lambda determinant, its own SCF, then CCSD(T).

Why: Route A's candidate states come from symmetry-block SCFs in C2v (real orbitals).
- One irrep occupation holds several Lambda states, and an SCF finds one of them (FeO- 6Sigma+
  was never a candidate; experiment X 4Delta, a 6Sigma+ at 0.117 eV).
- A CASCI over the valence space in one set of orbitals is no complete list either. The
  orbitals of a transition metal relax by several eV between configurations (4s vs 3d sigma).
  In the 6Delta orbitals of FeO- the 3sigma^2 4Delta, within 6 meV of 6Delta at CCSD(T), lies
  more than 5 eV up at CASCI and is not among the eight lowest 4Delta roots.
- The list of configurations itself is finite. Each one converged with its own orbitals is the
  complete set of single-configuration valence states; spin-coupled states of a configuration
  are a separate, explicitly reported class (``state_funnel`` on the configuration's orbitals).

Ionic model (as Route B for the f elements):
- The partner X takes v electrons (``ln_diatomic.PARTNER_ACCEPTS``: O 2, F 1, H 1, ...) to its
  closed shell.
- The metal keeps its core: [Ar] for 3d, [Kr] for 4d, [Xe]4f14 for 5d.
- The remaining n metal electrons occupy ns (m = 0) and (n-1)d (m = -2..2), 0-2 per orbital.
- High spin: every singly occupied orbital alpha, 2S = number of singly occupied orbitals.
- One configuration per occupation pattern with M_L >= 0; the mirror image (m -> -m) of a
  pattern is the other component of the same state.

Per configuration:
1. Free metal ion: (l, m)-blocked UHF in the molecule's metal basis.
2. Embedding into the molecule; the partner starts from its minimal-basis density.
3. Molecular axial UHF of the configuration's occupation per m, following the ion's occupied
   valence orbitals (MOM); square-gradient rescue if DIIS does not converge.
4. Configurations within ``scf_window_ev`` of the lowest converged SCF energy of the charge get
   axial CCSD(T) with Route A's valence frozen core.

Covalent / charge-transfer configurations (X with one hole, M one more electron) relax to the
same determinants where they are the lower solution; configurations of other ionic models are
not enumerated (stated in the record).
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
from itertools import product
from typing import Any, Sequence

import numpy as np

from .electronic_ea_stage import HARTREE_TO_EV

D_METAL_CORE = {3: 18, 4: 36, 5: 68}      # electrons below ns (n-1)d: [Ar], [Kr], [Xe]4f14
# shells (n, l) an ECP of that many electrons replaces, in (n, l) order: def2 ECP-28 (Rb-Xe) 1s-3d,
# ECP-46 (Cs-La) 1s-4d, ECP-60 (Hf-Rn) 1s-4f; ECP-10 / ECP-2 of small-core sets.
_NL = ((1, 0), (2, 0), (2, 1), (3, 0), (3, 1), (3, 2), (4, 0), (4, 1), (4, 2), (4, 3), (5, 0), (5, 1), (5, 2))
ECP_SHELLS = {0: (), 2: _NL[:1], 10: _NL[:3], 28: _NL[:6], 46: _NL[:9], 60: _NL[:10], 78: _NL[:13]}
DUPLICATE_DIGITS = 6                       # SCF energies equal to 1e-6 Eh (same label): one determinant
SPIN_LADDER_DOUBLE_PENALTY = 2.0           # Eh per double occupation of an open orbital in the spin ladder
LAMBDA_NAMES = ("Sigma", "Pi", "Delta", "Phi", "Gamma", "H", "I")


@dataclass(frozen=True)
class TMScreenPolicy:
    # CCSD(T) for every configuration within this SCF window: correlation moves configurations by
    # several eV (FeO- 3sigma^2 4Delta: +2.68 eV above 6Delta at UHF, +0.07 at CCSD(T), 1.68 A)
    scf_window_ev: float = 4.0
    cholesky_tol: float = 1.0e-8
    with_cc: bool = True
    max_cc: int = 40                 # CCSD(T) at most for this many configurations (lowest SCF first)
    # spin-flip EOM-CCSD (states of one spin less, same M_L) for every high-spin configuration whose
    # CCSD(T) lies within this window of the screen's lowest one, or whose CASCI ladder breaks Hund's
    # rule; the lower-spin couplings lie above their high-spin parent by the exchange splitting
    spin_flip: bool = True
    sf_window_ev: float = 1.0
    sf_roots: int = 6
    sf_max_subspace: int = 40
    # 2: shifted MOM rescue + CCSD(T) on unconverged references within the window (2026-12-15)
    # 3: CASCI spin ladder (diagnostic) + spin-flip EOM-CCSD lower-spin states (2026-12-16)
    revision: int = 3


@dataclass(frozen=True)
class DConfig:
    """Occupation of the metal ns (m = 0) and (n-1)d (m = -2..2) orbitals, each 0, 1 or 2;
    singly occupied orbitals alpha (high spin)."""
    s: int
    d: tuple[int, int, int, int, int]       # m = -2, -1, 0, 1, 2

    @property
    def n(self) -> int:
        return self.s + sum(self.d)

    @property
    def two_s(self) -> int:
        return (self.s == 1) + sum(1 for x in self.d if x == 1)

    @property
    def m_l(self) -> int:
        return sum(m * x for m, x in zip(range(-2, 3), self.d))

    @property
    def label(self) -> str:
        lam = abs(self.m_l)
        text = f"{self.two_s + 1}{LAMBDA_NAMES[lam]}"
        if lam == 0:
            # a single determinant with M_L = 0: every open +m orbital has its open -m partner
            # (one d orbital per m); swapping each pair is the reflection, sign (-1)^pairs
            pairs = sum(1 for m in (1, 2) if self.d[2 + m] == 1 and self.d[2 - m] == 1)
            text += "-" if pairs % 2 else "+"
        return text

    def mirrored(self) -> "DConfig":
        return DConfig(self.s, tuple(reversed(self.d)))

    def per_m(self) -> dict[int, tuple[int, int]]:
        """(n_alpha, n_beta) per m of the metal valence electrons."""
        out: dict[int, list[int]] = {}
        for m, x in [(0, self.s)] + list(zip(range(-2, 3), self.d)):
            a, b = out.setdefault(m, [0, 0])
            out[m] = [a + (x >= 1), b + (x == 2)]
        return {m: (a, b) for m, (a, b) in out.items() if a or b}


def d_row(element: str) -> int | None:
    """Row of the open d shell (3 for Sc-Zn, 4 for Y-Cd, 5 for Hf-Hg; La / Ac are f-element
    routes), None for other elements."""
    from pyscf import gto
    z = int(gto.charge(element))
    for row, (lo, hi) in ((3, (21, 30)), (4, (39, 48)), (5, (72, 80))):
        if lo <= z <= hi:
            return row
    return None


def configurations(n_valence: int) -> list[DConfig]:
    """Every occupation pattern of ns + (n-1)d with ``n_valence`` electrons, one per mirror pair
    (M_L > 0; for M_L = 0 the pattern or its mirror)."""
    out, seen = [], set()
    for s in (0, 1, 2):
        for d in product((0, 1, 2), repeat=5):
            cfg = DConfig(s, tuple(d))
            if cfg.n != n_valence or cfg.m_l < 0:
                continue
            key = (s, tuple(d))
            mkey = (s, tuple(reversed(d)))
            if cfg.m_l == 0 and mkey in seen:
                continue
            seen.add(key)
            out.append(cfg)
    return out


def ionic_model(atoms: Sequence[str], charge: int) -> dict:
    """{"metal": index, "partner": index, "core": e-, "n_valence": e-, "partner_accepts": v} of the
    ionic model, or {"applicable": False, "reason": ...}."""
    from .axial.ln_diatomic import PARTNER_ACCEPTS, atomic_number
    rows = [d_row(a) for a in atoms]
    if rows[0] and rows[1]:
        return {"applicable": False, "reason": "TWO_D_METALS"}
    if not rows[0] and not rows[1]:
        return {"applicable": False, "reason": "NO_D_METAL"}
    i = 0 if rows[0] else 1
    partner = atoms[1 - i]
    if partner not in PARTNER_ACCEPTS:
        return {"applicable": False, "reason": f"PARTNER_{partner}_NOT_IONIC"}
    z = atomic_number(atoms[i])
    core = D_METAL_CORE[rows[i]]
    n_val = z - core - PARTNER_ACCEPTS[partner] - charge
    if n_val < 0 or n_val > 12:
        return {"applicable": False, "reason": f"METAL_VALENCE_{n_val}"}
    return {"applicable": True, "metal": i, "partner": 1 - i, "core": core, "n_valence": n_val,
            "partner_accepts": PARTNER_ACCEPTS[partner]}


def closed_shells(n_core: int, n_ecp: int = 0) -> list[tuple[int, int]]:
    """Closed (n, l) shells of a noble-gas core ([Ar], [Kr], [Xe]4f14, partner anions) that are
    explicit electrons: the core minus the shells an ECP of ``n_ecp`` electrons replaces.

    Without this the screen of every metal / partner with an ECP basis (def2: Rb onwards) occupied
    the ECP's shells too: AuO (def2-TZVPPD, Au ECP-60) asked for 88 electrons in a molecule of 27,
    the SCF ended at +251 Eh and CCSD(T) on it crashed the run (validation_heavy, 2026-12-15)."""
    from .axial.ln_diatomic import NOBLE_CORES
    shells = list(NOBLE_CORES[n_core])
    for sh in ECP_SHELLS[n_ecp]:
        if sh not in shells:
            raise ValueError(f"ECP-{n_ecp} replaces shell {sh}, not in the {n_core}-electron core")
        shells.remove(sh)
    return shells


def _per_m(shells) -> dict[int, int]:
    occ: dict[int, int] = {}
    for _, l in shells:
        for m in range(-l, l + 1):
            occ[m] = occ.get(m, 0) + 1
    return occ


def molecular_occupation(model: dict, atoms: Sequence[str], cfg: DConfig,
                         nelec_ecp: Sequence[int] = (0, 0)) -> dict[int, tuple[int, int]]:
    """Axial occupation per m: metal core + partner closed anion shell + the configuration, without
    the electrons each atom's ECP replaces (``nelec_ecp`` per atom index)."""
    from .axial.ln_diatomic import atomic_number
    occ: dict[int, list[int]] = {}
    for i, n_core in ((model["metal"], model["core"]),
                      (model["partner"], atomic_number(atoms[model["partner"]]) + model["partner_accepts"])):
        for m, k in _per_m(closed_shells(n_core, int(nelec_ecp[i]))).items():
            a, b = occ.setdefault(m, [0, 0])
            occ[m] = [a + k, b + k]
    for m, (a, b) in cfg.per_m().items():
        x, y = occ.setdefault(m, [0, 0])
        occ[m] = [x + a, y + b]
    return {m: (a, b) for m, (a, b) in sorted(occ.items())}


def ion_orbitals(mol, model: dict, atoms: Sequence[str], cfg: DConfig, cholesky_tol: float):
    """(l, m)-blocked UHF of the free metal ion M^q+ (core + configuration) in the molecule's
    metal basis (and ECP)."""
    from pyscf import gto
    from .axial.basis import axial_integrals
    from .axial.ln_diatomic import atomic_number
    from .axial.scf import atomic_blocks, atomic_occupation, axial_uhf, minao_density
    el = atoms[model["metal"]]
    q = atomic_number(el) - model["core"] - cfg.n
    label = mol.atom_symbol(model["metal"])
    atom = gto.M(atom=f"{el} 0 0 0", basis={el: mol._basis[label]},
                 ecp={el: mol._ecp[label]} if label in mol._ecp else {}, charge=q, spin=cfg.two_s, verbose=0)
    from .state_funnel import _hcore
    ints = axial_integrals(atom, hcore_ao=_hcore(atom), cholesky_tol=cholesky_tol)
    closed: dict[int, int] = {}
    for _, l in closed_shells(model["core"], int(atom.atom_nelec_core(0))):
        closed[l] = closed.get(l, 0) + 1
    alpha: dict[int, list[int]] = {}
    beta: dict[int, list[int]] = {}
    if cfg.s == 2:
        closed[0] = closed.get(0, 0) + 1
    elif cfg.s == 1:
        alpha[0] = [0]
    for m, x in zip(range(-2, 3), cfg.d):
        if x >= 1:
            alpha.setdefault(2, []).append(m)
        if x == 2:
            beta.setdefault(2, []).append(m)
    occ = atomic_occupation(closed, alpha, beta)
    _check_electrons(occ.values(), atom.nelectron, f"{el}{q:+d} ion")
    res = axial_uhf(ints, occ, minao_density(atom, ints), block_of_ao=atomic_blocks(atom, ints))
    return atom, res


def configuration_scf(mol, ints, model: dict, atoms: Sequence[str], cfg: DConfig, cholesky_tol: float):
    """Molecular axial UHF of one configuration from the embedded ion (MOM on the ion's occupied
    valence s / d orbitals); (result, solver)."""
    from .axial.scf import axial_uhf, axial_uhf_sgm, embed_atomic_orbitals, minao_density
    atom, ion = ion_orbitals(mol, model, atoms, cfg, cholesky_tol)
    n_core_shells = model["core"] - int(atom.atom_nelec_core(0))      # explicit core electrons

    def follow(spin, j, m, weights):
        # the ion's valence orbitals: occupied s / d above the core (by l weight and energy order)
        lw = max(weights, key=weights.get)
        return lw in (0, 2) and j >= _core_count(ion, spin, n_core_shells)
    dm_m, ref = embed_atomic_orbitals(mol, ints, model["metal"], atom, ion, follow)
    on_metal = np.zeros(mol.nao_nr(), bool)
    lo, hi = mol.aoslice_by_atom()[model["metal"]][2:4]
    on_metal[lo:hi] = True
    dm_x = minao_density(mol, ints)
    o = ~on_metal
    start = (dm_m[0] + dm_x[0] * np.outer(o, o), dm_m[1] + dm_x[1] * np.outer(o, o))
    occupation = molecular_occupation(model, atoms, cfg, [mol.atom_nelec_core(i) for i in range(mol.natm)])
    _check_electrons(occupation.values(), mol.nelectron, cfg.label)
    res = axial_uhf(ints, occupation, start, reference=ref, follow="update")
    if res.converged:
        return res, "DIIS_MOM"
    # NiO- 2Gamma (2026-12-15): DIIS + MOM circles, a level shift of 0.3 Eh with MOM converges
    shifted = axial_uhf(ints, occupation, start, reference=ref, follow="update", level_shift=0.3, max_cycle=400)
    if shifted.converged:
        return shifted, "DIIS_MOM_SHIFT"
    sgm = axial_uhf_sgm(ints, shifted)
    if sgm.converged:
        return sgm, "SGM"
    # not converged: the lowest end point is kept as an approximate reference (its energy agrees between
    # the rescue variants to ~0.02 eV, NiO- 2Sigma+ 2026-12-15; CCSD(T) and its t1 guard decide)
    best = min((res, shifted, sgm), key=lambda x: x.e_tot)
    return best, "NOT_CONVERGED"


def _check_electrons(occupation, nelectron: int, what: str) -> None:
    n = sum(a + b for a, b in occupation)
    if n != nelectron:
        raise ValueError(f"{what}: occupation holds {n} electrons, the molecule {nelectron}")


def _core_count(ion, spin: int, n_core_electrons: int) -> int:
    """Occupied orbitals of the ion's core in one spin (energy-ordered, occupied first)."""
    return n_core_electrons // 2


def screen(*, atoms: Sequence[str], r_angstrom: float, charge: int, basis, policy: TMScreenPolicy = TMScreenPolicy(),
           verbose: bool = False) -> dict:
    """All configurations of the ionic model for one charge at one distance: SCF energies, labels
    and CCSD(T) for the lowest ones (records, energies in Eh)."""
    import time
    from .axial.basis import axial_integrals
    from .axial.cc import CCNotConverged, axial_cc
    from .adaptive.stage3_execution import valence_frozen_core_orbitals
    from .state_funnel import _hcore, build_molecule
    t0 = time.time()
    model = ionic_model(atoms, charge)
    out: dict[str, Any] = {"atoms": list(atoms), "r_angstrom": float(r_angstrom), "charge": int(charge),
                           "basis": basis if isinstance(basis, str) else str(basis), "policy": asdict(policy),
                           "model": model}
    if not model.get("applicable"):
        return {**out, "status": "NOT_APPLICABLE"}
    cfgs = configurations(model["n_valence"])
    records = []
    mols = {}
    for cfg in cfgs:
        t = time.time()
        two_s = cfg.two_s
        if two_s not in mols:
            mol = build_molecule(atoms, r_angstrom, charge, two_s, basis, symmetry=False)
            mols[two_s] = (mol, axial_integrals(mol, hcore_ao=_hcore(mol), cholesky_tol=policy.cholesky_tol))
        mol, ints = mols[two_s]
        rec = {"label": cfg.label, "s": cfg.s, "d": list(cfg.d), "two_s": two_s, "m_l": cfg.m_l}
        try:
            res, solver = configuration_scf(mol, ints, model, atoms, cfg, policy.cholesky_tol)
            rec.update(scf_hartree=float(res.e_tot), scf_converged=bool(res.converged), solver=solver, s2=float(res.s2))
        except Exception as exc:          # one configuration never stops the screen
            rec.update(scf_converged=False, error=f"{type(exc).__name__}: {exc}")
            res = None
        rec["scf_seconds"] = time.time() - t
        records.append((rec, res))
        if verbose:
            print(f"[TM-SCREEN] {cfg.label:9s} s={cfg.s} d={cfg.d} SCF {rec.get('scf_hartree')} "
                  f"{rec.get('solver', rec.get('error'))} ({rec['scf_seconds']:.0f} s)", flush=True)
    conv = [(rec, res) for rec, res in records if rec.get("scf_converged")]
    if not conv:
        return {**out, "status": "NO_CONVERGED_CONFIGURATION", "configurations": [r for r, _ in records]}
    e0 = min(rec["scf_hartree"] for rec, _ in conv)
    for rec, _ in records:
        if rec.get("scf_hartree") is not None:
            rec["scf_gap_ev"] = (rec["scf_hartree"] - e0) * HARTREE_TO_EV
    # unconverged configurations within the window get CCSD(T) on their approximate reference (flagged,
    # extra allowance in the stage); the t1 guard rejects a broken one, which then blocks
    approx = [(rec, res) for rec, res in records if not rec.get("scf_converged") and res is not None
              and rec.get("scf_gap_ev", 1e9) <= policy.scf_window_ev]
    for rec, _ in approx:
        rec["approximate_reference"] = True
    # different ionic starts that converge to the same molecular determinant (FeO- 6Sigma+ from s2 d5
    # and s1 d6: equal to 1e-9 Eh): one CCSD(T) per distinct (label, SCF energy)
    distinct: dict[tuple, dict] = {}
    for rec, res in sorted(conv, key=lambda x: x[0]["scf_hartree"]):
        key = (rec["label"], round(rec["scf_hartree"], DUPLICATE_DIGITS))
        if key in distinct:
            rec["duplicate_of"] = {"s": distinct[key]["s"], "d": distinct[key]["d"]}
        else:
            distinct[key] = rec
    chosen = sorted([x for x in conv if x[0]["scf_gap_ev"] <= policy.scf_window_ev and "duplicate_of" not in x[0]]
                    + approx, key=lambda x: x[0]["scf_hartree"])
    if policy.with_cc:
        for rec, res in chosen[:policy.max_cc]:
            t = time.time()
            mol, ints = mols[rec["two_s"]]
            diag: dict = {}
            try:
                corr = axial_cc(ints, res, mol.nelectron, valence_frozen_core_orbitals(mol), ("ccsd(t)",),
                                diagnostics=diag)
                rec.update(ccsd_t_hartree=float(res.e_tot + corr["ccsd(t)"]), cc_status="CONVERGED",
                           cc_diagnostics=diag)
            except CCNotConverged as exc:
                rec["cc_status"] = f"NOT_CONVERGED: {exc}"
            if rec["two_s"] >= 2:
                try:
                    rec["casci_ladder_ev"] = {str(k): v for k, v in spin_ladder(ints, res, rec["m_l"],
                                                                                 rec["two_s"]).items()}
                except Exception as exc:      # recorded; the stage treats a missing ladder as not computed
                    rec["casci_ladder_error"] = f"{type(exc).__name__}: {exc}"
            rec["cc_seconds"] = time.time() - t
            if verbose:
                print(f"[TM-SCREEN] CC {rec['label']:9s} s={rec['s']} d={rec['d']} {rec.get('ccsd_t_hartree')} "
                      f"({rec['cc_seconds']:.0f} s)", flush=True)
        cc = [rec for rec, _ in records if rec.get("ccsd_t_hartree") is not None]
        if cc:
            emin = min(rec["ccsd_t_hartree"] for rec in cc)
            for rec in cc:
                rec["cc_gap_ev"] = (rec["ccsd_t_hartree"] - emin) * HARTREE_TO_EV
            if policy.spin_flip:
                _spin_flip_states(records, mols, policy, verbose)
    out.update(status="COMPLETED", n_configurations=len(cfgs), n_scf_converged=len(conv),
               configurations=[r for r, _ in records], seconds=time.time() - t0)
    return out


def _spin_flip_states(records, mols, policy: TMScreenPolicy, verbose: bool) -> None:
    """SF-EOM-CCSD (axial/sf_eom.py) on the high-spin determinants near the lowest CCSD(T) state:
    rec["spin_flip"] with the lower-spin gaps relative to the configuration's own S state."""
    import time
    from .adaptive.stage3_execution import valence_frozen_core_orbitals
    from .axial.sf_eom import lower_spin_gaps, sf_eom_ccsd, sf_memory_mb
    from .point_pool import core_slot
    for rec, res in sorted(records, key=lambda x: x[0].get("ccsd_t_hartree", 1e9)):
        if rec.get("ccsd_t_hartree") is None or rec["two_s"] < 2 or res is None:
            continue
        non_hund = any(v < 0.0 for v in (rec.get("casci_ladder_ev") or {}).values())
        if rec["cc_gap_ev"] > policy.sf_window_ev and not non_hund:
            continue
        mol, ints = mols[rec["two_s"]]
        t = time.time()
        try:
            nf = valence_frozen_core_orbitals(mol)
            with core_slot(reserve_mb=sf_memory_mb(res, nf, policy.sf_max_subspace)):
                sf = sf_eom_ccsd(ints, res, mol.nelectron, nf, nroots=policy.sf_roots,
                                 max_subspace=policy.sf_max_subspace)
            gaps = lower_spin_gaps(sf, rec["two_s"])
            rec["spin_flip"] = {"status": "COMPLETED" if gaps["reference_root"] else "NO_REFERENCE_ROOT",
                                "e_ccsd_corr_hartree": sf["e_ccsd"], "max_t1": sf["max_t1"], **gaps}
        except Exception as exc:          # recorded; the stage blocks on it where it matters
            rec["spin_flip"] = {"status": f"FAILED: {type(exc).__name__}: {exc}"}
        rec["spin_flip"]["seconds"] = time.time() - t
        if verbose:
            low = [round(g["gap_ev"], 3) for g in rec["spin_flip"].get("lower_spin", ())]
            print(f"[TM-SCREEN] SF {rec['label']:9s} s={rec['s']} d={rec['d']} {rec['spin_flip']['status'][:40]} "
                  f"lower spin {low} ({rec['spin_flip']['seconds']:.0f} s)", flush=True)


def spin_ladder(ints, res, m_l: int, two_s: int) -> dict[int, float]:
    """Pure spin couplings of one high-spin configuration: {2S': E(lowest 2S' coupling) - E(2S)} in eV
    for every 2S' below the configuration's 2S.

    Open orbitals: the 2S natural orbitals of its UHF density with occupation closest to 1 (the
    pairs a UHF polarizes, e.g. 1.3 / 0.7, stay doubly occupied / empty); the others above 1 are the
    core.  CASCI over the open orbitals with every open orbital singly occupied (double occupation
    penalized: the doubly occupied arrangements are other configurations of the screen), M_L by
    penalty, S by fix_spin.  The couplings are exchange splittings in the configuration's own
    orbitals; Hund's rule puts the high spin lowest for metal-centred shells."""
    from scipy.linalg import eigh
    from pyscf.fci import addons, direct_nosym
    from .state_funnel import _penalized, cas_hamiltonian
    if two_s < 2:
        return {}
    ca, cb = res.mo_coeff
    na, nb = res.nocc
    d = ca[:, :na] @ ca[:, :na].T + cb[:, :nb] @ cb[:, :nb].T
    s = ints.ovlp
    nos = []
    for m in np.unique(ints.m):
        idx = np.flatnonzero(ints.m == m)
        sm = s[np.ix_(idx, idx)]
        w, v = eigh(sm @ d[np.ix_(idx, idx)] @ sm, sm)
        for j in range(len(idx)):
            c = np.zeros(s.shape[0])
            c[idx] = v[:, j]
            nos.append((float(w[j]), int(m), c))
    order = sorted(range(len(nos)), key=lambda k: abs(nos[k][0] - 1.0))
    open_k = set(order[:two_s])
    core = [nos[k] for k in range(len(nos)) if k not in open_k and nos[k][0] > 1.0]
    opn = [nos[k] for k in sorted(open_k)]
    ml_core = sum(2 * m for _, m, _ in core)
    m_open = [m for _, m, _ in opn]
    e_core, h1, eri = cas_hamiltonian(ints, np.array([c for *_, c in core]).T, np.array([c for *_, c in opn]).T)
    hp, ep, ec = _penalized(h1, eri, e_core, m_open, m_l - ml_core)
    k = np.arange(two_s)
    ep = ep.copy()
    ep[k, k, k, k] += SPIN_LADDER_DOUBLE_PENALTY        # + lambda n_p,alpha n_p,beta on every open orbital
    energies = {}
    for ts_ in range(two_s % 2, two_s + 1, 2):
        nal = (two_s + ts_) // 2
        solver = addons.fix_spin_(direct_nosym.FCISolver(), shift=0.5, ss=0.25 * ts_ * (ts_ + 2))
        solver.max_cycle, solver.conv_tol = 200, 1e-10
        e, _ = solver.kernel(hp, ep, two_s, (nal, two_s - nal), nroots=1, ecore=ec)
        energies[ts_] = float(np.atleast_1d(e)[0])
    return {k_: (v - energies[two_s]) * HARTREE_TO_EV for k_, v in energies.items() if k_ < two_s}
