"""Route B in the workflow: lanthanides and actinides with an open f shell (axial determinants).

Which molecules (``route_b_pair``): Ln = Ce ... Yb and An = Pa ... Lr with a main-group partner
that the ionic model M^(v+q)+ X^v- covers (``axial.ln_diatomic.PARTNER_ACCEPTS``: H, F, Cl, Br,
I; O, S, Se, Te; N, P, As, Sb; partners beyond Kr in ANO-RCC-VnZP).  Real-orbital determinants represent a Hund f^n term only for n in
{0, 1, 6, 7, 8, 13, 14}, and the Stage-3 chain cannot rank the f arrangements; complex
(L_z-adapted) determinants represent the maximum-M_L component of every f^n term as one
determinant (``axial``).  La, Lu, Ac and Th (no open f in the ground configurations of their
ions) stay on the standard route.  Actinides (2026-12-02) use the same steps with the [Rn]
core and 5f / 7s / 6d (``axial.ln_diatomic.F_SERIES``).  Electropositive and covalent partners
(GENERAL_PARTNERS: Li Na K Rb Be Mg Ca Sr B Al Ga In C Si Ge Sn, 2026-12-02) have no ionic
picture: their configurations come from the aufbau scout (``axial.rest_scout``), which keeps the
f shell one Hund determinant and places every other electron beyond both noble-gas cores by
the aufbau principle over the m blocks; it runs at the covalent distance for a reference, then
after the frozen-f scan at the screen distance for f counts N-3 .. N-1 of both charges, and its
sectors times every f arrangement replace ``screen_candidates``.  Closed-d10 partners (Cu Zn Ag Cd)
are aufbau partners.  Two open shells (2026-12-03): open-d transition metals (Sc-Ni, Y-Pd) and f
elements as partners keep their open shell as a second followed determinant from the partner ion
(``axial.ln_diatomic.partner_shell``, ``embedded_start``); the scout runs per partner count
(``partner_counts``) and spin orientation (parallel / antiparallel to the metal's f shell), and the
screen combines the f arrangements with the partner's maximum-M_L arrangement and its mirror.
Of two f elements the heavier is the metal.  Beyond Xe (2026-12-03): Cs Ba Au Hg Tl Pb Fr Ra
are aufbau partners (closed cores ``axial.ln_diatomic.partner_core``: the (n-1)d10 of Cu-Br,
Ag-I, Au-At is core, as a d10 in the aufbau rest ended with a d hole), Bi Po At ionic, Hf-Pt
open-5d partners on [Xe]4f14; the noble gases are aufbau partners without rest electrons of
their own.  The screen distance is that of the frozen-f CCSD(T)/aDZ curve, descended from the
SCF scan minimum (``bound_screen_distance``): HF misses or misplaces the minimum of dispersion-
and correlation-bound pairs (noble gases, closed-shell partners).
Every pair of a Route B f element with an element up to Lr has a model; beyond Lr the workflow
stops before computing (ELEMENT_NOT_SUPPORTED).
Below, Ln stands for either series (4f 6s 5d of a lanthanide = 5f 7s 6d of an actinide).
The steps below were developed on the monoxides (screen distance
R_SCREEN_ANGSTROM); for other partners the screen distance comes from a frozen-f SCF scan
(``screen_distance``) and the configurations from a SCF pre-screen (``screen_charge``).

Per charge q (0, -1), all CCSD(T) frozen core, X2C-1e, axial m blocks:

1. Screen: every Hund high-spin f determinant of the ionic f counts (f^k-ns 6s^ns,
   ``screen_candidates``) at R_SCREEN_ANGSTROM in aug-cc-pVDZ; free SCF following the ion's
   4f and 6s, frozen-f SCF where that slides 4f -> 5d or fails.  CC that does not converge
   is retried with shifted denominators (``axial.cc``).
2. Candidates: converged configurations within SCREEN_WINDOW_EV of the lowest.  A
   configuration whose CC fails even then blocks the route unless its SCF energy lies more
   than UNCONVERGED_SCF_MARGIN_EV above the lowest SCF energy (TbO 4f9 vs 4f8 6s: SCF
   +6.3 eV, correlation recovers 2.4 eV of it).
3. Lowest Omega: every candidate gets Delta_SO of its lowest Omega component (X2C-1e two-
   component GHF + GCCSD(T), uncontracted Ln aDZ, at R_SCREEN); the lowest screen + SO
   energy is selected.  First-order SO of an f shell (Tb: zeta ~ 0.2 eV) can reorder the
   M_L configurations of one f count.
4. Selected configuration: CCSD(T)/aTZ walk downhill in WALK_STEP_ANGSTROM steps, quartic
   through five points: R_e, harmonic omega_e, ZPE.  Candidates within
   COMPETITOR_RECHECK_EV of it (after SO) are recomputed at R_e in aTZ (+ their SO); a lower
   one is selected instead and walked (once).
5. At R_e: CCSD(T)/aQZ (correlation T/Q-extrapolated X^-3, SCF from QZ), Delta_T = CCSDT -
   CCSD(T) in aDZ, Delta_CV (Ln 4s4p4d + O 1s correlated, aug-cc-pwCVTZ), Delta_SO.

EA_0 = E_0(neutral) - E_0(anion); bounds (worst case, added): CBS 0.5 |EA(CBS) - EA(QZ)|,
Delta_T 0.5 |Delta_T| plus the beyond-CCSDT allowance max(Q_ALLOWANCE_MIN_EV, |Delta_T|) of
the standard route without quadruples, Delta_CV 0.25 |Delta_CV| + 0.005 eV, Delta_SO
0.3 |Delta_SO| (spin-orbit layer), Delta_ZPE 0.2 |Delta_ZPE| + 0.001 eV (harmonic), and a
competitor closer than the bounds widens the interval by its gap.  Ln atomic IPs with the
same composite (CBS + Delta_T + Delta_CV): Pr -0.004, Yb +0.003 eV against NIST.

Measured molecular data are not used.  Validation molecule during development: TbO (no
tests on the v2 hold-out CeO, GdO).
"""
from __future__ import annotations

import json
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Callable, Mapping

import numpy as np

H2EV = 27.211386245988
AMU_TO_ME = 1822.888486209
ANG_TO_BOHR = 1.0 / 0.529177210903
CM1_PER_HARTREE = 219474.6313632

ROUTE_B_LANTHANIDES = ("Ce", "Pr", "Nd", "Pm", "Sm", "Eu", "Gd", "Tb", "Dy", "Ho", "Er", "Tm", "Yb")
LANTHANIDES_ALL = ("La",) + ROUTE_B_LANTHANIDES + ("Lu",)
ACTINIDES = ("Ac", "Th", "Pa", "U", "Np", "Pu", "Am", "Cm", "Bk", "Cf", "Es", "Fm", "Md", "No", "Lr")
ROUTE_B_ACTINIDES = ACTINIDES[2:]
ROUTE_B_ELEMENTS = ROUTE_B_LANTHANIDES + ROUTE_B_ACTINIDES
# Partners without the ionic model (2026-12-02): electropositive and covalent main-group elements
# up to Xe (all-electron bases: aug-cc-pVnZ to Kr, ANO-RCC-VnZP beyond).  Their configurations
# come from the aufbau scout (``axial.rest_scout``): per f count the non-f electrons are placed by
# the aufbau principle over the m blocks, no charge transfer assumed.
# Closed d10 partners (Cu Zn Ag Cd Au Hg) and the p-block behind them: the (n-1)d10 is closed core
# (``axial.ln_diatomic.partner_core``), only their s / p electrons join the aufbau rest.  Beyond Xe
# (2026-12-03) all-electron ANO-RCC-VnZP.  Noble gases: every electron of theirs is core, the rest
# is the metal's alone.
GENERAL_PARTNERS = ("Li", "Na", "K", "Rb", "Cs", "Fr", "Be", "Mg", "Ca", "Sr", "Ba", "Ra",
                    "B", "Al", "Ga", "In", "Tl", "C", "Si", "Ge", "Sn", "Pb",
                    "Cu", "Zn", "Ag", "Cd", "Au", "Hg",
                    "He", "Ne", "Ar", "Kr", "Xe", "Rn")
SCOUT_F_BELOW = 4           # f counts N-4 .. N-1 (N: metal electrons beyond its noble-gas core; UC 5f2 = N-4)
SCREEN_KEEP_PER_SECTOR = 2  # aufbau partners: the lowest per rest sector of an f count go to CCSD(T)
SCAN_HALF_WIDTH_ANGSTROM = 0.7   # aufbau partners: frozen-f scan R_cov +- this, 0.1 A steps

R_SCREEN_ANGSTROM = 1.82          # LnO screen distance; the aTZ walk finds R_e from here
# Ln-X beyond the monoxides (2026-12-01): the screen distance comes from a frozen-f aDZ SCF scan of
# one representative configuration (R_SCAN_ANGSTROM, rounded to WALK_STEP); every configuration is
# first solved at SCF level, and only the SCREEN_KEEP_PER_F lowest of each f count within
# SCREEN_SCF_WINDOW_EV of that f count's lowest go on to the CCSD(T) screen (HF orders the
# configurations of one f count reliably, not across f counts: the UO pilot).
R_SCAN_ANGSTROM = tuple(round(1.5 + 0.1 * i, 2) for i in range(19))
SCREEN_KEEP_PER_F = 4
SCREEN_SCF_WINDOW_EV = 2.0
SCREEN_WINDOW_EV = 0.5
COMPETITOR_RECHECK_EV = 0.1
UNCONVERGED_SCF_MARGIN_EV = 4.0
# Largest SCF spread inside one screen_group (same f count and rest occupation, different f
# arrangement / rest m) over the TbO and TbF screens (2026-12-04): 6.9 eV (TbF- 4f10 5d1, 45 members)
SIBLING_SPREAD_EV = 7.0
# rule 2 of unconverged_by_sector: stalled SCF energies (no convergence, so no variational bound)
# count only this far above the margin
STALLED_SCF_SAFETY_EV = 2.0
WALK_STEP_ANGSTROM = 0.02
WALK_STEP_WEAK_ANGSTROM = 0.05     # dispersion-bound pairs (``bound_screen_distance`` "weak"): flat wells
WEAK_SHIFT_ANGSTROM = 0.3          # CCSD(T) minimum this far from the SCF one: weakly bound
WALK_MAX_STEPS = 30
CHARGES = (("neutral", 0), ("anion", -1))
# DZ points of the f elements with diffuse functions (ae-aug-cc-pVDZ-X2C, 2026-12-12): the key changes
# so that no point of the earlier, diffuse-less DZ basis is reused.
DZ_BASIS_REVISION = "ae"
MAX_SCREEN_CONFIGURATIONS = 500
# Screen budget per charge (2026-12-08).  A pair computed 6-12 screen points per hour on its 4
# point workers (coverage sweep).  The pairs screened so far had 56-348 configurations per charge
# (TbO 56 / 110, TbF 110 / 211, UO 211 / 282, PuO 267 / 178, UC 292 / 348, aufbau partners 56-184);
# the pairs with two open shells 821-2691 (TbW 821 / 1053, TbFe 951 / 1277, DyTb 2204 / 2691:
# weeks of screen).  A larger screen is not started: UNRESOLVED (SCREEN_TOO_LARGE) at once.
# Nothing is dropped from a screen that runs.  0 / None: no limit (--route-b-max-configurations).
SCREEN_ESTIMATE_SLACK = 2.0
# Aufbau / open-shell partners: before the scouts at the screen distance, the configurations of the
# first scout times the scouts of the charge estimate the screen.  The estimate was up to 2x too
# high (TbPb, TbHg) and up to 2.4x too low (UFr, DyTb), so it stops a pair only beyond 2x the budget
# (TbFe 1512, DyTb 1120: no scouts, no scan); the scouted configurations are then counted exactly.
SO_VIRTUAL_CUTOFF_HARTREE = 5.0
Q_ALLOWANCE_MIN_EV = 0.02
# Memory of one axial point (``point_memory_mb``): CCpy keeps three dense n^4 integral arrays
# (aa, ab, bb) over the n correlated orbitals, plus the Cholesky vectors (R and I, AO and MO).
# TbO aQZ (n = 290): 3 n^4 x 8 B = 170 GB, killed by the OOM killer at 238 GB RSS (2026-11-27),
# so the arrays count 1.4 times.  GCCSD (SO increment) is capped by its own guard (soc.ghf_cc).
INTEGRAL_OVERHEAD = 1.4
CHOLESKY_VECTORS_PER_AO = 10
SO_GUARD_GB = 120.0
SO_BASE_MB = 6000                # GHF spinor Fock builds and buffers (TbO unc-aDZ: 17.1 GB peak in all)
POINT_LIMIT_MB = 210000          # same per-point limit as the post-CC layer


def partner_model(partner: str) -> str | None:
    """"ionic" (closed-shell anion partner, ``PARTNER_ACCEPTS``), "aufbau" (GENERAL_PARTNERS),
    "open_shell" (a partner with an open shell of its own: open-d transition metals and f
    elements, ``axial.ln_diatomic.partner_shell``) or None."""
    from .axial.ln_diatomic import PARTNER_ACCEPTS, partner_shell
    if partner in PARTNER_ACCEPTS:
        return "ionic"
    if partner in GENERAL_PARTNERS:
        return "aufbau"
    return "open_shell" if partner_shell(partner) else None


def route_b_pair(atom_a: str, atom_b: str) -> tuple[str, str] | None:
    """(f element, partner) of a pair Route B treats: Ce-Yb or Pa-Lr with a main-group partner of
    the ionic model (``axial.ln_diatomic.PARTNER_ACCEPTS``), of the aufbau scout
    (GENERAL_PARTNERS) or with an open shell of its own; of two such f elements the heavier is the
    metal (the first atom for homonuclear pairs), else None."""
    from .axial.ln_diatomic import atomic_number
    pairs = [(ln, x) for ln, x in ((atom_a, atom_b), (atom_b, atom_a)) if ln in ROUTE_B_ELEMENTS and partner_model(x)]
    if not pairs:
        return None
    return max(pairs, key=lambda t: atomic_number(t[0]))


def route_b_element(atom_a: str, atom_b: str) -> str | None:
    """The f element of a pair Route B treats, else None."""
    pair = route_b_pair(atom_a, atom_b)
    return None if pair is None else pair[0]


def route_b_unavailable(atom_a: str, atom_b: str) -> str | None:
    """Reason why an open-f pair cannot run on any route yet (None: not such a pair)."""
    pair = {atom_a, atom_b}
    open_f = [el for el in pair if el in ROUTE_B_ELEMENTS]
    if not open_f or route_b_pair(atom_a, atom_b):
        return None
    from .axial.ln_diatomic import PARTNER_ACCEPTS
    from .axial.ln_diatomic import OPEN_D_PARTNERS
    return (f"ROUTE_B_NOT_AVAILABLE: open-f element {open_f[0]}: route B covers Ce-Yb and Pa-Lr with "
            f"{'/'.join(sorted(PARTNER_ACCEPTS))} (ionic axial model), {'/'.join(GENERAL_PARTNERS)} "
            f"(aufbau scout), {'/'.join(OPEN_D_PARTNERS)} and the f elements (two open shells); "
            f"no partner beyond Lr")


def screen_candidates(element: str, charge: int, partner: str = "O"):
    """f^(k-ns-nd) 6s^ns 5d^nd (ns = 0..2, nd = 0..1) of Ln^(v+q)+ X^v- (``ln_diatomic``)."""
    from .axial.ln_diatomic import screen_candidates as general
    return general(element, partner, charge, max_nd=1)


@dataclass(frozen=True)
class PointSpec:
    element: str
    config: dict              # LnConfig fields
    r: float
    basis: str                # D, T, Q
    methods: tuple = ("ccsd(t)",)
    freeze_f: bool = False
    cv: bool = False
    so: bool = False
    partner: str = "O"

    def key(self) -> str:
        label = _config(self).label()
        kind = "so" if self.so else ("cv" if self.cv else "")
        basis = self.basis + (DZ_BASIS_REVISION if self.basis == "D" else "")
        return (f"{self.element}{self.partner}_{label.replace(' ', '_')}_{kind}{basis}_{self.r:.4f}_"
                f"{'+'.join(self.methods)}{'_frozenf' if self.freeze_f else ''}")

    def reserve_mb(self) -> float:
        return point_memory_mb(self.element, self.basis, self.cv, self.so, self.partner)


def _basis_sizes(element: str, basis: str, cv: bool, so: bool, partner: str = "O") -> tuple[int, int, int]:
    """(AOs, frozen orbitals, electrons of the neutral) of Ln-X in this basis."""
    from pyscf import gto
    from .adaptive.stage3_execution import valence_frozen_core_orbitals
    from .axial.ln_diatomic import cv_frozen_orbitals, partner_basis, partner_cv_frozen
    from .axial.ln_oxide import _ln_basis
    mol = gto.M(atom=f"{element} 0 0 0; {partner} 0 0 {R_SCREEN_ANGSTROM}", verbose=0,
                basis={element: _ln_basis(element, basis, uncontract=so, cv=cv),
                       partner: partner_basis(partner, basis, cv)},
                spin=(gto.charge(element) + gto.charge(partner)) % 2)
    nfz = cv_frozen_orbitals(element) + partner_cv_frozen(partner) if cv else valence_frozen_core_orbitals(mol)
    return mol.nao_nr(), nfz, mol.nelectron


_SIZES: dict = {}


def point_memory_mb(element: str, basis: str, cv: bool = False, so: bool = False, partner: str = "O") -> float:
    key = (element, basis, cv, so, partner)
    if key not in _SIZES:
        _SIZES[key] = _basis_sizes(element, basis, cv, so, partner)
    nao, nfz, nel = _SIZES[key]
    cholesky = 6 * CHOLESKY_VECTORS_PER_AO * nao ** 3 * 8 / 1e6
    if so:
        # Virtual spinors below the 5 Eh cutoff ~ those of the contracted basis (TbO unc-aDZ:
        # 137 kept, 2 x 107 contracted AOs - 73 electrons = 141; measured peak 17.1 GB).  UO
        # unc-aDZ keeps 168 against 145 (peak 34 GB): the point raises its reservation to the
        # exact GCCSD need once the GHF has fixed the kept spinors (axial.soc.ghf_cc), so this
        # is the start reservation.  The MO Cholesky vectors are counted since 2026-12-02.
        if (element, basis, cv, False, partner) not in _SIZES:
            _SIZES[(element, basis, cv, False, partner)] = _basis_sizes(element, basis, cv, False, partner)
        nao_contracted = _SIZES[(element, basis, cv, False, partner)][0]
        nocc, nvir = nel + 1 - 2 * nfz, max(2 * nao_contracted - nel - 1, 1)
        gccsd = min(SO_GUARD_GB * 1e3, 8 * (nvir ** 4 + 2 * nocc * nvir ** 3) / 1e6)
        mo_vectors = 6 * CHOLESKY_VECTORS_PER_AO * nao * (nocc + nvir) ** 2 * 8 / 1e6
        return INTEGRAL_OVERHEAD * gccsd + mo_vectors + cholesky + SO_BASE_MB
    n = nao - nfz
    from .axial.cc import symcc_engine
    if symcc_engine():
        # m-blocked CCSD(T): allowed integral blocks (<= 1/5 of the dense arrays; vvvv keeps
        # 1/8 - 1/11 on axial orbitals), dense (T) blocks of n_v^3 n_o, MO Cholesky vectors.
        no = (nel + 1) // 2 - nfz
        nv = n - no
        blocked = 3 * n ** 4 * 8 / 1e6 / 5
        triples = 6 * nv ** 3 * no * 8 / 1e6
        mo_vectors = 4 * CHOLESKY_VECTORS_PER_AO * nao * n ** 2 * 8 / 1e6
        return INTEGRAL_OVERHEAD * (blocked + triples) + mo_vectors + cholesky
    return INTEGRAL_OVERHEAD * 3 * n ** 4 * 8 / 1e6 + cholesky


def _config(spec: PointSpec):
    from .axial.ln_diatomic import LnXConfig
    fields = {k: tuple(v) if isinstance(v, list) else v for k, v in spec.config.items()}
    if fields.get("rest"):
        fields["rest"] = tuple(tuple(int(x) for x in t) for t in fields["rest"])
    return LnXConfig(**fields)


def compute_point(spec: PointSpec) -> dict:
    """One axial point (SCF + CC, or the SO increment) as a JSON record; failures recorded."""
    t0 = time.time()
    try:
        rec = _compute_point(spec)
    except Exception as exc:  # noqa: BLE001 - recorded (not cached), never raised into the point pool
        import traceback
        rec = {"status": f"{POINT_ERROR}: {type(exc).__name__}: {exc}"[:400],
               "traceback": traceback.format_exc()[-2000:]}
    return {"spec": {**asdict(spec), "methods": list(spec.methods)}, "seconds": time.time() - t0, **rec}


POINT_ERROR = "POINT_ERROR"   # an exception inside a point (2026-12-03): the route fails closed, a rerun retries


def _compute_point(spec: PointSpec) -> dict:
    from .axial.ln_diatomic import diatomic_point, diatomic_soc_increment
    cfg = _config(spec)
    if spec.so:
        so = diatomic_soc_increment(spec.element, spec.partner, cfg, spec.r, spec.basis, freeze_f=spec.freeze_f,
                                    virtual_cutoff=SO_VIRTUAL_CUTOFF_HARTREE)
        rec = {"status": "COMPLETED" if so.get("status") == "COMPLETED" else so.get("status", "FAILED"),
               "delta_so_hartree": (so.get("delta_so_hartree") or {}).get("ccsd(t)"),
               "delta_so_hf_hartree": (so.get("delta_so_hartree") or {}).get("hf"),
               "omega_twice": so.get("omega_twice"),
               # computed under the energy-stable GHF criterion (``stale`` recomputes older GHF failures)
               "ghf_rule": "energy_stable",
               "ghf": {k: so[k] for k in ("sf", "so") if isinstance(so.get(k), dict)} or
                      {k: so[k] for k in ("ghf_grad", "ghf_cycles") if k in so}}
    else:
        p = diatomic_point(spec.element, spec.partner, cfg, spec.r, spec.basis, spec.methods,
                           freeze_f=spec.freeze_f, cv=spec.cv, max_cycle=300)
        ok = p.converged and (p.cc_status == "CONVERGED" or not spec.methods)
        rec = {"status": "COMPLETED" if ok else ("SCF_NOT_CONVERGED" if not p.converged else "CC_NOT_CONVERGED"),
               "e_scf": p.e_scf, "scf_converged": p.converged, "correlation": p.correlation,
               "cc_status": p.cc_status, "cc_diagnostics": p.cc_diagnostics, "s2": p.s2,
               "f_purity": p.f_purity, "scf_model": p.scf_model, "scf_solver": getattr(p, "scf_solver", "DIIS")}
    return rec


def accepted(rec: dict) -> dict:
    """The CC acceptance rule applied to a point record, cached ones included: a CC solution with
    max |t1| above axial.cc.MAX_T1_ACCEPTED counts as not converged (records cached before the
    rule: UO 2026-12-05, spurious roots of the shifted retry with max |t1| up to 1.76).  The
    record on disk stays as it is."""
    from .axial.cc import MAX_T1_ACCEPTED
    if rec.get("status") != "COMPLETED":
        return rec
    worst = max((float(v.get("max_t1")) for v in (rec.get("cc_diagnostics") or {}).values()
                 if isinstance(v, dict) and v.get("max_t1") is not None), default=0.0)
    if worst > MAX_T1_ACCEPTED:
        return {**rec, "status": "CC_NOT_CONVERGED",
                "cc_status": f"REJECTED: max |t1| {worst:.2f} > {MAX_T1_ACCEPTED} (not the root of the reference)"}
    return rec


def stale(rec: dict) -> bool:
    """Failed records from before a rescue existed, recomputed instead of reused: an SCF failure
    stored before the SCF rescue chain had SGM (no ``scf_solver``; UO / TbF / UC route tests:
    136 / 218 / 149 such points) and a GHF failure of an SO point stored before the energy-stable
    GHF criterion (no ``ghf_rule``; UO 2026-12-09: both charges SO_FAILED)."""
    status = str(rec.get("status", ""))
    if status == "SCF_NOT_CONVERGED" and "scf_solver" not in rec:
        return True
    return status.startswith("GHF_") and status.endswith("_NOT_CONVERGED") and "ghf_rule" not in rec


def cached_point(spec: PointSpec, cache: Path, fn: Callable[[PointSpec], dict] = compute_point) -> dict:
    path = Path(cache) / f"{spec.key()}.json"
    if path.is_file():
        rec = json.loads(path.read_text())
        if not stale(rec):
            return accepted(rec)
    from .point_timing import timed_point
    with timed_point(Path(cache).parent if fn is compute_point else None, stage="route_b", request_id=spec.key(),
                     basis=spec.basis, method="so" if spec.so else ("+".join(spec.methods) or "scf"), cv=spec.cv,
                     estimate_mb=round(spec.reserve_mb())) as timing:
        rec = fn(spec)
        timing["status"] = rec.get("status")
    if str(rec.get("status", "")).startswith(POINT_ERROR):
        return rec
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(rec, default=float))
    return rec


def _run_points(specs: list[PointSpec], cache: Path, fn) -> list[dict]:
    """Points on the shared pool, each reserving its estimate at the memory gate."""
    from .point_pool import run_parallel
    if not specs:
        return []
    return run_parallel(cached_point, [(s, cache, fn) for s in specs],
                        reserve_mb=[s.reserve_mb() for s in specs], hold_reservations=True)


def total(rec: Mapping[str, Any], method: str = "ccsd(t)") -> float:
    return float(rec["e_scf"]) + float(rec["correlation"][method])


def f_arrangement_unique(cfg) -> bool:
    """No other Hund high-spin f arrangement with the same alpha and beta counts has the same
    M_L: the determinant is then the only one of its (f count, M_L, M_S) and can be a single-
    reference state.  Otherwise it mixes with the others in the axial field (TbO 4f9, 2026-11-28:
    every unique determinant converged in CCSD, the 13 non-converging ones were all non-unique)."""
    import itertools
    ms = range(-3, 4)
    na, nb = len(cfg.f_alpha), len(cfg.f_beta)
    count = sum(1 for a in itertools.combinations(ms, na) for b in itertools.combinations(ms, nb)
                if sum(a) + sum(b) == cfg.m_l)
    return count == 1


def scout_f_counts(element: str, partner: str, charge: int) -> list[int]:
    """f counts N-SCOUT_F_BELOW .. N-1 of the aufbau scout (N: metal electrons beyond its core)."""
    from .axial.ln_diatomic import F_SERIES, Z, rest_electrons, series_of
    n = Z[element] - F_SERIES[series_of(element)].core
    return [nf for nf in range(n - SCOUT_F_BELOW, n) if 0 <= nf <= 14 and rest_electrons(element, partner, charge, nf) >= 0]


def covalent_distance(element: str, partner: str) -> float:
    """Sum of the covalent radii (Angstrom), rounded to the walk step: the scout distance."""
    from pyscf.data import elements, radii
    from pyscf.lib.parameters import BOHR
    r = sum(radii.COVALENT[elements.charge(el)] * BOHR for el in (element, partner))
    return round(round(r / WALK_STEP_ANGSTROM) * WALK_STEP_ANGSTROM, 4)


def partner_counts(partner: str) -> list[int]:
    """Electron counts of the partner's open shell for the scout: an open-d transition metal
    k-2 .. k (k: electrons beyond its core, Fe d6 d7 d8, W d4 d5 d6 on [Xe]4f14), an f element
    N-SCOUT_F_BELOW .. N-1 as for the metal (Th f0 .. f3: 6d2 7s2 is f0, U f2 .. f5)."""
    from .axial.ln_diatomic import F_SERIES, atomic_number, is_f_element, partner_core, partner_shell, series_of
    shell = partner_shell(partner)
    if not shell:
        return [0]
    cap = 2 * (2 * "spdf".index(shell[-1]) + 1)
    if is_f_element(partner):
        n = atomic_number(partner) - F_SERIES[series_of(partner)].core
        return [k for k in range(n - SCOUT_F_BELOW, n) if 0 <= k <= cap]
    k = atomic_number(partner) - partner_core(atomic_number(partner))
    return [c for c in range(k - 2, k + 1) if 0 <= c <= cap]


def scout_task(element: str, partner: str, charge: int, nf: int, r: float, cache: str, scout_fn=None,
               n_p: int = 0, orient: int = 1) -> dict:
    """One aufbau scout (``axial.rest_scout.scout_f_count``), cached as JSON; a failure is
    returned but not cached."""
    tag = f"_p{n_p}{'+' if orient > 0 else '-'}" if partner_model(partner) == "open_shell" else ""
    path = Path(cache) / f"scout_{element}{partner}_q{charge}_f{nf}{tag}_{r:.4f}.json"
    if path.is_file():
        return json.loads(path.read_text())
    t0 = time.time()
    try:
        if scout_fn is None:
            from .axial.rest_scout import scout_f_count
            scout_fn = scout_f_count
        kw = {"n_p": n_p, "orient": orient} if tag else {}
        rec = {"status": "COMPLETED", **scout_fn(element, partner, charge, nf, r, **kw)}
    except Exception as exc:  # noqa: BLE001 - recorded, the screen goes on without this f count
        return {"status": "FAILED", "error": repr(exc), "charge": charge, "nf": nf, "r": r, "n_p": n_p, "orient": orient}
    rec["seconds"] = time.time() - t0
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(rec, default=float))
    return rec


def run_scouts(element: str, partner: str, charges, r: float, cache: Path, scout_fn=None, nfs=None,
               p_counts=None, orients=(1, -1)) -> list[dict]:
    """Scouts of every (charge, f count) and, with a partner shell, partner count and spin
    orientation (parallel / antiparallel to the f shell)."""
    from .point_pool import run_parallel
    open_shell = partner_model(partner) == "open_shell"
    variants = ([(n, o) for n in (p_counts if p_counts is not None else partner_counts(partner)) for o in orients]
                if open_shell else [(0, 1)])
    jobs = [(element, partner, q, nf, round(r, 4), str(cache), scout_fn, n_p, o)
            for q in charges for nf in (nfs if nfs is not None else scout_f_counts(element, partner, q))
            for n_p, o in variants]
    return run_parallel(scout_task, jobs, reserve_mb=[point_memory_mb(element, "D", partner=partner)] * len(jobs))


def _mirror(cfg):
    from dataclasses import replace
    return replace(cfg, f_alpha=tuple(sorted((-m for m in cfg.f_alpha), reverse=True)),
                   f_beta=tuple(sorted((-m for m in cfg.f_beta), reverse=True)),
                   rest=tuple(sorted((-m, a, b) for m, a, b in cfg.rest)),
                   p_alpha=tuple(sorted((-m for m in cfg.p_alpha), reverse=True)),
                   p_beta=tuple(sorted((-m for m in cfg.p_beta), reverse=True)))


def scout_configurations(element: str, partner: str, charge: int, scouts) -> list:
    """Every Hund f arrangement of a scouted f count with each rest sector the scout selected
    for it (one of each mirror pair M_L, -M_L, the one with M_L >= 0); with a partner shell
    its scouted (maximum-M_L) arrangement and that arrangement mirrored, so the two open shells
    couple their M_L both ways."""
    from .axial.ln_diatomic import LnXConfig, f_arrangements, molecular_charge, series_of
    series, out, seen = series_of(element), [], set()
    for rec in scouts:
        if rec.get("status") != "COMPLETED" or rec.get("charge") != charge:
            continue
        p_shell = rec.get("p_shell") or ""
        pa, pb = tuple(rec.get("p_alpha") or ()), tuple(rec.get("p_beta") or ())
        p_variants = {(pa, pb), (tuple(sorted((-m for m in pa), reverse=True)), tuple(sorted((-m for m in pb), reverse=True)))}
        for sec in rec.get("sectors", ()):
            sel = sec.get("selected")
            if not sel:
                continue
            rest = tuple(tuple(int(x) for x in t) for t in sel["rest"])
            for (fa, fb), (qa, qb) in ((f, q) for f in f_arrangements(rec["nf"]) for q in sorted(p_variants)):
                cfg = LnXConfig(tuple(fa), tuple(fb), series=series, rest=rest, p_shell=p_shell, p_alpha=qa, p_beta=qb)
                mirror = _mirror(cfg)
                key = min(cfg.label(), mirror.label())
                if key in seen:
                    continue
                seen.add(key)
                cfg = cfg if cfg.m_l >= 0 else mirror
                if molecular_charge(element, partner, cfg) == charge:
                    out.append(cfg)
    return out


def scout_reference(element: str, partner: str, scouts):
    """Lowest selected sector of the neutral scouts with its maximum-M_L f determinant."""
    from .axial.ln_diatomic import LnXConfig, series_of
    best = None
    for rec in scouts:
        if rec.get("status") != "COMPLETED" or rec.get("charge") != 0:
            continue
        for sec in rec.get("sectors", ()):
            sel = sec.get("selected")
            if sel and (best is None or sel["e_scf"] < best[0]):
                best = (sel["e_scf"], LnXConfig(tuple(rec["f_alpha"]), tuple(rec["f_beta"]), series=series_of(element),
                                                rest=tuple(tuple(int(x) for x in t) for t in sel["rest"]),
                                                p_shell=rec.get("p_shell") or "", p_alpha=tuple(rec.get("p_alpha") or ()),
                                                p_beta=tuple(rec.get("p_beta") or ())))
    return None if best is None else best[1]


def screen_distance(element: str, partner: str, cache: Path, fn, ref=None, grid=R_SCAN_ANGSTROM,
                    methods: tuple = ()) -> dict:
    """Screen distance: frozen-f aDZ SCF scan (``grid``) of one neutral configuration (ionic
    model: 6s^1 without 5d where possible; aufbau partners: the scout's lowest sector), parabola
    through the lowest point and its neighbours, rounded to the walk step.  ``methods``
    ("ccsd(t)",): the same scan with CCSD(T) energies.  A minimum on the grid's edge is reported
    with ``edge`` "inner" / "outer"."""
    if ref is None:
        cfgs = screen_candidates(element, 0, partner)
        ref = (next((c for c in cfgs if c.nd == 0 and c.ns == 1), None)
               or next((c for c in cfgs if c.nd == 0), None) or cfgs[0])
    specs = [PointSpec(element, asdict(ref), r, "D", methods=tuple(methods), freeze_f=True, partner=partner)
             for r in grid]
    method = methods[0] if methods else None
    pts = {s_.r: (total(rec, method) if method else float(rec["e_scf"]))
           for s_, rec in zip(specs, _run_points(specs, cache, fn))
           if rec["status"] == "COMPLETED" and rec.get("e_scf") is not None
           and (method is None or method in (rec.get("correlation") or {}))}
    kind = method or "scf"
    if len(pts) < 3:
        return {"status": "SCAN_FAILED", "r_screen": R_SCREEN_ANGSTROM, "reference": ref.label(), "energy": kind}
    rs = sorted(pts)
    i = min(range(len(rs)), key=lambda j: pts[rs[j]])
    r0 = rs[i]
    out = {"status": "SCANNED"}
    if 0 < i < len(rs) - 1:
        x = np.array(rs[i - 1:i + 2]) - r0
        c = np.polyfit(x, [pts[r] for r in rs[i - 1:i + 2]], 2)
        if c[0] > 0:
            r0 = r0 - c[1] / (2 * c[0])
    else:
        out = {"status": "MINIMUM_AT_SCAN_EDGE", "edge": "inner" if i == 0 else "outer"}
    r_screen = round(round(r0 / WALK_STEP_ANGSTROM) * WALK_STEP_ANGSTROM, 4)
    return {**out, "r_screen": r_screen, "reference": ref.label(), "energy": kind,
            "points": {f"{r:.2f}": e for r, e in sorted(pts.items())}}


CORRELATED_SCAN_STEP_ANGSTROM = 0.1      # CCSD(T)/aDZ descent from the SCF scan minimum
CORRELATED_SCAN_EXTENSION_ANGSTROM = 3.0  # at most this far from the SCF start
CORRELATED_SCAN_R_MIN_ANGSTROM = 1.0


def bound_screen_distance(element: str, partner: str, cache: Path, fn, ref=None,
                          grid=R_SCAN_ANGSTROM) -> dict:
    """Screen distance of the correlated curve: the frozen-f SCF scan (``screen_distance``) gives
    the start r0, then frozen-f CCSD(T)/aDZ points on the lattice r0 + k CORRELATED_SCAN_STEP_ANGSTROM
    (|k| step at most CORRELATED_SCAN_EXTENSION_ANGSTROM, R >= CORRELATED_SCAN_R_MIN_ANGSTROM):
    r0 and its two neighbours, then, while the lowest point lies on an edge, one more beyond it at
    a stride that doubles every round (1, 2, 4, ... lattice steps, expanding bracket: a
    dissociative or far-out dispersion curve costs a few points instead of one per 0.1 A, TbXe
    coverage sweep 2026-12-04: CCSD(T) still falling 3.94 -> 5.34 A after 14 points), then, once
    bracketed, the parabola vertex through the lowest point and its computed neighbours while
    these are more than one step apart, and finally the lattice neighbours of the lowest point;
    ``screen_distance`` puts the parabola through it.
    HF places the minimum of ionic and covalent bonds within a few hundredths of an Angstrom but
    misses or misplaces it for dispersion- and correlation-bound pairs (noble gases, closed-shell
    s2 / d10 s2 partners: SCF repulsive or a shallow minimum far out), beyond the reach of the aTZ
    walk (WALK_MAX_STEPS x WALK_STEP_ANGSTROM).  A curve still falling at the extension limit
    returns that limit with ``edge`` (dissociative within the screen range).  If no CCSD(T) point
    converges, the SCF distance stays (status of the SCF scan, ``cc_scan`` recorded).  ``weak``:
    no SCF minimum on the long side or the CCSD(T) one more than WEAK_SHIFT_ANGSTROM away from it;
    the aTZ walk then steps WALK_STEP_WEAK_ANGSTROM (flat dispersion wells)."""
    scf = screen_distance(element, partner, cache, fn, ref=ref, grid=grid)
    if scf["status"] == "SCAN_FAILED":
        return scf
    step = CORRELATED_SCAN_STEP_ANGSTROM
    r0 = scf["r_screen"]
    k_lo = int(np.ceil((max(r0 - CORRELATED_SCAN_EXTENSION_ANGSTROM, CORRELATED_SCAN_R_MIN_ANGSTROM) - r0) / step - 1e-9))
    k_hi = int(round(CORRELATED_SCAN_EXTENSION_ANGSTROM / step))

    def r_of(k):
        return round(r0 + k * step, 4)
    ks = {-1, 0, 1}
    stride = 1
    while True:
        cc = screen_distance(element, partner, cache, fn, ref=ref, grid=tuple(r_of(k) for k in sorted(ks)),
                             methods=("ccsd(t)",))
        if cc["status"] == "SCAN_FAILED":
            return {**scf, "cc_scan": cc}
        weak = scf.get("edge") == "outer" or abs(cc["r_screen"] - r0) > WEAK_SHIFT_ANGSTROM
        pts = {int(round((float(r) - r0) / step)): e for r, e in cc["points"].items()}
        done = sorted(pts)
        i = min(range(len(done)), key=lambda j: pts[done[j]])
        k_min = done[i]
        edge = cc.get("edge")
        new: set = set()
        if edge is not None:
            new = {min(max(k_min + (stride if edge == "outer" else -stride), k_lo), k_hi)} - ks
            stride *= 2
        elif done[i + 1] - done[i - 1] > 2:
            left, right = done[i - 1], done[i + 1]
            c = np.polyfit(np.array([left, k_min, right], dtype=float), [pts[k] for k in (left, k_min, right)], 2)
            if c[0] > 0:
                new = {int(round(min(max(-c[1] / (2 * c[0]), left + 1), right - 1)))} - ks
        if edge is None and not new:
            new = {k_min - 1, k_min + 1}
        new = {k for k in new if k_lo <= k <= k_hi} - ks
        if not new:
            return {**cc, "scf_scan": scf, "weak": weak, "cc_points": len(done)}
        ks |= new


def screen_charge(element: str, charge: int, cache: Path, fn, partner: str = "O",
                  r_screen: float = R_SCREEN_ANGSTROM, cfgs=None) -> dict:
    """Steps 1-2 for one charge: SCF of every configuration (free, frozen-f where the free SCF
    slides 4f -> 5d or fails), the SCREEN_KEEP_PER_F lowest of each f count within
    SCREEN_SCF_WINDOW_EV go to CCSD(T)/aDZ; candidates within the window; configurations that
    converge nowhere block unless their SCF lies UNCONVERGED_SCF_MARGIN_EV above or, without an
    SCF of their own, their converged siblings lie far above (``unconverged_by_siblings``)."""
    if cfgs is None:
        cfgs = screen_candidates(element, charge, partner)

    def spec(c, freeze, methods=("ccsd(t)",)):
        return PointSpec(element, asdict(c), r_screen, "D", methods=methods, freeze_f=freeze, partner=partner)
    free = _run_points([spec(c, False, ()) for c in cfgs], cache, fn)
    scf = {}
    retry = []
    failed: dict[str, list] = {}
    for c, rec in zip(cfgs, free):
        purity = min((rec.get("f_purity") or {}).values(), default=1.0)
        if rec["status"] != "COMPLETED" or purity < 0.8:
            retry.append(c)
            failed.setdefault(c.label(), []).append(rec)
        else:
            scf[c.label()] = (c, False, float(rec["e_scf"]))
    for c, rec in zip(retry, _run_points([spec(c, True, ()) for c in retry], cache, fn)):
        if rec["status"] == "COMPLETED":
            scf[c.label()] = (c, True, float(rec["e_scf"]))
        else:
            failed.setdefault(c.label(), []).append(rec)
    no_scf = [c.label() for c in cfgs if c.label() not in scf]
    by_f: dict[int, list] = {}
    for c, freeze, e in scf.values():   # aufbau partners too: all rest sectors of one f count together
        by_f.setdefault(c.nf, []).append((e, c, freeze))
    kept, pruned = [], []
    for _, items in sorted(by_f.items()):
        items.sort(key=lambda t: t[0])
        e_min = items[0][0]
        per_sector: dict = {}
        for rank, (e, c, freeze) in enumerate(items):
            # ionic model: the SCREEN_KEEP_PER_F lowest of the f count; aufbau partners: the
            # SCREEN_KEEP_PER_SECTOR lowest of every rest sector (UHF favours high rest spin, TbC f8
            # 1.6-3.9 eV per spin step), each within the SCF window of the f count
            if c.rest:
                key = (c.rest_signature(), )
                per_sector[key] = per_sector.get(key, 0) + 1
                keep = per_sector[key] <= SCREEN_KEEP_PER_SECTOR
            else:
                keep = rank < SCREEN_KEEP_PER_F
            if keep and (e - e_min) * H2EV <= SCREEN_SCF_WINDOW_EV:
                kept.append((c, freeze))
            else:
                pruned.append({"label": c.label(), "scf_gap_in_f_count_ev": (e - e_min) * H2EV})
    recs = list(zip([c for c, _ in kept], _run_points([spec(c, fr) for c, fr in kept], cache, fn)))
    # a symmetry sector whose kept configurations all fail in the CC gets its lowest converged SCF
    # configuration that was not sent to the CC as a representative (rule 1 at the CC level needs
    # an accepted CCSD(T) in the sector; UC 2026-12-08: 5f4 [3,2,1,-1] ... 2S=8 rejected, its sector
    # mates at SCF +0.54 / +0.99 eV had been pruned)
    reps = sector_representatives(recs, scf, element, partner)
    if reps:
        recs += list(zip([c for c, _ in reps], _run_points([spec(c, fr) for c, fr in reps], cache, fn)))
    ok = [(c, r) for c, r in recs if r["status"] == "COMPLETED"]
    if not ok:
        return {"status": "NO_CONVERGED_CONFIGURATION", "n_screened": len(cfgs), "no_scf": no_scf}
    e0 = min(total(r) for _, r in ok)
    s0 = min(e for _, _, e in scf.values())
    rows = []
    for c, r in recs:
        row = {"label": c.label(), "config": asdict(c), "status": r["status"], "scf_model": r.get("scf_model"),
               "single_determinant_f": f_arrangement_unique(c),
               "e_scf": r.get("e_scf"), "e_ccsd_t": total(r) if r["status"] == "COMPLETED" else None,
               "freeze_f": r["spec"]["freeze_f"]}
        if row["e_ccsd_t"] is not None:
            row["gap_ev"] = (row["e_ccsd_t"] - e0) * H2EV
        if r.get("e_scf") is not None and r.get("scf_converged"):
            row["scf_gap_ev"] = (float(r["e_scf"]) - s0) * H2EV
        rows.append(row)
    blocking = [row["label"] for row in rows if row["status"] != "COMPLETED"
                and (row.get("scf_gap_ev") is None or row["scf_gap_ev"] < UNCONVERGED_SCF_MARGIN_EV)]
    blocking, by_sector_cc = failed_cc_by_sector(blocking, rows, recs, element, partner)
    unconverged = [c for c in cfgs if c.label() not in scf]
    no_scf_blocking, cleared = unconverged_by_siblings(unconverged, [(c, e) for c, _, e in scf.values()], s0)
    still = [c for c in unconverged if c.label() in set(no_scf_blocking)]
    no_scf_blocking, by_sector, by_stall = unconverged_by_sector(
        still, failed, [c for c, _, _ in scf.values()], s0, element, partner)
    blocking += no_scf_blocking
    candidates = sorted((row for row in rows if row.get("gap_ev") is not None and row["gap_ev"] <= SCREEN_WINDOW_EV),
                        key=lambda row: row["gap_ev"])
    return {"status": "BLOCKED_UNCONVERGED" if blocking else "SCREENED", "rows": rows,
            "candidates": candidates, "blocking": blocking, "n_screened": len(cfgs),
            "pruned_by_scf": pruned, "r_screen": r_screen, "no_scf": no_scf, "cleared_by_siblings": cleared,
            "cleared_by_sector": by_sector, "cleared_by_sector_cc": by_sector_cc,
            "cleared_without_converged_scf": by_stall}


def screen_group(c) -> tuple:
    """Configurations that differ only in the arrangement of their f electrons and in the m
    of their other open-shell electrons: same f count, same 6s / 5d / rest / partner-shell
    occupation counts."""
    return (c.nf, c.ns, c.nd, c.n_rest, c.p_shell, c.n_p)


def unconverged_by_siblings(unconverged, converged, s0: float) -> tuple[list, list]:
    """(still blocking, cleared) for configurations whose SCF converges nowhere.  Without an
    energy of their own they block, unless the lowest converged configuration of their
    ``screen_group`` lies more than UNCONVERGED_SCF_MARGIN_EV + SIBLING_SPREAD_EV above the
    lowest SCF of the charge: the group's members differ only by the f arrangement and the
    ligand-field m of the rest electrons, whose SCF spread inside one group stays below
    SIBLING_SPREAD_EV, so the unconverged member lies above the margin too (TbF, 2026-12-04:
    the blocking 4f10 / 4f10 5d1 / 4f11 arrangements of an f count 14.6 / 14.7 / 29.6 eV up)."""
    group_min: dict = {}
    for c, e in converged:
        k = screen_group(c)
        group_min[k] = min(group_min.get(k, e), e)
    blocking, cleared = [], []
    for c in unconverged:
        e = group_min.get(screen_group(c))
        gap = None if e is None else (e - s0) * H2EV
        if gap is not None and gap >= UNCONVERGED_SCF_MARGIN_EV + SIBLING_SPREAD_EV:
            cleared.append({"label": c.label(), "sibling_scf_gap_ev": gap})
        else:
            blocking.append(c.label())
    return blocking, cleared


def sector_representatives(recs: list, scf: Mapping[str, tuple], element: str, partner: str) -> list:
    """(configuration, frozen f) of the lowest converged SCF configuration not yet sent to the CC,
    for every symmetry sector in which every configuration sent to the CC failed."""
    sector = lambda c: symmetry_sector(c, partner, element)
    done = {c.label() for c, _ in recs}
    accepted_sectors = {sector(c) for c, r in recs if r.get("status") == "COMPLETED"}
    need = {sector(c) for c, r in recs if r.get("status") != "COMPLETED"} - accepted_sectors
    reps = []
    for sec in sorted(need, key=str):
        mates = sorted(((e, c.label(), c, freeze) for c, freeze, e in scf.values()
                        if c.label() not in done and sector(c) == sec), key=lambda t: (t[0], t[1]))
        if mates:
            reps.append((mates[0][2], mates[0][3]))
    return reps


def failed_cc_by_sector(blocking: list, rows: list, recs: list, element: str, partner: str) -> tuple[list, list]:
    """Rule 1 one level up, for configurations whose SCF converged but whose CCSD did not
    (CC_NOT_CONVERGED, the max |t1| rejection included): a configuration of the same symmetry
    sector with an accepted CCSD(T) represents the sector, so the failed one does not block.
    UO 2026-12-08: 5f2 [3,1] 7s 6d(m=2) and 5f2 [3,1] 7s2 6d(m=2) converge in the SCF but their
    CCSD turns them (max |t1| 0.78 / 0.63) towards the f <-> d swapped 5f2 [3,2] ... 6d(m=1)
    solution of the same block occupation, which is a candidate."""
    configs = {c.label(): c for c, _ in recs}
    accepted = {}
    for row in rows:
        if row["status"] == "COMPLETED" and row["label"] in configs:
            accepted.setdefault(symmetry_sector(configs[row["label"]], partner, element), row["label"])
    still, cleared = [], []
    for label in blocking:
        c = configs.get(label)
        rep = None if c is None else accepted.get(symmetry_sector(c, partner, element))
        if rep is not None and rep != label:
            cleared.append({"label": label, "sector_represented_by": rep})
        else:
            still.append(label)
    return still, cleared


def symmetry_sector(c, partner: str, element: str) -> tuple:
    """The determinant's symmetry sector: (alpha, beta) occupation of every m block."""
    from .axial.ln_diatomic import molecular_occupation
    return tuple(sorted(molecular_occupation(c, partner, element).items()))


def unconverged_by_sector(unconverged, failed: Mapping[str, list], converged, s0: float, element: str,
                          partner: str) -> tuple[list, list, list]:
    """(still blocking, cleared by sector, cleared without a converged SCF) for configurations whose
    SCF converges nowhere and for which SGM found no stationary point (scf_solver
    SGM_NO_STATIONARY_POINT in a record: no determinant of that orbital character exists at
    this geometry, the SCF slides into another solution of the same symmetry).
    Rule 1: a converged configuration with the same symmetry sector (identical occupation of every
    m block and spin) represents the sector -> not blocking (UO 2026-12-05: 12 anion 5f2 7s2 6d1
    and one neutral 5f1 m=0 7s2 6d1 m=2 arrangement, whose f <-> d swapped siblings converge).
    Rule 2: without such a sibling, every stalled SCF energy of the configuration (free, frozen f,
    after SGM) lies more than UNCONVERGED_SCF_MARGIN_EV + STALLED_SCF_SAFETY_EV above the lowest
    SCF -> not blocking, but listed for a warning (no variational bound without convergence; UO
    neutral 5f1 m=0 7s2 6d1 m=0: MOM, IMOM, aufbau and SGM all stall 7.1-7.2 eV up)."""
    sectors = {symmetry_sector(c, partner, element): c.label() for c in converged}
    blocking, by_sector, by_stall = [], [], []
    for c in unconverged:
        recs = failed.get(c.label(), [])
        no_point = any(r.get("scf_solver") == "SGM_NO_STATIONARY_POINT" for r in recs)
        sibling = sectors.get(symmetry_sector(c, partner, element))
        energies = [float(r["e_scf"]) for r in recs if r.get("e_scf") is not None]
        if no_point and sibling is not None:
            by_sector.append({"label": c.label(), "sector_represented_by": sibling})
        elif no_point and energies and (min(energies) - s0) * H2EV >= UNCONVERGED_SCF_MARGIN_EV + STALLED_SCF_SAFETY_EV:
            by_stall.append({"label": c.label(), "stalled_scf_gap_ev": (min(energies) - s0) * H2EV})
        else:
            blocking.append(c.label())
    return blocking, by_sector, by_stall


def quartic_minimum(points: Mapping[float, float], masses: tuple[float, float]) -> dict:
    """R_e, E_min, omega_e and harmonic ZPE from a quartic through the five points around
    the lowest one (Angstrom, Hartree)."""
    rs = sorted(points)
    i = min(range(len(rs)), key=lambda j: points[rs[j]])
    five = rs[i - 2:i + 3]
    c = np.polyfit(np.array(five) - five[2], [points[x] for x in five], 4)
    step = max(abs(five[1] - five[0]), 1e-6)
    roots = [z.real for z in np.roots(np.polyder(c)) if abs(z.imag) < 1e-10 and abs(z.real) <= 2 * step]
    dr = min(roots, key=lambda z: np.polyval(c, z))
    k2 = np.polyval(np.polyder(c, 2), dr)
    mu = masses[0] * masses[1] / sum(masses) * AMU_TO_ME
    omega = np.sqrt(k2 / ANG_TO_BOHR ** 2 / mu)
    return {"r_e": float(five[2] + dr), "e_min": float(np.polyval(c, dr)), "omega_cm1": float(omega * CM1_PER_HARTREE),
            "zpe_ev": float(0.5 * omega * H2EV), "r_grid": rs}


def walk_minimum(element: str, row: Mapping[str, Any], cache: Path, fn, masses, partner: str = "O",
                 r_screen: float = R_SCREEN_ANGSTROM, step: float = WALK_STEP_ANGSTROM) -> dict:
    """Step 4: aTZ downhill walk from the screen distance (five points around the lowest)."""
    pts = {round(r_screen + d * step, 4): None for d in (-2, -1, 0, 1, 2)}
    for _ in range(WALK_MAX_STEPS):
        missing = [r for r, e in pts.items() if e is None]
        for r, rec in zip(missing, _run_points([PointSpec(element, row["config"], r, "T", freeze_f=row["freeze_f"],
                                                          partner=partner)
                                                for r in missing], cache, fn)):
            if rec["status"] != "COMPLETED":
                raise RuntimeError(f"{row['label']} aTZ R={r:.4f}: {rec['status']}")
            pts[r] = total(rec)
        rs = sorted(pts)
        i = min(range(len(rs)), key=lambda j: pts[rs[j]])
        if 2 <= i <= len(rs) - 3:
            break
        pts[round(rs[0] - step if i < 2 else rs[-1] + step, 4)] = None
    else:
        raise RuntimeError(f"{row['label']}: no aTZ minimum within {WALK_MAX_STEPS} steps")
    return quartic_minimum(pts, masses)


def so_spec(element: str, row: Mapping[str, Any], r: float, partner: str = "O") -> PointSpec:
    return PointSpec(element, row["config"], round(r, 4), "D", methods=(), freeze_f=row["freeze_f"], so=True,
                     partner=partner)


def state_energies(element: str, row: Mapping[str, Any], r_e: float, cache: Path, fn, partner: str = "O") -> dict:
    """Step 5 at R_e for one selected configuration."""
    r = round(r_e, 4)
    tz_spec = PointSpec(element, row["config"], r, "T", freeze_f=row["freeze_f"], partner=partner)
    qz_spec = PointSpec(element, row["config"], r, "Q", freeze_f=row["freeze_f"], partner=partner)
    dz_spec = PointSpec(element, row["config"], r, "D", methods=("ccsd(t)", "ccsdt"), freeze_f=row["freeze_f"],
                        partner=partner)
    cv_spec = PointSpec(element, row["config"], r, "T", freeze_f=row["freeze_f"], cv=True, partner=partner)
    specs = [tz_spec, dz_spec, so_spec(element, row, r, partner)]
    # aQZ and the core-valence point only when they fit the per-point limit; otherwise the
    # CBS estimate is aTZ (bound: the DZ -> TZ change) and Delta_CV is missing (allowance).
    with_qz = qz_spec.reserve_mb() <= POINT_LIMIT_MB
    with_cv = cv_spec.reserve_mb() <= POINT_LIMIT_MB
    specs += ([qz_spec] if with_qz else []) + ([cv_spec] if with_cv else [])
    recs = dict(zip([s.key() for s in specs], _run_points(specs, cache, fn)))
    failed = [k for k, rec in recs.items() if rec["status"] != "COMPLETED"]
    if failed:
        return {"status": "POINTS_FAILED", "failed": failed}
    tz, dz, so = recs[tz_spec.key()], recs[dz_spec.key()], recs[so_spec(element, row, r, partner).key()]
    out = {"status": "COMPLETED", "r_e": r, "e_tz": total(tz), "e_dz": total(dz),
           "delta_t": dz["correlation"]["ccsdt"] - dz["correlation"]["ccsd(t)"],
           "delta_so": float(so["delta_so_hartree"]), "omega_twice": so.get("omega_twice"),
           "qz_computed": with_qz, "cv_computed": with_cv,
           "memory_mb": {"Q": qz_spec.reserve_mb(), "CV": cv_spec.reserve_mb()}}
    if with_qz:
        qz = recs[qz_spec.key()]
        out["e_qz"] = total(qz)
        out["e_cbs"] = float(qz["e_scf"]) + (4 ** 3 * qz["correlation"]["ccsd(t)"]
                                            - 3 ** 3 * tz["correlation"]["ccsd(t)"]) / (4 ** 3 - 3 ** 3)
    else:
        out["e_cbs"] = total(tz)
    if with_cv:
        cv = recs[cv_spec.key()]
        out["delta_cv"] = cv["correlation"]["cv_ccsd(t)"] - cv["correlation"]["val_ccsd(t)"]
    return out


def select_charge(element: str, charge: int, screen: Mapping[str, Any], cache: Path, fn, masses,
                  partner: str = "O", so_only: bool = False) -> dict:
    """Steps 3-4: lowest Omega among the candidates, aTZ minimum, competitor recheck
    (``so_only``: stop after the SO ranking, status SO_RANKED)."""
    cands = list(screen["candidates"])
    r_screen = screen.get("r_screen", R_SCREEN_ANGSTROM)
    sos = _run_points([so_spec(element, row, r_screen, partner) for row in cands], cache, fn)
    ranked = []
    for row, so in zip(cands, sos):
        if so["status"] != "COMPLETED":
            return {"status": "SO_FAILED", "config": row["label"], "reason": so["status"]}
        ranked.append({**row, "delta_so_screen": float(so["delta_so_hartree"]),
                       "e_screen_so": row["e_ccsd_t"] + float(so["delta_so_hartree"])})
    ranked.sort(key=lambda row: row["e_screen_so"])
    selected, history = ranked[0], []
    if so_only:
        return {"status": "SO_RANKED", "ranked": ranked}
    for _ in range(2):
        try:
            mn = walk_minimum(element, selected, cache, fn, masses, partner, r_screen,
                              screen.get("walk_step", WALK_STEP_ANGSTROM))
        except RuntimeError as exc:    # an aTZ point failed or no minimum within reach: fail closed
            return {"status": "WALK_FAILED", "config": selected["label"], "reason": str(exc)}
        history.append({"label": selected["label"], **mn})
        e_sel = mn["e_min"] + selected["delta_so_screen"]
        rivals = [row for row in ranked if row is not selected
                  and (row["e_screen_so"] - selected["e_screen_so"]) * H2EV <= COMPETITOR_RECHECK_EV]
        checks = []
        for row, rec in zip(rivals, _run_points([PointSpec(element, row["config"], round(mn["r_e"], 4), "T",
                                                           freeze_f=row["freeze_f"], partner=partner)
                                                 for row in rivals], cache, fn)):
            if rec["status"] != "COMPLETED":
                return {"status": "COMPETITOR_FAILED", "config": row["label"], "reason": rec["status"]}
            checks.append({**row, "gap_tz_so_ev": (total(rec) + row["delta_so_screen"] - e_sel) * H2EV})
        lower = [c for c in checks if c["gap_tz_so_ev"] < 0.0]
        if not lower:
            return {"status": "SELECTED", "selected": selected, "minimum": mn, "competitors": checks,
                    "ranked": ranked, "history": history}
        selected = min(lower, key=lambda c: c["gap_tz_so_ev"])
    return {"status": "SELECTION_NOT_STABLE", "history": history}


def assemble(neutral: Mapping[str, Any], anion: Mapping[str, Any], sel_n: Mapping[str, Any],
             sel_a: Mapping[str, Any]) -> dict:
    """EA_0 and its worst-case interval from the two states (Hartree inputs)."""
    ea = lambda key: (neutral[key] - anion[key]) * H2EV
    ea_cbs = ea("e_cbs")
    both_qz = neutral.get("qz_computed", True) and anion.get("qz_computed", True)
    both_cv = neutral.get("cv_computed", True) and anion.get("cv_computed", True)
    terms = {"ea_cbs_ev": ea_cbs if both_qz else ea("e_tz"),
             "delta_t_ev": ea("delta_t"),
             "delta_cv_ev": ea("delta_cv") if both_cv else 0.0,
             "delta_so_ev": ea("delta_so"),
             "delta_zpe_ev": sel_n["minimum"]["zpe_ev"] - sel_a["minimum"]["zpe_ev"]}
    # CBS: half the TZ -> CBS(T/Q) change; without aQZ the whole DZ -> TZ change.
    cbs_bound = (0.5 * abs(ea_cbs - ea("e_qz")) if both_qz else abs(ea("e_tz") - ea("e_dz")))
    bounds = {"cbs": cbs_bound,
              "delta_t": 0.5 * abs(terms["delta_t_ev"]),
              "beyond_ccsdt": max(Q_ALLOWANCE_MIN_EV, abs(terms["delta_t_ev"])),
              # missing Delta_CV: Ln IP validation (Pr +0.015, Yb +0.008 eV) doubled
              "delta_cv": 0.25 * abs(terms["delta_cv_ev"]) + 0.005 if both_cv else 0.03,
              "delta_so": 0.3 * abs(terms["delta_so_ev"]),
              "delta_zpe": 0.2 * abs(terms["delta_zpe_ev"]) + 0.001}
    ea0 = ea_cbs + sum(terms[k] for k in ("delta_t_ev", "delta_cv_ev", "delta_so_ev", "delta_zpe_ev"))
    half = sum(bounds.values())
    lower, upper = ea0 - half, ea0 + half
    # A competitor of either charge closer than the bounds could be the lowest level instead:
    # EA = E0(neutral) - E0(anion), so a lower neutral lowers, a lower anion raises EA_0.
    widen = {}
    for role, sel, sign in (("neutral", sel_n, -1.0), ("anion", sel_a, +1.0)):
        gaps = [c["gap_tz_so_ev"] for c in sel.get("competitors", ()) if c["gap_tz_so_ev"] < half]
        if gaps:
            shift = half - min(gaps)
            widen[role] = shift
            if sign < 0:
                lower -= shift
            else:
                upper += shift
    return {"ea0_ev": ea0, "ea0_lower_ev": lower, "ea0_upper_ev": upper, "terms": terms, "bounds_ev": bounds,
            "competitor_widening_ev": widen, "qz_computed": both_qz, "cv_computed": both_cv}


def run_route_b(*, element: str, output_dir: Path, point_fn: Callable[[PointSpec], dict] = compute_point,
                partner: str = "O", scout_fn=None, stop_after: str | None = None) -> dict:
    """The whole route for one Ln-X pair; writes route_b.json and returns the record.

    Fail fast (2026-12-08): the two charges run side by side but in phases (screen, SO ranking,
    aTZ selection, R_e energies); a phase starts only when both charges have passed the one
    before, so a charge that cannot be resolved stops the other before its expensive points
    (TbF 2026-12-08 computed the anion's aQZ / CV / SO points, 8.3 h and 63 GB for the aQZ
    alone, while the neutral screen was blocked).  A screen larger than
    MAX_SCREEN_CONFIGURATIONS per charge is not started (UNRESOLVED, SCREEN_TOO_LARGE).
    ``stop_after`` "screen" / "so" (coverage sweeps): stop after the configuration screen /
    after the SO ranking of the candidates, before the aTZ walk (status STOPPED_AFTER_SCREEN /
    _SO, or UNRESOLVED with the reason)."""
    if stop_after not in (None, "screen", "so"):
        raise ValueError(f"stop_after {stop_after!r}: None, 'screen' or 'so'")
    from pyscf.data.elements import COMMON_ISOTOPE_MASSES, charge as z_of
    output_dir = Path(output_dir)
    cache = output_dir / "points"
    masses = (COMMON_ISOTOPE_MASSES[z_of(element)], COMMON_ISOTOPE_MASSES[z_of(partner)])   # most abundant isotopes
    limit = MAX_SCREEN_CONFIGURATIONS or None
    record: dict[str, Any] = {"stage": "ROUTE_B_AXIAL_LN_DIATOMIC", "element": element, "partner": partner,
                              "policy": {"r_screen_angstrom": R_SCREEN_ANGSTROM, "screen_window_ev": SCREEN_WINDOW_EV,
                                         "competitor_recheck_ev": COMPETITOR_RECHECK_EV,
                                         "unconverged_scf_margin_ev": UNCONVERGED_SCF_MARGIN_EV,
                                         "max_screen_configurations": limit},
                              "validation_metadata_used_in_computation": False}

    def done(**fields):
        record.update(fields)
        output_dir.mkdir(parents=True, exist_ok=True)
        (output_dir / "route_b.json").write_text(json.dumps(record, indent=1, default=float))
        return record

    def too_large(counts: Mapping[str, int], what: str, bound: float | None) -> dict | None:
        """The finished record (UNRESOLVED) if a charge's screen exceeds ``bound``, else None."""
        record.setdefault("screen_size", {})[what] = dict(counts)
        if bound is None or max(counts.values()) <= bound:
            return None
        sizes = " / ".join(f"{role} {n}" for role, n in counts.items())
        print(f"[ROUTE B] {element}{partner}: screen too large ({what} {sizes} configurations)", flush=True)
        return done(status="UNRESOLVED", reason=f"SCREEN_TOO_LARGE: {what} configurations {sizes} exceed "
                    f"{bound:g} per charge (screen budget {limit}); not started")

    model = partner_model(partner)
    record["partner_model"] = model
    cfgs: dict[str, list] = {}
    if model in ("aufbau", "open_shell"):
        r_cov = covalent_distance(element, partner)
        print(f"[ROUTE B] {element}{partner}: aufbau scout at R_cov = {r_cov:.2f} A", flush=True)
        from .axial.ln_diatomic import F_SERIES, Z, series_of
        n_valence = Z[element] - F_SERIES[series_of(element)].core
        mid = partner_counts(partner)
        first = run_scouts(element, partner, (0,), r_cov, cache, scout_fn, nfs=[n_valence - 2],
                           p_counts=[mid[len(mid) // 2]], orients=(1,))
        ref = scout_reference(element, partner, first)
        if ref is None:
            return done(status="UNRESOLVED", reason=f"aufbau scout at R_cov failed: {first}")
        # estimate before the scouts: configurations of the first scout x scouts of the charge
        variants = 2 * len(mid) if model == "open_shell" else 1
        n_first = len(scout_configurations(element, partner, 0, first))
        stop = too_large({role: n_first * variants * len(scout_f_counts(element, partner, q)) for role, q in CHARGES},
                         "estimated", None if limit is None else SCREEN_ESTIMATE_SLACK * limit)
        if stop:
            return stop
        grid = tuple(round(r_cov + 0.1 * i, 2) for i in range(-round(SCAN_HALF_WIDTH_ANGSTROM / 0.1),
                                                              round(SCAN_HALF_WIDTH_ANGSTROM / 0.1) + 1))
        print(f"[ROUTE B] {element}{partner}: screen distance (frozen-f aDZ SCF scan of {ref.label()})", flush=True)
        scan = bound_screen_distance(element, partner, cache, point_fn, ref=ref, grid=grid)
    else:
        cfgs = {role: screen_candidates(element, q, partner) for role, q in CHARGES}
        stop = too_large({role: len(c) for role, c in cfgs.items()}, "counted", limit)
        if stop:
            return stop
        print(f"[ROUTE B] {element}{partner}: screen distance (frozen-f aDZ SCF scan)", flush=True)
        scan = bound_screen_distance(element, partner, cache, point_fn)
    record["screen_distance"] = scan
    r_screen = scan["r_screen"]
    if model in ("aufbau", "open_shell"):
        print(f"[ROUTE B] {element}{partner}: aufbau scouts at R = {r_screen:.2f} A", flush=True)
        scouts = run_scouts(element, partner, (0, -1), r_screen, cache, scout_fn)
        record["scouts"] = [{k: v for k, v in rec.items() if k != "sectors"} | {
            "sectors": [{"n_rest": sec["n_rest"], "status": sec["status"],
                         "selected": (sec.get("selected") or {}).get("label"),
                         "e_scf": (sec.get("selected") or {}).get("e_scf")} for sec in rec.get("sectors", ())]}
            for rec in scouts]
        cfgs = {role: scout_configurations(element, partner, q, scouts) for role, q in CHARGES}
        stop = too_large({role: len(c) for role, c in cfgs.items()}, "counted", limit)
        if stop:
            return stop

    def unresolved(out: dict, reason: str) -> None:
        out.update(status="UNRESOLVED", reason=reason)

    def screen_step(role: str, q: int, out: dict) -> None:
        print(f"[ROUTE B] {element}{partner} {role}: configuration screen at R = {r_screen:.2f} A", flush=True)
        if not cfgs[role]:
            return unresolved(out, f"no configuration for charge {q}")
        out["screen"] = screen_charge(element, q, cache, point_fn, partner, r_screen, cfgs=cfgs[role])
        out["screen"]["walk_step"] = WALK_STEP_WEAK_ANGSTROM if scan.get("weak") else WALK_STEP_ANGSTROM
        if out["screen"]["status"] != "SCREENED":
            unresolved(out, f"screen: {out['screen'].get('blocking') or out['screen']['status']}")

    def so_step(role: str, q: int, out: dict) -> None:
        print(f"[ROUTE B] {element}{partner} {role}: SO ranking", flush=True)
        out["selection"] = select_charge(element, q, out["screen"], cache, point_fn, masses, partner, so_only=True)
        if out["selection"]["status"] != "SO_RANKED":
            unresolved(out, f"selection: {out['selection']['status']}")

    def select_step(role: str, q: int, out: dict) -> None:   # the SO points come from the cache
        print(f"[ROUTE B] {element}{partner} {role}: lowest Omega, aTZ minimum", flush=True)
        out["selection"] = select_charge(element, q, out["screen"], cache, point_fn, masses, partner)
        if out["selection"]["status"] != "SELECTED":
            unresolved(out, f"selection: {out['selection']['status']}")

    def state_step(role: str, q: int, out: dict) -> None:
        sel = out["selection"]
        print(f"[ROUTE B] {element}{partner} {role}: {sel['selected']['label']} at R_e {sel['minimum']['r_e']:.4f} A "
              f"(aQZ, Delta_T, Delta_CV, Delta_SO)", flush=True)
        out["state"] = state_energies(element, sel["selected"], sel["minimum"]["r_e"], cache, point_fn, partner)
        if out["state"]["status"] != "COMPLETED":
            unresolved(out, f"R_e points: {out['state']}")
        else:
            out["status"] = "COMPLETED"

    chains: dict[str, dict] = {role: {} for role, _ in CHARGES}
    record["charges"] = chains

    def phase(name: str, step) -> list[str]:
        """``step`` for both charges side by side; the roles that ended UNRESOLVED (a crash in
        one charge is recorded, fail closed); the other charge is then not continued."""
        from concurrent.futures import ThreadPoolExecutor
        with ThreadPoolExecutor(max_workers=2) as pool:
            futures = {role: pool.submit(step, role, q, chains[role]) for role, q in CHARGES}
            for role, f in futures.items():
                try:
                    f.result()
                except Exception as exc:  # noqa: BLE001 - recorded, the route fails closed
                    import traceback
                    chains[role].update(status="UNRESOLVED", reason=f"error: {type(exc).__name__}: {exc}"[:400],
                                        traceback=traceback.format_exc()[-2000:])
        failed = [role for role, c in chains.items() if c.get("status") == "UNRESOLVED"]
        for role, c in chains.items():
            if failed and role not in failed:
                c.update(status="NOT_CONTINUED", reason=f"stopped after the {name}: {' and '.join(failed)} unresolved")
        return failed

    steps = [("screen", screen_step), ("SO ranking", so_step), ("aTZ selection", select_step),
             ("R_e energies", state_step)]
    for name, step in steps[:{"screen": 1, "so": 2, None: len(steps)}[stop_after]]:
        failed = phase(name, step)
        if failed:
            return done(status="UNRESOLVED", reason="; ".join(f"{role} {chains[role]['reason']}" for role in failed))
    if stop_after:
        for c in chains.values():
            c["status"] = "STOPPED"
        return done(status=f"STOPPED_AFTER_{stop_after.upper()}")
    result = assemble(chains["neutral"]["state"], chains["anion"]["state"],
                      chains["neutral"]["selection"], chains["anion"]["selection"])
    return done(status="CLEARED", **result)


def final_verdict(route: Mapping[str, Any]) -> dict:
    """Outcome in the format of ``final_resolver``."""
    if route.get("status") != "CLEARED":
        return {"outcome": "UNRESOLVED", "blocking": [f"route B: {route.get('reason')}"], "warnings": []}
    lo, hi = route["ea0_lower_ev"], route["ea0_upper_ev"]
    warnings = [f"route B (axial determinants, f-element diatomic); competitor widening "
                f"{route['competitor_widening_ev']}"] if route.get("competitor_widening_ev") else \
        ["route B (axial determinants, f-element diatomic)"]
    for role, chain in (route.get("charges") or {}).items():
        stalled = ((chain or {}).get("screen") or {}).get("cleared_without_converged_scf") or []
        if stalled:
            warnings.append(f"route B {role} screen: {len(stalled)} configuration(s) without a converged SCF "
                            f"excluded by stalled SCF energies (no variational bound): "
                            + ", ".join(f"{x['label']} (+{x['stalled_scf_gap_ev']:.1f} eV)" for x in stalled))
    if hi < 0.0:
        return {"outcome": "UNBOUND", "blocking": [], "warnings": warnings,
                "reason": "EA_0 interval below zero (route B)"}
    if lo <= 0.0:
        return {"outcome": "EA_NEAR_ZERO", "blocking": [], "warnings": warnings, "ea_ev": route["ea0_ev"],
                "ea_lower_ev": lo, "ea_upper_ev": hi,
                "reason": "EA_0 interval contains zero (route B)",
                "scope": "adiabatic EA_0, lowest spin-orbit levels, main isotopologue"}
    return {"outcome": "EA", "blocking": [], "warnings": warnings, "ea_ev": route["ea0_ev"],
            "ea_lower_ev": lo, "ea_upper_ev": hi,
            "scope": "adiabatic EA_0, lowest spin-orbit levels, main isotopologue"}
