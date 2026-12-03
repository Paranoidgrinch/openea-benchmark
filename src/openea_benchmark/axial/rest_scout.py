"""Aufbau scout for f-element diatomics without the ionic model (Route B, general partners).

The ionic model (``ln_diatomic.PARTNER_ACCEPTS``) fixes the partner as a closed-shell anion and
places only the metal's s and d electrons.  For electropositive or covalent partners (Li, Mg,
Al, C, Si, ...) there is no such picture.  Here the f shell stays one Hund high-spin
determinant, followed by maximum overlap with the free f-only ion (``ion_orbitals``), and every
other electron beyond the two noble-gas cores (``LnXConfig.rest``) is placed by the aufbau
principle over the m blocks:

1. start from the generic diatomic valence order (``FILL_ORDER``: sigma, sigma, pi, pi, sigma, ...);
2. converge the axial UHF with that occupation per m block (within a block the non-f orbitals
   are filled by energy);
3. if the lowest empty non-f orbital of a spin (any block) lies below the highest occupied rest
   orbital of that spin (another block), move that electron and go to 2;
4. stop when the determinant obeys the aufbau principle or an occupation repeats (then the
   lowest converged one is taken).

One sector per (f count, rest spin); the configuration screen of ``ln_oxide_route`` then
combines the sectors with every f arrangement of their f count.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .ln_diatomic import (F_SERIES, LnXConfig, embedded_start, molecular_charge, molecular_occupation,
                          partner_shell, rest_electrons, series_of, shell_arrangements)

FILL_ORDER = (0, 0, 1, -1, 0, 1, -1, 2, -2, 0, 1, -1, 2, -2, 0, 3, -3)
AUFBAU_TOL_HARTREE = 1e-3
SCOUT_F_PURITY_MIN = 0.8       # as the route's screen: every followed f orbital stays metal 4f / 5f
MAX_OUTER = 10
# An occupation that does not converge with free f orbitals and the standard level shift (0.1 Eh)
# is retried with the f orbitals of the ion frozen, level shift RESCUE_LEVEL_SHIFT and PySCF's
# gradient criterion (TbC f8 rest 4/3 at R_cov, 2026-12-02: free f oscillates at grad 5e-3 with
# shifts 0.1 and 0.5 and creeps with 1.0; frozen f with 0.5 is stationary to 1e-14 Eh, commutator
# 4e-7).  If that fails too, its frontier orbitals still propose the next occupation.
RESCUE_LEVEL_SHIFT = 0.5
RESCUE_MAX_CYCLE = 300
RESCUE_CONV_TOL_GRAD = 1e-5
# Rest spin ladder: 0/1, 2/3, ... unpaired rest electrons, climbing while the newest sector lies
# within SPIN_LADDER_STOP_EV of the lowest so far (TbC f8: 3 unpaired 2.3 eV below 1; TbO f8:
# 3 unpaired 3.1 eV above 1, stop).
SPIN_LADDER_STOP_EV = 1.0
HARTREE_EV = 27.211386245988


def initial_rest(n_alpha: int, n_beta: int) -> tuple:
    """Rest occupation of the generic diatomic valence order, alpha and beta separately."""
    occ: dict[int, list[int]] = {}
    for spin, n in ((0, n_alpha), (1, n_beta)):
        for k in range(n):
            m = FILL_ORDER[k % len(FILL_ORDER)]
            occ.setdefault(m, [0, 0])[spin] += 1
    return tuple(sorted((m, a, b) for m, (a, b) in occ.items() if a or b))


def move_electron(rest: tuple, spin: int, m_from: int, m_to: int) -> tuple:
    occ = {m: [a, b] for m, a, b in rest}
    occ[m_from][spin] -= 1
    occ.setdefault(m_to, [0, 0])[spin] += 1
    return tuple(sorted((m, a, b) for m, (a, b) in occ.items() if a or b))


@dataclass
class ScoutSetup:
    """Everything of one f determinant at one bond length that does not depend on the rest."""
    element: str
    partner: str
    f_alpha: tuple
    f_beta: tuple
    r: float
    mol: object
    ints: object
    reference: dict
    start: tuple
    f_mask: np.ndarray            # axial AOs of the metal f shell
    series: str = "Ln"
    p_shell: str = ""             # partner open shell (two open shells) and its arrangement
    p_alpha: tuple = ()
    p_beta: tuple = ()
    p_mask: np.ndarray | None = None
    extra: dict = field(default_factory=dict)

    def config(self, rest: tuple) -> LnXConfig:
        return LnXConfig(self.f_alpha, self.f_beta, series=self.series, rest=rest, p_shell=self.p_shell,
                         p_alpha=self.p_alpha, p_beta=self.p_beta)


def setup(element: str, partner: str, f_alpha, f_beta, r: float, x: str = "D", cholesky_tol: float = 1e-8,
          p_shell: str = "", p_alpha=(), p_beta=()) -> ScoutSetup:
    """Free f-only ion (core + f^n) and, with ``p_shell``, the partner ion (core + its open shell)
    embedded, molecular integrals, the open-shell orbitals to follow and the start density
    (``ln_diatomic.embedded_start``)."""
    series = series_of(element)
    fcfg = LnXConfig(tuple(f_alpha), tuple(f_beta), series=series, p_shell=p_shell, p_alpha=tuple(p_alpha),
                     p_beta=tuple(p_beta))
    from pyscf.data.elements import charge as z_of
    mol, ints, ref, start, _ = embedded_start(element, partner, fcfg, r, x, cholesky_tol=cholesky_tol,
                                              charge=0, spin=(z_of(element) + z_of(partner)) % 2)
    lval = np.concatenate([[mol.bas_angular(ib)] * (2 * mol.bas_angular(ib) + 1) * mol.bas_nctr(ib)
                           for ib in range(mol.nbas)])
    on_ln = np.arange(mol.nao_nr()) < mol.aoslice_by_atom()[0][3]
    p_mask = (~on_ln) & (lval == "spdf".index(p_shell[-1])) if p_shell else None
    return ScoutSetup(element, partner, tuple(f_alpha), tuple(f_beta), r, mol, ints, ref, start,
                      on_ln & (lval == 3), series, p_shell, tuple(p_alpha), tuple(p_beta), p_mask)


def _f_weight(st: ScoutSetup, c: np.ndarray) -> np.ndarray:
    return np.einsum("pj,pj->j", c[st.f_mask], (st.ints.ovlp @ c)[st.f_mask])


def _p_weight(st: ScoutSetup, c: np.ndarray) -> np.ndarray:
    if st.p_mask is None:
        return np.zeros(c.shape[1])
    return np.einsum("pj,pj->j", c[st.p_mask], (st.ints.ovlp @ c)[st.p_mask])


def frontier(st: ScoutSetup, res, cfg: LnXConfig) -> list[dict]:
    """Per spin: the highest occupied rest orbital and the lowest empty non-f orbital (energy, m).
    Occupied orbitals of a block are core (the lowest, ``core_per_m``), f (the block's f count
    with the largest f weight), the partner's open shell (its count with the largest weight on
    that shell) and rest; empty orbitals with f or partner-shell weight above 1/2 are not rest
    orbitals (those counts are fixed by the determinant)."""
    from .ln_diatomic import core_per_m
    core = core_per_m(st.element, st.partner)
    out = []
    for spin, f_ms, p_ms in ((0, cfg.f_alpha, cfg.p_alpha), (1, cfg.f_beta, cfg.p_beta)):
        c, e, ms = res.mo_coeff[spin], np.asarray(res.mo_energy[spin]), np.asarray(res.mo_m[spin])
        nocc = res.nocc[spin]
        fw, pw = _f_weight(st, c), _p_weight(st, c)
        homo, lumo = None, None
        for m in np.unique(ms[:nocc]):
            # the f orbitals first (largest f weight), then the core as the lowest of the others:
            # a partner's 4f14 core (Hf: -73 eV in Hf4+) may lie above the metal's occupied 4f
            block = sorted((j for j in range(nocc) if ms[j] == m), key=lambda j: e[j])
            n_f = sum(1 for x in f_ms if x == m)
            f_cols = set(sorted(block, key=lambda j: -fw[j])[:n_f])
            cols = [j for j in block if j not in f_cols][core.get(int(m), 0):]
            n_p = sum(1 for x in p_ms if x == m)
            p_cols = set(sorted((j for j in cols if j not in f_cols), key=lambda j: -pw[j])[:n_p])
            for j in cols:
                if j not in f_cols and j not in p_cols and (homo is None or e[j] > homo[0]):
                    homo = (float(e[j]), int(m))
        for j in range(nocc, len(e)):
            if fw[j] < 0.5 and pw[j] < 0.5 and (lumo is None or e[j] < lumo[0]):
                lumo = (float(e[j]), int(ms[j]))
        out.append({"homo": homo, "lumo": lumo})
    return out


def aufbau_sector(st: ScoutSetup, n_rest_alpha: int, n_rest_beta: int, *, max_outer: int = MAX_OUTER,
                  max_cycle: int = 150, verbose: bool = False) -> dict:
    """Steps 1-4 for one rest spin: the visited occupations and the aufbau determinant."""
    from .ln_oxide import f_purity
    from .scf import axial_uhf
    closed_f = dict(F_SERIES[st.series].ion_closed).get(3, 0)
    rest = initial_rest(n_rest_alpha, n_rest_beta)
    dm, visited, status = st.start, [], "MAX_OUTER"
    for _ in range(max_outer):
        cfg = st.config(rest)
        occ = molecular_occupation(cfg, st.partner, st.element)
        res = axial_uhf(st.ints, occ, dm, reference=st.reference, level_shift=0.1, follow="update",
                        max_cycle=max_cycle, diis_space=12, diis_start=2)
        model = "free"
        if not res.converged:
            model = "frozen_f"
            res = axial_uhf(st.ints, occ, st.start, reference=st.reference, level_shift=RESCUE_LEVEL_SHIFT,
                            follow="update", max_cycle=RESCUE_MAX_CYCLE, diis_space=12, diis_start=2,
                            freeze_reference=True, conv_tol_grad=RESCUE_CONV_TOL_GRAD)
        purity = f_purity(st.mol, st.ints, res, cfg, closed_f=closed_f)
        row = {"rest": [list(t) for t in rest], "label": cfg.label(), "e_scf": res.e_tot,
               "converged": bool(res.converged), "s2": res.s2, "scf_model": model,
               "f_purity_min": round(min(purity.values(), default=1.0), 3)}
        visited.append(row)
        if verbose:
            print(f"  {cfg.label()}  E = {res.e_tot:.6f}  conv {res.converged}  {model}", flush=True)
        moves = []
        for spin, fr in enumerate(frontier(st, res, cfg)):
            row[f"frontier_{'ab'[spin]}"] = fr
            if fr["homo"] and fr["lumo"] and fr["lumo"][0] < fr["homo"][0] - AUFBAU_TOL_HARTREE:
                moves.append((fr["homo"][0] - fr["lumo"][0], spin, fr["homo"][1], fr["lumo"][1]))
        if not moves:
            status = "AUFBAU" if res.converged else "SCF_NOT_CONVERGED"
            break
        _, spin, m_from, m_to = max(moves)
        rest = move_electron(rest, spin, m_from, m_to)
        if any(tuple(tuple(t) for t in v["rest"]) == rest for v in visited):
            status = "CYCLE"
            break
        ca, cb = res.mo_coeff
        dm = (ca[:, :res.nocc[0]] @ ca[:, :res.nocc[0]].T, cb[:, :res.nocc[1]] @ cb[:, :res.nocc[1]].T)
    # an f electron that left the metal's f shell (TbPb, 2026-12-03: the f beta m = 2 electron in
    # Pb 5d, the determinant then f8 under an f9 label, 3.8 eV "below" the real f9 sector)
    done = [v for v in visited if v["converged"] and v["f_purity_min"] >= SCOUT_F_PURITY_MIN]
    if status == "AUFBAU" and visited[-1]["f_purity_min"] < SCOUT_F_PURITY_MIN:
        status = "F_LOST"
    best = (visited[-1] if status == "AUFBAU" else min(done, key=lambda v: v["e_scf"]) if done else None)
    return {"status": status, "visited": visited, "selected": best,
            "n_rest": [n_rest_alpha, n_rest_beta]}


def rest_spins(n_rest: int, max_unpaired: int | None = None) -> list[tuple[int, int]]:
    """(n_alpha, n_beta) of the rest with 0/1 ... max_unpaired (default all) unpaired electrons,
    the unpaired ones parallel to the f majority spin (alpha), as in the ionic model."""
    top = n_rest if max_unpaired is None else min(n_rest, max_unpaired)
    return [((n_rest + u) // 2, (n_rest - u) // 2) for u in range(n_rest % 2, top + 1, 2)]


def partner_arrangement(partner: str, n_p: int, orient: int) -> tuple[str, tuple, tuple]:
    """(shell, alpha m values, beta m values) of the partner's open shell: its maximum-M_L Hund
    arrangement, majority spin alpha (``orient`` +1, parallel to the f shell) or beta (-1)."""
    shell = partner_shell(partner)
    if not shell:
        return "", (), ()
    pa, pb = shell_arrangements("spdf".index(shell[-1]), n_p)[0]
    return (shell, pa, pb) if orient > 0 else (shell, pb, pa)


def scout_f_count(element: str, partner: str, charge: int, nf: int, r: float, x: str = "D",
                  verbose: bool = False, n_p: int = 0, orient: int = 1) -> dict:
    """Aufbau sectors of one f count (its maximum-M_L Hund determinant) for every rest spin; with
    a partner shell for one partner count ``n_p`` and spin orientation ``orient``."""
    from .ln_diatomic import f_arrangements
    f_alpha, f_beta = f_arrangements(nf)[0]
    p_shell, p_alpha, p_beta = partner_arrangement(partner, n_p, orient)
    n_rest = rest_electrons(element, partner, charge, nf, n_p if p_shell else 0)
    record = {"element": element, "partner": partner, "charge": charge, "nf": nf, "r": r, "basis": x,
              "f_alpha": list(f_alpha), "f_beta": list(f_beta), "n_rest": n_rest, "sectors": [],
              "core": F_SERIES[series_of(element)].core, "p_shell": p_shell, "p_alpha": list(p_alpha),
              "p_beta": list(p_beta), "n_p": n_p if p_shell else 0, "orient": orient}
    if n_rest < 0:
        return record
    st = setup(element, partner, f_alpha, f_beta, r, x, p_shell=p_shell, p_alpha=p_alpha, p_beta=p_beta)
    sectors, lowest = [], None
    for na, nb in rest_spins(n_rest):
        if verbose:
            print(f"{element}{partner} q={charge} f{nf} rest {na}/{nb}", flush=True)
        sec = aufbau_sector(st, na, nb, verbose=verbose)
        sectors.append(sec)
        e = (sec.get("selected") or {}).get("e_scf")
        if e is None:
            continue
        if lowest is not None and (e - lowest) * HARTREE_EV > SPIN_LADDER_STOP_EV:
            break
        lowest = e if lowest is None else min(lowest, e)
    return {**record, "sectors": sectors}


def check_charge(element: str, partner: str, cfg: LnXConfig, charge: int) -> None:
    if molecular_charge(element, partner, cfg) != charge:
        raise ValueError(f"{cfg.label()}: charge {molecular_charge(element, partner, cfg)} != {charge}")
