"""Lanthanide and actinide diatomics M-X as axial determinants (Route B beyond the monoxides,
2026-12-01; actinides 2026-12-02).

Ionic reference picture for an electronegative main-group partner X (H, N, O, F, P, S, Cl, As,
Se, Br): X takes ``v`` electrons to its noble-gas shell (PARTNER_ACCEPTS), the metal keeps its
noble-gas core ([Xe] for Ln, [Rn] for An: ``F_SERIES``), and the remaining metal electrons sit
in the open f shell (4f / 5f; Hund high spin, one axial determinant per choice of m values),
the ns-like sigma orbital (6s / 7s, m = 0) and at most one (n-1)d electron (5d / 6d, m = 0,
+-1, +-2), spins parallel to the f shell.  The closed shells per m block are computed from the
cores (``closed_per_m``), not tabulated, so LnO gives the monoxide model of ``ln_oxide``
exactly ({0: 14, +-1: 7, +-2: 2}).  In an actinide the closed 4f shell lies below the open 5f
in every m block (free ion: 4f14 closed, ``FSeries.ion_closed``); the open 5f orbitals are the
highest occupied f orbitals of each block (``_outer``), and the f purity subtracts the closed
4f population.

The partners are restricted to all-electron bases up to Kr (the axial integrals are X2C
all-electron; no ECP partner yet).  Electropositive and covalent partners (alkali, alkaline
earth, B, C, Si) and two open shells (Ln2, Ln-TM) need a valence picture without this ionic
model and are not covered.
"""
from __future__ import annotations

import itertools
from dataclasses import dataclass

import numpy as np

XE_CORE = 54
RN_CORE = 86
Z = {"H": 1, "N": 7, "O": 8, "F": 9, "P": 15, "S": 16, "Cl": 17, "As": 33, "Se": 34, "Br": 35,
     "La": 57, "Ce": 58, "Pr": 59, "Nd": 60, "Pm": 61, "Sm": 62, "Eu": 63, "Gd": 64, "Tb": 65, "Dy": 66,
     "Ho": 67, "Er": 68, "Tm": 69, "Yb": 70, "Lu": 71,
     "Ac": 89, "Th": 90, "Pa": 91, "U": 92, "Np": 93, "Pu": 94, "Am": 95, "Cm": 96, "Bk": 97, "Cf": 98,
     "Es": 99, "Fm": 100, "Md": 101, "No": 102, "Lr": 103}
PARTNER_ACCEPTS = {"H": 1, "F": 1, "Cl": 1, "Br": 1, "O": 2, "S": 2, "Se": 2, "N": 3, "P": 3, "As": 3}
# Shells of the noble-gas cores (electrons -> shells as (n, l)).
_SHELLS = ((1, 0), (2, 0), (2, 1), (3, 0), (3, 1), (3, 2), (4, 0), (4, 1), (4, 2), (5, 0), (5, 1))
NOBLE_CORES = {0: (), 2: _SHELLS[:1], 10: _SHELLS[:3], 18: _SHELLS[:5], 36: _SHELLS[:8], 54: _SHELLS[:11],
               86: _SHELLS[:11] + ((4, 3), (5, 2), (6, 0), (6, 1))}
CV_FROZEN_LN = 14     # [Ar]3d10 of Ln frozen in the core-valence point; partner core correlated


@dataclass(frozen=True)
class FSeries:
    """One open-f series: the metal's noble-gas core in the ionic model, the labels of the open
    f, the sigma (ns) and the (n-1)d shell, the closed shells per l of the free ion below them,
    and the orbitals frozen in the core-valence point (the valence frozen core minus the
    (n-1) s, p, d shell below the valence: Ln [Ar]3d10 with 4s4p4d correlated, An [Kr]4d10 4f14
    with 5s5p5d correlated; the 4f of an actinide lies below 5s)."""
    core: int
    f: str
    s: str
    d: str
    ion_closed: tuple
    cv_frozen: int


F_SERIES = {"Ln": FSeries(XE_CORE, "4f", "6s", "5d", ((0, 5), (1, 4), (2, 2)), CV_FROZEN_LN),
            "An": FSeries(RN_CORE, "5f", "7s", "6d", ((0, 6), (1, 5), (2, 3), (3, 1)), 30)}


def series_of(element: str) -> str:
    """"Ln" (La-Lu) or "An" (Ac-Lr)."""
    z = Z.get(element, 0)
    if 57 <= z <= 71:
        return "Ln"
    if 89 <= z <= 103:
        return "An"
    raise ValueError(f"{element}: not a lanthanide or actinide")


def cv_frozen_orbitals(element: str) -> int:
    return F_SERIES[series_of(element)].cv_frozen


def partner_cv_frozen(partner: str) -> int:
    """Partner orbitals frozen in the core-valence point: the shells below the one its
    aug-cc-pwCVnZ set correlates (first row 1s correlated: none; second row 2s2p: 1s; third
    row 3s3p3d: [Ne])."""
    z = Z[partner]
    if z <= 10:
        return 0
    if z <= 18:
        return 1
    if z <= 36:
        return 5
    raise ValueError(f"{partner}: no core-valence partner model beyond Kr")


def cv_frozen_count(mol, ints, res, element: str, partner: str) -> int:
    """Frozen orbitals (lowest by energy, as the CC codes freeze them) of the core-valence point:
    every orbital up to the highest of the metal's frozen core shells (``FSeries.cv_frozen``
    lowest orbitals on the metal by Mulliken weight) and the partner's (``partner_cv_frozen``),
    the larger count of the two spins.  The plain metal count split shells (2026-12-02):
    TbCl froze Cl 1s (between Tb 2p and 3s) and only 4 of the 5 Tb 3d; UO froze O 1s (below
    U 4f) and only 6 of the 7 U 4f.  Now TbCl freezes 15, UO 31 (O 1s frozen with the 4f below
    the correlated U 5s5p5d); LnO / LnF are unchanged (O 1s, F 1s above Ln 3d)."""
    on_metal = np.arange(mol.nao_nr()) < mol.aoslice_by_atom()[0][3]
    n_metal, n_partner = cv_frozen_orbitals(element), partner_cv_frozen(partner)
    count = 0
    for spin in (0, 1):
        nocc = res.nocc[spin]
        c = res.mo_coeff[spin][:, :nocc]
        w = np.einsum("pj,pj->j", c[on_metal], (ints.ovlp @ c)[on_metal])
        order = [int(j) for j in np.argsort(res.mo_energy[spin][:nocc], kind="stable")]
        if order != list(range(nocc)):
            raise ValueError("occupied orbitals not in energy order: the CC codes freeze the first columns")
        need = [j for j in order if w[j] > 0.5][:n_metal] + [j for j in order if w[j] <= 0.5][:n_partner]
        count = max(count, 1 + max(need, default=-1))
    return count


def closed_per_m(n_core_electrons: int) -> dict[int, int]:
    """Doubly occupied orbitals per m of a noble-gas core."""
    occ: dict[int, int] = {}
    for _, l in NOBLE_CORES[n_core_electrons]:
        for m in range(-l, l + 1):
            occ[m] = occ.get(m, 0) + 1
    return occ


def partner_closed_per_m(partner: str) -> dict[int, int]:
    return closed_per_m(Z[partner] + PARTNER_ACCEPTS[partner])


def molecular_closed_per_m(partner: str, core: int = XE_CORE) -> dict[int, int]:
    occ = dict(closed_per_m(core))
    for m, n in partner_closed_per_m(partner).items():
        occ[m] = occ.get(m, 0) + n
    return occ


@dataclass(frozen=True)
class LnXConfig:
    """Open-shell part of one determinant: f m values per spin, the sigma s (m = 0) and d m
    values; ``series`` "Ln" (4f 6s 5d) or "An" (5f 7s 6d)."""
    f_alpha: tuple[int, ...]
    f_beta: tuple[int, ...] = ()
    s_alpha: int = 0
    s_beta: int = 0
    d_alpha: tuple[int, ...] = ()
    d_beta: tuple[int, ...] = ()
    series: str = "Ln"

    @property
    def nf(self) -> int:
        return len(self.f_alpha) + len(self.f_beta)

    @property
    def ns(self) -> int:
        return self.s_alpha + self.s_beta

    @property
    def nd(self) -> int:
        return len(self.d_alpha) + len(self.d_beta)

    @property
    def m_l(self) -> int:
        return sum(self.f_alpha) + sum(self.f_beta) + sum(self.d_alpha) + sum(self.d_beta)

    @property
    def spin(self) -> int:   # 2S
        return (len(self.f_alpha) - len(self.f_beta) + self.s_alpha - self.s_beta
                + len(self.d_alpha) - len(self.d_beta))

    def label(self) -> str:
        sh = F_SERIES[self.series]
        f = (f"{sh.f}{self.nf}[a{','.join(map(str, self.f_alpha))}"
             + (f";b{','.join(map(str, self.f_beta))}" if self.f_beta else "") + "]")
        d = (f" {sh.d}{self.nd}[a{','.join(map(str, self.d_alpha))}"
             + (f";b{','.join(map(str, self.d_beta))}" if self.d_beta else "") + "]") if self.nd else ""
        return f + (f" {sh.s}{self.ns}" if self.ns else "") + d + f" ML={self.m_l} 2S={self.spin}"


def f_arrangements(nf: int) -> list[tuple[tuple[int, ...], tuple[int, ...]]]:
    """Hund high-spin f^nf arrangements (alpha m values, beta m values)."""
    ms = range(3, -4, -1)
    if nf <= 7:
        return [(c, ()) for c in itertools.combinations(ms, nf)]
    return [(tuple(ms), c) for c in itertools.combinations(ms, nf - 7)]


def configurations(nf: int, ns: int, nd: int = 0, series: str = "Ln") -> list[LnXConfig]:
    """Hund high-spin f^nf with ns sigma electrons and nd (0 or 1) d electrons parallel to the f
    spin, one determinant per m choice up to the mirror m -> -m (M_L >= 0)."""
    if nd > 1:
        raise ValueError("at most one 5d electron")
    s_alpha, s_beta = (1, ns - 1) if ns else (0, 0)
    out, seen = [], set()
    for fa, fb in f_arrangements(nf):
        for d in ((None,) if nd == 0 else range(2, -3, -1)):
            da = () if d is None else (d,)
            cfg = LnXConfig(fa, fb, s_alpha, s_beta, da, (), series)
            mirror = LnXConfig(tuple(sorted((-m for m in fa), reverse=True)), tuple(sorted((-m for m in fb), reverse=True)),
                               s_alpha, s_beta, tuple(-m for m in da), (), series)
            key = min((fa, fb, da), (mirror.f_alpha, mirror.f_beta, mirror.d_alpha))
            if key in seen:
                continue
            seen.add(key)
            out.append(cfg if cfg.m_l >= 0 else mirror)
    return out


def metal_valence_electrons(element: str, partner: str, charge: int) -> int:
    """Metal electrons beyond its noble-gas core in M^(v+q)+ X^v- (q = molecular charge)."""
    return Z[element] - F_SERIES[series_of(element)].core - (PARTNER_ACCEPTS[partner] + charge)


def screen_candidates(element: str, partner: str, charge: int, *, max_nd: int = 1) -> list[LnXConfig]:
    """f^(k-ns-nd) 6s^ns 5d^nd for ns = 0..2, nd = 0..max_nd (6s^2 only for the anion side of
    the monoxide picture is not imposed here: every split of the k electrons is screened)."""
    k = metal_valence_electrons(element, partner, charge)
    series = series_of(element)
    out = []
    for ns in (0, 1, 2):
        for nd in range(0, max_nd + 1):
            nf = k - ns - nd
            if 0 <= nf <= 14:
                out += configurations(nf, ns, nd, series)
    return out


def molecular_occupation(cfg: LnXConfig, partner: str) -> dict[int, tuple[int, int]]:
    occ = {k: [v, v] for k, v in molecular_closed_per_m(partner, F_SERIES[cfg.series].core).items()}
    for spin, ms in ((0, cfg.f_alpha), (1, cfg.f_beta), (0, cfg.d_alpha), (1, cfg.d_beta)):
        for m in ms:
            occ.setdefault(m, [0, 0])[spin] += 1
    occ[0][0] += cfg.s_alpha
    occ[0][1] += cfg.s_beta
    return {k: tuple(v) for k, v in occ.items()}


def ion_charge(element: str, cfg: LnXConfig) -> int:
    return Z[element] - F_SERIES[cfg.series].core - cfg.nf - cfg.ns - cfg.nd


def molecular_charge(element: str, partner: str, cfg: LnXConfig) -> int:
    return ion_charge(element, cfg) - PARTNER_ACCEPTS[partner]


def partner_basis(partner: str, x: str, cv: bool = False):
    """aug-cc-pV{x}Z (core-valence: aug-cc-pwCV{x}Z where it exists, else the valence set)."""
    from pyscf import gto
    if cv:
        name = f"aug-cc-pwcv{x.lower()}z"
        try:
            gto.basis.load(name, partner)
            return name
        except Exception:  # noqa: BLE001 - e.g. hydrogen has no core
            pass
    return f"aug-cc-pv{x.lower()}z"


def ion_orbitals(element: str, cfg: LnXConfig, ln_basis, cholesky_tol=1e-8):
    """(l, m)-blocked UHF of the free metal ion with the configuration's f, s and d electrons
    on top of its closed core shells (``FSeries.ion_closed``)."""
    from pyscf import gto, scf
    from .basis import axial_integrals
    from .scf import atomic_blocks, atomic_occupation, axial_uhf, minao_density
    q = ion_charge(element, cfg)
    atom = gto.M(atom=f"{element} 0 0 0", basis={element: ln_basis}, charge=q, spin=cfg.spin, verbose=0)
    ints = axial_integrals(atom, hcore_ao=scf.ROHF(atom).sfx2c1e().get_hcore(), cholesky_tol=cholesky_tol)
    alpha = {3: list(cfg.f_alpha)} if cfg.f_alpha else {}
    beta = {3: list(cfg.f_beta)} if cfg.f_beta else {}
    if cfg.d_alpha:
        alpha[2] = list(cfg.d_alpha)
    if cfg.d_beta:
        beta[2] = list(cfg.d_beta)
    closed = dict(F_SERIES[cfg.series].ion_closed)
    if cfg.s_alpha and cfg.s_beta:
        closed[0] += 1
    elif cfg.s_alpha:
        alpha[0] = [0]
    occ = atomic_occupation(closed, alpha, beta)
    res = axial_uhf(ints, occ, minao_density(atom, ints), block_of_ao=atomic_blocks(atom, ints))
    return atom, res


def _outer(atom, ion, spin: int, l: int, count: int) -> list[int]:
    """Indices of the ``count`` highest occupied orbitals of angular momentum ``l`` (> 0.5)."""
    if count <= 0:
        return []
    lval = np.concatenate([[atom.bas_angular(ib)] * (2 * atom.bas_angular(ib) + 1) * atom.bas_nctr(ib)
                           for ib in range(atom.nbas)])
    s_ao = atom.intor("int1e_ovlp")
    n = ion.nocc[spin]
    c = ion.mo_coeff[spin][:, :n]
    w = np.einsum("pj,pj->j", c[lval == l], (s_ao @ c)[lval == l])
    cand = sorted((j for j in range(n) if w[j] > 0.5), key=lambda j: ion.mo_energy[spin][j], reverse=True)
    return cand[:count]


def diatomic_scf(element: str, partner: str, cfg: LnXConfig, r: float, x: str = "D", *,
                 cholesky_tol: float = 1e-8, level_shift: float = 0.1, max_cycle: int = 300,
                 diis_space: int = 12, diis_start: int = 2, freeze_f: bool = False, uncontract_ln: bool = False,
                 cv: bool = False, verbose: bool = False):
    """(mol, ints, axial UHF result, ion result) of one Ln-X determinant at bond length r (A),
    started from the free ion embedded (open 4f, 6s and 5d followed) plus the partner's minao."""
    from pyscf import gto, scf
    from .basis import axial_integrals
    from .ln_oxide import _ln_basis
    from .scf import axial_uhf, embed_atomic_orbitals, minao_density
    ln_basis = _ln_basis(element, x, uncontract_ln, cv)
    atom, ion = ion_orbitals(element, cfg, ln_basis, cholesky_tol)
    mol = gto.M(atom=f"{element} 0 0 0; {partner} 0 0 {r}",
                basis={element: ln_basis, partner: partner_basis(partner, x, cv)},
                charge=molecular_charge(element, partner, cfg), spin=cfg.spin, verbose=0, max_memory=400000)
    ints = axial_integrals(mol, hcore_ao=scf.UHF(mol).sfx2c1e().get_hcore(), cholesky_tol=cholesky_tol)
    s_index = {spin: set(_outer(atom, ion, spin, 0, (cfg.s_alpha, cfg.s_beta)[spin])) for spin in (0, 1)}
    d_index = {spin: set(_outer(atom, ion, spin, 2, len((cfg.d_alpha, cfg.d_beta)[spin]))) for spin in (0, 1)}
    # the open f orbitals: the highest occupied f orbitals of the ion (Ln: every occupied f
    # orbital; An: above the closed 4f)
    f_index = {spin: set(_outer(atom, ion, spin, 3, len((cfg.f_alpha, cfg.f_beta)[spin]))) for spin in (0, 1)}

    def follow(spin, j, m, w):
        # open f orbitals and (unless frozen f) the open s and d of the ion
        return j in f_index[spin] or (not freeze_f and (j in s_index[spin] or j in d_index[spin]))
    dm_ln, ref = embed_atomic_orbitals(mol, ints, 0, atom, ion, follow)
    on_ln = np.arange(mol.nao_nr()) < mol.aoslice_by_atom()[0][3]
    dm_x = minao_density(mol, ints)
    o = ~on_ln
    start = (dm_ln[0] + dm_x[0] * np.outer(o, o), dm_ln[1] + dm_x[1] * np.outer(o, o))
    res = axial_uhf(ints, molecular_occupation(cfg, partner), start, reference=ref, level_shift=level_shift,
                    follow="update", max_cycle=max_cycle, diis_space=diis_space, diis_start=diis_start,
                    freeze_reference=freeze_f, verbose=verbose)
    return mol, ints, res, ion


def diatomic_point(element: str, partner: str, cfg: LnXConfig, r: float, x: str = "D", methods=("ccsd(t)",),
                   freeze_f: bool = False, cv: bool = False, max_cycle: int = 300, verbose: bool = False):
    """SCF (+ CC) of one Ln-X determinant; same record as ``ln_oxide.oxide_point``."""
    from openea_benchmark.adaptive.stage3_execution import valence_frozen_core_orbitals
    from .cc import CCNotConverged, axial_cc
    from .ln_oxide import OxidePoint, f_purity
    mol, ints, res, ion = diatomic_scf(element, partner, cfg, r, x, freeze_f=freeze_f, cv=cv, max_cycle=max_cycle,
                                       verbose=verbose)
    closed_f = dict(F_SERIES[cfg.series].ion_closed).get(3, 0)
    point = OxidePoint(cfg, mol.charge, r, res.e_tot, res.converged, res.s2,
                       f_purity(mol, ints, res, cfg, closed_f=closed_f), {}, ion.e_tot,
                       "frozen_f" if freeze_f else "free")
    if methods and res.converged:
        try:
            nfz = valence_frozen_core_orbitals(mol)
            point.correlation = axial_cc(ints, res, mol.nelectron, nfz, methods, diagnostics=point.cc_diagnostics)
            if cv:
                nfz_cv = cv_frozen_count(mol, ints, res, element, partner)
                point.cc_diagnostics["frozen_valence"] = nfz
                point.cc_diagnostics["frozen_core_valence"] = nfz_cv
                point.correlation = {**{f"val_{k}": v for k, v in point.correlation.items()},
                                     **{f"cv_{k}": v for k, v in axial_cc(ints, res, mol.nelectron, nfz_cv,
                                                                          methods).items()}}
            point.cc_status = "CONVERGED"
        except CCNotConverged as exc:
            point.cc_status = f"NOT_CONVERGED: {exc}"
    return point


def lowest_omega_flip(cfg: LnXConfig) -> bool:
    """M_S = -S for the lowest Omega of a less than half-filled f shell (as ``ln_oxide``)."""
    return 0 < cfg.nf < 7


def diatomic_soc_increment(element: str, partner: str, cfg: LnXConfig, r: float, x: str = "D", *,
                           freeze_f: bool = False, virtual_cutoff: float | None = None,
                           methods: tuple = ("hf", "ccsd(t)")) -> dict:
    """Delta_SO of the lowest Omega component (GHF + GCCSD(T), uncontracted Ln basis); the
    monoxide procedure of ``ln_oxide.soc_increment`` for any partner."""
    from openea_benchmark.adaptive.stage3_execution import valence_frozen_core_orbitals
    from .soc import axial_ghf, ghf_cc, spinor_hcore, spinor_start
    mol, ints, res, _ = diatomic_scf(element, partner, cfg, r, x, freeze_f=freeze_f, uncontract_ln=True)
    if not res.converged:
        return {"status": "SCF_NOT_CONVERGED"}
    h2, hsf = spinor_hcore(mol, ints.transform)
    n = hsf.shape[0]
    hsf2 = np.block([[hsf, np.zeros((n, n))], [np.zeros((n, n)), hsf]])
    start, _ = spinor_start(res, lowest_omega_flip(cfg))
    nfz = 2 * valence_frozen_core_orbitals(mol)
    out = {"status": "COMPLETED", "nao": mol.nao_nr(),
           "omega_twice": int(2 * cfg.m_l + (-1 if lowest_omega_flip(cfg) else 1) * cfg.spin)}
    for label, h in (("sf", hsf2), ("so", h2)):
        g = axial_ghf(ints, h, start, follow=list(range(start.shape[1])), level_shift=0.1)
        if not g.converged:
            return {"status": f"GHF_{label}_NOT_CONVERGED"}
        out[label] = {"hf": g.e_tot}
        if "ccsd(t)" in methods:
            c = ghf_cc(ints, h, g, nfz, virtual_cutoff=virtual_cutoff)
            out[label].update({"ccsd": g.e_tot + c["ccsd"], "ccsd(t)": g.e_tot + c["ccsd(t)"],
                               "n_virtual": c["n_virtual"]})
    out["delta_so_hartree"] = {k: out["so"][k] - out["sf"][k] for k in ("hf", "ccsd", "ccsd(t)") if k in out["so"]}
    return out
