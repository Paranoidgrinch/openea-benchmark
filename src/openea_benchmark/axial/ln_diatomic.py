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

import dataclasses

import itertools
from dataclasses import dataclass

import numpy as np

XE_CORE = 54
RN_CORE = 86
Z = {"H": 1, "N": 7, "O": 8, "F": 9, "P": 15, "S": 16, "Cl": 17, "As": 33, "Se": 34, "Br": 35,
     "Sb": 51, "Te": 52, "I": 53, "Bi": 83, "Po": 84, "At": 85,
     "La": 57, "Ce": 58, "Pr": 59, "Nd": 60, "Pm": 61, "Sm": 62, "Eu": 63, "Gd": 64, "Tb": 65, "Dy": 66,
     "Ho": 67, "Er": 68, "Tm": 69, "Yb": 70, "Lu": 71,
     "Ac": 89, "Th": 90, "Pa": 91, "U": 92, "Np": 93, "Pu": 94, "Am": 95, "Cm": 96, "Bk": 97, "Cf": 98,
     "Es": 99, "Fm": 100, "Md": 101, "No": 102, "Lr": 103}
PARTNER_ACCEPTS = {"H": 1, "F": 1, "Cl": 1, "Br": 1, "I": 1, "O": 2, "S": 2, "Se": 2, "Te": 2,
                   "N": 3, "P": 3, "As": 3, "Sb": 3,
                   "At": 1, "Po": 2, "Bi": 3}       # 6p (2026-12-03): X^v- closes to [Rn]
# Partners beyond Kr: no all-electron correlation-consistent set in the library (cc-pVnZ-X2C /
# -DK stop at Kr there; Dyall's avnz are uncontracted, I av4z 252 functions).  ANO-RCC-VnZP:
# all-electron, relativistically contracted, D/T/Q truncations of one primitive set, as diffuse
# as aug-cc-pVnZ-PP (I: smallest s/p 0.025/0.033 vs 0.033/0.026 in aVQZ-PP), and built for
# core correlation ("RCC"), so the core-valence point uses the same set.
HEAVY_PARTNER_BASIS = "ANO-RCC-V{x}ZP"
# Shells of the noble-gas cores (electrons -> shells as (n, l)).
_SHELLS = ((1, 0), (2, 0), (2, 1), (3, 0), (3, 1), (3, 2), (4, 0), (4, 1), (4, 2), (5, 0), (5, 1))
NOBLE_CORES = {0: (), 2: _SHELLS[:1], 10: _SHELLS[:3], 18: _SHELLS[:5], 36: _SHELLS[:8], 54: _SHELLS[:11],
               68: _SHELLS[:11] + ((4, 3),),
               86: _SHELLS[:11] + ((4, 3), (5, 2), (6, 0), (6, 1)),
               # closed (n-1)d10 below an s / p valence: [Ar]3d10, [Kr]4d10, [Xe]4f14 5d10
               28: _SHELLS[:6], 46: _SHELLS[:9], 78: _SHELLS[:11] + ((4, 3), (5, 2))}
# [Xe]4f14: the closed core of the partners Hf-Pt (the 4f lies below the 5d / 6s valence; Hf4+ 4f
# at -73 eV, Pb2+ -175 eV, X2C-HF ANO-RCC-VDZP).
XE_4F_CORE = 68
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


NOBLE_GAS_CORES = (0, 2, 10, 18, 36, 54, 86)


def atomic_number(element: str) -> int:
    if element in Z:
        return Z[element]
    from pyscf.data.elements import charge
    return int(charge(element))


def noble_core(z: int) -> int:
    """Electrons of the largest noble-gas core not above Z (Li, C, O [He]; Na, Al [Ne])."""
    return max(c for c in NOBLE_GAS_CORES if c <= z)


def partner_core(z: int) -> int:
    """Electrons of a partner's closed core in a ``rest`` or open-shell configuration: the
    noble-gas core; [Xe]4f14 for Hf-Pt (XE_4F_CORE, open-5d partners); with the closed
    (n-1)d10 for Cu-Br, Ag-I, Au-At ([Ar]3d10, [Kr]4d10, [Xe]4f14 5d10), noble gases all core.
    A d10 left in the aufbau rest is not kept closed (2026-12-03, TbHg / TbPb): the generic
    valence order starts its delta blocks empty, and the empty UHF orbital of a localized d
    shell lies above the valence (no self-interaction), so a d hole passes the aufbau test in
    every rest spin sector."""
    if 72 <= z <= 78:
        return XE_4F_CORE
    for first, last, core in ((29, 35, 28), (47, 53, 46), (79, 85, 78)):
        if first <= z <= last:
            return core
    return noble_core(z)


# Partners with an open shell of their own (two open shells, 2026-12-03): transition metals with
# an open d shell (followed like the metal's f shell from the partner ion [Ar]/[Kr] + d^n) and the
# f elements (partner ion core + f^n).  Cu Zn Ag Cd (closed d10) are aufbau partners instead.
OPEN_D_PARTNERS = {"Sc": "3d", "Ti": "3d", "V": "3d", "Cr": "3d", "Mn": "3d", "Fe": "3d", "Co": "3d", "Ni": "3d",
                   "Y": "4d", "Zr": "4d", "Nb": "4d", "Mo": "4d", "Tc": "4d", "Ru": "4d", "Rh": "4d", "Pd": "4d",
                   "Hf": "5d", "Ta": "5d", "W": "5d", "Re": "5d", "Os": "5d", "Ir": "5d", "Pt": "5d"}


def is_f_element(element: str) -> bool:
    z = Z.get(element, 0)
    return 57 <= z <= 71 or 89 <= z <= 103


def partner_shell(partner: str) -> str:
    """Label of the partner's followed open shell ("3d", "4d", "4f", "5f") or "" (none)."""
    if partner in OPEN_D_PARTNERS:
        return OPEN_D_PARTNERS[partner]
    if is_f_element(partner):
        return F_SERIES[series_of(partner)].f
    return ""


def partner_shell_core(partner: str) -> int:
    """Electrons below the partner's open shell (its ion keeps them closed): [Ar] / [Kr] /
    [Xe]4f14 for an open-d transition metal, [Xe] / [Rn] for an f element."""
    if is_f_element(partner):
        return F_SERIES[series_of(partner)].core
    return partner_core(atomic_number(partner))


def shell_arrangements(l: int, n: int) -> list[tuple[tuple[int, ...], tuple[int, ...]]]:
    """Hund high-spin l^n arrangements (alpha m values, beta m values), maximum M_L first."""
    ms = range(l, -l - 1, -1)
    if n <= 2 * l + 1:
        return [(c, ()) for c in itertools.combinations(ms, n)]
    return [(tuple(ms), c) for c in itertools.combinations(ms, n - 2 * l - 1)]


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
    """Partner orbitals frozen in the core-valence point: the shells below the (n-1) shell its
    core-valence set correlates (first row 1s correlated: none; second row 2s2p: 1s; third row
    3s3p3d: [Ne]; fourth row 4s4p4d, ANO-RCC: [Ar]3d10; Cs-Rn [Kr]4d10 with 4f 5s 5p 5d
    correlated, since 4f and 5s / 5p interleave from Hf to Bi (Hf4+ 5s -121, 5p -84, 4f -73 eV;
    Tl3+ 5s -182, 4f -168 eV), while 4d lies 50 eV and more below them; Fr, Ra [Kr]4d10 4f14,
    4f below 5s as in the actinides (Fr+ 4f -280, 5s -256 eV)).  Without a core-valence set
    (``partner_core_basis``: no aug-cc-pwCVnZ for Li, Be, Na, Mg, Ga-Br in PySCF or BSE) the
    partner keeps its valence frozen core and only the metal's sub-valence shells are added
    (2026-12-02: As, Se, Br had their 3s3p3d correlated in the valence aug-cc-pVTZ)."""
    from ..heavy_elements import valence_core_orbitals
    if is_f_element(partner):
        return cv_frozen_orbitals(partner)
    z = atomic_number(partner)
    if not partner_core_basis(partner):
        return valence_core_orbitals(z)
    if z <= 10:
        return 0
    if z <= 18:
        return 1
    if z <= 36:
        return 5
    if z <= 54:
        return 14
    if z <= 86:
        return 23
    if z <= 88:
        return 30
    raise ValueError(f"{partner}: no core-valence partner model beyond Ra")


def frozen_core_counts(element: str, partner: str, cv: bool = False) -> tuple[int, int]:
    """(metal, partner) core orbitals frozen in a CC point: each atom's valence frozen core
    (``heavy_elements.valence_core_orbitals``: Ln [Kr]4d10, An [Xe]4f14 5d10, O 1s, Br
    [Ar]3d10, I [Kr]4d10), or in the core-valence point ``FSeries.cv_frozen`` and
    ``partner_cv_frozen``."""
    from ..heavy_elements import valence_core_orbitals
    if cv:
        return cv_frozen_orbitals(element), partner_cv_frozen(partner)
    return valence_core_orbitals(Z[element]), valence_core_orbitals(atomic_number(partner))


CORE_LOCALIZATION = 0.95
SGM_RESCUE = True                     # square-gradient minimization after a DIIS SCF that does not converge
SGM_MAX_ITER = 300
RESCUE_LEVEL_SHIFT_FROZEN_F = 0.5     # rest (aufbau) configurations, frozen-f SCF   # a frozen core orbital lies on one atom (Mulliken weight)


def select_frozen(w_metal, energies, nocc: int, n_metal: int, n_partner: int) -> list[int]:
    """The ``n_metal`` lowest occupied orbitals on the metal and the ``n_partner`` lowest on the
    partner (Mulliken weight on the metal above / below 1/2), in energy order.  Refused unless
    every chosen orbital lies on one atom (CORE_LOCALIZATION) and no orbital left correlated
    below an atom's highest chosen one carries weight on that atom (a core orbital mixed over
    both atoms, or a shell cut in two)."""
    w = np.asarray(w_metal, dtype=float)
    order = sorted(range(nocc), key=lambda j: energies[j])
    metal = [j for j in order if w[j] > 0.5][:n_metal]
    partner = [j for j in order if w[j] <= 0.5][:n_partner]
    if len(metal) < n_metal or len(partner) < n_partner:
        raise ValueError("fewer occupied orbitals on an atom than its frozen core")
    chosen = set(metal + partner)
    bad = [j for j in chosen if 1.0 - CORE_LOCALIZATION < w[j] < CORE_LOCALIZATION]
    for picked, weight in ((metal, w), (partner, 1.0 - w)):
        if picked:
            top = max(energies[j] for j in picked)
            bad += [j for j in order if j not in chosen and energies[j] <= top
                    and weight[j] > 1.0 - CORE_LOCALIZATION]
    if bad:
        raise ValueError(f"frozen core orbitals not localized on one atom: orbitals {sorted(set(bad))} "
                         f"(metal weights {[round(float(w[j]), 3) for j in sorted(set(bad))]})")
    return sorted(chosen, key=lambda j: energies[j])


def _metal_weights(mol, ints, c: np.ndarray) -> np.ndarray:
    """Mulliken weight on the metal (first atom) of each column of ``c`` (axial AO basis; for
    spinors (2n rows) the two components are summed)."""
    n = mol.nao_nr()
    on_metal = np.arange(n) < mol.aoslice_by_atom()[0][3]
    return sum(np.einsum("pj,pj->j", part[on_metal], (ints.ovlp @ part)[on_metal])
               for part in ((c,) if c.shape[0] == n else (c[:n], c[n:])))


def frozen_first(mol, ints, res, element: str, partner: str, cv: bool = False):
    """(UHF result with the frozen core orbitals first, their number).  The CC codes freeze the
    first columns; the lowest N by energy is not each atom's core once core levels of the two
    atoms interleave with correlated shells (2026-12-02: TbCl froze Cl 1s and 4 of 5 Tb 3d in
    the core-valence point, UO O 1s and 6 of 7 U 4f, TbAs / TbI the Tb 5s instead of a partner
    (n-1)d in the valence point).  The occupied orbitals are permuted (the reference density
    and the canonical Fock of the correlated orbitals are unchanged); the identity wherever the
    core is the lowest N (LnO, LnF)."""
    from dataclasses import replace
    n_metal, n_partner = frozen_core_counts(element, partner, cv)
    coeffs, energies, labels = [], [], []
    for spin in (0, 1):
        nocc, c = res.nocc[spin], res.mo_coeff[spin]
        eps = np.asarray(res.mo_energy[spin])
        fz = select_frozen(_metal_weights(mol, ints, c[:, :nocc]), eps, nocc, n_metal, n_partner)
        keep = set(fz)
        perm = fz + [j for j in range(nocc) if j not in keep] + list(range(nocc, c.shape[1]))
        coeffs.append(c[:, perm])
        energies.append(eps[perm])
        labels.append(np.asarray(res.mo_m[spin])[perm])
    return replace(res, mo_coeff=tuple(coeffs), mo_energy=tuple(energies), mo_m=tuple(labels)), n_metal + n_partner


def frozen_first_spinors(mol, ints, ghf, element: str, partner: str):
    """``frozen_first`` for GHF spinors (each core orbital twice, Kramers partners)."""
    from dataclasses import replace
    n_metal, n_partner = frozen_core_counts(element, partner)
    eps = np.asarray(ghf.mo_energy)
    fz = select_frozen(_metal_weights(mol, ints, ghf.mo_coeff[:, :ghf.nocc]), eps, ghf.nocc,
                       2 * n_metal, 2 * n_partner)
    keep = set(fz)
    perm = fz + [j for j in range(ghf.nocc) if j not in keep] + list(range(ghf.nocc, ghf.mo_coeff.shape[1]))
    return (replace(ghf, mo_coeff=ghf.mo_coeff[:, perm], mo_energy=eps[perm],
                    two_omega=np.asarray(ghf.two_omega)[perm]), 2 * (n_metal + n_partner))


def closed_per_m(n_core_electrons: int) -> dict[int, int]:
    """Doubly occupied orbitals per m of a noble-gas core."""
    occ: dict[int, int] = {}
    for _, l in NOBLE_CORES[n_core_electrons]:
        for m in range(-l, l + 1):
            occ[m] = occ.get(m, 0) + 1
    return occ


def partner_closed_per_m(partner: str) -> dict[int, int]:
    return closed_per_m(atomic_number(partner) + PARTNER_ACCEPTS[partner])


def molecular_closed_per_m(partner: str, core: int = XE_CORE) -> dict[int, int]:
    occ = dict(closed_per_m(core))
    for m, n in partner_closed_per_m(partner).items():
        occ[m] = occ.get(m, 0) + n
    return occ


@dataclass(frozen=True)
class LnXConfig:
    """Open-shell part of one determinant: f m values per spin, the sigma s (m = 0) and d m
    values; ``series`` "Ln" (4f 6s 5d) or "An" (5f 7s 6d).

    ``rest`` ((m, n_alpha, n_beta), ...): instead of the ionic model, every electron beyond the
    two closed cores (``partner_core`` of the partner) and the f shell, by m block (the partner's
    valence electrons included, no charge transfer assumed; s and d fields then empty)."""
    f_alpha: tuple[int, ...]
    f_beta: tuple[int, ...] = ()
    s_alpha: int = 0
    s_beta: int = 0
    d_alpha: tuple[int, ...] = ()
    d_beta: tuple[int, ...] = ()
    series: str = "Ln"
    rest: tuple = ()
    p_shell: str = ""            # partner open shell ("3d", "4f", ...), followed from the partner ion
    p_alpha: tuple = ()
    p_beta: tuple = ()

    @property
    def n_rest(self) -> int:
        return sum(a + b for _, a, b in self.rest)

    @property
    def n_p(self) -> int:
        return len(self.p_alpha) + len(self.p_beta)

    def rest_signature(self) -> tuple:
        """The rest sector up to the mirror m -> -m: per |m| the (alpha, beta) counts of the
        blocks +m and -m as an unordered pair; with a partner shell also its electron count and
        the sign of its spin (parallel or antiparallel to the f shell)."""
        occ = {m: (a, b) for m, a, b in self.rest}
        sig = tuple((k, tuple(sorted({occ.get(k, (0, 0)), occ.get(-k, (0, 0))} if k else {occ.get(0, (0, 0))})))
                    for k in sorted({abs(m) for m in occ}))
        if self.p_shell:
            sig += ((self.p_shell, self.n_p, int(np.sign(len(self.p_alpha) - len(self.p_beta)))),)
        return sig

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
        return (sum(self.f_alpha) + sum(self.f_beta) + sum(self.d_alpha) + sum(self.d_beta)
                + sum(m * (a + b) for m, a, b in self.rest) + sum(self.p_alpha) + sum(self.p_beta))

    @property
    def metal_spin(self) -> int:   # 2S of the metal ion's own open shells (f, s, d)
        return (len(self.f_alpha) - len(self.f_beta) + self.s_alpha - self.s_beta
                + len(self.d_alpha) - len(self.d_beta))

    @property
    def spin(self) -> int:   # 2S
        return (len(self.f_alpha) - len(self.f_beta) + self.s_alpha - self.s_beta
                + len(self.d_alpha) - len(self.d_beta) + sum(a - b for _, a, b in self.rest)
                + len(self.p_alpha) - len(self.p_beta))

    def label(self) -> str:
        sh = F_SERIES[self.series]
        f = (f"{sh.f}{self.nf}[a{','.join(map(str, self.f_alpha))}"
             + (f";b{','.join(map(str, self.f_beta))}" if self.f_beta else "") + "]")
        d = (f" {sh.d}{self.nd}[a{','.join(map(str, self.d_alpha))}"
             + (f";b{','.join(map(str, self.d_beta))}" if self.d_beta else "") + "]") if self.nd else ""
        v = (" v[" + " ".join(f"{m}:{a}/{b}" for m, a, b in self.rest) + "]") if self.rest else ""
        pp = (f" X{self.p_shell}{self.n_p}[a{','.join(map(str, self.p_alpha))}"
              + (f";b{','.join(map(str, self.p_beta))}" if self.p_beta else "") + "]") if self.p_shell else ""
        return f + (f" {sh.s}{self.ns}" if self.ns else "") + d + pp + v + f" ML={self.m_l} 2S={self.spin}"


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


def core_per_m(element: str, partner: str) -> dict[int, int]:
    """Doubly occupied core orbitals per m of a ``rest`` configuration: the metal's [Xe] / [Rn]
    and the partner's closed core (``partner_core``)."""
    occ = dict(closed_per_m(F_SERIES[series_of(element)].core))
    for m, n in closed_per_m(partner_core(atomic_number(partner))).items():
        occ[m] = occ.get(m, 0) + n
    return occ


def molecular_occupation(cfg: LnXConfig, partner: str, element: str | None = None) -> dict[int, tuple[int, int]]:
    if cfg.rest:
        if element is None:
            raise ValueError("a rest configuration needs the metal for its core")
        occ = {k: [v, v] for k, v in core_per_m(element, partner).items()}
        for m, a, b in cfg.rest:
            occ.setdefault(m, [0, 0])
            occ[m][0] += a
            occ[m][1] += b
        for spin, ms in ((0, cfg.f_alpha), (1, cfg.f_beta), (0, cfg.p_alpha), (1, cfg.p_beta)):
            for m in ms:
                occ.setdefault(m, [0, 0])[spin] += 1
        return {k: tuple(v) for k, v in occ.items()}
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
    if cfg.rest or cfg.p_shell:
        zx = atomic_number(partner)
        return ion_charge(element, cfg) + zx - partner_core(zx) - cfg.n_rest - cfg.n_p
    return ion_charge(element, cfg) - PARTNER_ACCEPTS[partner]


def rest_electrons(element: str, partner: str, charge: int, nf: int, n_p: int = 0) -> int:
    """Electrons beyond both closed cores (the metal's noble-gas core, ``partner_core``), the f
    shell and the partner's open shell (``LnXConfig.rest``)."""
    zx = atomic_number(partner)
    return Z[element] - F_SERIES[series_of(element)].core - nf + zx - partner_core(zx) - n_p - charge


def _pyscf_basis(name: str, element: str) -> bool:
    from pyscf import gto
    try:
        gto.basis.load(name, element)
        return True
    except Exception:  # noqa: BLE001 - not in PySCF's library
        return False


def partner_uses_ano(partner: str) -> bool:
    """ANO-RCC-VnZP (HEAVY_PARTNER_BASIS) beyond Kr and wherever PySCF has no aug-cc-pVnZ (K, Ca);
    not for f elements (``partner_basis``)."""
    return not is_f_element(partner) and (atomic_number(partner) > 36 or not _pyscf_basis("aug-cc-pvdz", partner))


def partner_core_basis(partner: str) -> bool:
    """The partner's core-valence point basis has core-correlating functions (ANO-RCC, an
    aug-cc-pwCVTZ in PySCF, or the f element's aug-cc-pwCVnZ-X2C)."""
    return is_f_element(partner) or partner_uses_ano(partner) or _pyscf_basis("aug-cc-pwcvtz", partner)


def partner_basis(partner: str, x: str, cv: bool = False):
    """aug-cc-pV{x}Z (core-valence: aug-cc-pwCV{x}Z where it exists, else the valence set, and
    then ``partner_cv_frozen`` keeps the partner core frozen); ANO-RCC-V{x}ZP shells for both
    where ``partner_uses_ano``; an f-element partner takes the metal's family (``ln_oxide._ln_basis``)."""
    if is_f_element(partner):
        from .ln_oxide import _ln_basis
        return _ln_basis(partner, x, False, cv)
    if partner_uses_ano(partner):
        from ..heavy_elements import resolve_named_basis
        return resolve_named_basis(HEAVY_PARTNER_BASIS.format(x=x.upper()), partner).shells
    if cv and _pyscf_basis(f"aug-cc-pwcv{x.lower()}z", partner):
        return f"aug-cc-pwcv{x.lower()}z"
    return f"aug-cc-pv{x.lower()}z"


def ion_orbitals(element: str, cfg: LnXConfig, ln_basis, cholesky_tol=1e-8):
    """(l, m)-blocked UHF of the free metal ion with the configuration's f, s and d electrons
    on top of its closed core shells (``FSeries.ion_closed``)."""
    from pyscf import gto, scf
    from .basis import axial_integrals
    from .scf import atomic_blocks, atomic_occupation, axial_uhf, minao_density
    q = ion_charge(element, cfg)
    # the ion carries only the metal's own open shells: not the rest or the partner shell
    atom = gto.M(atom=f"{element} 0 0 0", basis={element: ln_basis}, charge=q, spin=cfg.metal_spin, verbose=0)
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


def closed_per_l(n_core_electrons: int) -> dict[int, int]:
    """Closed shells per l of a noble-gas core ([Ar]: {0: 3, 1: 2}; [Rn]: 6, 5, 3, 1)."""
    out: dict[int, int] = {}
    for _, l in NOBLE_CORES[n_core_electrons]:
        out[l] = out.get(l, 0) + 1
    return out


def partner_ion_orbitals(partner: str, cfg: LnXConfig, basis, cholesky_tol=1e-8):
    """(l, m)-blocked UHF of the partner ion: its core (``partner_shell_core``) closed plus the
    configuration's open partner shell (Fe 3d6 -> Fe2+ [Ar]3d6; Tb 4f8 -> Tb3+)."""
    from pyscf import gto, scf
    from .basis import axial_integrals
    from .scf import atomic_blocks, atomic_occupation, axial_uhf, minao_density
    l = "spdf".index(cfg.p_shell[-1])
    core = partner_shell_core(partner)
    q = atomic_number(partner) - core - cfg.n_p
    atom = gto.M(atom=f"{partner} 0 0 0", basis={partner: basis}, charge=q,
                 spin=len(cfg.p_alpha) - len(cfg.p_beta), verbose=0)
    ints = axial_integrals(atom, hcore_ao=scf.ROHF(atom).sfx2c1e().get_hcore(), cholesky_tol=cholesky_tol)
    alpha = {l: list(cfg.p_alpha)} if cfg.p_alpha else {}
    beta = {l: list(cfg.p_beta)} if cfg.p_beta else {}
    occ = atomic_occupation(closed_per_l(core), alpha, beta)
    res = axial_uhf(ints, occ, minao_density(atom, ints), block_of_ao=atomic_blocks(atom, ints))
    return atom, res


def _merge_references(ints, refs: list[dict], orthonormal: bool) -> dict:
    """One MOM reference {m: (C_alpha, C_beta)} from those of both atoms (columns side by side);
    Loewdin-orthonormalized per block and spin where the frozen reference needs it (the two
    atoms' shells overlap slightly at the bond length)."""
    from scipy.linalg import sqrtm
    out = {}
    for m in sorted({k for r in refs for k in r}):
        idx = np.flatnonzero(ints.m == m)
        s_k = ints.ovlp[np.ix_(idx, idx)]
        pair = []
        for spin in (0, 1):
            cols = [r[m][spin] for r in refs if m in r and r[m][spin] is not None and r[m][spin].shape[1]]
            if not cols:
                pair.append(np.zeros((len(idx), 0)))
                continue
            c = np.hstack(cols)
            if orthonormal and len(cols) > 1:
                c = c @ np.real(np.linalg.inv(sqrtm(c.T @ s_k @ c)))
            pair.append(c)
        out[m] = tuple(pair)
    return out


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
    from .scf import axial_uhf
    mol, ints, ref, start, ion = embedded_start(element, partner, cfg, r, x, cholesky_tol=cholesky_tol,
                                                freeze_f=freeze_f, uncontract_ln=uncontract_ln, cv=cv)
    conv_tol_grad = 1e-7
    if (cfg.rest or cfg.p_shell) and freeze_f:
        # aufbau partners, frozen-f retry (TbC f8 at R_cov, 2026-12-02): shift 0.1 oscillates at
        # grad 5e-3; shift 0.5 reaches an energy stationary to 1e-14 Eh with the commutator stuck
        # at 4e-7, so the gradient criterion is PySCF's default 1e-5 here
        level_shift, conv_tol_grad = max(level_shift, RESCUE_LEVEL_SHIFT_FROZEN_F), 1e-5
    res = axial_uhf(ints, molecular_occupation(cfg, partner, element), start, reference=ref, level_shift=level_shift,
                    follow="update", max_cycle=max_cycle, diis_space=diis_space, diis_start=diis_start,
                    freeze_reference=freeze_f, conv_tol_grad=conv_tol_grad, verbose=verbose)
    if not res.converged and SGM_RESCUE:
        # excited determinants are saddle points of E: DIIS / MOM / IMOM circle around them (UO 5f1
        # m=0 7s2 6d1 and 5f2 7s2 6d1 arrangements, 2026-12-05: grad ~3e-3 after 300 cycles with
        # shift 0.1 or 0.5, MOM or IMOM, free or frozen f); square-gradient minimization from the
        # end point converges to the stationary point; the f character is checked by the caller
        from .scf import axial_uhf_sgm
        sgm = axial_uhf_sgm(ints, res, reference=ref, freeze_reference=freeze_f, max_iter=SGM_MAX_ITER,
                            conv_tol_grad=max(conv_tol_grad, 1e-5), verbose=verbose)
        if sgm.converged:
            res = sgm
        elif sgm.solver == "SGM_NO_STATIONARY_POINT":
            # recorded: the screen treats such a determinant by its symmetry sector
            res = dataclasses.replace(res, solver=sgm.solver)
    return mol, ints, res, ion


def embedded_start(element: str, partner: str, cfg: LnXConfig, r: float, x: str = "D", *,
                   cholesky_tol: float = 1e-8, freeze_f: bool = False, uncontract_ln: bool = False,
                   cv: bool = False, charge: int | None = None, spin: int | None = None):
    """(mol, ints, MOM reference, start density, metal ion): the free metal ion embedded (open f,
    and unless ``freeze_f`` its open s and d, followed), the partner ion embedded with its open
    shell followed when the configuration has one (``p_shell``), else the partner's minao."""
    from pyscf import gto, scf
    from .basis import axial_integrals
    from .ln_oxide import _ln_basis
    from .scf import embed_atomic_orbitals, minao_density
    ln_basis = _ln_basis(element, x, uncontract_ln, cv)
    atom, ion = ion_orbitals(element, cfg, ln_basis, cholesky_tol)
    x_basis = partner_basis(partner, x, cv)
    mol = gto.M(atom=f"{element} 0 0 0; {partner} 0 0 {r}", basis={element: ln_basis, partner: x_basis},
                charge=molecular_charge(element, partner, cfg) if charge is None else charge,
                spin=cfg.spin if spin is None else spin, verbose=0, max_memory=400000)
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
    o = ~on_ln
    if cfg.p_shell:
        patom, pion = partner_ion_orbitals(partner, cfg, x_basis, cholesky_tol)
        l = "spdf".index(cfg.p_shell[-1])
        p_index = {sp: set(_outer(patom, pion, sp, l, len((cfg.p_alpha, cfg.p_beta)[sp]))) for sp in (0, 1)}
        dm_x, ref_x = embed_atomic_orbitals(mol, ints, 1, patom, pion, lambda sp, j, m, w: j in p_index[sp])
        # always orthonormal: a scout starts free and falls back to the frozen-f rescue with this
        # same reference (DyTb, coverage sweep 2026-12-03: Dy 4f and Tb 4f in one m block, "frozen
        # orbitals of block -3 not orthonormal"); MOM following is unchanged by the Loewdin step
        ref = _merge_references(ints, [ref, ref_x], orthonormal=True)
        start = (dm_ln[0] + dm_x[0], dm_ln[1] + dm_x[1])
    else:
        dm_x = minao_density(mol, ints)
        start = (dm_ln[0] + dm_x[0] * np.outer(o, o), dm_ln[1] + dm_x[1] * np.outer(o, o))
    return mol, ints, ref, start, ion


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
                       "frozen_f" if freeze_f else "free", scf_solver=getattr(res, "solver", "DIIS"))
    if methods and res.converged:
        try:
            ref, nfz = frozen_first(mol, ints, res, element, partner)
            if nfz != valence_frozen_core_orbitals(mol):
                raise ValueError(f"frozen core {nfz} != valence frozen core {valence_frozen_core_orbitals(mol)}")
            point.correlation = axial_cc(ints, ref, mol.nelectron, nfz, methods, diagnostics=point.cc_diagnostics)
            if cv:
                ref_cv, nfz_cv = frozen_first(mol, ints, res, element, partner, cv=True)
                point.cc_diagnostics["frozen_valence"] = nfz
                point.cc_diagnostics["frozen_core_valence"] = nfz_cv
                point.correlation = {**{f"val_{k}": v for k, v in point.correlation.items()},
                                     **{f"cv_{k}": v for k, v in axial_cc(ints, ref_cv, mol.nelectron, nfz_cv,
                                                                          methods).items()}}
            point.cc_status = "CONVERGED"
        except CCNotConverged as exc:
            point.cc_status = f"NOT_CONVERGED: {exc}"
        except ValueError as exc:   # frozen core not separable by atom
            point.cc_status = f"FROZEN_CORE_UNDEFINED: {exc}"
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
    from .cc import CCNotConverged
    from .soc import axial_ghf, ghf_cc, spinor_hcore, spinor_start
    mol, ints, res, _ = diatomic_scf(element, partner, cfg, r, x, freeze_f=freeze_f, uncontract_ln=True)
    if not res.converged:
        return {"status": "SCF_NOT_CONVERGED"}
    h2, hsf = spinor_hcore(mol, ints.transform)
    n = hsf.shape[0]
    hsf2 = np.block([[hsf, np.zeros((n, n))], [np.zeros((n, n)), hsf]])
    start, _ = spinor_start(res, lowest_omega_flip(cfg))
    out = {"status": "COMPLETED", "nao": mol.nao_nr(),
           "omega_twice": int(2 * cfg.m_l + (-1 if lowest_omega_flip(cfg) else 1) * cfg.spin)}
    for label, h in (("sf", hsf2), ("so", h2)):
        g = axial_ghf(ints, h, start, follow=list(range(start.shape[1])), level_shift=0.1)
        if not g.converged:   # "ghf_rule": failed under the energy-stable criterion (not stale)
            return {"status": f"GHF_{label}_NOT_CONVERGED", "ghf_rule": "energy_stable", "ghf_grad": g.grad,
                    "ghf_cycles": g.cycles}
        out[label] = {"hf": g.e_tot, "ghf_converged_by": g.converged_by, "ghf_grad": g.grad, "ghf_cycles": g.cycles}
        if "ccsd(t)" in methods:
            try:
                g, nfz = frozen_first_spinors(mol, ints, g, element, partner)
            except ValueError as exc:
                return {"status": f"FROZEN_CORE_UNDEFINED: {exc}"}
            if nfz != 2 * valence_frozen_core_orbitals(mol):
                return {"status": f"FROZEN_CORE_UNDEFINED: {nfz} != 2 x {valence_frozen_core_orbitals(mol)}"}
            try:     # a failed point is recorded (the route fails closed), never raised into the pool
                c = ghf_cc(ints, h, g, nfz, virtual_cutoff=virtual_cutoff)
            except CCNotConverged as exc:
                return {"status": f"GCCSD_{label.upper()}_NOT_CONVERGED: {exc}"}
            out[label].update({"ccsd": g.e_tot + c["ccsd"], "ccsd(t)": g.e_tot + c["ccsd(t)"],
                               "n_virtual": c["n_virtual"], "retried_with_shift": c.get("retried_with_shift", False)})
    out["delta_so_hartree"] = {k: out["so"][k] - out["sf"][k] for k in ("hf", "ccsd", "ccsd(t)") if k in out["so"]}
    return out
