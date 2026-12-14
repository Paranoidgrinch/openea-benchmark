"""Spin-orbit increment for axial determinants: Omega-blocked GHF + GCCSD(T), real arithmetic.

Spin-orbital basis: alpha and beta copies of the axial AOs.  The X2C-1e two-component
one-electron Hamiltonian is real in this basis (checked) and conserves
Omega = m + sigma: the alpha-alpha and beta-beta blocks are diagonal in m, the
alpha-beta block couples alpha m only with beta m + 1 (PrO aDZ: every other element
< 1e-9).  With the spin-free Coulomb interaction the GHF Fock, the spinors and the
GCCSD amplitudes are all real (generalization of the UO pilot, which ran complex GHF in
Jz blocks).

Increment: Delta_SO = E[h_2c] - E[h_sf'] with the same GHF/GCCSD(T) code, where h_sf'
= (h_aa + h_bb) / 2 is the scalar part of the same two-component Hamiltonian (the
one-component sfX2C differs from it by a picture-change term, PrO core elements up to
0.39 Eh, that is not spin-orbit).  Spin-orbit from X2C-1e only (no two-electron
spin-orbit screening): an overestimate, to be carried as an uncertainty.

Lowest Omega component: Omega = Lambda - S for a less than half-filled f shell (regular
multiplet: M_S = -S), Lambda + S for more than half filled (M_S = +S); the start is the
axial UHF determinant with alpha and beta exchanged when M_S = -S is needed.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.linalg import eigh

from .basis import AxialIntegrals, axial_ao_transform

IMAG_TOLERANCE = 1.0e-11   # relative


def spinor_hcore(mol, u: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
    """(h_2c, h_sf'): X2C-1e two-component hcore over [alpha axial AOs, beta axial AOs] and
    its scalar part (h_aa + h_bb)/2, both real."""
    from pyscf import scf
    if u is None:
        u, _ = axial_ao_transform(mol)
    n = u.shape[0]
    h = scf.GHF(mol).x2c1e().get_hcore()
    ug = np.zeros((2 * n, 2 * n), complex)
    ug[:n, :n] = ug[n:, n:] = u
    hax = ug.conj().T @ h @ ug
    scale = np.abs(hax.real).max()
    if np.abs(hax.imag).max() > IMAG_TOLERANCE * scale:
        raise ValueError(f"two-component hcore not real in the axial basis ({np.abs(hax.imag).max():.1e})")
    h2 = np.ascontiguousarray(hax.real)
    h2 = 0.5 * (h2 + h2.T)
    return h2, 0.5 * (h2[:n, :n] + h2[n:, n:])


def _j(eri, dm):
    if hasattr(eri, "jk"):
        return eri.jk(dm)[0]
    n = dm.shape[0]
    return (eri.reshape(n * n, n * n) @ (0.5 * (dm + dm.T)).reshape(n * n)).reshape(n, n)


def _k(eri, dm):
    """K_pq = sum_rs (pr|sq) D_rs for any real D (also the non-symmetric alpha-beta block)."""
    if hasattr(eri, "r"):
        out = np.zeros_like(dm)
        for start in range(0, eri.nvec, 256):
            r, i = eri.r[start:start + 256], eri.i[start:start + 256]
            out += (r @ dm @ r).sum(axis=0) - (i @ dm @ i).sum(axis=0)
        return out
    return np.einsum("prsq,rs->pq", eri, dm, optimize=True)


def ghf_fock(ints: AxialIntegrals, h2: np.ndarray, dm: np.ndarray) -> tuple[np.ndarray, float]:
    n = ints.hcore.shape[0]
    daa, dab, dbb = dm[:n, :n], dm[:n, n:], dm[n:, n:]
    j = _j(ints.eri, daa + dbb)
    kab = _k(ints.eri, dab)
    g = np.block([[j - _k(ints.eri, daa), -kab], [-kab.T, j - _k(ints.eri, dbb)]])
    f = h2 + g
    e = float(np.sum(h2 * dm) + 0.5 * np.sum(g * dm) + ints.energy_nuc)
    return f, e


@dataclass
class AxialGHFResult:
    e_tot: float
    converged: bool
    cycles: int
    mo_coeff: np.ndarray      # (2n, 2n) real spinors, occupied first, energy order within
    mo_energy: np.ndarray
    nocc: int
    two_omega: np.ndarray     # 2 Omega of every spinor
    converged_by: str = ""    # "gradient" or "energy_stable" (GHF_ENERGY_STABLE_CYCLES, GHF_STABLE_GRAD_TOL)
    grad: float = float("nan")


# UO SO points, 2026-12-09: the SO GHF energy is stationary to 1e-12 Eh from cycle ~40 on, the
# commutator hovers at 1-2e-7 (noise floor of Cholesky 1e-8 integrals over ~580 spinors), so
# reaching conv_tol_grad = 1e-7 was luck (UO anion 5f3 7s2: 120 cycles in one run, not within 200
# in the route run; both UO charges ended SO_FAILED).  A GHF whose energy changed by less than
# conv_tol in each of the last GHF_ENERGY_STABLE_CYCLES cycles with a gradient below
# GHF_STABLE_GRAD_TOL is converged (energy error ~ grad^2 ~ 1e-10 Eh).
GHF_ENERGY_STABLE_CYCLES = 10
GHF_STABLE_GRAD_TOL = 1e-5


def spinor_start(uhf, flip: bool) -> tuple[np.ndarray, list[int]]:
    """Occupied spinors (2n x nocc) of an axial UHF determinant; ``flip`` exchanges alpha
    and beta (M_S -> -M_S).  Returns the spinors and their 2 Omega."""
    ca, cb = uhf.mo_coeff
    na, nb = uhf.nocc
    ma, mb = uhf.mo_m
    n = ca.shape[0]
    cols, w = [], []
    for spin, (c, nocc, ms) in enumerate(((ca, na, ma), (cb, nb, mb))):
        to_beta = (spin == 0) == flip
        for j in range(nocc):
            v = np.zeros(2 * n)
            if to_beta:
                v[n:] = c[:, j]
                w.append(2 * int(ms[j]) - 1)
            else:
                v[:n] = c[:, j]
                w.append(2 * int(ms[j]) + 1)
            cols.append(v)
    return np.array(cols).T, w


def axial_ghf(ints: AxialIntegrals, h2: np.ndarray, start: np.ndarray, follow: list[int] | None = None, *,
              max_cycle: int = 200, conv_tol: float = 1e-10, conv_tol_grad: float = 1e-7,
              diis_space: int = 12, level_shift: float = 0.0, verbose: bool = False) -> AxialGHFResult:
    """GHF of one Omega-blocked determinant: the number of spinors per Omega block is that
    of ``start`` (columns: occupied spinors, each in one block).  ``follow``: columns of
    ``start`` to keep by maximum overlap with the previous iteration (open f / 6s)."""
    from pyscf.lib.diis import DIIS
    n = ints.hcore.shape[0]
    two_omega = np.concatenate([2 * ints.m + 1, 2 * ints.m - 1])
    blocks = {int(w): np.flatnonzero(two_omega == w) for w in np.unique(two_omega)}
    s = ints.ovlp
    sg = np.zeros((2 * n, 2 * n))
    sg[:n, :n] = sg[n:, n:] = s
    count, targets = {}, {}
    for col in range(start.shape[1]):
        w = [k for k, idx in blocks.items()
             if start[idx, col] @ sg[np.ix_(idx, idx)] @ start[idx, col] > 0.99]
        if len(w) != 1:
            raise ValueError(f"start spinor {col} not in one Omega block")
        count[w[0]] = count.get(w[0], 0) + 1
        if follow and col in follow:
            targets.setdefault(w[0], []).append(start[blocks[w[0]], col])
    dm = start @ start.T
    diis = DIIS()
    diis.space = diis_space
    e_old, converged, converged_by, changes = None, False, "", []

    def diagonalize(f):
        coeff, energy, occ, wl = np.zeros((2 * n, 2 * n)), np.zeros(2 * n), np.zeros(2 * n, bool), np.zeros(2 * n, int)
        col = 0
        for k, idx in blocks.items():
            e_k, c_k = eigh(f[np.ix_(idx, idx)], sg[np.ix_(idx, idx)])
            nk = count.get(k, 0)
            pick = []
            for t in targets.get(k, [])[:nk]:
                ov = (t @ sg[np.ix_(idx, idx)] @ c_k) ** 2
                ov[pick] = -1.0
                pick.append(int(np.argmax(ov)))
            if k in targets:
                targets[k] = [c_k[:, j] for j in pick]
            pick += [j for j in range(len(idx)) if j not in pick][:nk - len(pick)]
            order = sorted(pick) + [j for j in range(len(idx)) if j not in pick]
            w_ = len(idx)
            coeff[idx, col:col + w_] = c_k[:, order]
            energy[col:col + w_] = e_k[order]
            occ[col:col + nk] = True
            wl[col:col + w_] = k
            col += w_
        return coeff, energy, occ, wl

    for cycle in range(1, max_cycle + 1):
        f, e = ghf_fock(ints, h2, dm)
        err = f @ dm @ sg - sg @ dm @ f
        grad = float(np.abs(err).max())
        if verbose:
            print(f"GHF cycle {cycle:3d}  E = {e:.12f}  grad = {grad:.2e}", flush=True)
        if e_old is not None:
            changes.append(abs(e - e_old))
        if changes and changes[-1] < conv_tol and grad < conv_tol_grad:
            converged, converged_by = True, "gradient"
            break
        if (len(changes) >= GHF_ENERGY_STABLE_CYCLES and max(changes[-GHF_ENERGY_STABLE_CYCLES:]) < conv_tol
                and grad < GHF_STABLE_GRAD_TOL):
            converged, converged_by = True, "energy_stable"
            break
        e_old = e
        if cycle > 1:
            f = diis.update(f, err)
        if level_shift:
            f = f + level_shift * (sg - sg @ dm @ sg)
        coeff, energy, occ, wl = diagonalize(f)
        dm = coeff[:, occ] @ coeff[:, occ].T
    f, e = ghf_fock(ints, h2, dm)
    coeff, energy, occ, wl = diagonalize(f)
    order = np.lexsort((energy, ~occ))
    return AxialGHFResult(e_tot=e, converged=converged, cycles=cycle, mo_coeff=coeff[:, order],
                          mo_energy=energy[order], nocc=int(occ.sum()), two_omega=wl[order],
                          converged_by=converged_by, grad=grad)


def ghf_cc(ints: AxialIntegrals, h2: np.ndarray, ghf: AxialGHFResult, nfrozen: int,
           with_t: bool = True, conv_tol: float = 1e-9, virtual_cutoff: float | None = None,
           max_memory_gb: float = 120.0) -> dict:
    """GCCSD(T) on the GHF spinors (``nfrozen`` lowest spinors frozen), PySCF GCCSD with
    integrals built from the axial (Cholesky or dense) integrals.  ``virtual_cutoff``
    (Eh): virtual spinors above it are dropped (tight primitives of an uncontracted basis;
    the same cutoff in both Hamiltonians of an increment)."""
    nkeep = ghf.mo_coeff.shape[1]
    if virtual_cutoff is not None:
        nkeep = ghf.nocc + int(np.sum(ghf.mo_energy[ghf.nocc:] < virtual_cutoff))
    c = ghf.mo_coeff[:, nfrozen:nkeep]
    nocc = ghf.nocc - nfrozen
    nmo = c.shape[1]
    need_gb = 8.0 * ((nmo - nocc) ** 4 + 2 * nocc * (nmo - nocc) ** 3) / 1e9
    if need_gb > max_memory_gb:
        raise MemoryError(f"GCCSD integrals need {need_gb:.0f} GB (> {max_memory_gb:.0f}): "
                          f"{nmo - nocc} virtual spinors; lower virtual_cutoff")
    # The kept virtual count is known only now (UO unc-aDZ: 168 spinors below 5 Eh against 145
    # from the contracted basis, peak 34 GB against 24 GB reserved): the point's reservation
    # becomes its resident memory plus what GCCSD(T) adds, waiting at the memory gate if it grows.
    import os
    from ..point_pool import _rss_mb, core_slot
    from .cholesky import AxialCholesky as _Chol
    nvec = ints.eri.nvec if isinstance(ints.eri, _Chol) else None
    rss = _rss_mb(os.getpid()) or 0.0
    with core_slot(reserve_mb=rss + gccsd_extra_memory_mb(nocc, nmo - nocc, nvec, nmo)):
        return _ghf_cc_run(ints, h2, ghf, c, nocc, nmo, with_t, conv_tol)


GCCSD_MAX_CYCLE = 200
GCCSD_OVERHEAD = 1.4     # smaller integral blocks, amplitudes and PySCF temporaries


def gccsd_extra_memory_mb(nocc: int, nvir: int, nvec: int | None, nmo: int) -> float:
    """Memory GCCSD(T) adds on top of the GHF: the antisymmetrized integral blocks (vvvv, ovvv
    and the (T) view of ovvv dominate, GCCSD_OVERHEAD for the rest) and, with Cholesky
    integrals, the six MO vector arrays (alpha / beta real and imaginary parts and their sums)
    held while the blocks are built (UO unc-aDZ: 2890 x 188^2 doubles each)."""
    blocks = 8.0 * (nvir ** 4 + 2 * nocc * nvir ** 3) / 1e6
    vectors = 6 * 8.0 * nvec * nmo ** 2 / 1e6 if nvec else 0.0
    return GCCSD_OVERHEAD * blocks + vectors


def _ghf_cc_run(ints: AxialIntegrals, h2: np.ndarray, ghf: AxialGHFResult, c: np.ndarray, nocc: int, nmo: int,
                with_t: bool, conv_tol: float) -> dict:
    from pyscf import cc, gto, scf
    from pyscf.cc import gccsd
    from .cholesky import AxialCholesky, mo_block
    n = ints.hcore.shape[0]
    f_ao, _ = ghf_fock(ints, h2, ghf.mo_coeff[:, :ghf.nocc] @ ghf.mo_coeff[:, :ghf.nocc].T)
    fock = c.T @ f_ao @ c
    ca, cb = c[:n], c[n:]
    if isinstance(ints.eri, AxialCholesky):
        ra, ia = ints.eri.mo(ca)
        rb, ib = ints.eri.mo(cb)
        vec = (ra + rb, ia + ib)
        o, v = slice(0, nocc), slice(nocc, nmo)

        def block(x1, x2, x3, x4):
            return np.ascontiguousarray(mo_block(vec, vec, x1, x2, x3, x4, antisymmetrize=True))
    else:
        eri_mo = sum(np.einsum("ijkl,ip,jq,kr,ls->pqrs", ints.eri, c1, c1, c2, c2, optimize=True)
                     for c1 in (ca, cb) for c2 in (ca, cb))
        phys = eri_mo.transpose(0, 2, 1, 3) - eri_mo.transpose(0, 2, 3, 1)
        o, v = slice(0, nocc), slice(nocc, nmo)

        def block(x1, x2, x3, x4):
            return np.ascontiguousarray(phys[x1, x2, x3, x4])
    mol = gto.M(atom="He 0 0 0", basis="sto-3g", verbose=0)   # carrier only
    mol.nelectron = nocc
    mf = scf.GHF(mol)
    mf.mo_occ = np.array([1.0] * nocc + [0.0] * (nmo - nocc))
    mf.mo_energy = np.diag(fock).copy()
    mf.mo_coeff = np.eye(nmo)
    mf.e_tot = ghf.e_tot
    mf.converged = True
    mycc = cc.GCCSD(mf)
    mycc.conv_tol = conv_tol
    mycc.max_cycle = GCCSD_MAX_CYCLE
    mycc.verbose = 0
    mycc.get_e_hf = lambda *args, **kwargs: ghf.e_tot   # the carrier mf has no integrals
    eris = gccsd._PhysicistsERIs()
    eris.mol = mol
    eris.nocc = nocc
    eris.fock = fock
    eris.mo_energy = np.diag(fock).copy()
    eris.e_hf = ghf.e_tot
    eris.oooo = block(o, o, o, o)
    eris.ooov = block(o, o, o, v)
    eris.oovv = block(o, o, v, v)
    eris.ovov = block(o, v, o, v)
    eris.ovvo = block(o, v, v, o)
    eris.ovvv = block(o, v, v, v)
    eris.vvvv = block(v, v, v, v)
    mycc.kernel(eris=eris)
    retried = False
    if not mycc.converged:
        # Second attempt as for the scalar CC (``axial.cc``): virtual denominators shifted by
        # RETRY_ENERGY_SHIFT (PySCF subtracts the shifted diagonal from Fvv as well, so the
        # solution is unchanged), DIIS 12, twice the iterations, from MP2 amplitudes again.
        # TbAt 4f9 6s1 at 3.44 A, 2026-12-03: unshifted GCCSD not converged in 200 iterations.
        from .cc import RETRY_ENERGY_SHIFT, RETRY_ITERATION_FACTOR, CCNotConverged
        first = float(mycc.e_corr)
        mycc.level_shift = RETRY_ENERGY_SHIFT
        mycc.diis_space = max(mycc.diis_space, 12)
        mycc.max_cycle = RETRY_ITERATION_FACTOR * GCCSD_MAX_CYCLE
        mycc.kernel(eris=eris)
        if not mycc.converged:
            raise CCNotConverged(f"GCCSD: no convergence (E_corr {first:.6f}; with shift {RETRY_ENERGY_SHIFT} "
                                 f"{mycc.e_corr:.6f})")
        retried = True
    from .cc import check_singles
    max_t1 = float(np.abs(mycc.t1).max(initial=0.0))
    check_singles("GCCSD", max_t1)       # spurious root (shifted retry) or broken-down reference
    out = {"ccsd": float(mycc.e_corr), "converged": True, "n_virtual": nmo - nocc, "retried_with_shift": retried,
           "max_t1": max_t1}
    if with_t:
        out["ccsd(t)"] = out["ccsd"] + gccsd_t_energy(mycc.t1, mycc.t2, eris)
    return out


def gccsd_t_energy(t1, t2, eris) -> float:
    """Spin-orbital (T) over occupied triples i > j > k with BLAS over the virtuals (UO
    pilot, fast_gccsd_t.py; equals pyscf.cc.gccsd_t, whose loops ran PrO aDZ for > 1 h on
    two cores).  Real amplitudes and integrals; canonical diagonal Fock (eris.mo_energy)."""
    from pyscf import lib
    nocc, nvir = t1.shape
    e = np.asarray(eris.mo_energy)
    eo, ev = e[:nocc], e[nocc:]
    ovvv_r = np.asarray(eris.ovvv).reshape(nocc, nvir, nvir * nvir)
    ooov = np.asarray(eris.ooov)
    oovv = np.asarray(eris.oovv)
    eabc = lib.direct_sum("a+b+c->abc", ev, ev, ev)

    def x(i, j, k):
        a = (-t2[j, k] @ ovvv_r[i]).reshape(nvir, nvir, nvir)
        return a - np.tensordot(ooov[j, k], t2[i], axes=(0, 0))

    def pabc(y):
        return y - y.transpose(1, 0, 2) - y.transpose(2, 1, 0)

    et = 0.0
    for i in range(nocc):
        for j in range(i):
            for k in range(j):
                c = pabc(x(i, j, k) - x(j, i, k) - x(k, j, i))
                d = pabc(np.multiply.outer(t1[i], oovv[j, k]) - np.multiply.outer(t1[j], oovv[i, k])
                         - np.multiply.outer(t1[k], oovv[j, i]))
                et += float(np.vdot(c, (c + d) / (eo[i] + eo[j] + eo[k] - eabc)))
    return et / 6.0


def time_reversed(ints: AxialIntegrals, c: np.ndarray) -> np.ndarray:
    """Kramers partner of a real spinor c = [c_alpha; c_beta] over the axial AOs: T(chi_m alpha) =
    chi_-m beta, T(chi_m beta) = -chi_-m alpha (chi_-m = chi_m^*, ``basis.axial_ao_transform``)."""
    n = ints.hcore.shape[0]
    partner = _mirror_index(ints)
    out = np.zeros_like(c)
    out[n + partner] = c[:n]
    out[partner] = -c[n:]
    return out


def _mirror_index(ints: AxialIntegrals) -> np.ndarray:
    """Index of chi_-m for every axial AO chi_m (itself for m = 0)."""
    u = ints.transform
    n = u.shape[0]
    out = np.arange(n)
    for j in range(n):
        if ints.m[j] == 0:
            continue
        target = u[:, j].conj()
        for k in np.flatnonzero(ints.m == -ints.m[j]):
            if np.abs(u[:, k] - target).max() < 1e-12:
                out[j] = k
                break
        else:
            raise ValueError(f"axial AO {j}: no m -> -m partner")
    return out


def axial_ghf_aoc(ints: AxialIntegrals, h2: np.ndarray, start: np.ndarray, open_col: int, *,
                  max_cycle: int = 300, conv_tol: float = 1e-10, conv_tol_grad: float = 1e-7,
                  diis_space: int = 12, level_shift: float = 0.1, verbose: bool = False) -> AxialGHFResult:
    """Kramers-averaged GHF of a determinant with one unpaired electron (average of configuration,
    as DIRAC's open-shell reference): the open spinor ``open_col`` of ``start`` and its Kramers
    partner carry 1/2 electron each, all other occupied spinors are closed Kramers pairs.  The
    averaged density has no spin polarization, so the soft spin-polarization mode of a heavy pi^1
    anion is absent (PbO- 2Pi: the pure-Lambda UHF / GHF are no minimum there; minimization ends
    0.58 eV lower at <S^2> 1.57).

    Each iteration fills every Omega block by energy: the closed spinors of the block, then in the
    open block and its mirror block the next spinor with 1/2.  Returned: the determinant (closed +
    open spinor) with its own energy; orbitals are those of the averaged Fock (not Brillouin for
    the determinant: ``ghf_semicanonical`` before CC)."""
    from pyscf.lib.diis import DIIS
    n = ints.hcore.shape[0]
    two_omega = np.concatenate([2 * ints.m + 1, 2 * ints.m - 1])
    blocks = {int(w): np.flatnonzero(two_omega == w) for w in np.unique(two_omega)}
    s = ints.ovlp
    sg = np.zeros((2 * n, 2 * n))
    sg[:n, :n] = sg[n:, n:] = s
    closed = {}
    open_block = None
    for col in range(start.shape[1]):
        w = [k for k, idx in blocks.items() if start[idx, col] @ sg[np.ix_(idx, idx)] @ start[idx, col] > 0.99]
        if len(w) != 1:
            raise ValueError(f"start spinor {col} not in one Omega block")
        if col == open_col:
            open_block = w[0]
        else:
            closed[w[0]] = closed.get(w[0], 0) + 1
    mirror = -open_block
    if closed.get(open_block, 0) != closed.get(mirror, 0):
        raise ValueError("closed spinors of the open block and its mirror block are not Kramers pairs")
    c_open = start[:, open_col]
    dm = (start[:, [j for j in range(start.shape[1]) if j != open_col]]
          @ start[:, [j for j in range(start.shape[1]) if j != open_col]].T
          + 0.5 * (np.outer(c_open, c_open) + np.outer(time_reversed(ints, c_open), time_reversed(ints, c_open))))
    diis = DIIS()
    diis.space = diis_space
    e_old, converged, changes = None, False, []

    def diagonalize(f):
        coeff, energy, occ, wl = np.zeros((2 * n, 2 * n)), np.zeros(2 * n), np.zeros(2 * n), np.zeros(2 * n, int)
        col = 0
        for k, idx in blocks.items():
            e_k, c_k = eigh(f[np.ix_(idx, idx)], sg[np.ix_(idx, idx)])
            nk = closed.get(k, 0)
            w_ = len(idx)
            coeff[idx, col:col + w_], energy[col:col + w_], wl[col:col + w_] = c_k, e_k, k
            occ[col:col + nk] = 1.0
            if k in (open_block, mirror):
                occ[col + nk] = 0.5
            col += w_
        return coeff, energy, occ, wl

    for cycle in range(1, max_cycle + 1):
        f, e = ghf_fock(ints, h2, dm)
        err = f @ dm @ sg - sg @ dm @ f
        grad = float(np.abs(err).max())
        if verbose:
            print(f"AOC-GHF cycle {cycle:3d}  E_av = {e:.12f}  grad = {grad:.2e}", flush=True)
        if e_old is not None:
            changes.append(abs(e - e_old))
        if changes and changes[-1] < conv_tol and grad < conv_tol_grad:
            converged = True
            break
        e_old = e
        if cycle > 1:
            f = diis.update(f, err)
        if level_shift:
            f = f + level_shift * (sg - sg @ dm @ sg)
        coeff, energy, occ, wl = diagonalize(f)
        dm = (coeff * occ) @ coeff.T
    f, e_av = ghf_fock(ints, h2, dm)
    coeff, energy, occ, wl = diagonalize(f)
    # determinant: closed spinors + the open spinor of the open block (not its mirror partner)
    det = occ == 1.0
    det_open = np.flatnonzero((occ == 0.5) & (wl == open_block))
    det[det_open] = True
    order = np.lexsort((energy, ~det))
    c_det = coeff[:, order]
    nocc = int(det.sum())
    _, e_det = ghf_fock(ints, h2, c_det[:, :nocc] @ c_det[:, :nocc].T)
    return AxialGHFResult(e_tot=e_det, converged=converged, cycles=cycle, mo_coeff=c_det, mo_energy=energy[order],
                          nocc=nocc, two_omega=wl[order], converged_by="aoc" if converged else "", grad=grad)


def ghf_semicanonical(ints: AxialIntegrals, h2: np.ndarray, ghf: AxialGHFResult, nfrozen: int) -> AxialGHFResult:
    """Active occupied (after the first ``nfrozen``) and virtual spinors rotated, per Omega block, to
    diagonalize the determinant's own Fock matrix: (T) uses its diagonal as orbital energies.  The
    identity for a converged (Brillouin, canonical) GHF."""
    from dataclasses import replace
    c = np.array(ghf.mo_coeff)
    f, _ = ghf_fock(ints, h2, c[:, :ghf.nocc] @ c[:, :ghf.nocc].T)
    labels = np.asarray(ghf.two_omega)
    energy = np.array(ghf.mo_energy, dtype=float)
    cols_all = np.arange(c.shape[1])
    for space in (cols_all[nfrozen:ghf.nocc], cols_all[ghf.nocc:]):
        for k in np.unique(labels[space]):
            cols = space[labels[space] == k]
            e_k, v = np.linalg.eigh(c[:, cols].T @ f @ c[:, cols])
            c[:, cols], energy[cols] = c[:, cols] @ v, e_k
    fz = cols_all[:nfrozen]
    energy[fz] = np.einsum("pi,pq,qi->i", c[:, fz], f, c[:, fz])
    occ_order = nfrozen + np.argsort(energy[nfrozen:ghf.nocc], kind="stable")
    vir_order = ghf.nocc + np.argsort(energy[ghf.nocc:], kind="stable")
    order = np.concatenate([fz, occ_order, vir_order])
    return replace(ghf, mo_coeff=c[:, order], mo_energy=energy[order], two_omega=labels[order])
