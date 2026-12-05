"""Symmetry-blocked CCSD(T) for Route A points: symcc on the Abelian irrep blocks of the PySCF
reference, two-electron integrals from a pivoted AO Cholesky decomposition.

Same reference as the PySCF path of ``adaptive.stage3_execution``: the converged RHF, UHF or
semicanonical UHF-from-ROHF object, its frozen-core count, its full MO Fock matrix (f_ov of the
semicanonical ROHF reference included; X2C and ECPs live in the one-electron part only).  CCSD
is symcc's port of CCpy's spin-integrated equations on BlockTensors: every amplitude and
integral is stored only for the irrep combinations the point group (C2v, D2h and subgroups,
XOR of PySCF's irrep ids) allows, so the (vv|vv) integrals and T2 shrink to about 1/4 (C2v) or
1/8 (D2h) of PySCF's dense UCCSD arrays.  (T) is CCpy's CCSD(T) correction from dense
n_v^3 n_o integral blocks.

Measured 2026-12-04 (VO 4Sigma-, UHF, frozen [Ar] + O 1s, 8 threads on a loaded node), against
Route A's production PySCF path (blockwise UCCSD integrals, ``uccsd_eris``): aug-cc-pVTZ symcc
4.3 GB against 2.7 GB; aug-cc-pVQZ 831 s / 22.1 GB against 974 s / 17.5 GB (CCSD 392 s against
648 s, (T) about equal).  Not yet a memory gain: the same-spin (vv|vv) blocks are stored dense
(PySCF packs a<b, c<d), which eats the C2v factor 4, plus a second copy of the Cholesky vectors
(contiguous range slices) and the SCF's AO integrals during CC.  Opt-in (OPENEA_CC_ENGINE=SYMCC)
until those are removed.  The Cholesky tolerance sets the integral error: CHOLESKY_TOL = 1e-8
keeps CCSD within ~1e-9 Eh of the exact integrals (O2 cc-pVTZ), so the engines agree to their
convergence thresholds.
"""
from __future__ import annotations

import contextlib
import io
import os
from dataclasses import dataclass
from types import SimpleNamespace
from typing import Any

import numpy as np

ENGINE_ENV = "OPENEA_CC_ENGINE"         # "PYSCF" (default) or "SYMCC"
CHOLESKY_TOL = 1.0e-8      # O2 3Sigma-g cc-pVTZ CCSD vs exact integrals: 1e-6 -> 2.3e-7 Eh, 1e-7 -> 3.8e-8, 1e-8 -> 1.3e-9 (+40 % vectors)
ENGINE_LABEL = "SYMCC_IRREP_BLOCKS"
TRIPLES_SLICES = {"aa": ("vooo", "vvov", "oovv", "vovv", "ooov"),
                  "ab": ("ovoo", "vooo", "vvvo", "vvov", "vovv", "ovvv", "ooov", "oovo", "oovv"),
                  "bb": ("vooo", "vvov", "oovv", "vovv", "ooov")}
TWO_BODY_SLICES = tuple(a + b + c + d for a in "ov" for b in "ov" for c in "ov" for d in "ov")


def cc_engine() -> str:
    return os.environ.get(ENGINE_ENV, "PYSCF").strip().upper()


@dataclass
class SymccResult:
    correlation: float
    triples: float | None
    converged: bool
    iterations: int
    t1: tuple            # (t1a, t1b), PySCF layout (occ, vir)
    t2: tuple            # (t2aa, t2ab, t2bb), PySCF layout (occ, occ, vir, vir)
    nvec: int


class _Spin(SimpleNamespace):
    pass


D2H_FAMILY = ("D2h", "C2v", "C2h", "D2", "Cs", "Ci", "C2", "C1")


def _orbital_labels(mf: Any, c: np.ndarray) -> np.ndarray:
    """Irrep ids of the orbitals in an Abelian group, combined by XOR.  PySCF's linear groups
    (Coov, Dooh) number their irreps so that id % 10 is the id in the C2v / D2h subgroup
    (E2x = 10 -> A1, E3x = 12 -> B1, ...); their own ids do not combine by XOR.  Other
    non-Abelian groups raise (the caller falls back to the PySCF path)."""
    mol = mf.mol
    if not mol.symmetry:
        return np.zeros(c.shape[1], dtype=int)
    from pyscf import symm
    ids = np.asarray(symm.label_orb_symm(mol, mol.irrep_id, mol.symm_orb, c, check=True), dtype=int)
    if mol.groupname in ("Coov", "Dooh"):
        return ids % 10
    if mol.groupname not in D2H_FAMILY:
        raise ValueError(f"irrep labels: point group {mol.groupname} has no XOR product of its irrep ids")
    return ids


def _label_ranges(lab: tuple, n_occ: int) -> None:
    """(start, stop) of each run of equal labels, occupied and virtual separately."""
    out = []
    for lo, hi in ((0, n_occ), (n_occ, len(lab))):
        i = lo
        while i < hi:
            j = i
            while j < hi and lab[j] == lab[i]:
                j += 1
            out.append((i, j))
            i = j
    return out


def correlated_spins(mf: Any, nfrozen: int, cholesky: np.ndarray) -> dict[str, _Spin]:
    """Per spin: correlated orbitals (occupied then virtual, each sorted by irrep so every label
    group is contiguous), their MO Cholesky vectors, Fock matrix and labels."""
    from pyscf import lib
    if isinstance(mf.mo_coeff, np.ndarray) and mf.mo_coeff.ndim == 2:      # RHF
        coeffs, occs = (mf.mo_coeff, mf.mo_coeff), (mf.mo_occ / 2, mf.mo_occ / 2)
        fock_ao = mf.get_fock()
        focks = (fock_ao, fock_ao)
    else:
        coeffs, occs = mf.mo_coeff, mf.mo_occ
        focks = mf.get_fock()
    out = {}
    for s, c, occ, f_ao in zip("ab", coeffs, occs, focks):
        n_occ = int(round(float(np.sum(occ))))
        lab_all = _orbital_labels(mf, c)
        occ_idx = nfrozen + np.argsort(lab_all[nfrozen:n_occ], kind="stable")
        vir_idx = n_occ + np.argsort(lab_all[n_occ:], kind="stable")
        order = np.concatenate([occ_idx, vir_idx])
        cs = c[:, order]
        lab = tuple(int(x) for x in lab_all[order])
        out[s] = _Spin(vec=np.ascontiguousarray(lib.einsum("Pmn,mp,nq->Ppq", cholesky, cs, cs)),
                       f=cs.T @ np.asarray(f_ao) @ cs, no=n_occ - nfrozen, lab=lab,
                       ranges=_label_ranges(lab, n_occ - nfrozen), pairs={})
    return out


class _Integrals:
    """<pq|rs> blocks from MO Cholesky vectors; every (range x range) slice of the vectors is
    made contiguous once and reused, so each block is one GEMM (plus one for the exchange)."""

    def __init__(self, spins: dict[str, _Spin]):
        self.spins = spins

    def _pair(self, s: str, r1: tuple, r2: tuple) -> np.ndarray:
        d = self.spins[s]
        key = (r1, r2)
        if key not in d.pairs:
            d.pairs[key] = np.ascontiguousarray(d.vec[:, r1[0]:r1[1], r2[0]:r2[1]]).reshape(d.vec.shape[0], -1)
        return d.pairs[key]

    def block(self, s1: str, s2: str, r: list, antisymmetrize: bool) -> np.ndarray:
        """<pq|rs> = (pr|qs) [- (ps|qr)] for contiguous ranges r = [p, q, r, s]."""
        n = [b - a for a, b in r]
        out = (self._pair(s1, r[0], r[2]).T @ self._pair(s2, r[1], r[3])
               ).reshape(n[0], n[2], n[1], n[3]).transpose(0, 2, 1, 3)
        if antisymmetrize:
            out = out - (self._pair(s1, r[0], r[3]).T @ self._pair(s2, r[1], r[2])
                         ).reshape(n[0], n[3], n[1], n[2]).transpose(0, 2, 3, 1)
        return np.ascontiguousarray(out)

    def drop_cache(self) -> None:
        for d in self.spins.values():
            d.pairs.clear()


def _ranges_of(idx: np.ndarray) -> tuple[int, int]:
    return int(idx[0]), int(idx[-1]) + 1


def blocked_hamiltonian(spins: dict[str, _Spin], ints: _Integrals):
    from symcc.blocktensor import BlockTensor, Space
    sp = {(s, "o"): Space(spins[s].lab[:spins[s].no], "xor") for s in "ab"}
    sp.update({(s, "v"): Space(spins[s].lab[spins[s].no:], "xor") for s in "ab"})
    off = {(s, "o"): 0 for s in "ab"} | {(s, "v"): spins[s].no for s in "ab"}
    H = SimpleNamespace(spaces=sp)
    for s in "ab":
        ns = SimpleNamespace()
        for name in ("oo", "ov", "vo", "vv"):
            n0, n1 = off[(s, name[0])], off[(s, name[1])]
            dense = spins[s].f[n0:n0 + sp[(s, name[0])].size, n1:n1 + sp[(s, name[1])].size]
            setattr(ns, name, BlockTensor.from_dense(dense, [sp[(s, name[0])], sp[(s, name[1])]], (1, -1)))
        setattr(H, s, ns)
    for pair in ("aa", "ab", "bb"):
        ns = SimpleNamespace()
        spin = pair * 2
        for name in TWO_BODY_SLICES:
            spaces = [sp[(spin[k], name[k])] for k in range(4)]
            t = BlockTensor.zeros(spaces, (1, 1, -1, -1))
            for keys in list(t.blocks):
                r = [_ranges_of(off[(spin[k], name[k])] + spaces[k].groups[keys[k]]) for k in range(4)]
                t.blocks[keys] = ints.block(spin[0], spin[1], r, antisymmetrize=pair != "ab")
            setattr(ns, name, t)
        setattr(H, pair, ns)
    return H


def triples_correction(T: Any, spins: dict[str, _Spin], ints: _Integrals, correlation: float) -> float:
    """CCpy's CCSD(T) correction (``calc_ccsdpt``) from dense n_v^3 n_o integral blocks."""
    from ccpy.moments.crcc23 import calc_ccsdpt
    full = {s: {"o": (0, spins[s].no), "v": (spins[s].no, len(spins[s].lab))} for s in "ab"}
    H = SimpleNamespace()
    for s in "ab":
        no, f = spins[s].no, spins[s].f
        setattr(H, s, SimpleNamespace(oo=np.asfortranarray(f[:no, :no]), vv=np.asfortranarray(f[no:, no:]),
                                      ov=np.asfortranarray(f[:no, no:])))
    for pair, names in TRIPLES_SLICES.items():
        spin = pair * 2
        setattr(H, pair, SimpleNamespace(**{
            nm: np.asfortranarray(ints.block(spin[0], spin[1], [full[spin[k]][nm[k]] for k in range(4)],
                                             antisymmetrize=pair != "ab")) for nm in names}))
    Td = SimpleNamespace(**{k: np.asfortranarray(getattr(T, k).to_dense()) for k in ("a", "b", "aa", "ab", "bb")})
    system = SimpleNamespace(noccupied_alpha=spins["a"].no, nunoccupied_alpha=H.a.vv.shape[0],
                             noccupied_beta=spins["b"].no, nunoccupied_beta=H.b.vv.shape[0], reference_energy=0.0)
    with contextlib.redirect_stdout(io.StringIO()):
        _, delta = calc_ccsdpt(Td, correlation, H, system, False)
    return float(delta["A"])


def symcc_ccsd_t(mf: Any, nfrozen: int, *, conv: float = 1.0e-8, max_cycle: int = 100, diis_size: int = 12,
                 with_t: bool = True, cholesky_tol: float = CHOLESKY_TOL) -> SymccResult:
    """CCSD(T) of the converged reference ``mf`` (RHF, UHF or semicanonical UHF from ROHF) with
    the lowest ``nfrozen`` orbitals of each spin frozen; amplitudes returned in PySCF layout
    (the correlated orbitals are reordered by irrep inside each space, which leaves every
    diagnostic that is a norm or a maximum unchanged)."""
    from symcc.cc import solve
    from .axial.cholesky import ao_cholesky
    from .point_timing import phase
    with phase("cc_integrals"):
        chol = ao_cholesky(mf.mol, tol=cholesky_tol)
        nvec = int(chol.shape[0])
        spins = correlated_spins(mf, nfrozen, chol)
        del chol
        ints = _Integrals(spins)
        H = blocked_hamiltonian(spins, ints)
    with phase("ccsd"):
        r = solve(H, "ccsd", conv=conv, max_iter=max_cycle, diis_size=diis_size)
    del H
    T = r["amplitudes"]
    triples = None
    if with_t and r["converged"]:
        with phase("triples"):
            triples = triples_correction(T, spins, ints, float(r["correlation"]))
    ints.drop_cache()
    t1 = tuple(np.asarray(getattr(T, k).to_dense()).T for k in ("a", "b"))
    t2 = tuple(np.asarray(getattr(T, k).to_dense()).transpose(2, 3, 0, 1) for k in ("aa", "ab", "bb"))
    return SymccResult(float(r["correlation"]), triples, bool(r["converged"]), int(r["iterations"]), t1, t2, nvec)


def symcc_point_memory_mb(nao: int, ncorr_occ: int, group_order: int, nvec_per_ao: float = 11.0) -> float:
    """Peak estimate of a symcc CCSD(T) point (both spins, nmo = nao): the SCF's 8-fold AO
    integrals and the Cholesky vectors with their contiguous range copies stay; on top either
    the blocked two-body integrals of the CCSD (three spin cases, 1/group_order of dense,
    same-spin blocks dense) or, after they are freed, (T)'s eight dense n_v^3 n_o blocks.
    VO aug-cc-pVQZ (nao 220, 13 correlated alpha, C2v): 22.1 GB measured at Cholesky 1e-8."""
    nv = max(0, nao - ncorr_occ)
    two_body = 3 * (nao ** 4) / group_order * 8 / 1e6
    triples = 8 * nv ** 3 * ncorr_occ * 8 / 1e6
    vectors = 2 * 2 * nvec_per_ao * nao * nao * nao * 8 / 1e6
    nao_pair = nao * (nao + 1) // 2
    scf = nao_pair * (nao_pair + 1) / 2 * 8 / 1e6
    return scf + vectors + max(two_body, triples)
