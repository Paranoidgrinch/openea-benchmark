"""Symmetry-blocked CCSD(T) for Route A points: symcc on the Abelian irrep blocks of the PySCF
reference, two-electron integrals from a pivoted AO Cholesky decomposition.

Same reference as the PySCF path of ``adaptive.stage3_execution``: the converged RHF, UHF or
semicanonical UHF-from-ROHF object, its frozen-core count, its full MO Fock matrix (f_ov of the
semicanonical ROHF reference included; X2C and ECPs live in the one-electron part only).  CCSD
is symcc's port of CCpy's spin-integrated equations on BlockTensors: every amplitude and
integral is stored only for the irrep combinations the point group (C2v, D2h and subgroups,
XOR of PySCF's irrep ids) allows.  The (vv|vv) integrals, used only by the particle-particle
ladder, are pair-packed per pair irrep (``symcc.packed.PackedVVVV``: same spin only a < b,
e < f), so the ladder is one GEMM per pair irrep.  (T) is CCpy's CCSD(T) correction from dense
n_v^3 n_o integral blocks.

Measured 2026-12-05 (VO 4Sigma-, UHF, frozen [Ar] + O 1s, 8 threads on a loaded node), against
Route A's production PySCF path (blockwise UCCSD integrals, ``uccsd_eris``), same SCF:
aug-cc-pVTZ 99 s / 2.65 GB against 219 s / 2.59 GB; aug-cc-pVQZ 617 s / 9.7 GB against
1011 s / 17.1 GB (CCSD 203 s against 640 s, (T) 200 s against 202 s, Cholesky 120 s plus
integrals 60 s against 128 s; peak in the (T) phase, CCSD phase 8.1 GB); CCSD within 9e-9 Eh,
(T) within 4e-9 Eh.  The Cholesky tolerance sets
the integral error: CHOLESKY_TOL = 1e-8 keeps CCSD within ~1e-9 Eh of the exact integrals
(O2 cc-pVTZ; 1e-6 gave 2.3e-7), so the engines agree to their convergence thresholds.
Opt-in (OPENEA_CC_ENGINE=SYMCC) until validated on real Route A points.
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
    retried_with_shift: bool = False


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


def reference_orbitals(mf: Any) -> tuple:
    """(coefficients, occupations, AO Fock matrices) per spin of an RHF / UHF reference."""
    if isinstance(mf.mo_coeff, np.ndarray) and mf.mo_coeff.ndim == 2:      # RHF
        fock_ao = np.asarray(mf.get_fock())
        return (mf.mo_coeff, mf.mo_coeff), (mf.mo_occ / 2, mf.mo_occ / 2), (fock_ao, fock_ao)
    return tuple(mf.mo_coeff), tuple(mf.mo_occ), tuple(np.asarray(f) for f in mf.get_fock())


def correlated_spins(mf: Any, nfrozen: int, cholesky: np.ndarray, reference: tuple | None = None) -> dict[str, _Spin]:
    """Per spin: correlated orbitals (occupied then virtual, each sorted by irrep so every label
    group is contiguous), their MO Cholesky vectors, Fock matrix and labels."""
    from pyscf import lib
    coeffs, occs, focks = reference if reference is not None else reference_orbitals(mf)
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
    from symcc.packed import PackedVVVV

    def vvvv_block(spin, anti):
        def fn(ka, kb, ke, kf):
            keys = (ka, kb, ke, kf)
            r = [_ranges_of(off[(spin[k], "v")] + sp[(spin[k], "v")].groups[keys[k]]) for k in range(4)]
            return ints.block(spin[0], spin[1], r, antisymmetrize=anti)
        return fn
    for pair in ("aa", "ab", "bb"):
        ns = SimpleNamespace()
        spin = pair * 2
        # (vv|vv) as pair matrices per pair label (same spin: a<b, e<f only), used only by the ladder
        ns.vvvv = PackedVVVV(sp[(spin[0], "v")], sp[(spin[1], "v")], pair != "ab", vvvv_block(spin, pair != "ab"))
        for name in TWO_BODY_SLICES:
            if name == "vvvv":
                continue
            spaces = [sp[(spin[k], name[k])] for k in range(4)]
            t = BlockTensor.zeros(spaces, (1, 1, -1, -1))
            for keys in list(t.blocks):
                r = [_ranges_of(off[(spin[k], name[k])] + spaces[k].groups[keys[k]]) for k in range(4)]
                t.blocks[keys] = ints.block(spin[0], spin[1], r, antisymmetrize=pair != "ab")
            setattr(ns, name, t)
        setattr(H, pair, ns)
    return H


def triples_correction(T: Any, spins: dict[str, _Spin], ints: _Integrals, correlation: float) -> float:
    """CCpy's CCSD(T) correction (``calc_ccsdpt``) from dense n_v^3 n_o integral blocks; the
    Cholesky vectors are released once the blocks are built (last use)."""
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
    # the dense blocks are built: the Cholesky vectors and their slices are not needed any more
    ints.drop_cache()
    for d in spins.values():
        d.vec = None
    Td = SimpleNamespace(**{k: np.asfortranarray(getattr(T, k).to_dense()) for k in ("a", "b", "aa", "ab", "bb")})
    system = SimpleNamespace(noccupied_alpha=spins["a"].no, nunoccupied_alpha=H.a.vv.shape[0],
                             noccupied_beta=spins["b"].no, nunoccupied_beta=H.b.vv.shape[0], reference_energy=0.0)
    with contextlib.redirect_stdout(io.StringIO()):
        _, delta = calc_ccsdpt(Td, correlation, H, system, False)
    return float(delta["A"])


def symcc_ccsd_t(mf: Any, nfrozen: int, *, conv: float = 1.0e-8, max_cycle: int = 100, diis_size: int = 12,
                 with_t: bool = True, cholesky_tol: float = CHOLESKY_TOL, release_eri: tuple = ()) -> SymccResult:
    """CCSD(T) of the converged reference ``mf`` (RHF, UHF or semicanonical UHF from ROHF) with
    the lowest ``nfrozen`` orbitals of each spin frozen; amplitudes returned in PySCF layout
    (the correlated orbitals are reordered by irrep inside each space, which leaves every
    diagnostic that is a norm or a maximum unchanged).  ``release_eri``: SCF objects whose
    in-core AO integrals are dropped once the Fock matrices are built (the caller's mf and
    its UHF copy share them; nothing after the CC needs them)."""
    from symcc.cc import solve
    from .axial.cholesky import ao_cholesky
    from .point_timing import phase
    reference = reference_orbitals(mf)
    for obj in release_eri:            # the SCF's 8-fold AO integrals: the Fock matrices are built
        obj._eri = None
    with phase("cholesky"):
        chol = ao_cholesky(mf.mol, tol=cholesky_tol)
    nvec = int(chol.shape[0])
    with phase("cc_integrals"):
        spins = correlated_spins(mf, nfrozen, chol, reference)
        del chol
        ints = _Integrals(spins)
        H = blocked_hamiltonian(spins, ints)
        ints.drop_cache()              # the contiguous Cholesky slices: (T) rebuilds the few it needs
    with phase("ccsd"):
        # No shifted retry here: on verify_v1 NiO 3Sigma- def2-TZVPPD plain Jacobi + DIIS diverged
        # and the retry with Route B's denominator shift (0.3 Eh, DIIS 12) converged to another
        # root of the CC equations (E_CCSD 0.117 Eh lower, (T) 0.68 Eh higher, T1 +0.14 against
        # PySCF on the same SCF).  A failed symcc CCSD goes to the PySCF solver instead
        # (stage3_execution: SYMCC_FALLBACK_WARNING).
        r = _solve_guarded(solve, H, conv, max_cycle, diis_size, 0.0)
        retried = False
    del H
    T = r["amplitudes"]
    triples = None
    if T is None:
        return SymccResult(float("nan"), None, False, int(r["iterations"]), (), (), nvec, retried)
    if with_t and r["converged"]:
        with phase("triples"):
            triples = triples_correction(T, spins, ints, float(r["correlation"]))
    ints.drop_cache()
    t1 = tuple(np.asarray(getattr(T, k).to_dense()).T for k in ("a", "b"))
    t2 = tuple(np.asarray(getattr(T, k).to_dense()).transpose(2, 3, 0, 1) for k in ("aa", "ab", "bb"))
    return SymccResult(float(r["correlation"]), triples, bool(r["converged"]), int(r["iterations"]), t1, t2, nvec,
                       retried)


def _solve_guarded(solve, H, conv, max_iter, diis_size, shift) -> dict:
    """symcc's solve; a numerical breakdown of a diverging iteration (singular DIIS matrix,
    overflow) counts as not converged instead of raising."""
    import warnings
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            r = solve(H, "ccsd", conv=conv, max_iter=max_iter, diis_size=diis_size, shift=shift)
    except (np.linalg.LinAlgError, FloatingPointError, ValueError, OverflowError):
        return {"correlation": float("nan"), "converged": False, "iterations": max_iter, "amplitudes": None}
    if not np.isfinite(r["correlation"]):
        r["converged"] = False
    return r


def symcc_point_memory_mb(nao: int, ncorr_occ: int, group_order: int, nvec_per_ao: float = 11.0) -> float:
    """Peak estimate of a symcc CCSD(T) point (nmo = nao, nv = nao - ncorr_occ).  Phases: SCF
    (8-fold AO integrals, released before the Cholesky step); CCSD (pair-packed (vv|vv), upper
    segment blocks only: ~0.94 nv^4 / G for the three spin cases; the other blocked two-body
    slices; MO Cholesky vectors of both spins, twice while their contiguous slices are cached);
    (T) (eight dense n_v^3 n_o blocks, built while the vectors still exist, on top of what the
    allocator keeps from the CCSD phase, counted as half the blocks).  VO aug-cc-pVQZ (nao 220,
    7 correlated alpha, C2v): 9.7 GB measured (the Route A PySCF path: 17.1 GB)."""
    nv = max(0, nao - ncorr_occ)
    word = 8 / 1e6
    nao_pair = nao * (nao + 1) // 2
    scf = nao_pair * (nao_pair + 1) / 2 * word
    vectors = 2 * nvec_per_ao * nao * nao * nao * word
    ccsd = (0.94 * nv ** 4 + 12 * nv ** 3 * ncorr_occ) / group_order * word + 2 * vectors
    blocks = 8 * nv ** 3 * ncorr_occ * word
    return max(scf, ccsd + 0.5 * blocks, blocks + vectors)
