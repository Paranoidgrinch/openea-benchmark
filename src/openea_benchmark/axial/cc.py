"""Coupled cluster (CCpy) on an axial determinant, in real arithmetic.

``semicanonical=True`` (the CBS/Stage-3 definition of ROHF-CCSD(T), see
``post_ccsd_t_stage``): the ROHF determinant in UHF form with the alpha and beta
occupied and virtual spaces canonicalized separately (within each m block, so the
orbitals stay axial) and the lowest ``nfrozen`` orbitals of each spin frozen; CCpy's
spin-integrated (T) is then the standard semicanonical one.  ``semicanonical=False``:
CCpy on the ROHF orbitals (ROHF core frozen).  CCSD, CCSDT and CCSDTQ do not depend on
the choice beyond the frozen-core definition.
"""
from __future__ import annotations

import contextlib
import io

import numpy as np

from .basis import AxialIntegrals
from .scf import AxialSCFResult, AxialUHFResult


def _mo_eri(eri, ca, cb=None):
    """(pq|rs) over real axial MO coefficients (alpha pair, beta pair)."""
    cb = ca if cb is None else cb
    return np.einsum("ijkl,ip,jq,kr,ls->pqrs", eri, ca, ca, cb, cb, optimize=True)


def semicanonical_orbitals(scf: AxialSCFResult) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """(C_alpha, C_beta, eps_alpha, eps_beta): occupied and virtual blocks of each spin's Fock
    diagonalized separately within every m block."""
    out = []
    for fock, occupied in ((scf.fock_alpha, scf.mo_occ > 0), (scf.fock_beta, scf.mo_occ > 1)):
        c = scf.mo_coeff.copy()
        eps = np.zeros(c.shape[1])
        for space in (occupied, ~occupied):
            for k in np.unique(scf.mo_m[space]):
                cols = np.flatnonzero(space & (scf.mo_m == k))
                f = c[:, cols].T @ fock @ c[:, cols]
                e, v = np.linalg.eigh(f)
                c[:, cols], eps[cols] = c[:, cols] @ v, e
        # energy order within occupied and virtual (CCpy takes the first orbitals as occupied)
        order = np.concatenate([np.flatnonzero(occupied)[np.argsort(eps[occupied])],
                                np.flatnonzero(~occupied)[np.argsort(eps[~occupied])]])
        out.append((c[:, order], eps[order]))
    (ca, ea), (cb, eb) = out
    return ca, cb, ea, eb


def ccpy_hamiltonian(ints: AxialIntegrals, scf, nelectron: int, nfrozen: int):
    """(CCpy UHFSystem, sorted normal-ordered Integral over the correlated orbitals, m labels):
    UHF orbitals canonical per spin, or the ROHF determinant in semicanonical UHF form.  The
    labels are (m of correlated alpha orbitals, of beta orbitals, n_occ alpha, n_occ beta), for
    symmetry-restricted triples (cc_pspace) or symmetry-blocked tensors (symcc)."""
    from ccpy.models.integrals import Integral, build_f
    from ccpy.models.system import UHFSystem
    uhf = isinstance(scf, AxialUHFResult)
    if uhf:
        n = scf.mo_coeff[0].shape[1]
        na, nb = scf.nocc
        ca, cb, ea, eb = (*scf.mo_coeff, *scf.mo_energy)
    else:
        n = scf.mo_coeff.shape[1]
        na, nb = int(np.sum(scf.mo_occ > 0)), int(np.sum(scf.mo_occ > 1))
        ca, cb, ea, eb = semicanonical_orbitals(scf)
    system = UHFSystem(nelectron, n, na - nb + 1, nfrozen, point_group="C1",
                       orbital_symmetries={"a": ["A"] * n, "b": ["A"] * n},
                       mo_energies={"a": ea, "b": eb},
                       mo_occupation={"a": (np.arange(n) < na).astype(float),
                                      "b": (np.arange(n) < nb).astype(float)},
                       nuclear_repulsion=ints.energy_nuc, reference_energy=scf.e_tot)
    m_labels = (_m_of(ints, ca)[nfrozen:], _m_of(ints, cb)[nfrozen:], na - nfrozen, nb - nfrozen)
    if hasattr(ints.eri, "mo"):
        return system, _cholesky_hamiltonian(ints, system, ca, cb, na, nb, nfrozen), m_labels
    h = {"a": ca.T @ ints.hcore @ ca, "b": cb.T @ ints.hcore @ cb}
    aa = _mo_eri(ints.eri, ca).transpose(0, 2, 1, 3)
    bb = _mo_eri(ints.eri, cb).transpose(0, 2, 1, 3)
    ab = _mo_eri(ints.eri, ca, cb).transpose(0, 2, 1, 3)   # <p q~|r s~> = (pr|qs~)
    v = {"aa": aa - aa.transpose(0, 1, 3, 2), "ab": ab, "bb": bb - bb.transpose(0, 1, 3, 2)}
    fock = build_f(h, v, system)
    corr = slice(nfrozen, n)
    hamiltonian = Integral(system, 2, {"a": fock["a"][corr, corr], "b": fock["b"][corr, corr],
                                       **{k: x[corr, corr, corr, corr] for k, x in v.items()}}, sorted=True)
    return system, hamiltonian, m_labels


def axial_cc(ints: AxialIntegrals, scf: AxialSCFResult, nelectron: int, nfrozen: int,
             methods=("ccsd(t)",), *, semicanonical: bool = True, convergence: float = 1e-9,
             max_iterations: int = 200, diagnostics: dict | None = None, ccsdt: str = "symmetric",
             diis_size: int = 6) -> dict:
    """Correlation energies {method: E_corr}; methods: ccsd, ccsd(t), ccsdt, ccsdtq.
    Raises CCNotConverged; ``diagnostics`` (a dict) receives max |t1|, |t2| per method.
    ``ccsdt="symmetric"``: CCSDT as CC(P) over every triple that conserves M_L
    (cc_pspace, m summed), the same equations as CCpy's dense ccsdt ("dense")."""
    from ccpy.models.system import System

    if (set(methods) <= {"ccsd", "ccsd(t)"} and hasattr(ints.eri, "mo")
            and (isinstance(scf, AxialUHFResult) or semicanonical) and symcc_engine()):
        # m-blocked CCSD(T): equal to CCpy dense (TbO aDZ 6e-12 Eh, same time), integrals 1/8-1/11
        out = symcc_ccsd_t(ints, scf, nelectron, nfrozen, with_t="ccsd(t)" in methods, convergence=convergence,
                           max_iterations=max_iterations, diis_size=diis_size, diagnostics=diagnostics)
        return out

    uhf = isinstance(scf, AxialUHFResult)
    if uhf:
        n = scf.mo_coeff[0].shape[1]
        na, nb = scf.nocc
    else:
        n = scf.mo_coeff.shape[1]
        na, nb = int(np.sum(scf.mo_occ > 0)), int(np.sum(scf.mo_occ > 1))
    mult = na - nb + 1
    if uhf or semicanonical:
        system, hamiltonian, m_all = ccpy_hamiltonian(ints, scf, nelectron, nfrozen)
        return _run(system, hamiltonian, methods, convergence, max_iterations, diagnostics,
                    m_all if ccsdt == "symmetric" else None, diis_size)
    else:
        if hasattr(ints.eri, "mo"):
            raise NotImplementedError("Cholesky integrals: semicanonical or UHF orbitals only")
        from ccpy.energy.hf_energy import calc_hf_frozen_core_energy
        from ccpy.models.integrals import getHamiltonian
        c = scf.mo_coeff
        e1 = np.asfortranarray(c.T @ ints.hcore @ c)
        e2 = np.asfortranarray(_mo_eri(ints.eri, c).transpose(0, 2, 1, 3))
        system = System(nelectron, n, mult, nfrozen, point_group="C1", orbital_symmetries=["A"] * n,
                        nuclear_repulsion=ints.energy_nuc, mo_energies=scf.mo_energy, mo_occupation=scf.mo_occ)
        system.reference_energy = scf.e_tot
        system.frozen_energy = calc_hf_frozen_core_energy(e1, e2, system)
        hamiltonian = getHamiltonian(e1, e2, system, True, True)
    return _run(system, hamiltonian, methods, convergence, max_iterations, diagnostics, None, diis_size)


ENGINE_ENV = "OPENEA_AXIAL_CC_ENGINE"     # "symcc" (default when importable) or "ccpy"


def symcc_engine() -> bool:
    import os
    if os.environ.get(ENGINE_ENV, "symcc").lower() == "ccpy":
        return False
    try:
        import symcc.cc  # noqa: F401
        return True
    except ImportError:
        return False


def _m_of(ints: AxialIntegrals, c: np.ndarray) -> np.ndarray:
    """m of each axial orbital (its coefficients lie in one m block)."""
    return ints.m[np.argmax(np.abs(c), axis=0)]


def _cholesky_hamiltonian(ints: AxialIntegrals, system, ca, cb, na, nb, nfrozen):
    """CCpy Hamiltonian from AxialCholesky vectors, block by block (no full MO array).

    One-body part: the UHF Fock of the reference determinant (frozen orbitals included),
    which is what CCpy's build_f gives on full integrals."""
    from ccpy.models.integrals import Integral
    from .cholesky import mo_block
    from .scf import coulomb_exchange
    da, db = ca[:, :na] @ ca[:, :na].T, cb[:, :nb] @ cb[:, :nb].T
    ja, ka = coulomb_exchange(ints.eri, da)
    jb, kb = coulomb_exchange(ints.eri, db)
    corr = slice(nfrozen, None)
    ca, cb = ca[:, corr], cb[:, corr]
    fa = ca.T @ (ints.hcore + ja + jb - ka) @ ca
    fb = cb.T @ (ints.hcore + ja + jb - kb) @ cb
    va, vb = ints.eri.mo(ca), ints.eri.mo(cb)
    space = {"a": {"o": slice(0, na - nfrozen), "v": slice(na - nfrozen, None)},
             "b": {"o": slice(0, nb - nfrozen), "v": slice(nb - nfrozen, None)}}
    ham = Integral.from_empty(system, 2, use_none=True)
    for spin, f in (("a", fa), ("b", fb)):
        for name in getattr(ham, spin).slices:
            setattr(getattr(ham, spin), name, np.asfortranarray(f[space[spin][name[0]], space[spin][name[1]]]))
    for pair, v1, v2 in (("aa", va, va), ("ab", va, vb), ("bb", vb, vb)):
        spins = pair * 2   # p, q, r, s
        for name in getattr(ham, pair).slices:
            x = [space[spins[k]][name[k]] for k in range(4)]
            setattr(getattr(ham, pair), name, mo_block(v1, v2, *x, antisymmetrize=pair != "ab"))
    return ham


class CCNotConverged(RuntimeError):
    """CCpy's iterations ended without convergence (its driver drops the flag; the
    solver's message is checked).  TbO- 4f9 b(1,0) aDZ gave E_corr = -12.6 Eh that way."""


CONVERGED_MESSAGE = "successfully converged"
# Second attempt of a method that did not converge: denominators shifted (t += R / (D - shift),
# the solution is unchanged) and twice the iterations.  TbO 4f9 b(3,2) frozen-f aDZ, DIIS 12:
# unshifted the residual stalls at 1.2e-6 after 300 iterations (energy stable to 1e-9 Eh),
# shift 0.3 Eh converges to 1e-8 in 291 iterations, E_corr equal to 5e-8 Eh.
RETRY_ENERGY_SHIFT = 0.3
RETRY_ITERATION_FACTOR = 2
# Accepted without the amplitude threshold when the energy is stable: over the last
# ENERGY_STABLE_WINDOW iterations E_corr stays within ENERGY_STABLE_TOLERANCE of its last value
# and the residual is below ENERGY_STABLE_MAX_RESIDUAL.  TbO 4f9 b(3,2): unshifted the residual
# stalls at 1.2e-6 with E_corr stable to 1e-9; the converged (shifted) E_corr differs by 5e-8 Eh.
# A converged CC solution whose largest single amplitude exceeds MAX_T1_ACCEPTED is not taken: it
# is not the solution connected to the reference (another root of the nonlinear CC equations, or
# a broken-down reference).  UO frozen-f aDZ at 1.90 A (2026-12-05): the shifted retry converged
# 5f4 determinants with max |t1| 0.68-1.76, one of them 5.6 eV below every other neutral
# configuration at CCSD(T) while its SCF lies 5.9 eV above; Route A NiO 3Sigma- def2-TZVPPD: a
# shifted symcc retry landed on a root 0.12 Eh (CCSD) / 0.68 Eh ((T)) away from PySCF's.  Genuine
# screen points reach 0.24 (TbFe, open 3d partner).
MAX_T1_ACCEPTED = 0.5


def check_singles(method: str, max_t1: float) -> None:
    if not max_t1 <= MAX_T1_ACCEPTED:
        raise CCNotConverged(f"{method}: max |t1| {max_t1:.2f} > {MAX_T1_ACCEPTED}: not the solution connected "
                             "to the reference (spurious root or reference breakdown)")


ENERGY_STABLE_WINDOW = 20
ENERGY_STABLE_TOLERANCE = 1.0e-8
ENERGY_STABLE_MAX_RESIDUAL = 1.0e-5
_ITERATION_LINE = __import__("re").compile(r"^\s*(\d+)\s+([0-9.Ee+-]+)\s+([-0-9.Ee+]+)\s+([-0-9.Ee+]+)\s")


def energy_stable(log: str) -> bool:
    """CCpy iteration table (iteration, residual, delta E, E_corr): energy stable, residual small."""
    rows = []
    for line in log.splitlines():
        m = _ITERATION_LINE.match(line)
        if m:
            try:
                rows.append((float(m.group(2)), float(m.group(4))))
            except ValueError:
                continue
    if len(rows) < ENERGY_STABLE_WINDOW:
        return False
    tail = rows[-ENERGY_STABLE_WINDOW:]
    last = tail[-1][1]
    return (max(abs(e - last) for _, e in tail) <= ENERGY_STABLE_TOLERANCE
            and tail[-1][0] <= ENERGY_STABLE_MAX_RESIDUAL)


def _run(system, hamiltonian, methods, convergence, max_iterations, diagnostics=None, m_labels=None,
         diis_size: int = 6) -> dict:
    from ccpy.drivers.driver import Driver
    out = {}

    def attempt(method, shift, iterations):
        driver = Driver(system, hamiltonian)
        driver.options["energy_convergence"] = driver.options["amp_convergence"] = convergence
        driver.options["maximum_iterations"] = iterations
        driver.options["diis_size"] = max(diis_size, 12) if shift else diis_size
        driver.options["energy_shift"] = shift
        log = io.StringIO()
        with contextlib.redirect_stdout(log):
            if method == "ccsdt" and m_labels is not None:
                from ..cc_pspace import run_symmetric_ccsdt
                la, lb, noa, nob = m_labels
                run_symmetric_ccsdt(driver, la, lb, noa, nob, "sum")
            else:
                driver.run_cc(method="ccsd" if method == "ccsd(t)" else method)
        text = log.getvalue()
        if CONVERGED_MESSAGE in text:
            return driver, "CONVERGED"
        return driver, ("ENERGY_STABLE" if energy_stable(text) else None)

    for method in methods:
        driver, how = attempt(method, 0.0, max_iterations)
        retried = False
        if how is None:
            last = float(driver.correlation_energy)
            driver, how = attempt(method, RETRY_ENERGY_SHIFT, RETRY_ITERATION_FACTOR * max_iterations)
            retried = True
        if how is None:
            raise CCNotConverged(f"{method}: no convergence in {max_iterations} iterations nor in "
                                 f"{RETRY_ITERATION_FACTOR * max_iterations} with shift {RETRY_ENERGY_SHIFT} "
                                 f"(last E_corr {last:.6f} / {float(driver.correlation_energy):.6f})")
        if diagnostics is not None:
            if retried:
                diagnostics.setdefault("retried_with_shift", []).append(method)
            if how == "ENERGY_STABLE":
                diagnostics.setdefault("energy_stable_acceptance", []).append(method)
        check_singles(method, float(max(np.abs(driver.T.a).max(), np.abs(driver.T.b).max())))
        if diagnostics is not None:
            t = driver.T
            diagnostics[method] = {"max_t1": float(max(np.abs(t.a).max(), np.abs(t.b).max())),
                                   "max_t2": float(max(np.abs(t.aa).max(), np.abs(t.ab).max(), np.abs(t.bb).max()))}
            if method == "ccsdt" and m_labels is not None:
                diagnostics[method]["triples"] = "CCP_M_CONSERVING"
        if method == "ccsd(t)":
            out["ccsd"] = float(driver.correlation_energy)
            with contextlib.redirect_stdout(io.StringIO()):
                driver.run_ccp3(method="ccsd(t)")
            out["ccsd(t)"] = out["ccsd"] + float(driver.deltap3[0]["A"])
        else:
            out[method] = float(driver.correlation_energy)
    return out


# ---------------------------------------------------------------- m-blocked CCSD(T) (symcc)
# CCpy keeps three dense n^4 integral arrays (TbO aQZ: 170 GB).  On axial orbitals every
# integral <pq|rs> vanishes unless m_p + m_q = m_r + m_s; symcc stores only the allowed
# blocks (vvvv: 1/8 - 1/11 of the dense array) and runs CCpy's CCSD equations on them.  The
# blocks are built straight from the Cholesky vectors, never as a dense array.  (T) needs
# no vvvv: it runs CCpy's Fortran loops on dense blocks of at most n_v^3 n_o.
TWO_BODY_SLICES = tuple(a + b + c + d for a in "ov" for b in "ov" for c in "ov" for d in "ov")


def _correlated_orbitals(ints: AxialIntegrals, scf, nelectron: int, nfrozen: int):
    """(C_a, C_b, Fock_a, Fock_b, n_occ a, n_occ b) over the correlated orbitals, occupied first
    (UHF canonical, ROHF semicanonical), as ``ccpy_hamiltonian``."""
    from .scf import coulomb_exchange
    if isinstance(scf, AxialUHFResult):
        na, nb = scf.nocc
        ca, cb = scf.mo_coeff
    else:
        na, nb = int(np.sum(scf.mo_occ > 0)), int(np.sum(scf.mo_occ > 1))
        ca, cb, _, _ = semicanonical_orbitals(scf)
    da, db = ca[:, :na] @ ca[:, :na].T, cb[:, :nb] @ cb[:, :nb].T
    ja, ka = coulomb_exchange(ints.eri, da)
    jb, kb = coulomb_exchange(ints.eri, db)
    ca, cb = ca[:, nfrozen:], cb[:, nfrozen:]
    fa = ca.T @ (ints.hcore + ja + jb - ka) @ ca
    fb = cb.T @ (ints.hcore + ja + jb - kb) @ cb
    return ca, cb, fa, fb, na - nfrozen, nb - nfrozen


def _two_body_block(vec1, vec2, i1, i2, i3, i4, antisymmetrize: bool) -> np.ndarray:
    """<pq|rs> = (pr|qs) [- (ps|qr)] for absolute orbital index arrays i1..i4 (p, q, r, s)."""
    (r1, j1), (r2, j2) = vec1, vec2
    nv = r1.shape[0]
    a_r, a_i = r1[:, i1][:, :, i3].reshape(nv, -1), j1[:, i1][:, :, i3].reshape(nv, -1)
    b_r, b_i = r2[:, i2][:, :, i4].reshape(nv, -1), j2[:, i2][:, :, i4].reshape(nv, -1)
    out = (a_r.T @ b_r - a_i.T @ b_i).reshape(len(i1), len(i3), len(i2), len(i4)).transpose(0, 2, 1, 3)
    if antisymmetrize:
        c_r, c_i = r1[:, i1][:, :, i4].reshape(nv, -1), j1[:, i1][:, :, i4].reshape(nv, -1)
        d_r, d_i = r2[:, i2][:, :, i3].reshape(nv, -1), j2[:, i2][:, :, i3].reshape(nv, -1)
        out = out - (c_r.T @ d_r - c_i.T @ d_i).reshape(len(i1), len(i4), len(i2), len(i3)).transpose(0, 2, 3, 1)
    return np.ascontiguousarray(out)


def symcc_hamiltonian(ints: AxialIntegrals, scf, nelectron: int, nfrozen: int):
    """(symcc blocked Hamiltonian, MO Cholesky vectors per spin, orbital data) for CCSD on
    m blocks (combine="sum"); requires Cholesky integrals."""
    from types import SimpleNamespace
    from symcc.blocktensor import BlockTensor, Space
    if not hasattr(ints.eri, "mo"):
        raise NotImplementedError("m-blocked CC needs Cholesky integrals")
    ca, cb, fa, fb, noa, nob = _correlated_orbitals(ints, scf, nelectron, nfrozen)
    la, lb = _m_of(ints, ca), _m_of(ints, cb)
    sp = {("a", "o"): Space(tuple(int(x) for x in la[:noa]), "sum"),
          ("a", "v"): Space(tuple(int(x) for x in la[noa:]), "sum"),
          ("b", "o"): Space(tuple(int(x) for x in lb[:nob]), "sum"),
          ("b", "v"): Space(tuple(int(x) for x in lb[nob:]), "sum")}
    offset = {("a", "o"): 0, ("a", "v"): noa, ("b", "o"): 0, ("b", "v"): nob}
    vec = {"a": ints.eri.mo(ca), "b": ints.eri.mo(cb)}
    H = SimpleNamespace(spaces=sp)
    for spin, f in (("a", fa), ("b", fb)):
        ns = SimpleNamespace()
        for name in ("oo", "ov", "vo", "vv"):
            n0 = offset[(spin, name[0])]
            n1 = offset[(spin, name[1])]
            block = f[n0:n0 + sp[(spin, name[0])].size, n1:n1 + sp[(spin, name[1])].size]
            setattr(ns, name, BlockTensor.from_dense(block, [sp[(spin, name[0])], sp[(spin, name[1])]], (1, -1)))
        setattr(H, spin, ns)
    for pair in ("aa", "ab", "bb"):
        ns = SimpleNamespace()
        spins = pair * 2
        for name in TWO_BODY_SLICES:
            spaces = [sp[(spins[k], name[k])] for k in range(4)]
            t = BlockTensor.zeros(spaces, (1, 1, -1, -1))
            for keys in list(t.blocks):
                idx = [offset[(spins[k], name[k])] + spaces[k].groups[keys[k]] for k in range(4)]
                t.blocks[keys] = _two_body_block(vec[spins[0]], vec[spins[1]], *idx, antisymmetrize=pair != "ab")
            setattr(ns, name, t)
        setattr(H, pair, ns)
    return H, vec, {"noa": noa, "nob": nob, "fa": fa, "fb": fb}


def _dense_two_body(vec, pair: str, name: str, noa: int, nob: int) -> np.ndarray:
    spins = pair * 2
    off = {"a": noa, "b": nob}
    n = {"a": vec["a"][0].shape[1], "b": vec["b"][0].shape[1]}
    idx = [np.arange(0, off[spins[k]]) if name[k] == "o" else np.arange(off[spins[k]], n[spins[k]])
           for k in range(4)]
    return np.asfortranarray(_two_body_block(vec[spins[0]], vec[spins[1]], *idx, antisymmetrize=pair != "ab"))


def ccsd_t_correction(T, vec, data, correlation: float) -> float:
    """CCpy's CCSD(T) correction (Fortran loops, same formulas as run_ccp3("ccsd(t)")) from
    blocked CCSD amplitudes; dense integral blocks of at most n_v^3 n_o."""
    from types import SimpleNamespace
    from ccpy.moments.crcc23 import calc_ccsdpt
    noa, nob = data["noa"], data["nob"]
    need = {"aa": ("vooo", "vvov", "oovv", "vovv", "ooov"),
            "ab": ("ovoo", "vooo", "vvvo", "vvov", "vovv", "ovvv", "ooov", "oovo", "oovv"),
            "bb": ("vooo", "vvov", "oovv", "vovv", "ooov")}
    H = SimpleNamespace()
    for spin, f, no in (("a", data["fa"], noa), ("b", data["fb"], nob)):
        setattr(H, spin, SimpleNamespace(oo=np.asfortranarray(f[:no, :no]), vv=np.asfortranarray(f[no:, no:]),
                                         ov=np.asfortranarray(f[:no, no:])))
    for pair, names in need.items():
        setattr(H, pair, SimpleNamespace(**{nm: _dense_two_body(vec, pair, nm, noa, nob) for nm in names}))
    Td = SimpleNamespace(**{k: np.asfortranarray(getattr(T, k).to_dense()) for k in ("a", "b", "aa", "ab", "bb")})
    system = SimpleNamespace(noccupied_alpha=noa, nunoccupied_alpha=H.a.vv.shape[0],
                             noccupied_beta=nob, nunoccupied_beta=H.b.vv.shape[0], reference_energy=0.0)
    with contextlib.redirect_stdout(io.StringIO()):
        _, delta = calc_ccsdpt(Td, correlation, H, system, False)
    return float(delta["A"])


def symcc_ccsd_t(ints: AxialIntegrals, scf, nelectron: int, nfrozen: int, *, with_t: bool = True,
                 convergence: float = 1e-9, max_iterations: int = 200, diis_size: int = 6,
                 diagnostics: dict | None = None) -> dict:
    """CCSD(T) correlation energies on m blocks; the same acceptance rules as ``_run``
    (shifted retry, energy-stable stalled residual)."""
    from symcc.cc import solve
    H, vec, data = symcc_hamiltonian(ints, scf, nelectron, nfrozen)

    def stable(history):
        if len(history) < ENERGY_STABLE_WINDOW:
            return False
        tail = history[-ENERGY_STABLE_WINDOW:]
        return (max(abs(e - tail[-1][1]) for _, e in tail) <= ENERGY_STABLE_TOLERANCE
                and tail[-1][0] <= ENERGY_STABLE_MAX_RESIDUAL)
    r = solve(H, "ccsd", conv=convergence, max_iter=max_iterations, diis_size=diis_size)
    how = "CONVERGED" if r["converged"] else ("ENERGY_STABLE" if stable(r["history"]) else None)
    if how is None:
        last = r["correlation"]
        r = solve(H, "ccsd", conv=convergence, max_iter=RETRY_ITERATION_FACTOR * max_iterations,
                  diis_size=max(diis_size, 12), shift=RETRY_ENERGY_SHIFT)
        how = "CONVERGED" if r["converged"] else ("ENERGY_STABLE" if stable(r["history"]) else None)
        if diagnostics is not None:
            diagnostics.setdefault("retried_with_shift", []).append("ccsd")
        if how is None:
            raise CCNotConverged(f"ccsd (symcc): no convergence (last E_corr {last:.6f} / {r['correlation']:.6f})")
    T = r["amplitudes"]
    max_t1 = float(max(np.abs(T.a.to_dense()).max(), np.abs(T.b.to_dense()).max()))
    check_singles("ccsd", max_t1)
    if diagnostics is not None:
        diagnostics["ccsd"] = {"max_t1": max_t1, "engine": "SYMCC_M_BLOCKS", "acceptance": how}
    out = {"ccsd": float(r["correlation"])}
    if with_t:
        out["ccsd(t)"] = out["ccsd"] + ccsd_t_correction(r["amplitudes"], vec, data, out["ccsd"])
    return out
