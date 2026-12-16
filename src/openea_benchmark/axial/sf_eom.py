"""Spin-flip EOM-CCSD on an axial high-spin UHF determinant (CCpy ``sfeomccsd``).

From the M_S = S determinant, one alpha -> beta flip reaches the M_S = S - 1 states: the
lower-spin couplings S - 1 of the same open shells (not single determinants, absent from a
screen of high-spin determinants) and the M_S = S - 1 component of the S state itself.  Both are
described at the same level, so their difference is the spin-coupling gap (Krylov, Acc. Chem.
Res. 39, 83 (2006); Manohar & Krylov, J. Chem. Phys. 129, 194105 (2008)).

The guesses are SF-CIS vectors of the similarity-transformed Hamiltonian inside one M_L sector
(Delta m = m(a~) - m(i) of the flip); CCpy's Davidson follows each guess by overlap, and H
conserves M_L, so every root keeps its sector.  The spin of a root is read from its singles
(<S^2> with the UHF alpha / beta overlaps)."""
from __future__ import annotations

import contextlib
import io
from dataclasses import asdict, dataclass

import numpy as np

HARTREE_TO_EV = 27.211386245988
SF_CONVERGED = "SF-EOMCC Calculation Summary (converged)"
REFERENCE_OVERLAP_MIN = 0.5     # (r1 . S_- Phi0)^2 / |r1|^2 |S_- Phi0|^2 of the S state's M_S = S - 1 component


@dataclass
class SFRoot:
    omega_hartree: float
    s2: float                 # <S^2> of the singles part
    multiplicity: float       # 2 S' + 1 from s2
    r1_weight: float          # |r1|^2 / |R|^2
    reference_overlap: float  # overlap with S_- |Phi0> (1: the S state itself)
    converged: bool


def _multiplicity(s2: float) -> float:
    return 2.0 * (-0.5 + np.sqrt(0.25 + max(s2, 0.0))) + 1.0


def singles_spin(r1: np.ndarray, ca: np.ndarray, cb: np.ndarray, ovlp: np.ndarray, na: int, nb: int,
                 nfrozen: int) -> tuple[float, float]:
    """(<S^2>, overlap with S_-|Phi0>) of R1 |Phi0>, r1[a~, i] (beta virtual a~ = nb + a, alpha
    occupied i = nfrozen + i), with the alpha / beta orbital overlaps O_pq = <p alpha|q beta>.

    S^2 = S_- S_+ + M (M + 1), M = (na - nb) / 2 - 1.  S_+ R1 |Phi0> holds the reference (c0),
    alpha singles i -> p (X), beta singles q~ -> a~ (Y) and their products (D); for an ROHF-like
    determinant the S state's component S_-|Phi0> gives 2S, an S - 1 coupling 0."""
    o = ca.T @ ovlp @ cb
    n = o.shape[0]
    occ_a = np.arange(nfrozen, na)
    vir_b = np.arange(nb, n)
    vir_a = np.arange(na, n)
    occ_b = np.arange(nb)
    r = np.asarray(r1, dtype=float)                  # (n_vir_b, n_occ_a correlated)
    norm2 = float(np.sum(r * r))
    if norm2 == 0.0:
        return float("nan"), 0.0
    o_ia = o[np.ix_(occ_a, vir_b)]                   # <i alpha | a~ beta>
    c0 = float(np.sum(r.T * o_ia))
    x = o[np.ix_(vir_a, vir_b)] @ r                  # X[p, i] = sum_a O_pa r_ai
    y = -(r @ o[np.ix_(occ_a, occ_b)])               # Y[a, q] = -sum_i r_ai O_iq
    d = norm2 * float(np.sum(o[np.ix_(vir_a, occ_b)] ** 2))
    m = 0.5 * (na - nb) - 1.0
    s2 = m * (m + 1.0) + (c0 ** 2 + float(np.sum(x * x)) + float(np.sum(y * y)) + d) / norm2
    ref = c0 ** 2 / (norm2 * float(np.sum(o_ia * o_ia)))
    return float(s2), float(ref)


# CCpy's driver sets ``self.order`` for sfeomccsd / sfeomcc23 but builds R from
# ``operator_params["order"]``, which the preceding CCSD left at 2: R = flip + 2 became a triples
# operator, 2.7 GB of zeros per vector for FeO- def2-TZVPPD and 378 GB in the Davidson subspace
# (2026-12-16).  The flip order is one less than the R order.
SPIN_FLIP_OPERATOR_ORDER = {"sfeomccsd": 1, "sfeomcc23": 2}


def _fix_spin_flip_order(driver) -> None:
    original = driver.set_operator_params

    def set_operator_params(method):
        original(method)
        if method.lower() in SPIN_FLIP_OPERATOR_ORDER:
            driver.operator_params["order"] = SPIN_FLIP_OPERATOR_ORDER[method.lower()]
    driver.set_operator_params = set_operator_params


def sfcis_sector_guess(hbar, noa: int, nub: int, m_occ_a: np.ndarray, m_vir_b: np.ndarray, delta_m: int,
                       nroots: int) -> tuple[np.ndarray, np.ndarray]:
    """Lowest SF-CIS eigenpairs of H-bar (singles-singles block, CCpy's sfcis layout r1[a~, i])
    inside one M_L sector; vectors scattered into the full singles space."""
    h = (np.einsum("ab,ij->aibj", hbar.b.vv, np.eye(noa), optimize=True)
         - np.einsum("ji,ab->aibj", hbar.a.oo, np.eye(nub), optimize=True)
         - np.einsum("jaib->aibj", hbar.ab.ovov, optimize=True)).reshape(nub * noa, nub * noa)
    dm = (m_vir_b[:, None] - m_occ_a[None, :]).ravel()
    idx = np.flatnonzero(dm == delta_m)
    if idx.size == 0:
        return np.zeros(0), np.zeros((nub * noa, 0))
    w, v = np.linalg.eig(h[np.ix_(idx, idx)])
    order = np.argsort(w.real)[:nroots]
    full = np.zeros((nub * noa, order.size))
    full[idx] = v[:, order].real
    full /= np.linalg.norm(full, axis=0)
    return w.real[order], full


def sf_eom_ccsd(ints, scf, nelectron: int, nfrozen: int, *, delta_m: int = 0, nroots: int = 6,
                convergence: float = 1e-6, residual: float = 1e-4, cc_convergence: float = 1e-9,
                max_iterations: int = 200,
                eom_iterations: int = 120, diagnostics: dict | None = None, method: str = "sfeomccsd",
                max_subspace: int | None = None) -> dict:
    """SF-EOM-CCSD roots (M_S = S - 1, M_L = M_L(reference) + delta_m) from an axial UHF high-spin
    determinant: {"e_ccsd": Eh, "roots": [SFRoot...] sorted by energy}.  Raises CCNotConverged.
    ``method="sfeomcc23"``: triples in the diagonalization (full R3; small systems only), for the
    size of the triples effect on the gaps."""
    from ccpy.drivers.driver import Driver
    from .cc import CONVERGED_MESSAGE, CCNotConverged, ccpy_hamiltonian, check_singles
    system, hamiltonian, (la, lb, noa, nob) = ccpy_hamiltonian(ints, scf, nelectron, nfrozen)
    na, nb = scf.nocc
    if na - nb < 2:
        raise ValueError("spin flip needs a reference with at least two unpaired electrons")
    ca, cb = scf.mo_coeff
    driver = Driver(system, hamiltonian, max_number_states=nroots + 1)
    _fix_spin_flip_order(driver)
    driver.options["energy_convergence"] = driver.options["amp_convergence"] = cc_convergence
    driver.options["maximum_iterations"] = max_iterations
    log = io.StringIO()
    with contextlib.redirect_stdout(log):
        driver.run_cc(method="ccsd")
    if CONVERGED_MESSAGE not in log.getvalue():
        raise CCNotConverged(f"ccsd for SF-EOM: no convergence in {max_iterations} iterations")
    max_t1 = float(max(np.abs(driver.T.a).max(), np.abs(driver.T.b).max()))
    check_singles("ccsd", max_t1)
    e_ccsd = float(driver.correlation_energy)
    with contextlib.redirect_stdout(log):
        driver.run_hbar(method="ccsd")
    nub = system.nunoccupied_beta
    m_occ_a = np.asarray(la[:noa])
    m_vir_b = np.asarray(lb[nob:])
    w, guess = sfcis_sector_guess(driver.hamiltonian, noa, nub, m_occ_a, m_vir_b, delta_m, nroots)
    if w.size == 0:
        return {"e_ccsd": e_ccsd, "max_t1": max_t1, "roots": []}
    k = w.size
    driver.guess_energy, driver.guess_vectors, driver.guess_order = w, guess, 1
    driver.options["energy_convergence"], driver.options["amp_convergence"] = convergence, residual
    driver.options["maximum_iterations"] = eom_iterations
    if max_subspace is not None:
        driver.options["davidson_max_subspace_size"] = max_subspace
    roots = []
    for i in range(k):
        log = io.StringIO()
        with contextlib.redirect_stdout(log):
            driver.run_sfeomcc(method=method, state_index=[i])
        rr = driver.R[i]
        r1 = np.asarray(rr.b)
        n1 = float(np.sum(r1 * r1))
        ntot = n1 + sum(float(np.sum(np.asarray(getattr(rr, c)) ** 2)) for c in rr.spin_cases if c != "b")
        s2, ref = singles_spin(r1, ca, cb, ints.ovlp, na, nb, nfrozen)
        roots.append(SFRoot(omega_hartree=float(driver.vertical_excitation_energy[i]), s2=s2,
                            multiplicity=_multiplicity(s2), r1_weight=n1 / ntot if ntot else 0.0,
                            reference_overlap=ref, converged=SF_CONVERGED in log.getvalue()))
    roots.sort(key=lambda r: r.omega_hartree)
    if diagnostics is not None:
        diagnostics["sf_eom_ccsd"] = {"max_t1": max_t1, "guess_omega": [float(x) for x in w]}
    return {"e_ccsd": e_ccsd, "max_t1": max_t1, "roots": roots}


def lower_spin_gaps(result: dict, two_s: int, dedupe_ev: float = 1e-4) -> dict:
    """Spin-coupling gaps of an SF result relative to the S state's own root (the converged root
    with the largest overlap with S_-|Phi0>).

    - lower_spin: converged roots of multiplicity 2S - 1 (closer to it than to 2S + 1);
    - mixed: converged roots whose multiplicity is within 0.5 of neither (UHF-based EOM mixes
      near-degenerate S and S - 1 states: FeO- 6Delta, a root 0.07 eV up at multiplicity 5.2,
      the 4Delta of another configuration); kept as possible S - 1 states (fail closed);
    - unconverged: roots that did not converge, with their last energy (possible S - 1 states).
    Gaps in eV, E(root) - E(S state)."""
    conv = [r for r in result["roots"] if r.converged]
    out = {"reference_root": None, "lower_spin": [], "mixed": [], "unconverged": [], "unclear_spin": [],
           "all": [asdict(r) for r in result["roots"]]}
    if not conv:
        return out
    ref = max(conv, key=lambda r: r.reference_overlap)
    if ref.reference_overlap < REFERENCE_OVERLAP_MIN:
        return out
    out["reference_root"] = asdict(ref)
    low, high = two_s - 1, two_s + 1                 # multiplicities of S - 1 and S
    seen = []
    for r in result["roots"]:
        if r is ref:
            continue
        gap = (r.omega_hartree - ref.omega_hartree) * HARTREE_TO_EV
        if any(abs(gap - g) < dedupe_ev for g in seen):
            continue
        seen.append(gap)
        rec = {**asdict(r), "gap_ev": gap}
        if not r.converged:
            out["unconverged"].append(rec)
        elif r.r1_weight < 0.5:
            out["unclear_spin"].append(rec)
        elif abs(r.multiplicity - low) <= 0.5:
            out["lower_spin"].append(rec)
        elif abs(r.multiplicity - high) > 0.5 and r.multiplicity < high:
            out["mixed"].append(rec)
    return out


def sf_memory_mb(scf, nfrozen: int, max_subspace: int) -> float:
    """Memory of CCpy's dense SF-EOM-CCSD (bare H and H-bar, three spin cases each, at most n^4
    per case, and the Davidson subspace B and sigma), with 50 % margin.  FeO- def2-TZVPPD
    (101 correlated orbitals): ~8 GB."""
    n = scf.mo_coeff[0].shape[1] - nfrozen
    na, nb = scf.nocc
    noa, nob = na - nfrozen, nb - nfrozen
    nua, nub = n - noa, n - nob
    ndim = nub * noa + nua * nub * noa * noa + nub * nub * nob * noa
    return 1.5 * 8.0 * (6.0 * n ** 4 + 2.0 * max_subspace * ndim) / 1e6
