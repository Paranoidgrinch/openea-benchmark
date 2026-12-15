"""State funnel (building block B2a): every low-lying state of a diatomic from a CASCI eigenvalue
problem, then a pure-Lambda determinant and CCSD(T) for each.

Why: Route A finds its candidate states with symmetry-block SCFs in C2v / D2h (real orbitals).
One irrep occupation there can hold several Lambda states, and an SCF converges to only one of
them.
- FeO- (verify_v1): 6Sigma+ and 6Delta share an occupation, and the scout kept one solution.
  6Sigma+ never became a Stage-3 candidate.
- Literature: 6Sigma+, 4Delta and 6Delta lie within 0.12 eV (Sakellaris 2011); experiment has
  X 4Delta and a 6Sigma+ at 0.117 eV (Kim 2015).
- An SCF search can never guarantee all solutions: it is a nonlinear optimization.
- EOM-CCSD from one reference is no substitute: from FeO- 6Delta it missed the degenerate second
  6Delta component (lowest root 3.0 eV, also with 12 roots), and CCSD vs CCSD(T) shift the
  quartet/sextet gap by 0.3 eV.

Method, per charge, at one distance:

1. Orbitals.
   - Axial UHF of the reference state (Route A's selected state); its spin-summed natural
     orbitals per m block.
   - Active space by projection (AVAS idea, per m block): the minimal-basis valence AOs of both
     atoms (main group ns np, H 1s, d metals ns (n-1)d).
   - In each m block, the occupied and the virtual natural orbitals with the largest projection
     are active; their number equals the number of valence AOs of that m.
   - The rest of the occupied space is the core (doubly occupied).
2. CASCI.
   - Axial integrals are real and conserve m.
   - One block per (2S+1, Lambda): M_S = S by the strings, M_L = Lambda by an exact penalty
     lambda (L_z - Lambda)^2, S by PySCF's fix_spin.
   - A matrix diagonalization: every state of the active space in that block, no start
     dependence.
   - Sigma states are labelled + / - by the reflection sigma_v (chi_m -> chi_-m).
3. States within ``window_ev`` of the lowest root of the charge.
   - Natural orbitals of each root (its 1-RDM is block diagonal in m).
   - Rounded occupations give its configuration.
   - One high-spin determinant represents the root when the occupations are near-integer
     (``max_no_deviation``) and the open shells number exactly 2S.
   - Otherwise the root is MULTIREFERENCE: a spin-coupled or two-configuration state, reported
     for the MR layer.
4. Single-determinant states.
   - Axial UHF of that occupation, started from the root's natural orbitals (MOM following the
     occupied active ones).
   - Then CCSD(T) with Route A's valence frozen core.

The CASCI energies only decide which states exist (hence the generous window); the order comes
from CCSD(T).
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Mapping, Sequence

import numpy as np

from .electronic_ea_stage import HARTREE_TO_EV

PENALTY_HARTREE = 2.0            # lambda of the (L_z - Lambda)^2 penalty
REFERENCE_GUESSES = ("atom", "minao")


@dataclass(frozen=True)
class StateFunnelPolicy:
    window_ev: float = 1.5               # CASCI states kept above the lowest root of the charge
    roots_per_block: int = 4
    max_lambda: int = 4                   # Sigma .. Gamma
    spin_range: int = 2                   # 2S from max(parity, 2S_ref - spin_range) to 2S_ref + spin_range
    # a single-determinant state: natural-orbital occupations of the root within this summed distance
    # of integers (the determinant weights depend on the active orbitals: FeO- 6Delta leading
    # determinant 0.16 in the projected valence orbitals)
    max_no_deviation: float = 0.6
    cholesky_tol: float = 1.0e-8
    with_cc: bool = True


def valence_labels(element: str) -> list[str]:
    """Minimal-basis valence AO labels (PySCF MINAO naming, e.g. 'Fe 3d', 'O 2p') of an element:
    H/He 1s; main group ns np; d metals ns (n-1)d.  f elements are not covered (Route B)."""
    from pyscf import gto
    z = int(gto.charge(element))
    if z <= 2:
        return [f"{element} 1s"]
    period = next(p for p, last in enumerate((2, 10, 18, 36, 54, 86, 118), start=1) if z <= last)
    from .heavy_elements import F_BLOCK, is_d_block
    if z in F_BLOCK:
        raise ValueError(f"{element}: f elements are outside the Route A state funnel")
    if is_d_block(z):
        return [f"{element} {period}s", f"{element} {period - 1}d"]
    return [f"{element} {period}s", f"{element} {period}p"]


def valence_targets(mol, ints) -> tuple[np.ndarray, np.ndarray]:
    """(T, m): projected minimal-basis valence AOs of both atoms in the axial AO basis of ``mol``
    (columns), with their m."""
    from pyscf import gto
    from .axial.basis import axial_ao_transform
    pmol = gto.M(atom=mol.atom, basis="minao", unit=mol.unit, charge=mol.charge, spin=mol.spin, verbose=0)
    labels = [lab for el in dict.fromkeys(mol.atom_pure_symbol(i) for i in range(mol.natm))
              for lab in valence_labels(el)]
    u_p, m_p = axial_ao_transform(pmol)
    names = pmol.ao_labels()
    keep = []
    for j in range(pmol.nao_nr()):
        # an axial function of pmol mixes the two real components of one shell: take its AOs
        rows = np.flatnonzero(np.abs(u_p[:, j]) > 1e-12)
        name = names[rows[0]].split()
        tag = f"{name[1]} {name[2][:2]}"
        if tag in labels:
            keep.append(j)
    s12 = gto.intor_cross("int1e_ovlp", mol, pmol)
    u, _ = axial_ao_transform(mol)
    # the target AOs projected onto the basis of mol (real AO coefficients S11^-1 S12 u_p), then
    # their axial coefficients U^-1 C = U^H C (U unitary in coefficient space)
    s11 = mol.intor("int1e_ovlp")
    proj = np.linalg.solve(s11, s12 @ u_p[:, keep])
    t = u.conj().T @ proj
    if np.abs(t.imag).max() > 1e-8 * max(1.0, np.abs(t.real).max()):
        raise ValueError("projected valence targets are not real in the axial basis")
    return np.ascontiguousarray(t.real), np.asarray(m_p)[keep]


def mirror_matrix(ints) -> np.ndarray:
    """Permutation P of the axial AOs with P chi_m = chi_-m (the reflection sigma_v(xz))."""
    from .axial.soc import _mirror_index
    idx = _mirror_index(ints)
    p = np.zeros((len(idx), len(idx)))
    p[idx, np.arange(len(idx))] = 1.0
    return p


def natural_orbitals(ints, density: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Natural orbitals of a (spin-summed, real, m-block-diagonal) density per m block:
    (C, occupations, m), m >= 0 blocks diagonalized and mirrored to -m, so that block -m holds the
    exact mirror images of block +m (the density is reflection-averaged first)."""
    from scipy.linalg import eigh
    s = ints.ovlp
    pm = mirror_matrix(ints)
    d = 0.5 * (density + pm @ density @ pm.T)
    n = s.shape[0]
    cols, occs, ms = [], [], []
    for m in sorted({int(x) for x in ints.m if x >= 0}):
        idx = np.flatnonzero(ints.m == m)
        sm = s[np.ix_(idx, idx)]
        w, v = eigh(sm @ d[np.ix_(idx, idx)] @ sm, sm)
        order = np.argsort(-w)
        for j in order:
            c = np.zeros(n)
            c[idx] = v[:, j]
            cols.append(c); occs.append(float(w[j])); ms.append(m)
            if m:
                cols.append(pm @ c); occs.append(float(w[j])); ms.append(-m)
    return np.array(cols).T, np.array(occs), np.array(ms)


def active_space(ints, c_no, occ_no, m_no, targets, m_targets, occupied_threshold: float = 0.5):
    """(C_core, C_act, m_act): per m block as many active orbitals as valence targets of that m,
    chosen from the occupied (occupation > ``occupied_threshold``) and virtual natural orbitals by
    their projection onto the targets (largest first, occupied and virtual pooled); the occupied
    natural orbitals outside the active space are the core.  Mirror-consistent: block -m is the
    mirror of block +m."""
    s = ints.ovlp
    pm = mirror_matrix(ints)
    core, act, m_act = [], [], []
    for m in sorted({int(x) for x in m_no if x >= 0}):
        nt = int(np.sum(m_targets == m))
        cols = np.flatnonzero(m_no == m)
        occ_cols = [j for j in cols if occ_no[j] > occupied_threshold]
        vir_cols = [j for j in cols if occ_no[j] <= occupied_threshold]
        t = targets[:, m_targets == m]
        picked = []
        for space in (occ_cols, vir_cols):
            if not space:
                continue
            c = c_no[:, space]
            a = c.T @ s @ t                                 # (n_space, nt)
            w, v = np.linalg.eigh(a @ a.T)
            for k in np.argsort(-w):
                picked.append((float(w[k]), space is occ_cols, c @ v[:, k]))
        picked.sort(key=lambda x: -x[0])
        chosen = picked[:nt]
        # core: occupied complement of the chosen occupied directions
        c_occ = c_no[:, occ_cols] if occ_cols else np.zeros((s.shape[0], 0))
        chosen_occ = np.array([x[2] for x in chosen if x[1]]).T if any(x[1] for x in chosen) else np.zeros((s.shape[0], 0))
        if c_occ.shape[1]:
            q = c_occ.T @ s @ chosen_occ if chosen_occ.shape[1] else np.zeros((c_occ.shape[1], 0))
            u_, sv, _ = np.linalg.svd(q, full_matrices=True)
            comp = c_occ @ u_[:, chosen_occ.shape[1]:]
        else:
            comp = c_occ
        for k in range(comp.shape[1]):
            core.append((m, comp[:, k]))
        for _, _, c in chosen:
            act.append((m, c))
    # orthonormalize the active set per block (occupied and virtual pieces are orthogonal already)
    c_core, c_act, m_core, m_act = [], [], [], []
    for m, c in core:
        c_core.append(c); m_core.append(m)
        if m:
            c_core.append(pm @ c); m_core.append(-m)
    for m, c in act:
        c_act.append(c); m_act.append(m)
        if m:
            c_act.append(pm @ c); m_act.append(-m)
    c_core, c_act = np.array(c_core).T, np.array(c_act).T
    # Loewdin within each block of the active space (exact orthonormality for the CASCI)
    m_act = np.array(m_act)
    for m in np.unique(m_act):
        cols = np.flatnonzero(m_act == m)
        g = c_act[:, cols].T @ s @ c_act[:, cols]
        w, v = np.linalg.eigh(g)
        c_act[:, cols] = c_act[:, cols] @ (v @ np.diag(w ** -0.5) @ v.T)
    return c_core, c_act, m_act


def cas_hamiltonian(ints, c_core, c_act):
    """(e_core, h1, eri) over the active orbitals with the core doubly occupied."""
    from .axial.scf import coulomb_exchange
    d1 = c_core @ c_core.T
    vj, vk = coulomb_exchange(ints.eri, d1)
    fcore = ints.hcore + 2 * vj - vk
    e_core = ints.energy_nuc + float(np.einsum("pq,qp->", d1, ints.hcore + fcore))
    h1 = c_act.T @ fcore @ c_act
    n = c_act.shape[1]
    if hasattr(ints.eri, "mo"):
        r, i = ints.eri.mo(c_act)
        r2, i2 = r.reshape(-1, n * n), i.reshape(-1, n * n)
        eri = (r2.T @ r2 - i2.T @ i2).reshape(n, n, n, n)
    else:
        eri = np.einsum("pqrs,pi,qj,rk,sl->ijkl", ints.eri, c_act, c_act, c_act, c_act, optimize=True)
    return e_core, h1, eri


def _penalized(h1, eri, e_core, m_act, ml: int, lam: float = PENALTY_HARTREE):
    """+ lam (L_z - ml)^2 with L_z = sum_p m_p n_p (one- plus two-body terms)."""
    h1, eri = h1.copy(), eri.copy()
    w = np.asarray(m_act, float)
    idx = np.arange(len(w))
    eri[idx[:, None], idx[:, None], idx[None, :], idx[None, :]] += 2 * lam * np.outer(w, w)
    h1[idx, idx] += lam * (w ** 2 - 2 * ml * w)
    return h1, eri, e_core + lam * ml ** 2


@dataclass
class CasRoot:
    two_s: int
    lam: int
    reflection: str | None          # "+" / "-" for Sigma, None otherwise
    e_cas_hartree: float
    leading_weight: float           # |c|^2 of the leading determinant
    occ_alpha: tuple[int, ...]      # active orbitals of the high-spin determinant of the leading configuration
    occ_beta: tuple[int, ...]
    label: str = ""
    configuration_weight: float = 0.0   # summed |c|^2 of the leading spatial configuration (determinant basis)
    open_shells: int = 0                # singly occupied natural orbitals (occupation rounded)
    no_occupations: tuple = ()          # natural-orbital occupations of the root (active space)
    no_deviation: float = 0.0           # sum |n - round(n)| over the natural orbitals
    no_rotation: Any = None             # active -> natural orbitals (columns), per m block


LAMBDA_NAMES = ("Sigma", "Pi", "Delta", "Phi", "Gamma", "H", "I")


def _strings_occ(norb: int, nel: int, addr: int) -> tuple[int, ...]:
    from pyscf.fci import cistring
    s = int(cistring.addr2str(norb, nel, addr))
    return tuple(p for p in range(norb) if s >> p & 1)


def _mirror_sign_overlap(ci: np.ndarray, norb: int, nelec: tuple[int, int], mirror: np.ndarray) -> float:
    """<psi| sigma_v |psi> for a CI vector over active orbitals whose mirror images are the active
    orbitals ``mirror[p]`` (a permutation)."""
    from pyscf.fci import cistring

    def mapping(nel):
        strs = cistring.make_strings(range(norb), nel)
        out_addr, out_sign = [], []
        for s in strs:
            occ = [p for p in range(norb) if int(s) >> p & 1]
            img = [int(mirror[p]) for p in occ]
            # sign of sorting the image list (permutation parity)
            perm = np.argsort(img, kind="stable")
            inv = sum(1 for i in range(len(perm)) for j in range(i + 1, len(perm)) if perm[i] > perm[j])
            new = 0
            for p in img:
                new |= 1 << p
            out_addr.append(int(cistring.str2addr(norb, nel, new)))
            out_sign.append(-1.0 if inv % 2 else 1.0)
        return np.array(out_addr), np.array(out_sign)
    aa, sa = mapping(nelec[0])
    ab, sb = mapping(nelec[1])
    img = np.zeros_like(ci)
    img[np.ix_(aa, ab)] = ci * np.outer(sa, sb)
    return float(np.vdot(ci, img))


def cas_roots(e_core, h1, eri, m_act, n_act_electrons: int, two_s: int, lam: int, nroots: int,
              mirror: np.ndarray) -> list[CasRoot]:
    """Roots of one (2S+1, Lambda) block: M_S = S, M_L = Lambda by penalty, S by fix_spin."""
    from pyscf.fci import addons, direct_nosym
    norb = h1.shape[0]
    na = (n_act_electrons + two_s) // 2
    nb = n_act_electrons - na
    if na > norb or nb < 0 or (n_act_electrons + two_s) % 2:
        return []
    # the block must be reachable: max |M_L| of the strings
    hp, ep, ec = _penalized(h1, eri, e_core, m_act, lam)
    solver = direct_nosym.FCISolver()
    solver.max_cycle, solver.conv_tol, solver.max_space = 300, 1e-9, 20
    solver = addons.fix_spin_(solver, shift=0.5, ss=0.25 * two_s * (two_s + 2))
    from pyscf.fci import cistring
    ndet = cistring.num_strings(norb, na) * cistring.num_strings(norb, nb)
    k = min(nroots, ndet)
    e, c = solver.kernel(hp, ep, norb, (na, nb), nroots=k, ecore=ec)
    e, c = np.atleast_1d(e), (c if isinstance(c, list) else [c])
    out = []
    w_m = np.asarray(m_act, float)
    for ei, ci in zip(e, c):
        ci = np.asarray(ci).reshape(cistring.num_strings(norb, na), cistring.num_strings(norb, nb))
        ia, ib = np.unravel_index(np.argmax(np.abs(ci)), ci.shape)
        lead_w = float(ci[ia, ib] ** 2)
        # spatial configurations (occupation number per orbital), weights summed over determinants
        conf: dict[tuple, float] = {}
        for x, y in zip(*np.nonzero(np.abs(ci) > 1e-4)):
            n_occ = [0] * norb
            for p in _strings_occ(norb, na, x):
                n_occ[p] += 1
            for p in _strings_occ(norb, nb, y):
                n_occ[p] += 1
            conf[tuple(n_occ)] = conf.get(tuple(n_occ), 0.0) + float(ci[x, y] ** 2)
        key = max(conf, key=conf.get)
        n_open = sum(1 for v in key if v == 1)
        # the high-spin determinant of the leading configuration: doubly occupied in both strings,
        # every singly occupied orbital alpha (M_S = S exactly when n_open = 2S)
        oa = tuple(p for p in range(norb) if key[p] >= 1)
        ob = tuple(p for p in range(norb) if key[p] == 2)
        if len(oa) != na or len(ob) != nb:
            oa, ob = _strings_occ(norb, na, ia), _strings_occ(norb, nb, ib)
        ml = int(round(sum(w_m[p] for p in oa) + sum(w_m[p] for p in ob)))
        if ml != lam:
            continue        # penalty not enough: the root left the block (should not happen)
        # unpenalized energy: the penalty is zero inside the block (exact M_L); fix_spin shift ~0
        refl = None
        if lam == 0:
            refl = "+" if _mirror_sign_overlap(ci, norb, (na, nb), mirror) > 0 else "-"
        # natural orbitals of the root (its 1-RDM is block diagonal in m): the configuration is read
        # from their rounded occupations; one high-spin determinant represents the root when the
        # occupations are near-integer and the open shells number 2S
        from pyscf.fci import direct_spin1
        rdm = np.asarray(direct_spin1.make_rdm1(ci, norb, (na, nb)))
        rot = np.zeros((norb, norb))
        occ_no = np.zeros(norb)
        for m in np.unique(w_m):
            idx = np.flatnonzero(w_m == m)
            nv, vv = np.linalg.eigh(rdm[np.ix_(idx, idx)])
            order = np.argsort(-nv)
            rot[np.ix_(idx, idx)] = vv[:, order]
            occ_no[idx] = nv[order]
        rounded = np.clip(np.rint(occ_no), 0, 2).astype(int)
        dev = float(np.sum(np.abs(occ_no - rounded)))
        n_open_no = int(np.sum(rounded == 1))
        if int(rounded.sum()) == na + nb:
            oa = tuple(int(p) for p in np.flatnonzero(rounded >= 1))
            ob = tuple(int(p) for p in np.flatnonzero(rounded == 2))
        out.append(CasRoot(two_s=two_s, lam=lam, reflection=refl, e_cas_hartree=float(ei),
                           leading_weight=lead_w, occ_alpha=oa, occ_beta=ob,
                           label=f"{two_s + 1}{LAMBDA_NAMES[lam]}" + (refl or ""),
                           configuration_weight=float(conf[key]), open_shells=n_open_no,
                           no_occupations=tuple(float(x) for x in occ_no), no_deviation=dev,
                           no_rotation=rot))
    return out


def build_molecule(atoms: Sequence[str], r_angstrom: float, charge: int, two_s: int, basis, symmetry: bool):
    from pyscf import gto
    from .heavy_elements import mole_basis_kwargs
    from .symmetry_states import point_group_for
    return gto.M(atom=[(atoms[0], (0.0, 0.0, 0.0)), (atoms[1], (0.0, 0.0, float(r_angstrom)))],
                 **mole_basis_kwargs(atoms, basis), charge=charge, spin=two_s, unit="Angstrom",
                 symmetry=point_group_for(*atoms) if symmetry else False, verbose=0, max_memory=200000)


def _hcore(mol):
    from pyscf import scf
    from .heavy_elements import apply_hamiltonian
    return apply_hamiltonian(scf.UHF(mol)).get_hcore()


def reference_density(atoms, r, charge, two_s, irrep_nelec, basis, ints) -> tuple[np.ndarray, dict, dict]:
    """Spin-summed axial density of the reference state (Route A request occupation), from the
    axial UHF of its occupation started from the block UHF (converged or not: only its natural
    orbitals are used).  Returns (density, axial occupation, record)."""
    from pyscf import scf
    from .axial.scf import axial_uhf
    from .heavy_elements import apply_hamiltonian
    from .spin_orbit_2c import _axial_start_density, all_electron_irrep_nelec, axial_occupation
    from .symmetry_states import _occupied_tables
    mol_sym = build_molecule(atoms, r, charge, two_s, basis, symmetry=True)
    occ_irrep = (all_electron_irrep_nelec(mol_sym, irrep_nelec)
                 if sum(int(a) + int(b) for a, b in irrep_nelec.values()) < mol_sym.nelectron
                 else {k: (int(v[0]), int(v[1])) for k, v in irrep_nelec.items()})
    # the lowest of several starts: FeO- 6Delta (def2-TZVPPD, 1.68 A) from the MINAO guess converges
    # to a solution 4.6 eV above the one from the atomic guess (-1337.1208 vs -1337.2886 Eh)
    mf, starts = None, {}
    for guess in REFERENCE_GUESSES:
        trial = apply_hamiltonian(scf.UHF(mol_sym))
        trial.irrep_nelec = occ_irrep
        trial.conv_tol, trial.max_cycle, trial.verbose, trial.init_guess = 1e-9, 200, 0, guess
        trial.kernel()
        starts[guess] = (float(trial.e_tot), bool(trial.converged))
        if trial.converged and (mf is None or trial.e_tot < mf.e_tot):
            mf = trial
    if mf is None:
        raise RuntimeError(f"reference block UHF not converged from any start: {starts}")
    occupation, lam = axial_occupation(*_occupied_tables(mf))
    dm0 = _axial_start_density(mf, ints)
    uhf = axial_uhf(ints, occupation, dm0)
    ca, cb = uhf.mo_coeff
    na, nb = uhf.nocc
    d = ca[:, :na] @ ca[:, :na].T + cb[:, :nb] @ cb[:, :nb].T
    return d, occupation, {"block_uhf_hartree": float(mf.e_tot), "block_uhf_starts": starts,
                           "axial_uhf_hartree": float(uhf.e_tot), "axial_uhf_converged": bool(uhf.converged),
                           "lam": lam}


def root_determinant_scf(ints, c_core, c_act, m_core, m_act, root: CasRoot):
    """Axial UHF of the root's leading determinant: occupation per m from core + leading active
    orbitals; the occupied active orbitals are followed (MOM), the core is filled by energy."""
    from .axial.scf import axial_uhf, axial_uhf_sgm
    occ: dict[int, list[int]] = {}
    for m in m_core:
        occ.setdefault(int(m), [0, 0])
        occ[int(m)][0] += 1
        occ[int(m)][1] += 1
    ref: dict[int, list] = {}
    for spin, orbs in enumerate((root.occ_alpha, root.occ_beta)):
        for p in orbs:
            m = int(m_act[p])
            occ.setdefault(m, [0, 0])[spin] += 1
            ref.setdefault(m, [[], []])[spin].append(p)
    occupation = {m: (a, b) for m, (a, b) in occ.items()}
    n = ints.hcore.shape[0]
    reference = {}
    for m, (pa, pb) in ref.items():
        idx = np.flatnonzero(ints.m == m)
        reference[m] = tuple(c_act[np.ix_(idx, p)] if p else np.zeros((len(idx), 0)) for p in (pa, pb))
    d_core = c_core @ c_core.T
    da = d_core + sum(np.outer(c_act[:, p], c_act[:, p]) for p in root.occ_alpha)
    db = d_core + sum(np.outer(c_act[:, p], c_act[:, p]) for p in root.occ_beta)
    uhf = axial_uhf(ints, occupation, (da, db), reference=reference, follow="update")
    solver = "DIIS_MOM"
    if not uhf.converged:
        sgm = axial_uhf_sgm(ints, uhf)
        if sgm.converged:
            uhf, solver = sgm, "SGM"
    return uhf, occupation, solver


def funnel(*, atoms: Sequence[str], r_angstrom: float, charge: int, reference_two_s: int,
           reference_irrep_nelec: Mapping[str, Sequence[int]], basis, policy: StateFunnelPolicy = StateFunnelPolicy(),
           verbose: bool = False) -> dict:
    """All CASCI states of one charge within ``policy.window_ev`` at ``r_angstrom`` and, for the
    single-determinant ones, axial UHF-CCSD(T) energies (records; energies in Eh)."""
    import time
    from .axial.basis import axial_integrals
    from .axial.cc import CCNotConverged, axial_cc
    from .adaptive.stage3_execution import valence_frozen_core_orbitals
    t0 = time.time()
    mol = build_molecule(atoms, r_angstrom, charge, reference_two_s, basis, symmetry=False)
    ints = axial_integrals(mol, hcore_ao=_hcore(mol), cholesky_tol=policy.cholesky_tol)
    density, ref_occ, ref_rec = reference_density(atoms, r_angstrom, charge, reference_two_s,
                                                  reference_irrep_nelec, basis, ints)
    c_no, occ_no, m_no = natural_orbitals(ints, density)
    targets, m_t = valence_targets(mol, ints)
    c_core, c_act, m_act = active_space(ints, c_no, occ_no, m_no, targets, m_t)
    # m of each core orbital: the block it lives in
    m_core = np.array([int(ints.m[np.argmax(np.abs(c))]) for c in c_core.T])
    n_act_el = mol.nelectron - 2 * c_core.shape[1]
    e_core, h1, eri = cas_hamiltonian(ints, c_core, c_act)
    s = ints.ovlp
    pm = mirror_matrix(ints)
    mirror = np.array([int(np.argmax(np.abs(c_act.T @ s @ (pm @ c_act[:, p])))) for p in range(c_act.shape[1])])
    out: dict[str, Any] = {"atoms": list(atoms), "r_angstrom": float(r_angstrom), "charge": int(charge),
                           "basis": basis if isinstance(basis, str) else str(basis), "policy": asdict(policy),
                           "reference": {"two_s": int(reference_two_s), **ref_rec},
                           "active_space": {"orbitals": int(c_act.shape[1]), "electrons": int(n_act_el),
                                            "m": [int(x) for x in m_act], "core_orbitals": int(c_core.shape[1])}}
    max_two_s = min(n_act_el, 2 * c_act.shape[1] - n_act_el)
    spins = range(max(n_act_el % 2, reference_two_s - policy.spin_range), min(max_two_s, reference_two_s + policy.spin_range) + 1, 2)
    roots: list[CasRoot] = []
    for two_s in spins:
        for lam in range(0, policy.max_lambda + 1):
            t = time.time()
            got = cas_roots(e_core, h1, eri, m_act, n_act_el, two_s, lam, policy.roots_per_block, mirror)
            roots += got
            if verbose:
                print(f"[FUNNEL] CASCI 2S={two_s} Lambda={lam}: {len(got)} roots ({time.time() - t:.1f} s)", flush=True)
    if not roots:
        return {**out, "status": "NO_CAS_ROOTS"}
    e0 = min(r.e_cas_hartree for r in roots)
    kept = sorted((r for r in roots if (r.e_cas_hartree - e0) * HARTREE_TO_EV <= policy.window_ev),
                  key=lambda r: r.e_cas_hartree)
    states = []
    nfz = valence_frozen_core_orbitals(mol)
    for root in kept:
        rec = {**{k: v for k, v in asdict(root).items() if k != "no_rotation"}, "label": root.label,
               "cas_gap_ev": (root.e_cas_hartree - e0) * HARTREE_TO_EV,
               # one high-spin determinant represents the state: its leading configuration dominates and
               # has exactly 2S open shells (more open shells: a spin-coupled state, multideterminant)
               "single_determinant": (root.no_deviation <= policy.max_no_deviation
                                      and root.open_shells == root.two_s)}
        if rec["single_determinant"] and policy.with_cc:
            t = time.time()
            uhf, occupation, solver = root_determinant_scf(ints, c_core, c_act @ root.no_rotation, m_core, m_act,
                                                           root)
            rec.update(uhf_hartree=float(uhf.e_tot), uhf_converged=bool(uhf.converged), s2=float(uhf.s2),
                       uhf_solver=solver, axial_occupation={str(k): v for k, v in occupation.items()})
            if uhf.converged:
                diag: dict = {}
                try:
                    corr = axial_cc(ints, uhf, mol.nelectron, nfz, ("ccsd(t)",), diagnostics=diag)
                    rec.update(ccsd_t_hartree=float(uhf.e_tot + corr["ccsd(t)"]),
                               ccsd_hartree=float(uhf.e_tot + corr.get("ccsd", float("nan"))),
                               cc_diagnostics=diag, cc_status="CONVERGED")
                except CCNotConverged as exc:
                    rec["cc_status"] = f"NOT_CONVERGED: {exc}"
            rec["seconds"] = time.time() - t
        states.append(rec)
        if verbose:
            print(f"[FUNNEL] {root.label} CAS +{rec['cas_gap_ev']:.3f} eV w={root.leading_weight:.2f} "
                  f"CCSD(T) {rec.get('ccsd_t_hartree')}", flush=True)
    cc = [s_ for s_ in states if s_.get("ccsd_t_hartree") is not None]
    if cc:
        emin = min(s_["ccsd_t_hartree"] for s_ in cc)
        for s_ in cc:
            s_["cc_gap_ev"] = (s_["ccsd_t_hartree"] - emin) * HARTREE_TO_EV
    out.update(status="COMPLETED", states=states, n_roots=len(roots), seconds=time.time() - t0)
    return out
