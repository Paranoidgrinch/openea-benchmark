"""Two-component spin-orbit increment at CC level for Route A states (building block B1).

Why: beyond Kr the spin-orbit increment of an EA is a correlated two-component effect.  PbO
(Ilias et al. 2005): spin-free CCSD(T) EA_e 0.47 eV, two-component (BSS) / four-component
(DC) CCSD(T) 0.696 eV, experiment 0.714 (EA_0 0.7220(60)); CASPT2/RASSI-SO gives only
+0.05 eV of the +0.23 eV spin-orbit increment.  Our multistate SO-XMS-CASPT2 layer
(``spin_orbit_multistate``) gave +0.10 eV for PbO (verify_v1, EA_0 0.583 [0.448, 0.718]).

Method, per state (neutral and anion separately, at the state's central distance):

* all-electron basis (``TwoComponentSOPolicy``: x2c-TZVPall-2c beyond Kr, aug-cc-pVTZ up to
  Kr), symmetry-block UHF (C2v / D2h, sfX2C-1e) with the state's irrep occupation;
* its occupied orbitals give the axial occupation (n_alpha, n_beta) per m: a pair of
  components of an |m| family -> m = +|m| and -|m|, the one unpaired component (Lambda) ->
  +|m|; axial UHF of that occupation (energy checked against the block UHF);
* the X2CAMF(DC) two-component Hamiltonian (``axial.amf``: X2C-1e + atomic mean-field
  spin-dependent Coulomb, Zhang & Cheng 2022) and its scalar part;
* reference, the same type for both Hamiltonians of a state: the Omega-blocked GHF of the
  high-spin UHF determinant with M_S for the lowest Omega (regular multiplet, open shell less
  than half filled: Omega = Lambda - S; inverted: Lambda + S); for one unpaired electron whose
  GHF does not converge, the Kramers-averaged GHF (``axial.soc.axial_ghf_aoc``; PbO- 2Pi has no
  pure-Lambda UHF minimum);
* GCCSD(T) on semicanonical spinors with the Route A valence frozen core where its spinors lie on
  one atom (else the outermost core shell is correlated as well: PbO, Pb 5d mixes with O 2s),
  the same core for both charges, virtual spinors above ``virtual_cutoff_hartree`` dropped
  (Ilias 2005: 10 Eh);
* Delta_SO = E[h_X2CAMF] - E[scalar part of h_X2CAMF] at GCCSD(T) (HF and CCSD recorded).

Validation and limits: docs/OPENEA_V1_SPIN_ORBIT_2C.md (OH, halogen atoms, IO / BrO splittings,
EA_0 of PbO, IO, BrO against experiment).

Not covered (fail closed, the caller keeps the multistate layer): Sigma states with S >= 1
(their lowest Omega = 0 component is no single high-spin determinant), several open shells, and
states whose occupied orbitals are no Lz^2 eigen-determinant (more than one unpaired component).
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any, Mapping, Sequence

import numpy as np

from .electronic_ea_stage import HARTREE_TO_EV


# PySCF's X2C-1e hcore of a contracted basis carries noise of ~2e-10 relative (PbO x2c-SVPall-2c:
# imaginary parts and Omega-violating elements up to 7e-7 / 4e-6 Eh at 3.7e3 Eh core elements,
# 2026-12-13); it is dropped (the GHF works in Omega blocks).  Larger values would be an error.
HCORE_NOISE_RELATIVE = 1.0e-8


@dataclass(frozen=True)
class TwoComponentSOPolicy:
    heavy_basis: str = "x2c-TZVPall-2c"     # Z > 36 (Weigend's two-component optimized sets)
    light_basis: str = "aug-cc-pVTZ"        # Z <= 36
    # axial.amf.FLAVORS; "dc" (Dirac-Coulomb) is the validated choice (2026-12-13/14: OH A/2 -69.9 vs
    # -69.6 cm-1 exp. (DCB -61.5); halogen atom EA increments F-I 5-8 % low with DC, 5-10 % with DCB)
    flavor: str = "dc"
    virtual_cutoff_hartree: float = 10.0
    cholesky_tol: float = 1.0e-8
    max_memory_gb: float = 120.0
    # Delta_EA_SO bound = relative_bound x |Delta_EA_SO| + |(T) part| (calibration 2026-12-13: halogen
    # atom EA increments F, Cl within 5-10 % of -Delta_exp/3 at aug-cc-pVTZ; OH A within 1 %)
    relative_bound: float = 0.10
    # E(axial UHF) - E(block UHF) outside [-1e-3, this]: the axial determinant is another state.
    # The real-orbital block UHF of an open pi / delta shell breaks the cylindrical symmetry and
    # lies below the pure-Lambda axial determinant (OH X2Pi aDZ: 2.6 mEh)
    state_identity_tolerance_hartree: float = 1.0e-2


def state_basis(atoms: Sequence[str], policy: TwoComponentSOPolicy) -> dict:
    from pyscf import gto
    out = {}
    for el in dict.fromkeys(atoms):
        name = policy.heavy_basis if gto.charge(el) > 36 else policy.light_basis
        out[el] = gto.basis.load(name, el)
    return out


def build_molecule(atoms: Sequence[str], r_angstrom: float, charge: int, two_s: int,
                   policy: TwoComponentSOPolicy, symmetry: bool):
    from pyscf import gto
    from .symmetry_states import point_group_for
    return gto.M(atom=[(atoms[0], (0.0, 0.0, 0.0)), (atoms[1], (0.0, 0.0, float(r_angstrom)))],
                 basis=state_basis(atoms, policy), charge=charge, spin=two_s, unit="Angstrom",
                 symmetry=point_group_for(*atoms) if symmetry else False, verbose=0, max_memory=400000)


def axial_occupation(occ_alpha, occ_beta) -> tuple[dict[int, tuple[int, int]], int]:
    """({m: (n_alpha, n_beta)}, Lambda) from the occupied ``symmetry_states.OrbitalInfo`` of a
    block determinant; ValueError unless at most one component is unpaired."""
    counts: dict[int, list[int]] = {}
    unpaired = []
    for spin, occ in enumerate((occ_alpha, occ_beta)):
        families: dict[tuple, dict[str, int]] = {}
        for o in occ:
            if o.m == 0:
                counts.setdefault(0, [0, 0])[spin] += 1
            else:
                families.setdefault((o.m, o.gu), {}).setdefault(o.irrep, 0)
                families[(o.m, o.gu)][o.irrep] += 1
        for (m, _gu), comps in families.items():
            n = sorted(comps.values()) + [0]
            if len(comps) > 2:
                raise ValueError(f"|m| = {m} family spread over {len(comps)} irreps")
            lo, hi = (n[0], n[1]) if len(comps) == 2 else (0, n[0])
            counts.setdefault(m, [0, 0])[spin] += hi
            counts.setdefault(-m, [0, 0])[spin] += lo
            unpaired += [(m, spin)] * (hi - lo)
    if len(unpaired) > 1:
        raise ValueError(f"not an Lz^2 eigen-determinant: unpaired components {unpaired}")
    lam = unpaired[0][0] if unpaired else 0
    return {m: (a, b) for m, (a, b) in sorted(counts.items()) if a or b}, lam


def lowest_omega_flip(occupation: Mapping[int, tuple[int, int]], lam: int, two_s: int) -> bool | None:
    """M_S = -S (alpha and beta exchanged) for the lowest Omega component, or None when no
    single high-spin determinant represents it (Sigma with S >= 1, several open shells).

    Lambda = 0: closed shell or a single open sigma electron (Omega = 1/2 either way).
    Lambda > 0, one open |m| family: less than half filled -> regular (Omega = Lambda - S),
    more than half -> inverted (Omega = Lambda + S)."""
    if lam == 0:
        return False if two_s <= 1 else None
    family = [occupation.get(lam, (0, 0)), occupation.get(-lam, (0, 0))]
    n_family = sum(a + b for a, b in family)
    open_other = 0
    for m, (a, b) in occupation.items():
        if abs(m) == lam:
            continue
        open_other += abs(a - b) if m == 0 else 0
    if open_other:
        return None
    # electrons of the open family per shell (2 components x 2 spins = 4 places); the other
    # shells of the same |m| (closed) contribute multiples of 4
    n_open = n_family % 4
    if n_open == 2:
        return None    # pi^2 / delta^2: Sigma or Delta coupling, not a one-electron case
    return n_open == 1


def all_electron_irrep_nelec(mol_sym, irrep_nelec: Mapping[str, Sequence[int]]) -> dict[str, tuple[int, int]]:
    """The state's (alpha, beta) per irrep for the all-electron ``mol_sym``: a Route A request of a
    pseudopotential-route element counts only the electrons outside the ECP core; the core is
    added per irrep as in the all-electron member of the ECP correction (stage3_execution)."""
    occ = {k: (int(v[0]), int(v[1])) for k, v in irrep_nelec.items()}
    if sum(a + b for a, b in occ.values()) < mol_sym.nelectron:
        from .heavy_elements import implicit_core_irrep_nelec
        for k, c in implicit_core_irrep_nelec(mol_sym).items():
            a, b = occ.get(k, (0, 0))
            occ[k] = (a + c // 2, b + c // 2)
    if sum(a + b for a, b in occ.values()) != mol_sym.nelectron:
        raise ValueError(f"irrep occupation {occ} does not hold the {mol_sym.nelectron} electrons")
    return occ


def _symmetry_block_uhf(mol_sym, irrep_nelec: Mapping[str, Sequence[int]], verbose: bool = False):
    from pyscf import scf
    mf = scf.UHF(mol_sym).sfx2c1e()
    mf.irrep_nelec = all_electron_irrep_nelec(mol_sym, irrep_nelec)
    mf.conv_tol, mf.max_cycle = 1e-10, 200
    mf.verbose = 4 if verbose else 0
    mf.kernel()
    if not mf.converged:
        mf = mf.newton()
        mf.kernel(mf.mo_coeff, mf.mo_occ)
    return mf


def _axial_start_density(mf, ints) -> tuple[np.ndarray, np.ndarray]:
    """The block UHF densities in the axial basis, cylindrically averaged (blocks of equal m)."""
    u, m = ints.transform, ints.m
    same = m[:, None] == m[None, :]
    out = []
    for d in mf.make_rdm1():
        dax = u.conj().T @ d @ u
        out.append(np.where(same, dax.real, 0.0))
    return out[0], out[1]


def _axial_uhf_with_rescue(ints, occupation, dm0):
    """Axial UHF: DIIS (early stop on stagnation), then a level shift of 0.3 Eh, then square-gradient
    minimization from the last end point (``axial.scf.axial_uhf_sgm``)."""
    from .axial.scf import axial_uhf, axial_uhf_sgm
    uhf = axial_uhf(ints, occupation, dm0)
    if uhf.converged:
        return uhf, "DIIS"
    shifted = axial_uhf(ints, occupation, dm0, level_shift=0.3, max_cycle=400)
    if shifted.converged:
        return shifted, "DIIS_SHIFT_0.3"
    sgm = axial_uhf_sgm(ints, shifted)
    return sgm, "SGM"


HOMONUCLEAR_CORE_GAP_HARTREE = 0.1


def core_shell_boundaries(n_core: int) -> list[int]:
    """Whole-shell core sizes (spatial orbitals) from ``n_core`` downwards: n_core, then each smaller
    boundary of the core shell order (heavy_elements._CORE_SHELLS), down to 0."""
    from .heavy_elements import _CORE_SHELLS
    total, cuts = 0, [0]
    for _, l in _CORE_SHELLS:
        total += 2 * l + 1
        if total > n_core:
            break
        cuts.append(total)
    return sorted({n_core, *cuts}, reverse=True)


def open_spinor(ints, start) -> int:
    """Column of ``start`` whose Kramers partner is not occupied (the unpaired spinor of a doublet)."""
    from .axial.soc import time_reversed
    n = ints.hcore.shape[0]
    sg = np.zeros((2 * n, 2 * n))
    sg[:n, :n] = sg[n:, n:] = ints.ovlp
    occ = start
    proj = occ.T @ sg @ time_reversed(ints, start)          # <occupied_i | T start_j>
    weight = np.sum(proj ** 2, axis=0)
    j = int(np.argmin(weight))
    if weight[j] > 0.5 or np.sort(weight)[1] < 0.5:
        raise ValueError(f"no single unpaired spinor (partner weights {np.round(np.sort(weight)[:3], 3)})")
    return j


def frozen_core_spinors(mol, ints, ghf, counts: tuple[int, int] | None = None):
    """GHF result with each atom's frozen core first, and its size (spinors).

    The Route A valence frozen core per atom when its spinors lie on one atom; else the outermost
    core shell is correlated as well, shell by shell, until they do (PbO X2CAMF: Pb 5d and O 2s
    mix, metal weights 0.41 / 0.64 -> Pb [Xe]4f14 frozen, 5d correlated as in Ilias et al. 2005).
    ``counts`` (spatial core orbitals per atom) fixes the choice (the second GHF of an increment).
    Returns (result, frozen spinors, counts)."""
    from dataclasses import replace
    from itertools import product
    from pyscf.data import elements
    from .adaptive.stage3_execution import _valence_core_orbitals
    from .axial.ln_diatomic import _metal_weights, select_frozen
    n0, n1 = (_valence_core_orbitals(int(elements.charge(mol.atom_pure_symbol(i)))) or 0 for i in (0, 1))
    eps = np.asarray(ghf.mo_energy)
    like = mol.atom_pure_symbol(0) == mol.atom_pure_symbol(1)
    if like:
        # like nuclei: the core spinors are g/u combinations on both atoms (weight 1/2), so the per-atom
        # localization test does not apply; the lowest 4 c spinors by energy, separated from the
        # correlated ones by HOMONUCLEAR_CORE_GAP_HARTREE
        options = [tuple(counts)] if counts is not None else [(c, c) for c in core_shell_boundaries(n0)]
    else:
        w = _metal_weights(mol, ints, ghf.mo_coeff[:, :ghf.nocc])
        options = ([tuple(counts)] if counts is not None else
                   sorted(product(core_shell_boundaries(n0), core_shell_boundaries(n1)), key=lambda p: -(p[0] + p[1])))
    fz, error = None, None
    for c0, c1 in options:
        try:
            if like:
                order = [int(j) for j in np.argsort(eps[:ghf.nocc], kind="stable")]
                nf = 2 * (c0 + c1)
                if 0 < nf < ghf.nocc and eps[order[nf]] - eps[order[nf - 1]] < HOMONUCLEAR_CORE_GAP_HARTREE:
                    raise ValueError(f"frozen core {c0}+{c1}: gap {eps[order[nf]] - eps[order[nf - 1]]:.3f} Eh "
                                     f"to the correlated spinors")
                fz = order[:nf]
            else:
                fz = select_frozen(w, eps, ghf.nocc, 2 * c0, 2 * c1)
            n0, n1 = c0, c1
            break
        except ValueError as exc:
            error = error or exc
    if fz is None:
        raise error
    keep = set(fz)
    perm = fz + [j for j in range(ghf.nocc) if j not in keep] + list(range(ghf.nocc, ghf.mo_coeff.shape[1]))
    return (replace(ghf, mo_coeff=ghf.mo_coeff[:, perm], mo_energy=eps[perm],
                    two_omega=np.asarray(ghf.two_omega)[perm]), 2 * (n0 + n1), (n0, n1))


def state_delta_so_2c(*, atoms: Sequence[str], r_angstrom: float, charge: int, two_s: int,
                      irrep_nelec: Mapping[str, Sequence[int]], policy: TwoComponentSOPolicy = TwoComponentSOPolicy(),
                      flip: bool | None = None, with_cc: bool = True, verbose: bool = False,
                      frozen_core_orbitals: tuple[int, int] | None = None, reference: str | None = None) -> dict:
    """Delta_SO (Eh and eV) of one Route A state; ``flip`` overrides the lowest-Omega rule;
    ``frozen_core_orbitals`` (spatial per atom) fixes the frozen core (the other charge's choice);
    ``reference`` ("GHF" or "KRAMERS_AVERAGED_GHF") fixes the reference type (diagnostics, tests)."""
    import time
    from .axial.amf import x2camf_hcore
    from .axial.basis import axial_integrals
    from .axial.cc import CCNotConverged
    from .axial.soc import axial_ghf, axial_ghf_aoc, ghf_cc, ghf_semicanonical, spinor_start
    from .symmetry_states import _occupied_tables
    t0 = time.time()
    out: dict[str, Any] = {"method": f"X2CAMF({policy.flavor})-GHF/GCCSD(T)", "policy": asdict(policy),
                           "atoms": list(atoms), "r_angstrom": float(r_angstrom), "charge": int(charge),
                           "two_s": int(two_s)}
    if frozen_core_orbitals is not None:
        out["frozen_core_orbitals"] = tuple(int(x) for x in frozen_core_orbitals)
    if not irrep_nelec:
        return {**out, "status": "NO_IRREP_OCCUPATION"}
    mol_sym = build_molecule(atoms, r_angstrom, charge, two_s, policy, symmetry=True)
    try:
        block = _symmetry_block_uhf(mol_sym, irrep_nelec, verbose)
    except ValueError as exc:
        return {**out, "status": "IRREP_OCCUPATION_INCONSISTENT", "reason": str(exc)}
    if not block.converged:
        return {**out, "status": "BLOCK_UHF_NOT_CONVERGED"}
    try:
        occupation, lam = axial_occupation(*_occupied_tables(block))
    except ValueError as exc:
        return {**out, "status": "NO_AXIAL_DETERMINANT", "reason": str(exc)}
    out.update(block_uhf_hartree=float(block.e_tot), axial_occupation={str(k): v for k, v in occupation.items()},
               lam=lam)
    mol = build_molecule(atoms, r_angstrom, charge, two_s, policy, symmetry=False)
    from pyscf import scf
    ints = axial_integrals(mol, hcore_ao=scf.UHF(mol).sfx2c1e().get_hcore(), cholesky_tol=policy.cholesky_tol)
    dm0 = _axial_start_density(block, ints)
    # one unpaired electron: the axial UHF supplies the start; when it does not converge (PbO- pure-
    # Lambda UHF has no minimum) the Kramers-averaged GHF (axial_ghf_aoc) is the reference
    doublet = two_s == 1
    if doublet:
        from .axial.scf import axial_uhf
        uhf, solver = axial_uhf(ints, occupation, dm0), "DIIS_START_ONLY"
    else:
        uhf, solver = _axial_uhf_with_rescue(ints, occupation, dm0)
    out.update(axial_uhf_hartree=float(uhf.e_tot), axial_uhf_converged=bool(uhf.converged), s2=float(uhf.s2),
               axial_uhf_solver=solver)
    if not uhf.converged and not doublet:
        return {**out, "status": "AXIAL_UHF_NOT_CONVERGED"}
    if not -1.0e-3 <= uhf.e_tot - block.e_tot <= policy.state_identity_tolerance_hartree:
        return {**out, "status": "AXIAL_STATE_DIFFERS_FROM_BLOCK_STATE"}
    if flip is None:
        flip = lowest_omega_flip(occupation, lam, two_s)
        if flip is None:
            return {**out, "status": "LOWEST_OMEGA_NOT_A_SINGLE_DETERMINANT"}
    out["flip"] = bool(flip)
    t1 = time.time()
    h2 = x2camf_hcore(mol, policy.flavor)
    u = ints.transform
    n = u.shape[0]
    ug = np.zeros((2 * n, 2 * n), complex)
    ug[:n, :n] = ug[n:, n:] = u
    hax = ug.conj().T @ h2 @ ug
    two_omega_ao = np.concatenate([2 * ints.m + 1, 2 * ints.m - 1])
    off = two_omega_ao[:, None] != two_omega_ao[None, :]
    scale = np.abs(hax.real).max()
    noise = max(float(np.abs(hax.imag).max()), float(np.abs(hax.real[off]).max(initial=0.0)))
    out["hcore_axial_noise_relative"] = noise / scale
    if noise > HCORE_NOISE_RELATIVE * scale:
        return {**out, "status": "X2CAMF_HCORE_NOT_REAL_OR_NOT_OMEGA_CONSERVING"}
    h_so = np.where(off, 0.0, 0.5 * (hax.real + hax.real.T))
    hsf = 0.5 * (h_so[:n, :n] + h_so[n:, n:])
    h_sf = np.block([[hsf, np.zeros((n, n))], [np.zeros((n, n)), hsf]])
    out["hcore_seconds"] = time.time() - t1
    start, two_omega = spinor_start(uhf, flip)
    out["omega_twice"] = int(sum(two_omega))

    def run(reference: str) -> str | None:
        """sf and so GHF + GCCSD(T) with one reference type; a failure status or None."""
        open_col = open_spinor(ints, start) if reference == "KRAMERS_AVERAGED_GHF" else None
        for label, h in (("sf", h_sf), ("so", h_so)):
            t2 = time.time()
            if open_col is not None:
                g = axial_ghf_aoc(ints, h, start, open_col)
            else:
                g = axial_ghf(ints, h, start, follow=list(range(start.shape[1])), level_shift=0.1)
            if not g.converged:
                out[f"ghf_{label}_grad"] = g.grad
                return f"GHF_{label.upper()}_NOT_CONVERGED"
            rec = {"hf": float(g.e_tot), "ghf_cycles": g.cycles, "ghf_converged_by": g.converged_by}
            if with_cc:
                try:
                    g, nfz, counts = frozen_core_spinors(mol, ints, g, out.get("frozen_core_orbitals"))
                    out["frozen_core_orbitals"] = counts
                except ValueError as exc:
                    return f"FROZEN_CORE_UNDEFINED: {exc}"
                g = ghf_semicanonical(ints, h, g, nfz)
                try:
                    c = ghf_cc(ints, h, g, nfz, virtual_cutoff=policy.virtual_cutoff_hartree,
                               max_memory_gb=policy.max_memory_gb)
                except CCNotConverged as exc:
                    return f"GCCSD_{label.upper()}_NOT_CONVERGED: {exc}"
                rec.update({"ccsd": float(g.e_tot + c["ccsd"]), "ccsd(t)": float(g.e_tot + c["ccsd(t)"]),
                            "n_frozen_spinors": nfz, "n_virtual": c["n_virtual"], "max_t1": c["max_t1"]})
            rec["seconds"] = time.time() - t2
            out[label] = rec
            if verbose:
                print(f"[2c-SO] {reference} {label}: {rec}", flush=True)
        return None

    # the GHF of the high-spin UHF determinant first; one unpaired electron whose GHF does not converge
    # (PbO- 2Pi: no pure-Lambda minimum, DIIS circles) -> Kramers-averaged GHF for both Hamiltonians
    references = ["GHF"] if not doublet else (["GHF", "KRAMERS_AVERAGED_GHF"] if uhf.converged
                                              else ["KRAMERS_AVERAGED_GHF"])
    if reference is not None:
        references = [reference]
    failure = None
    for reference in references:
        out["reference"] = reference
        failure = run(reference)
        if failure is None or not failure.startswith("GHF_"):
            break
    if failure is not None:
        return {**out, "status": failure}
    keys = [k for k in ("hf", "ccsd", "ccsd(t)") if k in out["so"]]
    out["delta_so_hartree"] = {k: out["so"][k] - out["sf"][k] for k in keys}
    out["delta_so_ev"] = {k: v * HARTREE_TO_EV for k, v in out["delta_so_hartree"].items()}
    out["status"] = "COMPLETED"
    out["seconds"] = time.time() - t0
    return out
