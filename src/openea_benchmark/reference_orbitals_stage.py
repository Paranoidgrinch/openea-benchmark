"""Reference-orbital sensitivity of CCSD(T) for d-metal molecules (building block B3).

Route A's CCSD(T) is built on the (RO)HF determinant of each state.  For 3d diatomics with
a large T1 the HF orbitals are a poor reference and CCSD(T) depends on them; Kohn-Sham
orbitals of a pure functional (PW91) or Brueckner orbitals fix most of it (Fang et al.,
JCTC 12, 3583 (2016); JCTC 13, 1057 (2017): T1 with HF vs PW91 orbitals CrH 0.130 -> 0.023,
VO 0.048 -> 0.020; closed shells barely change).

This layer computes, for the selected neutral and anion of a molecule with a d metal, at the
state's Stage-3 equilibrium distance and in the Stage-3 basis, CCSD(T) twice:

* on the symmetry-block (RO)HF reference, seeded from the state's high-level checkpoint
  (the determinant Stage 3 used);
* on the (RO)KS PW91 determinant of the same irrep occupation, seeded from that HF density.

Both use the same frozen core and the same CC code: the determinant's orbitals are put into
an (U)HF object, the occupied and virtual blocks are canonicalized with the HF Fock matrix
of that determinant (semicanonical for an open shell), and PySCF's CCSD / (T) include the
non-Brillouin f_ov terms of a non-HF reference.

    delta_ref = EA[CCSD(T) @ PW91] - EA[CCSD(T) @ HF]

The central EA stays the HF-based one (CBS and every correction layer use it); |delta_ref|
widens the EA_0 interval on both sides.  A failed KS or CC point blocks the verdict
(NEED_MORE_EVIDENCE_REFERENCE_ORBITALS): the reference question stays open.
"""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

from .electronic_ea_stage import HARTREE_TO_EV, _save_json


@dataclass(frozen=True)
class ReferenceOrbitalPolicy:
    xc: str = "PW91,PW91"
    max_memory_mb: int = 48000
    scf_conv_tol: float = 1.0e-9
    cc_convergence: float = 1.0e-8
    cc_max_iterations: int = 200
    revision: int = 1


def applies(atoms: Sequence[str]) -> bool:
    """A molecule with a d metal (Sc-Zn, Y-Cd, Hf-Hg): the A_TM class of building block B3."""
    from .tm_screen import d_row
    return any(d_row(el) is not None for el in atoms)


def ks_determinant(mf_hf: Any, policy: ReferenceOrbitalPolicy):
    """(RO)KS of the same molecule, irrep occupation and spin as ``mf_hf``, from its density."""
    from pyscf import dft
    from .heavy_elements import apply_hamiltonian
    from .post_ccsd_t_stage import _kernel_with_soscf_rescue
    mol = mf_hf.mol
    ks = apply_hamiltonian(dft.ROKS(mol) if mol.spin > 0 else dft.RKS(mol))
    ks.xc = policy.xc
    if getattr(mf_hf, "irrep_nelec", None):
        ks.irrep_nelec = dict(mf_hf.irrep_nelec)
    ks.conv_tol, ks.max_cycle, ks.max_memory = policy.scf_conv_tol, 200, policy.max_memory_mb
    _kernel_with_soscf_rescue(ks, mf_hf.make_rdm1(), policy.scf_conv_tol)
    if not ks.converged:
        raise RuntimeError(f"{policy.xc} KS determinant not converged")
    return ks


def ccsd_t_on_determinant(mol: Any, mo_coeff: np.ndarray, mo_occ: np.ndarray, nfrozen: int,
                          policy: ReferenceOrbitalPolicy) -> dict:
    """CCSD(T) on the determinant (mo_coeff, mo_occ) (restricted orbitals; ROHF/ROKS occupations
    0 / 1 / 2): HF energy of that determinant, CCSD and CCSD(T) with the HF Hamiltonian."""
    from pyscf import cc, scf
    from .adaptive.stage3_execution import _ccsd_eris_within_memory
    from .heavy_elements import apply_hamiltonian
    mo_occ = np.asarray(mo_occ)
    if mol.spin > 0:
        mf = apply_hamiltonian(scf.UHF(mol))
        occ = (np.asarray(mo_occ > 0, dtype=float), np.asarray(mo_occ > 1, dtype=float))
        coeff = np.array([mo_coeff, mo_coeff])
    else:
        mf = apply_hamiltonian(scf.RHF(mol))
        occ, coeff = mo_occ, np.asarray(mo_coeff)
    mf.max_memory = policy.max_memory_mb
    mf.mo_occ = np.asarray(occ)
    mf.mo_energy, mf.mo_coeff = mf.canonicalize(coeff, mf.mo_occ)
    dm = mf.make_rdm1(mf.mo_coeff, mf.mo_occ)
    mf.e_tot, mf.converged = float(mf.energy_tot(dm)), True
    mycc = cc.CCSD(mf)
    mycc.frozen = nfrozen
    mycc.conv_tol, mycc.max_cycle, mycc.max_memory = policy.cc_convergence, policy.cc_max_iterations, \
        policy.max_memory_mb
    eris = _ccsd_eris_within_memory(mycc)
    mycc.kernel(eris=eris)
    if not mycc.converged:
        raise RuntimeError("CCSD not converged")
    e_t = float(mycc.ccsd_t(eris=eris))
    t1 = mycc.t1
    t1_norm = (float(np.sqrt(sum(np.sum(np.asarray(x) ** 2) for x in t1)))
               if isinstance(t1, tuple) else float(np.linalg.norm(t1)))
    n_corr = int(sum(mol.nelec)) - 2 * int(nfrozen)
    return {"e_reference_hartree": float(mf.e_tot), "e_ccsd_hartree": float(mycc.e_tot),
            "e_ccsd_t_hartree": float(mycc.e_tot + e_t), "t1_diagnostic": t1_norm / np.sqrt(max(n_corr, 1))}


def state_point(spec: Any, basis: str, policy: ReferenceOrbitalPolicy) -> dict:
    """HF- and KS-based CCSD(T) of one selected state (symmetry block, Stage-3 seed)."""
    import time
    from pyscf import scf
    from .adaptive.stage3_execution import valence_frozen_core_orbitals
    from .heavy_elements import apply_hamiltonian
    from .post_ccsd_t_stage import _kernel_with_soscf_rescue, _mol
    t0 = time.time()
    open_shell = spec.spin_2s > 0
    mol = _mol(spec, basis, spec.point_group or False, policy.max_memory_mb)
    hf = apply_hamiltonian(scf.ROHF(mol) if open_shell else scf.RHF(mol))
    if spec.irrep_nelec is not None:
        hf.irrep_nelec = ({k: (int(v[0]), int(v[1])) for k, v in spec.irrep_nelec.items()} if open_shell
                          else {k: int(v[0]) + int(v[1]) for k, v in spec.irrep_nelec.items()})
    guess = scf.rohf.init_guess_by_chkfile if open_shell else scf.hf.init_guess_by_chkfile
    hf.conv_tol, hf.max_cycle, hf.max_memory = policy.scf_conv_tol, 200, policy.max_memory_mb
    _kernel_with_soscf_rescue(hf, guess(mol, spec.source_checkpoint_path, project=True), policy.scf_conv_tol)
    if not hf.converged:
        raise RuntimeError("symmetry-block HF reference not converged")
    nfz = valence_frozen_core_orbitals(mol)
    out = {"role": spec.role, "state_id": spec.state_id, "r_angstrom": float(spec.r_angstrom), "basis": basis,
           "nfrozen": int(nfz), "e_hf_hartree": float(hf.e_tot)}
    out["hf"] = ccsd_t_on_determinant(mol, hf.mo_coeff, hf.mo_occ, nfz, policy)
    ks = ks_determinant(hf, policy)
    out["e_ks_hartree"] = float(ks.e_tot)
    out["ks"] = ccsd_t_on_determinant(mol, ks.mo_coeff, ks.mo_occ, nfz, policy)
    out["seconds"] = time.time() - t0
    return out


def _signature(spec: Any, basis: str, policy: ReferenceOrbitalPolicy) -> str:
    return json.dumps({"state": spec.state_id, "r": round(float(spec.r_angstrom), 10), "basis": basis,
                       "seed": spec.source_checkpoint_path, "policy": asdict(policy)}, sort_keys=True)


def _run_point(spec: Any, basis: str, policy: ReferenceOrbitalPolicy, path: str) -> dict:
    out = Path(path)
    sig = _signature(spec, basis, policy)
    if out.is_file():
        cached = json.loads(out.read_text())
        if cached.get("signature") == sig and cached.get("status") == "COMPLETED":
            return cached
    record: dict[str, Any] = {"role": spec.role, "signature": sig}
    try:
        record.update(state_point(spec, basis, policy), status="COMPLETED")
    except Exception as exc:  # noqa: BLE001 - recorded; the stage blocks on it
        record.update(status="FAILED", error=f"{type(exc).__name__}: {exc}")
    _save_json(out, record)
    return record


def run_reference_orbital_stage(*, electronic_ea: Mapping[str, Any], requests: Sequence[Any],
                                point_records: Mapping[str, Mapping[str, Any]], refinement_dir: Path,
                                output_dir: Path, policy: ReferenceOrbitalPolicy = ReferenceOrbitalPolicy(),
                                point_fn=None) -> dict:
    from .core_valence_stage import selected_state_specs
    from .point_pool import run_parallel
    from .post_ccsd_t_stage import PostCCSDTStagePolicy, ccsd_t_point_memory_mb
    output_dir = Path(output_dir)
    record: dict[str, Any] = {"stage": "REFERENCE_ORBITALS", "policy": asdict(policy),
                              "validation_metadata_used_in_computation": False}

    def done(**fields) -> dict:
        record.update(fields)
        _save_json(output_dir / "reference_orbitals.json", record)
        return record

    if electronic_ea.get("status") != "ELECTRONIC_EA_EVALUATED":
        return done(status="NOT_ATTEMPTED", reason="single-basis electronic EA not evaluated")
    states = selected_state_specs(electronic_ea, requests, point_records, refinement_dir)
    if isinstance(states, str):
        return done(status="NOT_ATTEMPTED", reason=states)
    atoms = tuple(states["neutral"].atoms)
    if not applies(atoms):
        return done(status="NOT_APPLICABLE", reason="no d metal")
    basis = str(electronic_ea.get("basis") or "def2-TZVPPD")
    mem_policy = PostCCSDTStagePolicy(max_memory_mb=policy.max_memory_mb)
    jobs, reserves = [], []
    for role, spec in states.items():
        print(f"[REF-ORBITALS] {spec.system} {role} {basis} HF and {policy.xc} references", flush=True)
        jobs.append((spec, basis, policy, str(output_dir / "points" / f"{role}.json")))
        reserves.append(2.0 * ccsd_t_point_memory_mb(spec, basis, mem_policy))
    results = run_parallel(point_fn or _run_point, jobs, reserve_mb=reserves)
    record["points"] = [{k: v for k, v in r.items() if k != "signature"} for r in results]
    failed = [r for r in results if r.get("status") != "COMPLETED"]
    if failed:
        return done(status="EXECUTION_BLOCKED",
                    reason="; ".join(f"{r['role']}: {r.get('error')}" for r in failed))
    by = {r["role"]: r for r in results}

    def ea(kind: str) -> float:
        return (by["neutral"][kind]["e_ccsd_t_hartree"] - by["anion"][kind]["e_ccsd_t_hartree"]) * HARTREE_TO_EV

    ea_hf, ea_ks = ea("hf"), ea("ks")
    return done(status="CLEARED", basis=basis, ea_ccsd_t_hf_ev=ea_hf, ea_ccsd_t_ks_ev=ea_ks,
                delta_reference_ev=ea_ks - ea_hf, bound_ev=abs(ea_ks - ea_hf),
                t1={role: {"hf": by[role]["hf"]["t1_diagnostic"], "ks": by[role]["ks"]["t1_diagnostic"]}
                    for role in ("neutral", "anion")})


def apply_reference_orbitals(adiabatic: Mapping[str, Any] | None, stage: Mapping[str, Any] | None) -> dict | None:
    """EA_0 interval widened by |delta_ref|; a blocked layer blocks the verdict."""
    if adiabatic is None or stage is None:
        return None if adiabatic is None else dict(adiabatic)
    out = dict(adiabatic)
    status = stage.get("status")
    out["reference_orbitals_status"] = status
    if status in ("NOT_APPLICABLE", "NOT_ATTEMPTED") or adiabatic.get("ea0_ev") is None:
        return out
    if status != "CLEARED":
        out.update(status="NEED_MORE_EVIDENCE_REFERENCE_ORBITALS",
                   reason=f"CCSD(T) reference-orbital check failed: {stage.get('reason')}")
        return out
    from .mr_term_gap import SIGN_DECIDED_STATUSES
    from .vibrational_stage import binding_status
    bound = float(stage["bound_ev"])
    lower, upper = float(adiabatic["ea0_lower_ev"]) - bound, float(adiabatic["ea0_upper_ev"]) + bound
    out.update(ea0_lower_ev=lower, ea0_upper_ev=upper, reference_orbital_bound_ev=bound,
               delta_reference_ev=float(stage["delta_reference_ev"]))
    if out.get("status") in SIGN_DECIDED_STATUSES:
        binding, new_status = binding_status(lower, upper, out.get("anion_vibrational_binding"))
        out.update(status=new_status, binding=binding)
    return out
