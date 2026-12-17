"""Building block B3: CCSD(T) on HF and on PW91 KS orbitals; the EA difference widens EA_0."""
from types import SimpleNamespace

import pytest

from openea_benchmark import reference_orbitals_stage as ros
from openea_benchmark.reference_orbitals_stage import (ReferenceOrbitalPolicy, apply_reference_orbitals, applies,
                                                       run_reference_orbital_stage)


def test_applies_to_molecules_with_a_d_metal():
    assert applies(("Fe", "O")) and applies(("Pt", "O")) and applies(("O", "Sc"))
    assert not applies(("C", "N")) and not applies(("Th", "F")) and not applies(("Bi", "Bi"))


def test_hf_path_is_stage3_ccsd_t_and_pw91_lowers_t1():
    """CN (cc-pVDZ): the HF determinant gives exactly the semicanonical ROHF-UCCSD(T) of Stage 3;
    on the PW91 determinant T1 drops (0.081 -> 0.031) and CCSD(T) moves by ~1 mEh."""
    from pyscf import gto, scf
    from openea_benchmark.post_ccsd_t_stage import PostCCSDTStagePolicy, semicanonical_ccsd_t
    pol = ReferenceOrbitalPolicy(max_memory_mb=4000)
    mol = gto.M(atom="C 0 0 0; N 0 0 1.17", basis="cc-pvdz", spin=1, symmetry="C2v", verbose=0)
    hf = scf.ROHF(mol).run(conv_tol=1e-10)
    a = ros.ccsd_t_on_determinant(mol, hf.mo_coeff, hf.mo_occ, 2, pol)
    ref = semicanonical_ccsd_t(hf, 2, PostCCSDTStagePolicy(max_memory_mb=4000))
    assert a["e_ccsd_t_hartree"] - hf.e_tot == pytest.approx(ref[1], abs=1e-7)
    ks = ros.ks_determinant(hf, pol)
    b = ros.ccsd_t_on_determinant(mol, ks.mo_coeff, ks.mo_occ, 2, pol)
    assert b["e_reference_hartree"] > a["e_reference_hartree"]          # HF energy of the KS determinant
    assert b["t1_diagnostic"] < 0.5 * a["t1_diagnostic"]
    assert abs(b["e_ccsd_t_hartree"] - a["e_ccsd_t_hartree"]) < 5e-3


@pytest.mark.parametrize("spin", [0, 2])
def test_two_electron_ccsd_does_not_depend_on_the_reference(spin):
    """H2 (cc-pVDZ): CCSD is exact for two electrons, so the non-Brillouin (f_ov) terms of the
    KS determinant must give the same energy as the HF determinant (singlet and triplet)."""
    from pyscf import gto, scf
    pol = ReferenceOrbitalPolicy(max_memory_mb=2000)
    mol = gto.M(atom="H 0 0 0; H 0 0 1.4", basis="cc-pvdz", spin=spin, symmetry="D2h", verbose=0)
    hf = (scf.ROHF(mol) if spin else scf.RHF(mol)).run(conv_tol=1e-11)
    ks = ros.ks_determinant(hf, pol)
    a = ros.ccsd_t_on_determinant(mol, hf.mo_coeff, hf.mo_occ, 0, pol)
    b = ros.ccsd_t_on_determinant(mol, ks.mo_coeff, ks.mo_occ, 0, pol)
    assert b["e_reference_hartree"] > a["e_reference_hartree"] + 1e-4
    assert b["e_ccsd_hartree"] == pytest.approx(a["e_ccsd_hartree"], abs=1e-7)


def _specs():
    mk = lambda role, q: SimpleNamespace(role=role, system="FeO", atoms=("Fe", "O"), charge=q,  # noqa: E731
                                         spin_2s=4 + abs(q), state_id=role, r_angstrom=1.6)
    return {"neutral": mk("neutral", 0), "anion": mk("anion", -1)}


def test_stage_delta_and_failure(tmp_path, monkeypatch):
    import openea_benchmark.core_valence_stage as cvs
    import openea_benchmark.post_ccsd_t_stage as pcs
    monkeypatch.setattr(cvs, "selected_state_specs", lambda *a, **k: _specs())
    monkeypatch.setattr(pcs, "ccsd_t_point_memory_mb", lambda *a, **k: 100.0)
    ea = {"status": "ELECTRONIC_EA_EVALUATED", "basis": "def2-TZVPPD"}
    e = {"neutral": {"hf": -1.00, "ks": -1.01}, "anion": {"hf": -1.05, "ks": -1.0575}}

    def fake(spec, basis, policy, path):
        return {"role": spec.role, "status": "COMPLETED",
                "hf": {"e_ccsd_t_hartree": e[spec.role]["hf"], "t1_diagnostic": 0.05},
                "ks": {"e_ccsd_t_hartree": e[spec.role]["ks"], "t1_diagnostic": 0.02}}

    res = run_reference_orbital_stage(electronic_ea=ea, requests=[], point_records={}, refinement_dir=tmp_path,
                                      output_dir=tmp_path, point_fn=fake)
    assert res["status"] == "CLEARED"
    assert res["delta_reference_ev"] == pytest.approx(-0.0025 * 27.211386245988)
    assert (tmp_path / "reference_orbitals.json").is_file()

    def broken(spec, basis, policy, path):
        return {"role": spec.role, "status": "FAILED", "error": "RuntimeError: PW91 KS determinant not converged"}

    res = run_reference_orbital_stage(electronic_ea=ea, requests=[], point_records={}, refinement_dir=tmp_path,
                                      output_dir=tmp_path, point_fn=broken)
    assert res["status"] == "EXECUTION_BLOCKED"
    monkeypatch.setattr(cvs, "selected_state_specs",
                        lambda *a, **k: {r: SimpleNamespace(**{**vars(s), "atoms": ("C", "N")})
                                         for r, s in _specs().items()})
    res = run_reference_orbital_stage(electronic_ea=ea, requests=[], point_records={}, refinement_dir=tmp_path,
                                      output_dir=tmp_path, point_fn=fake)
    assert res["status"] == "NOT_APPLICABLE"


def test_apply_widens_and_blocks():
    adiabatic = {"ea0_ev": 1.50, "ea0_lower_ev": 1.45, "ea0_upper_ev": 1.55, "status": "CLEARED",
                 "anion_vibrational_binding": "BOUND"}
    out = apply_reference_orbitals(adiabatic, {"status": "CLEARED", "bound_ev": 0.04, "delta_reference_ev": -0.04})
    assert out["ea0_ev"] == 1.50 and out["status"] == "CLEARED"
    assert out["ea0_lower_ev"] == pytest.approx(1.41) and out["ea0_upper_ev"] == pytest.approx(1.59)
    near = {**adiabatic, "ea0_ev": 0.02, "ea0_lower_ev": 0.01, "ea0_upper_ev": 0.03}
    out = apply_reference_orbitals(near, {"status": "CLEARED", "bound_ev": 0.05, "delta_reference_ev": 0.05})
    assert out["status"] == "NEED_MORE_EVIDENCE_BINDING_UNDETERMINED"
    out = apply_reference_orbitals(adiabatic, {"status": "EXECUTION_BLOCKED", "reason": "anion: KS"})
    assert out["status"] == "NEED_MORE_EVIDENCE_REFERENCE_ORBITALS"
    assert apply_reference_orbitals(adiabatic, {"status": "NOT_APPLICABLE"})["status"] == "CLEARED"
