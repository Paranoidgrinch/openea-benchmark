"""Route A CCSD(T) on irrep blocks (symcc_engine) against PySCF on the same reference.

Every case: same SCF object, same frozen core; CCSD and (T) within 1e-7 Eh (Cholesky 1e-6,
convergence 1e-9), the amplitude diagnostics equal.
"""
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from openea_benchmark.symcc_engine import symcc_ccsd_t, symcc_point_memory_mb

TOL = 1e-7


def _pyscf(mf, frozen):
    from pyscf import cc
    mycc = cc.CCSD(mf)
    mycc.frozen = frozen
    mycc.conv_tol, mycc.conv_tol_normt = 1e-10, 1e-8
    mycc.verbose = 0
    e, t1, t2 = mycc.kernel()
    assert mycc.converged
    return e, float(mycc.ccsd_t()), t1, t2


def _compare(mf, frozen):
    e, et, t1, t2 = _pyscf(mf, frozen)
    r = symcc_ccsd_t(mf, frozen, conv=1e-9)
    assert r.converged
    assert r.correlation == pytest.approx(e, abs=TOL)
    assert r.triples == pytest.approx(et, abs=TOL)
    return r, t1, t2


def _mol(atom, basis, spin=0, charge=0, **kw):
    from pyscf import gto
    return gto.M(atom=atom, basis=basis, spin=spin, charge=charge, symmetry=True, verbose=0, **kw)


def test_closed_shell_rhf_c2v_frozen_core():
    from pyscf import scf
    mf = scf.RHF(_mol("O 0 0 0; H 0 0 0.97", "aug-cc-pvdz", charge=-1)).run(conv_tol=1e-11)
    r, t1, t2 = _compare(mf, 1)
    # spatial amplitudes: alpha T1 is PySCF's RCCSD T1, the ab block its T2 (orbital order differs)
    assert np.linalg.norm(r.t1[0]) == pytest.approx(np.linalg.norm(t1), abs=1e-6)
    assert np.abs(r.t2[1]).max() == pytest.approx(np.abs(t2).max(), abs=1e-6)


def test_open_shell_uhf_c2v():
    from pyscf import scf
    mf = scf.UHF(_mol("O 0 0 0; H 0 0 0.97", "aug-cc-pvdz", spin=1)).run(conv_tol=1e-11)
    r, t1, t2 = _compare(mf, 1)
    for mine, ref in zip(r.t1, t1):
        assert np.linalg.norm(mine) == pytest.approx(np.linalg.norm(ref), abs=1e-6)
    for mine, ref in zip(r.t2, t2):
        assert np.abs(mine).max() == pytest.approx(np.abs(ref).max(), abs=1e-6)


def test_semicanonical_rohf_reference_with_nonzero_fov():
    """Route A's open-shell reference: ROHF -> UHF -> canonicalized occupied/virtual blocks;
    the occupied-virtual Fock block is not zero and enters the CC equations."""
    from pyscf import scf
    rohf = scf.ROHF(_mol("C 0 0 0; N 0 0 1.17", "cc-pvdz", spin=1)).run(conv_tol=1e-11)
    mf = rohf.to_uhf()
    mf.mo_energy, mf.mo_coeff = mf.canonicalize(mf.mo_coeff, mf.mo_occ)
    fa = mf.mo_coeff[0].T @ mf.get_fock()[0] @ mf.mo_coeff[0]
    na = int(mf.mo_occ[0].sum())
    assert np.abs(fa[:na, na:]).max() > 1e-4
    _compare(mf, 2)


@pytest.mark.parametrize("group", ["Dooh", "D2h"])
def test_homonuclear_triplet_linear_group_and_d2h(group):
    """Dooh (PySCF's symmetry=True for a homonuclear diatomic): irrep ids mod 10 are the D2h
    ids (pi_g, delta, ... combine by XOR only after the map); D2h given explicitly."""
    from pyscf import gto, scf
    mol = gto.M(atom="O 0 0 0; O 0 0 1.21", basis="cc-pvdz", spin=2, symmetry=True if group == "Dooh" else "D2h",
                verbose=0)
    assert mol.groupname == group
    mf = scf.UHF(mol).run(conv_tol=1e-11)
    _compare(mf, 2)


def test_ecp_element():
    """def2 ECP on I: the ECP is a one-electron term (in the Fock matrix), Cholesky over the
    valence AO basis only."""
    from pyscf import scf
    mf = scf.RHF(_mol("H 0 0 0; I 0 0 1.61", "def2-svp")).run(conv_tol=1e-11)
    _compare(mf, 9)        # I 4s4p4d (the ECP valence below 5s5p) frozen


def test_sfx2c_hamiltonian():
    from pyscf import scf
    mf = scf.RHF(_mol("H 0 0 0; Br 0 0 1.41", "cc-pvdz")).sfx2c1e().run(conv_tol=1e-11)
    _compare(mf, 14)       # Br [Ar]3d10, Route A's Ga-Kr frozen core


def test_memory_estimate_covers_the_measured_aug_cc_pvqz_point():
    est = symcc_point_memory_mb(nao=220, ncorr_occ=7, group_order=4)
    assert 0.95 * 9660 < est < 1.4 * 9660


def test_stage3_point_engines_agree_end_to_end(tmp_path, monkeypatch):
    """The same Stage-3 request (OH X 2Pi, seed-continuous ROHF, frozen core) through the
    point body with OPENEA_CC_ENGINE=PYSCF and =SYMCC: equal energies and diagnostics."""
    sys.path.insert(0, str(Path(__file__).parent))
    from test_reference_branches_v1 import request as base
    from test_scf_rescue_v1 import PI, _oh_seed
    import openea_benchmark.adaptive.stage3_execution as ex
    chk = _oh_seed(tmp_path, PI, "pi")
    req = replace(base(0, 0.97, job="X"), atoms=("O", "H"), system="OH", charge=0, spin_2s=1, scf_reference="ROHF",
                  basis="aug-cc-pvdz", basis_by_element=None, point_group="C2v",
                  irrep_nelec={k: list(v) for k, v in PI.items()}, source_checkpoint_path=chk,
                  reference_branch=ex.SEED_CONTINUOUS_BRANCH)
    settings = ex.Stage3ExecutionSettings(frozen_core=True, checkpoint_project=True, verbose=0, cc_conv_tol=1e-9)
    out = {}
    for engine in ("PYSCF", "SYMCC"):
        monkeypatch.setenv("OPENEA_CC_ENGINE", engine)
        out[engine] = ex._run_stage3_point_pyscf_body(req, settings)
        assert out[engine].status is ex.PointExecutionStatus.COMPLETED, out[engine]
    p, s = out["PYSCF"], out["SYMCC"]
    assert s.cc_class == "SYMCC_IRREP_BLOCKS" and p.cc_class != s.cc_class
    assert s.ccsd_correlation_hartree == pytest.approx(p.ccsd_correlation_hartree, abs=TOL)
    assert s.triples_correction_hartree == pytest.approx(p.triples_correction_hartree, abs=TOL)
    assert s.ccsd_t_total_hartree == pytest.approx(p.ccsd_t_total_hartree, abs=2 * TOL)
    assert s.t1_diagnostic == pytest.approx(p.t1_diagnostic, abs=1e-6)
    assert s.max_abs_t2_amplitude == pytest.approx(p.max_abs_t2_amplitude, abs=1e-6)
    assert s.t1_diagnostic_definition == p.t1_diagnostic_definition


def test_default_engine_is_pyscf(monkeypatch):
    from openea_benchmark.symcc_engine import cc_engine
    monkeypatch.delenv("OPENEA_CC_ENGINE", raising=False)
    assert cc_engine() == "PYSCF"


def test_memory_budget_follows_the_engine(monkeypatch):
    """The memory gate reserves the symcc estimate under OPENEA_CC_ENGINE=SYMCC (VO
    aug-cc-pVQZ C2v: 9.7 GB measured), PySCF's blockwise estimate otherwise (17.1 GB measured)."""
    sys.path.insert(0, str(Path(__file__).parent))
    from test_reference_branches_v1 import request as base
    import openea_benchmark.adaptive.stage3_execution as ex
    req = replace(base(0, 1.59, job="X"), atoms=("V", "O"), system="VO", charge=0, spin_2s=3, scf_reference="ROHF",
                  basis="aug-cc-pvqz", basis_by_element=None, point_group="C2v",
                  irrep_nelec={"A1": [8, 7], "A2": [0, 0], "B1": [3, 3], "B2": [3, 1]})
    settings = ex.Stage3ExecutionSettings(frozen_core=True, max_memory_mb=400000)
    monkeypatch.setenv("OPENEA_POINT_MEMORY_CAP_MB", "400000")
    monkeypatch.setenv("OPENEA_POINT_MEMORY_ADAPTIVE", "0")
    monkeypatch.setenv("OPENEA_CC_ENGINE", "PYSCF")
    dense = ex.point_memory_budget_mb(req, settings)
    monkeypatch.setenv("OPENEA_CC_ENGINE", "SYMCC")
    blocked = ex.point_memory_budget_mb(req, settings)
    assert blocked < 0.8 * dense and 0.95 * 9660 < blocked < 1.5 * 9660 and 0.8 * 17100 < dense < 1.6 * 17100


def test_symcc_failure_falls_back_to_the_pyscf_solver(tmp_path, monkeypatch):
    """A symcc CCSD that does not converge (verify_v1 NiO 3Sigma- def2-TZVPPD diverged; a shifted
    retry found a spurious root) hands the point to the PySCF solver at once: same energies as
    the PySCF engine, a warning in the record, the SCF's AO integrals rebuilt for PySCF's
    blockwise path."""
    sys.path.insert(0, str(Path(__file__).parent))
    from test_reference_branches_v1 import request as base
    from test_scf_rescue_v1 import PI, _oh_seed
    import openea_benchmark.adaptive.stage3_execution as ex
    import openea_benchmark.symcc_engine as se
    chk = _oh_seed(tmp_path, PI, "pi")
    req = replace(base(0, 0.97, job="X"), atoms=("O", "H"), system="OH", charge=0, spin_2s=1, scf_reference="ROHF",
                  basis="aug-cc-pvdz", basis_by_element=None, point_group="C2v",
                  irrep_nelec={k: list(v) for k, v in PI.items()}, source_checkpoint_path=chk,
                  reference_branch=ex.SEED_CONTINUOUS_BRANCH)
    settings = ex.Stage3ExecutionSettings(frozen_core=True, checkpoint_project=True, verbose=0, cc_conv_tol=1e-9)
    monkeypatch.setenv("OPENEA_CC_ENGINE", "PYSCF")
    ref = ex._run_stage3_point_pyscf_body(req, settings)
    calls = []

    def diverging(solve, H, conv, max_iter, diis_size, shift):
        calls.append(shift)
        return {"correlation": float("nan"), "converged": False, "iterations": max_iter, "amplitudes": None}
    monkeypatch.setattr(se, "_solve_guarded", diverging)
    monkeypatch.setenv("OPENEA_CC_ENGINE", "SYMCC")
    res = ex._run_stage3_point_pyscf_body(req, settings)
    assert calls == [0.0]
    assert res.status is ex.PointExecutionStatus.COMPLETED and res.cc_class != se.ENGINE_LABEL
    assert ex.SYMCC_FALLBACK_WARNING in res.reference_warnings
    assert res.ccsd_t_total_hartree == pytest.approx(ref.ccsd_t_total_hartree, abs=1e-9)
