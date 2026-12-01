"""SOSCF rescue of the Stage-3 SCF, also inside internal-stability following (NO- QZVPPD, 2026-10-12)."""
from types import SimpleNamespace

from openea_benchmark.adaptive.stage3_execution import Stage3ExecutionSettings, _scf_kernel_with_rescue


class FakeSCF:
    def __init__(self, diis_converges, soscf_converges):
        self.diis_converges, self.soscf_converges = diis_converges, soscf_converges
        self.converged, self.e_tot, self.mo_coeff, self.mo_occ, self.mo_energy = False, -1.0, "c", "o", "e"
        self.soscf_starts = []

    def kernel(self, dm0=None):
        self.converged = self.diis_converges

    def newton(self):
        outer = self

        class Newton(SimpleNamespace):
            def kernel(self, mo_coeff, mo_occ):
                outer.soscf_starts.append(mo_coeff)
                self.converged = outer.soscf_converges
                self.mo_coeff, self.mo_occ, self.mo_energy, self.e_tot = "c2", "o2", "e2", -2.0

        return Newton()


def test_converged_diis_needs_no_rescue():
    mf = FakeSCF(True, True)
    assert _scf_kernel_with_rescue(mf, None, Stage3ExecutionSettings()) is False
    assert mf.soscf_starts == [] and mf.e_tot == -1.0


def test_stalled_diis_is_finished_by_soscf_from_its_last_orbitals():
    mf = FakeSCF(False, True)
    assert _scf_kernel_with_rescue(mf, None, Stage3ExecutionSettings()) is True
    assert mf.soscf_starts == ["c"] and mf.converged and (mf.mo_coeff, mf.e_tot) == ("c2", -2.0)


def test_failed_rescue_leaves_scf_unconverged():
    mf = FakeSCF(False, False)
    assert _scf_kernel_with_rescue(mf, None, Stage3ExecutionSettings()) is False
    assert not mf.converged and mf.e_tot == -1.0


def test_following_step_on_real_molecule_uses_rescue_path():
    """O2- like open shell: following with rescue ends converged and internally stable."""
    from pyscf import gto, scf

    mol = gto.M(atom="O 0 0 0; O 0 0 1.35", basis="aug-cc-pvdz", charge=-1, spin=1, verbose=0)
    mf = scf.ROHF(mol)
    mf.max_cycle = 3  # force a DIIS stall so every step needs the rescue
    settings = Stage3ExecutionSettings()
    _scf_kernel_with_rescue(mf, None, settings)
    for _ in range(3):
        mo, _, stable, _ = mf.stability(internal=True, external=False, return_status=True)
        if stable and mf.converged:
            break
        _scf_kernel_with_rescue(mf, mf.make_rdm1(mo, mf.mo_occ), settings)
    assert mf.converged and stable


def test_seed_branch_is_never_rescued_onto_another_branch():
    mf = FakeSCF(False, True)
    assert _scf_kernel_with_rescue(mf, None, Stage3ExecutionSettings(), allow_rescue=False) is False
    assert mf.soscf_starts == [] and not mf.converged


def _oh_seed(tmp_path, occupation, name):
    """ROHF OH checkpoint (6-31G, C2v) with the given irrep occupation."""
    from pyscf import gto, scf
    mol = gto.M(atom="O 0 0 0; H 0 0 0.97", basis="6-31g", spin=1, symmetry="C2v", verbose=0)
    mf = scf.ROHF(mol)
    mf.irrep_nelec = occupation
    mf.chkfile = str(tmp_path / f"{name}.chk")
    mf.kernel()
    assert mf.converged
    return mf.chkfile


PI = {"A1": (3, 3), "B1": (1, 1), "B2": (1, 0)}       # X 2Pi: 3sigma2 1pi3
SIGMA = {"A1": (3, 2), "B1": (1, 1), "B2": (1, 1)}    # 2Sigma+: 3sigma1 1pi4


def _target(occupation):
    from pyscf import gto, scf
    mol = gto.M(atom="O 0 0 0; H 0 0 0.97", basis="aug-cc-pvdz", spin=1, symmetry="C2v", verbose=0)
    mf = scf.ROHF(mol)
    mf.irrep_nelec = occupation
    mf.conv_tol, mf.conv_tol_grad, mf.max_cycle = 1e-10, 1e-7, 100
    return mol, mf


def test_seed_branch_level_shift_rescue_converges_on_the_seed_branch(tmp_path):
    """Seed-continuous rescue (V4): level-shifted DIIS from the projected seed density."""
    from pyscf import scf
    from openea_benchmark.adaptive.stage3_execution import _seed_branch_level_shift_rescue
    chk = _oh_seed(tmp_path, PI, "pi")
    mol, plain = _target(PI)
    plain.kernel(dm0=scf.rohf.init_guess_by_chkfile(mol, chk, project=True))
    mol, mf = _target(PI)
    ok, overlap = _seed_branch_level_shift_rescue(mf, mol, scf.rohf.init_guess_by_chkfile(mol, chk, project=True), chk)
    assert ok and mf.converged and overlap > 0.99 and mf.level_shift == 0.0
    assert abs(mf.e_tot - plain.e_tot) < 1e-8


def test_seed_branch_level_shift_rescue_rejects_another_branch(tmp_path):
    """A seed of another occupation (2Sigma+ seed, 2Pi block): the result does not span the
    seed's occupied space, so it is not accepted as the seed branch."""
    from pyscf import scf
    from openea_benchmark.adaptive.stage3_execution import _seed_branch_level_shift_rescue
    chk = _oh_seed(tmp_path, SIGMA, "sigma")
    mol, mf = _target(PI)
    ok, overlap = _seed_branch_level_shift_rescue(mf, mol, scf.rohf.init_guess_by_chkfile(mol, chk, project=True), chk)
    assert not ok and not mf.converged and overlap is not None and overlap < 0.95


def test_seed_branch_point_records_the_level_shift_rescue(tmp_path, monkeypatch):
    """End to end through the point body: a seed-continuous point whose DIIS fails is
    converged by the level-shift rescue, recorded as a warning, and correlated."""
    import sys
    from dataclasses import replace
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).parent))
    from test_reference_branches_v1 import request as base
    import openea_benchmark.adaptive.stage3_execution as ex
    chk = _oh_seed(tmp_path, PI, "pi")
    req = replace(base(0, 0.97, job="X"), atoms=("O", "H"), system="OH", charge=0, spin_2s=1, scf_reference="ROHF",
                  basis="aug-cc-pvdz", basis_by_element=None, point_group="C2v",
                  irrep_nelec={k: list(v) for k, v in PI.items()}, source_checkpoint_path=chk,
                  reference_branch=ex.SEED_CONTINUOUS_BRANCH)

    def stalled(mf, dm0, settings, allow_rescue=True):
        mf.converged = False
        return False
    monkeypatch.setattr(ex, "_scf_kernel_with_rescue", stalled)
    res = ex._run_stage3_point_pyscf_body(req, ex.Stage3ExecutionSettings(frozen_core=True, checkpoint_project=True,
                                                                         verbose=0))
    assert res.status is ex.PointExecutionStatus.COMPLETED, res
    assert ex.SCF_LEVEL_SHIFT_RESCUE_WARNING in res.reference_warnings
