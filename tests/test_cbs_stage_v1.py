"""Patch 39: automated frozen-core CBS layer (fake CCSD(T) backend)."""
import pytest
from dataclasses import replace

from openea_benchmark.adaptive.stage3_execution import PointExecutionStatus, Stage3ExecutionSettings, _empty_result
from openea_benchmark.attachment.component_resolved_cbs import PRIMARY_EXPONENTS
from openea_benchmark.cbs_stage import (CBSStagePolicy, PROJECTED_RETRY_SUFFIX, _even_tempered_extra_diffuse,
                                        element_basis, run_cbs_stage)

H = 1.0 / 27.211386245988
CBS = {"N": (-75.0, -0.40, -0.010), "A": (-75.02, -0.45, -0.012), "C": (-74.99, -0.41, -0.011)}


def request(job, charge, two_s):
    from test_reference_branches_v1 import request as base
    return replace(base(0, 1.0, job=job), atoms=("O", "H"), system="OH", charge=charge, spin_2s=two_s,
                   scf_reference="RHF" if two_s == 0 else "ROHF")


def backend(req, settings):
    assert settings.frozen_core and settings.checkpoint_project
    assert req.reference_branch == "SEED_CONTINUOUS"
    assert req.source_checkpoint_path.startswith("/hl/") or req.request_id.endswith(("__RESEED", PROJECTED_RETRY_SUFFIX))
    assert (settings.scf_start == "PROJECTED_SOSCF") == req.request_id.endswith(PROJECTED_RETRY_SUFFIX)
    daug_anion = req.job_id == "A" and req.basis.startswith("d-")
    if daug_anion and (FAIL_DAUG_FROM_TZ and "__" not in req.request_id.split("__CBS__")[1]
                       or DAUG_FAILS_ALWAYS):
        return _empty_result(req, PointExecutionStatus.SCF_NOT_CONVERGED, reference_warnings=())
    if daug_anion and DAUG_WRONG_SOLUTION_BY_DIIS and settings.scf_start == "DIIS":
        return _empty_result(req, PointExecutionStatus.COMPLETED, scf_energy_hartree=0.0, ccsd_t_total_hartree=0.0,
                             reference_warnings=(), high_level_checkpoint_path=f"/cbs/{req.request_id}")
    key = req.job_id[0]
    if "MRDIAG" in req.request_id:
        t1 = MR_T1.get(key, 0.01)
        return _empty_result(req, PointExecutionStatus.COMPLETED, ccsd_correlation_hartree=-0.4,
                             triples_correction_hartree=-0.01, t1_diagnostic=t1, t1_diagnostic_definition="fake",
                             max_abs_t2_amplitude=0.05, reference_warnings=())
    scf, corr, trip = CBS[key]
    x = 4 if "pvqz" in req.basis else 5
    # diffuse lowers the anion only; t-aug adds TAUG_EXTRA to the d-aug shift
    shift = (-DAUG_SHIFT if req.basis.startswith("d-") else -(DAUG_SHIFT + TAUG_EXTRA)
             if req.basis.startswith("t-") else 0.0)
    shift = shift if key == "A" else 0.0
    return _empty_result(req, PointExecutionStatus.COMPLETED,
                         scf_energy_hartree=scf + 0.01 * x ** -PRIMARY_EXPONENTS["scf"] + shift,
                         ccsd_correlation_hartree=corr + 0.1 * x ** -PRIMARY_EXPONENTS["ccsd_correlation"],
                         triples_correction_hartree=trip + 0.01 * x ** -PRIMARY_EXPONENTS["triples"],
                         ccsd_t_total_hartree=(scf + corr + trip + shift + 0.01 * x ** -PRIMARY_EXPONENTS["scf"]
                                               + 0.1 * x ** -PRIMARY_EXPONENTS["ccsd_correlation"]
                                               + 0.01 * x ** -PRIMARY_EXPONENTS["triples"]),
                         reference_warnings=(), high_level_checkpoint_path=f"/cbs/{req.request_id}")


FAIL_DAUG_FROM_TZ = False
DAUG_FAILS_ALWAYS = False
DAUG_WRONG_SOLUTION_BY_DIIS = False
MR_T1: dict = {}
DAUG_SHIFT = 0.0005
TAUG_EXTRA = 0.0


def ea_record(competitor_gap_ev, sensitivity=0.0):
    cand = lambda job, e, r: {"job_id": job, "equilibrium_status": "RESOLVED", "energy_central_hartree": e,
                              "r_central_angstrom": r, "branch_of": None}
    return {"status": "ELECTRONIC_EA_EVALUATED", "selected_neutral_job": "N", "selected_anion_job": "A",
            "reference_sensitivity_ev": sensitivity,
            "candidates": {"neutral": [cand("N", -75.4, 0.97), cand("C", -75.4 + competitor_gap_ev * H, 1.1)],
                           "anion": [cand("A", -75.48, 0.96)]}}


def run(tmp_path, gap, sensitivity=0.0):
    reqs = [request("N", 0, 1), request("C", 0, 1), request("A", -1, 0)]
    recs = {f"{j}-{i}": {"job_id": j, "status": "COMPLETED", "r_angstrom": r, "high_level_checkpoint_path": f"/hl/{j}{r}"}
            for j in "NCA" for i, r in enumerate((0.9, 1.0))}
    return run_cbs_stage(electronic_ea=ea_record(gap, sensitivity), requests=reqs, point_records=recs,
                         refinement_dir=tmp_path / "none", stage3_settings=Stage3ExecutionSettings(),
                         output_dir=tmp_path / "cbs", point_backend=backend)


def test_cbs_recovers_component_limits_and_diffuse_shift(tmp_path):
    res = run(tmp_path, gap=2.0)  # competitor outside the window: not computed
    assert res["status"] == "CLEARED"
    expected = (sum(CBS["N"]) - sum(CBS["A"])) / H + 0.0005 / H
    assert abs(res["ea_cbs_ev"] - expected) < 1e-6
    assert abs(res["cbs"]["diffuse_correction_ev"] - 0.0005 / H) < 1e-9
    assert res["competitor_ranking_at_cbs"] == []


def test_competitor_within_window_reranked_at_cbs(tmp_path):
    res = run(tmp_path, gap=0.3)
    (rank,) = res["competitor_ranking_at_cbs"]
    assert rank["job_id"] == "C" and abs(rank["gap_cbs_ev"] - (sum(CBS["C"]) - sum(CBS["N"])) / H) < 1e-6
    assert res["status"] == "UNRESOLVED_STATE_ORDER_AT_CBS"  # C is lower at CBS in this fake


def test_not_attempted_without_single_basis_ea(tmp_path):
    res = run_cbs_stage(electronic_ea={"status": "UNRESOLVED"}, requests=[], point_records={},
                        refinement_dir=tmp_path, stage3_settings=Stage3ExecutionSettings(), output_dir=tmp_path)
    assert res["status"] == "NOT_ATTEMPTED"


def test_basis_policy():
    assert element_basis("Cl", 4)[0] == "aug-cc-pv(q+d)z" and element_basis("O", 5)[0] == "aug-cc-pv5z"
    assert element_basis("O", 5, daug=True)[1] == "d-aug-cc-pv5z"
    assert element_basis("Al", 5, daug=True)[1].endswith("(EVEN_TEMPERED_CONSTRUCTED)")
    shells = [[0, [1.0, 1.0]], [0, [0.1, 1.0]], [2, [2.0, 1.0, 0.0], [0.5, 0.0, 1.0]]]
    added = _even_tempered_extra_diffuse(shells)[len(shells):]
    assert [(l, round(e, 12), c) for l, (e, c) in added] == [(0, 0.01, 1.0), (2, 0.125, 1.0)]


def test_failed_point_reseeded_from_previous_basis(tmp_path, monkeypatch):
    monkeypatch.setattr(__import__(__name__), "FAIL_DAUG_FROM_TZ", True)
    res = run(tmp_path, gap=2.0)
    assert res["status"] == "CLEARED"
    import json
    states = json.loads((tmp_path / "cbs" / "cbs.json").read_text())["states"]
    anion = next(s for s in states if s["job_id"] == "A")
    reseed = anion["points"]["d-aug-cc-pv5z"]["reseeded"]
    assert reseed["first_status"] == "SCF_NOT_CONVERGED"
    assert reseed["seed_checkpoint"] == "/cbs/A__CBS__aug-cc-pv5z"
    assert reseed["scf_start"] == "PROJECTED_SOSCF"  # d-aug contains aug: orbitals projected


def test_daug_scf_above_aug_is_recomputed_from_projected_orbitals(tmp_path, monkeypatch):
    # DIIS converges on a solution above the aug energy: impossible for the superset basis.
    monkeypatch.setattr(__import__(__name__), "DAUG_WRONG_SOLUTION_BY_DIIS", True)
    res = run(tmp_path, gap=2.0)
    assert res["status"] == "CLEARED"
    anion = next(s for s in res["states"] if s["job_id"] == "A")
    point = anion["points"]["d-aug-cc-pv5z"]
    assert point["reseeded"]["first_status"] == "COMPLETED" and point["reseeded"]["scf_start"] == "PROJECTED_SOSCF"
    assert point["status"] == "COMPLETED" and point["scf_energy_hartree"] < -75.0
    assert abs(res["cbs"]["diffuse_correction_ev"] - 0.0005 / H) < 1e-9


def test_missing_daug_widens_interval_instead_of_blocking(tmp_path, monkeypatch):
    monkeypatch.setattr(__import__(__name__), "DAUG_FAILS_ALWAYS", True)
    res = run(tmp_path, gap=2.0)
    assert res["status"] == "CLEARED"
    assert res["diffuse_check"]["status"] == "MISSING"
    assert res["diffuse_check"]["missing"] == ["anion:d-aug-cc-pv5z"]
    assert res["cbs"]["diffuse_correction_ev"] == 0.0
    residual = res["diffuse_check"]["residual_estimate_ev"]
    assert residual >= CBSStagePolicy().missing_diffuse_floor_ev
    assert res["cbs"]["diffuse_residual_estimate_ev"] == residual
    assert res["ea_cbs_upper_ev"] - res["ea_cbs_lower_ev"] >= 2 * residual


def test_error_results_are_not_cached(tmp_path):
    from openea_benchmark.electronic_ea_stage import cached_point_runner
    calls = []

    def flaky(req, settings):
        calls.append(req.request_id)
        status = PointExecutionStatus.ERROR if len(calls) == 1 else PointExecutionStatus.COMPLETED
        return _empty_result(req, status, reference_warnings=())

    runner = cached_point_runner(tmp_path, "sig", flaky)
    req = request("A", -1, 0)
    assert runner(req, Stage3ExecutionSettings()).status is PointExecutionStatus.ERROR
    assert runner(req, Stage3ExecutionSettings()).status is PointExecutionStatus.COMPLETED
    assert runner(req, Stage3ExecutionSettings()).status is PointExecutionStatus.COMPLETED
    assert len(calls) == 2


def test_mr_diagnostic_recorded_and_clean(tmp_path):
    res = run(tmp_path, gap=2.0)
    assert res["binding_at_cbs"] == "BOUND" and res["multireference_exceeded"] == []
    assert res["multireference_diagnostics"]["anion"]["t1"] == 0.01


def test_open_shell_t1_above_threshold_is_a_warning_only(tmp_path, monkeypatch):
    monkeypatch.setattr(__import__(__name__), "MR_T1", {"N": 0.05})  # neutral is a doublet: limit 0.044
    res = run(tmp_path, gap=2.0)
    assert res["status"] == "CLEARED"
    assert res["multireference_screening"] == "ABOVE_SCREENING_VALUES_WARNING"
    assert res["multireference_exceeded"] == ["neutral:T1"]


def test_closed_shell_t1_threshold_is_stricter(tmp_path, monkeypatch):
    monkeypatch.setattr(__import__(__name__), "MR_T1", {"A": 0.03})
    assert run(tmp_path, gap=2.0)["multireference_exceeded"] == ["anion:T1"]


def test_diffuse_sensitive_negative_ea_is_unbound(tmp_path, monkeypatch):
    # d-aug lowers the anion by 0.5 eV, as for N2-: the continuum, not a bound state.
    monkeypatch.setattr(__import__(__name__), "DAUG_SHIFT", 0.5 * H)
    monkeypatch.setitem(CBS, "A", (-74.9, -0.40, -0.010))
    res = run(tmp_path, gap=2.0)
    assert res["status"] == "ANION_UNBOUND_AT_CBS" and res["binding_at_cbs"] == "UNBOUND"
    assert res["ea_cbs_ev"] is None and res["ea_cbs_raw_ev"] < 0


def test_diffuse_sensitive_positive_ea_is_undetermined(tmp_path, monkeypatch):
    monkeypatch.setattr(__import__(__name__), "DAUG_SHIFT", 0.1 * H)
    res = run(tmp_path, gap=2.0)
    assert res["status"] == "NEED_MORE_EVIDENCE_BINDING"
    assert res["binding_reason"] == "DIFFUSE_CORRECTION_ABOVE_CONTINUUM_THRESHOLD"


def test_reference_sensitivity_widens_cbs_interval(tmp_path):
    base = run(tmp_path / "a", gap=2.0)
    wide = run(tmp_path / "b", gap=2.0, sensitivity=0.06)
    assert abs((base["ea_cbs_lower_ev"] - wide["ea_cbs_lower_ev"]) - 0.06) < 1e-12
    assert abs((wide["ea_cbs_upper_ev"] - base["ea_cbs_upper_ev"]) - 0.06) < 1e-12
    assert wide["reference_sensitivity_source"] == "SINGLE_BASIS_REFERENCE_BRANCH_OFFSET"


def test_point_cache_signature_unchanged_by_interpretation_thresholds(tmp_path, monkeypatch):
    import hashlib
    import json
    seen = []
    import openea_benchmark.cbs_stage as cbs_stage
    monkeypatch.setattr(cbs_stage, "cached_point_runner", lambda d, sig, b: seen.append(sig) or b)
    run(tmp_path, gap=2.0)
    patch39 = {"low_cardinal": 4, "high_cardinal": 5, "diffuse_correction": True, "competitor_window_ev": 0.5,
               "max_memory_mb": 48000, "model_spread_target_ev": 0.005}
    assert seen == [hashlib.sha256(json.dumps(patch39, sort_keys=True).encode()).hexdigest()]


def test_valence_frozen_core_freezes_noble_gas_core():
    from pyscf import gto
    from openea_benchmark.adaptive.stage3_execution import valence_frozen_core_orbitals
    mol = lambda a, b, spin: gto.M(atom=f"{a} 0 0 0; {b} 0 0 1.7", basis="sto-3g", spin=spin, verbose=0)
    assert valence_frozen_core_orbitals(mol("Mg", "H", 1)) == 5    # PySCF set_frozen(): 1 (Mg 2s2p correlated)
    assert valence_frozen_core_orbitals(mol("Na", "H", 0)) == 5
    assert valence_frozen_core_orbitals(mol("Li", "H", 0)) == 1
    assert valence_frozen_core_orbitals(mol("Al", "O", 1)) == 6    # unchanged where PySCF already agrees
    assert valence_frozen_core_orbitals(mol("C", "N", 1)) == 2
    assert valence_frozen_core_orbitals(mol("Ga", "H", 0)) == 14   # [Ar]3d10


def test_frozen_core_rule_invalidates_only_affected_cbs_points():
    from openea_benchmark.cbs_stage import _frozen_core_rule_changed
    assert _frozen_core_rule_changed("Mg") and _frozen_core_rule_changed("Na")
    assert not any(_frozen_core_rule_changed(el) for el in ("H", "C", "N", "O", "Al", "Si", "Cl"))


def test_scf_failures_from_older_rescue_policy_are_recomputed_once(tmp_path):
    import json
    from openea_benchmark.electronic_ea_stage import cached_point_runner
    calls = []

    def backend(req, settings):
        calls.append(req.request_id)
        status = PointExecutionStatus.SCF_UNSTABLE if len(calls) == 1 else PointExecutionStatus.COMPLETED
        return _empty_result(req, status, reference_warnings=())

    runner = cached_point_runner(tmp_path, "sig", backend)
    req = request("A", -1, 0)
    assert runner(req, Stage3ExecutionSettings()).status is PointExecutionStatus.SCF_UNSTABLE
    assert runner(req, Stage3ExecutionSettings()).status is PointExecutionStatus.SCF_UNSTABLE  # current policy: cached
    (path,) = tmp_path.glob("*.json")
    record = json.loads(path.read_text())
    path.write_text(json.dumps({**record, "scf_rescue_policy": "SOSCF_V1"}))
    assert runner(req, Stage3ExecutionSettings()).status is PointExecutionStatus.COMPLETED
    assert len(calls) == 2


def test_seed_branch_points_rescued_by_older_policy_are_recomputed(tmp_path):
    import json
    from dataclasses import replace as dc_replace
    from openea_benchmark.adaptive.stage3_execution import SCF_SOSCF_RESCUE_WARNING, SEED_CONTINUOUS_BRANCH
    from openea_benchmark.electronic_ea_stage import cached_point_runner
    calls = []

    def backend(req, settings):
        calls.append(req.request_id)
        return _empty_result(req, PointExecutionStatus.COMPLETED, reference_warnings=(SCF_SOSCF_RESCUE_WARNING,))

    runner = cached_point_runner(tmp_path, "sig", backend)
    for branch, expected_calls in ((SEED_CONTINUOUS_BRANCH, 2), (None, 1)):
        calls.clear()
        req = dc_replace(request("A", -1, 0), reference_branch=branch, request_id=f"A_{branch}")
        runner(req, Stage3ExecutionSettings())
        path = next(p for p in tmp_path.glob("*.json") if json.loads(p.read_text())["request_id"] == req.request_id)
        path.write_text(json.dumps({**json.loads(path.read_text()), "scf_rescue_policy": "SOSCF_V2"}))
        runner(req, Stage3ExecutionSettings())
        assert len(calls) == expected_calls


def test_scf_start_field_does_not_change_existing_cache_fingerprints():
    from dataclasses import asdict
    from openea_benchmark.adaptive.stage3_execution import settings_fingerprint
    default = Stage3ExecutionSettings()
    old = {k: v for k, v in asdict(default).items() if k != "scf_start"}  # fields before the rescue
    assert settings_fingerprint(default) == old
    assert settings_fingerprint(replace(default, scf_start="PROJECTED_SOSCF"))["scf_start"] == "PROJECTED_SOSCF"


def test_projected_soscf_starts_at_the_subset_basis_energy(tmp_path):
    from pyscf import gto, scf
    from openea_benchmark.adaptive.stage3_execution import _projected_soscf
    geom = [("O", (0, 0, 0)), ("H", (0, 0, 0.97))]
    small = gto.M(atom=geom, basis="aug-cc-pvdz", charge=-1, verbose=0)
    ref = scf.RHF(small)
    ref.chkfile = str(tmp_path / "aug.chk")
    ref.kernel()
    big = gto.M(atom=geom, basis="d-aug-cc-pvdz", charge=-1, verbose=0)
    mf = scf.RHF(big)
    _projected_soscf(mf, big, ref.chkfile, Stage3ExecutionSettings())
    assert mf.converged
    assert ref.e_tot - 1e-3 < mf.e_tot <= ref.e_tot + 1e-8


def _projected_vs_direct(tmp_path, atoms, r, charge, spin, irrep_nelec, small_basis, big_basis):
    from pyscf import gto, scf
    from openea_benchmark.adaptive.stage3_execution import _projected_soscf

    def molecule(basis):
        return gto.M(atom=[(atoms[0], (0, 0, 0)), (atoms[1], (0, 0, r))], basis=basis, charge=charge, spin=spin,
                     symmetry="C2v", verbose=0)

    def solver(mol):
        mf = scf.ROHF(mol) if spin else scf.RHF(mol)
        mf.irrep_nelec = irrep_nelec
        mf.conv_tol = 1e-11
        return mf

    ref = solver(molecule(small_basis))
    ref.chkfile = str(tmp_path / "small.chk")
    ref.kernel()
    big = molecule(big_basis)
    direct = solver(big)
    direct.kernel()
    projected = solver(big)
    _projected_soscf(projected, big, ref.chkfile, Stage3ExecutionSettings(scf_conv_tol=1e-11))
    return ref, direct, projected


def test_projected_soscf_uses_the_whole_larger_basis(tmp_path):
    # OH- (closed shell): d-aug-cc-pVDZ lowers the aug-cc-pVDZ SCF energy by ~0.1 mEh.  The
    # projected start must reach the direct d-aug solution, not stay in the aug span (the
    # verify_v1/v2 d-aug anion points were identical to aug to 1e-12 Eh).
    ref, direct, projected = _projected_vs_direct(
        tmp_path, ("O", "H"), 0.97, -1, 0, {"A1": 6, "B1": 2, "B2": 2}, "aug-cc-pvdz", "d-aug-cc-pvdz")
    assert projected.converged and direct.converged
    assert direct.e_tot < ref.e_tot - 1e-6
    assert abs(projected.e_tot - direct.e_tot) < 1e-8
    assert projected.mo_coeff.shape[1] == direct.mo_coeff.shape[1]


def test_projected_soscf_open_shell_keeps_the_irrep_occupation(tmp_path):
    # OH 2Pi (ROHF, pi_x^2 pi_y^1): same check for an open-shell symmetry block.
    occ = {"A1": (3, 3), "B1": (1, 1), "B2": (1, 0)}
    ref, direct, projected = _projected_vs_direct(
        tmp_path, ("O", "H"), 0.97, 0, 1, occ, "aug-cc-pvdz", "d-aug-cc-pvdz")
    assert projected.converged and direct.converged
    assert abs(projected.e_tot - direct.e_tot) < 1e-8
    assert projected.e_tot < ref.e_tot - 1e-7


def test_equivalent_seed_does_not_invalidate_a_cached_fixed_geometry_point(tmp_path):
    from openea_benchmark.electronic_ea_stage import cached_point_runner
    calls = []

    def backend(req, settings):
        calls.append(req.source_root_id)
        return _empty_result(req, PointExecutionStatus.COMPLETED, ccsd_t_total_hartree=-75.0, reference_warnings=())

    runner = cached_point_runner(tmp_path, "sig", backend)
    cv = replace(request("A", -1, 0), source_origin_guess="CORE_VALENCE_FROM_VALIDATED_STATE:A",
                 source_root_id="A__seed00", source_checkpoint_path="/hl/A__seed00")
    other_seed = replace(cv, source_root_id="A__seed01", source_checkpoint_path="/hl/A__seed01")
    assert runner(cv, Stage3ExecutionSettings()).status is PointExecutionStatus.COMPLETED
    assert runner(other_seed, Stage3ExecutionSettings()).ccsd_t_total_hartree == -75.0
    assert calls == ["A__seed00"]
    # Different settings or a different point are computed.
    runner(other_seed, Stage3ExecutionSettings(max_memory_mb=999))
    runner(replace(other_seed, r_angstrom=1.5), Stage3ExecutionSettings())
    assert len(calls) == 3
    # A refinement point keeps its seed in the key: the seed defines its branch.
    refine = replace(request("N", 0, 1), source_root_id="N__seed00", source_checkpoint_path="/hl/N__seed00")
    runner(refine, Stage3ExecutionSettings())
    runner(replace(refine, source_root_id="N__seed01", source_checkpoint_path="/hl/N__seed01"),
           Stage3ExecutionSettings())
    assert len(calls) == 5


def test_tied_seeds_are_chosen_independently_of_record_order(tmp_path):
    seen = []

    def recording(req, settings):
        seen.append((req.job_id, req.basis, req.source_checkpoint_path))
        return backend(req, settings)

    reqs = [request("N", 0, 1), request("C", 0, 1), request("A", -1, 0)]
    recs = [(f"{j}-{s}", {"job_id": j, "status": "COMPLETED", "r_angstrom": 1.0, "request_id": f"{j}__seed0{s}",
                          "high_level_checkpoint_path": f"/hl/{j}seed0{s}"}) for j in "NCA" for s in (0, 1)]
    for order, out in ((recs, "a"), (recs[::-1], "b")):
        run_cbs_stage(electronic_ea=ea_record(10.0), requests=reqs, point_records=dict(order),
                      refinement_dir=tmp_path / "none", stage3_settings=Stage3ExecutionSettings(),
                      output_dir=tmp_path / out, point_backend=recording)
    first, second = seen[:len(seen) // 2], seen[len(seen) // 2:]
    assert first == second and all(path.endswith("seed00") for _, _, path in first if path.startswith("/hl/"))


def test_cbs_model_bound_above_target_widens_instead_of_blocking(tmp_path, monkeypatch):
    from openea_benchmark import cbs_stage
    real = cbs_stage.resolve_cbs

    def loose(**kw):
        from dataclasses import replace as dc_replace
        res = real(**kw)
        return dc_replace(res, status=type(res.status)("NEED_MORE_EVIDENCE"))
    monkeypatch.setattr(cbs_stage, "resolve_cbs", loose)
    res = run(tmp_path, 10.0)
    assert res["cbs"]["status"] == "NEED_MORE_EVIDENCE"
    assert res["status"] == "CLEARED" and res["cbs_model_bound_above_target_in_interval"]


def test_diffuse_tail_rules():
    from openea_benchmark.cbs_stage import diffuse_tail_ev
    assert diffuse_tail_ev(0.004, None) == (pytest.approx(0.002), "ONE_STEP_ASSUMED_RATIO")
    tail, status = diffuse_tail_ev(0.02, 0.004)          # r = 0.2: tail 0.2 / 0.8 * 0.004
    assert status == "SECOND_STEP_GEOMETRIC" and tail == pytest.approx(0.001)
    assert diffuse_tail_ev(0.02, 0.03) == (pytest.approx(0.05), "NOT_CONVERGING")


def test_t_aug_adds_one_diffuse_shell_per_angular_momentum():
    from pyscf import gto
    from openea_benchmark.cbs_stage import _diffuse_superset
    d = gto.basis.load("d-aug-cc-pvqz", "O")
    t, prov = element_basis("O", 4, taug=True)
    assert len(t) == len(d) + len({int(sh[0]) for sh in d}) and prov.startswith("t-aug-cc-pvqz")
    assert _diffuse_superset("d-aug-cc-pvqz", "aug-cc-pvqz") and _diffuse_superset("t-aug-cc-pvqz", "d-aug-cc-pvqz")
    assert not _diffuse_superset("t-aug-cc-pvqz", "aug-cc-pvqz")


def test_small_diffuse_step_gets_a_tail_bound_without_a_second_step(tmp_path, monkeypatch):
    monkeypatch.setattr(__import__(__name__), "DAUG_SHIFT", 0.0001)     # 2.7 meV < trigger
    res = run(tmp_path, gap=2.0)
    dc = res["diffuse_check"]
    assert dc["status"] == "ONE_STEP_ASSUMED_RATIO" and dc["second_step"] is None
    assert dc["residual_estimate_ev"] == pytest.approx(0.5 * 0.0001 / H)


def test_large_diffuse_step_computes_the_t_aug_step(tmp_path, monkeypatch):
    monkeypatch.setattr(__import__(__name__), "TAUG_EXTRA", 0.0001)     # Delta_2 = Delta_1 / 5
    res = run(tmp_path, gap=2.0)
    dc = res["diffuse_check"]
    assert dc["status"] == "SECOND_STEP_GEOMETRIC"
    assert dc["delta1_ev"] == pytest.approx(0.0005 / H) and dc["delta2_ev"] == pytest.approx(0.0001 / H)
    assert dc["residual_estimate_ev"] == pytest.approx(0.25 * 0.0001 / H)
    assert res["cbs"]["diffuse_correction_ev"] == pytest.approx(0.0006 / H)


def test_v4_recomputes_only_seed_branch_scf_failures_cached_under_v3(tmp_path):
    """SOSCF_V4 added the level-shift rescue to seed-continuous branches only: their cached SCF
    failures are recomputed, failures of other branches cached under V3 are kept."""
    import json
    from dataclasses import replace as dc_replace
    from openea_benchmark.adaptive.stage3_execution import SEED_CONTINUOUS_BRANCH
    from openea_benchmark.electronic_ea_stage import cached_point_runner
    calls = []

    def backend(req, settings):
        calls.append(req.request_id)
        return _empty_result(req, PointExecutionStatus.SCF_NOT_CONVERGED)

    runner = cached_point_runner(tmp_path, "sig", backend)
    for branch, expected_calls in ((SEED_CONTINUOUS_BRANCH, 2), (None, 1)):
        calls.clear()
        req = dc_replace(request("A", -1, 0), reference_branch=branch, request_id=f"B_{branch}")
        runner(req, Stage3ExecutionSettings())
        path = next(p for p in tmp_path.glob("*.json") if json.loads(p.read_text())["request_id"] == req.request_id)
        path.write_text(json.dumps({**json.loads(path.read_text()), "scf_rescue_policy": "SOSCF_V3"}))
        runner(req, Stage3ExecutionSettings())
        assert len(calls) == expected_calls
