"""Patch 42: automated ZPE layer wiring and adiabatic-EA assembly."""
from types import SimpleNamespace

import pytest

from openea_benchmark.vibrational_stage import (
    ZPEStagePolicy, assemble_adiabatic_ea, cross_model_identity_evidence, main_isotopologue_masses,
)


def cbs(**over):
    base = {"status": "CLEARED", "binding_at_cbs": "BOUND", "ea_cbs_ev": 1.80, "ea_cbs_lower_ev": 1.79,
            "ea_cbs_upper_ev": 1.81, "binding_reason": "CBS_INTERVAL_POSITIVE"}
    return {**base, **over}


def nuclear(**over):
    base = {"status": "CLEARED", "delta_zpe_ev": 0.03, "delta_zpe_half_width_ev": 0.004,
            "anion_vibrational_binding": "BOUND"}
    return {**base, **over}


def test_adiabatic_ea_adds_delta_zpe_and_widens_interval():
    rec = assemble_adiabatic_ea(cbs=cbs(), nuclear=nuclear())
    assert rec["status"] == "CLEARED" and rec["binding"] == "BOUND"
    assert rec["ea0_ev"] == pytest.approx(1.83)
    assert rec["ea0_lower_ev"] == pytest.approx(1.79 + 0.03 - 0.004)
    assert rec["ea0_upper_ev"] == pytest.approx(1.81 + 0.03 + 0.004)
    assert rec["verdict"].startswith("NOT_ISSUED")


def test_unbound_cbs_anion_is_not_zpe_corrected():
    rec = assemble_adiabatic_ea(cbs=cbs(binding_at_cbs="UNBOUND", ea_cbs_ev=None), nuclear=nuclear())
    assert rec["status"] == "ANION_UNBOUND" and rec["ea0_ev"] is None


def test_missing_zpe_bound_fails_closed():
    rec = assemble_adiabatic_ea(cbs=cbs(), nuclear=nuclear(status="MODEL_CROSS_MODEL_IDENTITY_REVIEW_REQUIRED",
                                                           delta_zpe_half_width_ev=None))
    assert rec["status"] == "NEED_MORE_EVIDENCE_ZPE" and rec["ea0_ev"] is None


def test_zpe_can_move_a_near_threshold_ea_across_zero():
    rec = assemble_adiabatic_ea(cbs=cbs(ea_cbs_ev=0.01, ea_cbs_lower_ev=0.009, ea_cbs_upper_ev=0.011),
                                nuclear=nuclear(delta_zpe_ev=-0.02, delta_zpe_half_width_ev=0.002))
    assert rec["binding"] == "UNBOUND" and rec["status"] == "ANION_UNBOUND"


def test_vibrationally_unbound_anion_is_not_bound():
    rec = assemble_adiabatic_ea(cbs=cbs(), nuclear=nuclear(anion_vibrational_binding="UNRESOLVED"))
    assert rec["binding"] == "UNDETERMINED"


def test_main_isotopologue_masses():
    m = main_isotopologue_masses(("Mg", "H"))
    assert m.mass_a_u == pytest.approx(23.985042) and m.mass_b_u == pytest.approx(1.007825)


def context(role, energies, following=0):
    points = [SimpleNamespace(r_angstrom=r, energy_hartree=e) for r, e in energies]
    return SimpleNamespace(role=role, pec=SimpleNamespace(points=points),
                           results=[SimpleNamespace(stability_following_steps=following)])


def morse(r, re=1.0, d=0.2, a=2.0, shift=0.0):
    import math
    return d * (1 - math.exp(-a * (r - re))) ** 2 + shift


GRID = [0.85 + 0.05 * i for i in range(7)]


def test_cross_model_identity_accepts_smooth_basis_shift():
    prim = context("neutral", [(r, morse(r)) for r in GRID])
    comp = context("neutral", [(r, morse(r, re=1.005, shift=-0.05) + 1e-4 * r) for r in GRID])
    ids, checks = cross_model_identity_evidence(prim, comp, ZPEStagePolicy())
    assert len(ids) == 3 and "failed" not in checks


def test_cross_model_identity_rejects_kink_and_following():
    prim = context("anion", [(r, morse(r)) for r in GRID])
    kinked = [(r, morse(r, shift=-0.05) + (0.01 if r > 1.0 else 0.0)) for r in GRID]
    ids, checks = cross_model_identity_evidence(prim, context("anion", kinked), ZPEStagePolicy())
    assert ids == () and "not smooth" in checks["failed"]
    ids, checks = cross_model_identity_evidence(
        prim, context("anion", [(r, morse(r, shift=-0.05)) for r in GRID], following=1), ZPEStagePolicy())
    assert ids == () and "instability" in checks["failed"]


def test_comparison_curve_drives_extension_of_the_primary_curve(tmp_path, monkeypatch):
    import openea_benchmark.vibrational_stage as vs
    from openea_benchmark.adaptive.nuclear_motion import NuclearMotionStatus
    from openea_benchmark.adaptive.nuclear_motion_orchestration import (
        NuclearPECModelRunStatus, NuclearPECRefinementRunStatus)

    def solve_result(**over):
        base = dict(status=NuclearMotionStatus.MODEL_CONVERGENCE_REQUIRED, zpe_ev=0.04, numerical_bound_ev=0.0,
                    grid_difference_ev=0.0, interpolation_difference_ev=0.0, domain_difference_ev=0.0,
                    left_boundary_clearance_ev=0.4, right_boundary_clearance_ev=0.4,
                    requires_lower_r_extension=False, requires_upper_r_extension=False, rationale="",
                    left_boundary_tunnelling_exponent=5.0, right_boundary_tunnelling_exponent=5.0)
        return SimpleNamespace(**{**base, **over})

    def assessment(status):
        return SimpleNamespace(status=status, action=None, correction_ev=0.005, correction_half_width_ev=None,
                               neutral=solve_result(), anion=solve_result(),
                               anion_vibrational_binding=SimpleNamespace(status=SimpleNamespace(value="BOUND")),
                               rationale="")

    def ctx(role, n):
        pts = tuple(SimpleNamespace(r_angstrom=1.0 + 0.025 * i) for i in range(n))
        return SimpleNamespace(role=role, state_id=role, pec=SimpleNamespace(points=pts, job_id=role, basis="def2-TZVPPD"))

    seen = []
    monkeypatch.setattr(vs, "NuclearPECStage3Context", lambda role, job, pec, req, res: ctx(role, 20))
    monkeypatch.setattr(vs, "nuclear_motion_pec_from_high_level", lambda pec, **k: pec)
    monkeypatch.setattr(vs, "run_diatomic_nuclear_motion",
                        lambda **k: assessment(NuclearMotionStatus.MODEL_CONVERGENCE_REQUIRED))

    def model_run(**k):
        n = len(k["primary_anion_context"].pec.points)
        seen.append(n)
        if n < 22:
            return SimpleNamespace(status=NuclearPECModelRunStatus.COMPARISON_PEC_REFINEMENT_REQUIRED,
                                   comparison_assessment=assessment(NuclearMotionStatus.PEC_REFINEMENT_REQUIRED),
                                   final_primary_assessment=None)
        return SimpleNamespace(status=NuclearPECModelRunStatus.MODEL_EVIDENCE_READY, rationale="",
                               comparison_assessment=assessment(NuclearMotionStatus.CLEARED),
                               final_primary_assessment=assessment(NuclearMotionStatus.CLEARED))

    def refine(**k):
        assert k["assessment"].status is NuclearMotionStatus.PEC_REFINEMENT_REQUIRED
        a = k["anion_context"]
        return SimpleNamespace(status=NuclearPECRefinementRunStatus.COMPLETED, neutral_context=k["neutral_context"],
                               anion_context=ctx("anion", len(a.pec.points) + 1))

    monkeypatch.setattr(vs, "run_nuclear_pec_model_convergence", model_run)
    monkeypatch.setattr(vs, "run_nuclear_pec_refinement", refine)
    loops = {"n": SimpleNamespace(final_pec=None, requests=(), results=()),
             "a": SimpleNamespace(final_pec=None, requests=(), results=())}
    rec = vs.run_vibrational_stage(
        electronic_ea={"status": "ELECTRONIC_EA_EVALUATED", "system": "XY", "selected_neutral_job": "n",
                       "selected_anion_job": "a"},
        loops=loops, atoms=("O", "I"), stage3_settings=vs.Stage3ExecutionSettings(), output_dir=tmp_path,
        identity_thresholds=object(), branch_thresholds=object())
    assert seen == [20, 21, 22]
    assert rec["status"] == "CLEARED" and len(rec["comparison_rounds"]) == 2
    assert rec["primary_pec"]["anion"]["n_points"] == 22


def test_zero_point_amplitude_of_na2_anion():
    from openea_benchmark.vibrational_stage import zero_point_amplitude_angstrom
    x0 = zero_point_amplitude_angstrom(0.0066, main_isotopologue_masses(("Na", "Na")))
    assert x0 == pytest.approx(0.166, abs=0.002)
    assert zero_point_amplitude_angstrom(None, main_isotopologue_masses(("Na", "Na"))) is None


def test_flat_curve_may_shift_its_minimum_by_half_the_zero_point_amplitude():
    grid = [3.2 + 0.02 * i for i in range(31)]
    prim = context("anion", [(r, morse(r, re=3.50, d=0.01, a=0.6)) for r in grid])
    comp = context("anion", [(r, morse(r, re=3.43, d=0.01, a=0.6, shift=-0.02)) for r in grid])
    ids, checks = cross_model_identity_evidence(prim, comp, ZPEStagePolicy())
    assert ids == () and "bond lengths differ" in checks["failed"]       # 0.07 A > 0.05 A
    ids, checks = cross_model_identity_evidence(prim, comp, ZPEStagePolicy(), 0.17)
    assert len(ids) == 3 and checks["re_shift_tolerance_angstrom"] == pytest.approx(0.085)
    ids, checks = cross_model_identity_evidence(prim, comp, ZPEStagePolicy(), 0.04)   # stiff: 0.05 A stays
    assert ids == () and checks["re_shift_tolerance_angstrom"] == pytest.approx(0.05)


def test_sparse_comparison_indices_and_offset_synthesis():
    from types import SimpleNamespace as NS
    from openea_benchmark.adaptive.nuclear_motion_orchestration import offset_synthesized_pec, sparse_geometry_indices
    from openea_benchmark.adaptive.stage3_pec import HighLevelPECPoint, HighLevelPointStatus
    grid = [0.80 + 0.025 * i for i in range(40)]
    prim_e = [morse(r, re=1.20, d=0.2, a=1.5) for r in grid]
    pt = lambda r, e: HighLevelPECPoint(r, HighLevelPointStatus.ACCEPTED, "CCSD(T)", e, f"id{r:.3f}", (), (), None, (), ())
    primary = NS(points=tuple(pt(r, e) for r, e in zip(grid, prim_e)))
    keep = sparse_geometry_indices(primary.points, 0.075, 7)
    assert len(keep) == 7 and all(abs(grid[i] - 1.20) <= 0.0751 for i in keep)
    # comparison = primary + smooth offset a + b dr + c dr^2: reproduced exactly on every geometry
    off = lambda r: -0.01 + 0.002 * (r - 1.2) + 0.004 * (r - 1.2) ** 2
    sparse = NS(points=tuple(pt(grid[i], prim_e[i] + off(grid[i])) for i in sorted(keep)))
    synth = offset_synthesized_pec(primary, sparse)
    for p, r, e in zip(synth.points, grid, prim_e):
        dr = min(max(r - 1.2, -0.075), 0.075)
        expect = e + off(1.2 + dr) + (0.002 + 0.008 * dr) * (r - 1.2 - dr)   # linear outside the window
        assert p.energy_hartree == pytest.approx(expect, abs=1e-10)
