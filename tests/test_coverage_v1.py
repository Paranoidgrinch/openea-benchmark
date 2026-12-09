"""Progress report over all diatomics Z <= 103 (coverage.py)."""
import json

from openea_benchmark import coverage as cv


def test_every_pair_up_to_lr_is_classified_by_route():
    els = cv.elements()
    assert len(els) == 103 and els[0] == "H" and els[-1] == "Lr"
    expect = {("C", "N"): "A_light_main", ("Br", "O"): "A_light_main", ("I", "O"): "A_heavy_main",
              ("Fe", "O"): "A_TM", ("Cr", "Cr"): "A_TM_TM", ("Ar", "H"): "A_noble", ("Tb", "O"): "B_ionic",
              ("U", "O"): "B_ionic", ("Tb", "C"): "B_aufbau", ("Tb", "Fe"): "B_two_open_shells",
              ("Dy", "Tb"): "B_two_open_shells"}
    for (a, b), cls in expect.items():
        assert cv.classify(a, b) == cls == cv.classify(b, a), (a, b)
    assert cv.pair_key("O", "Br") == ("O", "Br")


def test_verification_uses_the_interval_and_the_reference_uncertainty():
    v = {"outcome": "EA", "ea_ev": 2.373, "lower": 2.334, "upper": 2.412}
    assert cv.verified(v, {"ea_ev": 2.353})
    assert not cv.verified(v, {"ea_ev": 2.50})
    assert cv.verified(v, {"ea_ev": 2.42, "uncertainty_ev": 0.01})
    assert cv.verified({"outcome": "UNBOUND"}, {"unbound": True})
    assert not cv.verified({"outcome": "UNRESOLVED"}, {"ea_ev": 1.0})


def test_report_counts_classes_results_and_verified_pairs(tmp_path):
    res = tmp_path / "results" / "verify"
    (res / "BrO" / "benchmark_auto").mkdir(parents=True)
    (res / "BrO" / "benchmark_auto" / "auto_state.json").write_text(json.dumps(
        {"final_verdict": {"outcome": "EA", "ea_ev": 2.373, "ea_lower_ev": 2.334, "ea_upper_ev": 2.412}}))
    (res / "TbF" / "route_b").mkdir(parents=True)
    (res / "TbF" / "route_b" / "route_b.json").write_text(json.dumps({"status": "UNRESOLVED", "reason": "x"}))
    status = tmp_path / "status.json"
    status.write_text(json.dumps({"A_light_main": {"status": "VALIDATED"}, "B_ionic": {"status": "IMPLEMENTED"}}))
    ref = tmp_path / "ref.json"
    ref.write_text(json.dumps({"molecules": {"BrO": {"ea_ev": 2.353, "source": "test"}}}))
    text, snap = cv.report(tmp_path / "results", status, ref)
    assert snap["pairs"] == 5356 and snap["computed"] == 1 and snap["unresolved"] == 1 and snap["verified"] == 1
    assert snap["validated"] == snap["per_class"]["A_light_main"]["pairs"] == 300
    assert snap["per_class"]["B_ionic"]["unresolved"] == 1 and "verified against a reference" in text
