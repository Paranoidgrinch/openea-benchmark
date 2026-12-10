"""Route B manifold mode (ln_manifold_route.py) with a fake SO-CASPT2 manifold and fake points."""
import json

import pytest

from openea_benchmark import ln_manifold_route as mr
from test_ln_oxide_route_v1 import H, fake_point

H2EV = 27.211386245988


def fake_manifold(levels_ev=None, parents=None, delta_so=None):
    """Neutral TbO parent 8 / Lambda 3 (4f8 6s), anion 7 / Lambda 3 (4f8 6s2), Delta_SO -0.003 / -0.001 Eh."""
    levels_ev = levels_ev or {0: [0.0, 0.0, 0.5], -1: [0.0, 0.0, 0.4]}
    parents = parents or {0: (8, 3), -1: (7, 3)}
    delta_so = delta_so or {0: -0.003, -1: -0.001}
    calls = []

    def fn(element, partner, charge, r, workdir):
        calls.append((charge, r))
        mult, lam = parents[charge]
        return {"status": "COMPLETED", "space": {}, "blocks": [],
                "ground": {"omega": 4.5, "parent": {"mult": mult, "lambda": lam, "weight": 0.9},
                           "delta_so_hartree": delta_so[charge]},
                "so": [{"e": -1.0 + x / H2EV} for x in levels_ev[charge]]}
    fn.calls = calls
    return fn


def test_manifold_route_end_to_end_with_fake_points(tmp_path):
    man = fake_manifold()
    rec = mr.run_route_b_manifold(element="Tb", partner="O", output_dir=tmp_path / "m", point_fn=fake_point,
                                  manifold_fn=man)
    assert rec["status"] == "CLEARED", rec.get("reason")
    n, a = rec["charges"]["neutral"], rec["charges"]["anion"]
    assert n["parent"]["row"]["label"].startswith("4f8[") and " 6s1 " in n["parent"]["row"]["label"]
    assert a["parent"]["row"]["label"].startswith("4f8[") and " 6s2 " in a["parent"]["row"]["label"]
    assert rec["terms"]["delta_so_ev"] == pytest.approx((-0.003 + 0.001) * H2EV)
    assert len(man.calls) == 4 and {c for c, _ in man.calls} == {0, -1}      # screen distance and R_e
    assert rec["manifold_widening_ev"] == {"neutral": 0.0, "anion": 0.0}
    assert json.loads((tmp_path / "m" / "route_b_manifold.json").read_text())["status"] == "CLEARED"
    assert mr.final_verdict(rec)["outcome"] == "EA"


def test_a_near_omega_level_widens_the_interval(tmp_path):
    plain = mr.run_route_b_manifold(element="Tb", partner="O", output_dir=tmp_path / "a", point_fn=fake_point,
                                    manifold_fn=fake_manifold())
    near = mr.run_route_b_manifold(element="Tb", partner="O", output_dir=tmp_path / "b", point_fn=fake_point,
                                   manifold_fn=fake_manifold(levels_ev={0: [0.0, 0.0, 0.03], -1: [0.0, 0.0, 0.06]}))
    assert near["manifold_widening_ev"] == {"neutral": pytest.approx(0.03), "anion": pytest.approx(0.06)}
    assert near["ea0_lower_ev"] == pytest.approx(plain["ea0_lower_ev"] - 0.03)
    assert near["ea0_upper_ev"] == pytest.approx(plain["ea0_upper_ev"] + 0.06)


def test_parent_without_a_determinant_and_aufbau_partner_fail_closed(tmp_path):
    rec = mr.run_route_b_manifold(element="Tb", partner="O", output_dir=tmp_path / "c", point_fn=fake_point,
                                  manifold_fn=fake_manifold(parents={0: (8, 3), -1: (3, 9)}))
    assert rec["status"] == "UNRESOLVED" and "anion parent: NO_DETERMINANT" in rec["reason"]
    assert rec["charges"]["neutral"]["status"] == "NOT_CONTINUED"
    rec = mr.run_route_b_manifold(element="Tb", partner="C", output_dir=tmp_path / "d", point_fn=fake_point,
                                  manifold_fn=fake_manifold())
    assert rec["status"] == "UNRESOLVED" and "ionic partners only" in rec["reason"]


def test_workflow_route_b_mode_manifold_for_ionic_partners(tmp_path, monkeypatch):
    from openea_benchmark import workflow
    seen = []

    def fake(*, element, output_dir, partner="O", **kw):
        seen.append((element, partner, output_dir.name))
        return {"status": "CLEARED", "ea0_ev": 1.2, "ea0_lower_ev": 1.1, "ea0_upper_ev": 1.3}
    monkeypatch.setattr(mr, "run_route_b_manifold", fake)
    assert workflow.main(["--atoms", "Tb", "O", "--output", str(tmp_path), "--route-b-mode", "manifold",
                          "--quadruples-basis", "cc-pvdz"]) == 0
    assert seen == [("Tb", "O", "route_b")]
    verdict = json.loads((tmp_path / "TbO" / "final_verdict.json").read_text())
    assert verdict["route"] == "B_MANIFOLD" and verdict["outcome"] == "EA"
    assert verdict["final_verdict"]["ea_ev"] == 1.2
