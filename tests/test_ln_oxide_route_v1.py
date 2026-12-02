"""Route B (lanthanide monoxides, axial determinants) with a fake point function."""
import json

import pytest

from openea_benchmark import ln_oxide_route as rb
from openea_benchmark.axial.ln_diatomic import LnXConfig as LnConfig

H = 1.0 / 27.211386245988


def fake_energy(spec):
    """Neutral: f8 6s ML=3 lowest; anion: f8 6s2 ML=3 lowest; harmonic wells at 1.80 / 1.85 A."""
    cfg = LnConfig(**{k: tuple(v) if isinstance(v, list) else v for k, v in spec.config.items()})
    anion = cfg.nf + cfg.ns + cfg.nd == 65 - 54 - 1
    r0 = 1.85 if anion else 1.80
    base = -100.0 - (0.04 if anion else 0.0)        # EA ~ 1.09 eV before corrections
    base += 0.004 * (3 - cfg.m_l) + (0.2 if cfg.nf == 9 else 0.0) + 0.3 * cfg.nd + (0.1 if cfg.ns == 0 else 0.0)
    return base + 0.3 * (spec.r - r0) ** 2


def fake_point(spec):
    rec = {"spec": {**spec.__dict__, "methods": list(spec.methods)}, "seconds": 0.0}
    if spec.so:
        return {**rec, "status": "COMPLETED", "delta_so_hartree": -0.002, "delta_so_hf_hartree": -0.0019,
                "omega_twice": 1}
    cfg = LnConfig(**{k: tuple(v) if isinstance(v, list) else v for k, v in spec.config.items()})
    if not spec.methods:          # SCF only (screen distance scan, SCF pre-screen)
        return {**rec, "status": "COMPLETED", "e_scf": fake_energy(spec) + 0.5 + (0.5 if cfg.nf == 9 and FAIL_F9 else 0.0),
                "scf_converged": True, "correlation": {}, "f_purity": {"a3": 1.0},
                "scf_model": "frozen_f" if spec.freeze_f else "free"}
    if cfg.nf == 9 and FAIL_F9:
        return {**rec, "status": "CC_NOT_CONVERGED", "e_scf": fake_energy(spec) + 0.5, "scf_converged": True,
                "correlation": {}, "f_purity": {}, "scf_model": "frozen_f"}
    e = fake_energy(spec)
    corr = {"ccsd(t)": -0.5 - (0.01 if spec.basis == "Q" else 0.0)}
    if "ccsdt" in spec.methods:
        corr["ccsdt"] = corr["ccsd(t)"] - (0.001 if cfg.ns == 2 else 0.0005)
    if spec.cv:
        corr = {"val_ccsd(t)": -0.5, "cv_ccsd(t)": -0.6 - (0.0003 if cfg.ns == 2 else 0.0)}
    return {**rec, "status": "COMPLETED", "e_scf": e + 0.5, "scf_converged": True, "correlation": corr,
            "f_purity": {"a3": 1.0}, "scf_model": "free"}


FAIL_F9 = False


def test_route_selection():
    assert rb.route_b_element("Tb", "O") == "Tb" and rb.route_b_element("O", "Pr") == "Pr"
    assert rb.route_b_element("La", "O") is None and rb.route_b_element("Lu", "O") is None
    assert rb.route_b_element("Pr", "F") == "Pr" and rb.route_b_pair("H", "Tb") == ("Tb", "H")
    assert rb.route_b_unavailable("Pr", "I").startswith("ROUTE_B_NOT_AVAILABLE")
    assert rb.route_b_pair("U", "O") == ("U", "O") and rb.route_b_pair("Cl", "Pa") == ("Pa", "Cl")
    assert rb.route_b_unavailable("U", "O") is None
    assert rb.route_b_unavailable("U", "Li").startswith("ROUTE_B_NOT_AVAILABLE")
    assert rb.route_b_pair("Th", "O") is None and rb.route_b_pair("Ac", "O") is None
    assert rb.route_b_unavailable("Th", "O") is None and rb.route_b_unavailable("O", "H") is None


def test_quartic_minimum_of_a_harmonic_well():
    pts = {round(1.76 + 0.02 * i, 4): 0.3 * (1.76 + 0.02 * i - 1.80) ** 2 for i in range(5)}
    mn = rb.quartic_minimum(pts, (158.925343, 15.994915))
    assert mn["r_e"] == pytest.approx(1.80, abs=1e-6) and mn["omega_cm1"] > 0


def test_route_b_end_to_end_with_fake_points(tmp_path, monkeypatch):
    monkeypatch.setattr(__import__(__name__), "FAIL_F9", False)
    rec = rb.run_route_b(element="Tb", output_dir=tmp_path / "rb", point_fn=fake_point)
    assert rec["status"] == "CLEARED"
    n, a = rec["charges"]["neutral"], rec["charges"]["anion"]
    assert n["selection"]["selected"]["label"].startswith("4f8") and "ML=3" in n["selection"]["selected"]["label"]
    assert n["selection"]["minimum"]["r_e"] == pytest.approx(1.80, abs=1e-4)
    assert a["selection"]["minimum"]["r_e"] == pytest.approx(1.85, abs=1e-4)
    t = rec["terms"]
    assert t["ea_cbs_ev"] == pytest.approx(0.04 / H, abs=1e-6)          # same correlation, SCF offset
    assert t["delta_t_ev"] == pytest.approx((-0.0005 + 0.001) / H, abs=1e-9)
    assert t["delta_cv_ev"] == pytest.approx(0.0003 / H, abs=1e-9)
    assert t["delta_so_ev"] == pytest.approx(0.0, abs=1e-12)
    assert rec["ea0_lower_ev"] < rec["ea0_ev"] < rec["ea0_upper_ev"]
    v = rb.final_verdict(rec)
    assert v["outcome"] == "EA" and v["ea_ev"] == rec["ea0_ev"]
    saved = json.loads((tmp_path / "rb" / "route_b.json").read_text())
    assert saved["status"] == "CLEARED"
    # points are cached: a rerun computes nothing
    calls = []
    rb.run_route_b(element="Tb", output_dir=tmp_path / "rb", point_fn=lambda s: calls.append(s) or fake_point(s))
    assert calls == []


def test_unconverged_configuration_far_above_does_not_block(tmp_path, monkeypatch):
    monkeypatch.setattr(__import__(__name__), "FAIL_F9", True)
    rec = rb.run_route_b(element="Tb", output_dir=tmp_path / "rb", point_fn=fake_point)
    # f9 fails CC, its SCF lies 0.2 Eh = 5.4 eV above the lowest SCF: excluded, not blocking
    assert rec["status"] == "CLEARED"


def test_unconverged_configuration_close_in_scf_blocks(tmp_path, monkeypatch):
    monkeypatch.setattr(__import__(__name__), "FAIL_F9", True)
    monkeypatch.setattr(rb, "UNCONVERGED_SCF_MARGIN_EV", 100.0)
    rec = rb.run_route_b(element="Tb", output_dir=tmp_path / "rb", point_fn=fake_point)
    assert rec["status"] == "UNRESOLVED" and "screen" in rec["reason"]
    assert rb.final_verdict(rec)["outcome"] == "UNRESOLVED"


def test_workflow_fails_closed_for_open_f_pairs_outside_the_model(tmp_path):
    from openea_benchmark.workflow import main
    assert main(["--atoms", "Pr", "I", "--output", str(tmp_path), "--quadruples-basis", "cc-pvdz"]) == 0
    verdict = json.loads((tmp_path / "PrI" / "final_verdict.json").read_text())
    assert verdict["final_verdict"]["outcome"] == "UNRESOLVED"
    assert verdict["final_verdict"]["blocking"][0].startswith("ROUTE_B_NOT_AVAILABLE")


def test_workflow_runs_route_b_for_a_lanthanide_monoxide(tmp_path, monkeypatch):
    from openea_benchmark import workflow
    seen = {}

    def fake_run(*, element, output_dir, partner="O"):
        seen["element"] = element
        seen["partner"] = partner
        return {"status": "CLEARED", "ea0_ev": 1.2, "ea0_lower_ev": 1.1, "ea0_upper_ev": 1.3,
                "competitor_widening_ev": {}}
    monkeypatch.setattr(rb, "run_route_b", fake_run)
    assert workflow.main(["--atoms", "Tb", "O", "--output", str(tmp_path), "--quadruples-basis", "cc-pvdz"]) == 0
    verdict = json.loads((tmp_path / "TbO" / "final_verdict.json").read_text())
    assert seen["element"] == "Tb" and seen["partner"] == "O" and verdict["route"] == "B_AXIAL_LN_DIATOMIC"
    assert verdict["outcome"] == "EA" and verdict["final_verdict"]["ea_ev"] == 1.2



def test_general_partner_occupations_and_screen_distance(tmp_path):
    from openea_benchmark.axial import ln_diatomic as d
    from openea_benchmark.axial import ln_oxide as o
    assert d.molecular_closed_per_m("O") == {m: n for m, n in o.CLOSED_PER_M.items()}
    assert d.molecular_closed_per_m("F") == d.molecular_closed_per_m("O")      # F- and O2- are both [Ne]
    assert d.molecular_closed_per_m("H")[0] == 12 and d.molecular_closed_per_m("Cl")[0] == 16
    assert d.metal_valence_electrons("Tb", "F", 0) == 10 and d.metal_valence_electrons("Tb", "O", -1) == 10
    cfg = d.LnXConfig((3, 2, 1, 0, -1, -2, -3), (3,), 1, 0, (2,), ())
    assert cfg.label() == "4f8[a3,2,1,0,-1,-2,-3;b3] 6s1 5d1[a2] ML=5 2S=8" and cfg.spin == 8
    occ = d.molecular_occupation(cfg, "F")
    assert occ[2] == (4, 2) and occ[3] == (1, 1) and occ[0] == (16, 14)   # 3d4d + f + 5d; core + f + 6s
    scan = rb.screen_distance("Tb", "O", tmp_path / "p", fake_point)
    assert scan["status"] == "SCANNED" and scan["r_screen"] == pytest.approx(1.80, abs=0.021)


def test_actinide_ionic_model():
    """[Rn] core with 5f / 7s / 6d: UO = U2+ O2-, the closed 4f below the open 5f in every m block."""
    from openea_benchmark.axial import ln_diatomic as d
    assert d.series_of("U") == "An" and d.series_of("Tb") == "Ln"
    assert d.cv_frozen_orbitals("U") == 30 and d.cv_frozen_orbitals("Tb") == 14
    assert d.metal_valence_electrons("U", "O", 0) == 4 and d.metal_valence_electrons("U", "O", -1) == 5
    assert d.metal_valence_electrons("Pa", "F", 0) == 4
    assert d.closed_per_m(86) == {0: 15, 1: 9, -1: 9, 2: 4, -2: 4, 3: 1, -3: 1}
    assert d.molecular_closed_per_m("O", d.RN_CORE)[0] == 18
    cands = d.screen_candidates("U", "O", 0)
    assert {c.nf for c in cands} == {1, 2, 3, 4} and all(c.series == "An" for c in cands)
    assert all(d.molecular_charge("U", "O", c) == 0 for c in cands)
    cfg = d.LnXConfig((3, 2, 1), (), 1, 0, (), (), "An")
    assert cfg.label() == "5f3[a3,2,1] 7s1 ML=6 2S=4"
    assert d.ion_charge("U", cfg) == 2 and d.molecular_charge("U", "O", cfg) == 0
    occ = d.molecular_occupation(cfg, "O")
    assert occ[3] == (2, 1) and occ[-3] == (1, 1) and occ[0] == (19, 18)
    d_cfg = d.LnXConfig((3, 2), (), 1, 0, (1,), (), "An")
    assert d_cfg.label() == "5f2[a3,2] 7s1 6d1[a1] ML=6 2S=4"
    # lanthanide labels (cache keys) unchanged
    assert d.LnXConfig((3, 2, 1, 0, -1, -2, -3), (3,), 1).label() == "4f8[a3,2,1,0,-1,-2,-3;b3] 6s1 ML=3 2S=7"


def _core_mock(characters):
    """Fake (mol, ints, res): one occupied orbital per character ('M' on the metal, 'X' on the
    partner) in energy order, each a unit vector on its own AO of that atom."""
    from types import SimpleNamespace
    import numpy as np
    n = len(characters)
    metal = [j for j, ch in enumerate(characters) if ch == "M"]
    partner = [j for j, ch in enumerate(characters) if ch != "M"]
    coeff = np.zeros((n, n))
    for ao, j in enumerate(metal + partner):      # metal AOs first, as on the first atom
        coeff[ao, j] = 1.0
    n_metal = len(metal)
    mol = SimpleNamespace(nao_nr=lambda: n,
                          aoslice_by_atom=lambda: np.array([[0, 0, 0, n_metal], [0, 0, n_metal, n]]))
    energies = -np.arange(n, 0, -1, dtype=float)
    res = SimpleNamespace(nocc=(n, n), mo_coeff=(coeff, coeff), mo_energy=(energies, energies))
    return mol, SimpleNamespace(ovlp=np.eye(n)), res


def test_core_valence_frozen_count_keeps_whole_shells():
    """Orbital order of the aDZ SCFs (2026-12-02): TbCl has Cl 1s between Tb 2p and 3s, UO has
    O 1s below U 4f; the frozen count reaches the highest required core orbital of either atom."""
    from openea_benchmark.axial import ln_diatomic as d
    tbcl = "MMMMMXMMMMMMMMMMMMMXXXXMMMMMMMMM"          # Tb 1s..2p, Cl 1s, Tb 3s..3d, 4s, 4p, Cl 2s 2p, Tb 4d ...
    assert d.cv_frozen_count(*_core_mock(tbcl), "Tb", "Cl") == 15
    uo = "M" * 23 + "X" + "M" * 12                    # U [Kr]4d10, O 1s, U 4f (7), 5s, 5p ...
    assert d.cv_frozen_count(*_core_mock(uo), "U", "O") == 31
    tbo = "M" * 14 + "X" + "M" * 10                   # Tb [Ar]3d10, O 1s, Tb 4s ...: unchanged 14
    assert d.cv_frozen_count(*_core_mock(tbo), "Tb", "O") == 14
    assert d.partner_cv_frozen("O") == 0 and d.partner_cv_frozen("Cl") == 1 and d.partner_cv_frozen("Br") == 5


def test_gccsd_memory_counts_blocks_and_mo_vectors():
    from openea_benchmark.axial.soc import GCCSD_OVERHEAD, gccsd_extra_memory_mb
    blocks = 8.0 * (168 ** 4 + 2 * 20 * 168 ** 3) / 1e6
    vectors = 6 * 8.0 * 2890 * 188 ** 2 / 1e6
    assert gccsd_extra_memory_mb(20, 168, 2890, 188) == pytest.approx(GCCSD_OVERHEAD * blocks + vectors)
    assert gccsd_extra_memory_mb(20, 168, None, 188) == pytest.approx(GCCSD_OVERHEAD * blocks)
