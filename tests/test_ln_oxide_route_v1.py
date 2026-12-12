"""Route B (lanthanide monoxides, axial determinants) with a fake point function."""
import json

import math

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
    assert rb.route_b_unavailable("Pr", "Cs") is None and rb.route_b_pair("Cs", "Pr") == ("Pr", "Cs")
    assert rb.route_b_unavailable("Pr", "Rf").startswith("ROUTE_B_NOT_AVAILABLE")
    assert rb.route_b_pair("U", "O") == ("U", "O") and rb.route_b_pair("Cl", "Pa") == ("Pa", "Cl")
    assert rb.route_b_unavailable("U", "O") is None
    assert rb.route_b_unavailable("U", "Cs") is None and rb.route_b_pair("U", "Xe") == ("U", "Xe")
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


def test_workflow_fails_closed_beyond_lr(tmp_path):
    from openea_benchmark.workflow import main
    assert main(["--atoms", "Pr", "Rf", "--output", str(tmp_path), "--quadruples-basis", "cc-pvdz"]) == 2
    verdict = json.loads((tmp_path / "PrRf" / "final_verdict.json").read_text())
    assert verdict["final_verdict"] == "ELEMENT_NOT_SUPPORTED" and verdict["elements"] == {"Rf": "BEYOND_LR"}


@pytest.mark.parametrize("metal", ["Pr", "Tb", "Yb", "U", "Lr"])
def test_every_open_f_pair_up_to_lr_has_a_route_b_model(metal):
    """The element limit is the end of the actinides (2026-12-03): every partner H-Lr of a Route B
    f element has a model, so ``route_b_unavailable`` never fires below Rf."""
    from pyscf.data.elements import ELEMENTS
    missing = [ELEMENTS[z] for z in range(1, 104)
               if rb.route_b_unavailable(metal, ELEMENTS[z]) or not rb.route_b_pair(metal, ELEMENTS[z])]
    assert missing == []
    assert rb.partner_model("Rf") is None


def test_workflow_runs_route_b_for_a_lanthanide_monoxide(tmp_path, monkeypatch):
    from openea_benchmark import workflow
    seen = {}

    def fake_run(*, element, output_dir, partner="O", stop_after=None):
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


def _core_mock(characters, mixed=()):
    """Fake (mol, ints, UHF result): one occupied orbital per character ('M' on the metal, 'X'
    on the partner) in energy order, each a unit vector on its own AO of that atom; orbitals in
    ``mixed`` are spread half and half over both atoms."""
    from types import SimpleNamespace
    import numpy as np
    from openea_benchmark.axial.scf import AxialUHFResult
    n = len(characters)
    metal = [j for j, ch in enumerate(characters) if ch == "M"]
    partner = [j for j, ch in enumerate(characters) if ch != "M"]
    coeff = np.zeros((n, n))
    for ao, j in enumerate(metal + partner):      # metal AOs first, as on the first atom
        coeff[ao, j] = 1.0
    for j in mixed:                                # mix with the first AO of the other atom
        other = len(metal) if characters[j] == "M" else 0
        coeff[other, j] = 1.0
        coeff[:, j] /= np.sqrt(2.0)
    n_metal = len(metal)
    mol = SimpleNamespace(nao_nr=lambda: n,
                          aoslice_by_atom=lambda: np.array([[0, 0, 0, n_metal], [0, 0, n_metal, n]]))
    energies = -np.arange(n, 0, -1, dtype=float)
    labels = np.arange(n) % 3
    res = AxialUHFResult(0.0, True, 0, (coeff, coeff), (energies, energies), (n, n), (labels, labels), 0.0)
    return mol, SimpleNamespace(ovlp=np.eye(n)), res


def _frozen_original_columns(characters, element, partner, cv=False):
    from openea_benchmark.axial import ln_diatomic as d
    mol, ints, res = _core_mock(characters)
    ref, nfz = d.frozen_first(mol, ints, res, element, partner, cv=cv)
    cols = [int(round(-e)) for e in ref.mo_energy[0]]          # energies encode the original column
    n = len(characters)
    return sorted(n - c for c in cols[:nfz]), nfz


def test_frozen_core_is_chosen_per_atom_not_as_the_lowest_n():
    """Orbital order of the aDZ SCFs (2026-12-02): TbCl has Cl 1s between Tb 2p and 3s, UO has
    O 1s below U 4f, and with a heavy partner the partner (n-1)d lies above Tb 5s."""
    from openea_benchmark.axial import ln_diatomic as d
    tbcl = "MMMMMXMMMMMMMMMMMMMXXXXMMMMMMMMM"          # Tb 1s..2p, Cl 1s, Tb 3s..3d, 4s, 4p, Cl 2s 2p, Tb 4d ...
    assert _frozen_original_columns(tbcl, "Tb", "Cl", cv=True) == (list(range(15)), 15)
    uo = "M" * 23 + "X" + "M" * 12                    # U [Kr]4d10, O 1s, U 4f (7), 5s, 5p ...
    frozen, nfz = _frozen_original_columns(uo, "U", "O", cv=True)
    assert nfz == 30 and 23 not in frozen and frozen == list(range(23)) + list(range(24, 31))
    tbo = "M" * 14 + "X" + "M" * 10                   # Tb [Ar]3d10, O 1s, Tb 4s ...: unchanged
    assert _frozen_original_columns(tbo, "Tb", "O", cv=True) == (list(range(14)), 14)
    # TbI valence: Tb [Kr]4d10 (23) and I [Kr]4d10 (23) frozen, Tb 5s (below I 4d) correlated
    tbi = "M" * 14 + "X" * 14 + "M" * 9 + "X" * 4 + "M" + "X" * 5 + "M" * 3
    frozen, nfz = _frozen_original_columns(tbi, "Tb", "I")
    assert nfz == 46 and 41 not in frozen and len(frozen) == 46
    assert d.partner_cv_frozen("O") == 0 and d.partner_cv_frozen("Cl") == 1 and d.partner_cv_frozen("Br") == 14   # no aug-cc-pwCVnZ for Br: core stays frozen
    assert d.partner_cv_frozen("I") == 14 and d.frozen_core_counts("Tb", "I") == (23, 23)


def test_frozen_core_spread_over_both_atoms_is_refused():
    from openea_benchmark.axial import ln_diatomic as d
    mol, ints, res = _core_mock("M" * 14 + "X" + "M" * 10, mixed=(3,))
    with pytest.raises(ValueError, match="not localized"):
        d.frozen_first(mol, ints, res, "Tb", "O", cv=True)


def test_heavy_partners_use_ano_rcc():
    from openea_benchmark.axial import ln_diatomic as d
    assert rb.route_b_pair("Tb", "I") == ("Tb", "I") and rb.route_b_pair("Te", "U") == ("U", "Te")
    assert d.metal_valence_electrons("Tb", "I", 0) == 10 and d.molecular_closed_per_m("I")[0] == 22   # [Xe] + [Xe]: 11 m = 0 orbitals each
    shells = d.partner_basis("I", "T")
    assert isinstance(shells, list) and max(sh[0] for sh in shells) == 4     # VTZP has g functions
    assert d.partner_basis("I", "T", cv=True) == shells


def test_gccsd_memory_counts_blocks_and_mo_vectors():
    from openea_benchmark.axial.soc import GCCSD_OVERHEAD, gccsd_extra_memory_mb
    blocks = 8.0 * (168 ** 4 + 2 * 20 * 168 ** 3) / 1e6
    vectors = 6 * 8.0 * 2890 * 188 ** 2 / 1e6
    assert gccsd_extra_memory_mb(20, 168, 2890, 188) == pytest.approx(GCCSD_OVERHEAD * blocks + vectors)
    assert gccsd_extra_memory_mb(20, 168, None, 188) == pytest.approx(GCCSD_OVERHEAD * blocks)


def test_rest_configuration_reproduces_the_ionic_occupation():
    """TbO 4f8 6s1 as a rest configuration (O valence + 6s by m block) has the ionic model's
    occupation, charge, M_L and spin; the label marks the rest."""
    from openea_benchmark.axial import ln_diatomic as d
    f8 = (3, 2, 1, 0, -1, -2, -3)
    ionic = d.LnXConfig(f8, (3,), 1, 0)
    rest = d.LnXConfig(f8, (3,), rest=((-1, 1, 1), (0, 3, 2), (1, 1, 1)))
    assert d.molecular_occupation(rest, "O", "Tb") == d.molecular_occupation(ionic, "O")
    assert d.molecular_charge("Tb", "O", rest) == 0 == d.molecular_charge("Tb", "O", ionic)
    assert rest.m_l == ionic.m_l == 3 and rest.spin == ionic.spin == 7 and rest.n_rest == 9
    assert rest.label() == "4f8[a3,2,1,0,-1,-2,-3;b3] v[-1:1/1 0:3/2 1:1/1] ML=3 2S=7"
    assert d.rest_electrons("Tb", "O", 0, 8) == 9 and d.rest_electrons("Tb", "Li", -1, 9) == 4
    assert d.noble_core(3) == 2 and d.noble_core(29) == 18 and d.core_per_m("Tb", "Li")[0] == 12


def test_rest_scout_occupation_steps():
    from openea_benchmark.axial import rest_scout as rs
    assert rs.initial_rest(5, 4) == ((-1, 1, 1), (0, 3, 2), (1, 1, 1))
    assert rs.move_electron(((0, 3, 2), (1, 1, 1), (-1, 1, 1)), 0, 0, 2) == ((-1, 1, 1), (0, 2, 2), (1, 1, 1), (2, 1, 0))
    assert rs.rest_spins(9, 4) == [(5, 4), (6, 3)] and rs.rest_spins(2) == [(1, 1), (2, 0)] and rs.rest_spins(5)[-1] == (5, 0)


def fake_scout(element, partner, charge, nf, r):
    """All rest electrons in sigma, unpaired ones alpha (the aufbau scout's record format)."""
    from openea_benchmark.axial import ln_diatomic as d
    from openea_benchmark.axial.rest_scout import rest_spins
    fa, fb = d.f_arrangements(nf)[0]
    n_rest = d.rest_electrons(element, partner, charge, nf)
    sectors = []
    for na, nb in rest_spins(n_rest)[:1]:
        cfg = d.LnXConfig(fa, fb, rest=((0, na, nb),))
        sectors.append({"status": "AUFBAU", "n_rest": [na, nb], "visited": [],
                        "selected": {"rest": [[0, na, nb]], "label": cfg.label(), "e_scf": -100.0 + 0.1 * abs(nf - 9)}})
    return {"element": element, "partner": partner, "charge": charge, "nf": nf, "r": r, "basis": "D",
            "f_alpha": list(fa), "f_beta": list(fb), "n_rest": n_rest, "sectors": sectors, "core": 54}


def fake_point_aufbau(spec):
    """TbLi: f9 lowest for both charges, wells at 3.00 / 3.06 A, EA ~ 0.54 eV before corrections."""
    from openea_benchmark.axial import ln_diatomic as d
    rec = {"spec": {**spec.__dict__, "methods": list(spec.methods)}, "seconds": 0.0}
    if spec.so:
        return {**rec, "status": "COMPLETED", "delta_so_hartree": -0.002, "delta_so_hf_hartree": -0.0019,
                "omega_twice": 1}
    cfg = rb._config(spec)
    anion = d.molecular_charge(spec.element, spec.partner, cfg) == -1
    e = (-100.0 - (0.02 if anion else 0.0) + 0.004 * (cfg.nf == 9 and 6 - cfg.m_l) + 0.2 * abs(cfg.nf - 9)
         + 0.3 * (spec.r - (3.06 if anion else 3.00)) ** 2)
    if not spec.methods:
        return {**rec, "status": "COMPLETED", "e_scf": e + 0.5, "scf_converged": True, "correlation": {},
                "f_purity": {"a3": 1.0}, "scf_model": "frozen_f" if spec.freeze_f else "free"}
    corr = {"ccsd(t)": -0.5}
    if "ccsdt" in spec.methods:
        corr["ccsdt"] = -0.5005
    if spec.cv:
        corr = {"val_ccsd(t)": -0.5, "cv_ccsd(t)": -0.6}
    return {**rec, "status": "COMPLETED", "e_scf": e + 0.5, "scf_converged": True, "correlation": corr,
            "f_purity": {"a3": 1.0}, "scf_model": "free"}


def test_aufbau_partner_route_end_to_end_with_fake_points(tmp_path):
    assert rb.partner_model("Li") == "aufbau" and rb.partner_model("O") == "ionic" and rb.partner_model("Cs") == "aufbau"
    assert rb.route_b_pair("Li", "Tb") == ("Tb", "Li") and rb.scout_f_counts("Tb", "Li", 0) == [7, 8, 9, 10]
    assert rb.covalent_distance("Tb", "Li") == pytest.approx(3.22, abs=0.011)
    rec = rb.run_route_b(element="Tb", partner="Li", output_dir=tmp_path / "rb", point_fn=fake_point_aufbau,
                         scout_fn=fake_scout)
    assert rec["status"] == "CLEARED" and rec["partner_model"] == "aufbau"
    assert rec["screen_distance"]["r_screen"] == pytest.approx(3.0, abs=0.021)
    sel = {role: c["selection"]["selected"]["label"] for role, c in rec["charges"].items()}
    assert sel["neutral"].startswith("4f9[") and " v[0:" in sel["neutral"] and sel["anion"].startswith("4f9[")
    assert len(rec["scouts"]) == 8 and all(s["status"] == "COMPLETED" for s in rec["scouts"])
    assert 0.3 < rec["ea0_ev"] < 0.8
    cached = {p.name for p in (tmp_path / "rb" / "points").iterdir() if p.name.startswith("scout_")}
    assert f"scout_TbLi_q-1_f9_{rec['screen_distance']['r_screen']:.4f}.json" in cached


def test_partner_core_correlated_only_with_a_core_valence_basis():
    from openea_benchmark.axial import ln_diatomic as d
    assert d.partner_core_basis("O") and d.partner_cv_frozen("O") == 0
    assert not d.partner_core_basis("Li") and d.partner_cv_frozen("Li") == d.frozen_core_counts("Tb", "Li")[1] == 1
    assert d.partner_uses_ano("K") and d.partner_cv_frozen("K") == 5      # no aug-cc-pVnZ: ANO-RCC (core functions)
    assert d.partner_basis("Br", "T", cv=True) == "aug-cc-pvtz" and d.partner_basis("Cl", "T", cv=True) == "aug-cc-pwcvtz"


def test_rest_sector_signature_ignores_the_mirror():
    from openea_benchmark.axial.ln_diatomic import LnXConfig
    a = LnXConfig((3,), rest=((-1, 1, 0), (0, 3, 1), (1, 2, 0)))
    b = LnXConfig((-3,), rest=((-1, 2, 0), (0, 3, 1), (1, 1, 0)))
    c = LnXConfig((3,), rest=((0, 3, 1), (1, 3, 0)))
    assert a.rest_signature() == b.rest_signature() != c.rest_signature()


def test_screen_keeps_every_rest_sector_within_the_scf_window(tmp_path):
    """UHF favours high rest spin: per rest sector the two lowest go to CCSD(T), not only the four
    lowest of the f count (which would all be high spin)."""
    from openea_benchmark.axial import ln_diatomic as d
    high, low = ((0, 3, 1), (1, 2, 0)), ((0, 2, 2), (1, 1, 1))
    cfgs = [d.LnXConfig(fa, fb, rest=r) for r in (high, low) for fa, fb in d.f_arrangements(8)[:4]]
    cc_labels = []

    def fn(spec):
        cfg = rb._config(spec)
        e = -100.0 + (0.0 if cfg.rest == high else 1.0 / 27.211386245988) + 0.001 * (3 - cfg.m_l)
        if spec.methods:
            cc_labels.append(cfg.label())
        return {"spec": {**spec.__dict__, "methods": list(spec.methods)}, "status": "COMPLETED", "e_scf": e,
                "scf_converged": True, "correlation": {"ccsd(t)": -0.5}, "f_purity": {"a3": 1.0}, "scf_model": "free"}
    out = rb.screen_charge("Tb", 0, tmp_path, fn, partner="C", r_screen=2.0, cfgs=cfgs)
    assert out["status"] == "SCREENED" and len(cc_labels) == 4
    assert sum(" v[0:3/1" in lab for lab in cc_labels) == 2 and sum(" v[0:2/2" in lab for lab in cc_labels) == 2


def test_two_open_shells_configuration_and_pairs():
    from openea_benchmark.axial import ln_diatomic as d
    f8 = (3, 2, 1, 0, -1, -2, -3)
    cfg = d.LnXConfig(f8, (3,), rest=((0, 2, 1), (1, 1, 1)), p_shell="3d", p_alpha=(2, 1, 0, -1, -2), p_beta=(2,))
    assert cfg.label() == "4f8[a3,2,1,0,-1,-2,-3;b3] X3d6[a2,1,0,-1,-2;b2] v[0:2/1 1:1/1] ML=7 2S=11"
    assert d.molecular_charge("Tb", "Fe", cfg) == 0 and d.rest_electrons("Tb", "Fe", 0, 8, 6) == 5
    occ = d.molecular_occupation(cfg, "Fe", "Tb")
    assert occ[2] == (2 + 1 + 1, 2 + 1) and occ[-2] == (2 + 1 + 1, 2)   # [Xe] 3d 4d; f alpha; Fe d (beta m = 2)
    assert d.partner_shell("Fe") == "3d" and d.partner_shell("Gd") == "4f" and d.partner_shell("Cu") == ""
    assert rb.partner_counts("Fe") == [6, 7, 8] and rb.partner_counts("Ni") == [8, 9, 10]
    assert rb.partner_counts("Tb") == [7, 8, 9, 10] and rb.partner_counts("La") == [0, 1, 2]
    assert rb.partner_counts("Th") == [0, 1, 2, 3]          # Th 6d2 7s2 is f0
    assert rb.route_b_pair("Gd", "Tb") == ("Tb", "Gd") == rb.route_b_pair("Tb", "Gd")
    assert rb.route_b_pair("Tb", "Tb") == ("Tb", "Tb") and rb.route_b_pair("Fe", "U") == ("U", "Fe")
    assert rb.partner_model("Fe") == "open_shell" and rb.partner_model("Cu") == "aufbau"
    assert d.shell_arrangements(2, 6)[0] == ((2, 1, 0, -1, -2), (2,))
    from openea_benchmark.axial.rest_scout import partner_arrangement
    assert partner_arrangement("Fe", 6, -1) == ("3d", (2,), (2, 1, 0, -1, -2))


def fake_scout_open(element, partner, charge, nf, r, n_p=0, orient=1):
    """Partner shell parallel lower; rest all sigma."""
    from openea_benchmark.axial import ln_diatomic as d
    from openea_benchmark.axial.rest_scout import partner_arrangement, rest_spins
    fa, fb = d.f_arrangements(nf)[0]
    shell, pa, pb = partner_arrangement(partner, n_p, orient)
    n_rest = d.rest_electrons(element, partner, charge, nf, n_p)
    sectors = []
    if n_rest >= 0:
        na, nb = rest_spins(n_rest)[0]
        sectors.append({"status": "AUFBAU", "n_rest": [na, nb], "visited": [],
                        "selected": {"rest": [[0, na, nb]] if n_rest else [], "label": "x",
                                     "e_scf": -100.0 + 0.1 * abs(nf - 9) + 0.05 * abs(n_p - 7) + (0.02 if orient < 0 else 0)}})
    return {"element": element, "partner": partner, "charge": charge, "nf": nf, "r": r, "basis": "D",
            "f_alpha": list(fa), "f_beta": list(fb), "n_rest": n_rest, "sectors": sectors, "core": 54,
            "p_shell": shell, "p_alpha": list(pa), "p_beta": list(pb), "n_p": n_p, "orient": orient}


def fake_point_open(spec):
    from openea_benchmark.axial import ln_diatomic as d
    rec = {"spec": {**spec.__dict__, "methods": list(spec.methods)}, "seconds": 0.0}
    if spec.so:
        return {**rec, "status": "COMPLETED", "delta_so_hartree": -0.002, "delta_so_hf_hartree": -0.0019, "omega_twice": 1}
    cfg = rb._config(spec)
    anion = d.molecular_charge(spec.element, spec.partner, cfg) == -1
    e = (-100.0 - (0.03 if anion else 0.0) + 0.2 * abs(cfg.nf - 9) + 0.1 * abs(cfg.n_p - 7)
         + (0.01 if len(cfg.p_beta) > len(cfg.p_alpha) else 0.0) + 0.002 * (10 - cfg.m_l) * (cfg.nf == 9)
         + 0.3 * (spec.r - (2.80 if anion else 2.75)) ** 2)
    corr = {"ccsd(t)": -0.5}
    if "ccsdt" in spec.methods:
        corr["ccsdt"] = -0.5005
    if spec.cv:
        corr = {"val_ccsd(t)": -0.5, "cv_ccsd(t)": -0.6}
    return {**rec, "status": "COMPLETED", "e_scf": e + 0.5, "scf_converged": True,
            "correlation": corr if spec.methods else {}, "f_purity": {"a3": 1.0}, "scf_model": "free"}


def test_open_shell_partner_route_end_to_end_with_fake_points(tmp_path):
    rec = rb.run_route_b(element="Tb", partner="Fe", output_dir=tmp_path / "rb", point_fn=fake_point_open,
                         scout_fn=fake_scout_open)
    assert rec["status"] == "CLEARED" and rec["partner_model"] == "open_shell"
    sel = {role: c["selection"]["selected"]["label"] for role, c in rec["charges"].items()}
    assert all(lab.startswith("4f9[") and " X3d7[" in lab for lab in sel.values())
    names = {p.name for p in (tmp_path / "rb" / "points").iterdir() if p.name.startswith("scout_")}
    assert any("_p7+_" in n for n in names) and any("_p7-_" in n for n in names)


def test_open_shell_screen_budget_from_the_first_scout_and_after_the_scouts(tmp_path, monkeypatch):
    """Two open shells: the first scout's configurations x the scouts of a charge estimate the
    screen; beyond twice the budget nothing else is computed (no scan, no scouts); within it the
    scouted configurations are counted and a screen beyond the budget is not started."""
    scouted, points = [], []

    def scout(*a, **kw):
        scouted.append(a)
        return fake_scout_open(*a, **kw)
    rec = rb.run_route_b(element="Tb", partner="Fe", output_dir=tmp_path / "est", point_fn=fake_point_open,
                         scout_fn=scout)
    est = rec["screen_size"]["counted"]
    monkeypatch.setattr(rb, "MAX_SCREEN_CONFIGURATIONS", 1)
    scouted.clear()
    rec = rb.run_route_b(element="Tb", partner="Fe", output_dir=tmp_path / "a", scout_fn=scout,
                         point_fn=lambda s: points.append(s) or fake_point_open(s))
    assert rec["reason"].startswith("SCREEN_TOO_LARGE: estimated") and len(scouted) == 1 and not points
    first = rec["screen_size"]["estimated"]
    monkeypatch.setattr(rb, "MAX_SCREEN_CONFIGURATIONS", int(max(first.values()) / 2) + 1)   # estimate passes
    if max(est.values()) > rb.MAX_SCREEN_CONFIGURATIONS:
        rec = rb.run_route_b(element="Tb", partner="Fe", output_dir=tmp_path / "b", scout_fn=scout,
                             point_fn=lambda s: points.append(s) or fake_point_open(s))
        assert rec["reason"].startswith("SCREEN_TOO_LARGE: counted") and len(scouted) > 1
        assert "screen_distance" in rec and "charges" not in rec      # scan and scouts, no screen point
        assert len({json.dumps(s.config, sort_keys=True) for s in points}) == 1   # only the scan reference


def test_metal_ion_spin_excludes_rest_and_partner_shell():
    """The metal ion of a rest / two-shell configuration has only its own f (s, d) spin (TbLi f9
    v[0:2/1]: Tb2+ 4f9 2S=5, not the molecule's 2S=6, which PySCF refused for 63 electrons)."""
    from openea_benchmark.axial import ln_diatomic as d
    cfg = d.LnXConfig((3, 2, 1, 0, -1, -2, -3), (3, 2), rest=((0, 2, 1),))
    assert cfg.metal_spin == 5 and cfg.spin == 6 and d.ion_charge("Tb", cfg) == 2
    two = d.LnXConfig((3, 2, 1, 0, -1, -2, -3), (3,), rest=((0, 1, 0),), p_shell="3d", p_alpha=(2, 1, 0, -1, -2), p_beta=(2, 1))
    assert two.metal_spin == 6 and two.spin == 10


@pytest.mark.parametrize("partner", ["Li", "C", "Fe", "Gd", "Cu", "Xe", "He", "Cs", "Hg", "Pb", "W", "Fr", "Th"])
def test_scouted_configurations_are_consistent_for_pyscf(partner):
    """Electron count and 2S have the same parity for the metal ion, the partner ion and the
    molecule of every configuration the screen builds from scout records (the PySCF check
    that the fake-point tests never reach)."""
    from openea_benchmark.axial import ln_diatomic as d
    scouts = []
    for q in (0, -1):
        for nf in rb.scout_f_counts("Tb", partner, q):
            for n_p in rb.partner_counts(partner):
                for orient in ((1, -1) if d.partner_shell(partner) else (1,)):
                    rec = fake_scout_open("Tb", partner, q, nf, 3.0, n_p, orient)
                    scouts.append({"status": "COMPLETED", **rec})
    for q in (0, -1):
        cfgs = rb.scout_configurations("Tb", partner, q, scouts)
        assert cfgs
        for cfg in cfgs:
            assert (65 - d.ion_charge("Tb", cfg) - cfg.metal_spin) % 2 == 0
            assert (65 + d.atomic_number(partner) - q - cfg.spin) % 2 == 0
            if cfg.p_shell:
                n_partner = d.atomic_number(partner) - (d.atomic_number(partner) - d.partner_shell_core(partner) - cfg.n_p)
                assert (n_partner - (len(cfg.p_alpha) - len(cfg.p_beta))) % 2 == 0


def test_partner_cores_and_frozen_cores_beyond_xe():
    """Beyond Xe (2026-12-03): Hf-At on a [Xe]4f14 core, Fr Ra on [Rn], noble gases all core;
    valence frozen cores from ``heavy_elements``, core-valence [Kr]4d10 (Cs-Rn) / +4f14 (Fr Ra)."""
    from openea_benchmark.axial import ln_diatomic as d
    cores = {x: d.partner_core(d.atomic_number(x)) for x in
             ("He", "Ar", "Xe", "Cs", "Ba", "Hf", "Pt", "Hg", "Pb", "At", "Rn", "Fr", "Ra")}
    assert cores == {"He": 2, "Ar": 18, "Xe": 54, "Cs": 54, "Ba": 54, "Hf": 68, "Pt": 68, "Hg": 78, "Pb": 78,
                     "At": 78, "Rn": 86, "Fr": 86, "Ra": 86}
    assert [d.partner_core(z) for z in (28, 29, 30, 35, 36, 46, 47, 53)] == [18, 28, 28, 28, 36, 36, 46, 46]
    assert d.closed_per_l(68) == {0: 5, 1: 4, 2: 2, 3: 1} and d.closed_per_m(68)[3] == 1
    assert d.closed_per_l(78) == {0: 5, 1: 4, 2: 3, 3: 1} and d.closed_per_m(46)[2] == 2 and d.closed_per_m(78)[2] == 4    # 3d 4d 5d + 4f
    assert d.rest_electrons("Tb", "Pb", 0, 8) == 3 + 4 and d.rest_electrons("Tb", "Xe", -1, 8) == 4
    assert d.rest_electrons("Tb", "Cu", 0, 9) == 2 + 1 and d.rest_electrons("Tb", "Hg", 0, 9) == 2 + 2
    assert d.rest_electrons("U", "Fr", 0, 3) == 3 + 1
    assert d.partner_shell("W") == "5d" and d.partner_shell_core("W") == 68
    assert rb.partner_counts("Hf") == [2, 3, 4] and rb.partner_counts("W") == [4, 5, 6] and rb.partner_counts("Pt") == [8, 9, 10]
    assert {x: rb.partner_model(x) for x in ("Cs", "Hg", "Tl", "Xe", "Rn", "Fr", "At", "Po", "Bi", "Ta")} == {
        "Cs": "aufbau", "Hg": "aufbau", "Tl": "aufbau", "Xe": "aufbau", "Rn": "aufbau", "Fr": "aufbau",
        "At": "ionic", "Po": "ionic", "Bi": "ionic", "Ta": "open_shell"}
    assert d.molecular_closed_per_m("At")[0] == 11 + 15            # [Xe] + [Rn] (At-: 4f 5d 6s 6p closed)
    assert d.metal_valence_electrons("Tb", "Bi", 0) == 8
    assert d.frozen_core_counts("Tb", "Pb") == (23, 39) and d.frozen_core_counts("Tb", "Hf") == (23, 34)
    assert d.frozen_core_counts("Tb", "Cs") == (23, 27) and d.frozen_core_counts("U", "Ra") == (39, 43)
    assert d.frozen_core_counts("Tb", "Hg", cv=True) == (14, 23) and d.frozen_core_counts("Tb", "Ra", cv=True) == (14, 30)
    assert d.partner_cv_frozen("Xe") == 14 and d.partner_cv_frozen("Rn") == 23 and d.partner_cv_frozen("He") == 0
    assert d.partner_cv_frozen("Kr") == d.frozen_core_counts("Tb", "Kr")[1] == 14    # no pwCV for Kr: core frozen
    shells = d.partner_basis("Rn", "D")
    assert isinstance(shells, list) and d.partner_basis("Rn", "D", cv=True) == shells


def test_scout_frontier_takes_the_f_orbitals_before_the_core():
    """A partner 4f14 core orbital above an occupied metal 4f (Hf, Ta) is core, not rest: the f
    orbitals of a block are picked by f weight before the lowest ones are counted as core."""
    import types

    import numpy as np
    from openea_benchmark.axial import rest_scout as rs
    from openea_benchmark.axial.ln_diatomic import LnXConfig
    c = np.eye(4)
    c[0, 2], c[2, 2] = np.sqrt(0.1), np.sqrt(0.9)      # rest orbital with a little metal f
    st = types.SimpleNamespace(element="Tb", partner="Hf", ints=types.SimpleNamespace(ovlp=np.eye(4)),
                               f_mask=np.array([True, False, False, False]), p_mask=None)
    # m = 3 block: metal 4f (-2.0), Hf 4f core (-1.0, one m = 3 orbital of [Xe]4f14), rest (-0.5); virtual 0.2
    res = types.SimpleNamespace(mo_coeff=(c, c), mo_energy=([-2.0, -1.0, -0.5, 0.2],) * 2,
                                mo_m=([3, 3, 3, 3],) * 2, nocc=(3, 3))
    out = rs.frontier(st, res, LnXConfig((3,), ()))
    assert out[0]["homo"] == (-0.5, 3) and out[0]["lumo"] == (0.2, 3)


def fake_point_vdw(spec):
    """Tb-Xe: SCF repulsive at every distance, CCSD(T) wells at 4.60 (neutral) / 4.50 A (anion)."""
    import math

    from openea_benchmark.axial import ln_diatomic as d
    rec = {"spec": {**spec.__dict__, "methods": list(spec.methods)}, "seconds": 0.0}
    if spec.so:
        return {**rec, "status": "COMPLETED", "delta_so_hartree": -0.002, "delta_so_hf_hartree": -0.0019,
                "omega_twice": 1}
    cfg = rb._config(spec)
    anion = d.molecular_charge(spec.element, spec.partner, cfg) == -1
    wall = 0.05 * math.exp(-2.0 * (spec.r - 3.0))
    well = -100.0 - (0.01 if anion else 0.0) + 0.2 * abs(cfg.nf - 9) + 0.002 * (cfg.nf == 9 and 6 - cfg.m_l) \
        + 0.01 * (spec.r - (4.50 if anion else 4.60)) ** 2
    e_scf = well + 0.5 + wall + 0.02          # monotonic in r over the whole grid
    if not spec.methods:
        return {**rec, "status": "COMPLETED", "e_scf": e_scf, "scf_converged": True, "correlation": {},
                "f_purity": {"a3": 1.0}, "scf_model": "frozen_f" if spec.freeze_f else "free"}
    corr = {"ccsd(t)": well - e_scf}
    if "ccsdt" in spec.methods:
        corr["ccsdt"] = corr["ccsd(t)"] - 0.0005
    if spec.cv:
        corr = {"val_ccsd(t)": -0.5, "cv_ccsd(t)": -0.6}
    return {**rec, "status": "COMPLETED", "e_scf": e_scf, "scf_converged": True, "correlation": corr,
            "f_purity": {"a3": 1.0}, "scf_model": "free"}


def test_correlated_screen_scan_when_the_scf_scan_has_no_minimum(tmp_path):
    from openea_benchmark.axial.ln_diatomic import LnXConfig
    ref = LnXConfig((3, 2, 1, 0, -1, -2, -3), (3, 2), rest=((0, 1, 1),))
    grid = tuple(round(3.34 + 0.1 * i, 2) for i in range(-7, 8))
    scf = rb.screen_distance("Tb", "Xe", tmp_path, fake_point_vdw, ref=ref, grid=grid)
    assert scf["status"] == "MINIMUM_AT_SCAN_EDGE" and scf["edge"] == "outer" and scf["energy"] == "scf"
    scan = rb.bound_screen_distance("Tb", "Xe", tmp_path, fake_point_vdw, ref=ref, grid=grid)
    assert scan["status"] == "SCANNED" and scan["energy"] == "ccsd(t)" and scan["scf_scan"]["edge"] == "outer"
    assert scan["r_screen"] == pytest.approx(4.60, abs=0.021) and "4.64" in scan["points"] and scan["weak"]
    bonded = rb.bound_screen_distance("Tb", "O", tmp_path / "o", fake_point)     # SCF minimum inside: 3 CC points
    assert bonded["energy"] == "ccsd(t)" and len(bonded["points"]) == 3 and bonded["r_screen"] == pytest.approx(1.80, abs=0.021)
    assert not bonded["weak"]


def test_noble_gas_partner_route_end_to_end_with_fake_points(tmp_path):
    rec = rb.run_route_b(element="Tb", partner="Xe", output_dir=tmp_path / "rb", point_fn=fake_point_vdw,
                         scout_fn=fake_scout)
    assert rec["status"] == "CLEARED" and rec["partner_model"] == "aufbau"
    assert rec["screen_distance"]["energy"] == "ccsd(t)" and rec["screen_distance"]["r_screen"] == pytest.approx(4.6, abs=0.03)
    r_e = {role: c["selection"]["minimum"]["r_e"] for role, c in rec["charges"].items()}
    assert r_e["neutral"] == pytest.approx(4.60, abs=0.01) and r_e["anion"] == pytest.approx(4.50, abs=0.01)
    assert all(c["screen"]["walk_step"] == rb.WALK_STEP_WEAK_ANGSTROM for c in rec["charges"].values())
    assert 0.1 < rec["ea0_ev"] < 0.5


def test_correlated_screen_scan_descends_from_a_misplaced_scf_minimum(tmp_path):
    """Closed-shell partner: a shallow SCF minimum far out (3.90 A), the CCSD(T) one at 3.30 A,
    beyond the 0.6 A reach of the aTZ walk; the aDZ descent finds it."""
    from openea_benchmark.axial.ln_diatomic import LnXConfig

    def fn(spec):
        rec = {"spec": {**spec.__dict__, "methods": list(spec.methods)}, "status": "COMPLETED",
               "scf_converged": True, "f_purity": {"a3": 1.0}, "scf_model": "frozen_f"}
        e_scf = -100.0 + 0.002 * (spec.r - 3.90) ** 2
        total_e = -100.5 + 0.05 * (spec.r - 3.30) ** 2
        return {**rec, "e_scf": e_scf, "correlation": {"ccsd(t)": total_e - e_scf} if spec.methods else {}}
    ref = LnXConfig((3, 2, 1, 0, -1, -2, -3), (3, 2), rest=((0, 1, 1),))
    grid = tuple(round(3.34 + 0.1 * i, 2) for i in range(-7, 8))
    scan = rb.bound_screen_distance("Tb", "Zn", tmp_path, fn, ref=ref, grid=grid)
    assert scan["scf_scan"]["status"] == "SCANNED" and scan["scf_scan"]["r_screen"] == pytest.approx(3.90, abs=0.021)
    assert scan["status"] == "SCANNED" and scan["r_screen"] == pytest.approx(3.30, abs=0.021) and scan["weak"]


def _curve_fn(total_of_r, calls):
    """Fake points: SCF repulsive everywhere, CCSD(T) total energy ``total_of_r``; CC radii logged."""
    def fn(spec):
        rec = {"spec": {**spec.__dict__, "methods": list(spec.methods)}, "status": "COMPLETED",
               "scf_converged": True, "f_purity": {"a3": 1.0}, "scf_model": "frozen_f"}
        e_scf = -100.0 + 0.05 * math.exp(-2.0 * (spec.r - 3.0))
        if spec.methods:
            calls.append(spec.r)
        return {**rec, "e_scf": e_scf,
                "correlation": {"ccsd(t)": total_of_r(spec.r) - e_scf} if spec.methods else {}}
    return fn


def test_correlated_descent_brackets_a_far_dispersion_minimum_with_a_doubling_stride(tmp_path):
    """TbXe-like (coverage sweep 2026-12-04): SCF minimum at the outer scan edge (4.04 A), the
    CCSD(T) well 2 A further out; the stride doubles while the lowest point is on the edge, then
    the parabola vertex and the lattice neighbours refine it (old 0.1 A descent: 24 CC points, now 11)."""
    from openea_benchmark.axial.ln_diatomic import LnXConfig
    calls: list = []
    fn = _curve_fn(lambda r: -100.5 + 0.004 * (r - 6.10) ** 2, calls)
    ref = LnXConfig((3, 2, 1, 0, -1, -2, -3), (3, 2), rest=((0, 1, 1),))
    grid = tuple(round(3.34 + 0.1 * i, 2) for i in range(-7, 8))
    scan = rb.bound_screen_distance("Tb", "Xe", tmp_path, fn, ref=ref, grid=grid)
    assert scan["scf_scan"]["r_screen"] == pytest.approx(4.04) and scan["scf_scan"]["edge"] == "outer"
    assert scan["status"] == "SCANNED" and scan["r_screen"] == pytest.approx(6.10, abs=0.021) and scan["weak"]
    assert {"6.04", "6.14"} <= set(scan["points"]) and len(set(calls)) == scan["cc_points"] <= 11
    assert all(abs((r - 4.04) / 0.1 - round((r - 4.04) / 0.1)) < 1e-6 for r in calls)    # one lattice: cache reuse


def test_correlated_descent_of_a_dissociative_curve_stops_at_the_extension_limit(tmp_path):
    """CCSD(T) falling over the whole range (no bound complex within the screen range): the
    doubling stride reaches r0 + CORRELATED_SCAN_EXTENSION_ANGSTROM in a few rounds; reported
    with the edge, never past the limit."""
    from openea_benchmark.axial.ln_diatomic import LnXConfig
    calls: list = []
    fn = _curve_fn(lambda r: -100.5 + 0.2 * math.exp(-1.5 * (r - 3.0)), calls)
    ref = LnXConfig((3, 2, 1, 0, -1, -2, -3), (3, 2), rest=((0, 1, 1),))
    grid = tuple(round(3.34 + 0.1 * i, 2) for i in range(-7, 8))
    scan = rb.bound_screen_distance("Tb", "Xe", tmp_path, fn, ref=ref, grid=grid)
    limit = 4.04 + rb.CORRELATED_SCAN_EXTENSION_ANGSTROM
    assert scan["status"] == "MINIMUM_AT_SCAN_EDGE" and scan["edge"] == "outer" and scan["energy"] == "ccsd(t)"
    assert scan["r_screen"] == pytest.approx(limit) and max(calls) == pytest.approx(limit)
    assert len(set(calls)) <= 8 and scan["weak"]


def test_correlated_descent_inward_respects_the_minimum_distance(tmp_path):
    """Inner edge: the stride doubles towards short R but never below CORRELATED_SCAN_R_MIN_ANGSTROM;
    every point stays on the lattice of the SCF start."""
    calls: list = []

    def fn(spec):
        rec = {"spec": {**spec.__dict__, "methods": list(spec.methods)}, "status": "COMPLETED",
               "scf_converged": True, "f_purity": {"a3": 1.0}, "scf_model": "frozen_f"}
        e_scf = -100.0 + 0.002 * (spec.r - 2.30) ** 2
        if spec.methods:
            calls.append(spec.r)
        return {**rec, "e_scf": e_scf,
                "correlation": {"ccsd(t)": -100.5 - 0.1 * (2.30 - spec.r) - e_scf} if spec.methods else {}}
    scan = rb.bound_screen_distance("Tb", "O", tmp_path, fn)
    assert scan["edge"] == "inner" and min(calls) >= rb.CORRELATED_SCAN_R_MIN_ANGSTROM - 1e-9
    assert scan["r_screen"] == pytest.approx(min(calls), abs=0.011) and min(calls) < 1.11
    assert all(abs((r - 2.30) / 0.1 - round((r - 2.30) / 0.1)) < 1e-6 for r in calls)


def test_point_exception_is_recorded_not_cached_and_not_raised(tmp_path, monkeypatch):
    """An exception inside a point (PySCF error, GCCSD MemoryError) becomes a POINT_ERROR record
    that is not cached (a rerun retries it); it never reaches the point pool, which would re-raise
    it and end the whole run without a verdict."""
    def boom(spec):
        raise MemoryError("GCCSD integrals need 999 GB")
    monkeypatch.setattr(rb, "_compute_point", boom)
    spec = rb.PointSpec("Tb", {"f_alpha": [3]}, 2.0, "D")
    rec = rb.cached_point(spec, tmp_path, rb.compute_point)
    assert rec["status"].startswith("POINT_ERROR: MemoryError") and "traceback" in rec
    assert not any(tmp_path.iterdir())


def test_route_b_fails_closed_when_a_charge_chain_or_the_walk_fails(tmp_path):
    def walk_fails(spec):
        if spec.basis == "T" and not spec.cv:
            return {"spec": {**spec.__dict__, "methods": list(spec.methods)}, "status": "CC_NOT_CONVERGED",
                    "e_scf": -100.0, "correlation": {}, "f_purity": {}, "scf_model": "free"}
        return fake_point(spec)
    rec = rb.run_route_b(element="Tb", output_dir=tmp_path / "w", point_fn=walk_fails)
    assert rec["status"] == "UNRESOLVED" and "WALK_FAILED" in rec["reason"]

    def anion_crashes(spec):
        cfg = LnConfig(**{k: tuple(v) if isinstance(v, list) else v for k, v in spec.config.items()})
        if cfg.nf + cfg.ns + cfg.nd == 65 - 54 - 1 and spec.methods:
            raise KeyError("boom")
        return fake_point(spec)
    rec = rb.run_route_b(element="Tb", output_dir=tmp_path / "c", point_fn=anion_crashes)
    assert rec["status"] == "UNRESOLVED" and "anion error: KeyError" in rec["reason"]
    # fail fast: the neutral charge stops after its screen (it used to run to its R_e energies)
    assert rec["charges"]["neutral"]["status"] == "NOT_CONTINUED" and "selection" not in rec["charges"]["neutral"]


def test_route_b_does_not_continue_a_charge_when_the_other_screen_fails(tmp_path):
    """Phases: no SO, aTZ or aQZ point for either charge once one screen is unresolved
    (TbF 2026-12-08 computed the anion's whole R_e stage with the neutral screen blocked)."""
    calls = []

    def anion_cc_fails(spec):
        calls.append(spec)
        cfg = LnConfig(**{k: tuple(v) if isinstance(v, list) else v for k, v in spec.config.items()})
        if cfg.nf + cfg.ns + cfg.nd == 65 - 54 - 1 and spec.methods and spec.basis == "D":
            return {"spec": {**spec.__dict__, "methods": list(spec.methods)}, "status": "CC_NOT_CONVERGED",
                    "e_scf": fake_energy(spec) + 0.5, "scf_converged": True, "correlation": {}, "f_purity": {},
                    "scf_model": "free"}
        return fake_point(spec)
    rec = rb.run_route_b(element="Tb", output_dir=tmp_path / "rb", point_fn=anion_cc_fails)
    assert rec["status"] == "UNRESOLVED" and rec["reason"].startswith("anion screen:")
    assert rec["charges"]["neutral"]["screen"]["status"] == "SCREENED"
    assert rec["charges"]["neutral"]["status"] == "NOT_CONTINUED"
    assert "after the screen: anion unresolved" in rec["charges"]["neutral"]["reason"]
    assert not any(s.so or s.basis != "D" for s in calls)


def test_screen_beyond_the_budget_is_not_started(tmp_path, monkeypatch):
    """TbO has 56 / 110 configurations: a budget of 100 stops the route before any point."""
    calls = []
    monkeypatch.setattr(rb, "MAX_SCREEN_CONFIGURATIONS", 100)
    rec = rb.run_route_b(element="Tb", output_dir=tmp_path / "rb", point_fn=lambda s: calls.append(s) or fake_point(s))
    assert rec["status"] == "UNRESOLVED" and rec["reason"].startswith("SCREEN_TOO_LARGE: counted")
    assert rec["screen_size"]["counted"] == {"neutral": 56, "anion": 110} and not calls
    assert json.loads((tmp_path / "rb" / "route_b.json").read_text())["status"] == "UNRESOLVED"
    assert rb.final_verdict(rec)["outcome"] == "UNRESOLVED"
    monkeypatch.setattr(rb, "MAX_SCREEN_CONFIGURATIONS", 0)       # 0: no limit
    assert rb.run_route_b(element="Tb", output_dir=tmp_path / "nolimit", point_fn=fake_point)["status"] == "CLEARED"


def test_route_b_stops_after_the_so_ranking_for_sweeps(tmp_path):
    seen = []

    def fn(spec):
        seen.append(spec.basis)
        return fake_point(spec)
    rec = rb.run_route_b(element="Tb", output_dir=tmp_path / "s", point_fn=fn, stop_after="so")
    assert rec["status"] == "STOPPED_AFTER_SO" and "T" not in seen and "Q" not in seen
    assert all(c["selection"]["status"] == "SO_RANKED" and c["selection"]["ranked"] for c in rec["charges"].values())
    rec = rb.run_route_b(element="Tb", output_dir=tmp_path / "s", point_fn=fn, stop_after="screen")
    assert rec["status"] == "STOPPED_AFTER_SCREEN" and "selection" not in rec["charges"]["neutral"]
    with pytest.raises(ValueError):
        rb.run_route_b(element="Tb", output_dir=tmp_path / "x", point_fn=fn, stop_after="walk")


def test_workflow_route_b_stop_options_for_coverage_sweeps(tmp_path, monkeypatch):
    """--no-electronic-ea stops an open-f pair after the screen (it used to fall through to the
    standard route); --route-b-stop-after so and --route-b-screen-keep 1 for sweeps."""
    from openea_benchmark import workflow
    seen = []

    def fake_run(*, element, output_dir, partner="O", stop_after=None):
        seen.append((element, partner, stop_after, rb.SCREEN_KEEP_PER_F, rb.SCREEN_KEEP_PER_SECTOR))
        return {"status": f"STOPPED_AFTER_{stop_after.upper()}"}
    monkeypatch.setattr(rb, "run_route_b", fake_run)
    monkeypatch.setattr(rb, "SCREEN_KEEP_PER_F", rb.SCREEN_KEEP_PER_F)
    monkeypatch.setattr(rb, "SCREEN_KEEP_PER_SECTOR", rb.SCREEN_KEEP_PER_SECTOR)
    monkeypatch.setattr(rb, "MAX_SCREEN_CONFIGURATIONS", rb.MAX_SCREEN_CONFIGURATIONS)
    assert workflow.main(["--atoms", "Xe", "Tb", "--output", str(tmp_path), "--no-electronic-ea"]) == 0
    assert seen[-1] == ("Tb", "Xe", "screen", 4, 2)
    assert workflow.main(["--atoms", "Tb", "W", "--output", str(tmp_path), "--no-electronic-ea",
                          "--route-b-stop-after", "so", "--route-b-screen-keep", "1"]) == 0
    assert seen[-1] == ("Tb", "W", "so", 1, 1)
    verdict = json.loads((tmp_path / "TbW" / "final_verdict.json").read_text())
    assert verdict["outcome"] == "STOPPED_AFTER_SO" and verdict["stop_after"] == "so"
    assert workflow.main(["--atoms", "Tb", "O", "--output", str(tmp_path), "--no-electronic-ea",
                          "--route-b-max-configurations", "0"]) == 0
    assert rb.MAX_SCREEN_CONFIGURATIONS == 0


def test_merged_reference_of_two_open_shells_is_orthonormal_per_block():
    """Metal f and partner f (or d) orbitals of one m block overlap at the bond length; the merged
    MOM reference is Loewdin-orthonormalized, as the frozen-f rescue requires (DyTb sweep failure)."""
    import types

    import numpy as np
    from openea_benchmark.axial.ln_diatomic import _merge_references
    s = np.array([[1.0, 0.3, 0.0], [0.3, 1.0, 0.1], [0.0, 0.1, 1.0]])
    ints = types.SimpleNamespace(ovlp=s, m=np.array([-3, -3, -3]))
    a = np.array([[1.0], [0.0], [0.0]])
    b = np.array([[0.0], [1.0], [0.0]]) / 1.0
    ref = _merge_references(ints, [{-3: (a, None)}, {-3: (b, None)}], orthonormal=True)
    c = ref[-3][0]
    assert c.shape == (3, 2) and np.allclose(c.T @ s @ c, np.eye(2), atol=1e-10) and ref[-3][1].shape == (3, 0)


def test_unconverged_configuration_cleared_only_by_far_converged_siblings():
    """TbF (2026-12-04): non-Hund 4f10 arrangements converge in no SCF while the converged 4f10
    arrangements lie 14.6 eV above the lowest SCF; they no longer block.  Siblings within
    margin + spread, siblings of another rest occupation and no siblings keep them blocking."""
    from openea_benchmark.axial.ln_diatomic import LnXConfig
    f7 = (3, 2, 1, 0, -1, -2, -3)
    hund = LnXConfig(f7, (3, 2, 1))
    other = LnXConfig(f7, (3, 1, 0))                 # same group, unconverged
    with_d = LnXConfig(f7, (3, 1, 0), d_alpha=(2,))  # 4f10 5d1: another group
    lone = LnXConfig(f7, (3, 2), s_alpha=1)          # 4f9 6s1, no converged sibling
    ground = LnXConfig(f7, (3,), s_alpha=1, s_beta=1)
    assert rb.screen_group(hund) == rb.screen_group(other) != rb.screen_group(with_d)
    s0 = -100.0
    far = (rb.UNCONVERGED_SCF_MARGIN_EV + rb.SIBLING_SPREAD_EV + 3.6) / rb.H2EV
    near = (rb.UNCONVERGED_SCF_MARGIN_EV + rb.SIBLING_SPREAD_EV - 1.0) / rb.H2EV
    blocking, cleared = rb.unconverged_by_siblings([other, with_d, lone], [(ground, s0), (hund, s0 + far)], s0)
    assert [c["label"] for c in cleared] == [other.label()] and cleared[0]["sibling_scf_gap_ev"] > 14
    assert blocking == [with_d.label(), lone.label()]
    blocking, cleared = rb.unconverged_by_siblings([other], [(ground, s0), (hund, s0 + near)], s0)
    assert blocking == [other.label()] and not cleared


def test_cached_point_with_large_singles_is_read_as_not_converged(tmp_path):
    """Records cached before the max |t1| rule (UO 2026-12-05: spurious roots with max |t1|
    0.68-1.76 stored as COMPLETED) are read as CC_NOT_CONVERGED; the file stays unchanged."""
    from openea_benchmark.axial.cc import MAX_T1_ACCEPTED
    spec = rb.PointSpec("U", {"f_alpha": [3, 2, 1, -1]}, 1.9, "D")
    path = tmp_path / f"{spec.key()}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    bad = {"status": "COMPLETED", "e_scf": -1.0, "correlation": {"ccsd(t)": -0.5},
           "cc_diagnostics": {"ccsd": {"max_t1": 1.763}}}
    path.write_text(json.dumps(bad))
    rec = rb.cached_point(spec, tmp_path, lambda s: pytest.fail("cached point recomputed"))
    assert rec["status"] == "CC_NOT_CONVERGED" and "max |t1| 1.76" in rec["cc_status"]
    assert json.loads(path.read_text())["status"] == "COMPLETED"
    good = {**bad, "cc_diagnostics": {"ccsd": {"max_t1": 0.5 * MAX_T1_ACCEPTED}}}
    path.write_text(json.dumps(good))
    assert rb.cached_point(spec, tmp_path, lambda s: pytest.fail("recomputed"))["status"] == "COMPLETED"


def test_unconverged_configuration_rules_by_symmetry_sector():
    """Rule 1: no stationary point (SGM) and a converged configuration of the same symmetry sector
    -> cleared; rule 2: no stationary point, no sibling, every stalled energy above margin +
    safety -> cleared with a warning; otherwise (old records without SGM, or too low) blocking."""
    from openea_benchmark.axial.ln_diatomic import LnXConfig
    s0 = -100.0
    swapped = LnXConfig((0,), (), 1, 1, (2,), (), series="An")    # 5f1 m=0, 6d1 m=2
    sibling = LnXConfig((2,), (), 1, 1, (0,), (), series="An")    # 5f1 m=2, 6d1 m=0: same sector
    lonely = LnXConfig((0,), (), 1, 1, (0,), (), series="An")     # 5f1 m=0, 6d1 m=0: own sector
    assert rb.symmetry_sector(swapped, "O", "U") == rb.symmetry_sector(sibling, "O", "U")
    assert rb.symmetry_sector(lonely, "O", "U") != rb.symmetry_sector(sibling, "O", "U")
    sgm = {"status": "SCF_NOT_CONVERGED", "scf_solver": "SGM_NO_STATIONARY_POINT"}
    high = (rb.UNCONVERGED_SCF_MARGIN_EV + rb.STALLED_SCF_SAFETY_EV + 1.0) / rb.H2EV
    low = (rb.UNCONVERGED_SCF_MARGIN_EV + rb.STALLED_SCF_SAFETY_EV - 1.0) / rb.H2EV
    failed = {swapped.label(): [{**sgm, "e_scf": s0 + 0.03}], lonely.label(): [{**sgm, "e_scf": s0 + high}]}
    blocking, by_sector, by_stall = rb.unconverged_by_sector([swapped, lonely], failed, [sibling], s0, "U", "O")
    assert by_sector == [{"label": swapped.label(), "sector_represented_by": sibling.label()}]
    assert [x["label"] for x in by_stall] == [lonely.label()] and not blocking
    failed[lonely.label()] = [{**sgm, "e_scf": s0 + high}, {**sgm, "e_scf": s0 + low}]      # one stall too low
    assert rb.unconverged_by_sector([lonely], failed, [sibling], s0, "U", "O")[0] == [lonely.label()]
    old = {swapped.label(): [{"status": "SCF_NOT_CONVERGED", "e_scf": s0}]}                 # before SGM
    assert rb.unconverged_by_sector([swapped], old, [sibling], s0, "U", "O")[0] == [swapped.label()]


def test_failed_scf_from_before_sgm_is_recomputed(tmp_path):
    spec = rb.PointSpec("U", {"f_alpha": [0]}, 1.9, "D")
    path = tmp_path / f"{spec.key()}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"status": "SCF_NOT_CONVERGED", "e_scf": -1.0}))
    fresh = {"status": "SCF_NOT_CONVERGED", "e_scf": -1.1, "scf_solver": "SGM_NO_STATIONARY_POINT"}
    assert rb.cached_point(spec, tmp_path, lambda s: fresh)["scf_solver"] == "SGM_NO_STATIONARY_POINT"
    assert rb.cached_point(spec, tmp_path, lambda s: pytest.fail("recomputed twice"))["e_scf"] == -1.1


def test_final_verdict_warns_about_configurations_excluded_without_converged_scf():
    route = {"status": "CLEARED", "ea0_lower_ev": 1.0, "ea0_upper_ev": 1.2, "ea0_ev": 1.1,
             "charges": {"neutral": {"screen": {"cleared_without_converged_scf": [
                 {"label": "5f1[a0] 7s2 6d1[a0] ML=0 2S=2", "stalled_scf_gap_ev": 7.14}]}}}}
    v = rb.final_verdict(route)
    assert any("without a converged SCF" in w and "+7.1 eV" in w for w in v["warnings"])


def test_failed_cc_cleared_by_accepted_cc_of_the_same_sector():
    """UO 2026-12-08: 5f2 [3,1] 7s 6d(m=2) converges in the SCF but its CCSD is rejected (max |t1|
    0.78); the f <-> d swapped 5f2 [3,2] 7s 6d(m=1) of the same symmetry sector has an accepted
    CCSD(T) and represents the sector.  A failed CC without an accepted sector-mate keeps blocking."""
    from dataclasses import asdict
    from openea_benchmark.axial.ln_diatomic import LnXConfig
    rejected = LnXConfig((3, 1), (), 1, 0, (2,), (), series="An")
    accepted = LnXConfig((3, 2), (), 1, 0, (1,), (), series="An")
    alone = LnXConfig((3, 1), (), 1, 1, (2,), (), series="An")       # other sector, no accepted mate
    assert rb.symmetry_sector(rejected, "O", "U") == rb.symmetry_sector(accepted, "O", "U")
    rows = [{"label": rejected.label(), "status": "CC_NOT_CONVERGED"},
            {"label": accepted.label(), "status": "COMPLETED"},
            {"label": alone.label(), "status": "CC_NOT_CONVERGED"}]
    recs = [(rejected, {}), (accepted, {}), (alone, {})]
    still, cleared = rb.failed_cc_by_sector([rejected.label(), alone.label()], rows, recs, "U", "O")
    assert cleared == [{"label": rejected.label(), "sector_represented_by": accepted.label()}]
    assert still == [alone.label()]


def test_sector_representative_for_a_sector_whose_cc_failed():
    """UC 2026-12-08: the kept configuration of a sector fails in the CC while sector mates with a
    converged SCF were pruned; the lowest of them is sent to the CC as the sector's representative.
    Sectors with an accepted CC, or without a pruned mate, get none."""
    from openea_benchmark.axial.ln_diatomic import LnXConfig
    failed = LnXConfig((3, 1), (), 1, 0, (2,), (), series="An")
    mate_low = LnXConfig((3, 2), (), 1, 0, (1,), (), series="An")      # same sector, pruned
    mate_high = LnXConfig((3, 1, 2), (), 1, 0, (), (), series="An")    # same sector (f in m=2 for d), higher
    ok = LnXConfig((3, 2, 1), (), 1, 1, (), (), series="An")
    recs = [(failed, {"status": "CC_NOT_CONVERGED"}), (ok, {"status": "COMPLETED"})]
    scf = {c.label(): (c, False, e) for c, e in ((failed, -1.0), (mate_low, -0.9), (mate_high, -0.5), (ok, -1.2))}
    reps = rb.sector_representatives(recs, scf, "U", "O")
    assert reps == [(mate_low, False)]
    assert rb.symmetry_sector(mate_low, "O", "U") == rb.symmetry_sector(failed, "O", "U")
    recs_ok = [(failed, {"status": "CC_NOT_CONVERGED"}), (mate_low, {"status": "COMPLETED"})]
    assert rb.sector_representatives(recs_ok, scf, "U", "O") == []


def test_ghf_failures_from_before_the_energy_stable_rule_are_recomputed():
    """SO records that failed in the GHF before the energy-stable criterion (no ``ghf_rule``) are
    stale (UO 2026-12-09: both charges SO_FAILED); failures under the rule are reused."""
    assert rb.stale({"status": "GHF_so_NOT_CONVERGED"})
    assert rb.stale({"status": "GHF_sf_NOT_CONVERGED"})
    assert not rb.stale({"status": "GHF_so_NOT_CONVERGED", "ghf_rule": "energy_stable"})
    assert not rb.stale({"status": "COMPLETED", "delta_so_hartree": -0.002})
    assert rb.stale({"status": "SCF_NOT_CONVERGED"}) and not rb.stale({"status": "SCF_NOT_CONVERGED", "scf_solver": "SGM"})


def test_f_element_dz_basis_has_diffuse_shells_and_a_new_point_key():
    """e-aug-cc-pVDZ-X2C of the f elements was identical to cc-pVDZ-X2C (the generic even-tempered
    rule found fewer than two stand-alone primitives per l); ae-aug adds one diffuse primitive per l
    from all primitives, TZ unchanged; DZ point keys carry the revision (2026-12-12)."""
    from openea_benchmark.axial.ln_oxide import _ln_basis
    from openea_benchmark.heavy_elements import basis_name_for, resolve_named_basis
    nf = lambda shells: sum((2 * s[0] + 1) * (len(s[1]) - 1) for s in shells)
    plain = resolve_named_basis(basis_name_for("Tb", "cc-pVDZ"), "Tb").shells
    dz = _ln_basis("Tb", "D")
    assert nf(dz) > nf(plain)
    small = lambda shells, l: min(p[0] for s in shells if s[0] == l for p in s[1:])
    assert all(small(dz, l) < small(plain, l) for l in (0, 1, 2))
    tz_e = resolve_named_basis(basis_name_for("Tb", "aug-cc-pVTZ"), "Tb").shells
    assert _ln_basis("Tb", "T") == tz_e                     # TZ: the e-aug extension already worked
    spec = rb.PointSpec("Tb", {"f_alpha": [3, 2, 1, 0, -1, -2, -3], "f_beta": [3], "s_alpha": 1, "s_beta": 0,
                               "d_alpha": [], "d_beta": [], "series": "Ln"}, 1.82, "D")
    assert f"_D{rb.DZ_BASIS_REVISION}_1.8200_" in spec.key()
    assert "_T_1.8200_" in rb.PointSpec(**{**spec.__dict__, "basis": "T"}).key()
