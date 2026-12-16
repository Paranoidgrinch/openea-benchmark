"""Building block B2a: d-metal configuration screen (pure-Lambda determinants) and its Route A stage."""
import pytest


def test_ionic_model_and_configuration_counts():
    from collections import Counter
    from openea_benchmark.tm_screen import configurations, ionic_model
    m = ionic_model(["Fe", "O"], -1)
    assert m["applicable"] and m["metal"] == 0 and m["n_valence"] == 7 and m["core"] == 18
    cfgs = configurations(7)
    labels = Counter(c.label for c in cfgs)
    assert len(cfgs) == 68
    # the three FeO- states of the literature (Sakellaris 2011): 6Sigma+, 4Delta, 6Delta
    assert labels["6Sigma+"] == 2 and labels["6Delta"] == 1 and labels["4Delta"] == 6
    assert len(configurations(6)) == 77                       # FeO neutral: Fe2+ d6 / d5 s1 / d4 s2
    assert ionic_model(["O", "Fe"], 0)["metal"] == 1
    assert ionic_model(["Fe", "Ni"], 0)["reason"] == "TWO_D_METALS"
    assert ionic_model(["C", "O"], 0)["reason"] == "NO_D_METAL"
    assert not ionic_model(["Fe", "C"], 0)["applicable"]       # covalent partner: not this model


def test_labels_of_single_determinants():
    from openea_benchmark.tm_screen import DConfig
    # 6Sigma+ of FeO- in the ionic model: 4s2 and every d orbital singly occupied (d5 half shell)
    assert DConfig(2, (1, 1, 1, 1, 1)).label == "6Sigma+"
    assert DConfig(1, (1, 1, 1, 1, 1)).label == "7Sigma+"
    # delta^2 high spin (m = +2 and -2 both alpha): Sigma-
    assert DConfig(0, (1, 0, 0, 0, 1)).label == "3Sigma-"
    assert DConfig(0, (1, 1, 0, 1, 1)).label == "5Sigma+"        # two open pairs: (-1)^2
    assert DConfig(1, (1, 1, 1, 1, 2)).label == "6Delta"
    assert DConfig(2, (0, 0, 0, 1, 0)).label == "2Pi"
    assert DConfig(2, (0, 0, 0, 1, 0)).mirrored().m_l == -1


def _cfg(label, s, d, scf, cc=None, scf_ok=True, window=0.0):
    rec = {"label": label, "s": s, "d": list(d), "scf_converged": scf_ok, "scf_hartree": scf,
           "scf_gap_ev": window}
    if cc is not None:
        rec["ccsd_t_hartree"] = cc
    return rec


def test_screen_states_route_a_did_not_have_widen_and_unconverged_ones_block():
    from openea_benchmark.tm_screen_stage import (TMScreenStagePolicy, apply_screen_states, evaluate_screen,
                                                  screen_offsets)
    ev27 = 27.211386245988
    screen = {"configurations": [
        _cfg("6Delta", 1, (1, 1, 1, 1, 2), -1.0, cc=-2.0),
        _cfg("6Sigma+", 1, (1, 1, 2, 1, 1), -0.99, cc=-2.0 - 0.17 / ev27),
        _cfg("4Pi", 2, (1, 1, 0, 2, 1), -0.96, scf_ok=False),            # sibling below: represented
        _cfg("4Pi", 0, (1, 1, 2, 2, 1), -0.965, cc=-1.98, window=1.0),
    ]}
    ev = evaluate_screen(screen, "6Delta", {"6Delta", "4Delta"}, TMScreenStagePolicy(), 3.0, 3)
    assert ev["status"] == "CLEARED"
    labels = {g["label"]: g for g in ev["gaps"]}
    assert set(labels) == {"6Sigma+", "4Pi"}
    assert labels["6Sigma+"]["gap_ev"] == pytest.approx(-0.17) and labels["6Sigma+"]["can_be_ground_state"]
    off = screen_offsets({"roles": {"anion": ev}})["anion"]
    assert off["central_ev"] == pytest.approx(-0.17) and off["lower_ev"] == pytest.approx(-0.42)
    # a lower anion state raises the EA
    adi = {"ea0_ev": 1.45, "ea0_lower_ev": 1.40, "ea0_upper_ev": 1.50, "status": "CLEARED",
           "anion_vibrational_binding": "BOUND", "delta_cv_ev": 0.01}
    out = apply_screen_states(adi, {"status": "CLEARED", "roles": {"anion": ev}})
    assert out["ea0_ev"] == pytest.approx(1.62) and out["ea0_upper_ev"] == pytest.approx(1.50 + 0.42 + 0.01)
    assert out["ea0_lower_ev"] == pytest.approx(1.40 - 0.01) and out["status"] == "CLEARED"
    # an unconverged configuration without a sibling of its label blocks the verdict
    screen["configurations"].append(_cfg("2Phi", 2, (0, 0, 0, 0, 1), -0.98, scf_ok=False))
    ev2 = evaluate_screen(screen, "6Delta", {"6Delta"}, TMScreenStagePolicy(), 3.0, 3)
    assert ev2["status"] == "BLOCKED" and "2Phi" in ev2["blocking"][0]
    out2 = apply_screen_states(adi, {"status": "BLOCKED", "roles": {"anion": ev2}, "blocking": ev2["blocking"]})
    assert out2["status"] == "NEED_MORE_EVIDENCE_TM_SCREEN"


def test_stage_runs_both_charges_and_reuses_stored_screens(tmp_path, monkeypatch):
    from contextlib import nullcontext
    from types import SimpleNamespace
    from dataclasses import asdict
    from openea_benchmark import point_pool, tm_screen, tm_screen_stage
    monkeypatch.setattr(point_pool, "core_slot", nullcontext)
    calls = []

    def fake_screen(*, atoms, r_angstrom, charge, basis, policy):
        calls.append(charge)
        label = "5Delta" if charge == 0 else "6Delta"
        return {"status": "COMPLETED", "policy": asdict(policy), "r_angstrom": r_angstrom, "basis": basis,
                "configurations": [_cfg(label, 1, (1, 1, 1, 1, 2), -1.0, cc=-2.0)]}
    monkeypatch.setattr(tm_screen, "screen", fake_screen)
    req = lambda job, q: SimpleNamespace(job_id=job, system="FeO", atoms=("Fe", "O"), charge=q, basis="def2-TZVPPD")
    ea = {"status": "ELECTRONIC_EA_EVALUATED",
          "selected_neutral_job": "FeO__q+0__2S4__q+0__5Delta__a", "selected_anion_job": "FeO__q-1__2S5__q-1__6Delta__b",
          "candidates": {"neutral": [{"job_id": "FeO__q+0__2S4__q+0__5Delta__a", "r_central_angstrom": 1.62}],
                         "anion": [{"job_id": "FeO__q-1__2S5__q-1__6Delta__b", "r_central_angstrom": 1.68}]}}
    reqs = [req("FeO__q+0__2S4__q+0__5Delta__a", 0), req("FeO__q-1__2S5__q-1__6Delta__b", -1)]
    rec = tm_screen_stage.run_tm_screen_stage(electronic_ea=ea, requests=reqs, output_dir=tmp_path)
    assert rec["status"] == "CLEARED" and calls == [0, -1]
    calls.clear()
    rec = tm_screen_stage.run_tm_screen_stage(electronic_ea=ea, requests=reqs, output_dir=tmp_path)
    assert calls == [] and rec["status"] == "CLEARED"
    # not a d-metal pair: not applicable
    ea2 = {**ea, "candidates": ea["candidates"]}
    reqs2 = [SimpleNamespace(**{**vars(r), "atoms": ("C", "O")}) for r in reqs]
    assert tm_screen_stage.run_tm_screen_stage(electronic_ea=ea2, requests=reqs2,
                                               output_dir=tmp_path / "x")["status"] == "NOT_APPLICABLE"


def test_sco_screen_finds_the_sigma_ground_state():
    """ScO (Sc2+ d1 / s1 + O2-): four configurations; X 2Sigma+ (Sc 4s-like sigma) lowest."""
    from openea_benchmark.tm_screen import TMScreenPolicy, screen
    r = screen(atoms=["Sc", "O"], r_angstrom=1.67, charge=0, basis="def2-SVP", policy=TMScreenPolicy())
    assert r["status"] == "COMPLETED" and r["n_configurations"] == 4
    cc = [c for c in r["configurations"] if c.get("cc_gap_ev") is not None]
    assert min(cc, key=lambda c: c["cc_gap_ev"])["label"] == "2Sigma+"


def test_approximate_reference_state_is_evaluated_with_extra_allowance_not_blocking():
    """NiO- 2Sigma+ (2026-12-15): SCF not converged in any rescue variant (energy stable to 0.02 eV),
    CCSD(T) on the end point accepted (max |t1| 0.44): +0.99 eV above 4Sigma-, no blocker."""
    from openea_benchmark.tm_screen_stage import TMScreenStagePolicy, evaluate_screen
    ev27 = 27.211386245988
    rec = _cfg("2Sigma+", 0, (2, 2, 1, 2, 2), -0.9, cc=-2.0 + 0.99 / ev27, scf_ok=False, window=3.2)
    rec["approximate_reference"] = True
    screen = {"configurations": [_cfg("4Sigma-", 2, (2, 1, 1, 1, 2), -1.0, cc=-2.0), rec]}
    ev = evaluate_screen(screen, "4Sigma-", {"4Sigma-"}, TMScreenStagePolicy(), 4.0, 3)
    assert ev["status"] == "CLEARED"
    g = ev["gaps"][0]
    assert g["approximate_reference"] and g["gap_lower_ev"] == pytest.approx(0.99 - 0.35)
    # without a CCSD(T) energy the same configuration blocks
    del rec["ccsd_t_hartree"]
    assert evaluate_screen(screen, "4Sigma-", {"4Sigma-"}, TMScreenStagePolicy(), 4.0, 3)["status"] == "BLOCKED"


def test_spin_flip_finds_the_nh_singlet_coupling():
    """NH X3Sigma- (pi+ alpha pi- alpha): SF-EOM-CCSD from the triplet determinant gives the triplet's
    own M_S = 0 component near zero and the singlet coupling b1Sigma+ of the same configuration."""
    from pyscf import gto
    from openea_benchmark.axial.basis import axial_integrals
    from openea_benchmark.axial.scf import axial_uhf, minao_density
    from openea_benchmark.axial.sf_eom import lower_spin_gaps, sf_eom_ccsd
    mol = gto.M(atom="N 0 0 0; H 0 0 1.036", basis="aug-cc-pvdz", spin=2, verbose=0)
    ints = axial_integrals(mol, cholesky_tol=1e-8)
    u = axial_uhf(ints, {0: (3, 3), 1: (1, 0), -1: (1, 0)}, minao_density(mol, ints))
    res = sf_eom_ccsd(ints, u, mol.nelectron, 1, nroots=3)
    gaps = lower_spin_gaps(res, 2)
    ref = gaps["reference_root"]
    assert ref["reference_overlap"] > 0.9 and abs(ref["multiplicity"] - 3.0) < 0.1
    assert abs(ref["omega_hartree"]) * 27.2114 < 0.05
    singlet = min(g["gap_ev"] for g in gaps["lower_spin"])
    assert 2.7 < singlet < 2.9            # 2.81 eV (aug-cc-pVDZ, 1.036 A)


def test_singles_spin_of_rohf_like_flips():
    """<S^2> of single alpha -> beta flips from an ROHF-like quartet (identical alpha / beta orbitals):
    S_-|Phi0> is the quartet (S(S+1) = 3.75), an orthogonal open-shell combination a doublet, a
    core -> virtual flip has two more open shells."""
    import numpy as np
    from openea_benchmark.axial.sf_eom import singles_spin
    n, na, nb = 8, 5, 2            # 2 closed, 3 open, 3 virtual
    c = np.eye(n)
    s = np.eye(n)
    r = np.zeros((n - nb, na))     # r[a~ - nb, i]
    for k in range(3):
        r[k, 2 + k] = 1.0 / np.sqrt(3.0)
    s2, ref = singles_spin(r, c, c, s, na, nb, 0)
    assert s2 == pytest.approx(3.75) and ref == pytest.approx(1.0)
    r = np.zeros((n - nb, na))
    r[0, 2], r[1, 3] = 1.0 / np.sqrt(2.0), -1.0 / np.sqrt(2.0)
    s2, ref = singles_spin(r, c, c, s, na, nb, 0)
    assert s2 == pytest.approx(0.75) and ref == pytest.approx(0.0)
    r = np.zeros((n - nb, na))
    r[n - nb - 1, 0] = 1.0     # closed 0 -> virtual 7
    s2, _ = singles_spin(r, c, c, s, na, nb, 0)
    assert s2 == pytest.approx(0.75 + 2.0)


def test_lower_spin_gaps_classify_reference_mixed_and_unconverged_roots():
    from openea_benchmark.axial.sf_eom import SFRoot, lower_spin_gaps
    ev = 1.0 / 27.211386245988
    roots = [SFRoot(0.02 * ev, 7.5, 5.56, 0.94, 0.72, True), SFRoot(0.09 * ev, 6.4, 5.17, 0.92, 0.51, True),
             SFRoot(1.74 * ev, 4.09, 4.17, 0.88, 0.0, True), SFRoot(2.42 * ev, 4.2, 4.2, 0.8, 0.0, False),
             SFRoot(3.0 * ev, 4.0, 4.0, 0.3, 0.0, True)]
    g = lower_spin_gaps({"roots": roots}, 5)          # sextet parent
    assert g["reference_root"]["reference_overlap"] == pytest.approx(0.72)
    assert [round(x["gap_ev"], 2) for x in g["lower_spin"]] == [1.72]
    assert [round(x["gap_ev"], 2) for x in g["mixed"]] == [0.07]
    assert [round(x["gap_ev"], 2) for x in g["unconverged"]] == [2.40]
    assert [round(x["gap_ev"], 2) for x in g["unclear_spin"]] == [2.98]


def test_spin_flip_states_become_candidates_and_failures_block():
    from openea_benchmark.tm_screen_stage import TMScreenStagePolicy, evaluate_screen
    ev27 = 27.211386245988
    parent = _cfg("4Sigma-", 1, (1, 2, 2, 2, 1), -1.0, cc=-2.0)
    parent.update(m_l=0, two_s=3, spin_flip={"status": "COMPLETED", "lower_spin": [{"gap_ev": 0.30}],
                                              "mixed": [], "unconverged": [{"gap_ev": 0.9}]},
                  casci_ladder_ev={"1": 0.3})
    other = _cfg("4Phi", 1, (1, 1, 2, 2, 2), -1.0, cc=-2.0 + 0.2 / ev27)
    other.update(m_l=3, two_s=3, spin_flip={"status": "FAILED: CCNotConverged"})
    far = _cfg("4Pi", 2, (1, 2, 1, 1, 2), -1.0, cc=-2.0 + 2.0 / ev27)
    far.update(m_l=1, two_s=3, spin_flip={"status": "FAILED: x"})
    screen = {"configurations": [parent, other, far]}
    pol = TMScreenStagePolicy()
    ev = evaluate_screen(screen, "4Sigma-", {"4Sigma-", "4Phi", "4Pi", "2Pi"}, pol, 4.0, 3)
    got = [g for g in ev["gaps"] if g.get("spin_flip_from") == "4Sigma-"]
    assert sorted(round(g["gap_ev"], 2) for g in got) == [0.30, 0.90]
    assert got[0]["label"] == "2Sigma?" and got[0]["can_be_ground_state"]
    half = pol.allowance_ev + pol.spin_orbit_allowance_ev + pol.spin_flip_allowance_ev
    assert got[0]["gap_lower_ev"] == pytest.approx(0.30 - half)
    # 4d / 5d metal: heavy spin-orbit and spin-flip allowances
    ev4 = evaluate_screen(screen, "4Sigma-", {"4Sigma-", "4Phi", "4Pi", "2Pi"}, pol, 4.0, 4)
    got4 = min((g for g in ev4["gaps"] if g.get("spin_flip_from") == "4Sigma-"), key=lambda g: g["gap_ev"])
    half4 = pol.allowance_ev + pol.heavy_spin_orbit_allowance_ev + pol.heavy_spin_flip_allowance_ev
    assert pol.heavy_spin_flip_allowance_ev > pol.spin_flip_allowance_ev
    assert got4["gap_lower_ev"] == pytest.approx(0.30 - half4)
    # the failed spin flip of a parent near the ground state blocks, a far one does not
    assert len(ev["blocking"]) == 1 and "4Phi" in ev["blocking"][0]


def test_ecp_shells_are_not_occupied_twice():
    """def2 ECPs replace core shells: the screen occupies only the explicit electrons (AuO with
    Au ECP-60 had asked for 88 electrons in a 27-electron molecule)."""
    from openea_benchmark.tm_screen import closed_shells
    assert closed_shells(68, 60) == [(5, 0), (5, 1)]                       # Au: [Xe]4f14 minus 1s-4f
    assert closed_shells(54, 28) == [(4, 0), (4, 1), (4, 2), (5, 0), (5, 1)]  # I-: [Xe] minus 1s-3d
    assert closed_shells(36, 28) == [(4, 0), (4, 1)]                       # Mo: [Kr] minus 1s-3d
    assert closed_shells(18) == [(1, 0), (2, 0), (2, 1), (3, 0), (3, 1)]
    with pytest.raises(ValueError):
        closed_shells(18, 28)


@pytest.mark.parametrize("atoms,charge", [(("Au", "O"), 0), (("Au", "O"), -1), (("Sc", "I"), 0), (("Ag", "O"), -1),
                                          (("Fe", "O"), -1)])
def test_occupation_matches_the_molecule_with_ecp_bases(atoms, charge):
    from openea_benchmark import tm_screen as ts
    from openea_benchmark.state_funnel import build_molecule
    model = ts.ionic_model(atoms, charge)
    for cfg in ts.configurations(model["n_valence"])[:3]:
        mol = build_molecule(atoms, 2.0, charge, cfg.two_s, "def2-TZVPPD", symmetry=False)
        occ = ts.molecular_occupation(model, atoms, cfg, [mol.atom_nelec_core(i) for i in range(2)])
        assert sum(a + b for a, b in occ.values()) == mol.nelectron
        assert sum(a - b for a, b in occ.values()) == cfg.two_s


def test_failed_screen_blocks_the_verdict():
    from openea_benchmark.tm_screen_stage import apply_screen_states
    adiabatic = {"ea0_ev": 2.0, "ea0_lower_ev": 1.9, "ea0_upper_ev": 2.1, "status": "BOUND_CONFIRMED"}
    out = apply_screen_states(adiabatic, {"status": "SCREEN_FAILED", "reason": "neutral: FAILED"})
    assert out["status"] == "NEED_MORE_EVIDENCE_TM_SCREEN" and "failed" in out["reason"]
    assert apply_screen_states(adiabatic, {"status": "NOT_APPLICABLE"})["status"] == "BOUND_CONFIRMED"
