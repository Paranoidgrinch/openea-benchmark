"""Building block B1: X2CAMF two-component Hamiltonian and the Route A 2c-CC spin-orbit increment."""
import numpy as np
import pytest

from openea_benchmark.symmetry_states import OrbitalInfo

HARTREE_TO_CM = 219474.63


def _orb(m, irrep, gu=None):
    return OrbitalInfo(index=0, energy=0.0, irrep=irrep, m=m, gu=gu)


def test_amf_is_hermitian_real_and_omega_conserving_in_the_axial_basis():
    from pyscf import gto
    from openea_benchmark.axial.amf import amf_spin_orbital
    from openea_benchmark.axial.basis import axial_ao_transform
    mol = gto.M(atom="Cl 0 0 0; H 0 0 1.27", basis="cc-pvdz", verbose=0)
    a = amf_spin_orbital(mol, "dcb")
    assert np.abs(a - a.conj().T).max() < 1e-12
    u, m = axial_ao_transform(mol)
    n = mol.nao_nr()
    ug = np.zeros((2 * n, 2 * n), complex)
    ug[:n, :n] = ug[n:, n:] = u
    ax = ug.conj().T @ a @ ug
    two_omega = np.concatenate([2 * m + 1, 2 * m - 1])
    assert np.abs(ax.imag).max() < 1e-12 * np.abs(ax.real).max()
    assert np.abs(ax.real[two_omega[:, None] != two_omega[None, :]]).max() < 1e-12
    assert np.abs(ax.real).max() > 1e-3       # not empty: the Cl 2p mean field


def test_oh_ground_state_spin_orbit_lowering_matches_experiment():
    """OH X2Pi3/2: Delta_SO = A/2, A = -139.2 cm-1 (experiment).  X2CAMF(DC) -69.9 cm-1,
    X2CAMF(DCB) -61.5, X2C-1e alone -97.3 (no two-electron screening) at aug-cc-pVDZ."""
    from openea_benchmark.spin_orbit_2c import TwoComponentSOPolicy, state_delta_so_2c
    common = dict(atoms=["O", "H"], r_angstrom=0.9697, charge=0, two_s=1,
                  irrep_nelec={"A1": (3, 3), "B1": (1, 1), "B2": (1, 0)}, with_cc=False)
    dc = state_delta_so_2c(**common, policy=TwoComponentSOPolicy(light_basis="aug-cc-pVDZ", flavor="dc"))
    dcb = state_delta_so_2c(**common, policy=TwoComponentSOPolicy(light_basis="aug-cc-pVDZ", flavor="dcb"))
    assert dc["status"] == dcb["status"] == "COMPLETED"
    assert dc["omega_twice"] == 3 and dc["lam"] == 1 and dc["flip"] is False   # inverted pi^3
    assert dc["delta_so_hartree"]["hf"] * HARTREE_TO_CM == pytest.approx(-69.6, abs=3.0)
    assert dcb["delta_so_hartree"]["hf"] * HARTREE_TO_CM == pytest.approx(-61.7, abs=3.0)


def test_axial_occupation_puts_the_unpaired_component_at_plus_lambda():
    from openea_benchmark.spin_orbit_2c import axial_occupation, lowest_omega_flip
    sigma = [_orb(0, "A1")] * 3
    # pi^3 (OH, IO): alpha pi_x pi_y, beta pi_x
    occ, lam = axial_occupation(sigma + [_orb(1, "B1"), _orb(1, "B2")], sigma + [_orb(1, "B1")])
    assert occ == {-1: (1, 0), 0: (3, 3), 1: (1, 1)} and lam == 1
    assert lowest_omega_flip(occ, lam, 1) is False               # inverted: Omega = 3/2
    # pi^1 (PbO-): regular, Omega = Lambda - S = 1/2 -> M_S = -S
    occ, lam = axial_occupation(sigma + [_orb(1, "B1")], sigma)
    assert occ == {0: (3, 3), 1: (1, 0)} and lowest_omega_flip(occ, lam, 1) is True
    # closed shell
    occ, lam = axial_occupation(sigma + [_orb(1, "B1"), _orb(1, "B2")], sigma + [_orb(1, "B1"), _orb(1, "B2")])
    assert lam == 0 and lowest_omega_flip(occ, lam, 0) is False
    # 3Sigma- (pi^2 triplet): lowest Omega = 0 is no single high-spin determinant
    occ, lam = axial_occupation(sigma + [_orb(1, "B1"), _orb(1, "B2")], sigma)
    assert lam == 0 and lowest_omega_flip(occ, lam, 2) is None
    # two unpaired components: no Lz^2 eigen-determinant
    with pytest.raises(ValueError):
        axial_occupation(sigma + [_orb(1, "B1"), _orb(2, "A2")], sigma)


def test_all_electron_irrep_nelec_adds_the_ecp_core():
    from openea_benchmark.spin_orbit_2c import TwoComponentSOPolicy, all_electron_irrep_nelec, build_molecule
    pol = TwoComponentSOPolicy(heavy_basis="x2c-SVPall-2c", light_basis="cc-pVDZ")
    mol = build_molecule(["Pb", "O"], 1.93, 0, 0, pol, symmetry=True)
    # verify_v1 PbO X1Sigma+ request (cc-pVnZ-PP, ECP60): 30 electrons outside the core
    occ = all_electron_irrep_nelec(mol, {"A1": (8, 8), "A2": (1, 1), "B1": (3, 3), "B2": (3, 3)})
    assert sum(a + b for a, b in occ.values()) == mol.nelectron == 90
    assert all(a == b for a, b in occ.values())


def _stage_inputs():
    from types import SimpleNamespace
    req = lambda job, charge, two_s, label: SimpleNamespace(job_id=job, system="PbO", atoms=("Pb", "O"), charge=charge,
                                                            spin_2s=two_s, symmetry_label=label, irrep_nelec={})
    cand = lambda job: {"job_id": job, "r_central_angstrom": 1.95}
    ea = {"status": "ELECTRONIC_EA_EVALUATED", "selected_neutral_job": "N", "selected_anion_job": "A",
          "candidates": {"neutral": [cand("N")], "anion": [cand("A")]}}
    return ea, [req("N", 0, 0, "1Sigma+"), req("A", -1, 1, "2Pi")]


def test_spin_orbit_stage_uses_the_two_component_increment_beyond_kr(tmp_path, monkeypatch):
    from contextlib import nullcontext
    from openea_benchmark import point_pool, spin_orbit_2c, spin_orbit_stage
    monkeypatch.setattr(point_pool, "core_slot", nullcontext)
    calls = []

    def fake(**kw):
        calls.append(kw["charge"])
        so = {0: {"hf": -1.0, "ccsd": -1.10, "ccsd(t)": -1.12}, -1: {"hf": -1.2, "ccsd": -1.32, "ccsd(t)": -1.35}}
        from dataclasses import asdict
        return {"status": "COMPLETED", "method": "X2CAMF", "delta_so_ev": so[kw["charge"]], "omega_twice": 1,
                "r_angstrom": kw["r_angstrom"], "policy": asdict(kw["policy"])}
    monkeypatch.setattr(spin_orbit_2c, "state_delta_so_2c", fake)
    monkeypatch.setattr("openea_benchmark.spin_orbit_multistate.state_multistate_shift",
                        lambda **kw: pytest.fail("multistate layer must not run"))
    ea, reqs = _stage_inputs()
    pol = spin_orbit_2c.TwoComponentSOPolicy()
    rec = spin_orbit_stage.run_spin_orbit_stage(electronic_ea=ea, requests=reqs, output_dir=tmp_path, two_component=pol)
    assert rec["status"] == "CLEARED" and rec["stage"] == "SPIN_ORBIT_TWO_COMPONENT_CC" and calls == [0, -1]
    assert rec["delta_ea_so_ev"] == pytest.approx(-1.12 + 1.35)
    assert rec["bound_ev"] == pytest.approx(0.10 * 0.23 + abs(0.23 - 0.22))
    # a second run reuses the stored results of the same policy
    calls.clear()
    rec2 = spin_orbit_stage.run_spin_orbit_stage(electronic_ea=ea, requests=reqs, output_dir=tmp_path, two_component=pol)
    assert calls == [] and rec2["delta_ea_so_ev"] == pytest.approx(rec["delta_ea_so_ev"])


def test_one_state_outside_the_two_component_scheme_sends_both_to_the_multistate_layer(tmp_path, monkeypatch):
    from contextlib import nullcontext
    from openea_benchmark import point_pool, spin_orbit_2c, spin_orbit_multistate, spin_orbit_stage
    monkeypatch.setattr(point_pool, "core_slot", nullcontext)
    monkeypatch.setattr(spin_orbit_2c, "state_delta_so_2c", lambda **kw: {
        "status": "COMPLETED" if kw["charge"] == 0 else "LOWEST_OMEGA_NOT_A_SINGLE_DETERMINANT",
        "method": "X2CAMF", "delta_so_ev": {"hf": 0.0, "ccsd": 0.0, "ccsd(t)": -1.0}, "omega_twice": 0,
        "r_angstrom": kw["r_angstrom"], "policy": {}})
    multistate = []
    monkeypatch.setattr(spin_orbit_multistate, "state_multistate_shift",
                        lambda **kw: multistate.append(kw["charge"]) or {"status": "CLEARED", "delta_so_ev": -0.1,
                                                                          "bound_ev": 0.01})
    ea, reqs = _stage_inputs()
    rec = spin_orbit_stage.run_spin_orbit_stage(electronic_ea=ea, requests=reqs, output_dir=tmp_path,
                                                two_component=spin_orbit_2c.TwoComponentSOPolicy())
    assert rec["stage"] == "SPIN_ORBIT_MULTISTATE" and multistate == [0, -1]
    assert rec["two_component"]["anion"]["status"] == "LOWEST_OMEGA_NOT_A_SINGLE_DETERMINANT"


def test_time_reversal_squares_to_minus_one_and_flips_omega():
    from pyscf import gto
    from openea_benchmark.axial.basis import axial_integrals
    from openea_benchmark.axial.soc import time_reversed
    mol = gto.M(atom="O 0 0 0; H 0 0 0.97", basis="cc-pvdz", spin=1, verbose=0)
    ints = axial_integrals(mol)
    n = mol.nao_nr()
    rng = np.random.default_rng(3)
    two_omega = np.concatenate([2 * ints.m + 1, 2 * ints.m - 1])
    c = np.where(two_omega == 3, rng.normal(size=2 * n), 0.0)      # a spinor of the Omega = 3/2 block
    t = time_reversed(ints, c)
    assert np.allclose(time_reversed(ints, t), -c)
    assert np.all(two_omega[np.abs(t) > 0] == -3)


def test_kramers_averaged_ghf_finds_the_unpaired_spinor_and_converges():
    """OH X2Pi3/2 from the Kramers-averaged reference: Delta_SO(HF) stays at A/2 (-69.6 cm-1 exp.)."""
    from openea_benchmark.spin_orbit_2c import TwoComponentSOPolicy, state_delta_so_2c
    r = state_delta_so_2c(atoms=["O", "H"], r_angstrom=0.9697, charge=0, two_s=1,
                          irrep_nelec={"A1": (3, 3), "B1": (1, 1), "B2": (1, 0)}, with_cc=False,
                          policy=TwoComponentSOPolicy(light_basis="aug-cc-pVDZ", flavor="dc"),
                          reference="KRAMERS_AVERAGED_GHF")
    assert r["status"] == "COMPLETED" and r["reference"] == "KRAMERS_AVERAGED_GHF"
    assert r["sf"]["ghf_converged_by"] == r["so"]["ghf_converged_by"] == "aoc"
    assert r["delta_so_hartree"]["hf"] * HARTREE_TO_CM == pytest.approx(-69.6, abs=3.0)


def test_core_shell_boundaries_follow_the_core_shell_order():
    from openea_benchmark.spin_orbit_2c import core_shell_boundaries
    assert core_shell_boundaries(39)[:3] == [39, 34, 27]      # Pb: [Xe]4f14 5d10 -> 5d correlated -> 4f
    assert core_shell_boundaries(1) == [1, 0] and core_shell_boundaries(0) == [0]


def test_like_nuclei_freeze_the_g_u_core_pairs_by_energy():
    """I2 (D2h): the core spinors lie on both atoms; the Route A core [Kr]4d10 per atom is frozen."""
    from pyscf import scf
    from pyscf.scf import hf_symm
    from openea_benchmark.spin_orbit_2c import TwoComponentSOPolicy, build_molecule, state_delta_so_2c
    pol = TwoComponentSOPolicy(heavy_basis="x2c-SVPall-2c")
    ms = build_molecule(["I", "I"], 2.666, 0, 0, pol, True)
    mf = scf.RHF(ms).sfx2c1e()
    mf.kernel()
    occ = {k: (v // 2, v // 2) for k, v in hf_symm.get_irrep_nelec(ms, mf.mo_coeff, mf.mo_occ).items() if v}
    r = state_delta_so_2c(atoms=["I", "I"], r_angstrom=2.666, charge=0, two_s=0, irrep_nelec=occ, policy=pol,
                          with_cc=False)
    assert r["status"] == "COMPLETED" and r["omega_twice"] == 0
    assert r["delta_so_hartree"]["hf"] < -1.0     # closed-shell core terms (cancel in an EA)


def test_missing_irrep_occupation_fails_closed():
    from openea_benchmark.spin_orbit_2c import state_delta_so_2c
    r = state_delta_so_2c(atoms=["Pb", "O"], r_angstrom=1.93, charge=0, two_s=0, irrep_nelec=None)
    assert r["status"] == "NO_IRREP_OCCUPATION"
