"""Building block B2a: CASCI state funnel over axial (pure-Lambda) determinants."""
import numpy as np
import pytest


def test_valence_labels_by_element_class():
    from openea_benchmark.state_funnel import valence_labels
    assert valence_labels("H") == ["H 1s"]
    assert valence_labels("O") == ["O 2s", "O 2p"]
    assert valence_labels("Fe") == ["Fe 4s", "Fe 3d"]
    assert valence_labels("Pt") == ["Pt 6s", "Pt 5d"]
    assert valence_labels("I") == ["I 5s", "I 5p"]
    with pytest.raises(ValueError):
        valence_labels("Tb")


def test_mirror_overlap_separates_sigma_plus_and_minus():
    """Two electrons in pi+ / pi- (orbitals 0: m=+1, 1: m=-1, mirror images of each other):
    the triplet |pi+ pi-| (both alpha) is Sigma-, the singlet combination with opposite spins
    and + sign is Sigma+."""
    from openea_benchmark.state_funnel import _mirror_sign_overlap
    mirror = np.array([1, 0])
    # M_S = 1: one alpha string (both orbitals), no beta
    trip = np.array([[1.0]])
    assert _mirror_sign_overlap(trip, 2, (2, 0), mirror) == pytest.approx(-1.0)
    # M_S = 0: strings alpha {0},{1} x beta {0},{1}; (|0a 1b| + |1a 0b|)/sqrt2 is Sigma+
    ci = np.zeros((2, 2))
    ci[0, 1] = ci[1, 0] = 1 / np.sqrt(2)
    assert _mirror_sign_overlap(ci, 2, (1, 1), mirror) == pytest.approx(1.0)
    ci[1, 0] = -ci[1, 0]
    assert _mirror_sign_overlap(ci, 2, (1, 1), mirror) == pytest.approx(-1.0)


def test_nh_funnel_finds_triplet_ground_delta_and_flags_the_open_shell_sigma_plus():
    """NH: X3Sigma- lowest; a1Delta is one axial determinant |pi+ pi+|; b1Sigma+ needs two
    determinants (multireference flag).  Experiment: a1Delta 1.56 eV, b1Sigma+ 2.63 eV."""
    from openea_benchmark.state_funnel import StateFunnelPolicy, funnel
    r = funnel(atoms=["N", "H"], r_angstrom=1.036, charge=0, reference_two_s=2,
               reference_irrep_nelec={"A1": (3, 3), "B1": (1, 0), "B2": (1, 0)}, basis="aug-cc-pvdz",
               policy=StateFunnelPolicy(window_ev=3.5, with_cc=False))
    assert r["status"] == "COMPLETED"
    assert r["active_space"]["orbitals"] == 5 and r["active_space"]["electrons"] == 6
    states = {s["label"]: s for s in r["states"]}
    assert r["states"][0]["label"] == "3Sigma-"
    assert states["1Delta"]["single_determinant"] and 1.0 < states["1Delta"]["cas_gap_ev"] < 2.5
    assert not states["1Sigma+"]["single_determinant"]
    assert states["1Delta"]["cas_gap_ev"] < states["1Sigma+"]["cas_gap_ev"]
