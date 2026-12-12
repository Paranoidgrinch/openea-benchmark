"""SO-CASPT2 manifold (so_manifold.py): ionic-model active space, Molcas input, parsing of real
OpenMolcas RASSI output (UO- and UH-, 2026-12-09 validation runs)."""
from pathlib import Path

import pytest

from openea_benchmark import so_manifold as sm

DATA = Path(__file__).parent / "data"
H2EV = 27.211386245988


def test_active_space_from_the_ionic_model():
    # U [Rn] core (4f14 5d10 6s2 6p6): a 23, b 20 in C2; U 6s 6p correlated in CASPT2
    assert sm.active_space("U", "H", -1) == {"n_active": 6, "inactive": (24, 20), "ras2": (7, 6), "frozen": (21, 18)}
    assert sm.active_space("U", "H", 0)["n_active"] == 5
    assert sm.active_space("U", "O", 0) == {"n_active": 4, "inactive": (26, 22), "ras2": (7, 6), "frozen": (22, 18)}
    tbo = sm.active_space("Tb", "O", 0)          # [Xe] core a 15, b 12 + O2- (1s 2s 2p)
    assert tbo["n_active"] == 9 and tbo["inactive"] == (18, 14) and tbo["frozen"] == (14, 10)
    with pytest.raises(ValueError):
        sm.active_space("Tb", "C", 0)


def test_input_uses_single_state_caspt2_and_spin_orbit_rassi():
    space = sm.active_space("U", "O", -1)
    blocks = sm.default_blocks(space["n_active"])
    assert [b[:2] for b in blocks] == [(6, 1), (6, 2), (4, 1), (4, 2)]
    text = sm.molcas_input("U", "O", -1, 1.86, blocks, space)
    assert text.count("&RASSCF") == 4 and text.count("NoMult") == 4 and "Inactive = 26 22" in text
    # every block from the same guess orbitals (no order dependence, no common orbitals of one spin)
    assert text.count(">>> COPY $Project.GssOrb INPORB") == 4 and text.count("LumOrb") == 4 and "&GUESSORB" in text
    assert "SpinOrbit" in text and "EJOB" in text and "MEES" in text and "Group = XY" in text


def test_parse_uo_anion_manifold():
    blocks = [(4, 1, 10), (4, 2, 10), (6, 1, 6), (6, 2, 6)]
    parsed = sm.parse((DATA / "manifold_uom_rassi.txt").read_text(), blocks)
    assert len(parsed["sf"]) == 32 and parsed["sf"][0]["lambda"] == 6 and parsed["sf"][0]["mult"] == 4
    g = sm.ground(parsed)
    assert g["omega"] == 4.5 and g["parent"] == {"mult": 4, "lambda": 6, "weight": pytest.approx(0.894, abs=0.01)}
    assert g["delta_so_hartree"] * H2EV == pytest.approx(-0.748, abs=0.002)


def test_parse_uh_anion_manifold():
    blocks = [(5, 1, 10), (5, 2, 10), (7, 1, 6), (7, 2, 6)]
    g = sm.ground(sm.parse((DATA / "manifold_uhm_rassi.txt").read_text(), blocks))
    assert g["omega"] == 6.0 and g["parent"]["mult"] == 5 and g["parent"]["lambda"] == 8
    assert g["delta_so_hartree"] * H2EV == pytest.approx(-0.929, abs=0.003)
