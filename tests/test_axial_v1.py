"""Axial (Lz-adapted) orbitals: real integrals, ROHF and CC identical to the real-orbital
codes where both represent the state; 1Delta as one determinant (pi+^2)."""
import numpy as np
import pytest
from pyscf import cc, gto, scf

from openea_benchmark.axial.basis import axial_ao_transform, axial_integrals
from openea_benchmark.axial.cc import axial_cc
from openea_benchmark.axial.scf import axial_rohf, axial_uhf, minao_density

X3 = {0: (3, 3), 1: (1, 0), -1: (1, 0)}       # NH X 3Sigma-: pi+ pi- (alpha)
A1 = {0: (3, 3), 1: (1, 1)}                    # NH a 1Delta, M_L = 2: pi+^2


def nh(basis="aug-cc-pvdz", spin=2):
    return gto.M(atom="N 0 0 0; H 0 0 1.037", basis=basis, spin=spin, verbose=0)


def test_axial_functions_are_lz_eigenfunctions_up_to_g():
    mol = gto.M(atom="N 0 0 0; N 0 0 1.1", basis="cc-pvqz", verbose=0)   # s..g shells
    u, m = axial_ao_transform(mol)
    with mol.with_common_origin((0.0, 0.0, 0.0)):
        lz = -1j * mol.intor("int1e_cg_irxp", comp=3)[2]
    s = mol.intor("int1e_ovlp")
    lz_ax, s_ax = u.conj().T @ lz @ u, u.conj().T @ s @ u
    # generalized eigenproblem: Lz chi = m S chi, block diagonal in m
    assert np.allclose(lz_ax, s_ax * m[None, :], atol=1e-10)
    assert set(np.abs(m)) == set(range(5))
    assert np.allclose(u.conj().T @ u, np.eye(len(m)))


def test_integrals_are_real_and_conserve_m():
    mol = nh("cc-pvtz")
    ints = axial_integrals(mol)            # raises if any imaginary part survives
    m = ints.m
    p, q, r, s = np.nonzero(np.abs(ints.eri) > 1e-12)
    assert np.all(-m[p] + m[q] - m[r] + m[s] == 0)
    assert np.allclose(ints.eri, ints.eri.transpose(2, 3, 0, 1))      # (pq|rs) = (rs|pq)
    assert np.allclose(ints.eri, ints.eri.transpose(1, 0, 3, 2))      # (pq|rs) = (qp|sr)
    assert not np.allclose(ints.eri, ints.eri.transpose(1, 0, 2, 3))  # but not (qp|rs): 4-fold only


def test_axial_rohf_equals_pyscf_rohf_for_a_real_representable_state():
    mol = nh()
    ref = scf.ROHF(gto.M(atom=mol.atom, basis=mol.basis, spin=2, symmetry="C2v", verbose=0))
    ref.irrep_nelec = {"A1": (3, 3), "B1": (1, 0), "B2": (1, 0)}
    ref.conv_tol = 1e-11
    ref.kernel()
    ints = axial_integrals(mol)
    res = axial_rohf(ints, X3, minao_density(mol, ints))
    assert res.converged and res.e_tot == pytest.approx(ref.e_tot, abs=1e-9)
    assert sum(k * o for k, o in zip(res.mo_m, res.mo_occ)) == 0


def test_semicanonical_axial_ccsd_t_equals_the_stage3_definition():
    mol = nh()
    ref = scf.ROHF(gto.M(atom=mol.atom, basis=mol.basis, spin=2, symmetry="C2v", verbose=0))
    ref.irrep_nelec = {"A1": (3, 3), "B1": (1, 0), "B2": (1, 0)}
    ref.conv_tol = 1e-11
    ref.kernel()
    u = ref.to_uhf()
    u.mo_energy, u.mo_coeff = u.canonicalize(u.mo_coeff, u.mo_occ)
    pc = cc.UCCSD(u)
    pc.frozen, pc.conv_tol, pc.conv_tol_normt = 1, 1e-10, 1e-8
    pc.kernel()
    ints = axial_integrals(mol)
    res = axial_cc(ints, axial_rohf(ints, X3, minao_density(mol, ints)), mol.nelectron, 1, ("ccsd(t)",))
    assert res["ccsd"] == pytest.approx(pc.e_corr, abs=1e-8)
    assert res["ccsd(t)"] == pytest.approx(pc.e_corr + pc.ccsd_t(), abs=1e-8)


def test_one_delta_is_a_single_axial_determinant():
    mol = nh(spin=0)
    ints = axial_integrals(mol)
    delta = axial_rohf(ints, A1, minao_density(mol, ints))
    assert delta.converged and sum(k * o for k, o in zip(delta.mo_m, delta.mo_occ)) == 2
    mol3 = nh()
    sigma = axial_rohf(axial_integrals(mol3), X3, minao_density(mol3, axial_integrals(mol3)))
    # Hund: 3Sigma- below 1Delta (HF overestimates the gap; measured T0 1.56 eV)
    assert 1.2 < (delta.e_tot - sigma.e_tot) * 27.211386 < 2.2
    corr = axial_cc(ints, delta, mol.nelectron, 1, ("ccsd(t)",))
    assert corr["ccsd(t)"] < corr["ccsd"] < 0.0
    with pytest.raises(ValueError):
        axial_rohf(ints, {0: (3, 3), 1: (0, 1)}, minao_density(mol, ints))   # not high spin


def test_axial_uhf_and_its_cc_equal_pyscf_uhf():
    from openea_benchmark.axial.scf import axial_uhf
    mol = nh()
    ref = scf.UHF(gto.M(atom=mol.atom, basis=mol.basis, spin=2, symmetry="C2v", verbose=0))
    ref.irrep_nelec = {"A1": (3, 3), "B1": (1, 0), "B2": (1, 0)}
    ref.conv_tol = 1e-11
    ref.kernel()
    pc = cc.UCCSD(ref)
    pc.frozen, pc.conv_tol, pc.conv_tol_normt = 1, 1e-10, 1e-8
    pc.kernel()
    ints = axial_integrals(mol)
    res = axial_uhf(ints, X3, minao_density(mol, ints))
    assert res.converged and res.e_tot == pytest.approx(ref.e_tot, abs=1e-9)
    corr = axial_cc(ints, res, mol.nelectron, 1, ("ccsd(t)",))
    assert corr["ccsd"] == pytest.approx(pc.e_corr, abs=1e-8)
    assert corr["ccsd(t)"] == pytest.approx(pc.e_corr + pc.ccsd_t(), abs=1e-8)


def test_atomic_lm_blocks_keep_l_pure_orbitals():
    from openea_benchmark.axial.scf import atomic_blocks, atomic_occupation, axial_uhf
    mol = gto.M(atom="N 0 0 0", basis="aug-cc-pvtz", spin=3, verbose=0)    # 4S: p m = 1, 0, -1 (alpha)
    ref = scf.UHF(mol)
    ref.conv_tol = 1e-11
    ref.kernel()
    ints = axial_integrals(mol)
    occ = atomic_occupation({0: 2}, {1: [1, 0, -1]})
    assert occ[(0, 0)] == (2, 2) and occ[(1, 1)] == (1, 0)
    res = axial_uhf(ints, occ, minao_density(mol, ints), block_of_ao=atomic_blocks(mol, ints))
    assert res.converged and res.e_tot == pytest.approx(ref.e_tot, abs=1e-8)
    assert res.s2 == pytest.approx(ref.spin_square()[0], abs=1e-6)   # UHF core spin polarization
    with pytest.raises(ValueError):
        atomic_blocks(nh(), ints)


def test_embedded_atomic_start_reaches_the_molecular_solution():
    # NH X3Sigma- from the l-pure N atom (4S): the open 2p m = +-1 orbitals are followed
    from openea_benchmark.axial.scf import atomic_blocks, atomic_occupation, axial_uhf, embed_atomic_orbitals
    mol = nh()
    ints = axial_integrals(mol)
    n_atom = gto.M(atom="N 0 0 0", basis="aug-cc-pvdz", spin=3, verbose=0)
    ia = axial_integrals(n_atom)
    atom = axial_uhf(ia, atomic_occupation({0: 2}, {1: [1, 0, -1]}), minao_density(n_atom, ia),
                     block_of_ao=atomic_blocks(n_atom, ia))
    dm, ref = embed_atomic_orbitals(mol, ints, 0, n_atom, atom,
                                    lambda spin, j, m, w: spin == 0 and m != 0 and w.get(1, 0) > 0.5)
    assert {m: v[0].shape[1] for m, v in ref.items()} == {1: 1, -1: 1}
    res = axial_uhf(ints, X3, dm, reference=ref)
    plain = axial_uhf(ints, X3, minao_density(mol, ints))
    assert res.converged and res.e_tot == pytest.approx(plain.e_tot, abs=1e-8)


def test_cholesky_integrals_reproduce_dense_scf_and_cc():
    """Cholesky vectors (R - I form, cholesky.py): SCF, J/K and CCSD(T)/CCSDT equal the dense
    integrals to the decomposition threshold, for ROHF (semicanonical) and UHF references."""
    from openea_benchmark.axial.cholesky import ao_cholesky
    from openea_benchmark.axial.scf import axial_uhf, coulomb_exchange
    mol = gto.M(atom="N 0 0 0; H 0 0 1.037", basis="cc-pvdz", spin=2, symmetry="C1", verbose=0)
    b = ao_cholesky(mol, tol=1e-8)
    assert np.abs(np.einsum("Ppq,Prs->pqrs", b, b) - mol.intor("int2e")).max() < 1e-8
    dense, chol = axial_integrals(mol), axial_integrals(mol, cholesky_tol=1e-8)
    assert np.abs(chol.eri.dense() - dense.eri).max() < 1e-8
    d = np.random.default_rng(0).normal(size=dense.hcore.shape)
    for x, y in zip(coulomb_exchange(dense.eri, d + d.T), coulomb_exchange(chol.eri, d + d.T)):
        assert np.abs(x - y).max() < 1e-6
    for occ in (X3, A1):
        r_d = axial_rohf(dense, occ, minao_density(mol, dense))
        r_c = axial_rohf(chol, occ, minao_density(mol, chol))
        assert r_c.e_tot == pytest.approx(r_d.e_tot, abs=1e-7)
        e_d = axial_cc(dense, r_d, mol.nelectron, 1, ("ccsd(t)", "ccsdt"))
        e_c = axial_cc(chol, r_c, mol.nelectron, 1, ("ccsd(t)", "ccsdt"))
        for k in e_d:
            assert r_c.e_tot + e_c[k] == pytest.approx(r_d.e_tot + e_d[k], abs=1e-7)
    u_d, u_c = (axial_uhf(i, X3, minao_density(mol, i)) for i in (dense, chol))
    e_d, e_c = (axial_cc(i, u, mol.nelectron, 1) for i, u in ((dense, u_d), (chol, u_c)))
    assert u_c.e_tot + e_c["ccsd(t)"] == pytest.approx(u_d.e_tot + e_d["ccsd(t)"], abs=1e-7)
    with pytest.raises(NotImplementedError):
        axial_cc(chol, r_c, mol.nelectron, 1, semicanonical=False)


def test_frozen_reference_orbital_at_its_converged_shape_changes_nothing():
    """freeze_reference: freezing an orbital of the converged UHF reproduces that UHF; a
    frozen orbital of another shape gives a higher (upper-bound) energy."""
    from openea_benchmark.axial.scf import axial_uhf
    mol = gto.M(atom="N 0 0 0; H 0 0 1.037", basis="cc-pvdz", spin=2, symmetry="C1", verbose=0)
    ints = axial_integrals(mol)
    free = axial_uhf(ints, X3, minao_density(mol, ints))
    j = [i for i in range(free.nocc[0]) if free.mo_m[0][i] == 1][0]
    none = np.zeros((int(np.sum(ints.m == 1)), 0))
    ref = {1: (free.mo_coeff[0][ints.m == 1][:, [j]], none)}
    frozen = axial_uhf(ints, X3, minao_density(mol, ints), reference=ref, freeze_reference=True)
    assert frozen.converged and frozen.e_tot == pytest.approx(free.e_tot, abs=1e-8)
    s_k = ints.ovlp[np.ix_(ints.m == 1, ints.m == 1)]
    v = [i for i in range(free.nocc[0], len(free.mo_m[0])) if free.mo_m[0][i] == 1][0]
    bent = free.mo_coeff[0][ints.m == 1][:, [j]] + 0.05 * free.mo_coeff[0][ints.m == 1][:, [v]]
    bent /= np.sqrt(bent.T @ s_k @ bent)
    worse = axial_uhf(ints, X3, minao_density(mol, ints), reference={1: (bent, none)}, freeze_reference=True)
    assert worse.converged and worse.e_tot > free.e_tot + 1e-6


def test_ln_oxide_configurations_count_mirror_pairs_once():
    from openea_benchmark.axial.ln_oxide import f_configurations, molecular_occupation
    assert [len(f_configurations(n, 1)) for n in (1, 2, 3, 6, 7, 8, 13, 14)] == [4, 12, 19, 4, 1, 4, 4, 1]
    assert all(c.m_l >= 0 for c in f_configurations(3, 0))
    pro = [c for c in f_configurations(2, 1) if c.f_alpha == (3, 2)][0]
    assert molecular_occupation(pro) == {0: (15, 14), 1: (7, 7), -1: (7, 7), 2: (3, 2), -2: (2, 2), 3: (1, 0)}


def test_two_component_hcore_is_real_and_conserves_omega():
    from openea_benchmark.axial.soc import spinor_hcore
    mol = gto.M(atom="Br 0 0 0; H 0 0 1.41", basis="cc-pvdz", verbose=0)
    u, m = axial_ao_transform(mol)
    h2, hsf = spinor_hcore(mol, u)          # raises if not real
    n = len(m)
    dm = m[:, None] - m[None, :]
    assert np.abs(h2[:n, :n][dm != 0]).max() < 1e-8 and np.abs(h2[n:, n:][dm != 0]).max() < 1e-8
    ab = h2[:n, n:]
    assert np.abs(ab[dm != -1]).max() < 1e-8 and np.abs(ab[dm == -1]).max() > 1e-3   # alpha m <-> beta m+1
    assert np.allclose(hsf, 0.5 * (h2[:n, :n] + h2[n:, n:]))


def test_spin_free_ghf_gccsd_t_equals_axial_uhf_ccsd_t():
    """Omega-blocked GHF + GCCSD(T) with a spin-free hcore reproduces the axial UHF and its
    CCpy CCSD(T) (dense and Cholesky integrals), for M_S = +S and the flipped M_S = -S."""
    from openea_benchmark.axial.scf import axial_uhf
    from openea_benchmark.axial.soc import axial_ghf, ghf_cc, spinor_start
    mol = gto.M(atom="N 0 0 0; H 0 0 1.037", basis="cc-pvdz", spin=2, symmetry="C1", verbose=0)
    for tol in (None, 1e-8):
        ints = axial_integrals(mol, cholesky_tol=tol)
        u = axial_uhf(ints, X3, minao_density(mol, ints))
        ref = axial_cc(ints, u, mol.nelectron, 1)
        n = ints.hcore.shape[0]
        h = np.block([[ints.hcore, np.zeros((n, n))], [np.zeros((n, n)), ints.hcore]])
        for flip in (False, True):
            g = axial_ghf(ints, h, spinor_start(u, flip)[0])
            assert g.converged and g.e_tot == pytest.approx(u.e_tot, abs=1e-8)
            c = ghf_cc(ints, h, g, 2)
            assert c["ccsd(t)"] == pytest.approx(ref["ccsd(t)"], abs=2e-8)


def test_axial_ccsdt_as_m_conserving_ccp_equals_dense():
    """CCSDT over the M_L-conserving triples (CC(P), cc_pspace with m summed) equals CCpy's
    dense CCSDT for the NH 1Delta pi+^2 determinant and the X 3Sigma- UHF."""
    from openea_benchmark.axial.scf import axial_uhf
    mol = gto.M(atom="N 0 0 0; H 0 0 1.037", basis="cc-pvdz", spin=0, symmetry="C1", verbose=0)
    ints = axial_integrals(mol, cholesky_tol=1e-8)
    a1 = axial_rohf(ints, A1, minao_density(mol, ints))
    e_p = axial_cc(ints, a1, mol.nelectron, 1, ("ccsdt",))
    e_d = axial_cc(ints, a1, mol.nelectron, 1, ("ccsdt",), ccsdt="dense")
    assert e_p["ccsdt"] == pytest.approx(e_d["ccsdt"], abs=1e-8)
    mol3 = gto.M(atom="N 0 0 0; H 0 0 1.037", basis="cc-pvdz", spin=2, symmetry="C1", verbose=0)
    ints3 = axial_integrals(mol3)
    u = axial_uhf(ints3, X3, minao_density(mol3, ints3))
    assert axial_cc(ints3, u, mol3.nelectron, 1, ("ccsdt",))["ccsdt"] == pytest.approx(
        axial_cc(ints3, u, mol3.nelectron, 1, ("ccsdt",), ccsdt="dense")["ccsdt"], abs=1e-8)


@pytest.mark.parametrize("reference", ["rohf", "uhf"])
def test_m_blocked_symcc_ccsd_t_equals_dense_ccpy(reference, monkeypatch):
    """CCSD(T) on m blocks from Cholesky vectors (symcc + CCpy (T) loops) = CCpy dense."""
    pytest.importorskip("symcc")
    from openea_benchmark.axial.cc import ENGINE_ENV, symcc_ccsd_t
    monkeypatch.setenv(ENGINE_ENV, "ccpy")      # reference: CCpy on dense integrals
    mol = nh("aug-cc-pvdz")
    ints = axial_integrals(mol, cholesky_tol=1e-10)
    ref = (axial_rohf(ints, X3, minao_density(mol, ints)) if reference == "rohf"
           else axial_uhf(ints, X3, minao_density(mol, ints)))
    dense = axial_cc(ints, ref, mol.nelectron, 1, ("ccsd(t)",))
    diag = {}
    blocked = symcc_ccsd_t(ints, ref, mol.nelectron, 1, diagnostics=diag)
    assert blocked["ccsd"] == pytest.approx(dense["ccsd"], abs=1e-8)
    assert blocked["ccsd(t)"] == pytest.approx(dense["ccsd(t)"], abs=1e-8)
    assert diag["ccsd"]["engine"] == "SYMCC_M_BLOCKS"


def test_gccsd_retries_with_shifted_denominators(monkeypatch):
    """A GCCSD that does not converge is retried with the scalar CC's denominator shift (DIIS 12,
    twice the iterations); the shifted solution is the unshifted one (TbAt SO point, 2026-12-03)."""
    from pyscf.cc import gccsd

    from openea_benchmark.axial.scf import axial_uhf
    from openea_benchmark.axial.soc import GCCSD_MAX_CYCLE, axial_ghf, ghf_cc, spinor_start
    mol = gto.M(atom="N 0 0 0; H 0 0 1.037", basis="cc-pvdz", spin=2, symmetry="C1", verbose=0)
    ints = axial_integrals(mol, cholesky_tol=1e-8)
    u = axial_uhf(ints, X3, minao_density(mol, ints))
    n = ints.hcore.shape[0]
    h = np.block([[ints.hcore, np.zeros((n, n))], [np.zeros((n, n)), ints.hcore]])
    g = axial_ghf(ints, h, spinor_start(u, False)[0])
    plain = ghf_cc(ints, h, g, 2)
    assert plain["retried_with_shift"] is False
    original, calls = gccsd.GCCSD.kernel, []

    def kernel(self, *args, **kwargs):
        calls.append((self.level_shift, self.max_cycle, self.diis_space))
        if len(calls) == 1:
            self.max_cycle = 2              # the first attempt cannot converge
        return original(self, *args, **kwargs)
    monkeypatch.setattr(gccsd.GCCSD, "kernel", kernel)
    shifted = ghf_cc(ints, h, g, 2)
    assert shifted["retried_with_shift"] and calls[1] == (0.3, 2 * GCCSD_MAX_CYCLE, 12)
    assert shifted["ccsd(t)"] == pytest.approx(plain["ccsd(t)"], abs=1e-7)


@pytest.mark.parametrize("engine", ["ccpy", "symcc"])
def test_solution_with_large_singles_is_not_accepted(engine, monkeypatch):
    """A converged CC solution with max |t1| above MAX_T1_ACCEPTED raises CCNotConverged (the
    point is then CC_NOT_CONVERGED, not COMPLETED): UO 2026-12-05, spurious roots with
    max |t1| 0.68-1.76 from the shifted retry, one 5.6 eV below all real configurations."""
    from openea_benchmark.axial import cc as acc
    if engine == "symcc":
        pytest.importorskip("symcc")
    monkeypatch.setenv(acc.ENGINE_ENV, engine)
    mol = nh("cc-pvdz")
    ints = axial_integrals(mol, cholesky_tol=1e-8)
    ref = axial_uhf(ints, X3, minao_density(mol, ints))      # UHF: the m-blocked path takes it under symcc
    diag = {}
    e = axial_cc(ints, ref, mol.nelectron, 1, ("ccsd(t)",), diagnostics=diag)
    key = "ccsd" if engine == "symcc" else "ccsd(t)"          # the dense path files it under the method
    assert diag[key]["max_t1"] < acc.MAX_T1_ACCEPTED and "ccsd(t)" in e
    assert (diag[key].get("engine") == "SYMCC_M_BLOCKS") == (engine == "symcc")
    monkeypatch.setattr(acc, "MAX_T1_ACCEPTED", 0.5 * diag[key]["max_t1"])
    with pytest.raises(acc.CCNotConverged, match="max \\|t1\\|"):
        axial_cc(ints, ref, mol.nelectron, 1, ("ccsd(t)",))


def _scrambled(res, seed=3, angle=0.05):
    """The converged orbitals rotated by random occupied-virtual angles within each m block."""
    from scipy.linalg import expm

    from openea_benchmark.axial.scf import AxialUHFResult
    rng = np.random.default_rng(seed)
    coeffs = []
    for sp in (0, 1):
        c, m, no = res.mo_coeff[sp], np.asarray(res.mo_m[sp]), res.nocc[sp]
        k = np.zeros((c.shape[1], c.shape[1]))
        blk = rng.uniform(-angle, angle, (c.shape[1] - no, no)) * (m[no:, None] == m[None, :no])
        k[no:, :no], k[:no, no:] = blk, -blk.T
        coeffs.append(c @ expm(k))
    return AxialUHFResult(e_tot=0.0, converged=False, cycles=0, mo_coeff=tuple(coeffs), mo_energy=res.mo_energy,
                          nocc=res.nocc, mo_m=res.mo_m, s2=0.0)


@pytest.mark.parametrize("occupation,spin", [(X3, 2), (A1, 0)])
def test_square_gradient_minimization_returns_to_the_stationary_determinant(occupation, spin):
    """SGM from orbitals rotated 0.05 rad away from a converged determinant (NH X 3Sigma-, the
    minimum; NH a 1Delta pi+^2, an excited determinant held by MOM) converges back to it: same
    energy, gradient below the threshold."""
    from openea_benchmark.axial.scf import axial_uhf_sgm
    mol = nh("cc-pvdz", spin=spin)
    ints = axial_integrals(mol, cholesky_tol=1e-10)
    ref = axial_uhf(ints, occupation, minao_density(mol, ints))
    assert ref.converged
    out = axial_uhf_sgm(ints, _scrambled(ref), conv_tol_grad=1e-6)
    assert out.converged and out.solver == "SGM"
    assert out.e_tot == pytest.approx(ref.e_tot, abs=1e-8)


@pytest.mark.parametrize("sgm_converges", [True, False])
def test_diatomic_scf_hands_an_unconverged_determinant_to_sgm(monkeypatch, sgm_converges):
    """diatomic_scf: a DIIS SCF that does not converge goes to SGM from its end point with the
    same reference and freezing; a converged SGM result replaces it, a failed one does not."""
    import types

    from openea_benchmark.axial import ln_diatomic as ld
    from openea_benchmark.axial import scf as ascf
    calls = {}
    stalled = types.SimpleNamespace(converged=False, solver="DIIS", e_tot=-1.0)
    rescued = types.SimpleNamespace(converged=sgm_converges, solver="SGM", e_tot=-1.1)
    monkeypatch.setattr(ld, "embedded_start", lambda *a, **k: ("mol", "ints", {"ref": 1}, "start", "ion"))
    monkeypatch.setattr(ld, "molecular_occupation", lambda *a, **k: {0: (1, 1)})
    monkeypatch.setattr(ascf, "axial_uhf", lambda *a, **k: stalled)

    def sgm(ints, res, **kw):
        calls.update(start=res, **kw)
        return rescued
    monkeypatch.setattr(ascf, "axial_uhf_sgm", sgm)
    from openea_benchmark.axial.ln_diatomic import LnXConfig
    _, _, res, _ = ld.diatomic_scf("U", "O", LnXConfig((0,), (), 1, 1, (2,), (), series="An"), 1.9, freeze_f=True)
    assert calls["start"] is stalled and calls["freeze_reference"] is True and calls["reference"] == {"ref": 1}
    assert res is (rescued if sgm_converges else stalled)


def test_sgm_stagnation_criterion():
    """No 10 % improvement of max |F_ai| over SGM_STAGNATION_WINDOW steps: Delta sits at a nonzero
    minimum (UO 5f1 m=0 7s2 6d1: 3.9e-3 for 150 steps); steady decrease is progress."""
    from openea_benchmark.axial.scf import sgm_stagnated
    flat = [4.3e-3] * 5 + [3.95e-3, 3.92e-3, 3.91e-3, 3.91e-3, 3.91e-3, 3.91e-3]
    falling = [4e-3 * 0.8 ** k for k in range(11)]
    assert sgm_stagnated(flat, window=5) and not sgm_stagnated(falling, window=5)
    assert not sgm_stagnated(flat[:5], window=5)


def test_scf_stops_when_the_gradient_stagnates(monkeypatch):
    """The DIIS SCF asks the stagnation criterion (sgm_stagnated, tested on its own) every cycle
    with the gradient history and its window, stops as not converged when it fires, and runs on
    with stagnation_window=0."""
    from openea_benchmark.axial import scf as ascf
    seen = []

    def fires_at_ten(history, window=None):
        seen.append((len(history), window))
        return len(history) >= 10
    monkeypatch.setattr(ascf, "sgm_stagnated", fires_at_ten)
    mol = nh("cc-pvdz", spin=2)
    ints = axial_integrals(mol, cholesky_tol=1e-10)
    stopped = ascf.axial_uhf(ints, X3, minao_density(mol, ints), conv_tol_grad=0.0, max_cycle=300)
    assert not stopped.converged and stopped.cycles == 10 and seen[-1] == (10, ascf.SCF_STAGNATION_WINDOW)
    seen.clear()
    full = ascf.axial_uhf(ints, X3, minao_density(mol, ints), conv_tol_grad=0.0, max_cycle=30, stagnation_window=0)
    assert full.cycles == 30 and not seen


def test_ghf_accepts_an_energy_stable_solution_at_the_gradient_noise_floor(monkeypatch):
    """UO SO points (2026-12-09): energy stationary to 1e-12 Eh while the commutator hovers at
    1-2e-7, just above conv_tol_grad.  With a gradient noise floor of ~1e-6 (noise added to the
    Fock matrix) the GHF converges by the energy-stable rule to the exact energy; without the rule
    it does not converge."""
    from openea_benchmark.axial import soc
    from openea_benchmark.axial.scf import axial_uhf
    mol = gto.M(atom="N 0 0 0; H 0 0 1.037", basis="cc-pvdz", spin=2, symmetry="C1", verbose=0)
    ints = axial_integrals(mol, cholesky_tol=1e-8)
    u = axial_uhf(ints, X3, minao_density(mol, ints))
    n = ints.hcore.shape[0]
    h = np.block([[ints.hcore, np.zeros((n, n))], [np.zeros((n, n)), ints.hcore]])
    start = soc.spinor_start(u, False)[0]
    exact = soc.axial_ghf(ints, h, start)
    assert exact.converged and exact.converged_by == "gradient"
    original, rng = soc.ghf_fock, np.random.default_rng(7)

    def noisy(ints_, h2, dm):
        f, e = original(ints_, h2, dm)
        x = rng.normal(scale=5e-7, size=f.shape)
        return f + x + x.T, e
    monkeypatch.setattr(soc, "ghf_fock", noisy)
    g = soc.axial_ghf(ints, h, start, max_cycle=80)
    assert g.converged and g.converged_by == "energy_stable" and 1e-7 < g.grad < 1e-5
    assert g.e_tot == pytest.approx(exact.e_tot, abs=1e-8)
    monkeypatch.setattr(soc, "GHF_ENERGY_STABLE_CYCLES", 10 ** 6)
    assert not soc.axial_ghf(ints, h, start, max_cycle=80).converged
