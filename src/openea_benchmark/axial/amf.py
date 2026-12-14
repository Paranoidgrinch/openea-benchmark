"""X2CAMF: atomic mean-field two-electron spin-orbit (and Breit) terms for the two-component GHF.

The X2C-1e Hamiltonian of ``soc.spinor_hcore`` carries the one-electron spin-orbit
operator only; the two-electron spin-orbit interaction screens it (the spin-other-orbit
and spin-same-orbit terms of the core electrons), so X2C-1e overestimates every
spin-orbit splitting (5p of Xe, 6p of Pb: ~10-20 %).  The X2CAMF scheme (Liu & Cheng,
JCP 148, 144108 (2018); Zhang & Cheng, JPCA 126, 4537 (2022)) adds per atom the
spin-dependent Coulomb (and, with Breit, the whole Breit) mean field of the atomic
Dirac-Hartree-Fock orbitals, transformed to the two-component picture with the atomic X
and R matrices:  h_X2CAMF = h_X2C-1e + h_2c,AMF.  The two-electron interaction stays the
non-relativistic Coulomb one, so the GHF / GCCSD(T) code is unchanged.

``x2camf.amfi`` (github.com/Warlocat/x2camf, Apache-2.0) returns h_2c,AMF in the j-adapted
spinor basis of the uncontracted molecule; it is turned into the spin-orbital basis
[alpha AOs, beta AOs] with libcint's spinor coefficients and contracted like PySCF's
X2C hcore.  Its atomic DHF needs a large C stack (the main thread's 8 MB segfaults for
I / Pb in ANO-RCC): it runs in a thread with AMF_THREAD_STACK_BYTES.

Total energies are not comparable with DHF ones: a mean field added as a one-electron
operator counts the core's two-electron spin-orbit / Breit energy twice (Xe, ANO-RCC:
X2CAMF-DCB - X2CAMF-DC = +11.5 Eh, DHF-Gaunt - DHF = +5.8 Eh).  Energy differences
(EA, Delta_SO, splittings) are what the scheme is built for.
"""
from __future__ import annotations

import threading

import numpy as np

AMF_THREAD_STACK_BYTES = 1 << 30
# x2camf flavors: (with_gaunt, with_gauge).  "dc": spin-dependent Coulomb only; "dcg": + Gaunt;
# "dcb": + full Breit (Gaunt + gauge term, Zhang & Cheng 2022).  DC is the validated default
# (docs/OPENEA_V1_SPIN_ORBIT_2C.md: OH, halogen atoms closer to experiment; DCB 3-12 % smaller).
FLAVORS = {"dc": (False, False), "dcg": (True, False), "dcb": (True, True)}
DEFAULT_FLAVOR = "dc"

_ATOM_CACHE: dict = {}


def _uncontracted_shells(mol, atom_label):
    from pyscf.gto import mole
    raw = mole.uncontracted_basis(mol._basis[atom_label])
    return tuple((int(b[0]), float(b[-1][0])) for b in raw)


def _run_with_large_stack(func):
    out, err = {}, {}

    def target():
        try:
            out["value"] = func()
        except BaseException as exc:   # re-raised in the caller's thread
            err["exc"] = exc
    old = threading.stack_size()
    threading.stack_size(AMF_THREAD_STACK_BYTES)
    try:
        t = threading.Thread(target=target, name="x2camf")
        t.start()
    finally:
        threading.stack_size(old)
    t.join()
    if "exc" in err:
        raise err["exc"]
    return out["value"]


def atomic_amf_spinor(mol, flavor: str = DEFAULT_FLAVOR) -> np.ndarray:
    """h_2c,AMF of every atom of ``mol`` in the j-adapted spinor basis of the uncontracted
    molecule (``x2camf.amfi``), atomic blocks cached by (element, primitives, flavor)."""
    from x2camf.x2camf import _amf, construct_molecular_matrix
    from pyscf.data import elements
    from pyscf.gto import mole
    from pyscf.x2c import x2c
    gaunt, gauge = FLAVORS[flavor]
    soc_int_flavor = (int(gaunt) << 0) + (int(gauge) << 1)
    blocks = {}
    for label in {a[0] for a in mol._atom}:
        symbol = mole._std_symbol(label)
        shells = _uncontracted_shells(mol, label)
        key = (symbol, shells, flavor)
        if key not in _ATOM_CACHE:
            shell = np.array([s[0] for s in shells], dtype=int)
            exp_a = np.array([s[1] for s in shells])
            z = int(elements.charge(symbol))
            _ATOM_CACHE[key] = _run_with_large_stack(lambda: _amf(z, shell, exp_a, soc_int_flavor, 0))
        blocks[label] = _ATOM_CACHE[key]
    xobj = x2c.X2C(mol)
    xmol, _ = xobj.get_xmol()
    # construct_molecular_matrix indexes the blocks by xmol.elements (element symbols); our
    # cache is keyed by the atom label, identical for unlabelled atoms
    by_element = {mole._std_symbol(lbl): blk for lbl, blk in blocks.items()}
    if len(by_element) != len(blocks):
        raise ValueError("x2camf: two atom labels of one element with different bases")
    return construct_molecular_matrix(by_element, xmol.aoslice_2c_by_atom(), xmol, xmol.nao_2c(), False)


def amf_spin_orbital(mol, flavor: str = DEFAULT_FLAVOR) -> np.ndarray:
    """h_2c,AMF in the spin-orbital basis [alpha AOs, beta AOs] of ``mol`` (complex,
    Hermitian), contracted with the same coefficients as PySCF's GHF X2C hcore."""
    from pyscf.x2c import x2c
    if mol.has_ecp():
        raise ValueError("X2CAMF needs all-electron atoms (no ECP)")
    amf = atomic_amf_spinor(mol, flavor)
    xmol, contr = x2c.SpinOrbitalX2CHelper(mol).get_xmol()
    ca, cb = xmol.sph2spinor_coeff()
    c2 = np.vstack((ca, cb))
    a = c2 @ amf @ c2.conj().T
    if contr is not None:
        np_, nc = contr.shape
        cc = np.zeros((2 * np_, 2 * nc))
        cc[:np_, :nc] = cc[np_:, nc:] = contr
        a = cc.T @ a @ cc
    return 0.5 * (a + a.conj().T)


def x2camf_hcore(mol, flavor: str = DEFAULT_FLAVOR) -> np.ndarray:
    """Two-component X2CAMF one-electron Hamiltonian, spin-orbital basis (as GHF.x2c1e)."""
    from pyscf import scf
    return scf.GHF(mol).x2c1e().get_hcore() + amf_spin_orbital(mol, flavor)
