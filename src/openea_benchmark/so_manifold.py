"""SO-CASPT2 manifold of an f-element diatomic with an ionic partner (literature recipe, 2026-12-09).

How published f-element diatomic EAs are computed (de Melo, Peterson, Bowen, Dixon: UH-, UN-; FPD):
SA-CASSCF over the low Lambda-S states with the metal f, d, s shells active, CASPT2 for the dynamic
correlation, spin-orbit by state interaction (H_el + H_SO in the basis of the spin-free states, CASPT2
energies on the diagonal); CCSD(T)/CBS only for the spin-free parent state of the lowest Omega level.
The manifold gives the ground Omega level, its parent Lambda-S state and the SO increment; it never
needs a single determinant of a multireference state to converge.

Here (OpenMolcas): group XY = C2 about the bond (both components of a Lambda state in one irrep:
even Lambda in a, odd in b), ANO-RCC-VTZP, AMFI; per (spin, irrep) one state-averaged CASSCF, then
single-state CASPT2 for each root (``NoMult``: multistate CASPT2 mixes different Lambda in C2, UH
2026-12-09), RASSI with SpinOrbit and EJOB (CASPT2 energies) and the <Lz> matrix (MEES) for Lambda.
UH- / UH (validation, de Melo et al.): ground Omega 6 / 4.5 as published, SO contribution to the EA
+0.15 eV (published +0.140).

Active space: the metal's open f, (n+1)d and (n+2)s shells (13 orbitals: 7 a + 6 b), electrons from
the ionic model (metal valence electrons minus those the partner takes, plus the extra electron of the
anion).  Inactive: the metal's noble-gas core ([Xe] or [Rn] with 4f14) and the partner's closed anion
shells.  CASPT2 correlates the metal's outermost core s, p shells and the partner's valence shell."""
from __future__ import annotations

import os
import re
import subprocess
from hashlib import sha256
from pathlib import Path

import numpy as np

H2EV = 27.211386245988
BASIS = "ANO-RCC-VTZP"
ROOTS = 10
IPEA, IMAGINARY = 0.25, 0.1
LAMBDA_TOL = 0.15


def irrep_counts(shells) -> tuple[int, int]:
    """(a, b) orbitals of closed (n, l) shells in C2 about the axis: even m in a, odd m in b."""
    a = sum(l + 1 if l % 2 == 0 else l for _, l in shells)
    b = sum(2 * l + 1 for _, l in shells) - a
    return a, b


def active_space(element: str, partner: str, charge: int) -> dict:
    """Ionic-model CAS: metal f + d + s active, metal core + partner anion shells inactive."""
    from .axial.ln_diatomic import F_SERIES, NOBLE_CORES, PARTNER_ACCEPTS, Z, atomic_number, series_of
    if partner not in PARTNER_ACCEPTS:
        raise ValueError(f"{partner}: not an ionic partner (manifold for ionic partners only so far)")
    series = F_SERIES[series_of(element)]
    metal_core = NOBLE_CORES[series.core]
    partner_shells = NOBLE_CORES[atomic_number(partner) + PARTNER_ACCEPTS[partner]]
    n_act = Z[element] - series.core - PARTNER_ACCEPTS[partner] - charge
    if not 0 < n_act < 26:
        raise ValueError(f"{element}{partner} charge {charge}: {n_act} active electrons")
    outer = lambda shells: [s for s in shells if s[1] <= 1 and s[0] == max(t[0] for t in shells if t[1] == s[1])]
    frozen_metal = [s for s in metal_core if s not in outer(metal_core)]
    n_val = max(n for n, _ in partner_shells) if partner_shells else 0
    frozen_partner = [s for s in partner_shells if s[0] < n_val]
    ia, ib = irrep_counts(metal_core)
    pa, pb = irrep_counts(partner_shells)
    fa, fb = irrep_counts(frozen_metal + frozen_partner)
    return {"n_active": n_act, "inactive": (ia + pa, ib + pb), "ras2": irrep_counts([(4, 3), (5, 2), (6, 0)]),
            "frozen": (fa, fb)}


def default_blocks(n_active: int, roots: int = ROOTS) -> list[tuple[int, int, int]]:
    """(2S+1, irrep, roots): the two highest spins (all active electrons unpaired, one pair
    flipped), both C2 irreps, roots capped by the CSF count."""
    from .spin_orbit_stage import csf_count
    blocks = []
    for two_s in (n_active, n_active - 2):
        if two_s < 0:
            continue
        for irrep in (1, 2):
            n = min(roots, csf_count((7, 6), n_active, two_s, symmetry=irrep))
            if n > 0:
                blocks.append((two_s + 1, irrep, n))
    return blocks


def _head(element: str, partner: str, r_angstrom: float) -> list[str]:
    return ["&GATEWAY", "Coord", "2", "Angstrom", f"{element}1  0.0 0.0 0.0",
            f"{partner}2  0.0 0.0 {float(r_angstrom):.6f}", "Group = XY", f"Basis = {BASIS}", "AMFI",
            "AngMom = 0.0 0.0 0.0", "", "&SEWARD", "", "&GUESSORB", ""]


def _rasscf(charge: int, block, space: dict, title: str, extra=()) -> list[str]:
    mult, irrep, nroots = block
    ia, ib = space["inactive"]
    ra, rb = space["ras2"]
    return ["&RASSCF", f"Title = q{charge} 2S+1={mult} irrep {irrep} {title}", f"Symmetry = {irrep}",
            f"Spin = {mult}", f"Charge = {charge}", f"nActEl = {space['n_active']} 0 0",
            f"Inactive = {ia} {ib}", f"Ras2 = {ra} {rb}", f"CIRoot = {nroots} {nroots} 1",
            "Iterations = 200 100", *extra, ""]


def molcas_input(element: str, partner: str, charge: int, r_angstrom: float, blocks, space: dict) -> str:
    """Every block its own state-averaged CASSCF, each started from the same guess orbitals
    (GuessOrb), then single-state CASPT2; RASSI couples the blocks (non-orthogonal orbital sets).
    Starting a block from the previous block's orbitals made the result depend on the order (UO-
    2026-12-12: sextets first sent the quartet a block to a solution with 4I 0.56 eV too high);
    one block's orbitals for all blocks favoured that block's spin (UO: triplet orbitals put 3H
    below 5I, against the experimental X(1)4 from 5I)."""
    fa, fb = space["frozen"]
    lines = _head(element, partner, r_angstrom)
    for k, (mult, irrep, nroots) in enumerate(blocks, start=1):
        roots = " ".join(str(i) for i in range(1, nroots + 1))
        lines += [">>> COPY $Project.GssOrb INPORB", ""] + \
                 _rasscf(charge, (mult, irrep, nroots), space, "", ("LumOrb",)) + \
                 [f">>> COPY $Project.JobIph JOBIPH{k}", "",
                  "&CASPT2", f"Multistate = {nroots} {roots}", "NoMult", f"Imaginary = {IMAGINARY}",
                  f"IPEA = {IPEA}", f"Frozen = {fa} {fb}", "MaxIter = 100", "",
                  f">>> COPY $Project.JobMix JOB{k:03d}", ""]
    lines += ["&RASSI", f"Nr of JobIph = {len(blocks)} " + " ".join(str(b[2]) for b in blocks)]
    lines += [" ".join(str(i) for i in range(1, b[2] + 1)) for b in blocks]
    lines += ["SpinOrbit", "EJOB", "Prop = 1", "'AngMom' 3", "MEES", ""]
    return "\n".join(lines)


def parse_lz(text: str, n: int) -> np.ndarray:
    """The n x n <i|Lz|j> matrix of the spin-free states (RASSI MEES, printed in column blocks)."""
    start = text.index("PROPERTY: ANGMOM     COMPONENT:   3")
    seg = text[start:]
    lz = np.zeros((n, n))
    seen = set()
    for blk in re.finditer(r"STATE((?:\s+\d+)+)\s*\n\s*\n((?:\s*\d+(?:\s+-?\d\.\d+E[+-]\d+)+\s*\n)+)", seg):
        cols = [int(c) - 1 for c in blk.group(1).split()]
        if any(c >= n for c in cols) or set(cols) & seen:
            break
        seen |= set(cols)
        for line in blk.group(2).strip().splitlines():
            parts = line.split()
            i = int(parts[0]) - 1
            if i < n:
                for c, v in zip(cols, parts[1:]):
                    lz[i, c] = float(v)
        if len(seen) == n:
            break
    return lz


def parse(text: str, blocks) -> dict:
    """Spin-free states (spin, irrep, CASPT2 energy, Lambda) and SO states (energy, Omega,
    weights of spin-free states) of a RASSI SpinOrbit + MEES run."""
    sf_e = [float(x) for x in re.findall(r"::\s+RASSI State\s+\d+\s+Total energy:\s+(-?\d+\.\d+)", text)]
    so_e = [float(x) for x in re.findall(r"::\s+SO-RASSI State\s+\d+\s+Total energy:\s+(-?\d+\.\d+)", text)]
    labels = [(mult, irrep) for mult, irrep, nroots in blocks for _ in range(nroots)]
    n = len(labels)
    if len(sf_e) != n:
        raise ValueError(f"{len(sf_e)} spin-free energies for {n} roots")
    lz = parse_lz(text, n)
    sf = []
    for i, (mult, irrep) in enumerate(labels):
        same = [j for j in range(n) if j != i and labels[j] == labels[i]]
        mag = max((abs(lz[i, j]) for j in same), default=0.0)
        lam = int(round(mag)) if mag > 0.5 else 0
        sf.append({"index": i + 1, "mult": mult, "irrep": irrep, "e": sf_e[i], "lambda": lam,
                   "lambda_clean": abs(mag - lam) < LAMBDA_TOL or lam == 0})
    omega = {int(m.group(1)): float(m.group(2)) for m in
             re.finditer(r"^\s+(\d+)\s+-?\d+\.\d+\s+\d+\.\d+\s+\d+\.\d+\s+(\d+\.\d)\s*$", text[text.index("SO State       Relative EMIN"):], re.M)}
    weights = {}
    wtxt = text[text.index("Weights of the five most important"):]
    for m in re.finditer(r"^\s+(\d+)\s+-?\d+\.\d+((?:\s+\d+\s+\d+\.\d\s+\d\.\d+)+)\s*$", wtxt, re.M):
        nums = m.group(2).split()
        weights[int(m.group(1))] = [(int(nums[k]), float(nums[k + 2])) for k in range(0, len(nums), 3)]
    so = [{"index": k + 1, "e": e, "omega": omega.get(k + 1), "weights": weights.get(k + 1, [])}
          for k, e in enumerate(so_e)]
    return {"sf": sf, "so": so}


def ground(parsed: dict) -> dict:
    """Lowest Omega level, its parent Lambda-S state (largest summed weight over the spin-free states
    of one (2S+1, Lambda)) and Delta_SO = E(lowest SO level) - E(lowest spin-free state of the parent)."""
    sf, so = parsed["sf"], parsed["so"]
    g = min(so, key=lambda s: s["e"])
    by_term: dict = {}
    for idx, w in g["weights"]:
        st = sf[idx - 1]
        key = (st["mult"], st["lambda"])
        by_term[key] = by_term.get(key, 0.0) + w
    (mult, lam), weight = max(by_term.items(), key=lambda kv: kv[1])
    e_parent = min(s["e"] for s in sf if (s["mult"], s["lambda"]) == (mult, lam))
    e_sf0 = min(s["e"] for s in sf)
    return {"omega": g["omega"], "parent": {"mult": mult, "lambda": lam, "weight": weight},
            "composition": {f"{m}:{l}": w for (m, l), w in sorted(by_term.items(), key=lambda kv: -kv[1])},
            "delta_so_hartree": g["e"] - e_parent, "parent_above_sf_min_ev": (e_parent - e_sf0) * H2EV,
            "e_so": g["e"], "e_parent_sf": e_parent}


def run(element: str, partner: str, charge: int, r_angstrom: float, workdir: Path, blocks=None,
        molcas: str | None = None, memory_mb: int = 16000, threads: int = 8) -> dict:
    """OpenMolcas manifold for one charge (cached by input digest), parsed."""
    space = active_space(element, partner, charge)
    blocks = blocks or default_blocks(space["n_active"])
    workdir = Path(workdir).resolve()
    workdir.mkdir(parents=True, exist_ok=True)
    root = Path(molcas or os.environ.get("OPENEA_MOLCAS_OMP",
                                         Path(__file__).resolve().parents[3] / "molcas_dev" / "install-omp"))

    def molcas(name: str, text: str) -> str:
        out, stamp = workdir / f"{name}.out", workdir / f"{name}.input.sha256"
        digest = sha256(text.encode()).hexdigest()
        if not (out.is_file() and stamp.is_file() and stamp.read_text().strip() == digest
                and "Happy landing" in out.read_text()):
            (workdir / f"{name}.input").write_text(text)
            scratch = workdir / f"scratch_{name}"
            scratch.mkdir(exist_ok=True)
            env = dict(os.environ, MOLCAS=str(root), MOLCAS_WORKDIR=str(scratch), MOLCAS_MEM=str(memory_mb),
                       MOLCAS_PROJECT=name, OMP_NUM_THREADS=str(threads))
            with open(out, "w") as fh:
                subprocess.run(["nice", "-n", "19", str(root / "pymolcas"), f"{name}.input"], cwd=workdir, env=env,
                               stdout=fh, stderr=subprocess.STDOUT, check=False)
            stamp.write_text(digest)
        return out.read_text()

    result = molcas("manifold", molcas_input(element, partner, charge, r_angstrom, blocks, space))
    if "Happy landing" not in result or "::    RASSI State" not in result:
        return {"status": "MOLCAS_FAILED", "space": space, "blocks": blocks}
    parsed = parse(result, blocks)
    return {"status": "COMPLETED", "space": space, "blocks": blocks, "ground": ground(parsed), **parsed}
