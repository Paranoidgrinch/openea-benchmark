"""Route B, manifold mode (2026-12-10): the literature recipe for f-element diatomics end to end.

The determinant mode (ln_oxide_route.run_route_b) screens every axial determinant with UHF and
CCSD(T) and needs each low one to converge; multireference determinants (non-Hund f arrangements,
f <-> d swaps) then block the screen (TbF, UC, PuO, UO 2026-12-09) and the SO increment needs a GHF
of the lowest Omega determinant.  Published f-element EAs (de Melo, Peterson, Bowen, Dixon: UH-,
UN-) instead take the ground Omega level, its spin-free parent Lambda-S state and the SO increment from
an SO-CASPT2 manifold and compute CCSD(T)/CBS only for the parent.  Phases (both charges side by
side, the next phase only when both passed, as the determinant mode):

  1  screen distance (as the determinant mode)
  2  SO-CASPT2 manifold at that distance (so_manifold): ground Omega, parent (2S+1, Lambda), Delta_SO
  3  parent determinant: the ionic-model candidates with 2S = mult - 1 and |M_L| = Lambda, the one
     with the lowest CCSD(T)/aDZ (free f, else frozen f); none converging -> UNRESOLVED
  4  aTZ walk of the parent (R_e, ZPE), then aTZ / aQZ / aDZ CCSDT / core-valence at R_e and the
     manifold again at R_e for Delta_SO (no GHF)
  5  EA_0 as the determinant mode (assemble), Delta_SO from the manifold, and the interval widened by
     every Omega level within MANIFOLD_WINDOW_EV of a ground level (CASPT2 orders near levels only to
     ~0.1 eV: UH 2026-12-09 0.02-0.06 eV against the published SO-CASPT2): a closer neutral level
     lowers, a closer anion level raises the bound by its gap.

Ionic partners only (so_manifold.active_space)."""
from __future__ import annotations

import json
from dataclasses import asdict
from pathlib import Path
from typing import Any, Callable

from . import ln_oxide_route as rb

H2EV = 27.211386245988
MANIFOLD_WINDOW_EV = 0.10
DEGENERATE_EV = 1.0e-4        # the two components of an Omega level / Kramers pair


def parent_candidates(element: str, partner: str, charge: int, parent: dict) -> list:
    """Ionic-model determinants of the parent Lambda-S state's spin and |M_L| = Lambda."""
    return [c for c in rb.screen_candidates(element, charge, partner)
            if c.spin == parent["mult"] - 1 and abs(c.m_l) == parent["lambda"]]


def pick_parent(element: str, partner: str, charge: int, parent: dict, r: float, cache: Path, fn) -> dict:
    """The parent determinant with the lowest CCSD(T)/aDZ at ``r`` (free f, frozen f for those whose
    free CC fails)."""
    cands = parent_candidates(element, partner, charge, parent)
    if not cands:
        return {"status": "NO_DETERMINANT", "parent": parent}
    rows = []
    for freeze in (False, True):
        todo = [c for c in cands if c.label() not in {r_["label"] for r_ in rows if r_["status"] == "COMPLETED"}]
        if not todo:
            break
        specs = [rb.PointSpec(element, asdict(c), r, "D", freeze_f=freeze, partner=partner) for c in todo]
        for c, rec in zip(todo, rb._run_points(specs, cache, fn)):
            rows.append({"label": c.label(), "config": asdict(c), "freeze_f": freeze, "status": rec["status"],
                         "e_ccsd_t": rb.total(rec) if rec["status"] == "COMPLETED" else None})
    ok = [row for row in rows if row["status"] == "COMPLETED"]
    if not ok:
        return {"status": "PARENT_CC_NOT_CONVERGED", "parent": parent, "rows": rows}
    best = min(ok, key=lambda row: row["e_ccsd_t"])
    return {"status": "PICKED", "parent": parent, "row": best, "rows": rows}


def parent_energies(element: str, row: dict, r_e: float, cache: Path, fn, partner: str) -> dict:
    """aTZ, aDZ CCSDT, aQZ and core-valence (where they fit) at R_e: state_energies without GHF SO."""
    r = round(r_e, 4)
    spec = lambda basis, **kw: rb.PointSpec(element, row["config"], r, basis, freeze_f=row["freeze_f"],
                                            partner=partner, **kw)
    tz, dz, qz, cv = spec("T"), spec("D", methods=("ccsd(t)", "ccsdt")), spec("Q"), spec("T", cv=True)
    with_qz, with_cv = qz.reserve_mb() <= rb.POINT_LIMIT_MB, cv.reserve_mb() <= rb.POINT_LIMIT_MB
    specs = [tz, dz] + ([qz] if with_qz else []) + ([cv] if with_cv else [])
    recs = dict(zip([s.key() for s in specs], rb._run_points(specs, cache, fn)))
    failed = [k for k, rec in recs.items() if rec["status"] != "COMPLETED"]
    if failed:
        return {"status": "POINTS_FAILED", "failed": failed}
    t, d = recs[tz.key()], recs[dz.key()]
    out = {"status": "COMPLETED", "r_e": r, "e_tz": rb.total(t), "e_dz": rb.total(d),
           "delta_t": d["correlation"]["ccsdt"] - d["correlation"]["ccsd(t)"],
           "qz_computed": with_qz, "cv_computed": with_cv}
    if with_qz:
        q = recs[qz.key()]
        out["e_qz"] = rb.total(q)
        out["e_cbs"] = float(q["e_scf"]) + (64 * q["correlation"]["ccsd(t)"] - 27 * t["correlation"]["ccsd(t)"]) / 37
    else:
        out["e_cbs"] = out["e_tz"]
    if with_cv:
        c = recs[cv.key()]
        out["delta_cv"] = c["correlation"]["cv_ccsd(t)"] - c["correlation"]["val_ccsd(t)"]
    return out


def near_levels_ev(manifold: dict) -> list[float]:
    """Gaps (eV) of the SO levels within MANIFOLD_WINDOW_EV above the ground level (its degenerate
    partner excluded)."""
    es = sorted(s["e"] for s in manifold["so"])
    gaps = [(e - es[0]) * H2EV for e in es[1:]]
    return [g for g in gaps if DEGENERATE_EV < g <= MANIFOLD_WINDOW_EV]


def run_route_b_manifold(*, element: str, output_dir: Path, partner: str = "O",
                         point_fn: Callable = rb.compute_point, manifold_fn: Callable | None = None) -> dict:
    """The manifold-mode route for one ionic pair; writes route_b_manifold.json."""
    from concurrent.futures import ThreadPoolExecutor

    from pyscf.data.elements import COMMON_ISOTOPE_MASSES, charge as z_of
    if manifold_fn is None:
        from .so_manifold import run as manifold_fn
    output_dir = Path(output_dir)
    cache = output_dir / "points"
    masses = (COMMON_ISOTOPE_MASSES[z_of(element)], COMMON_ISOTOPE_MASSES[z_of(partner)])
    record: dict[str, Any] = {"stage": "ROUTE_B_MANIFOLD", "element": element, "partner": partner,
                              "policy": {"manifold_window_ev": MANIFOLD_WINDOW_EV},
                              "validation_metadata_used_in_computation": False}

    def done(**fields):
        record.update(fields)
        output_dir.mkdir(parents=True, exist_ok=True)
        (output_dir / "route_b_manifold.json").write_text(json.dumps(record, indent=1, default=float))
        return record

    if rb.partner_model(partner) not in (None, "ionic"):
        return done(status="UNRESOLVED", reason=f"manifold mode: ionic partners only ({partner} is "
                                                f"{rb.partner_model(partner)})")
    print(f"[MANIFOLD] {element}{partner}: screen distance", flush=True)
    scan = rb.bound_screen_distance(element, partner, cache, point_fn)
    record["screen_distance"] = scan
    r0 = scan["r_screen"]
    chains: dict[str, dict] = {role: {} for role, _ in rb.CHARGES}
    record["charges"] = chains

    def manifold_step(role, q, out):
        print(f"[MANIFOLD] {element}{partner} {role}: SO-CASPT2 manifold at {r0:.3f} A", flush=True)
        man = manifold_fn(element, partner, q, r0, output_dir / "manifold" / f"q{q}_r{r0:.4f}")
        out["manifold"] = {k: man.get(k) for k in ("status", "ground", "space", "blocks")}
        if man.get("status") != "COMPLETED":
            out.update(status="UNRESOLVED", reason=f"manifold: {man.get('status')}")

    def parent_step(role, q, out):
        parent = out["manifold"]["ground"]["parent"]
        print(f"[MANIFOLD] {element}{partner} {role}: parent 2S+1={parent['mult']} Lambda={parent['lambda']} "
              f"({parent['weight']:.2f} of the ground level)", flush=True)
        out["parent"] = pick_parent(element, partner, q, parent, r0, cache, point_fn)
        if out["parent"]["status"] != "PICKED":
            out.update(status="UNRESOLVED", reason=f"parent: {out['parent']['status']}")

    def walk_step(role, q, out):
        row = out["parent"]["row"]
        print(f"[MANIFOLD] {element}{partner} {role}: {row['label']} aTZ minimum", flush=True)
        try:
            out["minimum"] = rb.walk_minimum(element, row, cache, point_fn, masses, partner, r0,
                                             rb.WALK_STEP_WEAK_ANGSTROM if scan.get("weak") else rb.WALK_STEP_ANGSTROM)
        except RuntimeError as exc:
            out.update(status="UNRESOLVED", reason=f"walk: {exc}")

    def energy_step(role, q, out):
        row, r_e = out["parent"]["row"], out["minimum"]["r_e"]
        print(f"[MANIFOLD] {element}{partner} {role}: R_e {r_e:.4f} A: aQZ, Delta_T, Delta_CV, SO-CASPT2", flush=True)
        st = parent_energies(element, row, r_e, cache, point_fn, partner)
        man = manifold_fn(element, partner, q, round(r_e, 4), output_dir / "manifold" / f"q{q}_r{r_e:.4f}")
        if st["status"] != "COMPLETED" or man.get("status") != "COMPLETED":
            out.update(status="UNRESOLVED", reason=f"R_e: points {st['status']}, manifold {man.get('status')}")
            return
        same = (man["ground"]["parent"]["mult"], man["ground"]["parent"]["lambda"]) == \
               (out["manifold"]["ground"]["parent"]["mult"], out["manifold"]["ground"]["parent"]["lambda"])
        st["delta_so"] = man["ground"]["delta_so_hartree"]
        out.update(state=st, manifold_r_e={"ground": man["ground"], "near_levels_ev": near_levels_ev(man),
                                           "same_parent": same}, status="COMPLETED")
        if not same:
            out.update(status="UNRESOLVED", reason="manifold: the parent at R_e differs from the screen distance")

    def phase(name, step) -> list[str]:
        with ThreadPoolExecutor(max_workers=2) as pool:
            futures = {role: pool.submit(step, role, q, chains[role]) for role, q in rb.CHARGES}
            for role, f in futures.items():
                try:
                    f.result()
                except Exception as exc:  # noqa: BLE001 - recorded, fail closed
                    chains[role].update(status="UNRESOLVED", reason=f"error: {type(exc).__name__}: {exc}"[:400])
        failed = [role for role, c in chains.items() if c.get("status") == "UNRESOLVED"]
        for role, c in chains.items():
            if failed and role not in failed:
                c.update(status="NOT_CONTINUED", reason=f"stopped after the {name}: {' and '.join(failed)} unresolved")
        return failed

    for name, step in (("manifold", manifold_step), ("parent", parent_step), ("aTZ walk", walk_step),
                       ("R_e energies", energy_step)):
        failed = phase(name, step)
        if failed:
            return done(status="UNRESOLVED", reason="; ".join(f"{role} {chains[role]['reason']}" for role in failed))
    n, a = chains["neutral"], chains["anion"]
    result = rb.assemble(n["state"], a["state"], {"minimum": n["minimum"], "competitors": []},
                         {"minimum": a["minimum"], "competitors": []})
    widen = {"neutral": max(n["manifold_r_e"]["near_levels_ev"], default=0.0),
             "anion": max(a["manifold_r_e"]["near_levels_ev"], default=0.0)}
    result["ea0_lower_ev"] -= widen["neutral"]
    result["ea0_upper_ev"] += widen["anion"]
    result["manifold_widening_ev"] = widen
    return done(status="CLEARED", **result)


def final_verdict(route: dict) -> dict:
    if route.get("status") != "CLEARED":
        return {"outcome": "UNRESOLVED", "blocking": [f"route B manifold: {route.get('reason')}"], "warnings": []}
    return {"outcome": "EA", "ea_ev": route["ea0_ev"], "ea_lower_ev": route["ea0_lower_ev"],
            "ea_upper_ev": route["ea0_upper_ev"], "blocking": [],
            "warnings": ["route B manifold mode (SO-CASPT2 parent + CCSD(T)/CBS)"],
            "scope": "adiabatic EA_0, lowest spin-orbit levels, main isotopologue"}
