"""Progress towards the goal: an EA (or UNBOUND) for every diatomic of the elements Z <= 103.

Every unordered pair (homonuclear included, 103 * 104 / 2 = 5356) gets

  method class    the route the workflow takes for it (``classify``)
  class status    VALIDATED / IMPLEMENTED / MISSING, with the evidence, from
                  validation/coverage_status.json (edited by hand when a method chain is
                  validated, never derived from a single good number)
  result          the most final verdict found under the results root (EA > UNBOUND > UNRESOLVED)
  verified        an EA whose interval contains a reference value (validation/reference_ea.json,
                  every entry with its source; widened by the reference uncertainty), or an
                  UNBOUND verdict for a pair whose reference says unbound

``python -m openea_benchmark.coverage`` prints the progress bars and the per-class table and
appends a snapshot to <results>/coverage/history.jsonl."""
from __future__ import annotations

import argparse
import json
import re
import time
from pathlib import Path

Z_MAX = 103
NOBLE = {"He", "Ne", "Ar", "Kr", "Xe", "Rn"}
# metals with an open d shell in their low states (Route A treats them as transition metals);
# La, Lu, Ac, Th have no open f in their usual states and are not Route B elements
OPEN_D = {"Sc", "Ti", "V", "Cr", "Mn", "Fe", "Co", "Ni", "Y", "Zr", "Nb", "Mo", "Tc", "Ru", "Rh", "Pd",
          "La", "Lu", "Hf", "Ta", "W", "Re", "Os", "Ir", "Pt", "Ac", "Th"}
CLASSES = {
    "A_light_main": "Route A, both atoms Z <= 36, no open-d metal, no noble gas",
    "A_heavy_main": "Route A, an atom beyond Kr (X2C, SO), no open-d metal, no noble gas",
    "A_TM": "Route A, one open-d metal",
    "A_TM_TM": "Route A, two open-d metals",
    "A_noble": "Route A, a noble gas (weakly bound / UNBOUND)",
    "B_ionic": "Route B, open f shell + ionic partner (H, halogens, chalcogens, ...)",
    "B_aufbau": "Route B, open f shell + s/p or closed-d partner",
    "B_two_open_shells": "Route B, open f shell + open-d or open-f partner",
    "unsupported": "an element without a route",
}
OUTCOME_RANK = {"EA": 3, "UNBOUND": 3, "EA_NEAR_ZERO": 3, "UNRESOLVED": 1}
BAR = 40


def elements() -> list[str]:
    from pyscf.data.elements import ELEMENTS
    return list(ELEMENTS[1:Z_MAX + 1])


def classify(a: str, b: str) -> str:
    from .heavy_elements import element_route
    from .ln_oxide_route import partner_model, route_b_pair
    if element_route(a)["route"] is None or element_route(b)["route"] is None:
        return "unsupported"
    pair = route_b_pair(a, b)
    if pair is not None:
        return {"ionic": "B_ionic", "aufbau": "B_aufbau", "open_shell": "B_two_open_shells"}.get(
            partner_model(pair[1]), "B_ionic")
    if a in NOBLE or b in NOBLE:
        return "A_noble"
    n_d = (a in OPEN_D) + (b in OPEN_D)
    if n_d == 2:
        return "A_TM_TM"
    if n_d == 1:
        return "A_TM"
    from pyscf.data.elements import charge
    return "A_heavy_main" if max(charge(a), charge(b)) > 36 else "A_light_main"


def pair_key(a: str, b: str) -> tuple[str, str]:
    from pyscf.data.elements import charge
    return tuple(sorted((a, b), key=charge))


def _verdict(system_dir: Path) -> dict | None:
    """Final verdict of one system directory (Route A auto_state, Route B route_b.json)."""
    for path in (system_dir / "benchmark_auto" / "auto_state.json",):
        if path.is_file():
            try:
                fv = json.loads(path.read_text()).get("final_verdict")
            except (OSError, ValueError):
                fv = None
            if isinstance(fv, dict) and fv.get("outcome"):
                return {"outcome": fv["outcome"], "ea_ev": fv.get("ea_ev"), "lower": fv.get("ea_lower_ev"),
                        "upper": fv.get("ea_upper_ev"), "source": str(path)}
    rm = system_dir / "route_b" / "route_b_manifold.json"
    if rm.is_file():
        try:
            rec = json.loads(rm.read_text())
        except (OSError, ValueError):
            rec = {}
        if rec.get("status") == "CLEARED":
            return {"outcome": "EA", "ea_ev": rec.get("ea0_ev"), "lower": rec.get("ea0_lower_ev"),
                    "upper": rec.get("ea0_upper_ev"), "source": str(rm)}
    rb = system_dir / "route_b" / "route_b.json"
    if rb.is_file():
        try:
            rec = json.loads(rb.read_text())
        except (OSError, ValueError):
            rec = {}
        if rec.get("status") == "CLEARED":
            return {"outcome": "EA", "ea_ev": rec.get("ea0_ev"), "lower": rec.get("ea0_lower_ev"),
                    "upper": rec.get("ea0_upper_ev"), "source": str(rb)}
        if rec.get("status"):
            return {"outcome": "UNRESOLVED" if not str(rec["status"]).startswith("STOPPED") else "SCREEN_ONLY",
                    "reason": rec.get("reason"), "source": str(rb)}
    return None


def results(root: Path) -> dict:
    """{pair: best verdict} over every run directory under ``root``."""
    best: dict = {}
    for run in sorted(p for p in root.iterdir() if p.is_dir()):
        for sysdir in sorted(p for p in run.iterdir() if p.is_dir()):
            atoms = re.findall(r"[A-Z][a-z]?", sysdir.name)
            if len(atoms) != 2 or "".join(atoms) != sysdir.name:
                continue
            v = _verdict(sysdir)
            if v is None:
                continue
            v["run"] = run.name
            key = pair_key(*atoms)
            old = best.get(key)
            if old is None or OUTCOME_RANK.get(v["outcome"], 0) > OUTCOME_RANK.get(old["outcome"], 0):
                best[key] = v
    return best


def verified(v: dict | None, ref: dict | None) -> bool:
    if not v or not ref:
        return False
    if ref.get("unbound"):
        return v["outcome"] == "UNBOUND"
    if v["outcome"] not in ("EA", "EA_NEAR_ZERO") or v.get("ea_ev") is None or ref.get("ea_ev") is None:
        return False
    lo = v.get("lower") if v.get("lower") is not None else v["ea_ev"]
    hi = v.get("upper") if v.get("upper") is not None else v["ea_ev"]
    u = float(ref.get("uncertainty_ev") or 0.0)
    return lo - u <= float(ref["ea_ev"]) <= hi + u


def bar(frac: float) -> str:
    n = int(round(frac * BAR))
    return "#" * n + "." * (BAR - n)


def report(results_root: Path, status_file: Path, reference_file: Path) -> tuple[str, dict]:
    status = json.loads(status_file.read_text()) if status_file.is_file() else {}
    refs_raw = json.loads(reference_file.read_text()) if reference_file.is_file() else {}
    refs = {pair_key(*re.findall(r"[A-Z][a-z]?", k)): v for k, v in refs_raw.get("molecules", {}).items()}
    res = results(results_root) if results_root.is_dir() else {}
    els = elements()
    pairs = [(els[i], els[j]) for i in range(len(els)) for j in range(i, len(els))]
    per_class: dict = {}
    totals = {"pairs": 0, "validated": 0, "implemented": 0, "missing": 0, "computed": 0, "unresolved": 0,
              "verified": 0, "with_reference": 0}
    for a, b in pairs:
        cls = classify(a, b)
        st = status.get(cls, {}).get("status", "MISSING")
        key = pair_key(a, b)
        v, ref = res.get(key), refs.get(key)
        c = per_class.setdefault(cls, {"pairs": 0, "status": st, "computed": 0, "unresolved": 0, "verified": 0,
                                       "with_reference": 0})
        c["pairs"] += 1
        totals["pairs"] += 1
        totals[{"VALIDATED": "validated", "IMPLEMENTED": "implemented"}.get(st, "missing")] += 1
        if v and v["outcome"] in ("EA", "UNBOUND", "EA_NEAR_ZERO"):
            c["computed"] += 1
            totals["computed"] += 1
        elif v and v["outcome"] == "UNRESOLVED":
            c["unresolved"] += 1
            totals["unresolved"] += 1
        if ref:
            c["with_reference"] += 1
            totals["with_reference"] += 1
        if verified(v, ref):
            c["verified"] += 1
            totals["verified"] += 1
    n = totals["pairs"]
    lines = [f"OpenEA progress {time.strftime('%Y-%m-%d %H:%M')}: {n} diatomics (Z <= {Z_MAX}, homonuclear included)",
             ""]
    for label, k in (("method chain validated", "validated"), ("method implemented, not validated", "implemented"),
                     ("method missing", "missing"), ("computed (EA / UNBOUND)", "computed"),
                     ("run, UNRESOLVED", "unresolved"), ("verified against a reference", "verified")):
        lines.append(f"  {label:36s} [{bar(totals[k] / n)}] {100 * totals[k] / n:6.2f} %  ({totals[k]})")
    lines.append(f"  (pairs with a reference value: {totals['with_reference']}; verified among them: "
                 f"{totals['verified']})")
    lines += ["", f"  {'class':20s} {'pairs':>6s} {'status':12s} {'computed':>9s} {'unresolved':>10s} {'verified':>9s}"]
    for cls in CLASSES:
        if cls in per_class:
            c = per_class[cls]
            lines.append(f"  {cls:20s} {c['pairs']:6d} {c['status']:12s} {c['computed']:9d} {c['unresolved']:10d} "
                         f"{c['verified']:9d}")
    snapshot = {"time": time.strftime("%Y-%m-%d %H:%M"), **totals, "per_class": per_class}
    return "\n".join(lines), snapshot


def main(argv=None) -> int:
    here = Path(__file__).resolve().parents[2]
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--results", type=Path, default=here.parent / "openea_results")
    ap.add_argument("--status", type=Path, default=here / "validation" / "coverage_status.json")
    ap.add_argument("--reference", type=Path, default=here / "validation" / "reference_ea.json")
    ap.add_argument("--no-history", action="store_true")
    args = ap.parse_args(argv)
    text, snap = report(args.results, args.status, args.reference)
    print(text)
    if not args.no_history and args.results.is_dir():
        hist = args.results / "coverage" / "history.jsonl"
        hist.parent.mkdir(parents=True, exist_ok=True)
        with hist.open("a") as f:
            f.write(json.dumps(snap) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
