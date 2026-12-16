"""Route A stage of the d-metal configuration screen (building block B2a, ``tm_screen``).

For a molecule M-X with one d metal and an ionic partner, every valence configuration of each
charge is converged as its own pure-Lambda determinant at the selected state's distance. The
ones within the SCF window get axial CCSD(T). The stage then compares this list with Route A's
candidates.

States Route A never had are counted:
- "Never had" means no Stage-3 candidate of that label for that charge. FeO-: 6Sigma+ shares
  its C2v occupation with 6Delta, so the scout kept only one of the two.
- gap = E_CCSD(T)(state) - E_CCSD(T)(screen state of the selected label), both in the screen.
- Interval gap +- (``allowance_ev`` + ``spin_orbit_allowance_ev``). The allowance covers the
  vertical distance, the axial UHF vs Route A's ROHF reference and the frozen core. FeO-
  3sigma^2 4Delta: +0.07 eV vertical in the screen, +0.006 eV for Route A at each state's R_e.
- A state whose interval reaches below zero can be the ground state of its charge. The EA widens
  as for the MR term gaps: a lower neutral lowers it, a lower anion raises it. The corrections
  computed for the selected states (CV, SR, post-CCSD(T)) are carried as transfer uncertainty.

Fail closed: the verdict is blocked by any configuration within the SCF window whose SCF or
CCSD(T) did not converge and that has no converged sibling of the same label within
``sibling_window_ev``. Such a configuration could be a lower state.
"""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

from .electronic_ea_stage import HARTREE_TO_EV, _save_json


@dataclass(frozen=True)
class TMScreenStagePolicy:
    allowance_ev: float = 0.15
    spin_orbit_allowance_ev: float = 0.10        # first-order SO of a 3d state not computed (4d / 5d: 0.25)
    heavy_spin_orbit_allowance_ev: float = 0.25
    sibling_window_ev: float = 0.3
    approximate_reference_allowance_ev: float = 0.10     # CCSD(T) on an unconverged (energy-stable) SCF
    # a state of one spin less at CCSD(T)(high-spin parent) + SF-EOM-CCSD gap: extra allowance for the
    # missing triples of the gap. Largest |SF-EOMCC(2,3) - SF-EOMCCSD| of the d^n s ions (def2-SVP,
    # theory only; OPENEA_V1_TM_SCREEN.md): 3d 0.117 eV (Co+), 4d 0.201 eV (Mo+); rounded up to 0.05
    spin_flip_allowance_ev: float = 0.15
    heavy_spin_flip_allowance_ev: float = 0.25


def job_label(job_id: str) -> str:
    """'FeO__q-1__2S5__q-1__6Delta__8dcc71375d55' -> '6Delta' (the field after the second charge tag)."""
    parts = job_id.split("__")
    return parts[4] if len(parts) > 4 else ""


def route_a_labels(electronic_ea: Mapping[str, Any], role: str) -> set[str]:
    return {job_label(c["job_id"]) for c in (electronic_ea.get("candidates") or {}).get(role, ())}


def evaluate_screen(screen: Mapping[str, Any], selected_label: str, route_labels: set[str],
                    policy: TMScreenStagePolicy, scf_window_ev: float, row: int) -> dict:
    """Gaps of the screen states that Route A did not have, relative to the screen's state of the
    selected label, and the configurations that block (unconverged without a converged sibling)."""
    cfgs = [c for c in screen.get("configurations", ()) if "duplicate_of" not in c]
    cc = [c for c in cfgs if c.get("ccsd_t_hartree") is not None]
    sel = [c for c in cc if c["label"] == selected_label]
    out: dict[str, Any] = {"selected_label": selected_label, "route_a_labels": sorted(route_labels)}
    if not sel:
        return {**out, "status": "SELECTED_LABEL_NOT_IN_SCREEN", "gaps": [], "blocking": [
            f"selected state {selected_label} not among the screen's CCSD(T) states"]}
    e_sel = min(c["ccsd_t_hartree"] for c in sel)
    so = policy.spin_orbit_allowance_ev if row == 3 else policy.heavy_spin_orbit_allowance_ev
    sf_allowance = policy.spin_flip_allowance_ev if row == 3 else policy.heavy_spin_flip_allowance_ev
    half = policy.allowance_ev + so
    gaps = []
    for c in cc:
        if c["label"] in route_labels:
            continue
        gap = (c["ccsd_t_hartree"] - e_sel) * HARTREE_TO_EV
        h = half + (policy.approximate_reference_allowance_ev if c.get("approximate_reference") else 0.0)
        gaps.append({"label": c["label"], "s": c["s"], "d": c["d"], "gap_ev": gap, "gap_lower_ev": gap - h,
                     "gap_upper_ev": gap + h, "can_be_ground_state": gap - h < 0.0,
                     "approximate_reference": bool(c.get("approximate_reference"))})
    # states of one spin less (spin-flip EOM-CCSD from each high-spin parent near the ground state):
    # CCSD(T)(parent) + SF gap; mixed-spin and unconverged roots count as possible lower-spin states
    from .tm_screen import LAMBDA_NAMES
    sf_blocking = []
    for c in cc:
        sf = c.get("spin_flip")
        if sf is None:
            continue
        parent_gap = (c["ccsd_t_hartree"] - e_sel) * HARTREE_TO_EV
        h0 = half + sf_allowance + (policy.approximate_reference_allowance_ev
                                    if c.get("approximate_reference") else 0.0)
        lam = abs(int(c["m_l"]))
        stem = f"{int(c['two_s']) - 1}{LAMBDA_NAMES[lam]}"      # multiplicity 2(S - 1) + 1 = 2S - 1
        # a lower-spin coupling is not a single determinant: Route A's state of the same label (a
        # determinant of another configuration) does not stand for it, so the label is only noted
        covered = any(lbl.startswith(stem) for lbl in route_labels)
        if sf.get("status") != "COMPLETED":
            if parent_gap - h0 < 0.0:
                sf_blocking.append(f"{c['label']} s={c['s']} d={c['d']}: spin flip {sf.get('status')}")
            continue
        ladder = {int(k): v for k, v in (c.get("casci_ladder_ev") or {}).items()}
        if ladder and min(ladder, key=ladder.get) < int(c["two_s"]) - 2 and parent_gap - h0 < 0.0:
            sf_blocking.append(f"{c['label']} s={c['s']} d={c['d']}: lowest spin coupling needs a double flip "
                               f"(CASCI ladder {ladder})")
        for kind in ("lower_spin", "mixed", "unconverged"):
            for r in sf.get(kind, ()):
                gap = parent_gap + float(r["gap_ev"])
                h = h0 + (policy.approximate_reference_allowance_ev if kind == "unconverged" else 0.0)
                gaps.append({"label": stem + ("?" if lam == 0 else ""), "s": c["s"], "d": c["d"], "gap_ev": gap,
                             "gap_lower_ev": gap - h, "gap_upper_ev": gap + h, "can_be_ground_state": gap - h < 0.0,
                             "spin_flip_from": c["label"], "spin_flip_gap_ev": float(r["gap_ev"]),
                             "spin_flip_kind": kind, "route_a_has_label": covered})
    blocking = []
    conv = [c for c in cfgs if c.get("scf_converged")]
    e0 = min((c["scf_hartree"] for c in conv), default=None)
    for c in cfgs:
        if c.get("ccsd_t_hartree") is not None:
            continue          # a CCSD(T) energy (also on an approximate reference): evaluated above
        failed_scf = not c.get("scf_converged")
        failed_cc = c.get("scf_converged") and c.get("scf_gap_ev", 1e9) <= scf_window_ev
        if not (failed_scf or failed_cc):
            continue
        e = c.get("scf_hartree")
        if failed_scf and e is not None and e0 is not None and (e - e0) * HARTREE_TO_EV > scf_window_ev:
            continue        # its last SCF energy lies far above the window
        siblings = [x for x in cc if x["label"] == c["label"] and e is not None
                    and abs(x["scf_hartree"] - e) * HARTREE_TO_EV <= policy.sibling_window_ev]
        if siblings or c["label"] in route_labels:
            continue        # the state is represented (converged sibling or a Route A candidate)
        blocking.append(f"{c['label']} s={c['s']} d={c['d']}: {'SCF' if failed_scf else 'CCSD(T)'} not converged")
    blocking += sf_blocking
    return {**out, "status": "BLOCKED" if blocking else "CLEARED", "e_selected_hartree": e_sel, "gaps": gaps,
            "blocking": blocking, "half_width_ev": half}


def run_tm_screen_stage(*, electronic_ea: Mapping[str, Any], requests: Sequence[Any], output_dir: Path,
                        policy: TMScreenStagePolicy = TMScreenStagePolicy(), screen_policy: Any = None) -> dict:
    from .point_pool import core_slot
    from .tm_screen import TMScreenPolicy, d_row, ionic_model, screen
    screen_policy = screen_policy or TMScreenPolicy()
    output_dir = Path(output_dir)
    record: dict[str, Any] = {"stage": "TM_CONFIGURATION_SCREEN", "policy": asdict(policy),
                              "screen_policy": asdict(screen_policy)}

    def done(**kw):
        record.update(kw)
        _save_json(output_dir / "tm_screen.json", record)
        return record

    if electronic_ea.get("status") != "ELECTRONIC_EA_EVALUATED":
        return done(status="NOT_ATTEMPTED", reason="electronic EA not evaluated")
    template = {}
    for req in requests:
        template.setdefault(req.job_id, req)
    roles = {}
    for role in ("neutral", "anion"):
        job_id = electronic_ea[f"selected_{role}_job"]
        cand = next(c for c in electronic_ea["candidates"][role] if c["job_id"] == job_id)
        req = template.get(job_id)
        if req is None:
            return done(status="NOT_ATTEMPTED", reason=f"{role}: no request template for {job_id}")
        model = ionic_model(req.atoms, req.charge)
        if not model.get("applicable"):
            return done(status="NOT_APPLICABLE", reason=model.get("reason"))
        path = output_dir / f"{role}.json"
        r = float(cand["r_central_angstrom"])
        scr = None
        if path.exists():
            old = json.loads(path.read_text())
            if (old.get("status") == "COMPLETED" and old.get("policy") == asdict(screen_policy)
                    and abs(old.get("r_angstrom", -1.0) - r) < 1e-9 and old.get("basis") == str(req.basis)):
                scr = old
        if scr is None:
            print(f"[TM-SCREEN] {req.system} {role} R={r:.4f} {req.basis}", flush=True)
            with core_slot():
                scr = screen(atoms=req.atoms, r_angstrom=r, charge=req.charge, basis=req.basis, policy=screen_policy)
            _save_json(path, scr)
        if scr.get("status") != "COMPLETED":
            return done(status="SCREEN_FAILED", reason=f"{role}: {scr.get('status')}")
        row = d_row(req.atoms[model["metal"]])
        roles[role] = evaluate_screen(scr, job_label(job_id), route_a_labels(electronic_ea, role), policy,
                                      screen_policy.scf_window_ev, row)
    blocking = [f"{role}: {b}" for role, ev in roles.items() for b in ev.get("blocking", ())]
    return done(status="BLOCKED" if blocking else "CLEARED", roles=roles, blocking=blocking)


def screen_offsets(stage: Mapping[str, Any] | None) -> dict:
    """Per role: interval of E0(ground state) - E0(selected state) over the screen states Route A
    did not have (zero when none can be lower)."""
    out = {role: {"lower_ev": 0.0, "upper_ev": 0.0, "central_ev": 0.0, "possible": [], "ground_state": None}
           for role in ("neutral", "anion")}
    for role, ev in ((stage or {}).get("roles") or {}).items():
        o = out[role]
        for g in ev.get("gaps", ()):
            if not g["can_be_ground_state"]:
                continue
            o["lower_ev"] = min(o["lower_ev"], g["gap_lower_ev"])
            o["upper_ev"] = min(o["upper_ev"], g["gap_upper_ev"])
            if g["gap_ev"] < o["central_ev"]:
                o["central_ev"], o["ground_state"] = g["gap_ev"], g["label"]
            o["possible"].append(g["label"])
    return out


def apply_screen_states(adiabatic: Mapping[str, Any] | None, stage: Mapping[str, Any] | None) -> dict | None:
    """EA0 with each charge's ground state chosen among the selected state and the screen states
    Route A did not have; a blocked screen blocks the verdict."""
    if adiabatic is None or adiabatic.get("ea0_ev") is None or stage is None:
        return None if adiabatic is None else dict(adiabatic)
    from .mr_term_gap import SIGN_DECIDED_STATUSES
    from .vibrational_stage import binding_status
    out = dict(adiabatic)
    if stage.get("status") == "SCREEN_FAILED":
        # fail closed: an applicable screen that did not complete decides nothing
        out.update(status="NEED_MORE_EVIDENCE_TM_SCREEN", tm_screen_status="SCREEN_FAILED",
                   reason=f"configuration screen failed: {stage.get('reason')}")
        return out
    if stage.get("status") not in ("CLEARED", "BLOCKED"):
        out["tm_screen_status"] = stage.get("status")
        return out
    off = screen_offsets(stage)
    out["tm_screen_offsets"] = off
    if stage.get("status") == "BLOCKED":
        out.update(status="NEED_MORE_EVIDENCE_TM_SCREEN", tm_screen_blocking=list(stage.get("blocking", ())),
                   reason="configuration screen: " + "; ".join(stage.get("blocking", ())))
        return out
    n, a = off["neutral"], off["anion"]
    if not n["possible"] and not a["possible"]:
        return out
    transfer = sum(abs(float(adiabatic.get(k) or 0.0)) for k in ("delta_cv_ev", "delta_sr_ev", "delta_post_ccsd_t_ev"))
    ea0 = float(adiabatic["ea0_ev"]) + n["central_ev"] - a["central_ev"]
    lower = float(adiabatic["ea0_lower_ev"]) + n["lower_ev"] - a["upper_ev"] - transfer
    upper = float(adiabatic["ea0_upper_ev"]) + n["upper_ev"] - a["lower_ev"] + transfer
    out.update(ea0_ev=ea0, ea0_lower_ev=lower, ea0_upper_ev=upper, tm_screen_transfer_uncertainty_ev=transfer,
               ea0_route_a_states_ev=adiabatic["ea0_ev"])
    if out.get("status") in SIGN_DECIDED_STATUSES:
        binding, status = binding_status(lower, upper, out.get("anion_vibrational_binding"))
        out.update(status=status, binding=binding)
    return out
