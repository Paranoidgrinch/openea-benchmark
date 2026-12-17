"""OpenEA entry point: two element symbols in, electron affinity (or UNBOUND) out.

    python -m openea_benchmark.workflow --atoms O H --output runs/OH

The whole route (symmetry scout, fragment asymptotes, Stage-3 CCSD(T) curves,
electronic EA, CBS, core-valence, scalar relativity, spin-orbit, post-CCSD(T),
multireference competitors, zero-point vibration) is chosen by the workflow
itself; no reference data enter the calculation.
"""
from __future__ import annotations

import argparse
from dataclasses import fields, is_dataclass
from enum import Enum
import json
import os
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from .adaptive.stage3_execution import DEFAULT_POINT_MEMORY_CAP_MB, POINT_MEMORY_CAP_ENV
from .branch_continuity import BranchThresholds
from .state_identity import IdentityThresholds

# Gate reservation of a task without its own estimate (scout DFT, fragments, MR, SOC).
DEFAULT_TASK_RESERVE_MB = 8000


# State-identity and branch-continuity thresholds of the Stage-3 / ZPE curve checks.
WEEKEND_IDENTITY_THRESHOLDS = IdentityThresholds(
    same_energy_mev=0.5,
    same_delta_s2=1.0e-5,
    same_total_spectrum_max=1.0e-5,
    same_spin_spectrum_max=1.0e-5,
    same_total_density_rel_fro=1.0e-5,
    same_spin_density_rel_fro=1.0e-5,

    distinct_energy_mev=10.0,
    distinct_delta_s2=0.10,
    distinct_total_spectrum_max=0.10,
    distinct_spin_spectrum_max=0.10,
    distinct_total_density_rel_fro=0.10,
    distinct_spin_density_rel_fro=0.10,
)


WEEKEND_BRANCH_THRESHOLDS = BranchThresholds(
    continuous_occ_min=0.95,
    discontinuous_occ_min=0.50,
    continuous_delta_s2=0.02,
    discontinuous_delta_s2=0.20,
    max_step_angstrom=0.10,
)


def _enum_value(value: Any) -> Any:
    if isinstance(value, Enum):
        return value.value

    return value


def _jsonable(
    value: Any,
    *,
    field_name: str | None = None,
) -> Any:
    """
    Conservative serialization for provenance.

    Large AO objects and PySCF Mole objects are deliberately not serialized.
    """
    value = _enum_value(
        value
    )

    if value is None:
        return None

    if isinstance(
        value,
        (
            str,
            int,
            float,
            bool,
        ),
    ):
        return value

    if isinstance(
        value,
        Path,
    ):
        return str(
            value
        )

    if isinstance(
        value,
        np.ndarray,
    ):
        result = {
            "type": "ndarray",
            "shape": list(
                value.shape
            ),
            "dtype": str(
                value.dtype
            ),
        }

        if value.size:
            if np.issubdtype(
                value.dtype,
                np.number,
            ):
                result[
                    "min"
                ] = float(
                    np.min(
                        value
                    )
                )

                result[
                    "max"
                ] = float(
                    np.max(
                        value
                    )
                )

        return result

    if isinstance(
        value,
        dict,
    ):
        return {
            str(key): _jsonable(
                item
            )
            for key, item
            in value.items()
        }

    if isinstance(
        value,
        (
            tuple,
            list,
            set,
        ),
    ):
        return [
            _jsonable(
                item
            )
            for item in value
        ]

    if is_dataclass(
        value
    ):
        output = {}

        for item in fields(
            value
        ):
            name = item.name

            if name == "mol":
                output[name] = (
                    "<PySCF Mole omitted>"
                )

                continue

            output[name] = _jsonable(
                getattr(
                    value,
                    name,
                ),
                field_name=name,
            )

        return output

    #
    # Avoid huge / unstable repr() output for PySCF-like objects.
    #
    module = getattr(
        type(value),
        "__module__",
        "",
    )

    if module.startswith(
        "pyscf"
    ):
        return (
            f"<{type(value).__name__} omitted>"
        )

    return repr(
        value
    )


def _write_json(
    path: Path,
    value: Any,
) -> None:
    path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    # Atomic (temp file + rename): a full disk left truncated summary.json files (2026-10-23).
    temp = path.with_name(path.name + ".tmp")
    with temp.open("w", encoding="utf-8") as out:
        out.write(json.dumps(_jsonable(value), indent=2, sort_keys=True) + "\n")
        out.flush()
        os.fsync(out.fileno())
    temp.replace(path)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "OpenEA: electron affinity of a diatomic from its two atoms"
        )
    )

    parser.add_argument(
        "--atoms", nargs=2, metavar=("A", "B"), required=True, help="Two element symbols",
    )

    parser.add_argument(
        "--mode", choices=("symmetry-auto",), default="symmetry-auto",
        help="only route (kept for existing launch scripts)",
    )

    parser.add_argument(
        "--output",
        type=Path,
        default=None,
    )

    parser.add_argument(
        "--threads",
        type=int,
        default=8,
    )

    parser.add_argument(
        "--grid-level",
        type=int,
        default=5,
    )

    parser.add_argument(
        "--max-stage3-points", type=int, default=100,
        help="Bounded per-invocation Stage-3 CCSD(T) point budget",
    )
    parser.add_argument(
        "--stage3-memory-mb", type=int, default=12000,
    )
    parser.add_argument(
        "--no-provisional-stage3", action="store_true",
        help="Execute Stage-3 only when adaptive release gates are cleared",
    )
    parser.add_argument(
        "--auto-dry-run", action="store_true",
        help="Plan/select automatically without executing Stage-3 points",
    )
    parser.add_argument(
        "--stability-following-steps", type=int, default=4,
        help="Max D02 internal-instability following steps per Stage-3 HF (0 = fail on instability)",
    )
    parser.add_argument(
        "--rhf-external-instability", choices=("FAIL", "RECORD_AND_CONTINUE"),
        default="RECORD_AND_CONTINUE",
        help="RHF->UHF instability: fail the point, or keep RHF and record UHF lowering/<S^2> for D03",
    )
    parser.add_argument(
        "--no-electronic-ea", action="store_true",
        help="Stop after Stage-3 acquisition (skip refinement, equilibrium, fragments and electronic EA)",
    )
    parser.add_argument(
        "--no-cbs", action="store_true",
        help="Skip the frozen-core aug-cc-pV{Q,5}Z (+d-aug) CBS layer after the electronic EA",
    )
    parser.add_argument(
        "--no-zpe", action="store_true",
        help="Skip the zero-point (v=0) nuclear-motion layer and the adiabatic-EA assembly",
    )
    parser.add_argument(
        "--no-mr-competitors", action="store_true",
        help="Skip the multireference check of MR-only Wigner-Witmer states (SA-CASSCF/NEVPT2)",
    )
    parser.add_argument(
        "--no-post-cc", action="store_true",
        help="Skip the post-CCSD(T) layer (CCSDT and CCSDTQ increments, CCpy)",
    )
    parser.add_argument(
        "--no-sr", action="store_true",
        help="Skip the scalar-relativity (all-electron SFX2C1E minus NR CCSD(T)) layer",
    )
    parser.add_argument(
        "--no-soc", action="store_true",
        help="Skip the first-order spin-orbit layer (OpenMolcas CASSCF/AMFI)",
    )
    parser.add_argument(
        "--no-reference-orbitals", action="store_true",
        help="Skip the second CCSD(T) on PW91 orbitals for molecules with a d metal (building block B3; "
             "|EA(PW91) - EA(HF)| widens the EA interval)",
    )
    parser.add_argument(
        "--no-tm-screen", action="store_true",
        help="Skip the d-metal configuration screen (every ionic-model configuration as a pure-Lambda "
             "determinant + CCSD(T); states Route A did not have widen the EA)",
    )
    parser.add_argument(
        "--no-two-component-soc", action="store_true",
        help="Beyond Kr: SO-XMS-CASPT2 multistate layer instead of the 2c X2CAMF-GCCSD(T) increment",
    )
    parser.add_argument(
        "--no-cv", action="store_true",
        help="Skip the core-valence (all-electron minus frozen-core CCSD(T)) layer",
    )
    parser.add_argument(
        "--cbs-memory-mb", type=int, default=48000,
        help="PySCF memory for the CBS-layer CCSD(T) points",
    )
    parser.add_argument(
        "--point-workers", type=int, default=1,
        help="concurrent independent calculations (scout blocks, Stage-3/CBS points), each with --threads",
    )
    parser.add_argument(
        "--core-slots", type=int, default=0,
        help="machine-wide limit of concurrent calculations shared by all runs using --core-slots-dir",
    )
    parser.add_argument(
        "--core-slots-dir", type=Path, default=None,
        help="lock directory of the shared core-slot budget",
    )
    parser.add_argument(
        "--mem-limit-frac", type=float, default=0.0,
        help="start a calculation only while machine memory in use plus reservations stays below "
             "this fraction of RAM (needs --core-slots-dir; 0 disables)",
    )
    parser.add_argument(
        "--mem-reserve-mb", type=int, default=None,
        help="memory reserved by the memory gate per calculation without its own estimate "
             "(CC points reserve their estimated budget instead)",
    )
    parser.add_argument(
        "--point-memory-cap-mb", type=int, default=None,
        help="upper limit of PySCF memory per CC point; larger integrals go out of core to scratch "
             f"(default {DEFAULT_POINT_MEMORY_CAP_MB})",
    )
    parser.add_argument(
        "--quadruples-basis", choices=("cc-pvdz", "aug-cc-pvdz"), default=None,
        help="basis of the post-CC quadruples correction Delta_Q: cc-pvdz (small, bound + 0.0075 eV) or "
             "aug-cc-pvdz (where it fits, else cc-pvdz); required when the post-CC layer runs",
    )
    parser.add_argument(
        "--route-b-stop-after", choices=("screen", "so"), default=None,
        help="Route B (open-f pairs) stops after the configuration screen or after the SO ranking of its "
             "candidates, before the aTZ walk (coverage sweeps); --no-electronic-ea implies 'screen'",
    )
    parser.add_argument(
        "--route-b-screen-keep", type=int, default=None,
        help="Route B: configurations per f count and per rest sector that go from the SCF pre-screen to "
             "CCSD(T) (default 4 / 2; coverage sweeps: 1)",
    )
    parser.add_argument(
        "--route-b-mode", choices=("determinants", "manifold"), default="determinants",
        help="Route B for ionic partners: 'determinants' (UHF / CCSD(T) screen of every axial determinant, GHF "
             "spin-orbit) or 'manifold' (SO-CASPT2 manifold for the ground Omega level, its parent and Delta_SO, "
             "CCSD(T)/CBS for the parent: ln_manifold_route)",
    )
    parser.add_argument(
        "--no-run-watch", action="store_true",
        help="do not start the diagnostic companion process (run_watch: resource / stage timeline, "
             "alerts, summary in <system>/watch/); OPENEA_RUN_WATCH=0 does the same",
    )
    parser.add_argument(
        "--route-b-max-configurations", type=int, default=None,
        help="Route B: screen budget, configurations per charge (default 500); a larger screen is not "
             "started (UNRESOLVED, SCREEN_TOO_LARGE); 0 = no limit",
    )
    parser.add_argument(
        "--no-open-pec-extension", action="store_true",
        help="Skip the D09 EXTEND_OPEN_PEC continuation scans and DFT fragment asymptotes",
    )
    parser.add_argument(
        "--acquisition-dir", default="benchmark_auto",
        help="Per-system subdirectory  records (use a new one when settings change)",
    )

    return parser


def _run_symmetry_auto(args) -> int:
    """Two element symbols -> symmetry scout -> asymptotes -> Stage-3 -> electronic EA."""
    from pyscf import lib as pyscf_lib

    from .benchmark_auto import AcquisitionSettings, run_benchmark_acquisition
    from .open_pec_extension import run_open_pec_extension
    from .symmetry_scout import manifest_for_two_atoms, run_symmetry_scout, to_legacy_summary

    if args.output is None:
        raise SystemExit("--output DIR is required")
    atom_a, atom_b = args.atoms
    from .heavy_elements import element_route
    unsupported = {el: element_route(el)["reason"] for el in (atom_a, atom_b) if element_route(el)["route"] is None}
    if unsupported:  # fail closed before any computation
        verdict = {"system": f"{atom_a}{atom_b}", "final_verdict": "ELEMENT_NOT_SUPPORTED", "elements": unsupported}
        _write_json(args.output / f"{atom_a}{atom_b}" / "final_verdict.json", verdict)
        print("[SYMMETRY AUTO] " + json.dumps(verdict), flush=True)
        return 2
    from .ln_oxide_route import route_b_pair, route_b_unavailable
    gap = route_b_unavailable(atom_a, atom_b)
    if gap:  # open f shell outside the route-B ionic model (route_b_pair): fail closed before computing
        verdict = {"system": f"{atom_a}{atom_b}",
                   "final_verdict": {"outcome": "UNRESOLVED", "warnings": [], "blocking": [gap]}}
        _write_json(args.output / f"{atom_a}{atom_b}" / "final_verdict.json", verdict)
        print("[SYMMETRY AUTO] " + json.dumps(verdict), flush=True)
        return 0
    from .heavy_elements import set_model_hamiltonian
    print(f"[SYMMETRY AUTO] model Hamiltonian {set_model_hamiltonian((atom_a, atom_b))}", flush=True)
    from .compute_threads import set_compute_threads
    from .point_pool import configure_point_pool
    set_compute_threads(args.threads)
    if args.point_memory_cap_mb is not None:  # read by every point, also in spawned pool workers
        import os
        os.environ[POINT_MEMORY_CAP_ENV] = str(args.point_memory_cap_mb)
    configure_point_pool(workers=args.point_workers, threads=args.threads,
                         slot_dir=args.core_slots_dir, n_slots=args.core_slots,
                         mem_limit_frac=args.mem_limit_frac,
                         mem_reserve_mb=(DEFAULT_TASK_RESERVE_MB if args.mem_reserve_mb is None
                                         else args.mem_reserve_mb))
    system_dir = args.output / f"{atom_a}{atom_b}"
    if not args.no_run_watch:
        # diagnostic companion: resource / stage timeline, alerts and a summary (run_watch.py)
        from .run_watch import start as start_run_watch
        start_run_watch(system_dir, args.core_slots_dir)
    pair = route_b_pair(atom_a, atom_b)
    if pair is not None and not args.auto_dry_run:
        # Route B: lanthanide or actinide with an open f shell and any partner up to Lr, axial
        # determinants (ln_oxide_route, axial.ln_diatomic).  --no-electronic-ea stops it after the
        # configuration screen (before 2026-12-03 such pairs fell through to the standard route).
        from . import ln_oxide_route as route_b
        from .ln_oxide_route import final_verdict as route_b_verdict, run_route_b
        stop = args.route_b_stop_after or ("screen" if args.no_electronic_ea else None)
        if args.route_b_screen_keep is not None:
            route_b.SCREEN_KEEP_PER_F = route_b.SCREEN_KEEP_PER_SECTOR = max(1, args.route_b_screen_keep)
        if args.route_b_max_configurations is not None:
            route_b.MAX_SCREEN_CONFIGURATIONS = max(0, args.route_b_max_configurations)
        if args.route_b_mode == "manifold" and route_b.partner_model(pair[1]) == "ionic":
            from .ln_manifold_route import final_verdict as manifold_verdict, run_route_b_manifold
            print(f"[SYMMETRY AUTO] route B (SO-CASPT2 manifold + CCSD(T) parent) for {atom_a}{atom_b}", flush=True)
            route = run_route_b_manifold(element=pair[0], partner=pair[1], output_dir=system_dir / "route_b")
            verdict = manifold_verdict(route)
            _write_json(system_dir / "final_verdict.json", {"system": f"{atom_a}{atom_b}", "route": "B_MANIFOLD",
                                                            "outcome": verdict["outcome"], "final_verdict": verdict})
            print("[SYMMETRY AUTO] " + json.dumps({"system": f"{atom_a}{atom_b}", "route": "B_MANIFOLD",
                                                   "final_verdict": verdict}, default=str), flush=True)
            return 0
        print(f"[SYMMETRY AUTO] route B (axial determinants) for {atom_a}{atom_b}"
              + (f", stop after {stop}" if stop else ""), flush=True)
        route = run_route_b(element=pair[0], partner=pair[1], output_dir=system_dir / "route_b", stop_after=stop)
        if stop:
            summary = {"system": f"{atom_a}{atom_b}", "route": "B_AXIAL_LN_DIATOMIC", "outcome": route["status"],
                       "reason": route.get("reason"), "stop_after": stop}
            _write_json(system_dir / "final_verdict.json", summary)
            print("[SYMMETRY AUTO] " + json.dumps(summary, default=str), flush=True)
            return 0
        verdict = route_b_verdict(route)
        _write_json(system_dir / "final_verdict.json", {"system": f"{atom_a}{atom_b}", "route": "B_AXIAL_LN_DIATOMIC",
                                                        "outcome": verdict["outcome"], "final_verdict": verdict})
        print("[SYMMETRY AUTO] " + json.dumps({"system": f"{atom_a}{atom_b}", "route": "B_AXIAL_LN_DIATOMIC",
                                               "final_verdict": verdict}, default=str), flush=True)
        return 0
    print(f"[SYMMETRY AUTO] symmetry scout {atom_a}{atom_b}", flush=True)
    record = run_symmetry_scout(atom_a, atom_b, output_dir=system_dir / "symmetry_scout")
    preliminary = to_legacy_summary(record)
    if not preliminary["sectors"]:
        # No single-determinant Lambda-eigenstate block in the frontier window for any
        # charge (verify_v1 UO: open 5f shells): nothing to scan, only MR methods could
        # represent the states.  Fail closed with an explicit verdict, not a crash.
        verdict = {"system": f"{atom_a}{atom_b}",
                   "final_verdict": {"outcome": "UNRESOLVED", "warnings": [],
                                     "blocking": ["symmetry scout: no single-determinant block for any charge "
                                                  "(MR-only coverage gap)"]},
                   "mr_only_candidates": len(preliminary["mr_only_candidates"])}
        _write_json(system_dir / "final_verdict.json", verdict)
        print("[SYMMETRY AUTO] " + json.dumps(verdict), flush=True)
        return 0
    extension = None
    if not args.no_open_pec_extension:
        print(f"[SYMMETRY AUTO] fragment asymptotes / open PECs {atom_a}{atom_b}", flush=True)
        from .point_pool import core_slot
        with core_slot():
            extension = run_open_pec_extension(summary=preliminary, output_dir=system_dir,
                                               grid_level=args.grid_level)
    summary = to_legacy_summary(record, atomic=(extension or {}).get("atomic"))
    manifest = manifest_for_two_atoms(summary)
    _write_json(system_dir / "summary.json", summary)
    _write_json(system_dir / "manifest.json", manifest)
    state = run_benchmark_acquisition(
        summary=summary, manifest=manifest, open_pec_extension=extension,
        output_dir=system_dir / args.acquisition_dir,
        settings=AcquisitionSettings(
            max_points=args.max_stage3_points, threads=args.threads, memory_mb=args.stage3_memory_mb,
            enable_provisional_points=not args.no_provisional_stage3, compute_points=not args.auto_dry_run,
            stability_following_max_steps=args.stability_following_steps,
            rhf_external_instability_policy=args.rhf_external_instability,
            assemble_electronic_ea=not args.no_electronic_ea,
            cbs_stage=not args.no_cbs and not args.no_electronic_ea,
            cbs_memory_mb=args.cbs_memory_mb,
            zpe_stage=not args.no_zpe and not args.no_electronic_ea,
            cv_stage=not args.no_cv and not args.no_electronic_ea,
            soc_stage=not args.no_soc and not args.no_electronic_ea,
            two_component_soc=not args.no_two_component_soc,
            tm_screen_stage=not args.no_tm_screen and not args.no_electronic_ea,
            reference_orbital_stage=not args.no_reference_orbitals and not args.no_electronic_ea,
            sr_stage=not args.no_sr and not args.no_electronic_ea,
            post_cc_stage=not args.no_post_cc and not args.no_electronic_ea,
            quadruples_basis=args.quadruples_basis or "aug-cc-pvdz",
            mr_competitor_stage=not args.no_mr_competitors and not args.no_electronic_ea,
        ),
    )
    print("[SYMMETRY AUTO] " + json.dumps({
        "system": summary["system"], "stage3_release": state["stage3_release"],
        "completed": state["completed_point_count"], "failed": state["failed_point_count"],
        "mr_only_candidates": len(summary["mr_only_candidates"]),
        "electronic_ea": state.get("electronic_ea"),
        "cbs": state.get("cbs"),
        "core_valence": state.get("core_valence"),
        "spin_orbit": state.get("spin_orbit"),
        "scalar_relativity": state.get("scalar_relativity"),
        "post_ccsd_t": state.get("post_ccsd_t"),
        "mr_competitors": state.get("mr_competitors"),
        "final_verdict": state.get("final_verdict"),
        "adiabatic_ea": state.get("adiabatic_ea"),
    }, default=str), flush=True)
    if state.get("state_inventory"):
        from .state_inventory import format_state_table
        print("[STATE INVENTORY]\n" + format_state_table(state["state_inventory"]), flush=True)
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    # The Delta_Q basis is chosen per run at the start (user decision 2026-11-27), never by default.
    if (args.quadruples_basis is None and not args.no_post_cc and not args.no_electronic_ea
            and not args.auto_dry_run):
        parser.error("--quadruples-basis cc-pvdz|aug-cc-pvdz is required when the post-CC layer runs")
    if args.quadruples_basis is not None:
        print(f"[POST-CC] quadruples basis option: {args.quadruples_basis}", flush=True)
    return _run_symmetry_auto(args)


if __name__ == "__main__":
    from .run_watch import record_exit
    try:
        code = main()
    except BaseException as exc:  # recorded for the run's watcher summary, then re-raised
        record_exit(getattr(exc, "code", 1) if isinstance(exc, SystemExit) else 1, f"{type(exc).__name__}: {exc}"[:300])
        raise
    record_exit(code)
    raise SystemExit(code)
