"""Automatic benchmark acquisition from existing OpenEA scout to Stage-3 evidence.

This controller never awards a ground state, electron affinity, or scientific
method validation.  Open D04/D09 prerequisites remain open while useful
bracketed-PEC Stage-3 points may run *provisionally*.  All decisions and source
provenance are persisted so an interrupted run can resume safely.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
from hashlib import sha256
import json
import os
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

from .adaptive.stage3_bridge import build_adaptive_stage3_plan, Stage3ReleaseStatus
from .adaptive.stage3_execution import (
    settings_fingerprint,
    PointExecutionStatus, Stage3ExecutionRequest, Stage3ExecutionSettings,
    Stage3PointResult, build_stage3_execution_requests,
)
from .adaptive.stage3_loop import Stage3LoopRetrySettings, _execute_one_with_retries
from .point_pool import run_parallel
from .open_pec_extension import apply_open_pec_extension, asymptote_review_from_extension
from .reference_branches import (
    FOLLOWED_SUFFIX, MERGED_STATUS, SEED_SUFFIX, SUPERSEDED_STATUS, branches_identical,
    build_branch_requests, followed_only_jobs, mixed_reference_jobs, unfollowed_only_jobs,
)
from .state_selection import build_state_selection_report


def no_bound_state_groups(selection: Mapping[str, Any]) -> tuple[str, ...]:
    """Charge groups whose every scouted component fell to its fragments: no bracketed
    minimum, nothing open, at least one component on its computed asymptote."""
    out = []
    for label, group in (selection.get("charge_groups") or {}).items():
        if not group.get("bracketed_candidates") and not group.get("unresolved_components") and any(
                c.get("minimum_status") == "dissociative_to_asymptote"
                for c in group.get("resolved_open_components") or ()):
            out.append(label)
    return tuple(sorted(out))


def _spin_coverage_extended(previous_sha: str | None, manifest: Mapping[str, Any], system: str) -> bool:
    """The previous manifest equals the current one with a subset of its spin sectors."""
    if not previous_sha:
        return False
    from itertools import combinations
    entry = manifest["systems"][system]
    keys = ("candidate_neutral_2S", "candidate_anion_2S")
    if not all(isinstance(entry.get(k), list) for k in keys):
        return False

    def subsets(values):
        return [list(c) for n in range(1, len(values) + 1) for c in combinations(values, n)]

    for neutral in subsets(entry[keys[0]]):
        for anion in subsets(entry[keys[1]]):
            old = {**entry, keys[0]: neutral, keys[1]: anion}
            if old != entry and _digest({"system": old, "protocol": manifest["protocol"]}) == previous_sha:
                return True
    return False


def _digest(value: Any) -> str:
    return sha256(json.dumps(value, sort_keys=True, separators=(",", ":"), default=str).encode()).hexdigest()


def _save(path: Path, record: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + ".tmp")
    with temp.open("w", encoding="utf-8") as out:
        json.dump(record, out, sort_keys=True, indent=2, allow_nan=False)
        out.write("\n")
        out.flush()
        os.fsync(out.fileno())
    temp.replace(path)


def _load(path: Path) -> dict:
    with path.open(encoding="utf-8") as stream:
        value = json.load(stream)
    if not isinstance(value, dict):
        raise ValueError(f"Expected JSON object: {path}")
    return value


def _input_checked_summary(summary: Mapping[str, Any], system: str) -> None:
    if summary.get("system") != system or summary.get("validation_metadata_used_in_computation") is not False:
        raise ValueError("Scout summary identity/validation isolation not established")
    if not isinstance(summary.get("sectors"), list):
        raise ValueError("Scout summary has no sectors")


def _reference_warning_summary(
    requests: Sequence[Stage3ExecutionRequest], records: Mapping[str, Mapping[str, Any]],
) -> dict[str, dict]:
    """Per-job D02/D03 reference evidence; magnitudes only, no classification."""
    summary: dict[str, dict] = {}
    for req in requests:
        rec = records.get(req.request_id)
        if not rec or not rec.get("reference_warnings"):
            continue
        entry = summary.setdefault(req.job_id, {
            "points_with_followed_instability": 0,
            "max_following_lowering_hartree": None,
            "points_with_rhf_external_instability": 0,
            "max_uhf_lowering_hartree": None,
            "max_uhf_s2": None,
        })
        if "INTERNAL_INSTABILITY_FOLLOWED" in rec["reference_warnings"]:
            entry["points_with_followed_instability"] += 1
        if "RHF_EXTERNAL_INSTABILITY_RECORDED" in rec["reference_warnings"]:
            entry["points_with_rhf_external_instability"] += 1
        for key, field in (("max_following_lowering_hartree", "stability_following_lowering_hartree"),
                           ("max_uhf_lowering_hartree", "rhf_external_uhf_lowering_hartree"),
                           ("max_uhf_s2", "rhf_external_uhf_s2")):
            value = rec.get(field)
            if value is not None and (entry[key] is None or value > entry[key]):
                entry[key] = value
    return summary


def pending_mr_competitor_labels(electronic_ea: Mapping[str, Any] | None,
                                 requests: Sequence[Any]) -> tuple[list[str], dict[str, float]]:
    """MR-only candidate labels ('q=-1 2Sigmag+') of the high-level candidates that only a
    multireference method can place (PENDING_MR_COMPETITORS), and the R of their lowest
    reference determinant energy, where the MR layer bounds them as well."""
    labels, r_of = [], {}
    by_job = {r.job_id: r for r in requests}
    for comp in ((electronic_ea or {}).get("high_level_competition") or {}).values():
        if comp.get("status") != "PENDING_MR_COMPETITORS":
            continue
        for item in comp.get("mr_pending", ()):
            req = by_job.get(item["job_id"])
            if req is None:
                continue
            label = f"q={req.charge} {req.symmetry_label}"
            labels.append(label)
            if item.get("scf_lowest_r_angstrom") is not None:
                r_of[label] = float(item["scf_lowest_r_angstrom"])
    return labels, r_of


def _job_purpose(bridge: Any) -> str:
    if bridge.release_status is Stage3ReleaseStatus.RELEASED:
        return "RELEASED_HIGH_LEVEL_EVIDENCE"
    return "PROVISIONAL_EVIDENCE_ONLY_NOT_SCIENTIFIC_RELEASE"


def build_benchmark_acquisition_plan(
    *, summary: Mapping[str, Any], manifest: Mapping[str, Any],
    open_pec_extension: Mapping[str, Any] | None = None,
) -> tuple[dict, Any]:
    system = str(summary.get("system", ""))
    _input_checked_summary(summary, system)
    asymptote_review = None
    if open_pec_extension is not None:
        summary = apply_open_pec_extension(summary, open_pec_extension)
    selection = build_state_selection_report(summary)
    if open_pec_extension is not None:
        asymptote_review = asymptote_review_from_extension(summary, open_pec_extension, selection)
    bridge = build_adaptive_stage3_plan(
        system_summary=summary, selection_report=selection, manifest=manifest,
        evidence_id="benchmark-scout:" + _digest(summary),
        asymptote_review=asymptote_review,
    )
    return selection, bridge


@dataclass(frozen=True)
class AcquisitionSettings:
    max_points: int = 100
    threads: int = 4
    memory_mb: int = 12000
    scalar_relativistic: str = "NONE"
    enable_provisional_points: bool = True
    compute_points: bool = True
    # D02 reoptimization of internally unstable HF references; 0 = legacy fail.
    stability_following_max_steps: int = 0
    # FAIL (legacy) or RECORD_AND_CONTINUE (quantified D03 warning, RHF kept).
    rhf_external_instability_policy: str = "FAIL"
    # Refine cleared Stage-3 PECs and assemble the single-basis electronic EA.
    assemble_electronic_ea: bool = False
    # Patch 38: split jobs mixing followed/unfollowed ROHF references.
    reference_branch_splitting: bool = True
    # Patch 39: frozen-core aug-cc-pV{Q,5}Z (+d-aug) CBS after the electronic EA.
    cbs_stage: bool = False
    cbs_memory_mb: int = 48000
    zpe_stage: bool = False
    cv_stage: bool = False
    soc_stage: bool = False
    # Building block B1 (2026-12-13): molecules beyond Kr get the two-component X2CAMF-GCCSD(T)
    # spin-orbit increment (spin_orbit_2c); False keeps SO-XMS-CASPT2 (spin_orbit_multistate)
    two_component_soc: bool = True
    # Building block B2a (2026-12-14): every valence configuration of a d-metal M-X pair (ionic model)
    # as its own pure-Lambda determinant + CCSD(T); states Route A did not have widen the EA
    tm_screen_stage: bool = True
    # Building block B3 (2026-12-17): CCSD(T) of the selected states also on PW91 KS orbitals for
    # molecules with a d metal; |EA(PW91) - EA(HF)| widens the EA_0 interval
    reference_orbital_stage: bool = True
    sr_stage: bool = False
    post_cc_stage: bool = False
    # Delta_Q basis option of the post-CC layer, chosen per run ("cc-pvdz" | "aug-cc-pvdz";
    # post_ccsd_t_stage.quadruples_candidates).
    quadruples_basis: str = "aug-cc-pvdz"
    mr_competitor_stage: bool = False

    def __post_init__(self) -> None:
        if self.max_points < 0 or self.threads < 1 or self.memory_mb < 1:
            raise ValueError("Invalid point, thread or memory budget")
        if self.stability_following_max_steps < 0:
            raise ValueError("stability_following_max_steps must be non-negative")
        if self.scalar_relativistic not in ("NONE", "SFX2C1E"):
            raise ValueError("Unsupported scalar Hamiltonian")
        from .post_ccsd_t_stage import QUADRUPLES_BASIS_CHOICES
        if self.quadruples_basis not in QUADRUPLES_BASIS_CHOICES:
            raise ValueError(f"quadruples_basis must be one of {QUADRUPLES_BASIS_CHOICES}")


def _unchanged_since(source: str | None, record: Path) -> bool:
    try:
        return source is not None and Path(source).stat().st_mtime <= record.stat().st_mtime
    except OSError:
        return False


def run_benchmark_acquisition(
    *, summary: Mapping[str, Any], manifest: Mapping[str, Any], output_dir: Path,
    settings: AcquisitionSettings = AcquisitionSettings(),
    point_runner: Callable[[Stage3ExecutionRequest, Stage3ExecutionSettings], Stage3PointResult] | None = None,
    allow_missing_checkpoints_for_tests: bool = False,
    open_pec_extension: Mapping[str, Any] | None = None,
) -> dict:
    """Advance one system automatically as far as available evidence permits.

    A provisional point never clears D04/D09.  The stage3 bridge remains the
    scientific authority for HIGH_ACCURACY release.  Provisional work only
    acquires data without claiming that release.
    """
    system = str(summary.get("system", ""))
    _input_checked_summary(summary, system)
    if system not in manifest.get("systems", {}):
        raise ValueError("Scout system is not in supplied manifest")
    manifest_system = manifest["systems"][system]
    if summary.get("atoms") is not None and tuple(summary["atoms"]) != tuple(manifest_system["atoms"]):
        raise ValueError("Scout atoms differ from supplied manifest")
    input_record = summary.get("computational_input") or {}
    for key in ("candidate_neutral_2S", "candidate_anion_2S"):
        if key in input_record and key in manifest_system and input_record[key] != manifest_system[key]:
            raise ValueError("Scout spin-sector coverage differs from supplied manifest")
    if input_record and "initial_R_angstrom" in input_record and "initial_R_angstrom" in manifest_system:
        if float(input_record["initial_R_angstrom"]) != float(manifest_system["initial_R_angstrom"]):
            raise ValueError("Scout initial geometry differs from supplied manifest")

    output_dir = Path(output_dir)
    selection, bridge = build_benchmark_acquisition_plan(
        summary=summary, manifest=manifest, open_pec_extension=open_pec_extension)
    manifest_fingerprint = _digest({"system": manifest["systems"][system], "protocol": manifest["protocol"]})
    source_fingerprint = (
        _digest(summary) if open_pec_extension is None
        else _digest({"scout": summary, "open_pec_extension": open_pec_extension})
    )
    identity = {"manifest_sha256": manifest_fingerprint, "scout_sha256": source_fingerprint}
    state_path = output_dir / "auto_state.json"
    if state_path.exists():
        previous = _load(state_path)
        if previous.get("manifest_sha256") != identity["manifest_sha256"]:
            if not _spin_coverage_extended(previous.get("manifest_sha256"), manifest, system):
                raise ValueError("Existing acquisition uses a different manifest; use a new output directory")
            # Same atoms, geometry and protocol; the scout only found further spin sectors
            # (an automatic manifest follows the scout).  Cached points are validated by
            # their full request, so the acquisition resumes with the extended coverage.
            digest = str(previous.get("manifest_sha256", "unknown"))[:12]
            os.replace(state_path, state_path.with_name(f"auto_state.manifest_{digest}.json"))
        elif previous.get("scout_sha256") != identity["scout_sha256"]:
            # The scout summary changed (e.g. a corrected classification rule).  Stage-3
            # points are validated individually by their full request below, so the
            # acquisition resumes; the superseded state is kept for provenance.
            digest = str(previous.get("scout_sha256", "unknown"))[:12]
            os.replace(state_path, state_path.with_name(f"auto_state.superseded_{digest}.json"))

    _save(output_dir / "state_selection_report.json", selection)
    _save(output_dir / "stage3_plan.json", bridge.stage3_plan)
    jobs = tuple(bridge.stage3_plan["jobs"])
    open_state = {}
    for label, group in selection["charge_groups"].items():
        provisional = group.get("provisional_high_level_seed")
        reference = float(provisional["energy_hartree"]) if provisional else None
        open_state[label] = {
            "competition_status": group["competition_status"],
            "open_components": len(group["unresolved_components"]),
            "bracketed_candidates": len(group["bracketed_candidates"]),
            "resolved_open_components": len(group.get("resolved_open_components", ())),
            "open_diagnostics": [
                {"component_id": item.get("component_id"),
                 "spin_2s": item.get("spin_2s"),
                 "minimum_status": item.get("minimum_status"),
                 "observed_gap_to_bracketed_seed_ev_not_lower_bound": (
                     (float(item["observed_lowest_energy_hartree"]) - reference) * 27.211386245988
                     if reference is not None and item.get("observed_lowest_energy_hartree") is not None else None
                 )}
                for item in group["unresolved_components"]
            ],
        }
    stage3_purpose = _job_purpose(bridge)
    blocked = []
    requests: list[Stage3ExecutionRequest] = []
    checkpoint_hashes: dict[str, str] = {}

    if bridge.release_status is Stage3ReleaseStatus.RELEASED:
        candidate_ids = tuple(bridge.released_job_ids)
    elif settings.enable_provisional_points:
        # All bracketed Stage-2 candidates are eligible for provisional data
        # collection, with no energy-gap filtering, no pruning, no release.
        candidate_ids = tuple(str(job["job_id"]) for job in jobs)
    else:
        candidate_ids = ()

    for job_id in candidate_ids:
        try:
            reqs = build_stage3_execution_requests(
                stage3_plan=bridge.stage3_plan, manifest=manifest,
                authorized_job_ids=(job_id,),
            )
            for req in reqs:
                path = Path(req.source_checkpoint_path)
                if not allow_missing_checkpoints_for_tests:
                    if not path.is_file():
                        raise FileNotFoundError(f"Missing Stage-2 source checkpoint: {path}")
                    if req.source_checkpoint_path not in checkpoint_hashes:
                        digest = sha256()
                        with path.open("rb") as stream:
                            for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                                digest.update(chunk)
                        checkpoint_hashes[req.source_checkpoint_path] = digest.hexdigest()
            requests.extend(reqs)
        except (ValueError, TypeError, FileNotFoundError) as exc:
            blocked.append({"job_id": job_id, "reason": f"{type(exc).__name__}: {exc}"})

    if len({r.request_id for r in requests}) != len(requests):
        raise ValueError("Duplicate cross-job Stage-3 point request IDs")

    if settings.compute_points and requests and point_runner is None:
        from .compute_threads import set_compute_threads
        set_compute_threads(settings.threads)

    stage3_settings = Stage3ExecutionSettings(
        max_memory_mb=settings.memory_mb,
        scalar_relativistic=settings.scalar_relativistic,
        artifact_dir=str(output_dir / "checkpoints"),
        stability_following_max_steps=settings.stability_following_max_steps,
        rhf_external_instability_policy=settings.rhf_external_instability_policy,
    )
    # A point is defined by its request (geometry, occupation, source checkpoint),
    # the execution settings and the purpose, not by the rest of the scout summary.
    signature = _digest({"settings": settings_fingerprint(stage3_settings), "purpose": stage3_purpose})
    point_dir = output_dir / "points"
    point_dir.mkdir(parents=True, exist_ok=True)
    completed = []
    failures = []
    pending = []
    point_result_records: dict[str, dict] = {}
    ran = 0

    # Nothing gets silently skipped.  Each point is either cached, executed,
    # or explicitly pending, and the manifest fingerprint is verified on resume.
    def save_point(req: Stage3ExecutionRequest, record_path: Path, fingerprint: str, outcome: tuple) -> None:
        result, attempts = outcome
        _save(record_path, {
            "request_id": req.request_id, "fingerprint": fingerprint,
            "purpose": stage3_purpose, "request": req.to_dict(), "result": result.to_dict(),
            "execution_attempts": [attempt.to_dict() for attempt in attempts],
            "scientific_release": bridge.release_status is Stage3ReleaseStatus.RELEASED,
            "validation_reference_used": False,
        })

    def run_points(batch: Sequence[Stage3ExecutionRequest]) -> None:
        """Cached points are reused, the rest run concurrently on the point pool (if any)."""
        nonlocal ran
        todo: list[tuple[Stage3ExecutionRequest, Path, str]] = []
        for req in batch:
            record_path = point_dir / (sha256(req.request_id.encode()).hexdigest() + ".json")
            fingerprint = _digest({"request": req.to_dict(), "batch": signature,
                                   "source_checkpoint_sha256": checkpoint_hashes.get(req.source_checkpoint_path)})
            if record_path.exists():
                existing = _load(record_path)
                if (existing.get("fingerprint") != fingerprint and existing.get("request_id") == req.request_id
                        and existing.get("request") == json.loads(json.dumps(req.to_dict(), default=str))
                        and _unchanged_since(req.source_checkpoint_path, record_path)):
                    # Same calculation (identical request, source checkpoint not modified after
                    # the point was computed) under a former fingerprint: the scout-summary-bound
                    # scheme, or a provisional purpose that became RELEASED once the scout
                    # resolved every component.  Migrate and keep the provenance.
                    existing = {**existing, "fingerprint": fingerprint,
                                "fingerprint_migrated_from": existing.get("fingerprint")}
                    if existing.get("purpose") != stage3_purpose:
                        existing["computed_under_purpose"] = existing.get("computed_under_purpose",
                                                                          existing.get("purpose"))
                        existing["purpose"] = stage3_purpose
                    _save(record_path, existing)
                if existing.get("fingerprint") != fingerprint or existing.get("request_id") != req.request_id:
                    stored, now = existing.get("request") or {}, json.loads(json.dumps(req.to_dict(), default=str))
                    changed = sorted(k for k in set(stored) | set(now) if stored.get(k) != now.get(k))
                    if existing.get("purpose") != stage3_purpose:
                        changed.append("purpose")
                    raise ValueError(f"Stale/conflicting point artifact: {record_path} (changed: {changed})")
                status = existing["result"]["status"]
                point_result_records[req.request_id] = existing["result"]
                (completed if status == "COMPLETED" else failures).append(req.request_id)
                continue
            if not settings.compute_points or ran + len(todo) >= settings.max_points:
                pending.append(req.request_id)
                continue
            todo.append((req, record_path, fingerprint))
        for req, _, _ in todo:
            print(f"[AUTO STAGE-3] {req.system} q={req.charge:+d} 2S={req.spin_2s} "
                  f"R={req.r_angstrom:.6f} A / {stage3_purpose}"
                  + (f" / {req.reference_branch}" if req.reference_branch else ""), flush=True)
        outcomes = run_parallel(
            _execute_one_with_retries,
            [(req, stage3_settings, Stage3LoopRetrySettings(), point_runner) for req, _, _ in todo],
            on_result=lambda index, outcome: save_point(*todo[index], outcome))
        for (req, _, _), (result, _) in zip(todo, outcomes):
            point_result_records[req.request_id] = result.to_dict()
            ran += 1
            (completed if result.status is PointExecutionStatus.COMPLETED else failures).append(req.request_id)

    run_points(requests)

    # Call existing high-level identity/PEC analysis automatically for each
    # completed job.  WEEKEND_* thresholds are explicitly a pilot policy;
    # never promote these diagnostics to a production identity decision.
    pec_reviews = {}
    from .adaptive.stage3_identity import resolve_high_level_identity_and_pec
    from .adaptive.stage3_axial_symmetry import AxialSymmetryPolicy
    from .workflow import WEEKEND_IDENTITY_THRESHOLDS, WEEKEND_BRANCH_THRESHOLDS

    def review_job(job_id: str) -> dict | None:
        job_reqs = [r for r in requests if r.job_id == job_id]
        if not job_reqs:
            return None
        if any(r.request_id in pending for r in job_reqs):
            return {"status": "WAITING_FOR_COMPLETE_POINTS"}
        # A failed point is never silently replaced by a sibling: the review
        # runs on the completed subset only, lists every excluded request and
        # is labelled PARTIAL, so it cannot be mistaken for full coverage.
        reviewed_reqs = [r for r in job_reqs if r.request_id in completed]
        excluded = [
            {"request_id": r.request_id, "r_angstrom": r.r_angstrom,
             "initialization_index": r.initialization_index,
             "status": point_result_records[r.request_id]["status"]}
            for r in job_reqs if r.request_id not in completed
        ]
        if not reviewed_reqs:
            return {"status": "NO_COMPLETED_POINTS", "excluded_failed_points": excluded}
        job_results = [
            Stage3PointResult(**{**point_result_records[r.request_id],
                                 "status": PointExecutionStatus(point_result_records[r.request_id]["status"])})
            for r in reviewed_reqs
        ]
        try:
            resolution = resolve_high_level_identity_and_pec(
                requests=reviewed_reqs, results=job_results,
                identity_thresholds=WEEKEND_IDENTITY_THRESHOLDS,
                branch_thresholds=WEEKEND_BRANCH_THRESHOLDS,
                axial_symmetry_policy=AxialSymmetryPolicy(),
            )
            return {
                "status": "DIAGNOSTIC_ONLY" if not excluded else "DIAGNOSTIC_ONLY_PARTIAL",
                "complete_point_coverage": not excluded,
                "excluded_failed_points": excluded,
                "initialization_review": resolution.initialization_review.status.value,
                "geometry_continuity_review": resolution.geometry_continuity_review.status.value,
                "pec": resolution.pec.to_dict(),
                "axial_symmetry_evidence": list(resolution.axial_symmetry_evidence),
                "axial_symmetry_status": "PILOT_DIAGNOSTIC_ONLY_NOT_SOC_MANIFOLD_CERTIFICATION",
                "threshold_policy": "WEEKEND_PILOT_NOT_PRODUCTION",
            }
        except Exception as exc:
            return {"status": "UNRESOLVED", "reason": f"{type(exc).__name__}: {exc}",
                    "excluded_failed_points": excluded}

    # Patch 38: a job mixing followed and unfollowed ROHF references (or landing on
    # different followed solutions) is split
    # into two individually continuous reference branches (both computed at
    # every point); the parent is superseded.  Branch checkpoints are produced
    # in this run, so their (absent) source hashes stay out of the fingerprint.
    superseded: dict[str, str] = {}
    branch_jobs: list[dict] = []
    if settings.reference_branch_splitting and not pending:
        to_split = set(mixed_reference_jobs(requests, point_result_records))
        # A job whose every point followed an instability but whose curve is not
        # continuous landed on different ROHF solutions at different R: split too.
        for parent in followed_only_jobs(requests, point_result_records):
            review = review_job(parent) or {}
            if review.get("geometry_continuity_review") not in (None, "CLEARED"):
                to_split.add(parent)
        # The same without any following, when the review shows neighbouring points with
        # different occupied spaces (CrO- 4Pi: overlap 0.38), not for other review failures.
        for parent in unfollowed_only_jobs(requests, point_result_records):
            review = review_job(parent) or {}
            if review.get("geometry_continuity_review") not in (None, "CLEARED") and any(
                    e.get("stage") == "geometry_continuity" and e.get("status") == "NOT_EQUIVALENT"
                    for e in review.get("axial_symmetry_evidence") or ()):
                to_split.add(parent)
        for parent in sorted(to_split):
            parent_reqs = [r for r in requests if r.job_id == parent]
            branch_reqs = build_branch_requests(parent_reqs, point_result_records, output_dir / "checkpoints")
            # Seed-branch points are independent (concurrent); followed-branch points
            # are seeded from their neighbour's reference produced in this run.
            run_points([r for r in branch_reqs if r.job_id == parent + SEED_SUFFIX])
            for req in branch_reqs:
                if req.job_id == parent + FOLLOWED_SUFFIX:
                    run_points([req])
            requests.extend(branch_reqs)
            superseded[parent] = SUPERSEDED_STATUS
            for suffix in (SEED_SUFFIX, FOLLOWED_SUFFIX):
                if any(r.job_id == parent + suffix for r in branch_reqs):
                    branch_jobs.append({"job_id": parent + suffix})
            seed_recs = [point_result_records.get(r.request_id, {}) for r in branch_reqs if r.job_id == parent + SEED_SUFFIX]
            fol_recs = [point_result_records.get(r.request_id, {}) for r in branch_reqs if r.job_id == parent + FOLLOWED_SUFFIX]
            if branches_identical(seed_recs, fol_recs):
                superseded[parent + FOLLOWED_SUFFIX] = MERGED_STATUS

    for job in (*jobs, *branch_jobs):
        if job["job_id"] in superseded:
            pec_reviews[job["job_id"]] = {"status": superseded[job["job_id"]]}
            continue
        review = review_job(job["job_id"])
        if review is not None:
            pec_reviews[job["job_id"]] = review
    _save(output_dir / "stage3_pec_reviews.json", pec_reviews)

    electronic_ea = None
    ea_loops: dict = {}
    if settings.assemble_electronic_ea and settings.compute_points and not pending:
        from .electronic_ea_stage import run_electronic_ea_stage
        electronic_ea = run_electronic_ea_stage(
            system=system, atoms=tuple(manifest_system["atoms"]),
            requests=[r for r in requests if r.job_id not in superseded],
            point_records=point_result_records, pec_reviews=pec_reviews,
            stage3_settings=stage3_settings, output_dir=output_dir / "electronic_ea",
            point_backend=point_runner, loops_out=ea_loops,
            open_scout_components={label: group["open_diagnostics"] for label, group in open_state.items()},
        )
        electronic_ea["stage3_purpose"] = stage3_purpose

    cbs = None
    if electronic_ea is not None and settings.cbs_stage:
        from .cbs_stage import CBSStagePolicy, run_cbs_stage
        cbs = run_cbs_stage(
            electronic_ea=electronic_ea, requests=[r for r in requests if r.job_id not in superseded],
            point_records=point_result_records,
            refinement_dir=output_dir / "electronic_ea" / "refinement_points",
            stage3_settings=stage3_settings, output_dir=output_dir / "cbs",
            policy=CBSStagePolicy(max_memory_mb=settings.cbs_memory_mb), point_backend=point_runner)

    # The final verdict of an anion unbound at CBS reads no later correction layer (only open
    # anion MR-only candidates could change it): CV, SR, SOC, post-CCSD(T) and ZPE are skipped
    # (2026-11-16: Ne2 computed four more days, POST-CC included, after CBS had shown -0.83 to -0.98 eV).
    unbound = anion_unbound_at_cbs(cbs)
    if unbound:
        print(f"[CBS] {system}: anion unbound at CBS -> CV, SR, SOC, post-CCSD(T), ZPE skipped; "
              "MR only for anion candidates", flush=True)
    live = [r for r in requests if r.job_id not in superseded]

    def stage_cv():
        if electronic_ea is None or not settings.cv_stage or unbound:
            return None
        from .core_valence_stage import CoreValenceStagePolicy, run_core_valence_stage
        return run_core_valence_stage(
            electronic_ea=electronic_ea, requests=live, point_records=point_result_records,
            refinement_dir=output_dir / "electronic_ea" / "refinement_points",
            stage3_settings=stage3_settings, output_dir=output_dir / "core_valence",
            policy=CoreValenceStagePolicy(max_memory_mb=settings.cbs_memory_mb), point_backend=point_runner)

    def stage_sr():
        if electronic_ea is None or not settings.sr_stage or unbound:
            return None
        from .scalar_relativity_stage import ScalarRelativityStagePolicy, run_scalar_relativity_stage
        return run_scalar_relativity_stage(
            electronic_ea=electronic_ea, requests=live, point_records=point_result_records,
            refinement_dir=output_dir / "electronic_ea" / "refinement_points",
            stage3_settings=stage3_settings, output_dir=output_dir / "scalar_relativity",
            policy=ScalarRelativityStagePolicy(max_memory_mb=settings.cbs_memory_mb), point_backend=point_runner)

    def stage_soc():
        if electronic_ea is None or not settings.soc_stage or unbound:
            return None
        from .spin_orbit_stage import run_spin_orbit_stage
        from .spin_orbit_2c import TwoComponentSOPolicy
        return run_spin_orbit_stage(
            electronic_ea=electronic_ea, requests=live,
            output_dir=output_dir / "spin_orbit", competitors=(cbs or {}).get("competitor_ranking_at_cbs") or (),
            two_component=TwoComponentSOPolicy() if settings.two_component_soc else None)

    def stage_post_cc():
        if electronic_ea is None or not settings.post_cc_stage or unbound:
            return None
        from .post_ccsd_t_stage import PostCCSDTStagePolicy, run_post_ccsd_t_stage
        return run_post_ccsd_t_stage(
            electronic_ea=electronic_ea, requests=live, point_records=point_result_records,
            refinement_dir=output_dir / "electronic_ea" / "refinement_points", output_dir=output_dir / "post_ccsd_t",
            policy=PostCCSDTStagePolicy(max_memory_mb=settings.cbs_memory_mb),
            quadruples_basis=settings.quadruples_basis)

    mr_labels = [f"q={m.get('charge')} {m.get('label')}" for m in summary.get("mr_only_candidates", ())]
    pending_labels, pending_r = pending_mr_competitor_labels(electronic_ea, requests)
    mr_labels += [label for label in pending_labels if label not in mr_labels]
    mr_run_labels = mr_labels_to_run(mr_labels, unbound)

    def stage_competitors():
        cc_comp = mr_comp = gap = None
        if electronic_ea is not None and settings.mr_competitor_stage and mr_run_labels:
            # CC route first (CCSD / EOM-CCSD block energies); the NEVPT2 layer runs only for
            # what it leaves open, and a block counts as excluded when either layer excludes it.
            from .cc_competitors import merge_competitor_records, run_cc_competitor_stage
            cc_comp = run_cc_competitor_stage(
                electronic_ea=electronic_ea, requests=live, mr_only_labels=mr_run_labels,
                output_dir=output_dir / "cc_competitors", candidate_r_angstrom=pending_r)
            if cc_comp.get("status") == "CLEARED":
                mr_comp = cc_comp
            else:
                from .mr_competitors import run_mr_competitor_stage
                mr_only = run_mr_competitor_stage(
                    electronic_ea=electronic_ea, requests=live,
                    mr_only_labels=mr_run_labels, output_dir=output_dir / "mr_competitors",
                    candidate_r_angstrom=pending_r)
                mr_comp = merge_competitor_records(cc_comp, mr_only)
        # Patch 54: MR-only candidates the lower bound could not exclude are computed
        # relative to the SR state of their charge (term gap); the EA uses the lower one.
        if mr_comp is not None and mr_comp.get("status") == "UNRESOLVED_MR_COMPETITOR":
            from .mr_term_gap import run_mr_term_gap_stage
            gap = run_mr_term_gap_stage(mr_competitors=mr_comp, output_dir=output_dir / "mr_term_gap",
                                        competitor_blocks_dir=output_dir / "mr_competitors" / "blocks")
        return cc_comp, mr_comp, gap

    def stage_tm_screen():
        if electronic_ea is None or not settings.tm_screen_stage or unbound:
            return None
        from .tm_screen_stage import run_tm_screen_stage
        return run_tm_screen_stage(electronic_ea=electronic_ea, requests=live, output_dir=output_dir / "tm_screen")

    def stage_reference_orbitals():
        if electronic_ea is None or not settings.reference_orbital_stage or unbound:
            return None
        from .reference_orbitals_stage import ReferenceOrbitalPolicy, run_reference_orbital_stage
        return run_reference_orbital_stage(
            electronic_ea=electronic_ea, requests=live, point_records=point_result_records,
            refinement_dir=output_dir / "electronic_ea" / "refinement_points",
            output_dir=output_dir / "reference_orbitals",
            policy=ReferenceOrbitalPolicy(max_memory_mb=settings.cbs_memory_mb))

    def stage_nuclear():
        if electronic_ea is None or not settings.zpe_stage or unbound:
            return None
        from .vibrational_stage import run_vibrational_stage
        return run_vibrational_stage(
            electronic_ea=electronic_ea, loops=ea_loops, atoms=tuple(manifest_system["atoms"]),
            stage3_settings=stage3_settings, output_dir=output_dir / "nuclear_motion", point_backend=point_runner)

    # The layers after CBS read only the electronic-EA record (SOC also CBS's competitor
    # ranking), not each other: they run side by side, each submitting its points to the
    # shared pool and its gates, so a molecule's wall time is its longest layer instead of
    # the sum (BO verify_v1: CV 2.1 h, ZPE 8.2 h and post-CC 42.6 h had run one after the
    # other).  OPENEA_CONCURRENT_STAGES=0 restores the sequential order.
    stages = {"cv": stage_cv, "sr": stage_sr, "soc": stage_soc, "post_cc": stage_post_cc,
              "competitors": stage_competitors, "nuclear": stage_nuclear, "tm_screen": stage_tm_screen,
              "reference_orbitals": stage_reference_orbitals}
    outcomes = run_stages(stages, concurrent=os.environ.get(CONCURRENT_STAGES_ENV, "1") != "0")
    core_valence, scalar_relativity, spin_orbit = outcomes["cv"], outcomes["sr"], outcomes["soc"]
    post_ccsd_t, nuclear = outcomes["post_cc"], outcomes["nuclear"]
    cc_competitors, mr_competitors, mr_term_gap = outcomes["competitors"]
    tm_screen = outcomes["tm_screen"]
    reference_orbitals = outcomes["reference_orbitals"]

    adiabatic = None
    if nuclear is not None:
        from .vibrational_stage import assemble_adiabatic_ea
        from .rotation_stage import run_rotation_stage
        # Rotational energy of the lowest rovibronic levels (a few meV for hydride Pi states).
        try:
            rotation = run_rotation_stage(electronic_ea=electronic_ea, requests=live, nuclear=nuclear,
                                          spin_orbit=spin_orbit)
        except Exception as exc:  # noqa: BLE001 - recorded, EA_0 then reports includes_rotation false
            rotation = {"stage": "LOWEST_ROVIBRONIC_LEVEL", "status": "FAILED", "reason": repr(exc)}
        _save(output_dir / "rotation.json", rotation)
        adiabatic = assemble_adiabatic_ea(cbs=cbs, nuclear=nuclear, core_valence=core_valence,
                                          spin_orbit=spin_orbit, scalar_relativity=scalar_relativity,
                                          post_ccsd_t=post_ccsd_t, rotation=rotation, output_dir=output_dir)
        if mr_term_gap is not None and mr_term_gap.get("status") == "CLEARED":
            from .mr_term_gap import apply_mr_term_gaps
            adiabatic = apply_mr_term_gaps(adiabatic, mr_term_gap)
            _save(output_dir / "adiabatic_ea_mr.json", adiabatic)
        if tm_screen is not None and tm_screen.get("status") in ("CLEARED", "BLOCKED", "SCREEN_FAILED"):
            from .tm_screen_stage import apply_screen_states
            adiabatic = apply_screen_states(adiabatic, tm_screen)
            _save(output_dir / "adiabatic_ea_tm_screen.json", adiabatic)
        if reference_orbitals is not None and reference_orbitals.get("status") not in ("NOT_APPLICABLE", None):
            from .reference_orbitals_stage import apply_reference_orbitals
            adiabatic = apply_reference_orbitals(adiabatic, reference_orbitals)
            _save(output_dir / "adiabatic_ea_reference_orbitals.json", adiabatic)

    from .final_resolver import resolve_final_verdict
    final_verdict = resolve_final_verdict(electronic_ea=electronic_ea, cbs=cbs, adiabatic=adiabatic,
                                          mr_competitors=mr_competitors, mr_only_labels=mr_labels,
                                          mr_term_gap=mr_term_gap,
                                          no_bound_state=no_bound_state_groups(selection))
    outcome = final_verdict["outcome"]
    # Report only: every other state found, at its single-basis CCSD(T) level.
    from .state_inventory import build_state_inventory
    state_inventory = build_state_inventory(electronic_ea, final_verdict=final_verdict, mr_term_gap=mr_term_gap,
                                            mr_competitors=mr_competitors, mr_only_labels=mr_labels)
    if state_inventory is not None:
        _save(output_dir / "state_inventory.json", state_inventory)
    state = {
        "system": system, **identity, "outcome": outcome, "final_verdict": final_verdict,
        "state_inventory": state_inventory,
        "run_stage": "STAGE3_POINT_EVIDENCE_ACQUISITION",
        "stage3_purpose": stage3_purpose,
        "stage3_release": bridge.release_status.value,
        "stage3_blocking_reasons": list(bridge.blocking_reasons),
        "open_pec_extension_applied": open_pec_extension is not None,
        "reference_branch_splits": {job: status for job, status in superseded.items()},
        # Wigner-Witmer labels that no single high-spin determinant represents
        # (e.g. 1Delta, open-shell singlets): not computed, an explicit gap.
        "mr_only_candidates_not_computed": (
            mr_labels if mr_competitors is None
            else [label for b in mr_competitors.get("blocks", ()) if b["status"] != "EXCLUDED"
                  for label in b["candidates"]] + list(mr_competitors.get("unclassified_labels", ()))),
        "mr_competitors": None if mr_competitors is None else {
            "status": mr_competitors.get("status"), "reason": mr_competitors.get("reason"),
            "blocks": [{k: b[k] for k in ("charge", "mult", "irrep_c2v", "lower_bound_margin_ev", "status")}
                       for b in mr_competitors.get("blocks", ())]},
        "mr_term_gap": None if mr_term_gap is None else {
            "status": mr_term_gap.get("status"),
            "gaps": [{k: g.get(k) for k in ("charge", "label", "status", "gap0_ev", "gap0_lower_ev",
                                            "gap0_upper_ev")} for g in mr_term_gap.get("gaps", ())]},
        "charge_groups": open_state,
        "candidate_job_count": len(jobs),
        "stage3_pec_reviews": {key: v["status"] for key, v in pec_reviews.items()},
        "stage3_identity_summary": {
            key: {
                "initialization_review": v.get("initialization_review", "UNAVAILABLE"),
                "geometry_continuity_review": v.get("geometry_continuity_review", "UNAVAILABLE"),
                "axial_symmetry_equivalent_comparisons": sum(
                    1 for item in v.get("axial_symmetry_evidence", [])
                    if item.get("status") == "EQUIVALENT"
                ),
                "axial_symmetry_unresolved_comparisons": sum(
                    1 for item in v.get("axial_symmetry_evidence", [])
                    if item.get("status") != "EQUIVALENT"
                ),
                "minimum_scout_status": (v.get("pec") or {}).get("minimum_scout", {}).get("status"),
                "complete_point_coverage": v.get("complete_point_coverage", False),
                "excluded_failed_point_count": len(v.get("excluded_failed_points", [])),
            }
            for key, v in pec_reviews.items()
        },
        "point_request_count": len(requests),
        "completed_point_count": len(completed), "failed_point_count": len(failures),
        "pending_point_count": len(pending),
        "completed_point_ids": completed, "failed_point_ids": failures,
        "failed_point_details": [
            {"request_id": request_id,
             "status": point_result_records[request_id]["status"],
             "error_type": point_result_records[request_id].get("error_type"),
             "error_message": point_result_records[request_id].get("error_message")}
            for request_id in failures
        ],
        "reference_warning_summary": _reference_warning_summary(requests, point_result_records),
        "pending_point_ids": pending, "blocked_jobs": blocked,
        "next_actions": [a.kind.value for a in bridge.adaptive_plan.actions],
        "electronic_ea": None if electronic_ea is None else {
            k: electronic_ea.get(k) for k in (
                "status", "verdict", "sign_at_this_level", "ea_lower_ev", "ea_upper_ev", "ea_central_ev",
                "selected_neutral_job", "selected_anion_job", "reason", "basis", "stage3_purpose")
        } | {"high_level_competition": {
            label: {k: v for k, v in c.items() if k in ("status", "selected_job_id", "lowest_job_id")}
            for label, c in electronic_ea["high_level_competition"].items()}},
        "cbs": None if cbs is None else {
            k: cbs.get(k) for k in ("status", "reason", "ea_cbs_ev", "ea_cbs_lower_ev", "ea_cbs_upper_ev",
                                    "fixed_basis_ea_ev", "competitor_ranking_at_cbs", "verdict",
                                    "ea_cbs_raw_ev", "binding_at_cbs", "binding_reason",
                                    "reference_sensitivity_ev", "multireference_exceeded")}
        | {"diffuse_correction_ev": (cbs.get("cbs") or {}).get("diffuse_correction_ev"),
           "model_sensitivity_ev": (cbs.get("cbs") or {}).get("cbs_model_sensitivity_bound_ev")},
        "nuclear_motion": None if nuclear is None else {
            k: nuclear.get(k) for k in ("status", "reason", "delta_zpe_ev", "delta_zpe_half_width_ev",
                                        "zpe_neutral_ev", "zpe_anion_ev", "anion_vibrational_binding")},
        "core_valence": None if core_valence is None else {
            k: core_valence.get(k) for k in ("status", "reason", "delta_cv_ev", "delta_cv_bound_ev",
                                             "highest_cardinal", "execution_error")},
        "scalar_relativity": None if scalar_relativity is None else {
            k: scalar_relativity.get(k) for k in ("status", "reason", "delta_sr_ev", "delta_sr_bound_ev",
                                                  "highest_cardinal", "execution_error")},
        "post_ccsd_t": None if post_ccsd_t is None else {
            k: post_ccsd_t.get(k) for k in ("status", "reason", "delta_t_ev", "delta_t_bound_ev", "delta_q_ev",
                                            "delta_q_bound_ev", "quadruples_basis", "delta_post_ev", "bound_ev")},
        "spin_orbit": None if spin_orbit is None else {
            k: spin_orbit.get(k) for k in ("status", "reason", "delta_ea_so_ev", "bound_ev")},
        "adiabatic_ea": adiabatic,
        "ground_state_validated": False, "ea_computed": False,
        "state_competition_cleared": False,
        "automatic_pruning_performed": False,
        "validation_metadata_used_in_computation": False,
        "reason": "Point evidence is not a closed state competition, PEC/ZPE/CBS correction budget, or certified EA.",
    }
    _save(state_path, state)
    return state


CONCURRENT_STAGES_ENV = "OPENEA_CONCURRENT_STAGES"


def run_stages(stages: Mapping[str, Callable[[], Any]], *, concurrent: bool) -> dict:
    """Results of independent stage functions, side by side in threads (or in order).
    Every stage finishes; the first exception is re-raised afterwards."""
    if not concurrent:
        return {name: fn() for name, fn in stages.items()}
    from concurrent.futures import ThreadPoolExecutor
    with ThreadPoolExecutor(max_workers=len(stages), thread_name_prefix="stage") as pool:
        futures = {name: pool.submit(fn) for name, fn in stages.items()}
        results, error = {}, None
        for name, future in futures.items():
            try:
                results[name] = future.result()
            except BaseException as exc:  # noqa: BLE001 - re-raised after all stages ended
                error = error or exc
    if error is not None:
        raise error
    return results


def anion_unbound_at_cbs(cbs: Mapping[str, Any] | None) -> bool:
    """CBS showed the anion decisively unbound (continuum anion, or the whole interval below
    -``unbound_decision_margin_ev``): the final verdict is UNBOUND unless an open anion MR-only
    candidate could bind it; later correction layers are not read.  A negative CBS interval
    closer to zero is not decisive (NEED_MORE_EVIDENCE_BINDING): the layers run."""
    return bool(cbs) and cbs.get("status") == "ANION_UNBOUND_AT_CBS"


def mr_labels_to_run(labels: Sequence[str], unbound_at_cbs: bool) -> list[str]:
    """MR-only candidates to compute: all of them, or after an unbound CBS only the anion ones
    (a lower neutral state only makes the EA more negative)."""
    return [label for label in labels if not unbound_at_cbs or str(label).startswith("q=-1")]
