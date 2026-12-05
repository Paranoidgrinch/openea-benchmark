"""Auditable single-point execution for adaptively authorized Stage-3 jobs.

This module is deliberately narrower than a full high-level PEC engine.  It
turns *authorized* jobs emitted by the existing Stage-3 planner into explicit
single-geometry/single-initialization requests and can execute one request with
PySCF.  It does not choose electronic states, prune candidates, fit PECs, pick
ground states, or evaluate an electron affinity.

Scientific invariants
---------------------
* Only explicitly authorized Stage-3 job IDs can become execution requests.
* Every DFT initialization retained by Stage-3 provenance is retained as an
  independent high-level reference check; none is selected arbitrarily.
* A Stage-2 checkpoint is used only as an SCF initial guess.  The high-level
  HF reference is reconverged at each requested geometry.
* Closed-shell references use RHF -> RCCSD(T).
* Open-shell references use ROHF for the SCF state, then an explicitly
  semicanonicalized UHF representation for UCCSD(T).  This is recorded in the
  result because PySCF converts ROHF CC to UCCSD and (T) is sensitive to the
  orbital representation.
* ROHF external stability is never fabricated: PySCF does not currently
  provide that test.  Internal stability is checked.
* Orbital basis assignment may be element-specific through ``request.basis_by_element`` while ``request.basis`` remains the human-readable provenance label.
* Scalar-relativistic execution is explicit through ``settings.scalar_relativistic``; v1 supports `NONE` and spin-free `SFX2C1E` and never conflates this with SOC.
* The CC correlation space is explicit through ``settings.frozen_core``;
  legacy/default execution is all-electron, while frozen-core requests use
  ``valence_frozen_core_orbitals`` (noble-gas core; differs from PySCF's
  ``set_frozen()`` for Li/Be, Na/Mg, K/Ca and Ga-Kr).
* A numerical result is not a production EA, not a ground-state assignment,
  and not permission to prune another state.
* Internal SCF instabilities may be followed (``settings.stability_following_max_steps``):
  the SCF is restarted along PySCF's internal instability direction within the
  *same* RHF/ROHF space until internally stable.  This is the D02 action
  "reoptimize unstable solution"; it never changes the reference type.  The
  followed solution is a new HF reference whose state identity remains subject
  to the downstream Stage-3 identity review.
* An RHF -> UHF external instability is never "repaired" by switching a singlet
  to a spin-contaminated UHF reference.  With
  ``rhf_external_instability_policy="RECORD_AND_CONTINUE"`` the RHF reference is
  kept, the broken-symmetry UHF energy lowering and <S^2> are measured, and an
  explicit reference warning is recorded for the reference-character gate (D03).
"""
from __future__ import annotations

from ..heavy_elements import apply_hamiltonian, mole_basis_kwargs

import os
from dataclasses import asdict, dataclass, replace
from enum import Enum
from math import isfinite
from pathlib import Path
from typing import Any, Callable, Iterable, Mapping, Sequence

from .stage3_naming import checkpoint_artifact_basename
from ..scratch import discard_broken_checkpoint


class PointExecutionStatus(str, Enum):
    COMPLETED = "COMPLETED"
    SCF_NOT_CONVERGED = "SCF_NOT_CONVERGED"
    SCF_UNSTABLE = "SCF_UNSTABLE"
    CCSD_NOT_CONVERGED = "CCSD_NOT_CONVERGED"
    ERROR = "ERROR"


_EXTERNAL_INSTABILITY_POLICIES = frozenset({"FAIL", "RECORD_AND_CONTINUE"})
RHF_EXTERNAL_INSTABILITY_WARNING = "RHF_EXTERNAL_INSTABILITY_RECORDED"
STABILITY_FOLLOWED_WARNING = "INTERNAL_INSTABILITY_FOLLOWED"
SCF_SOSCF_RESCUE_WARNING = "SCF_CONVERGED_BY_SOSCF_RESCUE"
SCF_PROJECTED_SOSCF_WARNING = "SCF_STARTED_FROM_PROJECTED_SEED_ORBITALS_BY_SOSCF"
# SCF start modes.  DIIS: density of the seed checkpoint projected into the new basis.
# PROJECTED_SOSCF: the seed's orbitals projected into a basis that contains the seed
# basis (d-aug from aug at the same cardinal) and second-order SCF from there: it starts
# exactly at the seed energy and cannot leave the branch upwards, where DIIS in a nearly
# linearly dependent diffuse basis jumps between solutions (LiH- d-aug-cc-pV5Z: three
# DIIS runs 13-22 mEh above the aug-cc-pV5Z energy).
SCF_START_MODES = ("DIIS", "PROJECTED_SOSCF")
# Version tag of the SCF rescue; cached SCF failures without it are retried.
# V2: the rescue also runs in every internal-stability following step.
# V3: no rescue on seed-continuous reference branches.
# V4: seed-continuous branches get the level-shift rescue (``_seed_branch_level_shift_rescue``).
SCF_RESCUE_POLICY = "SOSCF_V4"
SCF_LEVEL_SHIFT_RESCUE_WARNING = "SCF_CONVERGED_BY_LEVEL_SHIFT_RESCUE"
SCF_LEVEL_SHIFT_LEFT_BRANCH_WARNING = "SCF_LEVEL_SHIFT_RESCUE_LEFT_SEED_BRANCH"
# Level shift (Eh) of the seed-branch rescue: raises the virtual orbitals during the
# iterations only (PySCF's final check uses the unshifted Fock matrix).
SCF_RESCUE_LEVEL_SHIFT_HARTREE = 0.3
# A rescued seed-branch reference must span the seed's occupied space: smallest cosine of
# the principal angles per spin, the CONTINUOUS threshold of the branch-continuity review.
SEED_BRANCH_MIN_OCCUPIED_OVERLAP = 0.95
# Orbital-gradient threshold of the rescue only.  Second-order SCF can stall at
# a numerical gradient floor (~1e-6 with diffuse bases) while the energy is
# stationary to 1e-13; the energy error is quadratic in the gradient (~1e-12 Eh).
SCF_RESCUE_CONV_TOL_GRAD = 1.0e-5


# DIIS subspace of PySCF CCSD (default 6).  45 % of all CCSD iterations of verify_v1/v2 were in
# runs with > 50 iterations (transition-metal oxides); NiO def2-TZVPPD UCCSD: 49 -> 36 cycles
# with 12 vectors, E_corr within 3e-8 Eh (the conv_tol).  The vectors are T1+T2 sized, small
# against the integrals.  Not a settings field: point fingerprints stay as they are.
CCSD_DIIS_SPACE = 12


@dataclass(frozen=True)
class Stage3ExecutionSettings:
    scf_conv_tol: float = 1.0e-10
    scf_conv_tol_grad: float = 1.0e-7
    scf_max_cycle: int = 100
    cc_conv_tol: float = 1.0e-8
    cc_conv_tol_normt: float = 1.0e-6
    cc_max_cycle: int = 100
    max_memory_mb: int = 12000
    checkpoint_project: bool | None = None
    require_internal_stability: bool = True
    require_rhf_external_stability: bool = True
    run_ccsd_t: bool = True
    frozen_core: bool = False
    scalar_relativistic: str = "NONE"
    verbose: int = 4
    artifact_dir: str | None = None
    stability_following_max_steps: int = 0
    rhf_external_instability_policy: str = "FAIL"
    scf_start: str = "DIIS"

    def __post_init__(self) -> None:
        if self.scf_start not in SCF_START_MODES:
            raise ValueError(f"scf_start must be one of {SCF_START_MODES}")
        if self.stability_following_max_steps < 0:
            raise ValueError("stability_following_max_steps must be non-negative")
        if self.rhf_external_instability_policy not in _EXTERNAL_INSTABILITY_POLICIES:
            raise ValueError(
                "rhf_external_instability_policy must be one of "
                f"{sorted(_EXTERNAL_INSTABILITY_POLICIES)}"
            )
        for name in ("scf_conv_tol", "scf_conv_tol_grad", "cc_conv_tol", "cc_conv_tol_normt"):
            value = float(getattr(self, name))
            if not isfinite(value) or value <= 0.0:
                raise ValueError(f"{name} must be finite and positive")
        if self.scf_max_cycle <= 0 or self.cc_max_cycle <= 0:
            raise ValueError("SCF/CC cycle limits must be positive")
        if self.max_memory_mb <= 0:
            raise ValueError("max_memory_mb must be positive")
        if self.scalar_relativistic not in {"NONE", "SFX2C1E"}:
            raise ValueError(
                "scalar_relativistic must be NONE or SFX2C1E"
            )
        if self.artifact_dir is not None and not str(self.artifact_dir).strip():
            raise ValueError("artifact_dir must be non-empty when supplied")


# Fields added after point caches existed: left out of cache fingerprints while at
# their default, so existing caches stay valid.
_FINGERPRINT_OMITTED_DEFAULTS = {"scf_start": "DIIS"}


def settings_fingerprint(settings: "Stage3ExecutionSettings") -> dict:
    out = asdict(settings)
    for key, default in _FINGERPRINT_OMITTED_DEFAULTS.items():
        if out.get(key) == default:
            out.pop(key)
    return out


# SEED_CONTINUOUS: the reference converged from the seed is kept even when an
# internal instability exists (recorded, never followed), so the branch stays
# continuous.  STABILITY_FOLLOWED: the lower reference reached by following,
# propagated along R from point to point.
SEED_CONTINUOUS_BRANCH = "SEED_CONTINUOUS"
STABILITY_FOLLOWED_BRANCH = "STABILITY_FOLLOWED"
REFERENCE_BRANCHES = (None, SEED_CONTINUOUS_BRANCH, STABILITY_FOLLOWED_BRANCH)
INSTABILITY_NOT_FOLLOWED_WARNING = "INTERNAL_INSTABILITY_RECORDED_SEED_BRANCH_KEPT"


@dataclass(frozen=True)
class Stage3ExecutionRequest:
    request_id: str
    job_id: str
    system: str
    atoms: tuple[str, str]
    charge: int
    spin_2s: int
    component_id: str
    r_angstrom: float
    basis: str
    methods: tuple[str, ...]
    requested_reference: str
    scf_reference: str
    source_link_status: str
    source_root_id: str
    source_checkpoint_path: str
    source_origin_guess: str | None
    grid_index: int
    initialization_index: int
    dft_center_r_angstrom: float
    dft_center_energy_hartree: float
    requires_independent_state_identity_validation: bool
    basis_by_element: Mapping[str, str] | None = None
    authorizes_pruning: bool = False
    # Symmetry block (abelian point group + irrep occupation as (alpha, beta));
    # None keeps the legacy symmetry-free reference.
    point_group: str | None = None
    irrep_nelec: Mapping[str, tuple[int, int]] | None = None
    symmetry_label: str | None = None
    # Reference branch of a job whose ROHF references split into two
    # solutions along R (see REFERENCE_BRANCHES); None = default behaviour.
    reference_branch: str | None = None

    def __post_init__(self) -> None:
        if self.reference_branch not in REFERENCE_BRANCHES:
            raise ValueError(f"unknown reference_branch {self.reference_branch!r}")
        if not self.request_id.strip() or not self.job_id.strip():
            raise ValueError("Execution request requires stable IDs")
        if len(self.atoms) != 2 or any(not str(x).strip() for x in self.atoms):
            raise ValueError("Stage-3 v1 execution currently requires exactly two atoms")
        if self.spin_2s < 0:
            raise ValueError("spin_2s must be non-negative")
        if not isfinite(float(self.r_angstrom)) or self.r_angstrom <= 0.0:
            raise ValueError("Execution geometry must be positive and finite")
        if not self.basis.strip():
            raise ValueError("Execution request requires a basis")
        if self.basis_by_element is not None:
            expected_elements = {str(x) for x in self.atoms}
            provided_elements = {str(x) for x in self.basis_by_element}
            if provided_elements != expected_elements:
                raise ValueError(
                    "basis_by_element must provide exactly the request atoms: "
                    f"expected={sorted(expected_elements)} "
                    f"provided={sorted(provided_elements)}"
                )
            if any(not str(v).strip() for v in self.basis_by_element.values()):
                raise ValueError("basis_by_element contains an empty basis name")
        if "CCSD" not in self.methods:
            raise ValueError("Stage-3 execution requires CCSD")
        if self.requested_reference.upper() != "ROHF":
            raise ValueError("Current Stage-3 contract must request ROHF")
        expected = "RHF" if self.spin_2s == 0 else "ROHF"
        if self.scf_reference != expected:
            raise ValueError(f"spin_2s={self.spin_2s} requires {expected}, not {self.scf_reference}")
        if not self.source_root_id.strip() or not self.source_checkpoint_path.strip():
            raise ValueError("Execution request requires explicit checkpoint provenance")
        if self.authorizes_pruning:
            raise ValueError("Stage-3 execution never authorizes state pruning")
        if (self.irrep_nelec is None) != (self.point_group is None):
            raise ValueError("irrep_nelec and point_group must be given together")
        if self.irrep_nelec is not None:
            na = sum(int(v[0]) for v in self.irrep_nelec.values())
            nb = sum(int(v[1]) for v in self.irrep_nelec.values())
            if na - nb != self.spin_2s:
                raise ValueError("irrep_nelec does not match spin_2s")

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class Stage3PointResult:
    request_id: str
    job_id: str
    status: PointExecutionStatus
    system: str
    charge: int
    spin_2s: int
    component_id: str
    r_angstrom: float
    basis: str
    source_root_id: str
    source_checkpoint_path: str
    scf_reference: str
    cc_reference: str | None
    pyscf_version: str | None
    scf_converged: bool
    scf_energy_hartree: float | None
    s2: float | None
    multiplicity: float | None
    internal_stable: bool | None
    external_stable: bool | None
    external_stability_available: bool
    semicanonicalization: str | None
    cc_class: str | None
    ccsd_converged: bool | None
    ccsd_correlation_hartree: float | None
    ccsd_total_hartree: float | None
    triples_correction_hartree: float | None
    ccsd_t_total_hartree: float | None
    t1_diagnostic: float | None
    t1_diagnostic_definition: str | None
    error_type: str | None
    error_message: str | None
    is_production_ea: bool = False
    ground_state_assigned: bool = False
    authorizes_pruning: bool = False
    high_level_checkpoint_path: str | None = None
    stability_following_steps: int = 0
    stability_following_lowering_hartree: float | None = None
    rhf_external_uhf_lowering_hartree: float | None = None
    rhf_external_uhf_s2: float | None = None
    reference_warnings: tuple[str, ...] = ()
    # Multireference diagnostics of the CCSD amplitudes (None in older records).
    d1_diagnostic: float | None = None
    max_abs_t2_amplitude: float | None = None

    def __post_init__(self) -> None:
        # JSON round-trips deliver lists; keep the record hashable/immutable.
        object.__setattr__(self, "reference_warnings", tuple(self.reference_warnings))

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["status"] = self.status.value
        data["reference_warnings"] = list(self.reference_warnings)
        return data


_ALLOWED_SOURCE_LINKS = {
    "SINGLE_DFT_INITIALIZATION",
    "MULTIPLE_DFT_INITIALIZATIONS",
}


def _manifest_atoms(manifest: Mapping[str, Any], system: str) -> tuple[str, str]:
    systems = manifest.get("systems")
    if not isinstance(systems, Mapping) or system not in systems:
        raise ValueError(f"System absent from manifest: {system}")
    entry = systems[system]
    if not isinstance(entry, Mapping):
        raise TypeError(f"Manifest entry for {system} must be a mapping")
    atoms = tuple(str(x) for x in entry.get("atoms", ()))
    if len(atoms) != 2:
        raise ValueError("Stage-3 v1 execution currently supports diatomics only")
    return atoms[0], atoms[1]


def build_stage3_execution_requests(
    *,
    stage3_plan: Mapping[str, Any],
    manifest: Mapping[str, Any],
    authorized_job_ids: Iterable[str],
) -> tuple[Stage3ExecutionRequest, ...]:
    """Expand authorized Stage-3 jobs into deterministic point requests.

    Authorization is explicit.  This function intentionally refuses to infer
    permission from the mere presence of a job in ``stage3_plan``.
    """
    if bool(stage3_plan.get("automatic_pruning_performed", False)):
        raise ValueError("Refusing Stage-3 plan that reports automatic pruning")

    authorized = tuple(str(x) for x in authorized_job_ids)
    if len(authorized) != len(set(authorized)):
        raise ValueError("Duplicate authorized Stage-3 job IDs")

    jobs = stage3_plan.get("jobs", ())
    if not isinstance(jobs, Sequence):
        raise TypeError("stage3_plan.jobs must be a sequence")

    by_id: dict[str, Mapping[str, Any]] = {}
    for raw in jobs:
        if not isinstance(raw, Mapping):
            raise TypeError("Stage-3 jobs must be mappings")
        job_id = str(raw.get("job_id", ""))
        if not job_id:
            raise ValueError("Stage-3 job missing job_id")
        if job_id in by_id:
            raise ValueError(f"Duplicate Stage-3 job ID: {job_id}")
        by_id[job_id] = raw

    missing = sorted(set(authorized) - set(by_id))
    if missing:
        raise ValueError(f"Authorized jobs absent from Stage-3 plan: {missing}")

    requests: list[Stage3ExecutionRequest] = []

    for job_id in authorized:
        job = by_id[job_id]
        if job.get("execution_status") != "PLANNED_NOT_RUN":
            raise ValueError(f"{job_id}: execution_status is not PLANNED_NOT_RUN")

        system = str(job.get("system", stage3_plan.get("system", "")))
        atoms = _manifest_atoms(manifest, system)
        spin_2s = int(job["spin_2s"])
        requested_reference = str(job.get("reference", ""))
        scf_reference = "RHF" if spin_2s == 0 else "ROHF"
        methods = tuple(str(x) for x in job.get("methods", ()))
        grid = tuple(float(x) for x in job.get("local_grid_angstrom", ()))
        if not grid:
            raise ValueError(f"{job_id}: empty local Stage-3 grid")
        if any((not isfinite(r) or r <= 0.0) for r in grid):
            raise ValueError(f"{job_id}: invalid geometry in local grid")

        source = job.get("source_provenance")
        if not isinstance(source, Mapping):
            raise ValueError(f"{job_id}: missing source_provenance")
        link_status = str(source.get("link_status", ""))
        if link_status not in _ALLOWED_SOURCE_LINKS:
            raise ValueError(f"{job_id}: unresolved checkpoint provenance ({link_status or 'MISSING'})")

        checkpoints = source.get("checkpoint_candidates", ())
        if not isinstance(checkpoints, Sequence) or not checkpoints:
            raise ValueError(f"{job_id}: no checkpoint candidates")

        center_r = float(job["dft_center_r_angstrom"])
        center_e = float(job["dft_center_energy_hartree"])

        for init_index, candidate in enumerate(checkpoints):
            if not isinstance(candidate, Mapping):
                raise TypeError(f"{job_id}: checkpoint candidate must be a mapping")
            root_id = str(candidate.get("root_id", ""))
            checkpoint = str(candidate.get("checkpoint_path", ""))
            if not root_id or not checkpoint:
                raise ValueError(f"{job_id}: checkpoint candidate lacks root/path")
            origin_guess_raw = candidate.get("origin_guess")
            origin_guess = None if origin_guess_raw is None else str(origin_guess_raw)

            for grid_index, r_angstrom in enumerate(grid):
                safe_root = "".join(ch if ch.isalnum() or ch in "-_." else "_" for ch in root_id)
                request_id = f"{job_id}__init{init_index:02d}_{safe_root}__g{grid_index:03d}"
                requests.append(Stage3ExecutionRequest(
                    request_id=request_id,
                    job_id=job_id,
                    system=system,
                    atoms=atoms,
                    charge=int(job["charge"]),
                    spin_2s=spin_2s,
                    component_id=str(job["component_id"]),
                    r_angstrom=r_angstrom,
                    basis=str(job["basis"]),
                    methods=methods,
                    requested_reference=requested_reference,
                    scf_reference=scf_reference,
                    source_link_status=link_status,
                    source_root_id=root_id,
                    source_checkpoint_path=checkpoint,
                    source_origin_guess=origin_guess,
                    grid_index=grid_index,
                    initialization_index=init_index,
                    dft_center_r_angstrom=center_r,
                    dft_center_energy_hartree=center_e,
                    requires_independent_state_identity_validation=bool(
                        job.get("requires_independent_state_identity_validation", True)
                    ),
                    point_group=(job.get("symmetry_block") or {}).get("point_group"),
                    irrep_nelec=(
                        {k: (int(v[0]), int(v[1])) for k, v in job["symmetry_block"]["irrep_nelec"]}
                        if job.get("symmetry_block") else None
                    ),
                    symmetry_label=(job.get("symmetry_block") or {}).get("label"),
                ))

    return tuple(requests)


def _empty_result(request: Stage3ExecutionRequest, status: PointExecutionStatus, **updates: Any) -> Stage3PointResult:
    data: dict[str, Any] = dict(
        request_id=request.request_id,
        job_id=request.job_id,
        status=status,
        system=request.system,
        charge=request.charge,
        spin_2s=request.spin_2s,
        component_id=request.component_id,
        r_angstrom=request.r_angstrom,
        basis=request.basis,
        source_root_id=request.source_root_id,
        source_checkpoint_path=request.source_checkpoint_path,
        scf_reference=request.scf_reference,
        cc_reference=None,
        pyscf_version=None,
        scf_converged=False,
        scf_energy_hartree=None,
        s2=None,
        multiplicity=None,
        internal_stable=None,
        external_stable=None,
        external_stability_available=(request.scf_reference == "RHF"),
        semicanonicalization=None,
        cc_class=None,
        ccsd_converged=None,
        ccsd_correlation_hartree=None,
        ccsd_total_hartree=None,
        triples_correction_hartree=None,
        ccsd_t_total_hartree=None,
        t1_diagnostic=None,
        t1_diagnostic_definition=None,
        error_type=None,
        error_message=None,
    )
    data.update(updates)
    return Stage3PointResult(**data)


def _broken_symmetry_uhf_probe(
    rhf: Any,
    mo_external: Any,
    settings: Stage3ExecutionSettings,
) -> tuple[float | None, float | None]:
    """Return (E_RHF - E_UHF, <S^2>_UHF) along the RHF->UHF instability.

    Diagnostic only: the UHF solution is never used as a correlated reference
    and is not written to the high-level checkpoint.
    """
    from pyscf import scf

    uhf = scf.UHF(rhf.mol)
    if settings.scalar_relativistic == "SFX2C1E":
        uhf = uhf.sfx2c1e()
    uhf = apply_hamiltonian(uhf)
    uhf.conv_tol = settings.scf_conv_tol
    uhf.conv_tol_grad = settings.scf_conv_tol_grad
    uhf.max_cycle = settings.scf_max_cycle
    uhf.max_memory = settings.max_memory_mb
    uhf.chkfile = None
    occ = (rhf.mo_occ > 0, rhf.mo_occ > 1)
    uhf.kernel(dm0=uhf.make_rdm1(mo_external, occ))
    for _ in range(max(1, settings.stability_following_max_steps)):
        mo_u, _, stable_u, _ = uhf.stability(internal=True, external=False, return_status=True)
        if stable_u and uhf.converged:
            break
        uhf.kernel(dm0=uhf.make_rdm1(mo_u, uhf.mo_occ))
    if not uhf.converged:
        return None, None
    return float(rhf.e_tot) - float(uhf.e_tot), float(uhf.spin_square()[0])


def _scf_kernel_with_rescue(mf: Any, dm0: Any, settings: Stage3ExecutionSettings,
                            allow_rescue: bool = True) -> bool:
    """Run the SCF from dm0; return True when the SOSCF rescue converged it.

    SCF rescue: a stalled DIIS run is continued by second-order SCF (same
    occupations and symmetry block) from its last orbitals.  PySCF returns
    canonicalized orbitals, which are copied back onto the DIIS object.
    """
    mf.kernel(dm0=dm0)
    if mf.converged or not allow_rescue:
        return False
    soscf = mf.newton()
    soscf.max_cycle = settings.scf_max_cycle
    soscf.conv_tol_grad = max(settings.scf_conv_tol_grad, SCF_RESCUE_CONV_TOL_GRAD)
    soscf.kernel(mf.mo_coeff, mf.mo_occ)
    if not soscf.converged:
        return False
    mf.mo_coeff, mf.mo_occ, mf.mo_energy = soscf.mo_coeff, soscf.mo_occ, soscf.mo_energy
    mf.e_tot, mf.converged = soscf.e_tot, True
    return True


def seed_occupied_overlap(mf: Any, mol: Any, checkpoint: str) -> float | None:
    """Smallest cosine of the principal angles between the occupied orbitals of ``mf`` and
    those of the (restricted) seed checkpoint projected into ``mol``'s basis, over both spins
    (alpha: occupation > 0.5, beta: > 1.5).  None for an unrestricted seed."""
    import numpy as np
    from pyscf import scf
    from pyscf.lib import chkfile
    seed = chkfile.load(checkpoint, "scf")
    mo0, occ0 = np.asarray(seed["mo_coeff"]), np.asarray(seed["mo_occ"])
    if mo0.ndim != 2 or occ0.ndim != 1:
        return None
    proj = scf.addons.project_mo_nr2nr(chkfile.load_mol(checkpoint), mo0, mol)
    s = mol.intor_symmetric("int1e_ovlp")
    mo, occ = np.asarray(mf.mo_coeff), np.asarray(mf.mo_occ)
    worst = 1.0
    for threshold in (0.5, 1.5):
        a, b = proj[:, occ0 > threshold], mo[:, occ > threshold]
        if a.shape[1] != b.shape[1]:
            return 0.0
        if not a.shape[1]:
            continue
        w, v = np.linalg.eigh(a.T @ s @ a)   # orthonormalize the projected seed orbitals
        a = a @ (v / np.sqrt(w)) @ v.T
        worst = min(worst, float(np.linalg.svd(a.T @ s @ b, compute_uv=False).min()))
    return worst


def _seed_branch_level_shift_rescue(mf: Any, mol: Any, dm0: Any, checkpoint: str) -> tuple[bool, float | None]:
    """Rescue of a seed-continuous reference: DIIS again from the seed density with a level shift.

    The shift keeps occupied and virtual orbitals apart while the iteration runs, so it stays
    near its start instead of oscillating; the converged orbitals are a stationary point of the
    unshifted energy.  CrS- 6Sigma+ aug-cc-pV5Z from def2-TZVPPD (2026-12-01): DIIS not converged
    in 100 cycles, shifted DIIS 28 cycles, energy equal to projected SOSCF to 1e-8 Eh, occupied
    overlap with the seed 0.999 (verify_v2 CrO-, MnO-, MoO- anion CBS points failed by DIIS
    twice).  Unlike SOSCF it does not follow a negative Hessian direction off a saddle point,
    and a result outside the seed's occupied space (another branch) is not used: returns
    (converged on the seed branch, overlap)."""
    mf.level_shift = SCF_RESCUE_LEVEL_SHIFT_HARTREE
    try:
        mf.kernel(dm0=dm0)
    finally:
        mf.level_shift = 0.0
    if not mf.converged:
        return False, None
    overlap = seed_occupied_overlap(mf, mol, checkpoint)
    if overlap is not None and overlap < SEED_BRANCH_MIN_OCCUPIED_OVERLAP:
        mf.converged = False
        return False, overlap
    return True, overlap


# Level shift (Eh, per electron of the occupation) that keeps the projected occupied orbitals
# below every other orbital when the orbital set of the larger basis is completed.
PROJECTED_OCCUPIED_SHIFT_HARTREE = 100.0


def complete_projected_orbitals(mf: Any, mo: Any, mo_occ: Any) -> tuple[Any, Any]:
    """Full orbital set of ``mf``'s basis whose occupied orbitals span the projected ones.

    Orbitals projected from a smaller basis span only that basis.  Second-order SCF rotates
    within the orbitals it is given, so started from them alone it never uses the functions
    the larger basis adds: every d-aug point rescued this way (verify_v1/v2, 13 anions) came
    out identical to its aug point to 1e-12 Eh, and the diffuse correction lost the anion
    part.  Here the projected occupied orbitals are kept (pinned by a level shift per
    occupation) and the virtual space is the rest of the new basis, taken from the Fock
    matrix of the projected density; ``mf.eig`` keeps the orbitals symmetry-adapted and
    ``mf.get_occ`` applies the irrep occupation of ``mf``."""
    import numpy as np
    occ = np.asarray(mo_occ, dtype=float)
    s = mf.get_ovlp()
    fock = np.asarray(mf.get_fock(dm=mf.make_rdm1(mo, occ)))
    for value in sorted({float(x) for x in occ if x > 0.0}):
        sc = s @ mo[:, occ == value]
        fock = fock - PROJECTED_OCCUPIED_SHIFT_HARTREE * value * (sc @ sc.T)
    energy, coeff = mf.eig(fock, s)
    return coeff, mf.get_occ(energy, coeff)


def _projected_soscf(mf: Any, mol: Any, checkpoint: str, settings: Stage3ExecutionSettings) -> None:
    """Second-order SCF from the checkpoint's orbitals projected into ``mol``'s basis, in the
    complete orbital space of that basis (``complete_projected_orbitals``)."""
    from pyscf import scf
    from pyscf.lib import chkfile
    mol0 = chkfile.load_mol(checkpoint)
    seed = chkfile.load(checkpoint, "scf")
    mo = seed["mo_coeff"]
    if getattr(mo, "ndim", 2) != 2:  # Stage-3 references are RHF/ROHF
        raise ValueError("projected SOSCF start needs a restricted (RHF/ROHF) seed checkpoint")
    mo, occ = complete_projected_orbitals(mf, scf.addons.project_mo_nr2nr(mol0, mo, mol), seed["mo_occ"])
    soscf = mf.newton()
    soscf.max_cycle = settings.scf_max_cycle
    soscf.conv_tol = settings.scf_conv_tol
    soscf.conv_tol_grad = max(settings.scf_conv_tol_grad, SCF_RESCUE_CONV_TOL_GRAD)
    soscf.kernel(mo, occ)
    mf.mo_coeff, mf.mo_occ, mf.mo_energy = soscf.mo_coeff, soscf.mo_occ, soscf.mo_energy
    mf.e_tot, mf.converged = soscf.e_tot, bool(soscf.converged)


# Threads of a small point.  PySCF CCSD(T) does not get faster beyond ~4 threads for
# ~100 basis functions (PO aug-cc-pVTZ, 96 functions: 34 s at 4 threads, 39 s at 10; with TBLIS
# 10 s / 9 s for CCSD) and still gains up to 10 at aug-cc-pVQZ (164: CCSD 95 -> 66 s with TBLIS),
# while 20 threads make (T) 3-4x slower (hyperthreads).  Small points therefore take fewer
# threads and leave the cores to further points (the CPU gate measures the cores really busy).
SMALL_POINT_NAO_ENV, SMALL_POINT_THREADS_ENV = "OPENEA_SMALL_POINT_NAO", "OPENEA_SMALL_POINT_THREADS"
SMALL_POINT_NAO, SMALL_POINT_THREADS = 120, 4


def point_threads(nao: int, default: int) -> int:
    limit = int(os.environ.get(SMALL_POINT_NAO_ENV, SMALL_POINT_NAO))
    small = int(os.environ.get(SMALL_POINT_THREADS_ENV, SMALL_POINT_THREADS))
    return min(default, small) if nao <= limit else default


def _run_stage3_point_pyscf(
    request: Stage3ExecutionRequest,
    settings: Stage3ExecutionSettings,
) -> Stage3PointResult:
    """Execute one authorized request with PySCF under its own memory budget
    (``point_memory_budget_mb``), reserved at the memory gate while it runs; a small point
    runs with ``point_threads`` threads."""
    from pyscf import gto, lib
    from ..compute_threads import set_compute_threads
    from ..point_pool import core_slot
    budget = point_memory_budget_mb(request, settings)
    default = lib.num_threads()
    try:
        probe = gto.M(atom=[(request.atoms[0], (0.0, 0.0, 0.0)), (request.atoms[1], (0.0, 0.0, 1.0))],
                      **mole_basis_kwargs(request.atoms, dict(request.basis_by_element)
                                          if request.basis_by_element is not None else request.basis),
                      charge=request.charge, spin=request.spin_2s, verbose=0, dump_input=False)
        threads = point_threads(probe.nao_nr(), default)
    except Exception:  # noqa: BLE001 - the point itself reports the problem
        threads = default
    if threads != default:
        set_compute_threads(threads)
    try:
        with core_slot(reserve_mb=budget * GATE_OVERSHOOT):
            return _run_stage3_point_pyscf_body(request, replace(settings, max_memory_mb=budget))
    finally:
        if threads != default:
            set_compute_threads(default)


def _run_stage3_point_pyscf_body(
    request: Stage3ExecutionRequest,
    settings: Stage3ExecutionSettings,
) -> Stage3PointResult:
    """Execute one authorized request with PySCF; imported lazily for testability."""
    import pyscf
    from pyscf import cc, gto, scf

    checkpoint = Path(request.source_checkpoint_path)
    if not checkpoint.is_file():
        return _empty_result(
            request,
            PointExecutionStatus.ERROR,
            pyscf_version=getattr(pyscf, "__version__", None),
            error_type="CheckpointNotFound",
            error_message=str(checkpoint),
        )

    atom_spec = [
        (request.atoms[0], (0.0, 0.0, 0.0)),
        (request.atoms[1], (0.0, 0.0, float(request.r_angstrom))),
    ]
    mol = gto.M(
        atom=atom_spec,
        **mole_basis_kwargs(request.atoms, (
            dict(request.basis_by_element)
            if request.basis_by_element is not None
            else request.basis
        )),
        charge=request.charge,
        spin=request.spin_2s,
        unit="Angstrom",
        symmetry=request.point_group if request.point_group else False,
        verbose=settings.verbose,
        max_memory=settings.max_memory_mb,
        # Otherwise PySCF copies the calling script's full source into the log.
        dump_input=False,
    )

    if request.scf_reference == "RHF":
        mf = scf.RHF(mol)
        dm0 = scf.hf.init_guess_by_chkfile(
            mol, request.source_checkpoint_path, project=settings.checkpoint_project
        )
    else:
        mf = scf.ROHF(mol)
        dm0 = scf.rohf.init_guess_by_chkfile(
            mol, request.source_checkpoint_path, project=settings.checkpoint_project
        )

    if request.irrep_nelec is not None:
        # Same symmetry block as the scout: the electronic state label is fixed
        # by the irrep occupation, not inferred afterwards.
        occ = {k: (int(v[0]), int(v[1])) for k, v in request.irrep_nelec.items()}
        if sum(a + b for a, b in occ.values()) < mol.nelectron:
            # occupation from the ECP chain, all-electron member of the ECP
            # correction: the ECP core comes on top in each irrep
            from ..heavy_elements import implicit_core_irrep_nelec
            for k, c in implicit_core_irrep_nelec(mol).items():
                a, b = occ.get(k, (0, 0))
                occ[k] = (a + c // 2, b + c // 2)
        mf.irrep_nelec = occ if request.scf_reference == "ROHF" else {k: a + b for k, (a, b) in occ.items()}

    if settings.scalar_relativistic == "SFX2C1E":
        # Spin-free one-electron X2C.  PySCF propagates the transformed
        # Hamiltonian into post-SCF methods built from this mean-field object.
        mf = mf.sfx2c1e()
    mf = apply_hamiltonian(mf)  # X2C-route elements: sfX2C is the model Hamiltonian

    high_level_checkpoint: Path | None = None
    if settings.artifact_dir is not None:
        artifact_dir = Path(settings.artifact_dir)
        artifact_dir.mkdir(parents=True, exist_ok=True)
        high_level_checkpoint = artifact_dir / checkpoint_artifact_basename(
            request.request_id
        )
        discard_broken_checkpoint(high_level_checkpoint)
        mf.chkfile = str(high_level_checkpoint)

    mf.conv_tol = settings.scf_conv_tol
    mf.conv_tol_grad = settings.scf_conv_tol_grad
    mf.max_cycle = settings.scf_max_cycle
    mf.max_memory = settings.max_memory_mb
    seed_branch = request.reference_branch == SEED_CONTINUOUS_BRANCH
    # A seed-continuous reference is kept even when it is an internal saddle
    # point; a second-order minimizer would leave it for the lower branch
    # (AlO X2Sigma+ refS beyond 1.69 A: SOSCF landed 14 mEh lower, on refF).
    # Such a point stays SCF_NOT_CONVERGED: the branch has ended there.
    from ..point_timing import phase
    with phase("scf"):
        projected_start = settings.scf_start == "PROJECTED_SOSCF"
        if projected_start:
            _projected_soscf(mf, mol, request.source_checkpoint_path, settings)
            scf_rescued = False
        else:
            scf_rescued = _scf_kernel_with_rescue(mf, dm0, settings, allow_rescue=not seed_branch)
        shift_rescue = None
        if seed_branch and not projected_start and not mf.converged:
            shift_rescue = _seed_branch_level_shift_rescue(mf, mol, dm0, request.source_checkpoint_path)
    start_energy = float(mf.e_tot) if mf.e_tot is not None else None

    # D02: optionally follow internal instabilities within the same reference
    # space.  A non-converged start is also analyzed when following is enabled,
    # because a saddle point frequently stalls DIIS.
    following_steps = 0
    internal_stable: bool | None = None
    max_following = 0 if seed_branch else settings.stability_following_max_steps
    with phase("stability"):
        if mf.converged or max_following > 0:
            mo_i, _, stable_i, _ = mf.stability(internal=True, external=False, return_status=True)
            internal_stable = bool(stable_i)
            while (
                following_steps < max_following
                and not (internal_stable and mf.converged)
            ):
                # Each following step gets the same rescue: plain DIIS from the
                # rotated orbitals can wander off in diffuse bases (NO- 3Sigma-
                # def2-QZVPPD ended 40 mEh above the stable solution).
                scf_rescued = _scf_kernel_with_rescue(
                    mf, mf.make_rdm1(mo_i, mf.mo_occ), settings
                ) or scf_rescued
                following_steps += 1
                mo_i, _, stable_i, _ = mf.stability(internal=True, external=False, return_status=True)
                internal_stable = bool(stable_i)

    try:
        s2, multiplicity = mf.spin_square()
        s2 = float(s2)
        multiplicity = float(multiplicity)
    except Exception:
        s2 = multiplicity = None

    warnings: list[str] = []
    following_lowering = None
    if scf_rescued:
        warnings.append(SCF_SOSCF_RESCUE_WARNING)
    if shift_rescue is not None:
        warnings.append(SCF_LEVEL_SHIFT_RESCUE_WARNING if shift_rescue[0] else SCF_LEVEL_SHIFT_LEFT_BRANCH_WARNING
                        if shift_rescue[1] is not None else "SCF_LEVEL_SHIFT_RESCUE_NOT_CONVERGED")
    if projected_start:
        warnings.append(SCF_PROJECTED_SOSCF_WARNING)
    if following_steps:
        if start_energy is not None and mf.e_tot is not None:
            following_lowering = start_energy - float(mf.e_tot)
        warnings.append(STABILITY_FOLLOWED_WARNING)

    common = dict(
        pyscf_version=getattr(pyscf, "__version__", None),
        scf_converged=bool(mf.converged),
        scf_energy_hartree=float(mf.e_tot) if mf.e_tot is not None else None,
        s2=s2,
        multiplicity=multiplicity,
        high_level_checkpoint_path=(
            str(high_level_checkpoint)
            if high_level_checkpoint is not None and high_level_checkpoint.is_file()
            else None
        ),
        stability_following_steps=following_steps,
        stability_following_lowering_hartree=following_lowering,
        reference_warnings=tuple(warnings),
    )

    if not mf.converged:
        return _empty_result(request, PointExecutionStatus.SCF_NOT_CONVERGED, **common)

    # Stability is deliberately checked on the actual high-level HF reference.
    # ROHF external stability is not available in PySCF and remains explicit None.
    external_available = request.scf_reference == "RHF" and bool(settings.require_rhf_external_stability)
    external_stable = None
    mo_e = None
    if external_available:
        with phase("stability"):
            _, mo_e, _, stable_e = mf.stability(internal=False, external=True, return_status=True)
        external_stable = bool(stable_e)

    common.update(
        internal_stable=internal_stable,
        external_stability_available=external_available,
        external_stable=external_stable,
    )

    if seed_branch and internal_stable is False:
        warnings.append(INSTABILITY_NOT_FOLLOWED_WARNING)
        common.update(reference_warnings=tuple(warnings))
    elif settings.require_internal_stability and not internal_stable:
        return _empty_result(request, PointExecutionStatus.SCF_UNSTABLE, **common)
    if external_stable is False:
        if settings.rhf_external_instability_policy == "FAIL":
            return _empty_result(request, PointExecutionStatus.SCF_UNSTABLE, **common)
        # Quantify, never hide: broken-symmetry UHF lowering and <S^2> are the
        # magnitude evidence D03 needs.  The correlated reference stays RHF.
        uhf_lowering, uhf_s2 = _broken_symmetry_uhf_probe(mf, mo_e, settings)
        warnings.append(RHF_EXTERNAL_INSTABILITY_WARNING)
        common.update(
            rhf_external_uhf_lowering_hartree=uhf_lowering,
            rhf_external_uhf_s2=uhf_s2,
            reference_warnings=tuple(warnings),
        )

    if request.scf_reference == "ROHF":
        # PySCF converts ROHF CCSD to UCCSD.  Canonicalize alpha/beta occupied
        # and virtual spaces explicitly first so the non-iterative triples
        # correction is not evaluated on a non-semicanonical representation.
        cc_mf = mf.to_uhf()
        mo_energy, mo_coeff = cc_mf.canonicalize(cc_mf.mo_coeff, cc_mf.mo_occ)
        cc_mf.mo_energy = mo_energy
        cc_mf.mo_coeff = mo_coeff
        cc_reference = "SEMICANONICAL_UHF_FROM_ROHF"
        semicanonicalization = "UHF_OCCUPIED_VIRTUAL_CANONICALIZATION"
    else:
        cc_mf = mf
        cc_reference = "RHF"
        semicanonicalization = "RHF_CANONICAL_REFERENCE"

    mycc = cc.CCSD(cc_mf)
    # Correlation space must be explicit. PySCF correlates all electrons
    # when frozen is None; frozen-core uses the valence rule below, not
    # PySCF's set_frozen() (which keeps the n-1 shell of Li-Ca correlated).
    if settings.frozen_core:
        mycc.frozen = valence_frozen_core_orbitals(mol)
    else:
        from ..heavy_elements import implicit_core_orbitals
        if implicit_core_orbitals(mol):  # all-electron heavy atom: its ECP core stays frozen
            mycc.frozen = implicit_core_orbitals(mol)
    mycc.conv_tol = settings.cc_conv_tol
    mycc.conv_tol_normt = settings.cc_conv_tol_normt
    mycc.max_cycle = settings.cc_max_cycle
    mycc.max_memory = settings.max_memory_mb
    mycc.diis_space = CCSD_DIIS_SPACE

    want_triples = bool(settings.run_ccsd_t and "CCSD(T)" in request.methods)
    symcc_result = _symcc_point(cc_mf, mycc, settings, want_triples, release_eri=(mf, cc_mf))
    if symcc_result is not None and not symcc_result.converged:
        # symcc's Jacobi + DIIS did not converge: the PySCF solver runs instead (no shifted retry:
        # it found a spurious root for verify_v1 NiO, see symcc_engine)
        warnings.append(SYMCC_FALLBACK_WARNING)
        common.update(reference_warnings=tuple(warnings))
        symcc_result = None
    if symcc_result is not None:
        # same reference, frozen core and Fock matrix on irrep blocks (``symcc_engine``)
        from ..symcc_engine import ENGINE_LABEL
        ecorr = symcc_result.correlation
        ccsd_converged = symcc_result.converged
        ccsd_total = float(cc_mf.e_tot) + ecorr
        if cc_reference == "RHF":      # spatial amplitudes, PySCF's RCCSD diagnostics
            from types import SimpleNamespace

            from pyscf.cc import ccsd as _rccsd
            t1, t2 = symcc_result.t1[0], symcc_result.t2[1]
            diag_cc = SimpleNamespace(get_t1_diagnostic=_rccsd.get_t1_diagnostic,
                                      get_d1_diagnostic=_rccsd.get_d1_diagnostic)
        else:
            t1, t2, diag_cc = symcc_result.t1, symcc_result.t2, None
        cc_class = ENGINE_LABEL
    else:
        from ..point_timing import phase
        # Reuse the same transformed integrals for CCSD and (T).
        with phase("cc_integrals"):
            eris = _ccsd_eris_within_memory(mycc)
        with phase("ccsd"):
            ecorr, t1, t2 = mycc.kernel(eris=eris)
        ccsd_converged = bool(mycc.converged)
        ccsd_total = float(mycc.e_tot) if mycc.e_tot is not None else None
        diag_cc = mycc
        cc_class = type(mycc).__name__

    t1_diagnostic, t1_definition, d1_diagnostic, max_t2 = _amplitude_diagnostics(diag_cc, t1, t2)

    common.update(
        cc_reference=cc_reference,
        semicanonicalization=semicanonicalization,
        cc_class=cc_class,
        ccsd_converged=ccsd_converged,
        ccsd_correlation_hartree=float(ecorr),
        ccsd_total_hartree=ccsd_total,
        t1_diagnostic=t1_diagnostic,
        t1_diagnostic_definition=t1_definition,
        d1_diagnostic=d1_diagnostic,
        max_abs_t2_amplitude=max_t2,
    )

    if not ccsd_converged:
        return _empty_result(request, PointExecutionStatus.CCSD_NOT_CONVERGED, **common)

    triples = None
    ccsd_t_total = None
    if want_triples:
        if symcc_result is not None:
            triples = symcc_result.triples
        else:
            from ..point_timing import phase
            with phase("triples"):
                triples = float(mycc.ccsd_t(t1=t1, t2=t2, eris=eris))
        if ccsd_total is not None:
            ccsd_t_total = ccsd_total + triples

    common.update(
        triples_correction_hartree=triples,
        ccsd_t_total_hartree=ccsd_t_total,
    )
    return _empty_result(request, PointExecutionStatus.COMPLETED, **common)


SYMCC_FALLBACK_WARNING = "SYMCC_CCSD_NOT_CONVERGED_PYSCF_SOLVER_USED"


def _symcc_point(cc_mf: Any, mycc: Any, settings: "Stage3ExecutionSettings", want_triples: bool,
                 release_eri: tuple = ()):
    """CCSD(T) on irrep blocks when OPENEA_CC_ENGINE=SYMCC (``symcc_engine``), else None (the
    PySCF path runs).  Also None when the reference orbitals carry no clean irrep label
    (symmetry broken by the SCF): the PySCF path then runs as before."""
    import numpy as np

    from ..symcc_engine import cc_engine, symcc_ccsd_t
    if cc_engine() != "SYMCC":
        return None
    frozen = mycc.frozen or 0
    if not isinstance(frozen, (int, np.integer)):
        return None                    # explicit orbital lists are a PySCF-only feature here
    had_eri = [obj for obj in release_eri if getattr(obj, "_eri", None) is not None]
    try:
        result = symcc_ccsd_t(cc_mf, int(frozen), conv=settings.cc_conv_tol, max_cycle=settings.cc_max_cycle,
                              diis_size=CCSD_DIIS_SPACE, with_t=want_triples, release_eri=release_eri)
    except ValueError as exc:          # label_orb_symm: orbital not symmetry adapted
        if "symmetry" not in str(exc).lower() and "irrep" not in str(exc).lower():
            raise
        result = None
    if (result is None or not result.converged) and had_eri and getattr(had_eri[0], "_eri", None) is None:
        # the PySCF solver takes over: its blockwise integrals need the SCF's in-core AO integrals back
        eri = had_eri[0].mol.intor("int2e", aosym="s8")
        for obj in had_eri:
            obj._eri = eri
    return result


def _valence_core_orbitals(z: int) -> int | None:
    """Spatial core orbitals of the conventional valence frozen core, or None.

    Previous noble-gas core for H-Ca and Ga-Kr, plus the filled 3d shell for
    Ga-Kr (standard cc-pVxZ frozen core).  PySCF's chemcore table agrees from B
    to Ar but freezes only the n-2 shell for Li/Be, Na/Mg and K/Ca, which leaves
    e.g. Mg 2s2p correlated in a basis without core-correlating functions (the
    MgH frozen-core CBS energies then jump erratically with the cardinal number).
    3d transition metals Sc-Zn: [Ar] (3d4s correlated; 3s3p correlation needs
    core-correlating cc-pwCVxZ functions and belongs to the core-valence layer, while
    PySCF's table freezes only [Ne]).  Beyond Kr: ``heavy_elements.valence_core_orbitals``
    (all-electron count; ``valence_frozen_core_orbitals`` subtracts the ECP core).
    """
    if z <= 2:
        return 0
    if z <= 10:
        return 1
    if z <= 18:
        return 5
    if z <= 30:
        return 9
    if 31 <= z <= 36:
        return 14
    from ..heavy_elements import valence_core_orbitals
    return valence_core_orbitals(z)


def valence_frozen_core_orbitals(mol: Any) -> int:
    """Number of frozen spatial orbitals for a valence frozen-core CC calculation."""
    from pyscf.data import elements
    core = 0
    for atom in range(mol.natm):
        z = int(elements.charge(mol.atom_symbol(atom)))
        ncore_ecp = (z - int(mol.atom_charge(atom))) // 2
        n = _valence_core_orbitals(z)
        n = elements.chemcore_atm[z] if n is None else n
        core += max(0, n - ncore_ecp)
    return core


def uccsd_incore_memory_mb(nmo: int, nao: int) -> float:
    """Memory of PySCF's in-core UCCSD integrals: eri_aa, eri_bb, eri_ab as full
    nmo^4 arrays plus their sliced copies (~1 more), plus the AO integrals of the SCF."""
    nao_pair = nao * (nao + 1) // 2
    return (4 * nmo**4 + nao_pair**2) * 8 / 1e6


# PySCF memory of one CC point (user decision 2026-10-20): a point gets what its basis
# needs, at most the cap; integrals beyond it go out of core / AO-direct to scratch, so
# a large point runs (somewhat slower) instead of waiting for free RAM.  The memory gate
# reserves the same budget plus PySCF's overshoot instead of a run-wide 48 GB.
POINT_MEMORY_CAP_ENV = "OPENEA_POINT_MEMORY_CAP_MB"
DEFAULT_POINT_MEMORY_CAP_MB = 16000
POINT_MEMORY_FLOOR_MB = 2000
GATE_OVERSHOOT = 1.25
# A point that needs more than the cap gets up to the stage's own limit when its reservation
# takes at most this share of what the memory gate could admit now (verify_v1 end phase,
# 2026-10-28: ten serial 5Z/CV CCSD points ran out of core at 16 GB, ~1.7 h per cycle on
# GPFS, while 357 GB were free).  Several large starts at once leave room for each other.
POINT_MEMORY_HEADROOM_SHARE = 0.5
POINT_MEMORY_ADAPTIVE_ENV = "OPENEA_POINT_MEMORY_ADAPTIVE"


GROUP_ORDER = {"D2h": 8, "C2v": 4, "C2h": 4, "D2": 4, "Cs": 2, "Ci": 2, "C2": 2, "C1": 1}


def point_memory_cap_mb() -> int:
    import os
    return int(os.environ.get(POINT_MEMORY_CAP_ENV, DEFAULT_POINT_MEMORY_CAP_MB))


def cc_point_memory_need_mb(nao: int, ncorr_occ: int, open_shell: bool) -> float:
    """In-core peak of a PySCF SCF + CCSD(T) point (nmo = nao): the larger of the SCF's
    8-fold AO integrals and the CC integrals, plus amplitude copies (t2, residual,
    intermediates) and the interpreter baseline."""
    from ..uccsd_eris import blockwise_peak_mb
    nao_pair = nao * (nao + 1) // 2
    scf_mb = nao_pair * (nao_pair + 1) / 2 * 8 / 1e6
    # open shell: blockwise UCCSD integrals (``_ccsd_eris_within_memory``), occupied counts
    # of both spins bounded by ncorr_occ
    cc_mb = (blockwise_peak_mb(nao, ncorr_occ, ncorr_occ, nao - ncorr_occ, nao - ncorr_occ) if open_shell
             else (nao ** 4 / 4 + nao_pair ** 2) * 8 / 1e6)
    nvir = max(0, nao - ncorr_occ)
    amp_mb = 8 * (3 if open_shell else 1) * (ncorr_occ * nvir) ** 2 * 8 / 1e6
    return max(scf_mb, cc_mb) + amp_mb + POINT_MEMORY_FLOOR_MB


def point_memory_budget_mb(request: "Stage3ExecutionRequest", settings: "Stage3ExecutionSettings") -> int:
    """PySCF ``max_memory`` of this point: its estimated need, at most the stage's
    ``max_memory_mb`` and the cap.  Unknown size (molecule cannot be built): the limit."""
    from pyscf import gto
    limit = min(int(settings.max_memory_mb), point_memory_cap_mb())
    try:
        mol = gto.M(atom=[(request.atoms[0], (0.0, 0.0, 0.0)), (request.atoms[1], (0.0, 0.0, 1.0))],
                    **mole_basis_kwargs(request.atoms, dict(request.basis_by_element)
                                        if request.basis_by_element is not None else request.basis),
                    charge=request.charge, spin=request.spin_2s, verbose=0, dump_input=False)
    except Exception:  # noqa: BLE001 - the point itself reports the problem
        return limit
    ncorr = max(mol.nelec) - (valence_frozen_core_orbitals(mol) if settings.frozen_core else 0)
    from ..symcc_engine import cc_engine, symcc_point_memory_mb
    if cc_engine() == "SYMCC":       # irrep-blocked CC: 1/4 (C2v) or 1/8 (D2h) of the dense arrays
        need = symcc_point_memory_mb(mol.nao_nr(), ncorr, GROUP_ORDER.get(str(request.point_group), 1)) \
            + POINT_MEMORY_FLOOR_MB
    else:
        need = cc_point_memory_need_mb(mol.nao_nr(), ncorr, request.spin_2s > 0 or request.scf_reference != "RHF")
    budget = int(min(limit, max(POINT_MEMORY_FLOOR_MB, need)))
    raised = int(min(int(settings.max_memory_mb), need))
    if raised > budget and os.environ.get(POINT_MEMORY_ADAPTIVE_ENV, "1") != "0":
        from ..point_pool import memory_headroom_mb
        headroom = memory_headroom_mb()
        if headroom is not None and raised * GATE_OVERSHOOT <= POINT_MEMORY_HEADROOM_SHARE * headroom:
            return raised
    return budget


def _ccsd_eris_within_memory(mycc: Any) -> Any:
    """``mycc.ao2mo()``, but UCCSD goes out-of-core when its real in-core need exceeds max_memory.

    PySCF's UCCSD.ao2mo estimates one nmo^4 array but builds three; at aug-cc-pV5Z
    (C2, nmo ~250) that is ~150 GB under a 48 GB max_memory and ran the server out
    of memory (2026-10-12).  Out of core, the vvvv blocks would take ~100 GB of disk
    per d-aug-cc-pV5Z point (the scratch then exceeded the disk quota), so the
    particle-particle ladder is contracted AO-direct instead (``direct``): only the
    small o/v blocks go to disk.  Same energies either way.
    """
    from pyscf import lib
    from pyscf.cc import uccsd

    if isinstance(mycc, uccsd.UCCSD):
        from ..uccsd_eris import blockwise_peak_mb, make_eris_blockwise
        nmo = max(mycc.get_nmo())
        nao = mycc.mo_coeff[0].shape[0]
        (nocca, noccb), (nmoa, nmob) = mycc.nocc, mycc.nmo
        current = lib.current_memory()[0]
        # Same arrays as PySCF's in-core path, built block by block (uccsd_eris.py):
        # PO aug-cc-pVQZ peak 5.6 GB instead of 30 GB, so aug-cc-pV5Z points stay in core.
        if (getattr(mycc._scf, "_eri", None) is not None
                and blockwise_peak_mb(nao, nocca, noccb, nmoa - nocca, nmob - noccb) + current < mycc.max_memory):
            return make_eris_blockwise(mycc)
        if uccsd_incore_memory_mb(nmo, nao) + current >= mycc.max_memory:
            mycc.direct = True
            return uccsd._make_eris_outcore(mycc, mycc.mo_coeff)
    return mycc.ao2mo()


def _amplitude_diagnostics(mycc: Any, t1: Any, t2: Any) -> tuple[float | None, str | None, float | None, float | None]:
    """(T1, T1 definition, D1, max |T2|) of converged CCSD amplitudes.

    Closed shell: PySCF's T1 (norm over sqrt(2 n_occ)) and D1.  Open shell (UCCSD
    on the semicanonical ROHF reference): the same normalization written for spin
    blocks, sqrt((|t1a|^2 + |t1b|^2) / (2 N_corr)), which equals PySCF's value for
    a closed shell treated as UHF; D1 is not defined there and stays None.
    max |T2| runs over all spin blocks.  Diagnostics never change the result status.
    """
    import numpy
    try:
        if isinstance(t1, tuple):
            t1a, t1b = t1
            n_corr = t1a.shape[0] + t1b.shape[0]
            t1_value = float(numpy.sqrt((numpy.linalg.norm(t1a) ** 2 + numpy.linalg.norm(t1b) ** 2) / (2 * n_corr)))
            max_t2 = float(max(numpy.abs(block).max(initial=0.0) for block in t2))
            return t1_value, "SPIN_BLOCK_T1_SQRT_SUM_NORM2_OVER_2_NCORR", None, max_t2
        t1_value = float(mycc.get_t1_diagnostic(t1))
        d1_value = float(mycc.get_d1_diagnostic(t1))
        return t1_value, "PYSCF_RCCSD_T1_NORMALIZED_BY_CORRELATED_ELECTRONS", d1_value, float(numpy.abs(t2).max(initial=0.0))
    except Exception:
        return None, None, None, None


def run_stage3_point(
    request: Stage3ExecutionRequest,
    *,
    settings: Stage3ExecutionSettings | None = None,
    runner: Callable[[Stage3ExecutionRequest, Stage3ExecutionSettings], Stage3PointResult] | None = None,
) -> Stage3PointResult:
    """Run one Stage-3 point with a fail-closed result record.

    ``runner`` is an injection seam used by unit tests and future alternative
    open-source backends.  Production calls normally leave it ``None``.
    """
    settings = settings or Stage3ExecutionSettings()
    implementation = runner or _run_stage3_point_pyscf
    from ..point_timing import timed_point
    log_dir = (Path(settings.artifact_dir).parent if settings.artifact_dir and runner is None else None)
    with timed_point(log_dir, stage=Path(settings.artifact_dir).parent.name if log_dir else None,
                     request_id=request.request_id, basis=str(request.basis), charge=request.charge,
                     spin_2s=request.spin_2s, frozen_core=settings.frozen_core) as timing:
        try:
            result = implementation(request, settings)
        except Exception as exc:  # preserve evidence rather than losing the job
            timing["status"] = "ERROR"
            return _empty_result(
                request,
                PointExecutionStatus.ERROR,
                error_type=type(exc).__name__,
                error_message=str(exc),
            )
        timing["status"] = getattr(result.status, "value", str(result.status))
    if not isinstance(result, Stage3PointResult):
        raise TypeError("Stage-3 runner must return Stage3PointResult")
    if result.request_id != request.request_id or result.job_id != request.job_id:
        raise ValueError("Stage-3 runner returned result for another request/job")
    return result
