"""Phase timing inside a measured point (2026-12-05): which step of a point costs the time and
raises the memory peak."""
import json
import sys
from dataclasses import replace
from pathlib import Path

import pytest

from openea_benchmark.point_timing import LOG_NAME, phase, timed_point


def test_phases_go_into_the_measured_point_and_accumulate(tmp_path):
    with timed_point(tmp_path, stage="s", request_id="r") as timing:
        with phase("scf"):
            pass
        with phase("ccsd"):
            pass
        with phase("scf"):
            pass
        timing["status"] = "COMPLETED"
    rec = json.loads((tmp_path / LOG_NAME).read_text().splitlines()[-1])
    assert set(rec["phases"]) == {"scf", "ccsd"} and set(rec["phase_peak_rss_mb"]) == {"scf", "ccsd"}
    assert rec["status"] == "COMPLETED" and rec["phases"]["scf"] >= 0


def test_phase_outside_a_point_does_nothing(tmp_path):
    with phase("scf"):
        pass
    with timed_point(tmp_path, stage="s", request_id="r"):
        pass
    rec = json.loads((tmp_path / LOG_NAME).read_text())
    assert "phases" not in rec


@pytest.mark.parametrize("engine", ["PYSCF", "SYMCC"])
def test_stage3_point_records_its_phases(tmp_path, monkeypatch, engine):
    sys.path.insert(0, str(Path(__file__).parent))
    from test_reference_branches_v1 import request as base
    from test_scf_rescue_v1 import PI, _oh_seed
    import openea_benchmark.adaptive.stage3_execution as ex
    chk = _oh_seed(tmp_path, PI, "pi")
    req = replace(base(0, 0.97, job="X"), atoms=("O", "H"), system="OH", charge=0, spin_2s=1, scf_reference="ROHF",
                  basis="aug-cc-pvdz", basis_by_element=None, point_group="C2v",
                  irrep_nelec={k: list(v) for k, v in PI.items()}, source_checkpoint_path=chk,
                  reference_branch=ex.SEED_CONTINUOUS_BRANCH)
    art = tmp_path / "stage" / "checkpoints"
    settings = ex.Stage3ExecutionSettings(frozen_core=True, checkpoint_project=True, verbose=0, artifact_dir=str(art))
    monkeypatch.setenv("OPENEA_CC_ENGINE", engine)
    res = ex.run_stage3_point(req, settings=settings)
    assert res.status is ex.PointExecutionStatus.COMPLETED, res
    rec = json.loads((art.parent / LOG_NAME).read_text().splitlines()[-1])
    assert {"scf", "stability", "cc_integrals", "ccsd", "triples"} <= set(rec["phases"])
    assert sum(rec["phases"].values()) <= rec["wall_seconds"] + 1e-3
