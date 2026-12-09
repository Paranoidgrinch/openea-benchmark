"""Diagnostic companion of a workflow run (run_watch.py) on a dummy workflow process."""
import json
import subprocess
import sys

from openea_benchmark import run_watch

DUMMY = r'''
import json, sys, time
out = sys.argv[1]
time.sleep(0.8)
print("[CPU GATE] pid 1 waiting", flush=True)
print("[ROUTE B] TbO neutral: configuration screen at R = 1.82 A", flush=True)
time.sleep(0.8)
print("Traceback (most recent call last):", flush=True)
if sys.argv[2] == "verdict":
    print('[SYMMETRY AUTO] {"system": "TbO", "route": "B_AXIAL_LN_DIATOMIC", "final_verdict": {"outcome": "CLEARED"}}', flush=True)
    open(out + "/exit.json", "w").write(json.dumps({"exit_code": 0, "error": None}))
time.sleep(0.5)
'''


def _run(tmp_path, mode):
    out = tmp_path / "res" / "TbO" / "watch"
    out.mkdir(parents=True)
    watch_dir = tmp_path / "watch"
    log = tmp_path / "TbO.log"
    with log.open("w") as f:
        proc = subprocess.Popen([sys.executable, "-c", DUMMY, str(out), mode], stdout=f, stderr=subprocess.STDOUT)
    run_watch.Watcher(proc.pid, out, watch_dir, interval=0.2).run()
    proc.wait()
    return out, watch_dir


def test_watcher_records_timeline_stages_errors_and_the_verdict(tmp_path):
    out, watch_dir = _run(tmp_path, "verdict")
    timeline = [json.loads(x) for x in (out / "timeline.jsonl").read_text().splitlines()]
    assert timeline and all("rss_gb" in t and "machine_ram_pct" in t for t in timeline)
    events = [json.loads(x) for x in (out / "events.jsonl").read_text().splitlines()]
    stages = [e["message"] for e in events if e["level"] == "STAGE"]
    assert stages[0].startswith("[ROUTE B] TbO neutral") and not any("CPU GATE" in s for s in stages)
    assert any(e["level"] == "ERROR" for e in events)
    summary = json.loads((out / "summary.json").read_text())
    assert summary["exit"]["exit_code"] == 0 and "CLEARED" in summary["verdict_line"] and summary["errors"] == 1
    assert summary["stages"][0]["line"].startswith("[ROUTE B]") and summary["wall_hours"] >= 0
    alerts = (watch_dir / "alerts.log").read_text()
    assert "error line(s)" in alerts and "DONE" in alerts and "CLEARED after" in alerts
    assert not list((watch_dir / "live").glob("*.json"))          # the live entry is removed at the end


def test_watcher_reports_a_run_that_ends_without_a_verdict(tmp_path):
    out, watch_dir = _run(tmp_path, "crash")
    alerts = (watch_dir / "alerts.log").read_text()
    assert "ERROR" in alerts and "ended without a verdict" in alerts and "Traceback" in alerts
    assert json.loads((out / "summary.json").read_text())["verdict_line"] == ""


def test_start_is_switched_off_in_tests_and_status_lists_live_runs(tmp_path):
    assert run_watch.start(tmp_path / "TbO") is None              # OPENEA_RUN_WATCH=0 (conftest)
    assert run_watch.shared_dir(tmp_path / "runs" / "core_slots") == (tmp_path / "runs" / "watch").resolve()
    live = tmp_path / "watch" / "live"
    live.mkdir(parents=True)
    (live / "wt__run__TbO.json").write_text(json.dumps({"label": "wt__run__TbO", "elapsed_h": 1.5, "cpu_cores": 3.2,
                                                        "rss_gb": 12.0, "log_quiet_h": 0.1, "time": "now",
                                                        "stage": "[ROUTE B] TbO anion"}))
    text = run_watch.status(tmp_path / "watch")
    assert "wt__run__TbO" in text and "[ROUTE B] TbO anion" in text
