"""Diagnostic companion of every workflow run (2026-12-09).

``start`` (called by the workflow once the system directory is known) spawns
``python -m openea_benchmark.run_watch --pid <workflow pid> ...`` as a separate, niced
process.  It only reads: every ``OPENEA_RUN_WATCH_INTERVAL`` seconds (default 120) it samples
the workflow's process tree (CPU cores in use, resident memory, worker count), the machine
(load, memory) and the run log (the workflow's stdout: new stage lines, error lines), and it
ends by itself after the workflow.  Files:

  <system_dir>/watch/timeline.jsonl   one sample per interval (resource and stage history)
  <system_dir>/watch/events.jsonl     stage lines, errors, stalls, the end of the run
  <system_dir>/watch/summary.json     at the end: wall time, CPU core-hours, peak memory,
                                      time per stage, errors, the final verdict line, exit code
  <watch_dir>/live/<label>.json       the latest sample of every running run (machine-wide)
  <watch_dir>/alerts.log              one line per event worth a look, all runs

``watch_dir`` is shared by all worktrees that share the core-slot directory (its sibling
``watch``).  ``python -m openea_benchmark.run_watch --status`` prints the live runs and the
latest alerts.  Nothing is ever stopped or started by the watcher; it is switched off with
OPENEA_RUN_WATCH=0 (the tests) or --no-run-watch."""
from __future__ import annotations

import argparse
import json
import os
import re
import signal
import subprocess
import sys
import time
from pathlib import Path

INTERVAL_ENV = "OPENEA_RUN_WATCH_INTERVAL"
SWITCH_ENV = "OPENEA_RUN_WATCH"
QUIET_HOURS = 12.0           # log silent this long with (almost) no CPU: stalled
RAM_LEVELS = (70.0, 80.0)    # machine memory alerts (the memory watchdog pauses at 70, kills at 80)
ERROR_LINE = re.compile(r"Traceback \(most recent call last\)|MemoryError|POINT_ERROR|Killed|Segmentation fault")
STAGE_LINE = re.compile(r"^\[([A-Z][A-Z0-9 _/-]+)\] ")
NOISE_TAGS = {"CPU GATE", "SLOT SHARE", "MEM GATE", "MEMORY GATE", "BATCH"}
VERDICT_LINE = re.compile(r"^\[SYMMETRY AUTO\] \{")
_EXIT_FILE: Path | None = None


def enabled() -> bool:
    return os.environ.get(SWITCH_ENV, "1") != "0"


def shared_dir(core_slots_dir) -> Path | None:
    """Machine-wide directory next to the shared core-slot directory."""
    if not core_slots_dir:
        return None
    return Path(core_slots_dir).resolve().parent / "watch"


def start(system_dir: Path, core_slots_dir=None) -> int | None:
    """Spawn the watcher for this process; returns its pid (None when switched off)."""
    global _EXIT_FILE
    if not enabled():
        return None
    out = Path(system_dir) / "watch"
    out.mkdir(parents=True, exist_ok=True)
    _EXIT_FILE = out / "exit.json"
    if _EXIT_FILE.exists():
        _EXIT_FILE.unlink()
    cmd = [sys.executable, "-m", "openea_benchmark.run_watch", "--pid", str(os.getpid()), "--out", str(out),
           "--cwd", os.getcwd()]
    try:     # the run log is this process's stdout; the watcher reads it from the current end on
        log = os.readlink("/proc/self/fd/1")
        if os.path.isfile(log):
            cmd += ["--log", log, "--log-offset", str(os.fstat(1).st_size)]
    except OSError:
        pass
    shared = shared_dir(core_slots_dir)
    if shared is not None:
        cmd += ["--watch-dir", str(shared)]
    proc = subprocess.Popen(["nice", "-n", "19"] + cmd, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
                            stderr=open(out / "watcher.err", "a"), close_fds=True)
    return proc.pid


def record_exit(code, error: str | None = None) -> None:
    """Exit code of the workflow for the watcher's summary (written by the workflow itself)."""
    if _EXIT_FILE is not None:
        try:
            _EXIT_FILE.write_text(json.dumps({"exit_code": code, "error": error, "time": _now()}))
        except OSError:
            pass


def _now() -> str:
    return time.strftime("%Y-%m-%d %H:%M:%S")


def _tree(pid: int) -> list[int]:
    """pid and all its descendants (from /proc)."""
    parent: dict[int, int] = {}
    for d in os.listdir("/proc"):
        if d.isdigit():
            try:
                fields = Path(f"/proc/{d}/stat").read_text().rsplit(")", 1)[1].split()
                parent[int(d)] = int(fields[1])
            except (OSError, IndexError, ValueError):
                continue
    out, todo = [pid], [pid]
    while todo:
        p = todo.pop()
        for c, pp in parent.items():
            if pp == p:
                out.append(c)
                todo.append(c)
    return out


def _usage(pids: list[int]) -> tuple[float, float, int]:
    """(CPU seconds so far, resident GB, processes alive) of a process list."""
    tick = os.sysconf("SC_CLK_TCK")
    page = os.sysconf("SC_PAGE_SIZE")
    cpu, rss, alive = 0.0, 0.0, 0
    for p in pids:
        try:
            fields = Path(f"/proc/{p}/stat").read_text().rsplit(")", 1)[1].split()
            cpu += (int(fields[11]) + int(fields[12])) / tick
            rss += int(fields[21]) * page / 1e9
            alive += 1
        except (OSError, IndexError, ValueError):
            continue
    return cpu, rss, alive


def _machine() -> tuple[float, float]:
    info = {}
    for line in Path("/proc/meminfo").read_text().splitlines():
        k, v = line.split(":", 1)
        info[k] = int(v.split()[0])
    return 100.0 * (1.0 - info["MemAvailable"] / info["MemTotal"]), os.getloadavg()[0]


def _alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
        return Path(f"/proc/{pid}").exists() and "zombie" not in Path(f"/proc/{pid}/status").read_text().lower()
    except (OSError, ProcessLookupError):
        return False


class Watcher:
    def __init__(self, pid: int, out: Path, watch_dir: Path | None, interval: float, log: Path | None = None,
                 log_offset: int | None = None, cwd: str | None = None):
        self.pid, self.out, self.watch_dir, self.interval = pid, out, watch_dir, interval
        if log is None:            # not given by the workflow: the process's stdout
            try:
                log = Path(os.readlink(f"/proc/{pid}/fd/1"))
            except OSError:
                log = None
        self.log = log if log is not None and log.is_file() else None
        if cwd is None:
            try:
                cwd = os.readlink(f"/proc/{pid}/cwd")
            except OSError:
                cwd = "?"
        self.system = out.parent.name
        self.label = f"{Path(cwd).name}__{out.parent.parent.name}__{self.system}"
        self.offset = log_offset if log_offset is not None else (self.log.stat().st_size if self.log else 0)
        self.t0 = time.time()
        self.last_cpu, self.last_t = None, None
        self.stages: list[dict] = []
        self.errors: list[str] = []
        self.peak_rss = self.peak_ram = 0.0
        self.cpu_total = 0.0
        self.last_log_change = time.time()
        self.quiet_alerted = False
        self.stage = ""
        self.verdict = ""
        self.last_error_alert = 0.0

    # -- output ------------------------------------------------------------------------------
    def _append(self, name: str, rec: dict) -> None:
        with (self.out / name).open("a") as f:
            f.write(json.dumps(rec) + "\n")

    def alert(self, level: str, msg: str, machine: bool = False) -> None:
        self._append("events.jsonl", {"time": _now(), "level": level, "message": msg})
        if self.watch_dir is None:
            return
        self.watch_dir.mkdir(parents=True, exist_ok=True)
        with (self.watch_dir / "alerts.log").open("a") as f:
            f.write(f"{_now()} {level:5s} {'machine' if machine else self.label}: {msg}\n")

    # -- one sample ----------------------------------------------------------------------------
    def read_log(self) -> None:
        if self.log is None:
            return
        try:
            size = self.log.stat().st_size
            if size < self.offset:
                self.offset = 0
            if size == self.offset:
                return
            with self.log.open("rb") as f:
                f.seek(self.offset)
                text = f.read(size - self.offset).decode("utf-8", "replace")
            self.offset = size
        except OSError:
            return
        self.last_log_change = time.time()
        new_errors = []
        for line in text.splitlines():
            m = STAGE_LINE.match(line)
            if m and m.group(1) not in NOISE_TAGS:
                self.stage = line[:200]
                self.stages.append({"time": time.time(), "tag": m.group(1), "line": line[:200]})
                if VERDICT_LINE.match(line):
                    self.verdict = line[:1000]
                self._append("events.jsonl", {"time": _now(), "level": "STAGE", "message": line[:300]})
            if ERROR_LINE.search(line):
                new_errors.append(line[:300])
        if new_errors:
            self.errors += new_errors
            self._append("events.jsonl", {"time": _now(), "level": "ERROR", "message": new_errors[0],
                                          "count": len(new_errors)})
            if time.time() - self.last_error_alert > 600:      # at most one alert per 10 min and run
                self.alert("WARN", f"{len(new_errors)} error line(s) in the log, first: {new_errors[0][:200]}")
                self.last_error_alert = time.time()

    def sample(self) -> dict:
        self.read_log()
        cpu, rss, alive = _usage([q for q in _tree(self.pid) if q != os.getpid()])   # without the watcher
        ram, load = _machine()
        t = time.time()
        cores = None if self.last_cpu is None else max(0.0, (cpu - self.last_cpu) / max(t - self.last_t, 1e-6))
        if self.last_cpu is not None:
            self.cpu_total += max(0.0, cpu - self.last_cpu)
        self.last_cpu, self.last_t = cpu, t
        self.peak_rss, self.peak_ram = max(self.peak_rss, rss), max(self.peak_ram, ram)
        rec = {"time": _now(), "elapsed_h": round((t - self.t0) / 3600, 3), "cpu_cores": None if cores is None else round(cores, 2),
               "rss_gb": round(rss, 2), "processes": alive, "machine_ram_pct": round(ram, 1),
               "load1": round(load, 1), "log_quiet_h": round((t - self.last_log_change) / 3600, 2), "stage": self.stage}
        self._append("timeline.jsonl", rec)
        quiet = (t - self.last_log_change) / 3600 >= QUIET_HOURS and cores is not None and cores < 0.05
        if quiet and not self.quiet_alerted:
            self.alert("WARN", f"log silent for {(t - self.last_log_change) / 3600:.1f} h and no CPU: stalled?")
        self.quiet_alerted = quiet or (self.quiet_alerted and (t - self.last_log_change) / 3600 >= QUIET_HOURS)
        self._machine_alert(ram)
        if self.watch_dir is not None:
            live = self.watch_dir / "live"
            live.mkdir(parents=True, exist_ok=True)
            (live / f"{self.label}.json").write_text(json.dumps({**rec, "label": self.label, "pid": self.pid,
                                                                  "log": str(self.log), "started": self.t0}))
        return rec

    def _machine_alert(self, ram: float) -> None:
        """One alert per threshold crossing for the whole machine (marker file in watch_dir)."""
        if self.watch_dir is None:
            return
        level = sum(ram >= x for x in RAM_LEVELS)
        marker = self.watch_dir / "ram_level"
        try:
            old = int(marker.read_text()) if marker.is_file() else 0
        except (OSError, ValueError):
            old = 0
        if level != old:
            marker.write_text(str(level))
            if level > old:
                self.alert("CRIT" if level == 2 else "WARN", f"machine RAM {ram:.0f} % used", machine=True)

    # -- end -----------------------------------------------------------------------------------
    def finish(self, reason: str) -> None:
        time.sleep(2)
        self.read_log()
        exit_info = {}
        exit_file = self.out / "exit.json"
        if exit_file.is_file():
            try:
                exit_info = json.loads(exit_file.read_text())
            except (OSError, ValueError):
                exit_info = {}
        stages = []
        for i, s in enumerate(self.stages):
            end = self.stages[i + 1]["time"] if i + 1 < len(self.stages) else time.time()
            stages.append({"line": s["line"], "start": time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(s["time"])),
                           "hours": round((end - s["time"]) / 3600, 3)})
        summary = {"system": self.system, "label": self.label, "log": str(self.log), "end_reason": reason,
                   "started": time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(self.t0)), "ended": _now(),
                   "wall_hours": round((time.time() - self.t0) / 3600, 3),
                   "cpu_core_hours": round(self.cpu_total / 3600, 2), "peak_rss_gb": round(self.peak_rss, 2),
                   "peak_machine_ram_pct": round(self.peak_ram, 1), "exit": exit_info,
                   "verdict_line": self.verdict, "errors": len(self.errors), "last_errors": self.errors[-5:],
                   "stages": stages}
        (self.out / "summary.json").write_text(json.dumps(summary, indent=1))
        code = exit_info.get("exit_code")
        if reason == "signal":
            self.alert("INFO", "watcher stopped by a signal (run stopped?)")
        elif self.verdict and code in (0, None):
            outcome = re.search(r"\"outcome\": \"([A-Z_]+)\"", self.verdict)
            self.alert("DONE", f"{outcome.group(1) if outcome else 'finished'} after "
                               f"{summary['wall_hours']:.1f} h, {summary['cpu_core_hours']:.0f} core-h, "
                               f"peak {summary['peak_rss_gb']:.0f} GB")
        else:
            how = ("no exit record: killed or crashed hard" if not exit_info
                   else f"exit code {code}" + (f", {exit_info['error']}" if exit_info.get("error") else ""))
            self.alert("ERROR", f"ended without a verdict ({how})"
                                + (f"; last error: {self.errors[-1][:200]}" if self.errors else ""))
        if self.watch_dir is not None:
            live = self.watch_dir / "live" / f"{self.label}.json"
            if live.is_file():
                live.unlink()

    def run(self) -> None:
        stop = {"signal": False}

        def on_signal(*_):
            stop["signal"] = True
        signal.signal(signal.SIGTERM, on_signal)
        signal.signal(signal.SIGHUP, on_signal)
        self.alert("INFO", f"started (workflow pid {self.pid}, log {self.log})")
        while _alive(self.pid) and not stop["signal"]:
            try:
                self.sample()
            except Exception as exc:  # noqa: BLE001 - diagnostics must never end the watch
                self._append("events.jsonl", {"time": _now(), "level": "WATCHER", "message": repr(exc)[:300]})
            end = time.time() + self.interval
            while time.time() < end and _alive(self.pid) and not stop["signal"]:
                time.sleep(min(5.0, self.interval))
        self.finish("signal" if stop["signal"] else "workflow ended")


def status(watch_dir: Path, n_alerts: int = 20) -> str:
    """Live runs and the latest alerts (``--status``)."""
    lines = []
    live = sorted((watch_dir / "live").glob("*.json")) if (watch_dir / "live").is_dir() else []
    ram, load = _machine()
    lines.append(f"OpenEA runs {_now()}   load {load:.0f}   RAM {ram:.0f} %   live runs {len(live)}")
    for p in live:
        try:
            r = json.loads(p.read_text())
        except (OSError, ValueError):
            continue
        cores = "-" if r.get("cpu_cores") is None else f"{r['cpu_cores']:.1f}"
        lines.append(f"  {r['label']:60s} {r['elapsed_h']:7.1f} h  cores {cores:>5s}  RSS {r['rss_gb']:6.1f} GB  "
                     f"log quiet {r['log_quiet_h']:5.1f} h  (sample {r['time']})")
        lines.append(f"      {r.get('stage', '')[:150]}")
    alerts = watch_dir / "alerts.log"
    if alerts.is_file():
        lines += ["", "latest alerts:"] + ["  " + ln for ln in alerts.read_text().splitlines()[-n_alerts:]]
    return "\n".join(lines)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--pid", type=int)
    ap.add_argument("--out", type=Path)
    ap.add_argument("--watch-dir", type=Path)
    ap.add_argument("--log", type=Path)
    ap.add_argument("--log-offset", type=int)
    ap.add_argument("--cwd")
    ap.add_argument("--status", action="store_true", help="print the live runs and the latest alerts")
    args = ap.parse_args(argv)
    if args.status:
        print(status(args.watch_dir or Path("runs/watch")))
        return 0
    interval = float(os.environ.get(INTERVAL_ENV, "120"))
    Watcher(args.pid, args.out, args.watch_dir, interval, args.log, args.log_offset, args.cwd).run()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
