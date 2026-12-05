"""Wall time and peak memory of every calculation point (2026-11-29).

Each point appends one JSON line to ``point_timings.jsonl`` next to its stage's checkpoint
directory: stage, request id, basis, method, status, wall seconds, peak RSS of the process
during the point and the thread count.  Peak RSS: the kernel high-water mark (VmHWM) is
reset before the point by writing 5 to /proc/self/clear_refs (Linux >= 4.0) and read after
it, so it is the point's own peak even in a reused pool worker.  Purely a record for
decisions on cost (which layers are worth their CPU and RAM); results and caches do not
depend on it, and every failure to measure or write is ignored.
"""
from __future__ import annotations

import json
import os
import time
from contextlib import contextmanager
from contextvars import ContextVar
from pathlib import Path

LOG_NAME = "point_timings.jsonl"
# the record of the point being measured in this thread / task, filled by ``phase``
_CURRENT: ContextVar[dict | None] = ContextVar("openea_point_timing", default=None)


def _reset_peak() -> bool:
    try:
        with open("/proc/self/clear_refs", "w") as fh:
            fh.write("5")
        return True
    except OSError:
        return False


def _peak_rss_mb() -> float | None:
    try:
        with open("/proc/self/status") as fh:
            for line in fh:
                if line.startswith("VmHWM:"):
                    return int(line.split()[1]) / 1024.0
    except OSError:
        return None
    return None


@contextmanager
def timed_point(log_dir: str | os.PathLike | None, **fields):
    """Measure the enclosed point; ``fields`` (stage, request_id, basis, method, ...) and the
    dict yielded (e.g. status set by the caller) go into the log line."""
    extra: dict = {}
    reset = _reset_peak()
    token = _CURRENT.set(extra)
    t0 = time.perf_counter()
    try:
        yield extra
    finally:
        _CURRENT.reset(token)
        if log_dir:
            rec = {**fields, **extra, "wall_seconds": round(time.perf_counter() - t0, 3),
                   "peak_rss_mb": round(_peak_rss_mb(), 1) if reset and _peak_rss_mb() is not None else None,
                   "threads": int(os.environ.get("OMP_NUM_THREADS", "0") or 0), "pid": os.getpid(),
                   "finished_at": time.strftime("%Y-%m-%dT%H:%M:%S")}
            try:
                path = Path(log_dir) / LOG_NAME
                path.parent.mkdir(parents=True, exist_ok=True)
                with open(path, "a") as fh:
                    fh.write(json.dumps(rec, default=str) + "\n")
            except OSError:
                pass


@contextmanager
def phase(name: str):
    """Add the enclosed step's wall time to ``phases[name]`` of the point being measured and
    the process memory high-water mark at its end to ``phase_peak_rss_mb[name]`` (the step
    whose mark jumps raised the point's peak).  Outside a measured point it does nothing."""
    rec = _CURRENT.get()
    t0 = time.perf_counter()
    try:
        yield
    finally:
        if rec is not None:
            phases = rec.setdefault("phases", {})
            phases[name] = round(phases.get(name, 0.0) + time.perf_counter() - t0, 3)
            peak = _peak_rss_mb()
            if peak is not None:
                rec.setdefault("phase_peak_rss_mb", {})[name] = round(peak, 1)
