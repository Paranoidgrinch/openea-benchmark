"""Slot throttle: keep only N core slots of a shared slot directory available to calculations.

Usage: .venv/bin/python scripts/slot_throttle.py SLOT_DIR N_FREE [--log FILE]

Every 30 s the throttle locks free slot files (the same flock the workflows use) until all but
N_FREE of them are held by it or by calculations; it never touches a slot a calculation holds,
so running points finish undisturbed and the number of concurrent points falls to N_FREE as
they end.  Its slots record reservation 0 MB (memory gate) and run id "slot-throttle" (fair
share counts it as one run).  Stop it (SIGTERM) to release all its slots at once.

2026-12-01: 22 points x 10 threads (213 runnable threads) on 40 physical / 80 logical cores;
the committed-thread cap of the CPU gate (point_pool) only acts on newly started workflows.
"""
from __future__ import annotations

import argparse
import fcntl
import os
import signal
import socket
import sys
import time



def machine_id() -> str:
    try:
        namespace = os.readlink("/proc/self/ns/pid")
    except OSError:
        namespace = "pid:[?]"
    return f"{socket.gethostname()}/{namespace}"


def main(argv=None) -> int:
    import threading
    ap = argparse.ArgumentParser()
    ap.add_argument("slot_dir")
    ap.add_argument("n_free", type=int)
    ap.add_argument("--log", default=None)
    args = ap.parse_args(argv)
    held: dict[str, object] = {}
    guard = threading.Lock()
    log = open(args.log, "a") if args.log else sys.stdout
    names = sorted(n for n in os.listdir(args.slot_dir) if n.startswith("slot") and n.endswith(".lock"))
    target = max(0, len(names) - args.n_free)

    def say(msg):
        with guard:
            log.write(f"{time.strftime('%F %T')} {msg}\n")
            log.flush()

    def release(*_):
        for fh in list(held.values()):
            try:
                fh.seek(0)
                fh.truncate()
                fcntl.flock(fh, fcntl.LOCK_UN)
                fh.close()
            except OSError:
                pass
        say(f"released {len(held)} slots")
        os._exit(0)

    def claim(name):
        """Wait (blocking flock: the kernel hands a released lock to a blocked waiter before
        the workflows' non-blocking polls see it) and keep the slot while below the target."""
        path = os.path.join(args.slot_dir, name)
        fh = open(path, "a+")
        fcntl.flock(fh, fcntl.LOCK_EX)
        with guard:
            keep = len(held) < target
            if keep:
                held[path] = fh
        if not keep:
            fcntl.flock(fh, fcntl.LOCK_UN)
            fh.close()
            return
        fh.seek(0)
        fh.truncate()
        fh.write(f"{machine_id()} {os.getpid()} 0\n")
        fh.flush()
        try:
            with open(path[:-len(".lock")] + ".run", "w") as run_fh:
                run_fh.write("slot-throttle\n")
        except OSError:
            pass
        say(f"holding {len(held)} of {len(names)} slots (target {target}); "
            f"{len(names) - len(held)} left for calculations")

    signal.signal(signal.SIGTERM, release)
    signal.signal(signal.SIGINT, release)
    say(f"slot throttle pid {os.getpid()}: keep {args.n_free} of {len(names)} slots of {args.slot_dir} "
        f"for calculations (target {target} held by the throttle)")
    for name in names:
        threading.Thread(target=claim, args=(name,), daemon=True).start()
    while True:
        time.sleep(3600)


if __name__ == "__main__":
    raise SystemExit(main())
