"""Run a command; report wall time and peak RSS (like /usr/bin/time -v).

Also samples the RSS of the whole process tree every 5 s, so a killed run
still leaves a memory trace in the log.
"""
import os
import resource
import subprocess
import sys
import threading
import time


def tree_rss_mb(pid: int) -> float:
    total, stack = 0, [pid]
    while stack:
        p = stack.pop()
        try:
            with open(f"/proc/{p}/status") as f:
                for line in f:
                    if line.startswith("VmRSS:"):
                        total += int(line.split()[1])
            with open(f"/proc/{p}/task/{p}/children") as f:
                stack += [int(c) for c in f.read().split()]
        except OSError:
            pass
    return total / 1024


t0 = time.perf_counter()
proc = subprocess.Popen(sys.argv[1:])
peak = 0.0


def sample():
    global peak
    while proc.poll() is None:
        rss = tree_rss_mb(proc.pid)
        peak = max(peak, rss)
        print(f"[mem] t={time.perf_counter() - t0:6.0f}s rss={rss:6.0f} MB", flush=True)
        time.sleep(5)


threading.Thread(target=sample, daemon=True).start()
rc = proc.wait()
wall = time.perf_counter() - t0
ru = resource.getrusage(resource.RUSAGE_CHILDREN)
print(f"\n[measure] exit={rc} wall={wall:.1f}s user={ru.ru_utime:.1f}s sys={ru.ru_stime:.1f}s "
      f"peak_rss(getrusage)={ru.ru_maxrss / 1024:.0f} MB peak_rss(sampled)={peak:.0f} MB", flush=True)
sys.exit(rc)
