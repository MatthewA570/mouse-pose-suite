"""Clean up only workers in the monitor's private session or sampled descendant tree."""

import os
from contextlib import suppress

import psutil


def reap_workers(leader, seen=(), grace=0):
    workers = set(seen)
    if os.name == "posix":
        for pid in psutil.pids():
            with suppress(ProcessLookupError, PermissionError, psutil.NoSuchProcess):
                if os.getsid(pid) == leader:
                    workers.add(psutil.Process(pid))
    _, alive = psutil.wait_procs(workers, timeout=grace)
    found = []
    for worker in alive:
        with suppress(psutil.NoSuchProcess):
            if worker.status() != psutil.STATUS_ZOMBIE:
                worker.kill()
                found.append(f"process {worker.pid}")
    return found
