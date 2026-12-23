"""Repeat shuffled pytest targets in fresh processes and retain every failure."""

import argparse
import json
import math
import os
import random
import subprocess
import sys
import tempfile
import threading
from collections import defaultdict
from contextlib import suppress
from pathlib import Path

import psutil
import pytest
from monitor_processes import reap_workers

SCRIPT = Path(__file__).resolve()
ROOT = SCRIPT.parents[1]
TESTS = ROOT / "MouseTrackerV1/tests"
DEFAULTS = ["test_annotations.py", "test_occupancy.py", "test_tracker_recovery.py"]


class Probe:
    def __init__(self, seed):
        self.seed = seed
        self.cases = {}
        self.threads = set(threading.enumerate())

    def pytest_collection_modifyitems(self, config, items):
        excluded = [item for item in items if item.path.resolve() == TESTS / "test_reliability.py"]
        if excluded:
            items[:] = [item for item in items if item not in excluded]
            config.hook.pytest_deselected(items=excluded)
        random.Random(self.seed).shuffle(items)

    def pytest_collection_finish(self, session):
        for item in session.items:
            self.cases[item.nodeid] = dict(outcome="incomplete", seconds=0.0)

    def pytest_runtest_logreport(self, report):
        case = self.cases.setdefault(report.nodeid, dict(outcome="incomplete", seconds=0.0))
        case["seconds"] += report.duration
        if report.failed or (report.skipped and case["outcome"] != "failed"):
            case["outcome"] = report.outcome
        elif report.when == "call" and report.passed and case["outcome"] == "incomplete":
            case["outcome"] = "passed"

    def pytest_collectreport(self, report):
        if report.skipped:
            self.cases[report.nodeid] = dict(outcome="skipped", seconds=0.0)

    def leftovers(self):
        threads = [f"thread {t.name}" for t in threading.enumerate() if t not in self.threads]
        return threads + stop_children(os.getpid())


def stop_children(pid):
    stopped = []
    with suppress(psutil.NoSuchProcess):
        for child in psutil.Process(pid).children(recursive=True):
            with suppress(psutil.NoSuchProcess):
                child.kill()
                stopped.append(f"process {child.pid}")
    return stopped


def worker(seed: int, targets: list[str]):
    destination = Path(os.environ.pop("MPS_PROBE_RESULT"))
    probe = Probe(seed)
    result = pytest.main(["-q", "-p", "no:cacheprovider", *targets], plugins=[probe])
    destination.write_text(json.dumps(dict(cases=probe.cases, leftovers=probe.leftovers())))
    return result


def attempt(seed, targets, timeout, folder):
    work = folder / "work"
    work.mkdir()
    log = folder / "pytest.log"
    result = folder / "result.json"
    env = dict(
        os.environ,
        QT_QPA_PLATFORM="offscreen",
        YOLO_OFFLINE="true",
        YOLO_AUTOINSTALL="0",
        PYTEST_DISABLE_PLUGIN_AUTOLOAD="1",
        PYTEST_ADDOPTS="",
        MPS_PROBE_RESULT=str(result.resolve()),
        PYTHONHASHSEED=str(seed % (2**32)),
    )
    command = [sys.executable, str(SCRIPT), "--worker", str(seed), *targets]
    with log.open("wb") as stream:
        process = subprocess.Popen(
            command,
            cwd=work,
            env=env,
            stdout=stream,
            stderr=subprocess.STDOUT,
            start_new_session=os.name == "posix",
        )
        try:
            code = process.wait(timeout)
        except subprocess.TimeoutExpired:
            stop_children(process.pid)
            process.kill()
            process.wait()
            code = "timeout"
    try:
        data: dict = json.loads(result.read_text())
    except (FileNotFoundError, json.JSONDecodeError):
        data = dict(cases={}, leftovers=[])
    data["leftovers"].extend(reap_workers(process.pid))
    data["leftovers"].extend(f"file {p.name}" for p in sorted(work.iterdir()))
    data.update(seed=seed, exit=code)
    data["failed"] = (
        bool(code)
        or not data["cases"]
        or any(c["outcome"] in ("failed", "incomplete") for c in data["cases"].values())
    )
    if data["failed"]:
        with log.open("rb") as stream:
            stream.seek(max(0, log.stat().st_size - 5000))
            data["log"] = stream.read().decode(errors="replace")
    return data


def summarize(attempts, slow):
    outcomes = defaultdict(set)
    skipped = failed = slow_count = leftovers = 0
    findings = []
    selected = set().union(*(run["cases"] for run in attempts))
    for run in attempts:
        prefix = f"Seed {run['seed']}"
        missing = selected.difference(run["cases"])
        for name in sorted(missing):
            outcomes[name].add("not collected")
            findings.append(f"{prefix} {name} not collected")
        if missing or run["failed"]:
            failed += 1
        if run["failed"]:
            findings.append(f"{prefix} pytest exit {run['exit']}, see log")
        leftovers += len(run["leftovers"])
        findings.extend(f"{prefix} left {item}" for item in run["leftovers"])
        for name, case in run["cases"].items():
            outcome = case["outcome"]
            outcomes[name].add(outcome)
            if outcome != "passed":
                if outcome == "skipped":
                    skipped += 1
                findings.append(f"{prefix} {name} {outcome}")
            if case["seconds"] >= slow:
                slow_count += 1
                findings.append(f"{prefix} {name} slow ({case['seconds']:.3f}s)")
    intermittent = sorted(name for name, results in outcomes.items() if len(results) > 1)
    findings.extend(f"Inconsistent outcomes for {name}" for name in intermittent)
    metrics = dict(
        runs=len(attempts),
        failed_runs=failed,
        tests=len(outcomes),
        skipped=skipped,
        slow=slow_count,
        leftovers=leftovers,
        intermittent=len(intermittent),
    )
    return dict(
        status="fail" if failed else "warn" if findings else "pass",
        metrics=metrics,
        findings=findings,
        attempts=attempts,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("targets", nargs="*", help="Pytest files, directories or node IDs")
    parser.add_argument("--runs", type=int, default=10)
    parser.add_argument(
        "--seed", type=int, default=1, help="Initial shuffle seed, incremented each run"
    )
    parser.add_argument("--timeout", type=int, default=300, help="Seconds per run")
    parser.add_argument(
        "--slow", type=float, default=2.0, help="Warn above this duration in seconds"
    )
    parser.add_argument("--output", type=Path, default=ROOT / "output/monitoring/reliability.json")
    args = parser.parse_args()
    if min(args.runs, args.timeout, args.slow) <= 0 or not math.isfinite(args.slow):
        parser.error("Runs, timeout and slow threshold must be positive and finite")
    targets = [
        str(Path(path).resolve()) + separator + node
        for path, separator, node in (target.partition("::") for target in args.targets)
    ]
    targets = targets or [str(TESTS / name) for name in DEFAULTS]
    attempts = []
    for seed in range(args.seed, args.seed + args.runs):
        with tempfile.TemporaryDirectory() as folder:
            attempts.append(attempt(seed, targets, args.timeout, Path(folder)))
    report = summarize(attempts, args.slow)
    report.update(targets=targets, slow_seconds=args.slow, timeout_seconds=args.timeout)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(report["status"], report["metrics"], args.output)
    return int(report["status"] == "fail")


if __name__ == "__main__":
    if sys.argv[1:2] == ["--worker"] and "MPS_PROBE_RESULT" in os.environ:
        sys.exit(worker(int(sys.argv[2]), sys.argv[3:]))
    sys.exit(main())
