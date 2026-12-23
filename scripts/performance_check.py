"""Profile synthetic desktop workflows. Thresholds are advisory. Failed journeys exit 1."""

import argparse
import json
import math
import os
import platform
import subprocess
import sys
import tempfile
import time
from contextlib import suppress
from pathlib import Path
from statistics import median

import psutil

if __package__:
    from .monitor_processes import reap_workers
else:
    from monitor_processes import reap_workers

CONTROL = Path(__file__).resolve().parent / "verification" / "control.py"
LIMITS = {"startup_s": 20, "processing_s": 15, "export_s": 20, "peak_rss_mib": 20}
WORKLOAD = "offline-all-6-frames-3-warm-exports-v1"


def hardware():
    processor = platform.processor()
    if sys.platform == "darwin":
        with suppress(OSError, subprocess.CalledProcessError):
            processor = subprocess.check_output(
                ["sysctl", "-n", "machdep.cpu.brand_string"], text=True
            ).strip()
    elif sys.platform == "linux" and Path("/proc/cpuinfo").is_file():
        for line in Path("/proc/cpuinfo").read_text().splitlines():
            if line.startswith("model name"):
                processor = line.partition(":")[2].strip()
                break
    return {
        "system": platform.system(),
        "architecture": platform.machine(),
        "processor": processor,
        "cpus": psutil.cpu_count(),
        "ram_gib": round(psutil.virtual_memory().total / 2**30),
    }


def measure(command: list[str], timeout: float):
    """Sample process-tree RSS and allow children two seconds to exit after the GUI."""
    seen = set()
    peak = 0
    deadline = time.monotonic() + timeout
    with tempfile.TemporaryFile() as stdout, tempfile.TemporaryFile() as stderr:
        with subprocess.Popen(
            command, stdout=stdout, stderr=stderr, start_new_session=os.name == "posix"
        ) as child:
            try:
                root = psutil.Process(child.pid)
                while child.poll() is None:
                    if time.monotonic() >= deadline:
                        raise TimeoutError(f"Workflow exceeded {timeout} seconds")
                    with suppress(psutil.NoSuchProcess):
                        workers = root.children(recursive=True)
                        seen.update(workers)
                        rss = root.memory_info().rss
                        for worker in workers:
                            with suppress(psutil.NoSuchProcess):
                                rss += worker.memory_info().rss
                        peak = max(peak, rss)
                    time.sleep(0.05)
            finally:
                if child.poll() is None:
                    child.kill()
                    child.wait()
                alive = reap_workers(child.pid, seen, grace=2)
        if child.returncode:
            stderr.seek(0)
            raise RuntimeError(
                f"Workflow exited {child.returncode}: {stderr.read()[-1500:].decode(errors='replace')}"
            )
        stdout.seek(0)
        data = json.load(stdout)
    if (
        data["ok"] is not True
        or data["command"] != "all"
        or data["scope"] != "known trajectory"
        or data["batch"]["status"] != "Completed"
        or data["batch"]["frames"] != 6
        or data["results"]["frames"] != 6
        or data["results"]["detections"] != 5
    ):
        raise ValueError("Incomplete offline verification")
    metrics = {
        "startup_s": data["startup_s"],
        "processing_s": data["processing_s"],
        "export_s": data["export_s"],
        "peak_rss_mib": peak / 2**20,
        "rss_growth_pct": data["rss_growth_pct"],
        "orphan_workers": len(alive),
    }
    validate(metrics)
    return metrics


def validate(metrics):
    for key in (*LIMITS, "rss_growth_pct"):
        value = metrics[key]
        if (
            type(value) not in (int, float)
            or not math.isfinite(value)
            or (key in LIMITS and value <= 0)
        ):
            raise ValueError(f"Invalid {key}")


def compare(samples, baseline, machine):
    metrics = {key: median(row[key] for row in samples) for key in LIMITS}
    metrics["rss_growth_pct"] = max(row["rss_growth_pct"] for row in samples)
    metrics["orphan_workers"] = sum(row["orphan_workers"] for row in samples)
    findings = []
    if metrics["rss_growth_pct"] > 10:
        findings.append("RSS grew by more than 10% across three warmed Tracker exports")
    if metrics["orphan_workers"]:
        findings.append(f"{metrics['orphan_workers']} worker(s) survived desktop shutdown")
    if baseline is not None:
        if baseline["status"] not in ("pass", "warn"):
            raise ValueError("Cannot compare against a failed run")
        old = baseline["metrics"]
        validate(old)
        if baseline["hardware"] != machine or baseline["workload"] != WORKLOAD:
            findings.append("Skipped baseline comparison because hardware or workload differs")
        else:
            for key, limit in LIMITS.items():
                change = 100 * (metrics[key] / old[key] - 1)
                if change > limit and not math.isclose(change, limit):
                    findings.append(f"{key} increased {change:.1f}% (limit {limit}%)")
    return metrics, findings


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=int, default=5, help="Number of fresh desktop processes")
    parser.add_argument("--output", type=Path, default=Path("output/monitoring/performance.json"))
    parser.add_argument("--baseline", type=Path, help="Prior performance JSON on matching hardware")
    args = parser.parse_args()
    if args.runs < 1:
        parser.error("--runs must be positive")
    if args.baseline and args.baseline.resolve() == args.output.resolve():
        parser.error("Choose an output separate from the baseline")
    samples = []
    machine = hardware()
    report = dict(hardware=machine, workload=WORKLOAD, samples=samples, metrics={})
    try:
        baseline = json.loads(args.baseline.read_text(encoding="utf-8")) if args.baseline else None
        if args.baseline and not isinstance(baseline, dict):
            raise ValueError("Expected a baseline report")
        for _ in range(args.runs):
            with tempfile.TemporaryDirectory() as folder:
                command = [sys.executable, str(CONTROL), "all", "--profile", "--output", folder]
                samples.append(measure(command, timeout=240))
        metrics, findings = compare(samples, baseline, machine)
        report.update(status="warn" if findings else "pass", findings=findings, metrics=metrics)
    except (OSError, ValueError, TypeError, KeyError, RuntimeError, psutil.Error) as exc:
        report.update(status="fail", findings=[str(exc)])
    args.output.parent.mkdir(parents=True, exist_ok=True)
    result = json.dumps(report, indent=2, allow_nan=False)
    args.output.write_text(result + "\n", encoding="utf-8")
    print(result)
    return int(report["status"] == "fail")


if __name__ == "__main__":
    sys.exit(main())
