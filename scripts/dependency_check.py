"""Check the installed desktop runtime. --audit queries PyPI via pip-audit."""

import argparse
import importlib.util
import json
import platform
import subprocess
import sys
import tempfile
from importlib.metadata import version
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def probe():
    import cv2
    import numpy as np
    import torch

    with tempfile.TemporaryDirectory() as folder:
        for codec, suffix in (("MJPG", ".avi"), ("mp4v", ".mp4")):
            path = str(Path(folder) / ("sample" + suffix))
            writer = cv2.VideoWriter(path, cv2.VideoWriter.fourcc(*codec), 10, (64, 48))
            try:
                if not writer.isOpened():
                    raise RuntimeError(f"No encoder for {codec}")
                writer.write(np.full((48, 64, 3), 180, np.uint8))
            finally:
                writer.release()
            reader = cv2.VideoCapture(path)
            try:
                ok, frame = reader.read()
                if not ok or frame.shape != (48, 64, 3) or abs(frame.mean() - 180) > 12:
                    raise RuntimeError(f"Failed to decode {codec}")
            finally:
                reader.release()
    devices = ["cpu"]
    if torch.cuda.is_available():
        devices.append("cuda")
    if torch.backends.mps.is_available():
        devices.append("mps")
    for device in devices:
        if torch.ones(4, device=device).sum().item() != 4:
            raise RuntimeError(f"Tensor check failed on {device}")
    return dict(devices=devices, opencv=cv2.__version__, torch=torch.__version__)


def audit_results(result):
    if result.returncode not in (0, 1):
        raise RuntimeError("pip-audit could not finish")
    packages = json.loads(result.stdout)["dependencies"]
    if not packages:
        raise ValueError("pip-audit returned no packages")
    findings = []
    count = 0
    for package in packages:
        if "skip_reason" in package:
            findings.append(f"Unaudited package: {package['name']}")
            continue
        for issue in package["vulns"]:
            count += 1
            fixes = ", ".join(issue.get("fix_versions", [])) or "none listed"
            findings.append(
                f"{package['name']} {package['version']} {issue['id']} (fixes: {fixes})"
            )
    if result.returncode and not count:
        raise ValueError("pip-audit failed without reporting vulnerabilities")
    return count, findings


def invoke(command, timeout=120):
    return subprocess.run(command, cwd=ROOT, capture_output=True, text=True, timeout=timeout)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--audit", action="store_true", help="Send installed package names and versions to PyPI"
    )
    parser.add_argument("--output", type=Path, default=Path("output/monitoring/dependencies.json"))
    parser.add_argument("--probe", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.probe:
        print(json.dumps(probe()))
        return 0
    metrics = {}
    findings = []
    report = dict(
        python=platform.python_version(),
        platform=platform.system(),
        metrics=metrics,
        findings=findings,
    )
    try:
        checker = (
            [sys.executable, "-m", "pip", "check"]
            if importlib.util.find_spec("pip")
            else ["uv", "pip", "check", "--python", sys.executable]
        )
        result = invoke(checker)
        if result.returncode:
            raise RuntimeError((result.stdout + result.stderr).strip() or "Package check failed")
        doctor = invoke([sys.executable, "scripts/verification/control.py", "doctor"])
        if doctor.returncode or not json.loads(doctor.stdout)["ok"]:
            raise RuntimeError(f"Qt startup failed: {doctor.stderr[-500:]}")
        report["qt"] = json.loads(doctor.stdout)["qt"]
        runtime = invoke([sys.executable, str(Path(__file__).resolve()), "--probe"])
        if runtime.returncode:
            raise RuntimeError(f"Runtime probe failed: {runtime.stderr[-500:]}")
        report.update(json.loads(runtime.stdout))
        report["packages"] = {name: version(name) for name in ("Pillow", "filelock")}
        metrics.update(codecs=2, accelerators=len(report["devices"]) - 1)
        if args.audit:
            count, warnings = audit_results(
                invoke(
                    [sys.executable, "-m", "pip_audit", "--format=json", "--progress-spinner=off"],
                    timeout=600,
                )
            )
            findings.extend(warnings)
            metrics["vulnerabilities"] = count
        else:
            findings.append("Vulnerability audit not requested")
        report["status"] = "warn" if findings else "pass"
    except (
        OSError,
        RuntimeError,
        ValueError,
        TypeError,
        KeyError,
        subprocess.TimeoutExpired,
    ) as exc:
        report["status"] = "fail"
        findings.append(str(exc))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(report["status"], metrics, args.output)
    return int(report["status"] == "fail")


if __name__ == "__main__":
    sys.exit(main())
