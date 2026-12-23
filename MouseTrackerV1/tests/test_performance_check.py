import json
import subprocess
import sys
from pathlib import Path

import pytest

SCRIPTS = Path(__file__).resolve().parents[2] / "scripts"


@pytest.fixture
def monitor(monkeypatch):
    monkeypatch.syspath_prepend(str(SCRIPTS.parent))
    from scripts import performance_check

    return performance_check


def sample():
    return dict(
        startup_s=1,
        processing_s=1,
        export_s=1,
        peak_rss_mib=100,
        rss_growth_pct=0,
        orphan_workers=0,
    )


def test_report_reuses_baseline_without_masking_transient_growth(monitor, monkeypatch, tmp_path):
    baseline = tmp_path / "baseline.json"
    output = tmp_path / "report.json"
    args = ["performance_check.py", "--runs", "3", "--output"]
    monkeypatch.setattr(sys, "argv", [*args, str(baseline)])
    monkeypatch.setattr(monitor, "measure", lambda command, timeout: sample())
    assert monitor.main() == 0
    assert json.loads(baseline.read_text())["status"] == "pass"
    high = dict(sample(), startup_s=1.21, processing_s=1.16, export_s=1.21, peak_rss_mib=121)
    samples = iter([high, high, dict(sample(), rss_growth_pct=11, orphan_workers=1)])
    monkeypatch.setattr(sys, "argv", [*args, str(output), "--baseline", str(baseline)])
    monkeypatch.setattr(monitor, "measure", lambda command, timeout: next(samples))
    assert monitor.main() == 0
    report = json.loads(output.read_text())
    assert report["status"] == "warn"
    assert report["metrics"] == dict(high, rss_growth_pct=11, orphan_workers=1)
    for field in ("startup_s", "processing_s", "export_s", "peak_rss_mib", "worker", "RSS"):
        assert any(field in issue for issue in report["findings"])


def test_different_hardware_or_workload_is_not_compared(monitor):
    baseline = dict(
        status="pass", hardware={"cpus": 4}, workload=monitor.WORKLOAD, metrics=sample()
    )
    _, findings = monitor.compare([dict(sample(), startup_s=9)], baseline, {"cpus": 8})
    assert len(findings) == 1 and "Skipped" in findings[0]
    baseline["workload"] = "old"
    _, findings = monitor.compare([dict(sample(), startup_s=9)], baseline, {"cpus": 4})
    assert len(findings) == 1 and "Skipped" in findings[0]


@pytest.mark.parametrize("bad", [0, -1, True, None, float("nan"), float("inf")])
def test_invalid_baseline_cannot_pass(monitor, bad):
    baseline = dict(
        status="pass", hardware={}, workload=monitor.WORKLOAD, metrics=dict(sample(), startup_s=bad)
    )
    with pytest.raises(ValueError):
        monitor.compare([sample()], baseline, {})


def test_failed_workflow_cannot_publish_passing_metrics(monitor, monkeypatch, tmp_path):
    out = tmp_path / "performance.json"
    driver = tmp_path / "driver.py"
    driver.write_text("import sys\nsys.exit('export failed')\n")
    monkeypatch.setattr(monitor, "CONTROL", driver)
    monkeypatch.setattr(sys, "argv", ["performance_check.py", "--runs", "1", "--output", str(out)])
    assert monitor.main() == 1
    report = json.loads(out.read_text())
    assert report["status"] == "fail" and not report["metrics"]
    assert "export failed" in report["findings"][0]


def test_timeout_and_false_success(monitor):
    with pytest.raises(TimeoutError):
        monitor.measure([sys.executable, "-c", "import time;time.sleep(60)"], timeout=0.1)
    with pytest.raises(ValueError):
        monitor.measure([sys.executable, "-c", """print('{"ok": false}')"""], timeout=5)


def test_reject_nonpositive_runs():
    result = subprocess.run(
        [sys.executable, str(SCRIPTS / "performance_check.py"), "--runs", "0"], capture_output=True
    )
    assert result.returncode == 2


def test_limits_allow_equality(monitor):
    before = dict(sample(), processing_s=100)
    current = dict(before, processing_s=115, export_s=1.2, rss_growth_pct=10)
    baseline = dict(status="pass", hardware={}, workload=monitor.WORKLOAD, metrics=before)
    _, findings = monitor.compare([current], baseline, {})
    assert findings == []


def test_worker_outliving_gui_is_detected(monitor):
    command = """
import json
import subprocess
import sys
import time
subprocess.Popen([sys.executable, "-c", "import time;time.sleep(12)"])
time.sleep(0.5)
print(json.dumps(dict(ok=True,command="all",scope="known trajectory",startup_s=1,
                     processing_s=1,export_s=1,rss_growth_pct=0,batch={"status":"Completed","frames":6},
                     results={"frames":6,"detections":5})))
"""
    metrics = monitor.measure([sys.executable, "-c", command], timeout=10)
    assert metrics["orphan_workers"] == 1
    assert metrics["peak_rss_mib"] > 0
