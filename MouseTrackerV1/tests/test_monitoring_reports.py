import json
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

SCRIPTS = Path(__file__).resolve().parents[2] / "scripts"


def dashboard(folder, *args, expect=0):
    result = subprocess.run(
        [sys.executable, str(SCRIPTS / "quality_report.py"), "--directory", str(folder), *args],
        text=True,
        capture_output=True,
        timeout=15,
    )
    assert result.returncode == expect, result.stderr
    return json.loads((folder / "dashboard.json").read_text())


def test_report_preserves_failures_and_escapes_findings(tmp_path):
    (tmp_path / "tests.xml").write_text(
        '<testsuites><testsuite tests="3" failures="1" errors="0" skipped="1"/></testsuites>'
    )
    (tmp_path / "coverage.json").write_text(
        json.dumps(
            {
                "totals": dict(
                    num_statements=20, covered_lines=17, num_branches=4, covered_branches=2
                )
            }
        )
    )
    (tmp_path / "model.json").write_text(
        json.dumps(dict(status="warn", metrics={"gaps": 1}, findings=["<script>unsafe()</script>"]))
    )
    result = dashboard(tmp_path, expect=1)["current"]
    assert result["status"] == "fail"
    assert result["reports"]["tests.xml"]["metrics"]["passed"] == 1
    assert result["reports"]["coverage.json"]["metrics"] == {
        "statements_pct": 85,
        "branches_pct": 50,
    }
    page = (tmp_path / "index.html").read_text()
    assert "&lt;script&gt;" in page and "<script>" not in page
    assert 'href="model.json"' in page and "performance" in page


def test_history_and_missing_reports(tmp_path):
    file = tmp_path / "performance.json"
    file.write_text(json.dumps(dict(status="pass", metrics={"startup_s": 1.5}, findings=[])))
    first = dashboard(tmp_path)
    assert first["current"]["status"] == "pass"
    file.write_text('{"status":"pass","metrics":{"startup_s":NaN},"findings":[]}')
    second = dashboard(tmp_path, "--require", "reliability.json", expect=1)
    assert second["history"] == [first["current"]]
    assert second["current"]["reports"]["performance.json"]["status"] == "fail"
    assert second["current"]["reports"]["reliability.json"]["status"] == "fail"


def test_dependency_probe_offline(tmp_path):
    path = tmp_path / "report.json"
    result = subprocess.run(
        [sys.executable, str(SCRIPTS / "dependency_check.py"), "--output", str(path)],
        capture_output=True,
        text=True,
        timeout=150,
    )
    data = json.loads(path.read_text())
    assert result.returncode == 0, data
    assert data["status"] == "warn" and "vulnerabilities" not in data["metrics"]
    assert data["qt"] and data["metrics"]["codecs"] == 2 and "cpu" in data["devices"]


def test_audit_findings_and_failed_auditor(monkeypatch):
    monkeypatch.syspath_prepend(str(SCRIPTS.parent))
    from scripts.dependency_check import audit_results

    packages = [
        dict(name="one", version="1", vulns=[dict(id="DEMO-1", fix_versions=["2"])]),
        dict(name="two", skip_reason="unknown"),
    ]
    result = SimpleNamespace(returncode=1, stdout=json.dumps(dict(dependencies=packages)))
    count, notes = audit_results(result)
    assert count == 1
    assert "DEMO-1" in notes[0] and "fixes: 2" in notes[0]
    assert "two" in notes[1]
    result.returncode = 2
    with pytest.raises(RuntimeError):
        audit_results(result)
    result.returncode = 1
    result.stdout = json.dumps(dict(dependencies=[dict(name="ok", vulns=[])]))
    with pytest.raises(ValueError):
        audit_results(result)
    result.returncode = 0
    assert audit_results(result) == (0, [])


def test_dashboard_rejects_false_passes_and_recovers_bad_history(tmp_path):
    (tmp_path / "dashboard.json").write_text('{"history":[],"current":{}}')
    (tmp_path / "tests.xml").write_text(
        '<testsuite tests="1" failures="0" errors="0" skipped="0"><testcase><failure/></testcase></testsuite>'
    )
    (tmp_path / "reliability.json").write_text(
        json.dumps(dict(status="pass", metrics=dict(runs=2, tests=5, failed_runs=1), findings=[]))
    )
    snapshot = dashboard(tmp_path, "--require", "dependencies.json", "stress.xml", expect=1)[
        "current"
    ]
    assert snapshot["history_warning"]
    assert len(snapshot["reports"]) == 4
    assert all(item["status"] == "fail" for item in snapshot["reports"].values())


def test_desktop_dashboard_has_descriptive_name_and_working_links(tmp_path, monkeypatch):
    desktop = tmp_path / "Desktop"
    desktop.mkdir()
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("USERPROFILE", str(tmp_path))
    reports = tmp_path / "report folder"
    reports.mkdir()
    data = dict(status="warn", metrics={"vulnerabilities": 1}, findings=["example"])
    (reports / "dependencies.json").write_text(json.dumps(data))
    dashboard(reports, "--desktop")
    copy = (desktop / "Mouse Pose Quality Dashboard.html").read_text(encoding="utf-8")
    assert f'href="{(reports / "dependencies.json").as_uri()}"' in copy
    assert "Show only warnings and failures" in copy
    assert 'href="dependencies.json"' in (reports / "index.html").read_text(encoding="utf-8")
