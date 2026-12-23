import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[2] / "scripts/test_reliability.py"


def monitor(tmp_path, source, *args, expect=0):
    target = tmp_path / "test_example.py"
    target.write_text(source)
    output = tmp_path / "nested/report.json"
    result = subprocess.run(
        [sys.executable, str(SCRIPT), target.name, "--output", str(output), *args],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert result.returncode == expect, result.stdout + result.stderr
    return json.loads(output.read_text())


def test_retry_preserves_failure_and_seed_reproduces_order(tmp_path):
    source = """
from pathlib import Path

def test_intermittent():
    signal = Path(__file__).with_suffix(".seen")
    if not signal.exists():
        signal.touch()
        raise ValueError("first attempt failed")

def test_one(): pass
def test_two(): pass
def test_three(): pass
"""
    report = monitor(tmp_path, source, "--runs", "2", "--seed", "10", expect=1)
    assert report["status"] == "fail"
    first, second = report["attempts"]
    assert [first["seed"], second["seed"]] == [10, 11]
    assert [first["exit"], second["exit"]] == [1, 0]
    assert "first attempt failed" in first["log"]
    assert report["metrics"]["intermittent"] == report["metrics"]["failed_runs"] == 1
    assert list(first["cases"]) != list(second["cases"])
    replay = monitor(tmp_path, source, "--runs", "1", "--seed", "10")
    assert replay["status"] == "pass"
    assert list(replay["attempts"][0]["cases"]) == list(first["cases"])


def test_skip_slow_and_resource_warnings(tmp_path):
    source = """
import subprocess
import sys
import threading
import time
from pathlib import Path

import pytest

def test_skip(): pytest.skip("cannot run")

def test_slow():
    time.sleep(.05)
    Path("leftover.txt").touch()
    threading.Thread(target=time.sleep, args=(3,), daemon=True, name="unclosed").start()
    subprocess.Popen([sys.executable, "-c", "import time;time.sleep(3)"])
"""
    report = monitor(tmp_path, source, "--runs", "1", "--slow", "0.04")
    assert report["status"] == "warn"
    assert report["metrics"]["skipped"] == 1
    assert report["metrics"]["slow"] >= 1
    leftovers = report["attempts"][0]["leftovers"]
    assert "file leftover.txt" in leftovers
    assert "thread unclosed" in leftovers
    assert any(item.startswith("process ") for item in leftovers)
    assert not (tmp_path / "leftover.txt").exists()


def test_empty_collection_fails(tmp_path):
    report = monitor(tmp_path, "", "--runs", "1", expect=1)
    assert report["status"] == "fail"
    assert report["attempts"][0]["exit"] == 5


def test_timeout_preserves_failed_run(tmp_path):
    source = "import time\ndef test_hung(): time.sleep(30)\n"
    report = monitor(tmp_path, source, "--runs", "1", "--timeout", "1", expect=1)
    assert report["status"] == "fail"
    assert report["attempts"][0]["exit"] == "timeout"


def test_failure_cannot_be_hidden_by_successful_pytest_exit(tmp_path):
    (tmp_path / "conftest.py").write_text(
        "def pytest_sessionfinish(session, exitstatus): session.exitstatus = 0\n"
    )
    report = monitor(tmp_path, "def test_error(): assert False\n", "--runs", "1", expect=1)
    assert report["status"] == "fail"
    assert report["attempts"][0]["exit"] == 0
    assert report["metrics"]["failed_runs"] == 1


def test_zero_exit_cannot_mask_interrupted_execution(tmp_path):
    source = 'import pytest\ndef test_exit(): pytest.exit("interrupted", returncode=0)\n'
    report = monitor(tmp_path, source, "--runs", "1", expect=1)
    assert report["attempts"][0]["exit"] == 0
    assert report["status"] == "fail"
    assert any("incomplete" in f for f in report["findings"])


def test_missing_test_is_reported_when_collection_varies(tmp_path):
    source = """
import os

def test_always(): pass

if os.environ["PYTHONHASHSEED"] == "1":
    def test_extra(): pass
"""
    report = monitor(tmp_path, source, "--runs", "2", expect=1)
    assert report["metrics"]["intermittent"] == 1
    assert any("test_extra" in f and "not collected" in f for f in report["findings"])


@pytest.mark.skipif(os.name != "posix", reason="Requires a private POSIX session")
def test_crashed_worker_leaves_no_sleeper(tmp_path):
    source = """
import os, subprocess, sys
def test_crash():
    subprocess.Popen([sys.executable, "-c", "import time;time.sleep(6)"])
    os._exit(3)
"""
    result = monitor(tmp_path, source, "--runs", "1", expect=1)
    assert result["attempts"][0]["exit"] == 3
    assert result["metrics"]["leftovers"] == 1
