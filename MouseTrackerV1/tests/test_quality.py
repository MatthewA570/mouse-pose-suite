import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
CHECK = [sys.executable, "scripts/quality.py"]


def run(*command, expect=0):
    result = subprocess.run(command, text=True, capture_output=True, timeout=60)
    output = result.stdout + result.stderr
    assert result.returncode == expect, output
    return output


@pytest.fixture
def repo(tmp_path, monkeypatch):
    for name in list(os.environ):
        if name.startswith("GIT_"):
            monkeypatch.delenv(name)
    monkeypatch.chdir(tmp_path)
    run("git", "init", "-q")
    Path("scripts").mkdir()
    for path in ("scripts/quality.py", "pyproject.toml", ".pre-commit-config.yaml"):
        shutil.copy(ROOT / path, path)
    Path("legacy.py").write_text("import sys\n\nvalue = 1; other = 2\n")
    run("git", "add", ".")
    run(
        "git",
        "-c",
        "user.name=Test",
        "-c",
        "user.email=test@example.invalid",
        "-c",
        "core.hooksPath=disabled",
        "commit",
        "--no-gpg-sign",
        "-qm",
        "baseline",
    )
    return tmp_path


def test_lint_debt_can_shrink_but_not_grow(repo):
    legacy = repo / "legacy.py"
    legacy.write_text("value = 1; other = 2\n")
    run(*CHECK, "--quick")
    legacy.write_text("value = 1; other = 2\nvalue = 1; other = 2\n")
    assert "E702" in run(*CHECK, "--quick", expect=1)
    legacy.write_text("try:\n    value = 1\nexcept Exception:\n    pass\n")
    assert "S110" in run(*CHECK, "--quick", expect=1)


def test_type_error_in_verification_script_and_invalid_base(repo):
    verification = repo / "scripts/verification"
    verification.mkdir()
    (verification / "helper.py").write_text('frames: int = "one"\n')
    assert "reportAssignmentType" in run(*CHECK, expect=1)
    run(*CHECK, "--base", "missing-ref", expect=2)


def test_format_and_review_are_distinct(repo):
    source = repo / "feature.py"
    source.write_text("frames=1\n")
    assert "unformatted" in run(*CHECK, "--quick", expect=1)
    source.write_text("# Camera reports an extra frame on the first read.\nframes = 1\n")
    assert "feature.py:1: review" in run(*CHECK, "--quick")
    source.write_text("# frames = capture.read()\nframes = 1\n")
    assert "ERA001" in run(*CHECK, "--quick", expect=1)
    source.write_text("# pyright: basic\nframes = 1\n")
    run(*CHECK, "--quick", expect=1)


@pytest.mark.parametrize(
    "source",
    [
        "from ultralytics import YOLO as model\n",
        "import ultralytics as u\n\nmodel = u.YOLO\n",
        "from torch import load as read\n",
        "import torch as t\n\nread = t.load  # noqa: TID251\n",
    ],
)
def test_model_boundary(repo, source):
    (repo / "inference.py").write_text(source)
    assert "TID251" in run(*CHECK, "--quick", expect=1)


def test_calculation_boundary(repo):
    arena = repo / "MouseTrackerV1/mouse_pose_suite/common/arena.py"
    arena.parent.mkdir(parents=True)
    arena.write_text("from . import arena_dialog\nfrom PyQt5 import QtCore\n")
    output = run(*CHECK, "--quick", expect=1)
    assert "arena.py:1: UI" in output
    assert "arena.py:2: UI" in output


def test_hook_uses_staged_content_and_catches_forced_files(repo):
    hook = ["pre-commit", "run", "--all-files"]
    run(*hook)
    feature = repo / "feature.py"
    feature.write_text("print(missing)\n")
    run("git", "add", "feature.py")
    feature.write_text("print(1)\n")
    assert "F821" in run(*hook, expect=1)
    run(*CHECK, "--quick")
    run("git", "add", "feature.py")
    (repo / ".gitignore").write_text("*.pt\n")
    (repo / "weights.pt").touch()
    run(*hook)
    run("git", "add", "-f", "weights.pt")
    assert "weights.pt" in run(*hook, expect=1)
    (repo / "clip.MP4").touch()
    assert "clip.MP4" in run(*CHECK, "--quick", expect=1)


def test_staged_formatting_in_legacy_file(repo):
    source = repo / "legacy.py"
    source.write_text("value = 1; other = 2\nframes=1\n")
    run("git", "add", "legacy.py")
    source.write_text("value = 1; other = 2\nframes = 1\n")
    run(*CHECK, "--quick")
    output = run(*CHECK, "--staged", "--quick", expect=1)
    assert "legacy.py:2: unformatted" in output
    assert "legacy.py:1: unformatted" not in output
    assert source.read_text() == "value = 1; other = 2\nframes = 1\n"
    source.write_text("frames=1\n")
    assert "legacy.py:1: unformatted" in run(*CHECK, "--quick", expect=1)


@pytest.mark.parametrize(
    ("before", "after"),
    [
        (', "TID251",', ","),
        ('"torch.load".msg', '"torch.some_other_api".msg'),
        ("[tool.ruff.lint]", '[tool.ruff.lint]\nignore = ["F821"]'),
        (
            "[tool.ruff.lint.per-file-ignores]",
            '[tool.ruff.lint.per-file-ignores]\n"*.py" = ["TID251"]',
        ),
        ("[tool.ruff]", "[tool.ruff]\nforce-exclude = true"),
        ("[tool.pyright]", "[tool.pyright]\nreportAssignmentType = false"),
        (
            "[tool.pyright]",
            '[tool.pyright]\nexecutionEnvironments = [{root = ".", reportAssignmentType = false}]',
        ),
        ("enableTypeIgnoreComments = false", "enableTypeIgnoreComments = true"),
        ('typeCheckingMode = "basic"', 'typeCheckingMode = "off"'),
    ],
)
def test_staged_policy_cannot_be_weakened(repo, before, after):
    config = repo / "pyproject.toml"
    original = config.read_text()
    assert before in original
    config.write_text(original.replace(before, after))
    run("git", "add", "pyproject.toml")
    config.write_text(original)
    run(*CHECK, "--quick")
    assert "pyproject.toml" in run(*CHECK, "--staged", "--quick", expect=1)


def test_policy_allows_stricter_rules_and_unrelated_settings(repo):
    config = repo / "pyproject.toml"
    updated = config.read_text().replace('"E9",', '"E9", "E402",')
    config.write_text(updated + "\n[tool.example]\nbranch = true\n")
    run(*CHECK, "--quick")


@pytest.mark.parametrize(
    "directive",
    [
        "pragma: no cover",
        "pragma: no branch",
        "fmt: skip",
        "type: ignore[assignment]",
        "ruff: noqa: F821",
        "fmt: off",
        "pyright: ignore[reportAssignmentType]",
    ],
)
def test_suppression_directives_do_not_pass_as_review_comments(repo, directive):
    (repo / "feature.py").write_text(f"frames = 1  # {directive}\n")
    assert "suppression" in run(*CHECK, "--quick", expect=1)


def test_changed_coverage_excludes_tests_and_requires_branch_data(repo):
    import json

    shutil.copy(ROOT / "scripts/coverage_check.py", "scripts")
    app = Path("MouseTrackerV1")
    (app / "tests").mkdir(parents=True)
    (app / "tests/test_demo.py").write_text("def test_demo(): pass\n")
    path = app / "demo.py"
    path.write_text("def demo(ok):\n    if ok:\n        return 1\n    return 0\n")
    data = {
        "meta": {"branch_coverage": True},
        "totals": dict(covered_lines=3, num_statements=4, covered_branches=1, num_branches=2),
        "files": {path.as_posix(): dict(executed_lines=[1, 2, 3], missing_lines=[4])},
    }
    report = Path("coverage.json")
    report.write_text(json.dumps(data))
    command = [sys.executable, "scripts/coverage_check.py", "--report", str(report)]
    assert "uncovered changed lines [4]" in run(*command, expect=1)
    run("git", "add", str(path))
    assert "3/4 (75.0%" in run(*command, "--minimum", "75")
    data["meta"]["branch_coverage"] = False
    report.write_text(json.dumps(data))
    assert "branch coverage" in run(*command, expect=1)
    data["meta"]["branch_coverage"] = True
    data["files"].clear()
    report.write_text(json.dumps(data))
    assert "No coverage data" in run(*command, expect=1)


def test_health_reports_new_complexity_size_and_duplicate_bodies(repo):
    shutil.copy(ROOT / "scripts/code_health.py", "scripts")
    app = Path("MouseTrackerV1")
    app.mkdir()
    command = [sys.executable, "scripts/code_health.py"]
    assert "Review " not in run(*command)
    body = "".join(f"    if n == {i}: return {i}\n" for i in range(10))
    (app / "demo.py").write_text("def one(n):\n" + body + "def two(n):\n" + body + "\n" * 1000)
    method = "    def run(self, n):\n" + "".join(f"    {line}" for line in body.splitlines(True))
    (app / "tasks.py").write_text(f"class First:\n{method}class Second:\n{method}")
    result = run(*command)
    assert "tasks.py:First.run complexity" in result
    assert "tasks.py:Second.run complexity" in result
    assert "demo.py:one complexity" in result
    assert "demo.py lines" in result
    assert "Duplicate body" in result


@pytest.mark.parametrize("source", ["from PIL import ImageMath as math", "import PIL._imagingmath"])
def test_reject_affected_pillow_api(repo, source):
    (repo / "image_ops.py").write_text(source + "\n")
    assert "TID251" in run(*CHECK, "--quick", expect=1)
