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
