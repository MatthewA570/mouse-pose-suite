import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
REQUIREMENTS = ("MouseTrackerV1/mouse_pose_suite/requirements.txt", "requirements-dev.txt")
WORKFLOWS = (".github/workflows/quality.yml", ".github/workflows/monitoring.yml")
GUIDES = ("README.md", "MouseTrackerV1/README.md")


def names(path):
    lines = (ROOT / path).read_text(encoding="utf-8").splitlines()
    found = (re.match(r"[A-Za-z0-9._-]+", line.strip()) for line in lines)
    return {re.sub(r"[-_.]+", "-", match.group()).lower() for match in found if match}


def test_every_requirement_has_a_pinned_version():
    pins = (ROOT / "constraints.txt").read_text(encoding="utf-8")
    pinned = {
        re.sub(r"[-_.]+", "-", name).lower()
        for name in re.findall(r"^([A-Za-z0-9._-]+)==", pins, re.MULTILINE)
    }
    for path in REQUIREMENTS:
        assert names(path) <= pinned, path


def test_guides_and_workflows_install_the_same_python_and_pins():
    version = (ROOT / ".python-version").read_text(encoding="utf-8").strip()
    for path in GUIDES:
        text = (ROOT / path).read_text(encoding="utf-8")
        assert f"python{version} -m venv" in text and f"py -{version} -m venv" in text, path
    for path in WORKFLOWS:
        text = (ROOT / path).read_text(encoding="utf-8")
        assert set(re.findall(r'python-version: "?([^"\n]+)"?', text)) == {version}, path
    for path in GUIDES + WORKFLOWS:
        installs = [
            line
            for line in (ROOT / path).read_text(encoding="utf-8").splitlines()
            if "pip install" in line and ("requirements" in line or "torch" in line)
        ]
        assert installs, path
        for line in installs:
            assert re.search(r"-c (\.\./)?constraints\.txt", line), line
