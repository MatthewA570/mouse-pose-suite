"""Check repository rules and compare Python diagnostics with a Git revision."""

import argparse
import ast
import io
import json
import os
import re
import subprocess
import sys
import tempfile
import tokenize
from collections import Counter
from functools import lru_cache
from pathlib import Path
from typing import NamedTuple

ROOT = Path(__file__).resolve().parents[1]
APP = Path("MouseTrackerV1/mouse_pose_suite")
CALCULATIONS = {
    APP / name
    for name in (
        "common/arena.py",
        "common/labels.py",
        "common/pose_csv.py",
        "tools/dataset_merge/merge.py",
        "tools/label_editor/mujan_io.py",
        "tools/quality_check/convert.py",
        "tools/quality_check/outlier.py",
        "tools/zone_csv/occupancy.py",
    )
}
MEDIA = {
    ".pt",
    ".pth",
    ".ckpt",
    ".onnx",
    ".engine",
    ".safetensors",
    ".avi",
    ".mp4",
    ".mov",
    ".mkv",
    ".webm",
    ".m4v",
    ".wmv",
    ".mpg",
    ".mpeg",
}
LOCAL_ONLY = {"output", "runs", "video", "data", "dataset", "research-archive"}
UI_MODULES = {"view", "canvas", "legacy", "qt_compat", "arena_dialog", "main_window", "widgets"}
EXTRA_RULES = "E4,E7,F,I,B,S110,S112"


class Finding(NamedTuple):
    path: Path
    line: int
    rule: str
    message: str

    def __str__(self):
        return f"{self.path.as_posix()}:{self.line}: {self.rule} {self.message}"


def git(*args: str) -> bytes:
    return subprocess.check_output(["git", *args], cwd=ROOT)


def paths(*args: str) -> list[Path]:
    return [Path(os.fsdecode(name)) for name in git(*args).split(b"\0") if name]


def snapshot(directory: Path, files: list[Path], revision: str | None, config: bytes):
    (directory / "pyproject.toml").write_bytes(config)
    sources = []
    for path in files:
        if path.suffix not in (".py", ".pyi"):
            continue
        if revision is None:
            source = ROOT / path
            if source.is_symlink() or not source.resolve().is_relative_to(ROOT):
                raise ValueError(f"Expected a local Python source file: {path}")
            data = source.read_bytes()
        else:
            data = git("cat-file", "blob", f"{revision}:{path.as_posix()}")
        destination = directory / path
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_bytes(data)
        sources.append(path)
    return sources


def check_imports(path: Path, source: str):
    for node in ast.walk(ast.parse(source)):
        if isinstance(node, ast.Import):
            names = [alias.name for alias in node.names]
        elif isinstance(node, ast.ImportFrom):
            names = [f"{node.module or ''}.{alias.name}" for alias in node.names]
        else:
            continue
        for name in names:
            if name.startswith(("PyQt", "PySide", "qtpy")) or UI_MODULES.intersection(
                name.split(".")
            ):
                yield Finding(
                    path, node.lineno, "UI", "Keep calculations independent of Qt and views"
                )


def comments(path: Path, source: str):
    for token in tokenize.generate_tokens(io.StringIO(source).readline):
        if token.type != tokenize.COMMENT or (
            token.start == (1, 0) and token.string.startswith("#!")
        ):
            continue
        if re.match(r"#\s*pyright\s*:", token.string, re.I):
            yield Finding(
                path,
                token.start[0],
                "suppression",
                "Fix the type issue or review the project settings",
            )
        else:
            yield Finding(path, token.start[0], "review", token.string)


def diagnostics(directory: Path, files: list[Path], *command: str):
    names = [f"./{p.as_posix()}" for p in files]
    result = subprocess.run([*command, *names], cwd=directory, stdout=subprocess.PIPE)
    if result.returncode not in (0, 1):
        raise RuntimeError(f"{command[0]} exited {result.returncode}: {result.stdout.decode()}")
    data = json.loads(result.stdout)
    if isinstance(data, dict):
        analyzed = data["summary"]["filesAnalyzed"]
        if analyzed != len(files):
            raise RuntimeError(
                f"Pyright checked {analyzed} of {len(files)} files. Check the pinned version and exclusions."
            )
        data = data["generalDiagnostics"]
    if result.returncode and not data:
        raise RuntimeError(f"{command[0]} failed without diagnostics")
    for item in data:
        if "filename" in item:
            yield Finding(
                Path(item["filename"]).relative_to(directory),
                item["location"]["row"],
                item["code"],
                item["message"] or "Run ruff format on this file",
            )
        elif item["severity"] == "error":
            yield Finding(
                Path(item["file"]).relative_to(directory),
                item["range"]["start"]["line"] + 1,
                item.get("rule", "pyright"),
                item["message"],
            )


def findings(directory: Path, files: list[Path], types: bool):
    if not files:
        return
    yield from diagnostics(
        directory,
        files,
        "ruff",
        "check",
        "--output-format=json",
        "--ignore-noqa",
        "--extend-select",
        EXTRA_RULES,
    )
    yield from diagnostics(directory, files, "ruff", "format", "--check", "--output-format=json")
    if types:
        yield from diagnostics(
            directory, files, "pyright", "--outputjson", "--pythonpath", sys.executable
        )
    for path in files:
        yield from comments(path, (directory / path).read_text(encoding="utf-8-sig"))


@lru_cache(maxsize=8)
def source_lines(path: Path) -> list[str]:
    return path.read_text(encoding="utf-8-sig").splitlines()


def fingerprint(directory: Path, issue: Finding):
    line = ""
    if issue.rule not in ("unformatted", "review"):
        lines = source_lines(directory / issue.path)
        if 0 < issue.line <= len(lines):
            line = lines[issue.line - 1].strip()
    return issue.path, issue.rule, issue.message, line


def check(base: str, staged: bool, types: bool) -> int:
    revision = (
        git("rev-parse", "--verify", "--end-of-options", f"{base}^{{commit}}").decode().strip()
    )
    old = paths("ls-tree", "-r", "-z", "--name-only", revision)
    if staged:
        current = paths("ls-files", "--cached", "-z")
        config = git("cat-file", "blob", ":pyproject.toml")
    else:
        current = [
            p
            for p in paths("ls-files", "--cached", "--others", "--exclude-standard", "-z")
            if (ROOT / p).exists() or (ROOT / p).is_symlink()
        ]
        config = (ROOT / "pyproject.toml").read_bytes()
    blocked = [p for p in current if p.suffix.lower() in MEDIA or p.parts[0].lower() in LOCAL_ONLY]
    if blocked:
        for path in blocked:
            print(f"{path}: Keep recordings, weights, data and generated output out of Git.")
        return 1

    with tempfile.TemporaryDirectory() as scratch:
        before, after = Path(scratch).resolve() / "base", Path(scratch).resolve() / "current"
        before.mkdir()
        after.mkdir()
        files = snapshot(after, current, "" if staged else None, config)
        if not files:
            raise ValueError("No Python sources found")
        violations = list(diagnostics(after, files, "ruff", "check", "--output-format=json"))
        if not violations:
            for path in CALCULATIONS.intersection(files):
                violations.extend(
                    check_imports(path, (after / path).read_text(encoding="utf-8-sig"))
                )
        if violations:
            for issue in violations:
                print(issue)
            return 1

        previous = snapshot(before, old, revision, config)
        known = Counter(fingerprint(before, f) for f in findings(before, previous, types))
        failures = 0
        reviews = 0
        for issue in findings(after, files, types):
            key = fingerprint(after, issue)
            if known[key]:
                known[key] -= 1
                continue
            if issue.rule == "review":
                reviews += 1
            else:
                failures += 1
            print(issue)
        scope = "Ruff, boundaries, files" + (", Pyright" if types else "")
        print(
            f"{scope} across {len(files)} Python files vs {revision[:12]}: {failures} new failures, {reviews} comments to review"
        )
        return int(failures > 0)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--base", default="HEAD", help="Git revision to compare against (default HEAD)"
    )
    parser.add_argument("--staged", action="store_true", help="Read the Git index only")
    parser.add_argument("--quick", action="store_true", help="Omit Pyright for the local hook")
    args = parser.parse_args()
    try:
        return check(args.base, args.staged, not args.quick)
    except (OSError, subprocess.CalledProcessError, RuntimeError, ValueError) as exc:
        print(f"Quality check could not run: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
