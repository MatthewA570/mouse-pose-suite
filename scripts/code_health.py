"""Report growing complexity, oversized modules and duplicate function bodies."""

import argparse
import ast
import re
import tempfile
from collections import defaultdict
from pathlib import Path

from quality import ROOT, diagnostics, git, paths, snapshot


def named_functions(tree: ast.AST, prefix: str = ""):
    for node in ast.iter_child_nodes(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            name = prefix + node.name
            if not isinstance(node, ast.ClassDef):
                yield name, node
            yield from named_functions(node, name + ".")
        else:
            yield from named_functions(node, prefix)


def metrics(directory: Path, files: list[Path]):
    scores = {}
    copies = defaultdict(list)
    functions = {}
    for path in files:
        source = (directory / path).read_text(encoding="utf-8-sig")
        size = len(source.splitlines())
        if size > 1000:
            scores[f"{path} lines"] = size
        tree = ast.parse(source)
        for qualified_name, node in named_functions(tree):
            location = f"{path}:{qualified_name}"
            functions[path, node.lineno] = location
            if len(node.body) >= 10:
                body = tuple(ast.dump(statement) for statement in node.body)
                copies[body].append(location)
    if files:
        for issue in diagnostics(
            directory,
            files,
            "ruff",
            "check",
            "--isolated",
            "--select",
            "C901",
            "--output-format=json",
            "--ignore-noqa",
        ):
            match = re.search(r"\((\d+) > \d+\)", issue.message)
            if not match:
                raise ValueError(f"Unexpected Ruff diagnostic: {issue}")
            name = functions[issue.path, issue.line] + " complexity"
            scores[name] = max(scores.get(name, 0), int(match[1]))
    for locations in copies.values():
        if len(locations) > 1:
            scores["Duplicate body: " + ", ".join(sorted(locations))] = len(locations)
    return scores


def report(base: str):
    revision = (
        git("rev-parse", "--verify", "--end-of-options", f"{base}^{{commit}}").decode().strip()
    )
    old = paths("ls-tree", "-r", "-z", "--name-only", revision, "--", "MouseTrackerV1")
    current = paths(
        "ls-files", "--cached", "--others", "--exclude-standard", "-z", "--", "MouseTrackerV1"
    )
    current = [p for p in current if (ROOT / p).is_file()]
    with tempfile.TemporaryDirectory() as scratch:

        def inspect(name, paths_to_read, ref):
            folder = Path(scratch).resolve() / name
            folder.mkdir()
            sources = [p for p in paths_to_read if "tests" not in p.parts]
            files = snapshot(folder, sources, ref, (ROOT / "pyproject.toml").read_bytes())
            return metrics(folder, files)

        before = inspect("before", old, revision)
        after = inspect("after", current, None)
    print(f"Code health vs {revision[:12]}: {len(after)} findings, previously {len(before)}")
    for name, value in sorted(after.items()):
        if value > before.get(name, 0):
            print(f"Review {name}: {before.get(name, 'below threshold')} -> {value}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", default="HEAD")
    report(parser.parse_args().base)
