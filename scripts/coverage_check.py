"""Report application coverage and check executable lines added since a Git revision."""

import argparse
import json
import re
import sys
from pathlib import Path

from quality import ROOT, git, paths


def changed_lines(base: str) -> dict[str, set[int]]:
    revision = (
        git("rev-parse", "--verify", "--end-of-options", f"{base}^{{commit}}").decode().strip()
    )
    scope = ["--", "MouseTrackerV1/*.py", ":(exclude)MouseTrackerV1/tests/**"]
    tracked = paths(
        "diff", "--name-only", "--no-renames", "--diff-filter=AMT", "-z", revision, *scope
    )
    changed = {}
    for path in tracked:
        patch = git("diff", "--no-ext-diff", "--no-color", "--unified=0", revision, "--", str(path))
        lines = set()
        for start, length in re.findall(rb"^@@ -\d+(?:,\d+)? \+(\d+)(?:,(\d+))? @@", patch, re.M):
            lines.update(range(int(start), int(start) + int(length or 1)))
        changed[path.as_posix()] = lines
    for path in paths("ls-files", "--others", "--exclude-standard", "-z", *scope):
        changed[path.as_posix()] = set(range(1, len((ROOT / path).read_bytes().splitlines()) + 1))
    return changed


def check(report, changed: dict[str, set[int]], minimum: int) -> int:
    totals = report["totals"]
    if not report["meta"]["branch_coverage"] or not totals["num_statements"]:
        raise ValueError("Run the full suite with branch coverage enabled")
    print(
        f"Application: {totals['covered_lines']}/{totals['num_statements']} statements, "
        f"{totals['covered_branches']}/{totals['num_branches']} branches"
    )
    total = missed = 0
    for name, lines in changed.items():
        if name not in report["files"]:
            raise ValueError(f"No coverage data for {name}")
        data = report["files"][name]
        missing = lines.intersection(data["missing_lines"])
        missed += len(missing)
        total += len(missing) + len(lines.intersection(data["executed_lines"]))
        if missing:
            print(f"{name}: uncovered changed lines {sorted(missing)}")
    if not total:
        print("No changed executable application lines")
        return 0
    percent = 100 * (total - missed) / total
    print(f"Changed statements: {total - missed}/{total} ({percent:.1f}%, minimum {minimum}%)")
    return int(percent < minimum)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", default="HEAD")
    parser.add_argument("--report", type=Path, default=Path("output/coverage.json"))
    parser.add_argument("--minimum", type=int, default=80)
    args = parser.parse_args()
    if not 0 <= args.minimum <= 100:
        parser.error("Minimum must be between 0 and 100")
    sys.exit(check(json.loads(args.report.read_text()), changed_lines(args.base), args.minimum))
