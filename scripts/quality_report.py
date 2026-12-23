"""Build a self-contained monitoring dashboard from local reports, retaining 30 snapshots."""

import argparse
import json
import math
import sys
import xml.etree.ElementTree as ET
from datetime import datetime, timezone
from html import escape
from pathlib import Path

SOURCES = (
    "tests.xml",
    "coverage.json",
    "performance.json",
    "reliability.json",
    "dependencies.json",
    "stress.xml",
    "model.json",
)


def read_source(path):
    if path.suffix == ".xml":
        root = ET.parse(path).getroot()
        suites = [root] if root.tag == "testsuite" else root.findall("testsuite")
        stats = {
            k: sum(int(s.attrib[k]) for s in suites)
            for k in ("tests", "errors", "failures", "skipped")
        }
        for tag, key in (("failure", "failures"), ("error", "errors"), ("skipped", "skipped")):
            if len(root.findall(f".//testcase/{tag}")) > stats[key]:
                raise ValueError(f"JUnit undercounts {key}")
        passed = stats["tests"] - sum(stats[k] for k in ("errors", "failures", "skipped"))
        if passed < 0 or min(stats.values()) < 0:
            raise ValueError("Invalid JUnit counts")
        status = "fail" if not passed or stats["errors"] or stats["failures"] else "pass"
        if status == "pass" and stats["skipped"]:
            status = "warn"
        return dict(status=status, metrics=dict(passed=passed, **stats), findings=[])
    data = json.loads(path.read_text(encoding="utf-8"))
    if path.name == "coverage.json":
        totals = data["totals"]
        metrics = {}
        for key, covered in (("statements", "covered_lines"), ("branches", "covered_branches")):
            count, hit = totals["num_" + key], totals[covered]
            if count <= 0 or not 0 <= hit <= count:
                raise ValueError("Invalid coverage totals")
            metrics[key + "_pct"] = round(100 * hit / count, 2)
        return dict(status="pass", metrics=metrics, findings=[])
    status, metrics, findings = data["status"], data["metrics"], data["findings"]
    if (
        status not in ("pass", "fail", "warn")
        or not isinstance(metrics, dict)
        or (status != "fail" and not metrics)
        or any(type(v) not in (int, float) or not math.isfinite(v) for v in metrics.values())
        or not isinstance(findings, list)
        or not all(isinstance(v, str) for v in findings)
    ):
        raise ValueError("Invalid monitoring report")
    if (
        status != "fail"
        and path.name == "reliability.json"
        and (metrics["failed_runs"] or metrics["runs"] < 1 or metrics["tests"] < 1)
    ):
        raise ValueError("Reliability status contradicts test counts")
    if status == "pass" and (
        findings
        or any(
            metrics.get(key)
            for key in (
                "skipped",
                "leftovers",
                "slow",
                "intermittent",
                "orphan_workers",
                "vulnerabilities",
            )
        )
    ):
        raise ValueError("Passing status contradicts monitoring findings")
    return dict(status=status, metrics=metrics, findings=findings)


def collect(folder, required):
    reports = {}
    for name in SOURCES:
        path = folder / name
        if not path.exists() and name not in required:
            continue
        try:
            reports[name] = read_source(path)
        except (OSError, ValueError, TypeError, KeyError, OverflowError, ET.ParseError) as exc:
            reports[name] = dict(status="fail", metrics={}, findings=[str(exc)])
    return reports


STYLE = """
body{margin:3rem auto;max-width:70rem;padding:0 1rem;font:16px/1.5 system-ui;color:#182c42}
h1{margin:0;font-size:2rem}h2{font-size:1.2rem;margin-top:2rem}
table{width:100%;border-collapse:collapse;font-variant-numeric:tabular-nums}
th,td{text-align:left;padding:.55rem;border-bottom:1px solid #d9e2ec}
th{background:#edf3f8}a{color:#115e88}summary{cursor:pointer}
.pass{color:#126547}.fail{color:#ad2135}.warn{color:#985004}
small{color:#4c6279;letter-spacing:.1em;font-weight:650}li{overflow-wrap:anywhere}
body{padding:0 1.25rem 4rem}label,summary{cursor:pointer;font-weight:600}
section{border-top:1px solid #c8d6e0;margin-top:1.25rem;overflow-x:auto}
section h2{margin:1rem 0;display:flex;align-items:baseline;gap:.6rem}
section h2 a{margin-left:auto;font-size:.9rem}section h2 span{font-size:.8rem}
details{padding:1rem;background:#fff6dd;border-radius:.4rem;margin-bottom:.75rem}
details ul{margin-bottom:0}input{accent-color:#115e88}
#issues:checked~section[data-status="pass"]{display:none}
nav{display:flex;gap:.75rem;flex-wrap:wrap;margin:1rem 0}
nav a{padding:.45rem .7rem;background:#edf3f8;border-radius:.4rem;text-decoration:none}
nav a:hover,nav a:focus{outline:2px solid #115e88}
#issues:checked~nav a.pass{display:none}
@media(max-width:48rem){body{margin:1.5rem auto}th,td{font-size:.9rem;padding:.4rem}}
"""


def render(snapshot, history, source_folder=None):
    reports = snapshot["reports"]
    html = [
        '<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">',
        f"<title>Mouse Pose Suite quality report</title><style>{STYLE}</style><body>",
        "<small>MOUSE POSE SUITE</small><h1>Quality report</h1>",
        f'<p>{escape(snapshot["time"])} · <b class="{snapshot["status"]}">{snapshot["status"].upper()}</b></p>',
    ]
    if snapshot.get("history_warning"):
        html.append("<p>Previous history could not be read. Showing current results only.</p>")
    missing = [Path(n).stem for n in SOURCES if n not in reports]
    if missing:
        html.append("<p>Reports unavailable for " + ", ".join(missing) + ".</p>")
    if any(info["status"] != "pass" for info in reports.values()):
        html.append(
            '<input type="checkbox" id="issues"> <label for="issues">Show only warnings and failures</label>'
        )
    html.append("<nav>")
    for name, info in reports.items():
        key = Path(name).stem
        html.append(
            f'<a class="{info["status"]}" href="#{key}">{key.title()} · {info["status"].upper()}</a>'
        )
    html.append("</nav>")
    for name, info in reports.items():
        status = info["status"]
        key = Path(name).stem
        href = (source_folder / name).resolve().as_uri() if source_folder else name
        html.append(
            f'<section id="{key}" data-status="{status}"><h2>{key.title()} '
            f'<span class="{status}">{status.upper()}</span>'
            f'<a href="{escape(href)}">Open {Path(name).suffix[1:].upper()}</a></h2>'
        )
        if info["findings"]:
            html.append(f"<details open><summary>Findings ({len(info['findings'])})</summary><ul>")
            html.extend(f"<li>{escape(message)}</li>" for message in info["findings"])
            html.append("</ul></details>")
        prior = [item for item in history if name in item["reports"]][-4:]
        if info["metrics"]:
            headings = "".join(f"<th>{escape(item['time'][:16])}</th>" for item in prior)
            html.append(f"<table><tr><th>Metric</th>{headings}<th>Latest</th></tr>")
            for key, value in info["metrics"].items():
                cells = [item["reports"][name]["metrics"].get(key) for item in prior] + [value]
                formatted = "".join(
                    f"<td>{v:.4g}</td>" if type(v) in (int, float) else "<td>—</td>" for v in cells
                )
                html.append(f"<tr><td>{escape(key.replace('_', ' '))}</td>{formatted}</tr>")
            html.append("</table>")
        html.append("</section>")
    return "\n".join([*html, "</body></html>"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path, default=Path("output/monitoring"))
    parser.add_argument(
        "--desktop",
        action="store_true",
        help="Also save Mouse Pose Quality Dashboard.html on the Desktop",
    )
    parser.add_argument("--previous", type=Path, help="Previous dashboard.json from another run")
    parser.add_argument("--require", nargs="+", choices=SOURCES, default=[])
    args = parser.parse_args()
    folder = args.directory
    reports = collect(folder, args.require)
    if not reports:
        parser.error("No monitoring reports found")
    status = max((item["status"] for item in reports.values()), key=["pass", "warn", "fail"].index)
    snapshot = dict(
        time=datetime.now(timezone.utc).isoformat(timespec="seconds"),
        status=status,
        reports=reports,
        history_warning=False,
    )
    target = folder / "dashboard.json"
    source = args.previous or target
    history = []
    if source.exists() or args.previous:
        try:
            data = json.loads(source.read_text(encoding="utf-8"))
            history = [*data["history"][-28:], data["current"]]
            for entry in history:
                datetime.fromisoformat(entry["time"])
                if not all(
                    isinstance(report["metrics"], dict) for report in entry["reports"].values()
                ):
                    raise ValueError("Invalid historical metrics")
            json.dumps(history, allow_nan=False)
        except (OSError, ValueError, KeyError, TypeError, AttributeError):
            history = []
            snapshot["history_warning"] = True
            if status == "pass":
                snapshot["status"] = status = "warn"
    page = render(snapshot, history)
    folder.mkdir(exist_ok=True, parents=True)
    target.write_text(
        json.dumps(dict(current=snapshot, history=history), indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    (folder / "index.html").write_text(page, encoding="utf-8")
    print(status, (folder / "index.html").resolve())
    if args.desktop:
        desktop = Path.home() / "Desktop" / "Mouse Pose Quality Dashboard.html"
        desktop.write_text(render(snapshot, history, folder), encoding="utf-8")
        print(desktop)
    return int(status == "fail")


if __name__ == "__main__":
    sys.exit(main())
