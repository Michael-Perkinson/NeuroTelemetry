"""Run a frozen selection against a target checkout; fail closed on test errors."""

import argparse
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path
from xml.etree import ElementTree

SUITES = {
    "nt-excel-safe": [
        "tests/acceptance/test_raw_layout.py",
        "tests/test_export_data.py",
    ],
    "nt-trace-flags": ["tests/test_photometry_report.py"],
    "nt-photo-residual": [
        "tests/test_photometry_report.py",
        "tests/test_photometry_peaks.py",
    ],
    "nt-psd-split": [
        "tests/test_respiratory_psd_analysis.py",
        "tests/test_pressure_controller_psd.py",
    ],
}


def run() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("task_id", choices=SUITES)
    parser.add_argument("--repo-root", type=Path, required=True)
    parser.add_argument("--output-json", type=Path, required=True)
    args = parser.parse_args()
    task_id = args.task_id
    tests = SUITES[task_id]
    with tempfile.TemporaryDirectory() as folder:
        xml = Path(folder) / "results.xml"
        result = subprocess.run(
            [sys.executable, "-m", "pytest", "-q", f"--junitxml={xml}", *tests],
            cwd=args.repo_root,
            env={**os.environ, "MPLBACKEND": "Agg", "QT_QPA_PLATFORM": "offscreen"},
        )
        cases = ElementTree.parse(xml).findall(".//testcase")
    executed = [case for case in cases if case.find("skipped") is None]
    failed = [
        f"{case.get('classname')}::{case.get('name')}"
        for case in executed
        if case.find("failure") is not None or case.find("error") is not None
    ]
    if (
        not executed
        or result.returncode not in (0, 1)
        or (result.returncode and not failed)
    ):
        raise SystemExit("Acceptance did not complete normally")
    payload = {
        "schema_version": 1,
        "task_id": task_id,
        "executed_test_count": len(executed),
        "failed_test_ids": sorted(failed),
        "flaky_test_ids": [],
    }
    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    args.output_json.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    raise SystemExit(result.returncode)


if __name__ == "__main__":
    run()
