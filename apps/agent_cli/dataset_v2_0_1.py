"""Dataset-only CLI; no LLM calls, no legacy Runtime changes."""
from __future__ import annotations

import argparse
import json
import sys
import tempfile
import uuid
from collections import Counter
from pathlib import Path

from agent_core.benchmark.dataset_v2 import Dataset, DatasetError
from agent_core.benchmark.dataset_quality import validate_repository, validate_patches, run_calibration

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_DATASET = ROOT / "benchmark" / "dataset_v2"


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dataset", type=Path, default=DEFAULT_DATASET)
    p.add_argument("--expect-manifest", help="Optional external SHA-256 pin in addition to manifest.sha256")
    sub = p.add_subparsers(dest="command", required=True)
    sub.add_parser("list", help="List public case metadata (no oracle/answers)")
    check = sub.add_parser("check", help="Validate contract; optionally validate pinned Git tree and all patches")
    check.add_argument("--repository", type=Path)
    check.add_argument("--work-root", type=Path, default=Path(tempfile.gettempdir()) / "fa2")
    quality = sub.add_parser("quality", help="Calibrate trusted baseline/reference/mutant fixtures; zero model calls")
    quality.add_argument("--repository", type=Path, required=True)
    quality.add_argument("--work-root", type=Path, default=Path(tempfile.gettempdir()) / "fa2")
    quality.add_argument("--report-dir", type=Path)
    quality.add_argument("--timeout-seconds", type=int, default=240)
    selection = quality.add_mutually_exclusive_group()
    selection.add_argument("--all", action="store_true")
    selection.add_argument("--split", choices=["regression", "development", "holdout"])
    selection.add_argument("--case", action="append", dest="case_ids")
    a = p.parse_args(argv)
    try:
        d = Dataset(a.dataset, expected_manifest_sha256=a.expect_manifest)
        common = {"dataset_id":d.manifest.dataset_id,"manifest_sha256":d.manifest_sha256,
                  "repository_revision":d.manifest.repository_revision,"case_count":len(d.cases),
                  "splits":dict(Counter(c.row.split for c in d.cases.values())),
                  "outcomes":dict(Counter(c.oracle.expected_outcome for c in d.cases.values())),
                  "model_calls":0}
        if a.command == "list":
            output = {**common,"cases":[{"case_id":c.input.case_id,"title":c.input.title,"split":c.row.split,
                                          "category":c.row.category,"difficulty":c.row.difficulty} for c in d.cases.values()]}
        elif a.command == "check":
            output = {**common,"status":"contract_passed","patch_validation":"not_run"}
            if a.repository:
                output["repository"] = validate_repository(d, a.repository)
                output["patch_case_count"] = len(validate_patches(d, a.repository, a.work_root))
                output["patch_validation"] = "passed"
        else:
            cases = d.select(split=a.split, case_ids=a.case_ids, all_cases=a.all)
            report_dir = a.report_dir or ROOT / ".fe-agent" / "benchmark" / "dataset_v2" / uuid.uuid4().hex[:12]
            print(f"Quality report: {report_dir}", flush=True)
            report = run_calibration(d, a.repository, a.work_root, report_dir, cases, timeout_seconds=a.timeout_seconds)
            output = {**common,"status":"quality_passed" if report["all_selected_passed"] else "quality_not_passed",
                      "selected_case_count":report["selected_case_count"],"passed_count":report["passed_count"],
                      "report":str(report_dir / "report.json")}
            print(json.dumps(output,ensure_ascii=False,indent=2))
            return 0 if report["all_selected_passed"] else 1
        print(json.dumps(output,ensure_ascii=False,indent=2))
        return 0
    except (DatasetError, OSError, RuntimeError) as exc:
        print(f"Dataset blocked: {type(exc).__name__}: {exc}",file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
