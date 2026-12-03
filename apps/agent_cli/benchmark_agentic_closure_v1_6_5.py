"""One-command upstream-only multi-case experiment; never save prepared input or patch.

The optional host approval enables isolated candidate surface consumption only.
Oracle evaluation is performed AFTER _prepare_fresh returns, never in the prompt.
"""

from __future__ import annotations
import argparse
import asyncio
import inspect
import json
import os
from pathlib import Path
import sys
from datetime import datetime, timezone
from agent_core.agentic_retrieval.catalog import assert_clean_revision, head_revision
from agent_core.agentic_retrieval.closure import (
    HostOptions,
    RequiredEvidence,
    Approval,
    host_options,
    validate_host,
)
from apps.agent_cli.benchmark_necessity_shadow_v1_6 import (
    check_environment,
    write_inventory,
)


def check_closure_environment(env):
    policy = check_environment(env)
    if env.get("FE_AGENT_V16_CLOSURE") != "1" or policy.mode != "1":
        raise ValueError("set FE_AGENT_V16_CLOSURE=1 and FE_AGENT_V16_NECESSITY=1")
    return policy


def dump_new(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8", newline="\n") as f:
        json.dump(data, f, ensure_ascii=False, indent=2, allow_nan=False)
        f.write("\n")


async def run_one(*, root, repo, case_id, options):
    from apps.agent_cli.benchmark_v1_1_run import (
        _prepare_fresh,
        create_benchmark_runner,
    )
    from agent_core.harness.coordinator import HarnessV1Coordinator

    if "select_surface_before_store" not in inspect.getsource(
        HarnessV1Coordinator.resolve_change_surface
    ):
        raise RuntimeError("v1.6.5 coordinator patch not installed")
    runner = create_benchmark_runner(fe_agent_root=root, benchmark_repository=repo)
    case = runner.case_loader.load(case_id)
    assert_clean_revision(repo, case.base_commit_sha)

    validate_host(options, case.base_commit_sha)
    with host_options(options):
        prepared = await _prepare_fresh(
            runner=runner, case=case, benchmark_repository=repo, fe_agent_root=root
        )
    folder = root / ".fe-agent" / "benchmark" / "harness" / prepared.baseline_run_id
    report = folder / "agentic-retrieval-v1_6.jsonl"
    baseline = runner.run_store.load(prepared.baseline_run_id)
    inventory = write_inventory(report, case=case, prepared=prepared, baseline=baseline)
    from agent_core.benchmark.agentic_quality_evaluator import (
        read_jsonl,
        oracle_from_case,
        inventory_from_trace,
    )
    from agent_core.benchmark.closure_evaluator import evaluate_closure

    rows = read_jsonl(report)
    selected = [
        r["task_id"]
        for r in rows
        if r.get("guarded_consumption", {}).get("selected") == "candidate"
    ]
    if options.required_evidence:
        observed = {r["task_id"] for r in rows if "artifact_pair" in r}
        if not set(options.required_evidence.tasks) <= observed:
            raise ValueError("host-required evidence task absent from actual run")
    outcome = {
        "case_id": case_id,
        "report": str(report),
        "trace": str(folder / "trace.jsonl"),
        "inventory": str(inventory),
        "guarded_candidate_tasks": selected,
        "prepared_input_saved": False,
        "full_execution_started": False,
        "write_authorization_granted": False,
    }
    if options.approval:
        outcome["verdict"] = "guarded_consumed" if selected else "guarded_fallback"
        outcome["quality"] = (
            None  # P2c rejects candidate consumption; never relabel audit rows.
        )
    else:
        quality = evaluate_closure(
            rows,
            oracle_from_case(case.model_dump(mode="json")),
            expected_inventory=inventory_from_trace(read_jsonl(folder / "trace.jsonl")),
        )
        out = folder / "closure-quality.json"
        dump_new(out, quality)
        outcome.update(
            verdict=quality["verdict"],
            quality=str(out),
            investigation=quality["investigation"]["coverage"],
            surface=quality["change_surface"]["coverage"],
            role_recall_delta=quality["closure"]["role_recall_delta"],
        )
    return outcome


async def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--case-id", action="append", default=[])
    p.add_argument("--all-matching", action="store_true")
    p.add_argument("--benchmark-repository", type=Path, required=True)
    p.add_argument("--required-evidence", type=Path)
    p.add_argument("--approval", type=Path)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args(argv)
    check_closure_environment(os.environ)
    root = Path(__file__).resolve().parents[2]
    repo = args.benchmark_repository.resolve(strict=True)
    revision = head_revision(repo)
    assert_clean_revision(repo, revision)
    ids = list(args.case_id)
    if args.all_matching:
        if ids:
            p.error("choose --case-id or --all-matching")
        ids = [
            v["case_id"]
            for f in sorted((root / "benchmark" / "runnable").glob("CASE-*.json"))
            if (v := json.loads(f.read_text(encoding="utf-8-sig"))).get(
                "base_commit_sha"
            )
            == revision
        ]
    if not ids or len(ids) != len(set(ids)) or len(ids) > 30:
        p.error("select 1-30 distinct matching cases")
    if (args.approval or args.required_evidence) and len(ids) != 1:
        p.error("host options require one case")
    options = HostOptions(
        required_evidence=(
            RequiredEvidence.model_validate_json(
                args.required_evidence.read_text(encoding="utf-8-sig")
            )
            if args.required_evidence
            else None
        ),
        approval=(
            Approval.model_validate_json(args.approval.read_text(encoding="utf-8-sig"))
            if args.approval
            else None
        ),
    )
    validate_host(options, revision)
    if args.output.exists():
        p.error("output already exists")
    if args.output.resolve().is_relative_to(repo):
        p.error("output must be outside benchmark repository")
    results = []
    report_root = root / ".fe-agent" / "benchmark" / "harness"
    for cid in ids:
        before = {
            p.resolve() for p in report_root.rglob("agentic-retrieval-v1_6.jsonl")
        }
        try:
            result = await run_one(root=root, repo=repo, case_id=cid, options=options)
        except Exception as exc:
            result = {
                "case_id": cid,
                "verdict": "experiment_failed",
                "error_type": type(exc).__name__,
                "error": str(exc)[:500],
                "partial_reports": sorted(
                    str(p.resolve())
                    for p in report_root.rglob("agentic-retrieval-v1_6.jsonl")
                    if p.resolve() not in before
                ),
            }
        results.append(result)
        print(json.dumps(result, ensure_ascii=True), flush=True)
    dump_new(
        args.output,
        {
            "schema_version": 1,
            "revision": revision,
            "created_at": datetime.now(timezone.utc).isoformat(),
            "cases": results,
            "full_execution_started": False,
            "write_authorization_granted": False,
        },
    )
    return 2 if any(r["verdict"] == "experiment_failed" for r in results) else 0


if __name__ == "__main__":
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="backslashreplace")
    raise SystemExit(asyncio.run(main()))
