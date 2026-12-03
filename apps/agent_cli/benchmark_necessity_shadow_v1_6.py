"""Run only fresh preparation for P2e; never consume candidate or execute patches.

Uses the existing fresh upstream pipeline, including baseline Change Surface
acceptance. Does not overwrite PreparedExecutionInput or invoke Full Execution.
"""
from __future__ import annotations

import argparse
import asyncio
import json
import hashlib
import os
from pathlib import Path
import sys

from agent_core.agentic_retrieval.necessity import NecessityPolicy


def check_environment(env):
    policy = NecessityPolicy.from_env(env)
    if not policy.enabled:
        raise ValueError("set FE_AGENT_V16_NECESSITY=1 or compare")
    if any(env.get(k, "").strip() for k in ("FE_AGENT_V16_ABLATION_TASK", "FE_AGENT_V16_ABLATION_DROP", "FE_AGENT_V16_ABLATION_KEEP")):
        raise ValueError("clear all ablation settings before P2e")
    policy.validate_mode(mode=env.get("FE_AGENT_V16_MODE", "off").strip().lower(),
        artifact_pair=env.get("FE_AGENT_V16_ARTIFACT_PAIR", "0").strip() == "1",
        shadow_surface=env.get("FE_AGENT_V16_SURFACE_SHADOW", "0").strip() == "1",
        ablation=None, frozen=bool(env.get("FE_AGENT_V16_FROZEN_DIR", "").strip()),
        semantic=env.get("FE_AGENT_V16_ENABLE_SEMANTIC") == "1")
    return policy


def write_inventory(report, *, case, prepared, baseline):
    # Bind to the actual logical plan used by _prepare_fresh, not to a previous
    # run's task numbering or a filename heuristic. Only task types are exported.
    if (baseline.run_id != prepared.baseline_run_id or
            baseline.base_commit_sha != case.base_commit_sha or baseline.task_plan is None):
        raise ValueError("fresh inventory identity mismatch")
    entries = [(t.task_id, t.task_type) for t in baseline.task_plan.tasks]
    tasks = dict(entries)
    if (not tasks or len(tasks) != len(entries) or
            any(kind not in {"investigation", "code_change", "test", "verification"} for kind in tasks.values())):
        raise ValueError("invalid fresh task inventory")
    manifest = {"schema_version":1,"case_id":case.case_id,"revision":case.base_commit_sha,
        "report_sha256":hashlib.sha256(report.read_bytes()).hexdigest(),
        "source":f"Logical task plan from fresh baseline {baseline.run_id}; task types only, no Oracle.",
        "tasks":tasks}
    path = report.with_name("necessity-task-inventory.json")
    with path.open("x", encoding="utf-8", newline="\n") as stream:
        json.dump(manifest, stream, ensure_ascii=False, indent=2); stream.write("\n")
    return path


async def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--case-id", required=True)
    p.add_argument("--benchmark-repository", required=True, type=Path)
    args = p.parse_args(argv)
    check_environment(os.environ)
    # Import the verified existing fresh preparation entry point, not main().
    from apps.agent_cli.benchmark_v1_1_run import _prepare_fresh, create_benchmark_runner
    from agent_core.harness.coordinator import HarnessV1Coordinator
    import inspect
    source = inspect.getsource(HarnessV1Coordinator.resolve_change_surface)
    if not all(name in source for name in ("capture_shadow_surface_input", "observe_shadow_surface")):
        raise RuntimeError("P2b Coordinator hooks missing; run P2b preflight first")
    root = Path(__file__).resolve().parents[2]
    repo = args.benchmark_repository.resolve(strict=True)
    runner = create_benchmark_runner(fe_agent_root=root, benchmark_repository=repo)
    case = runner.case_loader.load(args.case_id)
    prepared = await _prepare_fresh(runner=runner, case=case, benchmark_repository=repo, fe_agent_root=root)
    directory = root / ".fe-agent" / "benchmark" / "harness" / prepared.baseline_run_id
    report = directory / "agentic-retrieval-v1_6.jsonl"
    if not report.is_file():
        raise RuntimeError("P2e report missing")
    baseline = runner.run_store.load(prepared.baseline_run_id)
    inventory = write_inventory(report, case=case, prepared=prepared, baseline=baseline)
    print(json.dumps({"stage": "fresh_upstream_only", "case_id": args.case_id,
        "baseline_run_id": prepared.baseline_run_id, "report": str(report),
        "trace": str(directory / "trace.jsonl"), "task_inventory": str(inventory), "baseline_surface_status": prepared.surface_evaluation.status,
        "prepared_input_saved": False, "full_execution_started": False,
        "write_authorization_granted": False}, ensure_ascii=True))
    return 0


if __name__ == "__main__":
    # Only this CLI's streams; don't change global package import behavior.
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="backslashreplace")
    raise SystemExit(asyncio.run(main()))
