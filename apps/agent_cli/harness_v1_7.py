"""Opt-in v1.7 supervisor for the existing full execution benchmark."""
from __future__ import annotations

import argparse
import asyncio
import inspect
import json
import os
from pathlib import Path
import sys

from agent_core.harness.run_control import (
    HarnessBlocked, RunControl, RunPolicy, activate, changed_paths, exclusive_session,
    head, inspect_session, recover_proposal, session_directory, digest,
)

ROOT = Path(__file__).resolve().parents[2]


def emit(value):
    print(json.dumps(value, ensure_ascii=True, indent=2, allow_nan=False), flush=True)


def assert_hooks():
    from agent_core.benchmark.full_execution import FullExecutionBenchmarkService
    from agent_core.benchmark.model_usage import MeteredLLM
    from agent_core.benchmark.execution_store import FullExecutionRunStore
    from agent_core.coding.workspace_execution import WorkspaceExecutionService
    checks = [
        (FullExecutionBenchmarkService.run, ("run_control.bind(self, case)", "run_control.task_start(",
          "run_control.authorize(proposal,", "run_control.authorize(repaired_proposal,", "run_control.before_commit(",
          "run_control.after_commit(", 'run_control.check("before_hidden_acceptance")', 'run_control.check("before_final_verification")')),
        (MeteredLLM.chat, ("control.before_provider(", "control.after_provider(", "asyncio.timeout(timeout)")),
        (FullExecutionRunStore.save, ("control.record_saved(",)),
        (WorkspaceExecutionService.execute, ("control.before_apply(",)),
    ]
    for method, needles in checks:
        source = inspect.getsource(method)
        if any(n not in source for n in needles):
            raise RuntimeError(f"v1.7 hook missing: {method.__qualname__}; run install-v17.py --check-installed")


def load_inputs(args, *, need_prepared=True):
    # Existing module loads .env; reject nonbaseline v1.6 modes after import.
    from apps.agent_cli import benchmark_v1_1_run as native
    assert_hooks()
    if os.getenv("FE_AGENT_V16_MODE", "off").strip().lower() not in ("", "off"):
        raise RuntimeError("FE_AGENT_V16_MODE must be off for v1.7 baseline execution")
    repo = Path(args.repository).resolve(strict=True)
    policy = RunPolicy.load(args.policy)
    if head(repo) != policy.revision or changed_paths(repo):
        raise RuntimeError("benchmark repository is dirty or at a different revision")
    native.NodeModulesWorkspaceProvisioner(dependency_source_root=repo).require_source_ready()
    runner = native.create_benchmark_runner(fe_agent_root=ROOT, benchmark_repository=repo)
    case = runner.case_loader.load(policy.case_id)
    if case.base_commit_sha != policy.revision:
        raise RuntimeError("case and policy revision differ")
    store = native.PreparedExecutionInputStore(fe_agent_root=ROOT)
    prepared = store.load_optional(case=case)
    if prepared is None:
        index = native.RepositoryFileIndexer().build(repo)
        prepared = native.HistoricalPreparedExecutionFinder(fe_agent_root=ROOT, repository_index=index).find_latest_passed(case=case)
    if prepared is None and need_prepared:
        raise RuntimeError("No passed Prepared Input. Run prepare explicitly; no model call was made by this command.")
    baseline = None
    if prepared is not None:
        prepared.validate_for_case(case)
        baseline = runner.run_store.load(prepared.baseline_run_id)
        if not all((baseline.task_plan, baseline.requirement_spec, baseline.technical_spec, baseline.project_context)):
            raise RuntimeError("Prepared baseline is incomplete")
    return native, repo, policy, runner, case, store, prepared, baseline


def interactive_approve(identity, review, folder):
    print("\n=== v1.7 proposal approval ===", flush=True)
    emit(identity)
    print("Review the local proposal before approval:", folder / "proposal.json", flush=True)
    print("This approves the exact proposal and revision, not future repairs.", flush=True)
    if not sys.stdin.isatty():
        print("No interactive terminal; approval denied.", flush=True)
        return False
    try:
        answer = input("Type APPROVE " + identity["proposal_sha256"][:16] + " to approve: ")
    except (EOFError, KeyboardInterrupt):
        return False
    return answer.strip() == "APPROVE " + identity["proposal_sha256"][:16]


async def main_async(args):
    if args.command == "inspect":
        with exclusive_session(session_directory(ROOT, args.session_id)):
            emit(inspect_session(ROOT, args.session_id))
        return 0
    if args.command == "recover":
        emit(await recover_proposal(root=ROOT, session_id=args.session_id, proposal_id=args.proposal_id,
                                    action=args.action, confirmation=args.confirm))
        return 0
    native, repo, policy, runner, case, store, prepared, baseline = load_inputs(args, need_prepared=args.command != "prepare")
    if args.command == "prepare":
        if prepared is None:
            if not args.execute:
                raise RuntimeError("Preparing may call models; explicitly pass --execute")
            print("Preparing upstream outside v1.7 full execution budget; no patch execution", flush=True)
            prepared = await native._prepare_fresh(runner=runner, case=case, benchmark_repository=repo, fe_agent_root=ROOT)
            prepared.validate_for_case(case)
        store.save(prepared)
        emit({"status": "prepared", "baseline_run_id": prepared.baseline_run_id, "source": prepared.source})
        return 0
    if args.command == "preflight":
        emit({"status": "passed", "case_id": policy.case_id, "revision": policy.revision, "policy_sha256": digest(policy.json()),
              "baseline_run_id": prepared.baseline_run_id, "prepared_source": prepared.source,
              "approval_mode": policy.approval_mode, "approved_paths": policy.approved_paths, "model_calls_started": False})
        return 0
    if not args.execute:
        raise RuntimeError("Full execution may call models and modify isolated worktrees; pass --execute explicitly")
    ctl = RunControl(root=ROOT, repository=repo, policy=policy, approver=interactive_approve)
    print("V17_SESSION_ID=" + ctl.session_id, flush=True)
    print("V17_REPORT_DIR=" + str(ctl.directory), flush=True)
    with exclusive_session(ctl.directory):
        try:
            with activate(ctl):
                record = await native._execute_prepared_run(fe_agent_root=ROOT, benchmark_repository=repo,
                    runner=runner, case=case, prepared=prepared, baseline=baseline, mode="baseline")
        except BaseException as exc:
            summary = ctl.finish(error=exc)
            emit(summary)
            if isinstance(exc, (KeyboardInterrupt, asyncio.CancelledError, SystemExit)):
                raise
            return 2
        summary = ctl.finish(record)
        emit(summary)
        return 0 if summary["verdict"]["category"] == "accepted" else 2


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    for name in ("preflight", "prepare", "run"):
        p = sub.add_parser(name)
        p.add_argument("--repository", required=True)
        p.add_argument("--policy", required=True)
        if name != "preflight":
            p.add_argument("--execute", action="store_true")
    p = sub.add_parser("inspect")
    p.add_argument("--session-id", required=True)
    p = sub.add_parser("recover")
    p.add_argument("--session-id", required=True)
    p.add_argument("--proposal-id", required=True)
    p.add_argument("--action", choices=("inspect", "resume", "rollback"), default="inspect")
    p.add_argument("--confirm")
    args = parser.parse_args()
    try:
        return asyncio.run(main_async(args))
    except Exception as exc:
        # Keep original exception in local terminal, not audit log; no provider retry.
        print(f"V17_BLOCKED: {type(exc).__name__}: {exc}", file=sys.stderr, flush=True)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
