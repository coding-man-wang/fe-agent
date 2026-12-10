"""Explicit task-boundary recovery for a sealed v1.9.6 benchmark session.

Use v1.7 prepare for upstream preparation. No automatic resume or implicit model
invocation on inspect/preflight. New proposals require new interactive approval.
"""
from __future__ import annotations

import argparse
import asyncio
import inspect
import sys

from apps.agent_cli.harness_v1_7 import ROOT, emit, interactive_approve, load_inputs
from agent_core.harness.run_control import (
    HarnessBlocked, activate, digest, exclusive_session, session_directory,
)
from agent_core.harness.workflow_recovery import (
    WorkflowRecoveryError, WorkflowRunControl, build_contract, inspect_resume,
    reserve_continuation, require,
)


def _assert_workflow_hook():
    from agent_core.benchmark.full_execution import FullExecutionBenchmarkService
    code = inspect.getsource(FullExecutionBenchmarkService.run)
    for marker in ("prepare_workflow(", "workflow_start.seed_execution_artifacts(", "workflow_start.reused_task_ids"):
        require(marker in code, "native_workflow_hook_missing")


async def main_async(args):
    if args.command in {"run", "resume"}:
        require(args.execute, "explicit_execute_required")
    native, repo, policy, runner, case, _, prepared, baseline = load_inputs(args)
    _assert_workflow_hook()
    require(policy.approval_mode == "interactive", "interactive_approval_required")
    contract = build_contract(root=ROOT, repository=repo, policy=policy, case=case,
                              prepared=prepared, baseline=baseline)
    stop = getattr(args, "stop_before_task", None)
    if stop is not None:
        require(stop in {d["task_id"] for d in contract["tasks"]}, "unknown_stop_task")
    if args.command == "preflight":
        emit({"status": "passed", "version": "1.9.6", "case_id": case.case_id,
              "revision": policy.revision, "baseline_run_id": prepared.baseline_run_id,
              "policy_sha256": digest(policy.json()), "contract_sha256": digest(contract),
              "task_ids": [d["task_id"] for d in contract["tasks"]], "model_calls_started": False,
              "approval_mode": policy.approval_mode, "automatic_workflow_resume": False,
              "compressed_execution_resume_supported": False})
        return 0
    plan = None
    if args.command in {"inspect", "resume"}:
        parent = session_directory(ROOT, args.session_id)
        require(parent.is_dir() and not parent.is_symlink(), "parent_session_missing")
        with exclusive_session(parent):
            plan = inspect_resume(root=ROOT, repository=repo, policy=policy,
                                  contract=contract, session_id=args.session_id)
            if args.command == "inspect":
                emit(plan.public())
                return 0
            require(args.confirm == plan.confirmation, "resume_confirmation_mismatch")
            require(stop not in plan.reused_task_ids, "stop_task_already_reused")
            ctl = WorkflowRunControl(root=ROOT, repository=repo, policy=policy, contract=contract,
                                     resume_plan=plan, stop_before_task=stop, approver=interactive_approve)
            # Persist the reservation before any provider call. If the child is
            # interrupted before sealing, fail closed rather than branch history.
            reserve_continuation(root=ROOT, plan=plan, child_session_id=ctl.session_id,
                                 confirmation=args.confirm)
    else:
        ctl = WorkflowRunControl(root=ROOT, repository=repo, policy=policy, contract=contract,
                                 stop_before_task=stop, approver=interactive_approve)
    print("V196_SESSION_ID=" + ctl.session_id, flush=True)
    print("V196_REPORT_DIR=" + str(ctl.directory), flush=True)
    if plan:
        emit({"status": "resume_reserved", "parent_session_id": plan.parent_session_id,
              "reused_task_ids": plan.reused_task_ids, "next_task_id": plan.next_task_id,
              "resume_revision": plan.revision, "approval_reused": False})
    with exclusive_session(ctl.directory):
        try:
            with activate(ctl):
                record = await native._execute_prepared_run(
                    fe_agent_root=ROOT, benchmark_repository=repo, runner=runner,
                    case=case, prepared=prepared, baseline=baseline, mode="baseline")
        except BaseException as exc:
            emit(ctl.finish(error=exc))
            if isinstance(exc, (KeyboardInterrupt, asyncio.CancelledError, SystemExit)):
                raise
            return 2
        summary = ctl.finish(record)
        emit(summary)
        return 0 if summary["verdict"]["category"] == "accepted" else 2


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    for name in ("preflight", "run", "inspect", "resume"):
        p = sub.add_parser(name)
        p.add_argument("--repository", required=True)
        p.add_argument("--policy", required=True)
        if name in {"inspect", "resume"}:
            p.add_argument("--session-id", required=True)
        if name in {"run", "resume"}:
            p.add_argument("--execute", action="store_true")
            p.add_argument("--stop-before-task", help="Explicit fault injection at a task boundary; exit 2 is expected")
        if name == "resume":
            p.add_argument("--confirm", required=True, help="Exact confirmation digest from inspect")
    args = parser.parse_args()
    try:
        return asyncio.run(main_async(args))
    except (WorkflowRecoveryError, HarnessBlocked) as exc:
        emit({"status": "blocked", "reason": exc.code, "error_type": type(exc).__name__,
              "automatic_retry": False})
        return 2
    except Exception as exc:
        # Do not dump provider/credential-bearing input into the audit log.
        print(f"V196_BLOCKED: {type(exc).__name__}: {exc}", file=sys.stderr, flush=True)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
