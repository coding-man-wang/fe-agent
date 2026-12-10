"""Deterministic recovery tests. No real provider or benchmark repository writes.

The boundary fixture isolates native task execution; the native_proof test below
uses the project's actual proposal/reviewer/stores/artifact builder.
"""
from __future__ import annotations

import copy
import hashlib
import json
import os
import subprocess
import tempfile
from pathlib import Path
from types import SimpleNamespace as NS
from uuid import uuid4

import pytest

from agent_core.harness import workflow_recovery as wr
from agent_core.harness.run_control import (
    AuditLog, HarnessBlocked, RunPolicy, atomic_json, digest, git as native_git, head, load_json,
)


def git(root, *args):
    """Preserve the native Git operation; show stderr on fixture failures."""
    try:
        return native_git(root, *args)
    except subprocess.CalledProcessError as exc:
        stderr = (exc.stderr or b"").decode("utf-8", errors="replace").strip()
        raise RuntimeError(
            f"Git fixture command failed (exit {exc.returncode}): {args!r}\n"
            f"repository={root}\nGit stderr: {stderr or '<empty>'}"
        ) from exc


@pytest.fixture
def recovery_tmp_path():
    """Keep the real runtime directory layout, but avoid pytest's long names.

    A 64-character workspace ID and the runtime state hierarchy already use
    considerable path length. Use a unique short root instead of appending the
    test name, pytest session number and fixture counter. Optional override is
    only for tests on machines with an unusually long TEMP path.
    """
    parent = os.getenv("FE_AGENT_TEST_TMPDIR") or None
    if parent is not None:
        parent = str(Path(parent).resolve(strict=True))
    with tempfile.TemporaryDirectory(prefix="fa196-", dir=parent) as directory:
        yield Path(directory).resolve(strict=True)


class Model:
    def __init__(self, data):
        self.data = copy.deepcopy(data)
        self.__dict__.update(self.data)

    def model_dump(self, *, mode="json"):
        return copy.deepcopy(self.data)


class Meter:
    """Deterministic model meter; audit admission/finish uses real RunControl."""
    def __init__(self):
        self.entries = []

    def mark(self):
        return len(self.entries)

    def snapshot(self, start=0):
        rows = self.entries[start:]
        unknown = sum(r["status"] != "succeeded" or r["total_tokens"] is None for r in rows)
        return {"calls": len(rows), "known_total_tokens": sum(r["total_tokens"] or 0 for r in rows),
                "usage_missing_calls": unknown, "in_flight_calls": 0,
                "succeeded_calls": sum(r["status"] == "succeeded" for r in rows),
                "failed_calls": sum(r["status"] == "failed" for r in rows)}

    def bill(self, ctl, count=20, *, fail=False):
        ctl.before_provider(self, NS(model_dump_json=lambda: "{}"))
        entry = {"status": "failed" if fail else "succeeded", "latency_ms": 1,
                 "prompt_tokens": None if fail else count-1, "completion_tokens": None if fail else 1,
                 "total_tokens": None if fail else count, "error_type": "TimeoutError" if fail else None}
        self.entries.append(entry)
        ctl.after_provider(self, entry)


TASKS = [
    {"task_id": "T1", "task_type": "investigation", "depends_on": [], "coalesced_task_ids": []},
    {"task_id": "T2", "task_type": "code_change", "depends_on": ["T1"], "coalesced_task_ids": []},
    {"task_id": "T3", "task_type": "code_change", "depends_on": ["T2"], "coalesced_task_ids": []},
    {"task_id": "T4", "task_type": "test", "depends_on": ["T3"], "coalesced_task_ids": []},
    {"task_id": "T5", "task_type": "verification", "depends_on": ["T4"], "coalesced_task_ids": []},
]
COMPRESSION = {"logical_task_count": 5, "execution_task_count": 5, "coalesced_task_count": 0, "groups": []}
BASELINE = "b"*32
TARGET = "src/components/New.vue"


def put(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    atomic_json(path, value)


def init_repo(tmp_path):
    repo = tmp_path / "repo"
    repo.mkdir()
    git(repo, "init")
    git(repo, "config", "user.name", "Workflow Test")
    git(repo, "config", "user.email", "workflow@example.invalid")
    git(repo, "config", "core.autocrlf", "false")
    # Only the disposable test repository is configured; never touch global Git.
    if os.name == "nt":
        git(repo, "config", "--local", "core.longpaths", "true")
    (repo / "src/components").mkdir(parents=True)
    (repo / "src/components/Existing.vue").write_bytes(b"<template>old</template>\n")
    git(repo, "add", ".")
    git(repo, "commit", "-m", "base")
    return repo


def make_inputs(tmp_path, monkeypatch):
    root = tmp_path / "agent"
    root.mkdir()
    repo = init_repo(tmp_path)
    revision = head(repo)
    policy = RunPolicy(case_id="CASE-016", revision=revision, approval_mode="interactive",
                       approved_paths=(TARGET, "src/components/Existing.vue", "tests/unit/New.test.ts"),
                       max_provider_attempts=10, max_task_attempts=5, max_total_tokens=1000, max_task_tokens=500)
    # The setup below emulates the native prepared-input model instances, not
    # their planning algorithms. Hashing, budget enforcement and audit are real.
    case = Model({"case_id": policy.case_id, "base_commit_sha": revision})
    task_plan = Model({"tasks": TASKS})
    compression = NS(execution_task_plan=task_plan, summary=Model(COMPRESSION))
    req, spec = Model({"req": "fixture"}), Model({"spec": "fixture"})
    args = dict(case=case, task_plan=task_plan, compression=compression, requirement=req,
                technical_spec=spec, engineering_rules=[], task_surfaces={})
    artifacts = root / f".fe-agent/benchmark/harness/{BASELINE}/artifacts/T1"
    put(artifacts / "fixture.json", {"fixture": True})
    monkeypatch.setattr(wr, "plan_descriptors", lambda c: copy.deepcopy(TASKS))
    monkeypatch.setattr(wr, "engine_identity", lambda r: "engine-v196")
    monkeypatch.setattr(wr, "model_identity", lambda: "model-v196")
    monkeypatch.setattr(wr, "production_policy_identity", lambda r: "grant-v196")
    contract = {"schema_version": 1, "case_id": policy.case_id, "base_revision": revision,
                "baseline_run_id": BASELINE, "policy_sha256": digest(policy.json()),
                "case_sha256": digest(case.data), "logical_plan_sha256": digest(task_plan.data),
                "execution_plan_sha256": digest(task_plan.data), "compression_sha256": digest(COMPRESSION),
                "requirement_sha256": digest(req.data), "technical_spec_sha256": digest(spec.data),
                "engineering_rules_sha256": digest([]), "task_surfaces_sha256": digest({}), "tasks": TASKS,
                "engine_sha256": "engine-v196", "model_config_sha256": "model-v196", "production_grant_sha256": "grant-v196",
                "upstream_artifacts_sha256": wr._hash_tree(root, [f".fe-agent/benchmark/harness/{BASELINE}/artifacts"], suffixes={".json"})}
    return NS(root=root, repo=repo, policy=policy, contract=contract, args=args)


def control(env, *, plan=None, stop=None):
    ctl = wr.WorkflowRunControl(root=env.root, repository=env.repo, policy=env.policy,
                                contract=env.contract, resume_plan=plan, stop_before_task=stop,
                                approver=lambda *_: True)
    rid = uuid4().hex
    run_root = env.root / wr._runtime_prefix(rid)
    (run_root / "state").mkdir(parents=True)
    service = NS(run_id=rid, run_root=run_root, workspace_root=run_root/"worktrees",
                 fe_agent_root=env.root, benchmark_repository=env.repo, context_policy_mode="baseline",
                 experimental_context_active=False, model_usage_meter=Meter(), baseline_run_id=BASELINE)
    ctl.bind(service, env.args["case"])
    return ctl, service


def start(env, ctl, service):
    return ctl.prepare_workflow(service=service, **env.args)


def record(ctl, *, tasks, revision, workspace, failed=True, error="TimeoutError: fixture"):
    obj = Model({"run_id": ctl.full_run_id, "case_id": ctl.policy.case_id, "baseline_run_id": BASELINE,
                 "base_commit_sha": ctl.policy.revision, "context_policy_mode": "baseline",
                 "execution_plan_compression": COMPRESSION, "status": "failed" if failed else "completed",
                 "tasks": tasks, "final_commit_sha": revision, "final_workspace_root": str(workspace),
                 "model_usage": ctl.meter.snapshot(), "error": error if failed else None,
                 "evaluation": None if failed else {"status": "passed", "verification_passed": True,
                                                   "hidden_acceptance_passed": True, "forbidden_change_hits": []}})
    path = ctl.root / wr._record_path(ctl.full_run_id)
    put(path, obj.data)
    ctl.record_saved(obj, path)
    return obj


def task_start(ctl, idx, revision):
    ctl.task_start(NS(**TASKS[idx]), revision)


def inspect(env, ctl):
    return wr.inspect_resume(root=env.root, repository=env.repo, policy=env.policy,
                             contract=env.contract, session_id=ctl.session_id)


def stub_commit_proof(*, root, repository, policy, session_id, run_id, task, events, descriptor):
    """Separate isolated native-proof double for boundary tests, not production code."""
    wid, pid = task["workspace_id"], task["proposal_id"]
    ws_rel = wr._runtime_prefix(run_id)+"/state/.fe-agent/runtime/git_workspaces/"+wid+".json"
    workspace = Path(wr._json(root, ws_rel)["worktree_path"])
    assert head(workspace) == task["commit_sha"]
    if wr.changed_paths(workspace):
        raise wr.WorkflowRecoveryError("historical_workspace_changed")
    artifact_rel = wr._runtime_prefix(run_id)+f"/harness/artifacts/{task['task_id']}/execution.json"
    hashes = {p: wr._sha_file(root, p) for p in (ws_rel, artifact_rel)}
    return {"task_id": task["task_id"], "task_sha256": digest(task), "kind": "committed",
            "base_revision": task["base_commit_sha"], "result_revision": task["commit_sha"],
            "proposal_id": pid, "artifact_path": artifact_rel, "evidence_sha256": hashes}


def fixture_commit(env, ctl, *, idx, revision, path=TARGET):
    task_start(ctl, idx, revision)
    ctl.meter.bill(ctl, 100)
    task_id = TASKS[idx]["task_id"]
    wid, pid = uuid4().hex*2, uuid4().hex*2
    workspace = ctl.run_root / "worktrees" / wid
    workspace.parent.mkdir(parents=True, exist_ok=True)
    git(env.repo, "worktree", "add", "-b", f"fixture/{wid[:12]}", str(workspace), revision)
    (workspace/path).parent.mkdir(parents=True, exist_ok=True)
    (workspace/path).write_bytes(b"<template>new</template>\n")
    git(workspace, "add", path)
    git(workspace, "commit", "-m", task_id)
    commit = head(workspace)
    # Synthetic native events, only for tests of the outer recovery state machine.
    ctl.approvals[pid] = {}
    ctl.applied.add(pid)
    for name in ("approval_granted", "patch_apply_started", "commit_admitted", "commit_observed"):
        ctl.audit.append(name, proposal_id=pid)
    put(ctl.run_root/f"state/.fe-agent/runtime/git_workspaces/{wid}.json", {"worktree_path": str(workspace)})
    put(ctl.run_root/f"harness/artifacts/{task_id}/execution.json", {"task_id": task_id, "artifact_type": "execution",
                                                                    "payload": {"result_revision": commit}})
    t = {"task_id": task_id, "task_type": TASKS[idx]["task_type"], "status": "completed",
         "base_commit_sha": revision, "context_revision": revision, "commit_sha": commit,
         "workspace_id": wid, "proposal_id": pid}
    return t, commit, workspace


@pytest.fixture
def stopped(recovery_tmp_path, monkeypatch):
    env = make_inputs(recovery_tmp_path, monkeypatch)
    monkeypatch.setattr(wr, "committed_task_proof", stub_commit_proof)
    ctl, service = control(env, stop="T4")
    start(env, ctl, service)
    task_start(ctl, 0, env.policy.revision)
    t1 = {"task_id": "T1", "task_type": "investigation", "status": "skipped_non_code_task"}
    t2, revision, ws = fixture_commit(env, ctl, idx=1, revision=env.policy.revision)
    task_start(ctl, 2, revision)
    ctl.meter.bill(ctl, 20)
    t3 = {"task_id": "T3", "task_type": "code_change", "status": "skipped_no_change",
          "execution_disposition": "no_change_required", "base_commit_sha": revision, "context_revision": revision}
    put(ctl.run_root/"harness/artifacts/T3/surface.json", {"task_id": "T3", "artifact_type": "change_surface",
                  "payload": {"task_id": "T3", "execution_disposition": "no_change_required"}})
    with pytest.raises(HarnessBlocked, match=wr.STOP_CODE):
        task_start(ctl, 3, revision)
    obj = record(ctl, tasks=[t1,t2,t3], revision=revision, workspace=ws, error="HarnessBlocked: harness_v17:"+wr.STOP_CODE)
    summary = ctl.finish(obj)
    assert summary["workflow"]["local_evidence_available"]
    return env, ctl, revision, ws, [t1,t2,t3]


def test_inspect_and_resume_prefix_rechecks_trailing_noop(stopped):
    env, parent, revision, ws, records = stopped
    plan = inspect(env, parent)
    assert plan.revision == revision
    assert plan.reused_task_ids == ["T1", "T2"]
    assert plan.next_task_id == "T3"  # trailing no-op must be evaluated again
    assert plan.history.total == wr.Usage(2, 120, 0)
    assert plan.history.approvals == 1
    assert plan.confirmation == inspect(env, parent).confirmation
    child, service = control(env, plan=plan)
    with pytest.raises(wr.WorkflowRecoveryError, match="confirmation"):
        wr.reserve_continuation(root=env.root, plan=plan, child_session_id=child.session_id, confirmation="wrong")
    wr.reserve_continuation(root=env.root, plan=plan, child_session_id=child.session_id, confirmation=plan.confirmation)
    restored = start(env, child, service)
    assert restored.reused_task_ids == {"T1", "T2"}
    assert restored.task_records == records[:2]
    assert restored.current_root != ws and head(restored.current_root) == revision
    assert (restored.current_root/TARGET).is_file()
    assert not child.approvals and not child.applied and child.meter.mark() == 0
    assert head(env.repo) == env.policy.revision and not (env.repo/TARGET).exists()
    with pytest.raises(wr.WorkflowRecoveryError, match="already_continued"):
        inspect(env, parent)


def test_multi_generation_resume_budget_and_proofs(stopped):
    env, parent, revision, _, records = stopped
    plan = inspect(env, parent)
    child, service = control(env, plan=plan, stop="T4")
    wr.reserve_continuation(root=env.root, plan=plan, child_session_id=child.session_id, confirmation=plan.confirmation)
    restored = start(env, child, service)
    # Simulate the native seed hook for the isolated proof double.
    for artifact in restored.artifacts:
        put(child.run_root/f"harness/artifacts/{artifact['task_id']}/execution.json", artifact)
    t3, rev2, ws2 = fixture_commit(env, child, idx=2, revision=restored.revision, path="src/components/Existing.vue")
    with pytest.raises(HarnessBlocked):
        task_start(child, 3, rev2)
    obj = record(child, tasks=[*restored.task_records, t3], revision=rev2, workspace=ws2,
                 error="HarnessBlocked: harness_v17:"+wr.STOP_CODE)
    summary = child.finish(obj)
    assert summary["workflow"]["cumulative_budget"]["total"]["known_total_tokens"] == 220
    next_plan = inspect(env, child)
    assert next_plan.reused_task_ids == ["T1", "T2", "T3"]
    assert next_plan.next_task_id == "T4" and next_plan.revision == rev2
    assert next_plan.history.total.calls == 3 and next_plan.history.approvals == 2
    assert next_plan.lineage == [parent.session_id, child.session_id]


@pytest.mark.parametrize("relative", ["workflow.json", "checkpoint.json", "summary.json", "policy.json", "events.jsonl"])
def test_changed_session_evidence_refused(stopped, relative):
    env, ctl, *_ = stopped
    p = ctl.directory/relative
    p.write_bytes(p.read_bytes()+b"\n{}\n")
    with pytest.raises((ValueError, KeyError, wr.WorkflowRecoveryError)):
        inspect(env, ctl)


def test_changed_native_record_refused(stopped):
    env, ctl, *_ = stopped
    p = env.root/wr._record_path(ctl.full_run_id)
    raw = load_json(p); raw["error"] = "tampered"; put(p,raw)
    with pytest.raises(wr.WorkflowRecoveryError, match="seal"):
        inspect(env,ctl)


def test_changed_worktree_refused(stopped):
    env, ctl, _, ws, _ = stopped
    (ws/TARGET).write_bytes(b"external modification")
    with pytest.raises(wr.WorkflowRecoveryError, match="workspace_changed"):
        inspect(env,ctl)


def test_changed_origin_refused(stopped):
    env, ctl, *_ = stopped
    (env.repo/"src/components/Existing.vue").write_bytes(b"external modification")
    with pytest.raises(wr.WorkflowRecoveryError, match="source_revision_or_dirty"):
        inspect(env,ctl)


def test_changed_contract_refused(stopped):
    env, ctl, *_ = stopped
    env.contract = {**env.contract, "logical_plan_sha256": "changed"}
    with pytest.raises(wr.WorkflowRecoveryError, match="contract"):
        inspect(env,ctl)


def test_changed_artifact_refused(stopped):
    env, ctl, *_ = stopped
    p=ctl.run_root/"harness/artifacts/T2/execution.json"
    put(p,{"task_id":"T2", "artifact_type":"execution", "payload":{"fake":True}})
    with pytest.raises(wr.WorkflowRecoveryError, match="checkpoint"):
        inspect(env,ctl)


def test_unsealed_crash_refused(stopped):
    env, ctl, *_ = stopped
    p=ctl.directory/"events.jsonl"
    p.write_bytes(b"\n".join(p.read_bytes().splitlines()[:-1])+b"\n")
    with pytest.raises(wr.WorkflowRecoveryError, match="not_sealed"):
        inspect(env,ctl)


def test_unaccounted_apply_refused(recovery_tmp_path, monkeypatch):
    env=make_inputs(recovery_tmp_path,monkeypatch)
    monkeypatch.setattr(wr,"committed_task_proof",stub_commit_proof)
    ctl,service=control(env);start(env,ctl,service)
    task_start(ctl,0,env.policy.revision)
    t1={"task_id":"T1","task_type":"investigation","status":"skipped_non_code_task"}
    t2,rev,ws=fixture_commit(env,ctl,idx=1,revision=env.policy.revision)
    task_start(ctl,2,rev)
    ctl.audit.append("patch_apply_started",proposal_id="a"*64);ctl.applied.add("a"*64)
    obj=record(ctl,tasks=[t1,t2],revision=rev,workspace=ws);ctl.finish(obj)
    with pytest.raises(wr.WorkflowRecoveryError,match="uncommitted_or_unaccounted"):
        inspect(env,ctl)


@pytest.mark.parametrize("field,value,expected", [
    ("max_provider_attempts", 2, "run_attempt_budget"),
    ("max_total_tokens", 120, "run_token_budget"),
    ("max_task_attempts", 1, "task_attempt_budget"),
    ("max_task_tokens", 20, "task_token_budget"),
    ("max_unknown_attempts", 0, "unknown_usage_budget"),
    ("max_proposals", 1, "proposal_budget"),
    ("max_elapsed_seconds", 100, "elapsed_budget"),
    ("max_active_seconds", 50, "active_elapsed_budget"),
])
def test_cumulative_budget_admission(field,value,expected):
    policy=NS(max_provider_attempts=10,max_total_tokens=1000,max_task_attempts=5,max_task_tokens=500,
              max_unknown_attempts=2,max_proposals=12,max_elapsed_seconds=1000,max_active_seconds=500)
    setattr(policy,field,value)
    ledger=wr.BudgetLedger(wr.Usage(2,120,1),{"T3":wr.Usage(1,20,1)},100,50,50,1)
    assert wr.check_budget(policy,ledger,task_id="T3",provider=True,proposal=True)==expected


def test_failed_provider_attempt_is_charged(stopped):
    env,parent, *_=stopped
    plan=inspect(env,parent);child,service=control(env,plan=plan)
    wr.reserve_continuation(root=env.root,plan=plan,child_session_id=child.session_id,confirmation=plan.confirmation)
    restored=start(env,child,service);task_start(child,2,restored.revision)
    child.meter.bill(child,fail=True)
    assert child._live_ledger().total==wr.Usage(3,120,1)
    assert child._live_ledger().by_task["T3"]==wr.Usage(2,20,1)


def test_missing_final_verification_not_resumable(stopped):
    env,ctl,*_=stopped
    validated=wr._validate_session(root=env.root,repository=env.repo,policy=env.policy,contract=env.contract,session_id=ctl.session_id)
    validated.manifest["contract"]["tasks"]=TASKS[:-1]
    with pytest.raises(wr.WorkflowRecoveryError,match="final_verification"):
        wr._plan_from_validated(root=env.root,repository=env.repo,policy=env.policy,validated=validated)


def test_native_proof(recovery_tmp_path, monkeypatch):
    """Use actual native runtime schemas, reviewer, stores, artifact builder, Git."""
    from agent_core.artifacts.store import JsonTaskArtifactStore
    from agent_core.coding.patch_generation_model import FilePatchProposal, ValidatedFilePatch
    from agent_core.coding.reviewer import PatchReviewer
    from agent_core.coding.approval_store import ApprovalStore
    from agent_core.coding.execution_journal import ExecutionJournalStore
    from agent_core.coding.execution_journal_model import PatchExecutionJournal, FileExecutionRecord
    from agent_core.coding.verification_store import VerificationStore
    from agent_core.coding.verification_record_model import VerificationRunRecord
    from agent_core.coding.verification_model import PatchVerificationResult, VerificationCheck
    from agent_core.coding.completion_store import TaskCompletionStore
    from agent_core.coding.task_completion_model import TaskCompletionRecord
    from agent_core.coding.execution_artifact import TaskExecutionArtifactBuilder
    from agent_core.git.workspace_store import GitWorkspaceStore
    from agent_core.git.workspace_model import GitWorkspaceRecord
    import difflib
    env=make_inputs(recovery_tmp_path,monkeypatch)
    ctl,service=control(env,stop="T3");start(env,ctl,service)
    base=env.policy.revision
    task_start(ctl,0,base)
    t1={"task_id":"T1","task_type":"investigation","status":"skipped_non_code_task"}
    task_start(ctl,1,base);ctl.meter.bill(ctl,100)
    content="<template>new</template>\n";after=hashlib.sha256(content.encode()).hexdigest()
    patch=ValidatedFilePatch(action="create",relative_path=TARGET,expected_sha256=None,after_sha256=after,
         before_content=None,after_content=content,explanation="fixture",unified_diff="".join(difflib.unified_diff([],content.splitlines(keepends=True),fromfile="/dev/null",tofile="b/"+TARGET)))
    proposal=FilePatchProposal(task_id="T2",artifact_id="fixture",context_hash="fixture",patches=[patch])
    review=PatchReviewer().prepare(proposal);pid=review.proposal_id
    wid=uuid4().hex*2;ws=ctl.run_root/"worktrees"/wid;ws.parent.mkdir(parents=True,exist_ok=True)
    branch="fixture/"+wid[:12];git(env.repo,"worktree","add","-b",branch,str(ws),base)
    runtime=ctl.run_root/"state"
    workspace=GitWorkspaceRecord(workspace_id=wid,task_id="T2",proposal_id=pid,repository_root=str(env.repo),base_commit_sha=base,branch_name=branch,worktree_path=str(ws),status="ready")
    GitWorkspaceStore(runtime).save(workspace)
    ctl.authorize(proposal,review,base)
    ApprovalStore(runtime).record_decision(review=review,decision="approved")
    ctl.before_apply(workspace,proposal,review)
    (ws/TARGET).write_bytes(content.encode())
    journal=PatchExecutionJournal(proposal_id=pid,task_id="T2",status="applied",files=[FileExecutionRecord(relative_path=TARGET,action="create",after_sha256=after,status="applied")])
    ExecutionJournalStore(runtime).create(journal)
    check=VerificationCheck(name="lint",status="passed",command_id="lint")
    verification=VerificationRunRecord(proposal_id=pid,task_id="T2",status="succeeded",attempts=1,result=PatchVerificationResult(proposal_id=pid,task_id="T2",status="passed",checks=[check]))
    VerificationStore(runtime).save(verification)
    completion=TaskCompletionRecord(task_id="T2",proposal_id=pid)
    TaskCompletionStore(runtime).save(completion)
    ctl.before_commit(workspace,proposal,review,base)
    git(ws,"add",TARGET);git(ws,"commit","-m","native task fixture");rev=head(ws)
    ctl.after_commit(workspace,proposal,review,base,NS(parent_sha=base,commit_sha=rev))
    artifact=TaskExecutionArtifactBuilder.build(journal=journal,completion=completion,verification=verification,base_revision=base,result_revision=rev)
    JsonTaskArtifactStore(root=ctl.run_root/"harness/artifacts").put_model(task_id="T2",artifact_type="execution",model=artifact,depends_on_task_ids=["T1"])
    t2={"task_id":"T2","task_type":"code_change","status":"completed","base_commit_sha":base,"context_revision":base,"commit_sha":rev,
        "workspace_id":wid,"proposal_id":pid,"proposed_files":[TARGET],"verification_status":"succeeded","completion_status":"completed",
        "verification_checks":[check.model_dump(mode="json")],"executed_verification_command_ids":["lint"],"scheduled_verification_command_ids":["lint"]}
    with pytest.raises(HarnessBlocked):task_start(ctl,2,rev)
    obj=record(ctl,tasks=[t1,t2],revision=rev,workspace=ws,error="HarnessBlocked: harness_v17:"+wr.STOP_CODE)
    assert ctl.finish(obj)["workflow"]["local_evidence_available"]
    plan=inspect(env,ctl);assert plan.reused_task_ids==["T1","T2"]
    child,service=control(env,plan=plan)
    wr.reserve_continuation(root=env.root,plan=plan,child_session_id=child.session_id,confirmation=plan.confirmation)
    restored=start(env,child,service)
    store=JsonTaskArtifactStore(root=child.run_root/"harness/artifacts")
    restored.seed_execution_artifacts(store)
    assert store.latest(task_id="T2",artifact_type="execution").payload==artifact.model_dump(mode="json")
    assert not (child.run_root/"state/.fe-agent/runtime/approvals").exists()
    assert (restored.current_root/TARGET).read_bytes()==content.encode()


def test_commit_scope_and_parent_on_real_git(stopped):
    env, _, revision, _, _ = stopped
    wr._verify_commit(env.repo, env.policy.revision, revision, {TARGET: NS(action="create")})
    with pytest.raises(wr.WorkflowRecoveryError, match="commit_diff_scope_mismatch"):
        wr._verify_commit(env.repo, env.policy.revision, revision, {TARGET: NS(action="modify")})
    with pytest.raises(wr.WorkflowRecoveryError, match="commit_parent_mismatch"):
        wr._verify_commit(env.repo, revision, revision, {TARGET: NS(action="create")})


def test_parent_tamper_after_reservation_blocked(stopped):
    env, parent, _, ws, _ = stopped
    plan = inspect(env, parent)
    child, service = control(env, plan=plan)
    wr.reserve_continuation(root=env.root, plan=plan, child_session_id=child.session_id, confirmation=plan.confirmation)
    (ws/TARGET).write_bytes(b"edited after confirmation")
    with pytest.raises(wr.WorkflowRecoveryError, match="workspace_changed"):
        start(env, child, service)
    assert not service.workspace_root.exists()
    assert child.meter.mark() == 0


def test_no_commit_no_resume(recovery_tmp_path, monkeypatch):
    env = make_inputs(recovery_tmp_path, monkeypatch)
    ctl, service = control(env, stop="T2"); start(env, ctl, service)
    task_start(ctl, 0, env.policy.revision)
    with pytest.raises(HarnessBlocked):
        task_start(ctl, 1, env.policy.revision)
    obj = record(ctl, tasks=[{"task_id":"T1", "task_type":"investigation", "status":"skipped_non_code_task"}],
                 revision=env.policy.revision, workspace=env.repo, error="HarnessBlocked: harness_v17:"+wr.STOP_CODE)
    ctl.finish(obj)
    with pytest.raises(wr.WorkflowRecoveryError, match="no_committed_task"):
        inspect(env, ctl)


def test_contract_rejects_changed_upstream(recovery_tmp_path, monkeypatch):
    env = make_inputs(recovery_tmp_path, monkeypatch)
    ctl, service = control(env)
    path = env.root / f".fe-agent/benchmark/harness/{BASELINE}/artifacts/T1/fixture.json"
    put(path, {"changed": True})
    with pytest.raises(wr.WorkflowRecoveryError, match="workflow_runtime_inputs_changed"):
        start(env, ctl, service)
    assert ctl.meter.mark() == 0


def test_accepted_or_completed_run_cannot_resume(stopped):
    env, ctl, *_ = stopped
    valid = wr._validate_session(root=env.root, repository=env.repo, policy=env.policy,
                                 contract=env.contract, session_id=ctl.session_id)
    valid.record["status"] = "completed"
    valid.summary["verdict"] = {"category": "accepted"}
    with pytest.raises(wr.WorkflowRecoveryError, match="only_failed_runs"):
        wr._plan_from_validated(root=env.root, repository=env.repo, policy=env.policy, validated=valid)
    valid.summary["verdict"] = {"category": "acceptance"}
    with pytest.raises(wr.WorkflowRecoveryError, match="only_failed_runs"):
        wr._plan_from_validated(root=env.root, repository=env.repo, policy=env.policy, validated=valid)


def test_unknown_provider_inflight_is_not_recoverable():
    events = [{"event": "provider_started", "data": {"attempt": 1, "task_id": "T2"}}]
    with pytest.raises(wr.WorkflowRecoveryError, match="provider_attempt_in_flight"):
        wr.ledger_from_session(events, {}, {"T2"})


def test_git_fixture_failure_exposes_stderr(monkeypatch):
    def fail(*args):
        raise subprocess.CalledProcessError(128, ["git"], stderr=b"fatal: Filename too long")
    monkeypatch.setattr(__import__(__name__, fromlist=["native_git"]), "native_git", fail)
    with pytest.raises(RuntimeError, match="Git stderr: fatal: Filename too long"):
        git(Path("repo"), "worktree", "add")
