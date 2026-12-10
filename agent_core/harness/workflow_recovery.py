"""Opt-in task-boundary Workflow Recovery for the native Full Execution engine.

A continuation is a new run/session on the original benchmark identity. Only
an audited, committed task prefix is reused. Native apply, verification and
acceptance remain authoritative; the old approval/state stores are never copied.
This is not arbitrary-instruction crash recovery or a substitute for no-op
semantic evidence validation.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import hashlib
import json
import math
import os
from pathlib import Path
import re
from typing import Any

from agent_core.harness.run_control import (
    AuditLog, HarnessBlocked, RunControl, RunPolicy, atomic_json, changed_paths,
    checked_root, digest, file_hash, git, head, hex_id, load_json, safe_path,
    session_directory,
)

SCHEMA = 1
MAX_LINEAGE = 16
SIDE_EFFECT_TYPES = {"code_change", "test"}
REUSABLE_NOOPS = {"skipped_no_change"}
NON_REUSABLE_NOOPS = {"skipped_no_production_change", "skipped_runtime_noop"}
STOP_CODE = "workflow_test_stop"
RECOVERABLE_FORMAT_CODES = {"empty_content", "missing_object", "invalid_json", "duplicate_key",
                            "non_finite_number", "non_object", "incomplete_response", "unexpected_tool_call"}


class WorkflowRecoveryError(ValueError):
    """A deterministic, fail-closed recovery admission error."""

    def __init__(self, code: str):
        self.code = code
        super().__init__(code)


def require(condition: bool, code: str) -> None:
    if not condition:
        raise WorkflowRecoveryError(code)


def sha_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def dump(model):
    return model.model_dump(mode="json")


def _safe_id(value: str) -> str:
    require(isinstance(value, str) and re.fullmatch(r"[A-Za-z0-9_-]{1,100}", value) is not None,
            "invalid_task_id")
    return value


def _is_link(p: Path) -> bool:
    return p.is_symlink() or bool(getattr(p, "is_junction", lambda: False)())


def _file(root: Path, relative: str) -> Path:
    p = root
    for part in safe_path_for_state(relative).split("/"):
        p = p / part
        require(not _is_link(p), "state_path_link")
    require(p.is_file() and p.resolve(strict=True).is_relative_to(root.resolve(strict=True)),
            "missing_or_unsafe_state_file")
    return p


def safe_path_for_state(relative: str) -> str:
    # Internal paths intentionally include .fe-agent. Never reuse this for write grants.
    require(isinstance(relative, str) and bool(relative) and "\\" not in relative and ":" not in relative
            and all(x not in {"", ".", ".."} for x in relative.split("/"))
            and not any(ord(c) < 32 or ord(c) == 127 for c in relative), "unsafe_state_path")
    return relative


def _json(root: Path, relative: str) -> dict:
    result = load_json(_file(root, relative))
    require(isinstance(result, dict), "invalid_state_object")
    return result


def _relative(root: Path, p: Path) -> str:
    return p.relative_to(root).as_posix()


def _sha_file(root: Path, relative: str) -> str:
    return sha_bytes(_file(root, relative).read_bytes())


def _runtime_prefix(run_id: str) -> str:
    return f".fe-agent/benchmark/full_execution/{hex_id(run_id, 32)}"


def _session_prefix(session_id: str) -> str:
    return f".fe-agent/benchmark/harness_v17/{hex_id(session_id, 32)}"


def _record_path(run_id: str) -> str:
    return f".fe-agent/benchmark/full_execution/runs/{hex_id(run_id, 32)}.json"


def _event_data(events, name):
    return [e["data"] for e in events if e["event"] == name]


def _one_event(events, name, **matches):
    rows = [r for r in _event_data(events, name) if all(r.get(k) == v for k, v in matches.items())]
    require(len(rows) == 1, "event_identity_mismatch:" + name)
    return rows[0]


def _number(value, label):
    require(type(value) in (int, float) and math.isfinite(value) and value >= 0,
            "invalid_budget:" + label)
    return float(value)


def _integer(value, label):
    require(type(value) is int and value >= 0, "invalid_budget:" + label)
    return value


@dataclass(frozen=True)
class Usage:
    calls: int = 0
    known_tokens: int = 0
    unknown_calls: int = 0

    def add(self, other: "Usage") -> "Usage":
        return Usage(self.calls + other.calls, self.known_tokens + other.known_tokens,
                     self.unknown_calls + other.unknown_calls)

    def json(self):
        return {"calls": self.calls, "known_total_tokens": self.known_tokens,
                "usage_missing_calls": self.unknown_calls}

    @classmethod
    def from_meter(cls, data):
        return cls(_integer(data.get("calls"), "calls"),
                   _integer(data.get("known_total_tokens"), "known_total_tokens"),
                   _integer(data.get("usage_missing_calls"), "usage_missing_calls"))


@dataclass(frozen=True)
class BudgetLedger:
    total: Usage = field(default_factory=Usage)
    by_task: dict[str, Usage] = field(default_factory=dict)
    elapsed_seconds: float = 0.0
    active_seconds: float = 0.0
    approval_wait_seconds: float = 0.0
    approvals: int = 0

    def add(self, other: "BudgetLedger") -> "BudgetLedger":
        keys = self.by_task.keys() | other.by_task.keys()
        return BudgetLedger(self.total.add(other.total),
            {k: self.by_task.get(k, Usage()).add(other.by_task.get(k, Usage())) for k in sorted(keys)},
            round(self.elapsed_seconds + other.elapsed_seconds, 3),
            round(self.active_seconds + other.active_seconds, 3),
            round(self.approval_wait_seconds + other.approval_wait_seconds, 3),
            self.approvals + other.approvals)

    def json(self):
        return {"total": self.total.json(), "by_task": {k: v.json() for k, v in sorted(self.by_task.items())},
                "elapsed_seconds": self.elapsed_seconds, "active_seconds": self.active_seconds,
                "approval_wait_seconds": self.approval_wait_seconds, "approvals": self.approvals}


def ledger_from_session(events, summary, task_ids: set[str]) -> BudgetLedger:
    """Reconstruct charged attempts from provider events, not successful task records.

    Failed and usage-unknown attempts are retained. A dangling provider attempt
    means we cannot establish the previous budget; refuse continuation.
    """
    pending = None
    count = 0
    succeeded = 0
    failed = 0
    by_task: dict[str, Usage] = {}
    total = Usage()
    for event in events:
        data = event["data"]
        if event["event"] == "provider_started":
            require(pending is None and data.get("attempt") == count + 1 and data.get("task_id") in task_ids,
                    "provider_start_mismatch")
            count += 1
            pending = (count, data["task_id"])
        elif event["event"] == "provider_finished":
            require(pending == (data.get("attempt"), data.get("task_id")), "provider_finish_mismatch")
            status = data.get("status")
            require(status in {"succeeded", "failed"}, "provider_status_invalid")
            succeeded += status == "succeeded"
            failed += status == "failed"
            tokens = [data.get(k) for k in ("prompt_tokens", "completion_tokens", "total_tokens")]
            require(all(v is None or type(v) is int and v >= 0 for v in tokens), "provider_tokens_invalid")
            complete = status == "succeeded" and all(v is not None for v in tokens) and tokens[0] + tokens[1] == tokens[2]
            item = Usage(1, tokens[2] or 0, int(not complete))
            total = total.add(item)
            key = pending[1]
            by_task[key] = by_task.get(key, Usage()).add(item)
            pending = None
    require(pending is None, "provider_attempt_in_flight")
    usage = summary.get("usage")
    require(isinstance(usage, dict) and Usage.from_meter(usage) == total
            and usage.get("succeeded_calls") == succeeded and usage.get("failed_calls") == failed
            and usage.get("in_flight_calls") == 0, "provider_usage_mismatch")
    wall = _number(summary.get("elapsed_seconds"), "elapsed")
    active = _number(summary.get("active_elapsed_seconds"), "active")
    wait = _number(summary.get("approval_wait_seconds"), "wait")
    require(abs(wall - active - wait) <= 0.005, "elapsed_accounting_mismatch")
    waits = _event_data(events, "approval_wait_finished")
    require(abs(sum(_number(r.get("waited_seconds"), "approval_wait_event") for r in waits) - wait)
            <= 0.002 * (len(waits) + 1), "approval_wait_accounting_mismatch")
    approvals = _integer(summary.get("approval_count"), "approvals")
    require(approvals == len(_event_data(events, "approval_granted")), "approval_count_mismatch")
    require(_integer(summary.get("apply_started_count"), "apply_started") == len(_event_data(events, "patch_apply_started")), "apply_count_mismatch")
    return BudgetLedger(total, by_task, wall, active, wait, approvals)


def check_budget(policy: RunPolicy, ledger: BudgetLedger, *, task_id: str | None = None,
                 provider: bool = False, proposal: bool = False) -> str | None:
    """Return a stable reason, never silently reset a budget at resume."""
    if ledger.elapsed_seconds >= policy.max_elapsed_seconds:
        return "elapsed_budget"
    if policy.max_active_seconds is not None and ledger.active_seconds >= policy.max_active_seconds:
        return "active_elapsed_budget"
    if ledger.total.unknown_calls > policy.max_unknown_attempts:
        return "unknown_usage_budget"
    if ledger.total.calls > policy.max_provider_attempts or provider and ledger.total.calls >= policy.max_provider_attempts:
        return "run_attempt_budget"
    if ledger.total.known_tokens > policy.max_total_tokens or provider and ledger.total.known_tokens >= policy.max_total_tokens:
        return "run_token_budget"
    task = ledger.by_task.get(task_id, Usage())
    if task.calls > policy.max_task_attempts or provider and task.calls >= policy.max_task_attempts:
        return "task_attempt_budget"
    if task.known_tokens > policy.max_task_tokens or provider and task.known_tokens >= policy.max_task_tokens:
        return "task_token_budget"
    if ledger.approvals > policy.max_proposals or proposal and ledger.approvals >= policy.max_proposals:
        return "proposal_budget"
    return None


def _hash_tree(root: Path, directories: list[str], *, suffixes: set[str] | None = None) -> str:
    rows = {}
    for directory in directories:
        base = root / directory
        require(base.is_dir() and not _is_link(base), "required_input_directory_missing")
        for p in sorted(base.rglob("*")):
            if "__pycache__" in p.parts or p.suffix in {".pyc", ".pyo"}:
                continue
            if _is_link(p):
                raise WorkflowRecoveryError("input_tree_link")
            if p.is_file() and (suffixes is None or p.suffix in suffixes):
                relative = _relative(root, p)
                rows[relative] = _sha_file(root, relative)
    require(bool(rows), "empty_input_tree")
    return digest(rows)


def engine_identity(root: Path) -> str:
    # Hash actual working sources (including local overlays), not only agent HEAD.
    # Exclude credentials and generated state; lock dependency definitions as well.
    code = _hash_tree(root, ["agent_core", "apps/agent_cli", "benchmark/acceptance"],
                      suffixes={".py", ".json", ".ts", ".tsx", ".js", ".vue", ".yaml", ".yml", ".toml", ".md", ".txt"})
    extra = {p: _sha_file(root, p) for p in ("pyproject.toml", "uv.lock") if (root / p).is_file()}
    return digest({"source": code, "dependency_files": extra})


def model_identity() -> str:
    # Non-secret model configuration only; never record API keys or raw URLs.
    keys = ("LLM_MODEL_ID", "LLM_BASE_URL", "EMBEDDING_MODEL_ID", "EMBEDDING_BASE_URL",
            "RERANK_MODEL_ID", "RERANK_BASE_URL", "FE_AGENT_V16_MODE")
    return digest({key: os.getenv(key) for key in keys})


def production_policy_identity(repository: Path) -> str | None:
    from agent_core.change_surface.production_create_policy import ProductionCreatePolicy, ENV_NAME
    value = os.environ.get(ENV_NAME)
    if not value:
        return None
    # Existing policy validator checks trusted file location, repo identity and
    # revision. Original checkout must remain at the original base revision.
    ProductionCreatePolicy.discover(repository)
    p = Path(value)
    require(p.is_absolute() and p.is_file() and not _is_link(p), "production_grant_unsafe")
    return sha_bytes(p.read_bytes())


def plan_descriptors(compression) -> list[dict]:
    from agent_core.sdd.task_graph import topological_sort_tasks
    order = topological_sort_tasks(compression.execution_task_plan)
    result = []
    seen = set()
    for t in order:
        key = _safe_id(t.task_id)
        require(key not in seen and set(t.depends_on) <= seen, "execution_plan_not_topological")
        result.append({"task_id": key, "task_type": t.task_type, "depends_on": list(t.depends_on),
                       "coalesced_task_ids": compression.coalesced_task_ids_for_leader(key)})
        seen.add(key)
    require(bool(result), "empty_execution_plan")
    return result


def build_contract(*, root: Path, repository: Path, policy: RunPolicy, case, prepared, baseline) -> dict:
    from agent_core.benchmark.execution_plan import ExecutionPlanCompressor
    compression = ExecutionPlanCompressor().compress(task_plan=baseline.task_plan, task_surfaces=prepared.task_surfaces)
    descriptors = plan_descriptors(compression)
    baseline_id = hex_id(prepared.baseline_run_id, 32)
    require(baseline.run_id == baseline_id and baseline.case_id == case.case_id
            and baseline.base_commit_sha == case.base_commit_sha == policy.revision,
            "baseline_identity_mismatch")
    require(head(repository) == policy.revision and not changed_paths(repository), "source_revision_or_dirty")
    common = git(repository, "rev-parse", "--path-format=absolute", "--git-common-dir").rstrip(b"\r\n")
    # Match the native historical artifact store, rather than copying from a failed run.
    artifacts = _hash_tree(root, [f".fe-agent/benchmark/harness/{baseline_id}/artifacts"], suffixes={".json"})
    return {"schema_version": SCHEMA, "case_id": case.case_id, "base_revision": policy.revision,
            "baseline_run_id": baseline_id, "repository_identity_sha256": digest({"path": str(repository.resolve()), "common_dir": os.fsdecode(common)}),
            "policy_sha256": digest(policy.json()), "case_sha256": digest(dump(case)),
            "prepared_sha256": digest(dump(prepared)), "baseline_sha256": digest(dump(baseline)),
            "logical_plan_sha256": digest(dump(baseline.task_plan)),
            "execution_plan_sha256": digest(dump(compression.execution_task_plan)),
            "compression_sha256": digest(dump(compression.summary)),
            "requirement_sha256": digest(dump(baseline.requirement_spec)),
            "technical_spec_sha256": digest(dump(baseline.technical_spec)),
            "engineering_rules_sha256": digest(list(baseline.project_context.engineering_rules)),
            "task_surfaces_sha256": digest({k: dump(v) for k, v in sorted(prepared.task_surfaces.items())}),
            "upstream_artifacts_sha256": artifacts, "engine_sha256": engine_identity(root),
            "model_config_sha256": model_identity(), "production_grant_sha256": production_policy_identity(repository),
            "tasks": descriptors}


def _artifact(root: Path, run_id: str, task_id: str, kind: str):
    directory = root / _runtime_prefix(run_id) / "harness/artifacts" / _safe_id(task_id)
    matches = []
    if directory.is_dir():
        for path in sorted(directory.glob("*.json")):
            rel = _relative(root, path)
            raw = _json(root, rel)
            if raw.get("artifact_type") == kind:
                require(raw.get("task_id") == task_id and isinstance(raw.get("payload"), dict), "artifact_task_identity_mismatch")
                matches.append((rel, raw))
    require(bool(matches), "required_artifact_missing:" + kind)
    if kind == "execution":
        require(len(matches) == 1, "duplicate_execution_artifact")
    return max(matches, key=lambda item: (item[1].get("created_at", ""), item[0]))


def _verify_commit(repository: Path, revision: str, commit: str, patches: dict[str, Any]) -> None:
    hex_id(revision, 40)
    hex_id(commit, 40)
    ancestry = git(repository, "rev-list", "--parents", "-n", "1", commit).decode("ascii").split()
    require(ancestry == [commit, revision], "commit_parent_mismatch")
    raw = git(repository, "diff", "--no-renames", "--name-status", "-z", revision, commit, "--").split(b"\0")
    require(raw[-1] == b"" and len(raw[:-1]) % 2 == 0, "commit_diff_invalid")
    actual = {}
    for i in range(0, len(raw) - 1, 2):
        status = raw[i].decode("ascii")
        path = safe_path(raw[i + 1].decode("utf-8"))
        require(status in {"A", "M"} and path not in actual, "commit_diff_action_invalid")
        actual[path] = status
    expected = {p: "A" if patch.action == "create" else "M" for p, patch in patches.items()}
    require(actual == expected, "commit_diff_scope_mismatch")
    # Git object identity plus checked worktree bytes handles autocrlf without
    # incorrectly assuming the checked-out bytes equal every normalized blob.
    for path in actual:
        tree = git(repository, "ls-tree", "-z", commit, "--", path)
        require(tree.startswith((b"100644 blob ", b"100755 blob ")) and tree.count(b"\0") == 1,
                "commit_not_regular_file")


def committed_task_proof(*, root: Path, repository: Path, policy: RunPolicy, session_id: str,
                         run_id: str, task: dict, events: list[dict], descriptor: dict) -> dict:
    """Independently check the exact native commit, proposal, journal and artifact.

    Reuses native schema/reviewer/builder. Does not execute, approve, modify or
    recover files. The resulting proof contains hashes/IDs, not source content.
    """
    from agent_core.artifacts.model import TaskArtifact
    from agent_core.coding.patch_generation_model import FilePatchProposal
    from agent_core.coding.reviewer import PatchReviewer
    from agent_core.coding.approval_store import ApprovalStore
    from agent_core.coding.execution_journal import ExecutionJournalStore
    from agent_core.coding.verification_store import VerificationStore
    from agent_core.coding.completion_store import TaskCompletionStore
    from agent_core.coding.execution_artifact import TaskExecutionArtifactBuilder
    from agent_core.git.workspace_store import GitWorkspaceStore

    task_id = _safe_id(task["task_id"])
    require(task_id == descriptor["task_id"] and task["task_type"] == descriptor["task_type"]
            and task["task_type"] in SIDE_EFFECT_TYPES and task["status"] == "completed"
            and task.get("error") is None and task.get("completion_status") == "completed"
            and task.get("verification_status") == "succeeded", "task_not_committed_completed")
    base = hex_id(task["base_commit_sha"], 40)
    commit = hex_id(task["commit_sha"], 40)
    require(task.get("context_revision") == base, "task_context_revision_mismatch")
    pid = hex_id(task["proposal_id"], 64)
    wid = hex_id(task["workspace_id"], 64)
    runtime_rel = _runtime_prefix(run_id) + "/state"
    runtime = root / runtime_rel
    folder_rel = _session_prefix(session_id) + "/proposals/" + pid
    rels = [folder_rel + "/" + name for name in ("proposal.json", "request.json", "receipt.json")]
    rels += [runtime_rel + "/.fe-agent/runtime/" + kind + "/" + pid + ".json"
             for kind in ("approvals", "executions", "verifications", "completions")]
    rels.append(runtime_rel + "/.fe-agent/runtime/git_workspaces/" + wid + ".json")
    # Inspect every path before native stores load it (they do not reject all links).
    hashes = {rel: _sha_file(root, rel) for rel in rels}
    raw = _json(root, folder_rel + "/proposal.json")
    request = _json(root, folder_rel + "/request.json")
    receipt = _json(root, folder_rel + "/receipt.json")
    proposal = FilePatchProposal.model_validate(raw)
    review = PatchReviewer().prepare(proposal)
    patches = {p.relative_path: p for p in proposal.patches}
    paths = sorted(safe_path(p) for p in patches)
    expected_request = {"session_id": session_id, "full_run_id": run_id, "task_id": task_id,
                        "revision": base, "proposal_id": pid, "proposal_sha256": digest(raw),
                        "paths": paths, "policy_sha256": digest(policy.json())}
    require(review.proposal_id == pid and proposal.task_id == task_id and len(patches) == len(proposal.patches)
            and sorted(task["proposed_files"]) == paths and policy.permits(paths)
            and request == expected_request and receipt.get("mode") == policy.approval_mode
            and {k: receipt.get(k) for k in expected_request} == expected_request,
            "proposal_receipt_identity_mismatch")
    require(_one_event(events, "approval_requested", proposal_id=pid) == expected_request
            and _one_event(events, "approval_granted", proposal_id=pid) == receipt,
            "approval_event_mismatch")
    start = _one_event(events, "patch_apply_started", proposal_id=pid)
    admitted = _one_event(events, "commit_admitted", proposal_id=pid)
    observed = _one_event(events, "commit_observed", proposal_id=pid)
    expected_start = {"task_id": task_id, "proposal_id": pid, "workspace_id": wid, "revision": base}
    require(start == expected_start and admitted == expected_start
            and observed == {"task_id": task_id, "proposal_id": pid, "parent": base, "commit_sha": commit},
            "commit_event_mismatch")
    approval = ApprovalStore(runtime).require_approved(review=review)
    journal = ExecutionJournalStore(runtime).load(pid)
    verification = VerificationStore(runtime).load(pid)
    completion = TaskCompletionStore(runtime).load(pid)
    require(approval.task_id == task_id and journal.task_id == task_id and journal.proposal_id == pid
            and journal.error is None and completion.task_id == task_id and verification.error is None,
            "native_completion_identity_mismatch")
    jfiles = {x.relative_path: x for x in journal.files}
    require(set(jfiles) == set(patches) and len(jfiles) == len(journal.files), "journal_scope_mismatch")
    for path, patch in patches.items():
        item = jfiles[path]
        require(item.action == patch.action and item.expected_sha256 == patch.expected_sha256
                and item.after_sha256 == patch.after_sha256 and item.status == "applied", "journal_patch_mismatch")
    payload = TaskExecutionArtifactBuilder.build(journal=journal, completion=completion, verification=verification,
                                                 base_revision=base, result_revision=commit)
    require(verification.result is not None, "verification_result_missing")
    checks = [dump(c) for c in verification.result.checks]
    commands = [c["command_id"] for c in checks if c.get("command_id") is not None]
    require(checks == task.get("verification_checks") and bool(commands)
            and all(c["status"] == "passed" for c in checks)
            and commands == task.get("executed_verification_command_ids")
            and set(commands) == set(task.get("scheduled_verification_command_ids", [])), "verification_evidence_mismatch")
    artifact_rel, artifact_raw = _artifact(root, run_id, task_id, "execution")
    artifact = TaskArtifact.model_validate(artifact_raw)
    require(artifact.depends_on_task_ids == descriptor["depends_on"] and artifact.payload == dump(payload),
            "execution_artifact_mismatch")
    hashes[artifact_rel] = _sha_file(root, artifact_rel)
    workspace = GitWorkspaceStore(runtime).load(wid)
    require(workspace.status == "ready" and workspace.workspace_id == wid and workspace.task_id == task_id
            and workspace.proposal_id == pid and workspace.base_commit_sha == base
            and Path(workspace.repository_root).resolve(strict=True) == repository.resolve(strict=True),
            "workspace_identity_mismatch")
    worktree = checked_root(workspace.worktree_path, root / _runtime_prefix(run_id) / "worktrees")
    require(not changed_paths(worktree) and head(worktree) == commit
            and git(worktree, "symbolic-ref", "--short", "HEAD").decode("utf-8").strip() == workspace.branch_name,
            "historical_workspace_changed")
    require(git(worktree, "rev-parse", "--path-format=absolute", "--git-common-dir").rstrip(b"\r\n")
            == git(repository, "rev-parse", "--path-format=absolute", "--git-common-dir").rstrip(b"\r\n"),
            "workspace_git_identity_mismatch")
    for path, patch in patches.items():
        require(file_hash(worktree, path) == patch.after_sha256, "historical_file_hash_mismatch")
    _verify_commit(repository, base, commit, patches)
    return {"task_id": task_id, "task_sha256": digest(task), "kind": "committed", "base_revision": base,
            "result_revision": commit, "proposal_id": pid, "artifact_path": artifact_rel,
            "evidence_sha256": hashes}


def noop_proof(*, root: Path, run_id: str, task: dict) -> dict:
    # This is provenance of a previous no-op decision, NOT semantic proof that
    # all responsibilities are satisfied. Trailing no-ops are re-evaluated.
    require(task.get("status") == "skipped_no_change" and task.get("execution_disposition") == "no_change_required"
            and not task.get("proposal_id") and not task.get("workspace_id") and not task.get("commit_sha")
            and task.get("error") is None and task.get("base_commit_sha") == task.get("context_revision"),
            "invalid_noop_record")
    relative, artifact = _artifact(root, run_id, task["task_id"], "change_surface")
    require(artifact["payload"].get("execution_disposition") == "no_change_required"
            and artifact["payload"].get("task_id") == task["task_id"], "noop_surface_mismatch")
    return {"task_id": task["task_id"], "task_sha256": digest(task), "kind": "historical_noop",
            "base_revision": task["base_commit_sha"], "evidence_sha256": {relative: _sha_file(root, relative)}}


@dataclass
class ResumePlan:
    parent_session_id: str
    parent_run_id: str
    parent_seal_sha256: str
    contract: dict
    records: list[dict]
    artifacts: list[dict]
    revision: str
    next_task_id: str
    history: BudgetLedger
    lineage: list[str]
    confirmation: str

    @property
    def reused_task_ids(self):
        return [r["task_id"] for r in self.records]

    def public(self):
        return {"status": "resume_admissible", "schema_version": SCHEMA,
                "parent_session_id": self.parent_session_id, "parent_run_id": self.parent_run_id,
                "case_id": self.contract["case_id"], "original_revision": self.contract["base_revision"],
                "resume_revision": self.revision, "reused_task_ids": self.reused_task_ids,
                "historical_noop_task_ids": [r["task_id"] for r in self.records if r["status"] == "skipped_no_change"],
                "next_task_id": self.next_task_id, "historical_budget": self.history.json(),
                "lineage": self.lineage, "confirmation": self.confirmation,
                "approval_reused": False, "automatic_workflow_resume": False,
                "final_verification_required": True}


@dataclass
class _ValidatedSession:
    manifest: dict
    events: list[dict]
    record: dict
    summary: dict
    seal_sha256: str
    evidence: dict[str, dict]
    artifacts: dict[str, dict]
    history: BudgetLedger
    lineage: list[str]


def _validate_records(contract, records):
    descriptors = contract["tasks"]
    require(isinstance(records, list) and len(records) <= len(descriptors), "task_record_count_mismatch")
    for index, record in enumerate(records):
        d = descriptors[index]
        require(record.get("task_id") == d["task_id"] and record.get("task_type") == d["task_type"]
                and record.get("coalesced_task_ids", []) == d["coalesced_task_ids"], "task_record_order_mismatch")
        require(record.get("status") != "failed" or index == len(records) - 1, "failed_task_not_terminal")


def _validate_session(*, root: Path, repository: Path, policy: RunPolicy, contract: dict,
                      session_id: str, child_id: str | None = None, ancestors: tuple[str, ...] = ()) -> _ValidatedSession:
    require(session_id not in ancestors and len(ancestors) < MAX_LINEAGE, "lineage_cycle_or_limit")
    prefix = _session_prefix(session_id)
    events = AuditLog.read(_file(root, prefix + "/events.jsonl"))
    require(bool(events) and events[0]["event"] == "session_created" and events[-1]["event"] == "workflow_sealed",
            "workflow_session_not_sealed")
    created = events[0]["data"]
    require(created.get("session_id") == session_id and created.get("repository") == str(repository.resolve())
            and created.get("policy_sha256") == digest(policy.json()), "session_identity_mismatch")
    require(digest(_json(root, prefix + "/policy.json")) == digest(policy.json()), "historical_policy_mismatch")
    manifest = _json(root, prefix + "/workflow.json")
    require(manifest.get("schema_version") == SCHEMA and manifest.get("session_id") == session_id
            and manifest.get("contract") == contract, "workflow_contract_mismatch")
    bound = _one_event(events, "workflow_bound")
    require(bound == {"manifest_sha256": digest(manifest), "run_id": manifest.get("full_run_id")}, "workflow_manifest_mismatch")
    run_id = hex_id(manifest["full_run_id"], 32)
    native_bound = _one_event(events, "run_bound")
    require(native_bound == {"full_run_id": run_id, "revision": contract["base_revision"], "case_id": contract["case_id"]}, "run_bound_mismatch")
    seal = events[-1]
    record = _json(root, _record_path(run_id))
    summary = _json(root, prefix + "/summary.json")
    record_sha = _sha_file(root, _record_path(run_id))
    summary_sha = _sha_file(root, prefix + "/summary.json")
    require(seal["data"] == {"manifest_sha256": digest(manifest), "record_file_sha256": record_sha,
                             "summary_file_sha256": summary_sha, "native_status": record.get("status")}, "workflow_seal_mismatch")
    checkpoints = [e for e in events if e["event"] == "native_checkpoint_saved"]
    cp = _json(root, prefix + "/checkpoint.json")
    require(bool(checkpoints) and cp == {"schema_version": 1, **checkpoints[-1]["data"], "event_sha256": checkpoints[-1]["sha256"]}
            and cp.get("record_file_sha256") == record_sha and cp.get("run_id") == run_id
            and cp.get("status") == record.get("status") and cp.get("task_ids") == [r["task_id"] for r in record.get("tasks", [])],
            "native_checkpoint_mismatch")
    require(record.get("run_id") == run_id and record.get("case_id") == contract["case_id"]
            and record.get("baseline_run_id") == contract["baseline_run_id"] and record.get("base_commit_sha") == contract["base_revision"]
            and record.get("context_policy_mode") == "baseline"
            and digest(record.get("execution_plan_compression")) == contract["compression_sha256"], "native_record_identity_mismatch")
    require(summary.get("session_id") == session_id and summary.get("full_run_id") == run_id
            and summary.get("case_id") == contract["case_id"] and summary.get("revision") == contract["base_revision"]
            and summary.get("native_status") == record.get("status") and summary.get("usage") == record.get("model_usage"),
            "native_summary_mismatch")
    require(_one_event(events, "session_finished") == {"category": summary["verdict"]["category"], "full_run_id": run_id}, "summary_event_mismatch")
    require(not _event_data(events, "workflow_evidence_unavailable"), "workflow_evidence_unavailable")
    # Only one explicit continuation is permitted per terminal session.
    reservation = root / prefix / "continuation.json"
    if child_id is None:
        require(not reservation.exists() and not _is_link(reservation), "session_already_continued")
    else:
        link = _json(root, prefix + "/continuation.json")
        require(link.get("child_session_id") == child_id and link.get("parent_seal_sha256") == seal["sha256"], "continuation_link_mismatch")

    records = record.get("tasks", [])
    _validate_records(contract, records)
    reused = manifest.get("reused_task_ids")
    require(isinstance(reused, list), "reused_task_ids_invalid")
    previous_history = BudgetLedger()
    previous_evidence = {}
    previous_artifacts = {}
    lineage = [session_id]
    parent = manifest.get("parent_session_id")
    if parent is not None:
        prev = _validate_session(root=root, repository=repository, policy=policy, contract=contract,
                                 session_id=hex_id(parent, 32), child_id=session_id, ancestors=(*ancestors, session_id))
        prev_plan = _plan_from_validated(root=root, repository=repository, policy=policy, validated=prev)
        link = _json(root, _session_prefix(parent) + "/continuation.json")
        require(manifest.get("parent_seal_sha256") == prev.seal_sha256
                and manifest.get("resume_confirmation") == prev_plan.confirmation == link.get("confirmation")
                and reused == prev_plan.reused_task_ids and records[:len(reused)] == prev_plan.records
                and manifest.get("resume_revision") == prev_plan.revision, "reused_prefix_mismatch")
        previous_history = prev.history
        previous_evidence = {k: v for k, v in prev.evidence.items() if k in reused}
        previous_artifacts = {k: v for k, v in prev.artifacts.items() if k in reused}
        for key, prior_artifact in previous_artifacts.items():
            _, copied = _artifact(root, run_id, key, "execution")
            require(copied == prior_artifact, "reused_artifact_copy_mismatch")
        lineage = [*prev.lineage, session_id]
    else:
        require(not reused and manifest.get("resume_revision") == contract["base_revision"]
                and manifest.get("parent_seal_sha256") is None and manifest.get("resume_confirmation") is None,
                "initial_workflow_manifest_invalid")
    require(manifest.get("historical_budget") == previous_history.json(), "historical_budget_mismatch")
    local = ledger_from_session(events, summary, {d["task_id"] for d in contract["tasks"]})
    history = previous_history.add(local)
    require(summary.get("workflow", {}).get("cumulative_budget") == history.json(), "cumulative_budget_mismatch")

    # Prove every committed task newly performed in this session, in task order.
    proof_rows = _event_data(events, "workflow_task_checkpoint")
    proof_by_task = {}
    for row in proof_rows:
        key = row.get("task_id")
        require(key not in proof_by_task and key not in reused, "duplicate_task_checkpoint")
        proof_by_task[key] = row
    evidence = dict(previous_evidence)
    artifacts = dict(previous_artifacts)
    current_revision = contract["base_revision"]
    new_commits = []
    for index, task in enumerate(records):
        key = task["task_id"]
        d = contract["tasks"][index]
        status = task["status"]
        if task["task_type"] == "investigation":
            require(status == "skipped_non_code_task" and not task.get("commit_sha"), "investigation_status_mismatch")
        elif task["task_type"] in SIDE_EFFECT_TYPES:
            require(task.get("base_commit_sha") == current_revision, "task_revision_chain_mismatch")
            if status == "completed":
                if key in reused:
                    proof = evidence.get(key)
                    require(proof is not None and proof.get("kind") == "committed" and proof.get("task_sha256") == digest(task), "reused_commit_proof_missing")
                else:
                    proof = committed_task_proof(root=root, repository=repository, policy=policy, session_id=session_id,
                                                 run_id=run_id, task=task, events=events, descriptor=d)
                    require(proof_by_task.pop(key, None) == proof, "committed_task_checkpoint_mismatch")
                    evidence[key] = proof
                    artifacts[key] = _json(root, proof["artifact_path"])
                    new_commits.append(proof["proposal_id"])
                current_revision = hex_id(task["commit_sha"], 40)
            elif status == "skipped_no_change":
                if key in reused:
                    require(evidence.get(key, {}).get("kind") == "historical_noop"
                            and evidence[key].get("task_sha256") == digest(task), "reused_noop_proof_missing")
                else:
                    proof = noop_proof(root=root, run_id=run_id, task=task)
                    require(proof_by_task.pop(key, None) == proof, "noop_checkpoint_mismatch")
                    evidence[key] = proof
            else:
                require(status == "failed" or status in NON_REUSABLE_NOOPS, "unsupported_task_status")
                require(not task.get("commit_sha"), "unexpected_task_commit")
        elif task["task_type"] == "verification":
            require(task.get("base_commit_sha") == current_revision and not task.get("commit_sha"), "verification_revision_mismatch")
        else:
            raise WorkflowRecoveryError("unsupported_task_type")
    require(not proof_by_task, "orphan_task_checkpoint")
    # Refuse any incomplete or discarded side effect (including repair worktrees).
    # v1.9.6 does not reinterpret proposal-level recovery as workflow recovery.
    for event in ("patch_apply_started", "commit_admitted", "commit_observed", "approval_granted"):
        require([r["proposal_id"] for r in _event_data(events, event)] == new_commits,
                "uncommitted_or_unaccounted_side_effect:" + event)
    require(record.get("final_commit_sha") == current_revision, "final_revision_mismatch")
    final_root = Path(record["final_workspace_root"]).resolve(strict=True)
    require(head(final_root) == current_revision and not changed_paths(final_root), "final_workspace_changed")
    # Inspect any unaccounted worktree under this run rather than silently using it.
    # We deliberately do not clean or delete historical worktrees.
    known_paths = set()
    expected_final = repository.resolve()
    if parent is not None:
        initial = root / _runtime_prefix(run_id) / "worktrees" / "workflow-resume-base"
        expected_final = checked_root(initial, initial.parent)
        require(head(expected_final) == manifest["resume_revision"] and not changed_paths(expected_final)
                and git(expected_final, "rev-parse", "--path-format=absolute", "--git-common-dir").rstrip(b"\r\n")
                == git(repository, "rev-parse", "--path-format=absolute", "--git-common-dir").rstrip(b"\r\n"),
                "resume_base_workspace_changed")
        known_paths.add(expected_final)
    for t in records[len(reused):]:
        if t.get("status") == "completed" and t.get("task_type") in SIDE_EFFECT_TYPES:
            wr = _json(root, _runtime_prefix(run_id) + "/state/.fe-agent/runtime/git_workspaces/" + t["workspace_id"] + ".json")
            expected_final = Path(wr["worktree_path"]).resolve()
            known_paths.add(expected_final)
    require(final_root == expected_final, "final_workspace_identity_mismatch")
    worktrees = root / _runtime_prefix(run_id) / "worktrees"
    if worktrees.exists():
        require(all(not _is_link(p) and p.resolve() in known_paths for p in worktrees.iterdir()), "unaccounted_worktree")
    return _ValidatedSession(manifest, events, record, summary, seal["sha256"], evidence, artifacts, history, lineage)


def _plan_from_validated(*, root: Path, repository: Path, policy: RunPolicy, validated: _ValidatedSession) -> ResumePlan:
    manifest = validated.manifest
    contract = manifest["contract"]
    record, summary = validated.record, validated.summary
    require(record.get("status") == "failed" and summary["verdict"]["category"] != "accepted", "only_failed_runs_can_resume")
    require(not any(d["coalesced_task_ids"] for d in contract["tasks"]), "compressed_execution_resume_not_supported")
    require(len(validated.lineage) < MAX_LINEAGE, "lineage_cycle_or_limit")
    if summary["verdict"]["category"] == "policy_block":
        require(summary["verdict"].get("code") == STOP_CODE, "policy_block_requires_manual_diagnosis")
    if summary["verdict"]["category"] == "model_output_contract":
        require(summary["verdict"].get("code") in RECOVERABLE_FORMAT_CODES or summary["verdict"].get("code") is None,
                "non_retryable_model_response")
    require(summary["verdict"]["category"] not in {"execution_uncertain", "interrupted_or_preflight_failed", "acceptance"},
            "failure_not_at_safe_task_boundary")
    records = record["tasks"]
    last_committed = max((i for i, task in enumerate(records) if task["task_type"] in SIDE_EFFECT_TYPES and task["status"] == "completed"), default=-1)
    require(last_committed >= 0, "no_committed_task_to_reuse")
    prefix = records[:last_committed + 1]
    for task in prefix:
        if task["task_type"] == "investigation":
            require(task["status"] == "skipped_non_code_task", "invalid_investigation_prefix")
        else:
            require(task["task_type"] in SIDE_EFFECT_TYPES and task["status"] in {"completed", *REUSABLE_NOOPS}
                    and task["task_id"] in validated.evidence, "unsafe_reused_prefix")
    require(len(prefix) < len(contract["tasks"]), "no_remaining_task_for_resume")
    # Always re-run trailing no-ops and all final verification. A previous no-op
    # preceding a committed task is preserved only as a recorded decision.
    revision = prefix[-1]["commit_sha"]
    next_task = contract["tasks"][len(prefix)]["task_id"]
    require(any(t["task_type"] == "verification" for t in contract["tasks"][len(prefix):]),
            "missing_remaining_final_verification")
    reason = check_budget(policy, validated.history, task_id=next_task,
                          provider=contract["tasks"][len(prefix)]["task_type"] in SIDE_EFFECT_TYPES)
    require(reason is None, "cumulative_budget_exhausted:" + str(reason))
    reused_artifacts = [validated.artifacts[t["task_id"]] for t in prefix if t["task_type"] in SIDE_EFFECT_TYPES and t["status"] == "completed"]
    payload = {"contract_sha256": digest(contract), "parent_session_id": manifest["session_id"],
               "parent_run_id": manifest["full_run_id"], "parent_seal_sha256": validated.seal_sha256,
               "records_sha256": digest(prefix), "artifact_sha256": digest(reused_artifacts),
               "resume_revision": revision, "next_task_id": next_task, "history": validated.history.json(),
               "lineage": validated.lineage}
    return ResumePlan(manifest["session_id"], manifest["full_run_id"], validated.seal_sha256, contract,
                      prefix, reused_artifacts, revision, next_task, validated.history, validated.lineage, digest(payload))


def inspect_resume(*, root: Path, repository: Path, policy: RunPolicy, contract: dict, session_id: str) -> ResumePlan:
    """Caller must hold the parent session's exclusive lock across inspect/reserve."""
    require(head(repository) == policy.revision and not changed_paths(repository), "source_revision_or_dirty")
    require(digest(policy.json()) == contract["policy_sha256"], "policy_identity_mismatch")
    validated = _validate_session(root=root, repository=repository, policy=policy, contract=contract, session_id=session_id)
    return _plan_from_validated(root=root, repository=repository, policy=policy, validated=validated)


def reserve_continuation(*, root: Path, plan: ResumePlan, child_session_id: str, confirmation: str):
    """Durable single-child reservation. Caller holds parent lock, no overwrite."""
    require(confirmation == plan.confirmation, "resume_confirmation_mismatch")
    child = hex_id(child_session_id, 32)
    path = root / _session_prefix(plan.parent_session_id) / "continuation.json"
    require(not path.exists() and not _is_link(path), "session_already_continued")
    atomic_json(path, {"schema_version": SCHEMA, "child_session_id": child,
                       "parent_seal_sha256": plan.parent_seal_sha256, "confirmation": confirmation})


@dataclass
class WorkflowStart:
    revision: str
    current_root: Path
    task_records: list[dict]
    artifacts: list[dict]

    @property
    def reused_task_ids(self):
        return {r["task_id"] for r in self.task_records}

    def seed_execution_artifacts(self, store):
        from agent_core.artifacts.model import TaskArtifact
        for raw in self.artifacts:
            artifact = TaskArtifact.model_validate(raw)
            require(artifact.artifact_type == "execution" and artifact.task_id in self.reused_task_ids,
                    "invalid_reused_execution_artifact")
            require(store.latest(task_id=artifact.task_id, artifact_type="execution") is None,
                    "reused_artifact_already_present")
            store.put(artifact)


class WorkflowRunControl(RunControl):
    """An explicit native v1.7 supervisor extension; legacy RunControl unchanged."""

    def __init__(self, *, contract: dict, resume_plan: ResumePlan | None = None,
                 stop_before_task: str | None = None, **kwargs):
        require(kwargs["policy"].approval_mode == "interactive", "interactive_approval_required")
        super().__init__(**kwargs)
        self.contract = contract
        self.resume_plan = resume_plan
        self.history = resume_plan.history if resume_plan else BudgetLedger()
        self.stop_before_task = stop_before_task
        self.manifest = None
        self._proofs = set()
        self._proof_disabled = False
        self._last_record_path = None
        self._local_task_marks = {}
        if stop_before_task is not None:
            require(stop_before_task in {d["task_id"] for d in contract["tasks"]}, "unknown_stop_task")
        if resume_plan:
            require(resume_plan.contract == contract and stop_before_task not in resume_plan.reused_task_ids,
                    "resume_plan_contract_mismatch")

    def prepare_workflow(self, *, service, case, task_plan, compression, requirement, technical_spec,
                         engineering_rules, task_surfaces) -> WorkflowStart:
        require(self.manifest is None and self.full_run_id == service.run_id, "workflow_already_bound")
        actual = {"case_sha256": digest(dump(case)), "logical_plan_sha256": digest(dump(task_plan)),
                  "execution_plan_sha256": digest(dump(compression.execution_task_plan)),
                  "compression_sha256": digest(dump(compression.summary)),
                  "requirement_sha256": digest(dump(requirement)), "technical_spec_sha256": digest(dump(technical_spec)),
                  "engineering_rules_sha256": digest(list(engineering_rules)),
                  "task_surfaces_sha256": digest({k: dump(v) for k, v in sorted(task_surfaces.items())}),
                  "tasks": plan_descriptors(compression)}
        require(all(self.contract.get(k) == v for k, v in actual.items()), "native_execution_contract_changed")
        require(service.baseline_run_id == self.contract["baseline_run_id"]
                and digest(self.policy.json()) == self.contract["policy_sha256"]
                and head(self.repository) == self.contract["base_revision"] and not changed_paths(self.repository)
                and _hash_tree(self.root, [f".fe-agent/benchmark/harness/{service.baseline_run_id}/artifacts"], suffixes={".json"}) == self.contract["upstream_artifacts_sha256"]
                and engine_identity(self.root) == self.contract["engine_sha256"] and model_identity() == self.contract["model_config_sha256"]
                and production_policy_identity(self.repository) == self.contract["production_grant_sha256"], "workflow_runtime_inputs_changed")
        plan = self.resume_plan
        if plan:
            # The reservation was written under the parent's OS lock. Recheck
            # the complete lineage immediately before consuming its evidence;
            # never trust the earlier inspection as a durable write grant.
            validated = _validate_session(root=self.root, repository=self.repository, policy=self.policy,
                                          contract=self.contract, session_id=plan.parent_session_id,
                                          child_id=self.session_id)
            fresh = _plan_from_validated(root=self.root, repository=self.repository,
                                        policy=self.policy, validated=validated)
            require(fresh.confirmation == plan.confirmation, "resume_evidence_changed_after_reservation")
            plan = fresh
        revision = plan.revision if plan else case.base_commit_sha
        self.manifest = {"schema_version": SCHEMA, "session_id": self.session_id, "full_run_id": service.run_id,
                         "contract": self.contract, "parent_session_id": plan.parent_session_id if plan else None,
                         "parent_seal_sha256": plan.parent_seal_sha256 if plan else None,
                         "resume_confirmation": plan.confirmation if plan else None,
                         "reused_task_ids": plan.reused_task_ids if plan else [], "resume_revision": revision,
                         "historical_budget": self.history.json()}
        atomic_json(self.directory / "workflow.json", self.manifest)
        self.audit.append("workflow_bound", manifest_sha256=digest(self.manifest), run_id=service.run_id)
        current_root = self.repository
        if plan:
            current_root = service.workspace_root / "workflow-resume-base"
            require(not current_root.exists(), "resume_workspace_already_exists")
            current_root.parent.mkdir(parents=True, exist_ok=True)
            # A new detached starting worktree avoids mutating an old workspace
            # even if only final verification is left. Native later tasks create
            # their own approved branch/worktrees as before.
            git(self.repository, "worktree", "add", "--detach", str(current_root), revision)
            current_root = checked_root(current_root, service.workspace_root)
            require(head(current_root) == revision and not changed_paths(current_root), "resume_workspace_not_clean")
            self.audit.append("workflow_resume_admitted", parent_session_id=plan.parent_session_id,
                              resume_revision=revision, reused_task_ids=plan.reused_task_ids,
                              next_task_id=plan.next_task_id, confirmation=plan.confirmation)
        return WorkflowStart(revision, current_root, list(plan.records) if plan else [], list(plan.artifacts) if plan else [])

    def _remaining_time(self):
        wall, active = self._time_usage()
        remaining = self.policy.max_elapsed_seconds - self.history.elapsed_seconds - wall
        if remaining <= 0:
            self.block("elapsed_budget")
        if self.policy.max_active_seconds is not None:
            left = self.policy.max_active_seconds - self.history.active_seconds - active
            if left <= 0:
                self.block("active_elapsed_budget")
            remaining = min(remaining, left)
        return remaining

    def _live_ledger(self):
        if self.meter is None:
            return self.history
        wall, active = self._time_usage()
        # At admission no provider is in flight. Per-task usage is reconstructed
        # from the native meter marks (including failed provider attempts).
        task_usage = {}
        marks = sorted(self._local_task_marks.items(), key=lambda item: item[1])
        for idx, (task_id, start) in enumerate(marks):
            current = Usage.from_meter(self.meter.snapshot(start))
            if idx + 1 < len(marks):
                tail = Usage.from_meter(self.meter.snapshot(marks[idx + 1][1]))
                current = Usage(current.calls - tail.calls, current.known_tokens - tail.known_tokens,
                                current.unknown_calls - tail.unknown_calls)
            task_usage[task_id] = current
        local = BudgetLedger(Usage.from_meter(self.meter.snapshot()), task_usage,
                             wall, active, self.approval_wait_seconds, len(self.approvals))
        return self.history.add(local)

    def check(self, stage, *, provider=False):
        if self.meter is not None and self.full_run_id is not None and not self.block_code:
            reason = check_budget(self.policy, self._live_ledger(), task_id=self.task_id, provider=provider)
            if reason:
                self.block(reason)
        super().check(stage, provider=provider)

    def task_start(self, task, revision):
        super().task_start(task, revision)
        require(task.task_id not in self._local_task_marks, "duplicate_runtime_task")
        self._local_task_marks[task.task_id] = self.meter.mark()
        if task.task_id == self.stop_before_task:
            self.audit.append("workflow_fault_injected", task_id=task.task_id, revision=revision, boundary="before_task")
            self.block(STOP_CODE)

    def authorize(self, proposal, review, revision):
        reason = check_budget(self.policy, self._live_ledger(), task_id=self.task_id, proposal=True)
        if reason:
            self.block(reason)
        # New session's approval store and identity are independent of history.
        return super().authorize(proposal, review, revision)

    def record_saved(self, record, path):
        super().record_saved(record, path)
        self._last_record_path = Path(path)
        if self.manifest is None or self._proof_disabled:
            return
        descriptors = {d["task_id"]: d for d in self.contract["tasks"]}
        reused = set(self.manifest["reused_task_ids"])
        for task in dump(record)["tasks"]:
            key = task["task_id"]
            if key in self._proofs or key in reused:
                continue
            try:
                if task["status"] == "completed" and task["task_type"] in SIDE_EFFECT_TYPES:
                    proof = committed_task_proof(root=self.root, repository=self.repository, policy=self.policy,
                                                 session_id=self.session_id, run_id=self.full_run_id, task=task,
                                                 events=self.audit.events, descriptor=descriptors[key])
                elif task["status"] == "skipped_no_change":
                    proof = noop_proof(root=self.root, run_id=self.full_run_id, task=task)
                else:
                    continue
                self.audit.append("workflow_task_checkpoint", **proof)
                self._proofs.add(key)
            except Exception as exc:
                # Preserve native run behavior, but never advertise recovery if
                # the additional proof cannot be established.
                self._proof_disabled = True
                self.audit.append("workflow_evidence_unavailable", task_id=key,
                                  error_type=type(exc).__name__, reason=exc.code if isinstance(exc, WorkflowRecoveryError) else "native_evidence_validation_failed")
                break

    def finish(self, record=None, error=None):
        summary = super().finish(record, error)
        if self.manifest is None or record is None or self._last_record_path is None:
            return summary  # No complete terminal proof, never resumable.
        try:
            local = ledger_from_session(self.audit.events, summary, {d["task_id"] for d in self.contract["tasks"]})
            cumulative = self.history.add(local)
            summary["workflow"] = {"schema_version": SCHEMA, "parent_session_id": self.manifest["parent_session_id"],
                                   "reused_task_ids": self.manifest["reused_task_ids"], "resume_revision": self.manifest["resume_revision"],
                                   "cumulative_budget": cumulative.json(), "local_evidence_available": not self._proof_disabled,
                                   "automatic_workflow_resume": False, "resume_requires_inspection": True}
            atomic_json(self.directory / "summary.json", summary)
            self.audit.append("workflow_sealed", manifest_sha256=digest(self.manifest),
                              record_file_sha256=sha_bytes(self._last_record_path.read_bytes()),
                              summary_file_sha256=sha_bytes((self.directory / "summary.json").read_bytes()),
                              native_status=record.status)
        except Exception as exc:
            self.audit.append("workflow_evidence_unavailable", task_id=self.task_id, error_type=type(exc).__name__,
                              reason="workflow_terminal_seal_failed")
        return summary
