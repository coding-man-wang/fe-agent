"""Opt-in full-execution run supervisor. Existing Harness gates remain authoritative.

No context is installed for legacy entry points. Budget accounting is for the
metered LLM provider, not embeddings, rerank or upstream preparation.
"""

from __future__ import annotations

from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, asdict
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import re
import subprocess
import tempfile
from time import monotonic
from uuid import uuid4


class HarnessBlocked(RuntimeError):
    def __init__(self, code: str):
        self.code = code
        super().__init__(f"harness_v17:{code}")


def canonical(value):
    return json.dumps(
        value, ensure_ascii=True, sort_keys=True, separators=(",", ":"), allow_nan=False
    ).encode("utf-8")


def digest(value):
    return hashlib.sha256(canonical(value)).hexdigest()


def now():
    return datetime.now(timezone.utc).isoformat()


def atomic_json(path: Path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = None
    try:
        with tempfile.NamedTemporaryFile(
            dir=path.parent, prefix=".v17-", delete=False
        ) as f:
            tmp = Path(f.name)
            f.write(canonical(value) + b"\n")
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)
    finally:
        if tmp is not None and tmp.exists():
            tmp.unlink()


def load_json(path):
    def no_duplicate(pairs):
        result = {}
        for key, value in pairs:
            if key in result:
                raise ValueError("duplicate JSON key")
            result[key] = value
        return result

    return json.loads(
        Path(path).read_text(encoding="utf-8-sig"),
        object_pairs_hook=no_duplicate,
        parse_constant=lambda _: (_ for _ in ()).throw(ValueError("non-finite JSON")),
    )


def hex_id(value, size):
    if not isinstance(value, str) or not re.fullmatch(r"[0-9a-f]{%d}" % size, value):
        raise ValueError("invalid identity")
    return value


def safe_path(path):
    # Canonical POSIX repository paths; reject Windows aliases and .git internals.
    if (
        not isinstance(path, str)
        or not path
        or len(path) > 1024
        or any(ord(c) < 32 or ord(c) == 127 for c in path)
        or any(c in path for c in '\\:*?"<>|')
    ):
        raise ValueError("invalid repository path")
    for part in path.split("/"):
        if (
            part in ("", ".", "..")
            or part.endswith((".", " "))
            or part.casefold() in (".git", ".fe-agent")
            or part.split(".")[0].casefold()
            in {
                "con",
                "prn",
                "aux",
                "nul",
                *[f"com{i}" for i in range(1, 10)],
                *[f"lpt{i}" for i in range(1, 10)],
            }
        ):
            raise ValueError("invalid repository path component")
    return path


def path_set(paths):
    if not isinstance(paths, (tuple, list)):
        raise ValueError("paths must be an array")
    result = tuple(safe_path(p) for p in paths)
    if len({p.casefold() for p in result}) != len(result):
        raise ValueError("duplicate or case-alias paths")
    return tuple(sorted(result))


@dataclass(frozen=True)
class RunPolicy:
    case_id: str
    revision: str
    approved_paths: tuple[str, ...] = ()
    protected_prefixes: tuple[str, ...] = ()
    approval_mode: str = "deny"  # deny / interactive / explicit_scope
    max_provider_attempts: int = 40
    max_task_attempts: int = 12
    max_total_tokens: int = 400000
    max_task_tokens: int = 120000
    max_unknown_attempts: int = 2
    max_proposals: int = 12
    max_request_bytes: int = 800000
    max_elapsed_seconds: float = 1800
    max_provider_seconds: float = 180
    # Optional v1.8.1 limits. None preserves legacy policy identity and behavior.
    max_active_seconds: float | None = None
    max_approval_wait_seconds: float | None = None

    def __post_init__(self):
        if not isinstance(self.case_id, str) or not re.fullmatch(
            r"[A-Za-z0-9_-]{1,80}", self.case_id
        ):
            raise ValueError("invalid case_id")
        hex_id(self.revision, 40)
        object.__setattr__(self, "approved_paths", path_set(self.approved_paths))
        object.__setattr__(
            self, "protected_prefixes", path_set(self.protected_prefixes)
        )
        if self.approval_mode not in ("deny", "interactive", "explicit_scope"):
            raise ValueError("invalid approval_mode")
        for name in (
            "max_provider_attempts",
            "max_task_attempts",
            "max_total_tokens",
            "max_task_tokens",
            "max_unknown_attempts",
            "max_proposals",
            "max_request_bytes",
        ):
            value = getattr(self, name)
            if type(value) is not int or value < (
                0 if name == "max_unknown_attempts" else 1
            ):
                raise ValueError(f"invalid {name}")
        for name in ("max_elapsed_seconds", "max_provider_seconds"):
            value = getattr(self, name)
            if (
                type(value) not in (int, float)
                or not math.isfinite(value)
                or value <= 0
            ):
                raise ValueError(f"invalid {name}")
        for name in ("max_active_seconds", "max_approval_wait_seconds"):
            value = getattr(self, name)
            if value is not None and (
                type(value) not in (int, float)
                or not math.isfinite(value)
                or value <= 0
            ):
                raise ValueError(f"invalid {name}")
        if (
            self.max_active_seconds is not None
            and self.max_active_seconds > self.max_elapsed_seconds
        ):
            raise ValueError("active budget exceeds elapsed budget")
        if (
            self.max_task_attempts > self.max_provider_attempts
            or self.max_task_tokens > self.max_total_tokens
        ):
            raise ValueError("task budget exceeds run budget")
        if any(self.is_protected(p) for p in self.approved_paths):
            raise ValueError("approved paths overlap protected scope")

    @classmethod
    def load(cls, path):
        value = load_json(path)
        if not isinstance(value, dict):
            raise ValueError("policy must be an object")
        if (
            value.get("schema_version") != 1
            or type(value.get("schema_version")) is not int
        ):
            raise ValueError("unsupported policy version")
        return cls(**{k: v for k, v in value.items() if k != "schema_version"})

    def json(self):
        values = asdict(self)
        # Existing sessions/receipts must keep their original canonical digest.
        for name in ("max_active_seconds", "max_approval_wait_seconds"):
            if values[name] is None:
                del values[name]
        return {"schema_version": 1, **values}

    def is_protected(self, path):
        p = path.casefold()
        return any(
            p == v.casefold() or p.startswith(v.casefold() + "/")
            for v in self.protected_prefixes
        )

    def permits(self, paths):
        return bool(paths) and all(
            p in self.approved_paths and not self.is_protected(p) for p in paths
        )


def git(root, *args):
    return subprocess.run(
        ["git", "-C", str(root), *args],
        check=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        timeout=30,
    ).stdout


def head(root):
    return hex_id(git(root, "rev-parse", "HEAD").decode("ascii").strip(), 40)


def changed_paths(root):
    raw = git(root, "diff", "--no-renames", "--name-only", "-z", "HEAD", "--") + git(
        root, "ls-files", "--others", "--exclude-standard", "-z"
    )
    return set(safe_path(p.decode("utf-8")) for p in raw.split(b"\0") if p)


def checked_root(root, parent):
    root = Path(root).resolve(strict=True)
    parent = Path(parent).resolve(strict=True)
    if root == parent or not root.is_relative_to(parent):
        raise HarnessBlocked("workspace_outside_run")
    actual = Path(
        os.fsdecode(git(root, "rev-parse", "--show-toplevel").rstrip(b"\r\n"))
    ).resolve()
    if actual != root:
        raise HarnessBlocked("workspace_git_root_mismatch")
    return root


def file_hash(root, relative):
    p = root
    for segment in safe_path(relative).split("/"):
        p = p / segment
        if p.is_symlink() or (hasattr(p, "is_junction") and p.is_junction()):
            raise HarnessBlocked("workspace_link")
    if not p.is_file() or not p.resolve().is_relative_to(root):
        raise HarnessBlocked("workspace_file_missing")
    return hashlib.sha256(p.read_bytes()).hexdigest()


@contextmanager
def exclusive_session(directory):
    """Process-held OS lock; released by OS on crash. No stale PID guessing."""
    directory = Path(directory)
    with (directory / "session.lock").open("a+b") as lock:
        lock.seek(0, os.SEEK_END)
        if lock.tell() == 0:
            lock.write(b"0")
            lock.flush()
        lock.seek(0)
        if os.name == "nt":
            import msvcrt

            try:
                msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
            except OSError as exc:
                raise HarnessBlocked("session_busy") from exc
            try:
                yield
            finally:
                lock.seek(0)
                msvcrt.locking(lock.fileno(), msvcrt.LK_UNLCK, 1)
        else:
            import fcntl

            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except OSError as exc:
                raise HarnessBlocked("session_busy") from exc
            try:
                yield
            finally:
                fcntl.flock(lock, fcntl.LOCK_UN)


class AuditLog:
    """Append-only local event chain. Detects corruption, not malicious rewriting."""

    def __init__(self, path):
        self.path = Path(path)
        self.events = self.read(self.path) if self.path.exists() else []

    @staticmethod
    def read(path):
        raw = Path(path).read_bytes()
        if raw and not raw.endswith(b"\n"):
            raise ValueError("incomplete audit tail")
        events, previous = [], "0" * 64
        for i, line in enumerate(raw.splitlines(), 1):
            row = json.loads(line)
            recorded = row.pop("sha256")
            if (
                row.get("seq") != i
                or row.get("previous_sha256") != previous
                or digest(row) != recorded
            ):
                raise ValueError("audit chain mismatch")
            row["sha256"] = recorded
            events.append(row)
            previous = recorded
        return events

    def append(self, event, **data):
        row = {
            "seq": len(self.events) + 1,
            "timestamp": now(),
            "event": event,
            "previous_sha256": self.events[-1]["sha256"] if self.events else "0" * 64,
            "data": data,
        }
        row["sha256"] = digest(row)
        with self.path.open("ab") as f:
            f.write(canonical(row) + b"\n")
            f.flush()
            os.fsync(f.fileno())
        self.events.append(row)
        return row


def classify(record):
    """Conservative classification. Unknown errors are never auto-retryable."""
    failed = [t for t in record.get("tasks", []) if t.get("status") == "failed"]
    error = (
        str(record.get("error") or "")
        + "\n"
        + "\n".join(str(t.get("error") or "") for t in failed)
    )
    if "harness_v17:" in error:
        code = error.split("harness_v17:", 1)[1].split()[0].strip(".,:;\"'")
        return {
            "category": "policy_block",
            "code": code,
            "action": "inspect_policy_and_checkpoint",
        }
    if any(
        c.get("status") == "failed"
        for t in failed
        for c in t.get("verification_checks", [])
    ) or any(t.get("verification_status") == "failed" for t in failed):
        return {
            "category": "verification",
            "action": "inspect_verification_and_journal",
        }
    if any(t.get("unresolved_execution_obligation_ids") for t in failed):
        return {
            "category": "evidence_or_obligation",
            "action": "reassess_current_context",
        }
    evaluation = record.get("evaluation") or {}
    if record.get("status") == "completed" and evaluation.get("status") != "passed":
        return {
            "category": "acceptance",
            "action": "inspect_independent_evaluation",
            "reasons": evaluation.get("failure_reasons", []),
        }
    if (
        record.get("status") == "completed"
        and evaluation.get("status") == "passed"
        and not failed
        and evaluation.get("verification_passed") is True
        and evaluation.get("hidden_acceptance_passed") is True
        and not evaluation.get("forbidden_change_hits")
    ):
        return {"category": "accepted", "action": "none"}
    if record.get("status") == "running":
        return {
            "category": "unfinished",
            "action": "inspect_checkpoint_and_native_journals",
        }
    if any(t.get("proposal_id") or t.get("workspace_id") for t in failed):
        return {
            "category": "execution_uncertain",
            "action": "inspect_native_journal_before_retry",
        }
    # Recognize native failures caught inside FullExecution. Keep verification,
    # approval/policy and possibly-applied workspace decisions authoritative.
    # A recognized error is diagnostic only, never a workflow retry permission.
    if record.get("status") == "failed":
        known_errors = {
            "BenchmarkTextModelError": (
                "model_output_contract",
                "inspect_model_output_metadata_no_automatic_retry",
            ),
            "TimeoutError": (
                "timeout",
                "inspect_provider_and_elapsed_budgets_no_automatic_retry",
            ),
            "PreparationError": (
                "execution_preparation",
                "inspect_context_and_create_contract_no_automatic_retry",
            ),
            "ChangeSurfaceResolutionError": (
                "change_surface_resolution",
                "inspect_surface_evidence_no_automatic_retry",
            ),
        }
        errors = [(str(t.get("error") or ""), t.get("task_id")) for t in failed]
        errors.append((str(record.get("error") or ""), None))
        for message, task_id in errors:
            error_type = message.partition(":")[0].strip()
            if error_type not in known_errors:
                continue
            category, action = known_errors[error_type]
            verdict = {
                "category": category,
                "action": action,
                "error_type": error_type,
                "failed_task_ids": [t["task_id"] for t in failed if t.get("task_id")],
            }
            if task_id:
                verdict["failure_task_id"] = task_id
            if error_type == "BenchmarkTextModelError":
                # The adapter emits controlled codes; don't copy raw model text
                # or arbitrary native exception messages into the audit summary.
                allowed_codes = {
                    "empty_content",
                    "missing_object",
                    "invalid_json",
                    "duplicate_key",
                    "non_finite_number",
                    "non_object",
                    "incomplete_response",
                    "content_filter",
                    "non_completed_response",
                    "unexpected_tool_call",
                }
                codes = re.findall(r"(?:^|[; ]+)code=([a-z_]+)(?=;|\s|$)", message)
                codes = [code for code in codes if code in allowed_codes]
                if codes:
                    verdict["code"] = codes[-1]
            return verdict
    return {"category": "unknown", "action": "manual_diagnosis_no_automatic_retry"}


_CURRENT: ContextVar[RunControl | None] = ContextVar(
    "fe_agent_v17_control", default=None
)


def current_control():
    return _CURRENT.get()


@contextmanager
def activate(control):
    if current_control() is not None:
        raise RuntimeError("nested harness run not supported")
    token = _CURRENT.set(control)
    try:
        yield control
    finally:
        _CURRENT.reset(token)


class RunControl:
    def __init__(self, *, root, repository, policy, clock=monotonic, approver=None):
        self.root = Path(root).resolve(strict=True)
        self.repository = Path(repository).resolve(strict=True)
        self.policy = policy
        self.clock = clock
        self.approver = approver
        self.session_id = uuid4().hex
        self.directory = (
            self.root / ".fe-agent" / "benchmark" / "harness_v17" / self.session_id
        )
        self.directory.mkdir(parents=True, exist_ok=False)
        self.audit = AuditLog(self.directory / "events.jsonl")
        self.started = clock()
        self.approval_wait_seconds = 0.0
        self.full_run_id = None
        self.task_id = None
        self.revision = policy.revision
        self.meter = None
        self.task_mark = 0
        self.approvals = {}
        self.applied = set()  # application started, not proof of application success
        self.block_code = None
        self.checkpoint_count = 0
        atomic_json(self.directory / "policy.json", policy.json())
        self.audit.append(
            "session_created",
            session_id=self.session_id,
            repository=str(self.repository),
            policy_sha256=digest(policy.json()),
        )

    @property
    def run_root(self):
        return (
            self.root
            / ".fe-agent"
            / "benchmark"
            / "full_execution"
            / hex_id(self.full_run_id, 32)
        )

    def block(self, code):
        if self.block_code is None:
            self.block_code = code
            self.audit.append(
                "blocked", task_id=self.task_id, code=code, revision=self.revision
            )
        raise HarnessBlocked(self.block_code)

    def bind(self, service, case):
        if self.full_run_id is not None:
            self.block("duplicate_run")
        if (
            case.case_id != self.policy.case_id
            or case.base_commit_sha != self.policy.revision
            or Path(service.fe_agent_root).resolve() != self.root
            or Path(service.benchmark_repository).resolve() != self.repository
            or service.context_policy_mode != "baseline"
            or service.experimental_context_active
            or service.model_usage_meter is None
        ):
            self.block("run_identity_mismatch")
        if head(self.repository) != self.policy.revision or changed_paths(
            self.repository
        ):
            self.block("source_revision_or_dirty")
        rid = hex_id(service.run_id, 32)
        expected_root = self.root / ".fe-agent" / "benchmark" / "full_execution" / rid
        if Path(service.run_root).resolve() != expected_root.resolve():
            self.block("run_root_mismatch")
        if service.model_usage_meter.mark() != 0:
            self.block("meter_not_fresh")
        self.audit.append(
            "run_bound", full_run_id=rid, revision=self.revision, case_id=case.case_id
        )
        self.full_run_id = rid
        self.meter = service.model_usage_meter
        self.check("run_start")

    def _time_usage(self):
        wall = self.clock() - self.started
        return wall, max(0.0, wall - self.approval_wait_seconds)

    def _remaining_time(self):
        wall, active = self._time_usage()
        remaining = self.policy.max_elapsed_seconds - wall
        if remaining <= 0:
            self.block("elapsed_budget")
        if self.policy.max_active_seconds is not None:
            active_remaining = self.policy.max_active_seconds - active
            if active_remaining <= 0:
                self.block("active_elapsed_budget")
            remaining = min(remaining, active_remaining)
        return remaining

    def check(self, stage, *, provider=False):
        if self.block_code:
            raise HarnessBlocked(self.block_code)
        if self.full_run_id is None or self.meter is None:
            self.block("run_not_bound")
        self._remaining_time()
        total = self.meter.snapshot()
        task = self.meter.snapshot(self.task_mark)
        for report, attempts, tokens, prefix in (
            (
                total,
                self.policy.max_provider_attempts,
                self.policy.max_total_tokens,
                "run",
            ),
            (task, self.policy.max_task_attempts, self.policy.max_task_tokens, "task"),
        ):
            # Equality is allowed for already-paid work, not another provider call.
            if report["calls"] > attempts or provider and report["calls"] >= attempts:
                self.block(prefix + "_attempt_budget")
            if (
                report["known_total_tokens"] > tokens
                or provider
                and report["known_total_tokens"] >= tokens
            ):
                self.block(prefix + "_token_budget")
        if total["usage_missing_calls"] > self.policy.max_unknown_attempts:
            self.block("unknown_usage_budget")
        self.audit.append(
            "gate_passed",
            stage=stage,
            task_id=self.task_id,
            known_tokens=total["known_total_tokens"],
            provider_attempts=total["calls"],
            unknown_usage_calls=total["usage_missing_calls"],
        )

    def task_start(self, task, revision):
        # Check prior task before resetting its budget.
        self.check("previous_task_boundary")
        self.revision = hex_id(revision, 40)
        self.task_id = task.task_id
        self.task_mark = self.meter.mark()
        self.audit.append(
            "task_started",
            task_id=self.task_id,
            task_type=task.task_type,
            revision=self.revision,
        )

    def before_provider(self, meter, request):
        if meter is not self.meter:
            self.block("unexpected_meter")
        # Current native workflow is serial. Do not admit concurrent calls with
        # ambiguous per-attempt attribution or budget reservations.
        if meter.snapshot().get("in_flight_calls", 0):
            self.block("concurrent_provider_attempt")
        self.check("provider_admission", provider=True)
        if (
            len(request.model_dump_json().encode("utf-8"))
            > self.policy.max_request_bytes
        ):
            self.block("request_byte_budget")
        remaining = self._remaining_time()
        self.audit.append(
            "provider_started", task_id=self.task_id, attempt=meter.mark() + 1
        )
        return min(self.policy.max_provider_seconds, remaining)

    def after_provider(self, meter, entry):
        self.audit.append(
            "provider_finished",
            task_id=self.task_id,
            attempt=meter.mark(),
            **{
                k: entry.get(k)
                for k in (
                    "status",
                    "latency_ms",
                    "prompt_tokens",
                    "completion_tokens",
                    "total_tokens",
                    "error_type",
                )
            },
        )
        # A provider can exceed the budget; do not claim pre-billing enforcement.
        # Latch on the next boundary. Never relabel a successful billed attempt.

    def _identity(self, proposal, review, revision):
        paths = path_set([p.relative_path for p in proposal.patches])
        return {
            "session_id": self.session_id,
            "full_run_id": self.full_run_id,
            "task_id": proposal.task_id,
            "revision": hex_id(revision, 40),
            "proposal_id": hex_id(review.proposal_id, 64),
            "proposal_sha256": digest(proposal.model_dump(mode="json")),
            "paths": list(paths),
            "policy_sha256": digest(self.policy.json()),
        }

    def authorize(self, proposal, review, revision):
        self.check("before_approval")
        identity = self._identity(proposal, review, revision)
        pid = identity["proposal_id"]
        if identity["task_id"] != self.task_id or revision != self.revision:
            self.block("proposal_identity_mismatch")
        if not self.policy.permits(identity["paths"]):
            self.block("proposal_scope_denied")
        if pid in self.approvals or len(self.approvals) >= self.policy.max_proposals:
            self.block("proposal_limit_or_duplicate")
        if self.policy.approval_mode == "deny":
            self.block("approval_required")
        folder = self.directory / "proposals" / pid
        folder.mkdir(parents=True, exist_ok=False)
        atomic_json(folder / "proposal.json", proposal.model_dump(mode="json"))
        atomic_json(folder / "request.json", identity)
        self.audit.append("approval_requested", **identity)
        if self.policy.approval_mode == "interactive":
            self.audit.append(
                "approval_wait_started", task_id=self.task_id, proposal_id=pid
            )
            wait_started = self.clock()
            accepted = False
            returned = False
            try:
                accepted = (
                    self.approver is not None
                    and self.approver(identity, review, folder) is True
                )
                returned = True
            finally:
                waited = max(0.0, self.clock() - wait_started)
                self.approval_wait_seconds += waited
                self.audit.append(
                    "approval_wait_finished",
                    task_id=self.task_id,
                    proposal_id=pid,
                    waited_seconds=round(waited, 3),
                    input_result=(
                        "accepted"
                        if accepted
                        else "denied" if returned else "interrupted"
                    ),
                )
            if not accepted:
                self.block("approval_denied")
            # Synchronous console input cannot be interrupted by this policy;
            # expired input is rejected on return, before any receipt/write.
            if (
                self.policy.max_approval_wait_seconds is not None
                and waited >= self.policy.max_approval_wait_seconds
            ):
                self.block("approval_wait_budget")
        self.check("after_approval")
        # Recompute after waiting for user; receipt binds exact proposal, not just paths.
        if identity != self._identity(proposal, review, revision):
            self.block("proposal_changed_during_approval")
        receipt = {**identity, "mode": self.policy.approval_mode, "approved_at": now()}
        atomic_json(folder / "receipt.json", receipt)
        self.audit.append("approval_granted", **receipt)
        self.approvals[pid] = identity

    def _workspace(self, workspace, proposal, review, revision):
        identity = self._identity(proposal, review, revision)
        pid = identity["proposal_id"]
        if (
            self.approvals.get(pid) != identity
            or self.task_id != identity["task_id"]
            or self.revision != revision
        ):
            self.block("approval_binding_mismatch")
        if (
            workspace.status != "ready"
            or workspace.task_id != proposal.task_id
            or workspace.proposal_id != pid
            or workspace.base_commit_sha != revision
            or Path(workspace.repository_root).resolve() != self.repository
        ):
            self.block("workspace_identity_mismatch")
        root = checked_root(workspace.worktree_path, self.run_root / "worktrees")
        if (
            head(root) != revision
            or git(root, "symbolic-ref", "--short", "HEAD").decode().strip()
            != workspace.branch_name
        ):
            self.block("workspace_revision_mismatch")
        return pid, root

    def before_apply(self, workspace, proposal, review):
        self.check("before_patch_apply")
        pid, root = self._workspace(
            workspace, proposal, review, workspace.base_commit_sha
        )
        if (
            pid in self.applied
            or changed_paths(root)
            or git(root, "diff", "--cached", "--name-only", "-z")
        ):
            self.block("duplicate_or_dirty_apply")
        self.audit.append(
            "patch_apply_started",
            task_id=self.task_id,
            proposal_id=pid,
            workspace_id=workspace.workspace_id,
            revision=self.revision,
        )
        self.applied.add(pid)

    def before_commit(self, workspace, proposal, review, revision):
        self.check("before_commit")
        pid, root = self._workspace(workspace, proposal, review, revision)
        if pid not in self.applied:
            self.block("apply_not_observed")
        if changed_paths(root) != set(self.approvals[pid]["paths"]) or git(
            root, "diff", "--cached", "--name-only", "-z"
        ):
            self.block("actual_write_scope_mismatch")
        if any(
            file_hash(root, p.relative_path) != p.after_sha256 for p in proposal.patches
        ):
            self.block("actual_after_hash_mismatch")
        self.audit.append(
            "commit_admitted",
            task_id=self.task_id,
            proposal_id=pid,
            workspace_id=workspace.workspace_id,
            revision=revision,
        )

    def record_saved(self, record, path):
        if record.run_id != self.full_run_id or record.case_id != self.policy.case_id:
            self.block("checkpoint_identity_mismatch")
        data = record.model_dump(mode="json")
        self.checkpoint_count += 1
        row = self.audit.append(
            "native_checkpoint_saved",
            checkpoint=self.checkpoint_count,
            run_id=record.run_id,
            status=record.status,
            task_ids=[t["task_id"] for t in data["tasks"]],
            record_file_sha256=hashlib.sha256(Path(path).read_bytes()).hexdigest(),
        )
        atomic_json(
            self.directory / "checkpoint.json",
            {"schema_version": 1, **row["data"], "event_sha256": row["sha256"]},
        )

    def finish(self, record=None, error=None):
        data = record.model_dump(mode="json") if record is not None else None
        verdict = (
            classify(data)
            if data
            else {
                "category": "interrupted_or_preflight_failed",
                "action": "inspect_audit_and_native_record",
            }
        )
        if verdict["category"] == "accepted" and not self.block_code:
            try:
                self.check("run_completed")
            except HarnessBlocked:
                pass  # block() already latched the reason; still publish summary.
        if self.block_code:
            verdict = {
                "category": "policy_block",
                "code": self.block_code,
                "action": "inspect_policy_and_checkpoint",
            }
        usage = self.meter.snapshot() if self.meter is not None else None
        wall, active = self._time_usage()

        summary = {
            "schema_version": 1,
            "session_id": self.session_id,
            "full_run_id": self.full_run_id,
            "case_id": self.policy.case_id,
            "revision": self.policy.revision,
            "verdict": verdict,
            "native_status": data.get("status") if data else None,
            "evaluation_status": (
                (data.get("evaluation") or {}).get("status") if data else None
            ),
            "error_type": type(error).__name__ if error else verdict.get("error_type"),
            "usage": usage,
            "elapsed_seconds": round(wall, 3),
            "active_elapsed_seconds": round(active, 3),
            "approval_wait_seconds": round(self.approval_wait_seconds, 3),
            "approval_count": len(self.approvals),
            "apply_started_count": len(self.applied),
            "checkpoints": self.checkpoint_count,
            "automatic_workflow_resume": False,
            "production_active_enabled": False,
        }
        self.audit.append(
            "session_finished",
            category=verdict["category"],
            full_run_id=self.full_run_id,
        )
        atomic_json(self.directory / "summary.json", summary)
        return summary

    def after_commit(self, workspace, proposal, review, revision, commit):
        # The native commit already occurred in an isolated worktree. If its
        # result diverges, block publication; do not silently reset or retry.
        root = checked_root(workspace.worktree_path, self.run_root / "worktrees")
        if (
            commit.parent_sha != revision
            or head(root) != commit.commit_sha
            or changed_paths(root)
        ):
            self.block("committed_identity_mismatch")
        raw = git(
            root,
            "diff",
            "--no-renames",
            "--name-only",
            "-z",
            revision,
            commit.commit_sha,
            "--",
        )
        paths = {safe_path(p.decode("utf-8")) for p in raw.split(b"\0") if p}
        if paths != set(self.approvals[review.proposal_id]["paths"]) or any(
            file_hash(root, p.relative_path) != p.after_sha256 for p in proposal.patches
        ):
            self.block("committed_scope_or_content_mismatch")
        self.audit.append(
            "commit_observed",
            task_id=self.task_id,
            proposal_id=review.proposal_id,
            parent=revision,
            commit_sha=commit.commit_sha,
        )


def session_directory(root, session_id):
    return (
        Path(root).resolve(strict=True)
        / ".fe-agent"
        / "benchmark"
        / "harness_v17"
        / hex_id(session_id, 32)
    )


def inspect_session(root, session_id):
    directory = session_directory(root, session_id)
    events = AuditLog.read(directory / "events.jsonl")
    if (
        not events
        or events[0]["event"] != "session_created"
        or events[0]["data"]["session_id"] != session_id
    ):
        raise ValueError("invalid session identity")
    policy = RunPolicy.load(directory / "policy.json")
    if events[0]["data"]["policy_sha256"] != digest(policy.json()):
        raise ValueError("policy identity mismatch")
    bound = [e["data"] for e in events if e["event"] == "run_bound"]
    if len(bound) > 1:
        raise ValueError("multiple run identities")
    rid = hex_id(bound[0]["full_run_id"], 32) if bound else None
    native_record = None
    checkpoint_ok = False
    if rid:
        native_path = (
            Path(root).resolve()
            / ".fe-agent"
            / "benchmark"
            / "full_execution"
            / "runs"
            / (rid + ".json")
        )
        if native_path.is_file():
            native_record = load_json(native_path)
            if (
                native_record["run_id"] != rid
                or native_record["case_id"] != policy.case_id
                or native_record["base_commit_sha"] != policy.revision
            ):
                raise ValueError("native record identity mismatch")
            checkpoint = directory / "checkpoint.json"
            saved = [e for e in events if e["event"] == "native_checkpoint_saved"]
            if checkpoint.is_file() and saved:
                cp = load_json(checkpoint)
                checkpoint_ok = (
                    cp
                    == {
                        "schema_version": 1,
                        **saved[-1]["data"],
                        "event_sha256": saved[-1]["sha256"],
                    }
                    and cp["record_file_sha256"]
                    == hashlib.sha256(native_path.read_bytes()).hexdigest()
                )
    summary = (
        load_json(directory / "summary.json")
        if (directory / "summary.json").is_file()
        else None
    )
    if summary is not None and (
        summary["session_id"] != session_id
        or summary["full_run_id"] != rid
        or summary["revision"] != policy.revision
    ):
        raise ValueError("summary identity mismatch")
    return {
        "session_id": session_id,
        "full_run_id": rid,
        "event_count": len(events),
        "checkpoint_matches_native_record": checkpoint_ok,
        "native_status": native_record.get("status") if native_record else None,
        "classification": classify(native_record) if native_record else None,
        "summary": summary,
        "last_event": events[-1]["event"],
        "apply_started": [
            e["data"] for e in events if e["event"] == "patch_apply_started"
        ],
        "commit_observed": [
            e["data"] for e in events if e["event"] == "commit_observed"
        ],
        "automatic_workflow_resume": False,
    }


async def recover_proposal(
    *, root, session_id, proposal_id, action="inspect", confirmation=None
):
    """Explicit proposal-level recovery; no model, no commit, no task-plan resume."""
    from agent_core.coding.approval_store import ApprovalStore
    from agent_core.coding.execution_journal import ExecutionJournalStore
    from agent_core.coding.patch_generation_model import FilePatchProposal
    from agent_core.coding.recovery import RecoveryInspector, SafeRollbackService
    from agent_core.coding.resume import PatchResumeService
    from agent_core.coding.reviewer import PatchReviewer
    from agent_core.git.workspace_store import GitWorkspaceStore
    from agent_core.git.workspace_binding import WorkspaceBindingService

    if action not in ("inspect", "resume", "rollback"):
        raise ValueError("invalid recovery action")
    proposal_id = hex_id(proposal_id, 64)
    directory = session_directory(root, session_id)
    with exclusive_session(directory):
        state = inspect_session(root, session_id)
        policy = RunPolicy.load(directory / "policy.json")
        audit = AuditLog(directory / "events.jsonl")
        # Recovery is allowed only for an originally approved and started proposal.
        starts = [e for e in state["apply_started"] if e["proposal_id"] == proposal_id]
        if len(starts) != 1 or any(
            e["proposal_id"] == proposal_id for e in state["commit_observed"]
        ):
            raise HarnessBlocked("proposal_not_recoverable")
        start = starts[0]
        folder = directory / "proposals" / proposal_id
        raw = load_json(folder / "proposal.json")
        identity = load_json(folder / "request.json")
        receipt = load_json(folder / "receipt.json")
        if (
            {k: receipt[k] for k in identity} != identity
            or identity["proposal_sha256"] != digest(raw)
            or identity["session_id"] != session_id
            or identity["full_run_id"] != state["full_run_id"]
            or identity["proposal_id"] != proposal_id
            or identity["revision"] != start["revision"]
            or identity["policy_sha256"] != digest(policy.json())
            or not policy.permits(identity["paths"])
            or not any(
                e["event"] == "approval_granted" and e["data"] == receipt
                for e in audit.events
            )
        ):
            raise HarnessBlocked("recovery_receipt_mismatch")
        proposal = FilePatchProposal.model_validate(raw)
        review = PatchReviewer().prepare(proposal)
        if (
            review.proposal_id != proposal_id
            or proposal.task_id != identity["task_id"]
            or list(path_set([p.relative_path for p in proposal.patches]))
            != identity["paths"]
        ):
            raise HarnessBlocked("recovery_proposal_mismatch")
        run_root = (
            Path(root).resolve()
            / ".fe-agent"
            / "benchmark"
            / "full_execution"
            / state["full_run_id"]
        )
        runtime = run_root / "state"
        workspace = GitWorkspaceStore(runtime).load(hex_id(start["workspace_id"], 64))
        source = Path(audit.events[0]["data"]["repository"]).resolve(strict=True)
        if (
            workspace.base_commit_sha != identity["revision"]
            or Path(workspace.repository_root).resolve() != source
        ):
            raise HarnessBlocked("recovery_workspace_mismatch")
        bound = await WorkspaceBindingService().bind(
            workspace=workspace, task_id=proposal.task_id, proposal_id=proposal_id
        )
        worktree = checked_root(bound.execution_root, run_root / "worktrees")
        if (
            head(worktree) != identity["revision"]
            or git(worktree, "symbolic-ref", "--short", "HEAD").decode().strip()
            != workspace.branch_name
        ):
            raise HarnessBlocked("recovery_workspace_revision_changed")
        if changed_paths(worktree) - set(identity["paths"]) or git(
            worktree, "diff", "--cached", "--name-only", "-z"
        ):
            raise HarnessBlocked("recovery_unexpected_workspace_changes")
        # Refuse to touch a worktree with an externally modified/staged target.
        approvals = ApprovalStore(runtime)
        approvals.require_approved(review=review)
        journals = ExecutionJournalStore(runtime)
        journal = journals.load(proposal_id)
        inspector = RecoveryInspector(worktree)
        assessment = inspector.inspect(proposal=proposal, journal=journal)
        fingerprint = digest(
            {
                "action_scope": identity,
                "workspace_id": workspace.workspace_id,
                "assessment": assessment.model_dump(mode="json"),
            }
        )
        result = {
            "proposal_id": proposal_id,
            "workspace_id": workspace.workspace_id,
            "worktree": str(worktree),
            "confirmation": fingerprint,
            "assessment": assessment.model_dump(mode="json"),
            "action": action,
            "workflow_resumed": False,
            "verification_required_after_recovery": True,
        }
        if action == "inspect":
            return result
        if confirmation != fingerprint:
            raise HarnessBlocked("recovery_confirmation_mismatch")
        if assessment.requires_manual_recovery or not getattr(
            assessment, "can_" + action
        ):
            raise HarnessBlocked("native_recovery_not_allowed")
        audit.append(
            "recovery_started",
            proposal_id=proposal_id,
            action=action,
            confirmation=fingerprint,
        )
        try:
            if action == "resume":
                PatchResumeService(
                    repository_root=worktree,
                    approval_store=approvals,
                    journal_store=journals,
                ).resume(proposal=proposal, journal=journal)
            else:
                SafeRollbackService(
                    repository_root=worktree, journal_store=journals
                ).rollback(proposal=proposal, journal=journal)
            result["assessment_after"] = inspector.inspect(
                proposal=proposal, journal=journals.load(proposal_id)
            ).model_dump(mode="json")
        except BaseException as exc:
            audit.append(
                "recovery_failed",
                proposal_id=proposal_id,
                action=action,
                error_type=type(exc).__name__,
            )
            raise
        audit.append("recovery_finished", proposal_id=proposal_id, action=action)
        return result
