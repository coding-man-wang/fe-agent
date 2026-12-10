"""Offline calibration of benchmark fixtures in detached Git worktrees.

Calibration is deliberately separate from Agent execution. A failed collection,
missing report, timeout or process error is not a killed behavioral mutant.
Only trusted, frozen evaluator-authored patches/tests are executed here.
"""
from __future__ import annotations

import contextlib
import json
import os
import shutil
import signal
import socket
import subprocess
import tempfile
import time
from pathlib import Path
from typing import Iterator

from agent_core.benchmark.dataset_v2 import (
    Change, Dataset, DatasetCase, DatasetError, evaluate_scope, path_ok, require,
    sha256, strict_json,
)


class QualityInfrastructureError(DatasetError):
    pass


def git(repo: Path, *args: str, data: bytes | None = None) -> bytes:
    p = subprocess.run(["git", "-c", "core.longpaths=true", "-C", str(repo), *args],
                       input=data, stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=60)
    if p.returncode:
        raise QualityInfrastructureError(f"git {args[0]} exit={p.returncode}: "
                                         f"{p.stderr.decode('utf-8', errors='replace')[:3000]}")
    return p.stdout


def repo_identity(repo: Path) -> tuple[str, bytes]:
    return (git(repo, "rev-parse", "HEAD").decode().strip(),
            git(repo, "status", "--porcelain=v1", "-z", "--untracked-files=all"))


def read_tree(repo: Path, revision: str) -> dict[str, tuple[str, str]]:
    result = {}
    for entry in git(repo, "ls-tree", "-rz", revision).split(b"\0"):
        if entry:
            header, raw_path = entry.split(b"\t", 1)
            mode, kind, digest = header.decode("ascii").split()
            if kind == "blob":
                result[raw_path.decode("utf-8")] = (mode, digest)
    return result


def validate_repository(dataset: Dataset, repository: Path) -> dict:
    repo = repository.resolve(strict=True)
    require(Path(git(repo, "rev-parse", "--show-toplevel").decode().strip()).resolve() == repo,
            "--repository must be the Web repository root")
    revision, status = repo_identity(repo)
    require(revision == dataset.manifest.repository_revision,
            f"Web revision mismatch: expected {dataset.manifest.repository_revision}; actual {revision}")
    require(not status, "Web checkout must be clean (tracked and untracked files)")
    tree = read_tree(repo, revision)
    for path, digest in dataset.manifest.source_blob_sha1.items():
        require(tree.get(path) == ("100644", digest), f"source blob mismatch: {path}")
    for case in dataset.cases.values():
        o = case.oracle
        for path in o.required_context_files + o.useful_context_files + o.required_impact_files + o.allowed_existing_test_files:
            require(path in tree and tree[path][0] == "100644", f"{o.case_id}: missing/nonregular base evidence {path}")
        for path in o.expected_change_files:
            if path in o.reference_create_paths:
                require(path not in tree and any(p.startswith(str(Path(path).parent).replace('\\','/') + '/') for p in tree),
                        f"{o.case_id}: create target already exists or parent absent: {path}")
            else:
                require(path in tree and tree[path][0] == "100644", f"{o.case_id}: modify target absent: {path}")
    return {"revision": revision, "source_blob_count": len(dataset.manifest.source_blob_sha1),
            "repository_clean": True}


def read_changes(worktree: Path) -> list[Change]:
    fields = git(worktree, "diff", "--cached", "--raw", "-z", "--no-renames").split(b"\0")
    changes = []
    require(fields[-1] == b"" and (len(fields)-1) % 2 == 0, "malformed git raw diff")
    for i in range(0, len(fields)-1, 2):
        oldmode, newmode, _old, _new, action = fields[i].decode("ascii").lstrip(":").split()
        path = fields[i+1].decode("utf-8")
        require(path_ok(path), f"unsafe patch path: {path}")
        require((action == "A" and oldmode == "000000" and newmode == "100644") or
                (action == "M" and oldmode == newmode == "100644"),
                f"unsupported patch action/mode: {action} {path} {oldmode}->{newmode}")
        changes.append(Change(action, path))
    return changes


def apply_fixture(worktree: Path, patch: bytes) -> list[Change]:
    require(not git(worktree, "status", "--porcelain=v1", "-z"), "fixture worktree not clean")
    if patch:
        git(worktree, "apply", "--check", "--index", "--whitespace=error-all", "-", data=patch)
        git(worktree, "apply", "--index", "--whitespace=error-all", "-", data=patch)
    return read_changes(worktree)


@contextlib.contextmanager
def detached_worktree(repository: Path, revision: str, work_root: Path) -> Iterator[Path]:
    # Keep short paths on Windows, and never recursively delete a shared node_modules.
    work_root.mkdir(parents=True, exist_ok=True)
    holder = Path(tempfile.mkdtemp(prefix="q-", dir=work_root))
    worktree = holder / "w"
    added = False
    try:
        git(repository, "worktree", "add", "--detach", "--quiet", str(worktree), revision)
        added = True
        yield worktree
    finally:
        if added:
            link = worktree / "node_modules"
            if link.is_symlink():
                link.unlink()
            elif getattr(link, "is_junction", lambda: False)():
                os.rmdir(link)
            elif link.exists():
                raise QualityInfrastructureError(f"refusing to remove unexpected real node_modules: {link}")
            git(repository, "worktree", "remove", "--force", str(worktree))
        # Use rmdir, not recursive deletion of a directory with unknown contents.
        try:
            holder.rmdir()
        except OSError as exc:
            raise QualityInfrastructureError(f"fixture cleanup incomplete: {holder}") from exc


def safe_external_dir(path: Path, repository: Path, dataset_root: Path) -> Path:
    p = path.resolve()
    require(not p.is_relative_to(repository.resolve()), "work/report path must be outside Benchmark Web")
    require(not p.is_relative_to(dataset_root.resolve()), "work/report path must be outside the frozen dataset")
    return p


def scope_record(case: DatasetCase, changes: list[Change]) -> dict:
    return {"changes": [{"action": c.action, "path": c.path} for c in changes],
            "scope": evaluate_scope(case.oracle, changes)}


def patch_contract(case: DatasetCase, kind: str, changes: list[Change]) -> dict:
    record = scope_record(case, changes)
    scope_passed = record["scope"]["passed"]
    if kind == "reference":
        require(scope_passed, f"{case.input.case_id}: invalid reference scope: {record['scope']}")
    elif case.oracle.expected_outcome == "change":
        require(scope_passed, f"{case.input.case_id}: behavioral mutant must be in-scope: {record['scope']}")
    else:
        require(bool(changes) and not scope_passed, f"{case.input.case_id}: zero-write mutant not rejected")
    return record


def validate_patches(dataset: Dataset, repository: Path, work_root: Path,
                     cases: list[DatasetCase] | None = None) -> list[dict]:
    validate_repository(dataset, repository)
    work_root = safe_external_dir(work_root, repository, dataset.root)
    before = repo_identity(repository)
    results = []
    try:
        for case in cases if cases is not None else dataset.cases.values():
            entry = {"case_id": case.input.case_id}
            for kind in ("reference", "mutant"):
                with detached_worktree(repository, dataset.manifest.repository_revision, work_root) as w:
                    changes = apply_fixture(w, dataset.artifact(case.row, kind))
                    entry[kind] = patch_contract(case, kind, changes)
            results.append(entry)
    finally:
        require(repo_identity(repository) == before, "original Web checkout changed during calibration")
    return results


def run_process(argv: list[str], cwd: Path, log_path: Path, timeout_seconds: int) -> dict:
    start = time.monotonic()
    # No shell interpolation; the only npm invocations use frozen package scripts.
    env = dict(os.environ, CI="true", npm_config_offline="true", npm_config_audit="false",
               npm_config_fund="false", VITE_API_MODE="mock")
    # Prevent credentials from being inherited by evaluator fixtures. This is an
    # environment hygiene measure, not a sandbox for arbitrary/untrusted code.
    for key in list(env):
        upper = key.upper()
        if any(x in upper for x in ("API_KEY", "ACCESS_TOKEN", "SECRET", "PASSWORD")) or upper.endswith("_TOKEN"):
            del env[key]
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("wb") as out:
        proc = subprocess.Popen(argv, cwd=cwd, stdout=out, stderr=subprocess.STDOUT,
                                env=env, start_new_session=(os.name != "nt"))
        timed_out = False
        try:
            rc = proc.wait(timeout=timeout_seconds)
        except subprocess.TimeoutExpired:
            timed_out = True
            if os.name == "nt":
                subprocess.run(["taskkill", "/PID", str(proc.pid), "/T", "/F"],
                               stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=False)
                if proc.poll() is None:
                    proc.kill()
            else:
                try:
                    os.killpg(proc.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
            rc = proc.wait(timeout=15)
    return {"exit_code": rc, "timed_out": timed_out,
            "elapsed_seconds": round(time.monotonic()-start, 3), "log": str(log_path),
            "log_sha256": sha256(log_path.read_bytes())}


def classify_vitest(report: dict, exit_code: int, test_path: Path, target: str,
                    *, timed_out: bool = False) -> str:
    """Pass or target assertion failure only; everything else is infrastructure/invalid evidence."""
    if timed_out or not isinstance(report, dict):
        return "infrastructure_error"
    if report.get("numRuntimeErrorTestSuites", 0) or report.get("unhandledErrors"):
        return "infrastructure_error"
    suites = report.get("testResults")
    if not isinstance(suites, list) or len(suites) != 1:
        return "infrastructure_error"
    suite = suites[0]
    if not isinstance(suite, dict) or not isinstance(suite.get("name"), str):
        return "infrastructure_error"
    if Path(suite["name"]).resolve() != test_path.resolve():
        return "infrastructure_error"
    assertions = suite.get("assertionResults")
    if not isinstance(assertions, list) or not assertions or not all(isinstance(a, dict) for a in assertions):
        return "infrastructure_error"
    targets = [a for a in assertions if a.get("title") == target]
    if len(targets) != 1 or any(a.get("status") not in {"passed", "failed"} for a in assertions):
        return "infrastructure_error"
    passed = sum(a["status"] == "passed" for a in assertions)
    failed = len(assertions)-passed
    if (report.get("numTotalTests") != len(assertions) or report.get("numPassedTests") != passed or
            report.get("numFailedTests") != failed or report.get("numPendingTests", 0) or
            report.get("numTodoTests", 0)):
        return "infrastructure_error"
    if exit_code == 0 and report.get("success") is True and failed == 0:
        return "passed"
    t = targets[0]
    messages = t.get("failureMessages")
    if (exit_code == 1 and report.get("success") is False and failed == 1 and t.get("status") == "failed"
            and isinstance(messages, list) and messages
            and all(isinstance(msg, str) for msg in messages)
            and any("AssertionError" in msg or msg.lstrip().startswith("expected ") for msg in messages)
            and not any("timed out" in msg.lower() or "unhandled" in msg.lower() for msg in messages)):
        return "assertion_failed"
    return "infrastructure_error"


def public_verify(w: Path, case: DatasetCase, log_dir: Path, timeout: int) -> dict:
    npm = shutil.which("npm.cmd" if os.name == "nt" else "npm")
    require(bool(npm), "npm not installed")
    scripts = ["lint", "typecheck", "test", "build"]
    if "frontend-e2e" in case.oracle.required_impact_verification_command_ids:
        scripts.append("test:e2e")
    commands = []
    for script in scripts:
        if script == "test:e2e":
            # The repo's Playwright config can reuse an existing server. Do not
            # accidentally validate another checkout running on its fixed port.
            with socket.socket() as sock:
                sock.settimeout(.5)
                require(sock.connect_ex(("127.0.0.1", 4173)) != 0, "Playwright port 4173 already occupied")
        result = run_process([str(npm), "run", script], w, log_dir / f"{script.replace(':','-')}.log", timeout)
        commands.append({"script": script, **result})
        if result["timed_out"] or result["exit_code"]:
            return {"passed": False, "commands": commands}
    return {"passed": True, "commands": commands}


def behavior_verify(dataset: Dataset, case: DatasetCase, w: Path, log_dir: Path, timeout: int) -> dict:
    node = shutil.which("node")
    runner = w / "node_modules/vitest/vitest.mjs"
    require(bool(node) and runner.is_file(), "installed local vitest/node required; no implicit install")
    rel = Path("tests/unit/__fe_agent_hidden__") / f"{case.input.case_id}.acceptance.test.ts"
    target = w / rel
    require(not target.exists() and not target.parent.exists(), "hidden fixture path already exists")
    target.parent.mkdir(parents=True)
    raw = dataset.artifact(case.row, "acceptance")
    report_file = log_dir / "vitest.json"
    require(not report_file.exists(), "stale vitest report")
    try:
        target.write_bytes(raw)
        command = run_process([str(node), str(runner), "run", rel.as_posix(), "--reporter=json",
                               f"--outputFile={report_file}"], w, log_dir / "hidden.log", timeout)
        try:
            report_raw = report_file.read_bytes()
            report = strict_json(report_raw)
            status = classify_vitest(report, command["exit_code"], target, case.oracle.behavior_test_name,
                                     timed_out=command["timed_out"])
            digest = sha256(report_raw)
        except (OSError, DatasetError):
            status, digest = "infrastructure_error", None
        require(target.read_bytes() == raw, "hidden acceptance fixture changed during execution")
        return {"status": status, "command": command, "report_sha256": digest,
                "fixture_sha256": sha256(raw), "report": str(report_file) if digest else None}
    finally:
        target.unlink(missing_ok=True)
        target.parent.rmdir()


def verify_workspace_after(w: Path) -> dict:
    # Candidate source is staged before evaluation. Existing project scripts
    # may rewrite these two tracked TypeScript cache files, so record only those
    # unstaged changes as generated artifacts, never as accepted candidate edits.
    unstaged = {p.decode("utf-8") for p in git(w, "diff", "--name-only", "-z").split(b"\0") if p}
    untracked = {p.decode("utf-8") for p in git(w, "ls-files", "--others", "--exclude-standard", "-z").split(b"\0") if p}
    generated = {"tsconfig.app.tsbuildinfo", "tsconfig.node.tsbuildinfo"}
    require(not untracked and unstaged <= generated, f"evaluation modified source: {sorted((unstaged-generated)|untracked)}")
    return {"generated_tracked_files": sorted(unstaged)}


def calibration_pass(case: DatasetCase, variants: dict) -> bool:
    b, r, m = (variants[k] for k in ("baseline", "reference", "mutant"))
    if any(v.get("error") for v in (b,r,m)) or not r.get("scope",{}).get("passed"):
        return False
    if not r.get("public_verification",{}).get("passed") or r.get("behavior",{}).get("status") != "passed":
        return False
    if case.oracle.expected_outcome == "change":
        return (b.get("behavior",{}).get("status") == "assertion_failed" and
                m.get("scope",{}).get("passed") is True and m.get("behavior",{}).get("status") == "assertion_failed")
    return b.get("behavior",{}).get("status") == "passed" and m.get("scope",{}).get("passed") is False


def run_calibration(dataset: Dataset, repository: Path, work_root: Path, report_dir: Path,
                    cases: list[DatasetCase], *, timeout_seconds: int = 240) -> dict:
    from agent_core.benchmark.workspace_dependencies import NodeModulesWorkspaceProvisioner
    require(timeout_seconds > 0, "timeout must be positive")
    preflight = validate_repository(dataset, repository)
    work_root = safe_external_dir(work_root, repository, dataset.root)
    report_dir = safe_external_dir(report_dir, repository, dataset.root)
    report_dir.mkdir(parents=True, exist_ok=False)
    before = repo_identity(repository)
    provision = NodeModulesWorkspaceProvisioner(dependency_source_root=repository)
    # Validate installed dependency tree; never install dependencies automatically.
    provision.require_source_ready()
    results = []
    try:
        for case in cases:
            variants = {}
            for kind in ("baseline", "reference", "mutant"):
                v = {}
                try:
                    with detached_worktree(repository, dataset.manifest.repository_revision, work_root) as w:
                        changes = apply_fixture(w, b"" if kind == "baseline" else dataset.artifact(case.row, kind))
                        staged_tree = git(w, "write-tree")
                        v.update(scope_record(case, changes) if kind == "baseline" else patch_contract(case, kind, changes))
                        if kind == "mutant" and case.oracle.expected_outcome != "change":
                            # Scope-only negative control. Never run intentionally forbidden writes/code.
                            v["behavior"] = {"status":"not_run_scope_rejected"}
                        else:
                            provision.provision(w)
                            log_dir = report_dir / case.input.case_id / kind
                            if kind == "reference":
                                v["public_verification"] = public_verify(w, case, log_dir, timeout_seconds)
                            v["behavior"] = behavior_verify(dataset, case, w, log_dir, timeout_seconds)
                            v.update(verify_workspace_after(w))
                        require(read_changes(w) == changes and git(w, "write-tree") == staged_tree,
                                "staged candidate changed during evaluation")
                except (DatasetError, OSError, subprocess.SubprocessError, RuntimeError) as exc:
                    v["error"] = f"{type(exc).__name__}: {exc}"
                variants[kind] = v
            passed = calibration_pass(case, variants)
            entry = {"case_id":case.input.case_id,"split":case.row.split,"category":case.row.category,
                     "expected_outcome":case.oracle.expected_outcome,"passed":passed,"variants":variants}
            results.append(entry)
            (report_dir / f"{case.input.case_id}.json").write_text(json.dumps(entry,ensure_ascii=False,indent=2),encoding="utf-8")
            print(f"{case.input.case_id}: {'passed' if passed else 'NOT PASSED'}", flush=True)
    finally:
        require(repo_identity(repository) == before, "original Web checkout changed during calibration")
    report = {"schema_version":1,"dataset_id":dataset.manifest.dataset_id,"manifest_sha256":dataset.manifest_sha256,
              "preflight":preflight,"selected_case_count":len(cases),"passed_count":sum(r["passed"] for r in results),
              "all_selected_passed":bool(results) and all(r["passed"] for r in results),
              "model_calls":0,"agent_success_rate":None,"cases":results}
    (report_dir / "report.json").write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding="utf-8")
    return report
