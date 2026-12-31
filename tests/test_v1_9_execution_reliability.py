"""Regression coverage for CASE-016 runtime reliability; no provider calls."""
from __future__ import annotations

import json
import shutil
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from agent_core.benchmark import workspace_dependencies as deps
from agent_core.benchmark.workspace_dependencies import (
    NodeModulesWorkspaceProvisioner,
    WorkspaceDependencyError,
)


@pytest.fixture
def junction_setup(tmp_path):
    source = tmp_path / "source"
    source.mkdir()
    (source / "node_modules").mkdir()
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    return NodeModulesWorkspaceProvisioner(dependency_source_root=source), workspace / "node_modules"


def test_windows_junction_captures_localized_bytes_without_reader_decode(junction_setup, monkeypatch):
    provisioner, target = junction_setup
    # Simulate an actual Windows command's non-UTF-8 success message.
    def run(argv, **kwargs):
        assert argv[:4] == ["cmd", "/c", "mklink", "/J"]
        assert argv[4:] == [str(target), str(provisioner.source_node_modules)]
        assert kwargs["capture_output"] is True
        assert kwargs["text"] is False
        assert "encoding" not in kwargs
        target.mkdir()
        return subprocess.CompletedProcess(argv, 0, "创建的联接".encode("cp936"), b"")

    monkeypatch.setattr(deps.subprocess, "run", run)
    provisioner._create_windows_junction(target)
    assert target.is_dir()


def test_windows_junction_nonzero_exit_preserves_diagnostics(junction_setup, monkeypatch):
    provisioner, target = junction_setup
    # Select a known locale codec independent of the host's actual OEM page.
    monkeypatch.setattr(deps, "os", SimpleNamespace(name="posix"))
    monkeypatch.setattr(deps.locale, "getencoding", lambda: "cp936")
    message = "拒绝访问"
    monkeypatch.setattr(deps.subprocess, "run", lambda *a, **kw: subprocess.CompletedProcess(a[0], 1, b"", message.encode("cp936")))
    with pytest.raises(WorkspaceDependencyError, match=message) as exc:
        provisioner._create_windows_junction(target)
    assert "exit_code=1" in str(exc.value)
    assert not target.exists()


@pytest.mark.parametrize("exit_code,create_target", [(0, False), (1, True)])
def test_windows_junction_requires_both_success_and_target(junction_setup, monkeypatch, exit_code, create_target):
    provisioner, target = junction_setup
    def run(argv, **kwargs):
        if create_target:
            target.mkdir()
        return subprocess.CompletedProcess(argv, exit_code, b"\xff", b"")
    monkeypatch.setattr(deps.subprocess, "run", run)
    with pytest.raises(WorkspaceDependencyError, match=f"exit_code={exit_code}"):
        provisioner._create_windows_junction(target)


@pytest.mark.parametrize("raw,expected", [(b"", ""), (None, ""), ("创建成功".encode("utf-8"), "创建成功"), ("创建成功".encode("utf-16"), "创建成功")])
def test_decode_diagnostics_handles_empty_utf8_and_utf16(raw, expected):
    assert NodeModulesWorkspaceProvisioner._decode_command_output(raw) == expected


def test_decode_unknown_bytes_is_nonfatal(monkeypatch):
    monkeypatch.setattr(deps, "os", SimpleNamespace(name="posix"))
    monkeypatch.setattr(deps.locale, "getencoding", lambda: "ascii")
    assert NodeModulesWorkspaceProvisioner._decode_command_output(b"\xff") == "\ufffd"


def test_configure_case016_emits_bounded_time_budgets_and_keeps_scope(tmp_path):
    if shutil.which("git") is None:
        pytest.skip("git not installed")
    # Execute the actual delivered script in an isolated repository fixture.
    root = tmp_path / "agent"
    (root / "scripts").mkdir(parents=True)
    script = root / "scripts/configure_create_case.py"
    shutil.copy2(Path(__file__).resolve().parents[1] / "scripts/configure_create_case.py", script)
    case = root / "benchmark/runnable/CASE-016.json"
    case.parent.mkdir(parents=True)
    case.write_text(json.dumps({"case_id": "CASE-016", "base_commit_sha": "0" * 40, "requirement": "fixture"}), encoding="utf-8")
    web = tmp_path / "web"
    (web / "src/components").mkdir(parents=True)
    (web / "src/components/UserFilters.vue").write_text("<template></template>", encoding="utf-8")

    def git(*args):
        return subprocess.check_output(["git", "-C", str(web), *args], stderr=subprocess.STDOUT).decode("utf-8").strip()

    git("init", "-q")
    git("add", "src/components/UserFilters.vue")
    git("-c", "user.name=Test", "-c", "user.email=test@example.invalid", "-c", "commit.gpgsign=false", "commit", "-qm", "fixture")
    revision = git("rev-parse", "HEAD")
    policy, harness = tmp_path / "create.json", tmp_path / "harness.json"
    argv = [sys.executable, str(script), "--repo", str(web), "--policy", str(policy), "--harness-policy", str(harness)]
    subprocess.run(argv, check=True, capture_output=True)
    p = json.loads(policy.read_text(encoding="utf-8"))
    h = json.loads(harness.read_text(encoding="utf-8"))
    assert p["allowed_paths"] == ["src/components/OrderStatusFilter.vue"]
    assert h["revision"] == p["base_revision"] == revision
    assert h["approval_mode"] == "interactive"
    assert set(h["approved_paths"]) == {"src/components/OrderStatusFilter.vue", "src/views/OrdersView.vue", "tests/unit/OrdersView.test.ts", "tests/unit/OrderStatusFilter.test.ts", "tests/unit/OrdersView.status.test.ts"}
    assert set(h["protected_prefixes"]) == {"src/api", "src/mocks", "src/router", "src/stores", "src/types", "src/components/UserFilters.vue", "src/views/UsersView.vue", "package.json", "package-lock.json"}
    assert {k: h[k] for k in ("max_elapsed_seconds", "max_active_seconds", "max_approval_wait_seconds", "max_provider_seconds")} == {"max_elapsed_seconds": 7200, "max_active_seconds": 1800, "max_approval_wait_seconds": 1800, "max_provider_seconds": 180}
    assert json.loads(case.read_text(encoding="utf-8"))["base_commit_sha"] == revision
    assert not (web / "src/components/OrderStatusFilter.vue").exists()
    assert git("status", "--porcelain") == ""
    # Existing grants are immutable; rerunning must reject overwrite.
    old = (policy.read_bytes(), harness.read_bytes())
    assert subprocess.run(argv, capture_output=True).returncode != 0
    assert old == (policy.read_bytes(), harness.read_bytes())
