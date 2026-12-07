"""Regression tests for authorization at the actual filesystem write boundary."""
from __future__ import annotations

import hashlib
import json
import subprocess
from pathlib import Path

import pytest

from agent_core.change_surface.production_create_policy import ENV_NAME, git_common_dir
from agent_core.coding.approval_store import ApprovalStore
from agent_core.coding.batch_apply import BatchPatchApplyError, BatchPatchApplyService
from agent_core.coding.execution_journal import ExecutionJournalStore
from agent_core.coding.patch_generation_model import ValidatedFilePatch

TARGET = "src/components/Created.vue"
TEST_TARGET = "tests/unit/Created.test.ts"


def git(root: Path, *args: str) -> str:
    return subprocess.check_output(
        ["git", "-C", str(root), *args], stderr=subprocess.PIPE,
        encoding="utf-8",
    ).strip()


@pytest.fixture
def create_workspace(tmp_path, monkeypatch):
    root = tmp_path / "repo"
    root.mkdir()
    git(root, "init")
    git(root, "config", "user.email", "test@example.invalid")
    git(root, "config", "user.name", "FE-Agent test")
    for rel in ("src/components/Existing.vue", "tests/unit/Existing.test.ts"):
        path = root / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("// fixture\n", encoding="utf-8")
    git(root, "add", ".")
    git(root, "commit", "-m", "fixture")
    policy = tmp_path / "create-policy.json"
    policy.write_text(json.dumps({
        "schema_version": 1,
        "repository_git_dir": str(git_common_dir(root)),
        "base_revision": git(root, "rev-parse", "HEAD"),
        "allowed_paths": [TARGET],
    }), encoding="utf-8")
    monkeypatch.setenv(ENV_NAME, str(policy.resolve()))
    service = BatchPatchApplyService(
        repository_root=root,
        approval_store=ApprovalStore(root),
        journal_store=ExecutionJournalStore(root),
    )
    return root, service


def make_patch(path: str = TARGET) -> ValidatedFilePatch:
    content = "// created\n"
    return ValidatedFilePatch(
        action="create", relative_path=path,
        expected_sha256=None, before_content=None, after_content=content,
        after_sha256=hashlib.sha256(content.encode("utf-8")).hexdigest(),
        explanation="guard regression", unified_diff="test-only stage/commit fixture",
    )


def test_stage_rejects_production_create_without_policy(create_workspace, monkeypatch):
    root, service = create_workspace
    monkeypatch.delenv(ENV_NAME)
    with pytest.raises(BatchPatchApplyError, match="production create authorization failed"):
        service._stage_file(make_patch())
    assert not (root / TARGET).exists()
    assert not list((root / TARGET).parent.glob("*.fe-agent.stage"))


def test_commit_rechecks_production_policy_after_staging(create_workspace, monkeypatch):
    root, service = create_workspace
    staged = service._stage_file(make_patch())
    try:
        monkeypatch.delenv(ENV_NAME)
        with pytest.raises(BatchPatchApplyError, match="production create authorization failed"):
            service._commit_staged_file(staged)
        assert not (root / TARGET).exists()
    finally:
        service._cleanup_staged([staged])
    assert not staged.temporary_path.exists()


def test_authorized_create_writes_expected_content(create_workspace):
    root, service = create_workspace
    staged = service._stage_file(make_patch())
    try:
        service._commit_staged_file(staged)
        assert (root / TARGET).read_bytes() == b"// created\n"
    finally:
        service._cleanup_staged([staged])


def test_legacy_test_create_does_not_require_production_policy(create_workspace, monkeypatch):
    root, service = create_workspace
    monkeypatch.delenv(ENV_NAME)
    staged = service._stage_file(make_patch(TEST_TARGET))
    try:
        service._commit_staged_file(staged)
        assert (root / TEST_TARGET).read_bytes() == b"// created\n"
    finally:
        service._cleanup_staged([staged])
