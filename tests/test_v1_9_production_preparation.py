"""Regression for CASE-016: create must cross ExecutionPreparer before generation."""
from __future__ import annotations

import asyncio
import json
import subprocess
from pathlib import Path

import pytest

from agent_core.change_surface.production_create_policy import ENV_NAME, git_common_dir
from agent_core.change_surface.scope_guard import PatchScopeGuard
from agent_core.change_surface.model import ResolvedChangeSurface
from agent_core.coding.approval_store import ApprovalStore
from agent_core.coding.batch_apply import BatchPatchApplyService
from agent_core.coding.execution_journal import ExecutionJournalStore
from agent_core.coding.handoff import AnalysisArtifactStore, calculate_messages_hash
from agent_core.coding.model import ProposedCodeChange, ReadOnlyCodingResult
from agent_core.coding.orchestration_model import TaskAnalysisRecord
from agent_core.coding.patch_generator import PatchGenerator
from agent_core.coding.patch_planner import PatchPlanner
from agent_core.coding.preparation import ExecutionPreparer, PreparationError
from agent_core.coding.reviewer import PatchReviewer
from agent_core.coding.snapshot import FileSnapshotBuilder
from agent_core.context.renderer import ContextRenderer
from tests.test_context_renderer import create_test_bundle

OWNER = "src/api/user.ts"
TARGET = "src/components/Created.vue"
OTHER = "src/components/Unapproved.vue"
TEST_TARGET = "tests/unit/Created.test.ts"


def git(root: Path, *args: str) -> str:
    return subprocess.check_output(
        ["git", "-C", str(root), *args], encoding="utf-8", stderr=subprocess.PIPE,
    ).strip()


@pytest.fixture
def environment(tmp_path, monkeypatch):
    root = tmp_path / "repo"
    root.mkdir()
    git(root, "init")
    git(root, "config", "user.name", "FE-Agent Test")
    git(root, "config", "user.email", "test@example.invalid")
    git(root, "config", "core.autocrlf", "false")
    bundle = create_test_bundle(root, code_content="export function getUserList() {}\n")
    for path, content in (
        (OWNER, bundle.code_context[0].content),
        ("src/components/Existing.vue", "<template><div /></template>\n"),
        ("tests/unit/Existing.test.ts", "// baseline\n"),
    ):
        file = root / path
        file.parent.mkdir(parents=True, exist_ok=True)
        file.write_bytes(content.encode("utf-8"))
    git(root, "add", ".")
    git(root, "commit", "-m", "preparation regression baseline")
    policy = tmp_path / "production-create.json"
    policy.write_text(json.dumps({
        "schema_version": 1,
        "repository_git_dir": str(git_common_dir(root)),
        "base_revision": git(root, "rev-parse", "HEAD"),
        "allowed_paths": [TARGET],
    }), encoding="utf-8")
    monkeypatch.setenv(ENV_NAME, str(policy.resolve()))
    return root, bundle, policy, AnalysisArtifactStore(tmp_path)


class Provider:
    def prepare_messages(self, bundle):
        return ContextRenderer().render(bundle)


def make_inputs(environment, *, target=TARGET, task_type="code_change", role=None,
                include_create=True, include_modify=False, extra_role=None):
    root, base, _, store = environment
    role = role or ("tests" if task_type == "test" else "implementation_targets")
    surface = dict(base.change_surface)
    for name in ("implementation_targets", "dependencies", "references", "tests"):
        surface[name] = []
    surface[role].append(target)
    if extra_role:
        surface[extra_role].append(target)
    if include_modify:
        surface["implementation_targets"].append(OWNER)
    surface["create_files"] = [target] if include_create else []
    surface["rationale"] = ["fixture needs a new file"]
    bundle = base.model_copy(update={
        "task": base.task.model_copy(update={"task_type": task_type}),
        "change_surface": surface,
    })
    changes = [ProposedCodeChange(relative_path=target, action="create",
                                 objective="create", proposed_approach="new file")]
    if include_modify:
        changes.append(ProposedCodeChange(relative_path=OWNER, action="modify",
                                          objective="integrate", proposed_approach="update owner"))
    result = ReadOnlyCodingResult(task_id=bundle.task.task_id, summary="create regression",
                                  proposed_changes=changes, verification_plan=["unit"])
    provider = Provider()
    messages = provider.prepare_messages(bundle)
    artifact, _ = store.publish(
        bundle=bundle,
        record=TaskAnalysisRecord(task_id=bundle.task.task_id, status="succeeded", attempts=1, result=result),
        context_hash=calculate_messages_hash(messages),
    )
    preparer = ExecutionPreparer(repository_root=root, artifact_store=store, message_provider=provider)
    return root, bundle, artifact, preparer, messages


def prepare(inputs):
    _, bundle, artifact, preparer, messages = inputs
    return preparer.prepare(task_id=bundle.task.task_id, artifact_id=artifact.artifact_id,
                            bundle=bundle, messages=messages)


def test_production_create_is_prepared_without_writing(environment):
    inputs = make_inputs(environment, include_modify=True)
    root, _, _, _, _ = inputs
    before = (root / OWNER).read_bytes()
    result = prepare(inputs)
    assert result.status == "ready_for_review"
    assert result.proposed_paths == sorted([TARGET, OWNER])
    assert result.checked_context_paths == [OWNER]
    assert "prospective_create_boundary" in result.checks_passed
    assert not (root / TARGET).exists()
    assert (root / OWNER).read_bytes() == before


def test_rejects_revoked_policy_after_analysis(environment, monkeypatch):
    inputs = make_inputs(environment)
    monkeypatch.delenv(ENV_NAME)
    with pytest.raises(PreparationError, match="create target authorization failed"):
        prepare(inputs)
    assert not (inputs[0] / TARGET).exists()


def test_rejects_unapproved_path_even_in_surface(environment):
    with pytest.raises(PreparationError, match="create target authorization failed"):
        prepare(make_inputs(environment, target=OTHER))
    assert not (environment[0] / OTHER).exists()


def test_rejects_missing_create_membership(environment):
    with pytest.raises(PreparationError, match="Change Surface"):
        prepare(make_inputs(environment, include_create=False))


@pytest.mark.parametrize("task_type,role,target,extra_role", [
    ("test", "implementation_targets", TARGET, None),
    ("code_change", "tests", TEST_TARGET, None),
    ("code_change", "implementation_targets", TARGET, "references"),
    ("code_change", "implementation_targets", TARGET, "dependencies"),
])
def test_rejects_wrong_or_overlapping_role(environment, task_type, role, target, extra_role):
    inputs = make_inputs(environment, task_type=task_type, role=role, target=target, extra_role=extra_role)
    with pytest.raises(PreparationError, match="role does not match task type"):
        prepare(inputs)
    assert not (inputs[0] / target).exists()


def test_rejects_created_file_after_analysis(environment):
    inputs = make_inputs(environment)
    existing = inputs[0] / TARGET
    existing.write_bytes(b"external content")
    with pytest.raises(PreparationError, match="create target authorization failed"):
        prepare(inputs)
    assert existing.read_bytes() == b"external content"


def test_rejects_create_target_present_in_code_context(environment):
    inputs = make_inputs(environment, target=OWNER)
    with pytest.raises(PreparationError, match="已存在于 Code Context"):
        prepare(inputs)


def test_rejects_stale_existing_context(environment):
    inputs = make_inputs(environment, include_modify=True)
    (inputs[0] / OWNER).write_bytes(b"external change")
    with pytest.raises(PreparationError, match="发生变化"):
        prepare(inputs)


def test_rejects_policy_bound_to_different_repository(environment):
    root, _, policy, _ = environment
    inputs = make_inputs(environment)
    other_root = root.parent / "other"
    other_root.mkdir()
    git(other_root, "init")
    data = json.loads(policy.read_text(encoding="utf-8"))
    data["repository_git_dir"] = str(git_common_dir(other_root))
    policy.write_text(json.dumps(data), encoding="utf-8")
    with pytest.raises(PreparationError, match="repository identity mismatch"):
        prepare(inputs)


def test_legacy_test_create_without_production_policy(environment, monkeypatch):
    monkeypatch.delenv(ENV_NAME)
    inputs = make_inputs(environment, task_type="test", target=TEST_TARGET)
    result = prepare(inputs)
    assert result.proposed_paths == [TEST_TARGET]
    assert not (inputs[0] / TEST_TARGET).exists()


class FakePatchModel:
    def __init__(self, after_owner):
        self.after_owner = after_owner
        self.calls = 0

    async def complete(self, *, system_message, user_message):
        self.calls += 1
        return json.dumps({"task_id": "TASK-003", "changes": [
            {"relative_path": TARGET, "after_content": "<template><div /></template>\n", "explanation": "new component"},
            {"relative_path": OWNER, "after_content": self.after_owner, "explanation": "update existing owner"},
        ]})


def test_create_modify_plan_preparation_generation_and_approved_apply(environment):
    """Actual chain, fake model only. Must not skip ExecutionPreparer."""
    inputs = make_inputs(environment, include_modify=True)
    root, bundle, artifact, _, _ = inputs
    before = (root / OWNER).read_bytes()
    after = before.decode("utf-8") + "\n// verified change\n"
    snapshot = FileSnapshotBuilder(root).build(bundle)
    plan = PatchPlanner().plan(artifact=artifact, snapshot=snapshot)
    surface = ResolvedChangeSurface.model_validate(bundle.change_surface)
    guard = PatchScopeGuard()
    guard.require_plan(plan=plan, surface=surface)
    preparation = prepare(inputs)
    model = FakePatchModel(after)
    proposal = asyncio.run(PatchGenerator(repository_root=root, model=model).generate(
        artifact=artifact, plan=plan, preparation=preparation))
    guard.require_proposal(proposal=proposal, surface=surface)
    patches = {p.relative_path: p for p in proposal.patches}
    assert set(patches) == {TARGET, OWNER}
    assert patches[TARGET].action == "create"
    assert patches[TARGET].before_content is None
    assert patches[TARGET].expected_sha256 is None
    assert patches[OWNER].action == "modify"
    assert model.calls == 1
    assert not (root / TARGET).exists()
    assert (root / OWNER).read_bytes() == before
    review = PatchReviewer().prepare(proposal)
    approval = ApprovalStore(root)
    approval.record_decision(review=review, decision="approved", reason="isolated test")
    journal = BatchPatchApplyService(repository_root=root, approval_store=approval,
                                    journal_store=ExecutionJournalStore(root)).apply(proposal=proposal)
    assert journal.status == "applied"
    assert (root / TARGET).read_bytes() == patches[TARGET].after_content.encode("utf-8")
    assert (root / OWNER).read_bytes() == after.encode("utf-8")
