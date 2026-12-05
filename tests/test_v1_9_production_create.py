from __future__ import annotations

import json
import subprocess
from pathlib import Path
from types import SimpleNamespace

import pytest
from pydantic import ValidationError

from agent_core.benchmark.execution_decision import RuntimeExecutionDecisionPolicy
from agent_core.benchmark.execution_surface import ProductionExecutionSurfacePolicy, TestExecutionSurfacePolicy
from agent_core.change_surface.aggregate import ChangeSurfaceAggregator
from agent_core.change_surface.create_target_policy import CreateTargetPolicyError
from agent_core.change_surface.errors import ChangeSurfaceResolutionError
from agent_core.change_surface.model import ResolvedChangeSurface
from agent_core.change_surface.production_create_policy import ENV_NAME, ProductionCreatePolicy, canonical_source_path, git_common_dir
from agent_core.change_surface.resolver import ChangeSurfaceResolver

TARGET = 'src/components/OrderStatusFilter.vue'
OWNER = 'src/views/OrdersView.vue'
TEST = 'tests/unit/OrderStatusFilter.test.ts'


def git(root, *args):
    return subprocess.check_output(['git', '-C', str(root), *args], stderr=subprocess.PIPE, text=True, encoding='utf-8').strip()


@pytest.fixture
def repo(tmp_path, monkeypatch):
    root = tmp_path/'repo'
    root.mkdir()
    git(root,'init')
    git(root,'config','user.email','test@example.invalid')
    git(root,'config','user.name','FE-Agent test')
    for rel in (OWNER,'src/components/UserFilters.vue','tests/unit/Existing.test.ts'):
        path=root/rel
        path.parent.mkdir(parents=True,exist_ok=True)
        path.write_text('// fixture\n',encoding='utf-8')
    git(root,'add','.')
    git(root,'commit','-m','fixture')
    policy=tmp_path/'create-policy.json'
    policy.write_text(json.dumps({'schema_version':1,'repository_git_dir':str(git_common_dir(root)),
                                  'base_revision':git(root,'rev-parse','HEAD'),'allowed_paths':[TARGET]}),encoding='utf-8')
    monkeypatch.setenv(ENV_NAME,str(policy.resolve()))
    return root,policy


def prod_surface():
    return ResolvedChangeSurface(task_id='TASK-001',implementation_targets=[OWNER,TARGET],create_files=[TARGET],
                                 references=['src/components/UserFilters.vue'],rationale=['explicit new component requirement; reference existing UserFilters'],execution_disposition='change_required')


def validate(root,surface,task_type='code_change',paths=None):
    return ChangeSurfaceResolver._validate_surface(surface=surface,expected_task_id='TASK-001',
        available_paths={OWNER,'src/components/UserFilters.vue'},task_type=task_type,candidate_targets={OWNER},
        category_by_path={},repository_root=str(root),creatable_test_roots=['tests/unit'],
        creatable_production_paths=[TARGET] if paths is None else paths)


def test_disabled_by_default(repo,monkeypatch):
    root,_=repo
    monkeypatch.delenv(ENV_NAME)
    assert ProductionCreatePolicy.discover(root)==[]
    with pytest.raises(ChangeSurfaceResolutionError): validate(root,prod_surface(),paths=[])


def test_exact_allowlist_and_model_role(repo):
    root,_=repo
    assert ProductionCreatePolicy.discover(root)==[TARGET]
    validate(root,prod_surface())
    other='src/components/NotAuthorized.vue'
    with pytest.raises(CreateTargetPolicyError): ProductionCreatePolicy.validate(repository_root=root,relative_path=other)
    with pytest.raises(ValidationError): ResolvedChangeSurface(task_id='TASK-001',references=[TARGET],create_files=[TARGET])


def test_existing_file_cannot_bypass_investigation(repo):
    root,_=repo
    other='src/components/UserFilters.vue'
    s=ResolvedChangeSurface(task_id='TASK-001',implementation_targets=[other],rationale=['change'])
    with pytest.raises(ChangeSurfaceResolutionError): validate(root,s)
    invalid=ResolvedChangeSurface(task_id='TASK-001',implementation_targets=[other],create_files=[other],rationale=['fake create'])
    with pytest.raises(ChangeSurfaceResolutionError): validate(root,invalid,paths=[other])


def test_production_target_retained_in_boundary_and_projection(repo):
    root,_=repo
    s=ChangeSurfaceResolver._enforce_investigation_boundary(surface=prod_surface(),task_type='code_change',candidate_targets={OWNER},investigation_roles={})
    validate(root,s)
    aggregated=ChangeSurfaceAggregator.combine(task_id='CASE-016',surfaces=[s])
    assert aggregated.create_files==[TARGET]
    assert ProductionExecutionSurfacePolicy().apply(aggregated).create_files==[TARGET]
    read_only=TestExecutionSurfacePolicy().apply(aggregated)
    assert not read_only.create_files and TARGET not in read_only.references
    with pytest.raises(ChangeSurfaceResolutionError): validate(root,s,task_type='test')


def test_legacy_test_create_and_aggregate_no_leak(repo):
    root,_=repo
    s=ResolvedChangeSurface(task_id='TASK-001',tests=[TEST],create_files=[TEST],execution_disposition='change_required')
    validate(root,s,task_type='test')
    assert TestExecutionSurfacePolicy().apply(s).create_files==[TEST]
    assert ProductionExecutionSurfacePolicy().apply(s).create_files==[]
    ChangeSurfaceAggregator.combine(task_id='CASE-016',surfaces=[prod_surface()])
    later=ChangeSurfaceAggregator.combine(task_id='CASE-OTHER',surfaces=[ResolvedChangeSurface(task_id='TASK-002',implementation_targets=[TARGET])])
    assert later.create_files==[]


def test_target_exists_after_prior_task(repo):
    root,_=repo
    (root/TARGET).write_text('<template/>',encoding='utf-8')
    assert ProductionCreatePolicy.discover(root)==[]
    with pytest.raises(CreateTargetPolicyError): ProductionCreatePolicy.validate(repository_root=root,relative_path=TARGET)
    git(root,'add',TARGET); git(root,'commit','-m','created component')
    assert ProductionCreatePolicy.discover(root)==[]
    # Now the file is an existing file, not a prospective target; normal investigation applies.
    assert git(root,'show',f'HEAD:{TARGET}')=='<template/>'


def test_policy_binding_to_worktree(repo,tmp_path):
    root,_=repo
    worktree=tmp_path/'analysis'
    git(root,'worktree','add','--detach',str(worktree),'HEAD')
    try:
        assert ProductionCreatePolicy.discover(worktree)==[TARGET]
    finally:
        git(root,'worktree','remove','--force',str(worktree))
    other=tmp_path/'unrelated'
    other.mkdir(); git(other,'init')
    with pytest.raises(CreateTargetPolicyError): ProductionCreatePolicy.discover(other)


def test_case_alias_rejected(repo):
    root,_=repo
    (root/'src/components/orderstatusfilter.vue').write_text('collision',encoding='utf-8')
    with pytest.raises(CreateTargetPolicyError): ProductionCreatePolicy.discover(root)


@pytest.mark.parametrize('path',['../escape.ts','src/../escape.ts','src/components//X.vue','src/components/CON.ts','src/components/X.vue:stream','src/components/X.test.ts','src/components/X.d.ts','src/components/.hidden.ts','src/components/X.json','src/components\\X.vue','src/X.vue'])
def test_unsafe_path_rejected(path):
    with pytest.raises(CreateTargetPolicyError): canonical_source_path(path)


def test_missing_parent_and_link_rejected(repo,tmp_path):
    root,policy=repo
    config=json.loads(policy.read_text(encoding='utf-8'))
    config['allowed_paths']=['src/not-existing/X.vue']
    policy.write_text(json.dumps(config),encoding='utf-8')
    with pytest.raises(CreateTargetPolicyError): ProductionCreatePolicy.discover(root)
    external=tmp_path/'external'; external.mkdir()
    try:
        (root/'src/linked').symlink_to(external,target_is_directory=True)
    except OSError:
        pytest.skip('symlink creation unavailable')
    config['allowed_paths']=['src/linked/X.vue']; policy.write_text(json.dumps(config),encoding='utf-8')
    with pytest.raises(CreateTargetPolicyError): ProductionCreatePolicy.discover(root)


def test_proposal_cannot_skip_admitted_production_create():
    policy=RuntimeExecutionDecisionPolicy()
    analysis=SimpleNamespace(proposed_changes=[SimpleNamespace(relative_path=OWNER,action='modify')])
    assert policy.decide(analysis,surface=prod_surface()).action=='block_insufficient_evidence'
    analysis.proposed_changes.append(SimpleNamespace(relative_path=TARGET,action='create'))
    assert policy.decide(analysis,surface=prod_surface()).action=='continue'


def test_mixed_create_modify_approved_batch(repo):
    from agent_core.change_surface.scope_guard import PatchScopeGuard
    from agent_core.coding.approval_store import ApprovalStore
    from agent_core.coding.batch_apply import BatchPatchApplyService
    from agent_core.coding.execution_journal import ExecutionJournalStore
    from agent_core.coding.patch_generation_model import FilePatchProposal, ValidatedFilePatch
    from agent_core.coding.reviewer import PatchReviewer, sha256_text
    import difflib

    root,_=repo
    before=(root/OWNER).read_bytes().decode('utf-8')
    component='<template><select /></template>\n'
    after="import OrderStatusFilter from '../components/OrderStatusFilter.vue'\n"+before
    def diff(path,old,new):
        return ''.join(difflib.unified_diff(old.splitlines(keepends=True),new.splitlines(keepends=True),fromfile=f'a/{path}' if old else '/dev/null',tofile=f'b/{path}'))
    proposal=FilePatchProposal(task_id='TASK-001',artifact_id='a'*64,context_hash='b'*64,patches=[
        ValidatedFilePatch(action='create',relative_path=TARGET,expected_sha256=None,before_content=None,after_content=component,after_sha256=sha256_text(component),explanation='new component',unified_diff=diff(TARGET,'',component)),
        ValidatedFilePatch(action='modify',relative_path=OWNER,expected_sha256=sha256_text(before),before_content=before,after_content=after,after_sha256=sha256_text(after),explanation='integrate component',unified_diff=diff(OWNER,before,after)),
    ])
    validate(root,prod_surface())
    PatchScopeGuard().require_proposal(proposal=proposal,surface=prod_surface())
    approvals=ApprovalStore(root)
    review=PatchReviewer().prepare(proposal)
    approvals.record_decision(review=review,decision='approved')
    journal=BatchPatchApplyService(repository_root=root,approval_store=approvals,journal_store=ExecutionJournalStore(root)).apply(proposal=proposal)
    assert journal.status=='applied'
    assert (root/TARGET).read_bytes().decode('utf-8')==component
    assert (root/OWNER).read_bytes().decode('utf-8')==after
    assert ProductionCreatePolicy.discover(root)==[]
