"""P2a: deterministic metadata comparison and audit-only Shadow integration.

Synthetic reports pass the real CompletionGate and publication readiness gate.
The LLM/retrieval candidate call is replaced only in the integration fixtures.
"""
import asyncio
import json
import subprocess
from dataclasses import replace
from types import SimpleNamespace as NS

import pytest
from pydantic import BaseModel, Field

from agent_core.agentic_retrieval.artifact_pair import (
    PairError, PairIdentity, compare_pair, project_baseline, project_ready_candidate,
    unavailable_pair,
)
from agent_core.agentic_retrieval.catalog import CommittedCatalog, ReadPolicy
from agent_core.agentic_retrieval.contracts import InvestigationScope
from agent_core.agentic_retrieval.evidence import CompletionGate, EvidenceWindow
from agent_core.agentic_retrieval.readiness import assert_artifact_ready
from agent_core.change_surface.model import InvestigationArtifact, ObservedRepositoryFile
from agent_core.runtime.model import RuntimeResult

VIEW = 'src/UsersView.vue'
STORE = 'src/stores/users.ts'
PAGINATION = 'src/components/PaginationBar.vue'
TABLE = 'src/components/UserTable.vue'
FORM = 'src/components/UserProfileForm.vue'
MOCK = 'src/mocks/service.ts'
TEST = 'tests/unit/usersStore.test.ts'
OLD = 'src/old.ts'
DOMAIN = 'src/types/domain.ts'


class Task(BaseModel):
    task_id: str = 'TASK-001'
    task_type: str = 'investigation'
    title: str = 'Users paging'
    objective: str = 'Investigate page size'
    investigation_questions: list[str] = Field(default_factory=lambda: ['Paging contract?'])
    responsibilities: list[str] = Field(default_factory=list)


class Requirement(BaseModel):
    non_goals: list[str] = Field(default_factory=list)
    constraints: list[str] = Field(default_factory=list)


class ContextItem(BaseModel):
    relative_path: str
    content: str


class Bundle(BaseModel):
    task: Task = Field(default_factory=Task)
    requirement: Requirement = Field(default_factory=Requirement)
    code_context: list[ContextItem]
    upstream_artifacts: list[dict] = Field(default_factory=list)


def legacy_artifact(roles):
    return InvestigationArtifact(task_id='TASK-001', summary='private summary',
        observed_files=[ObservedRepositoryFile(relative_path=p, observed_role=r,
            evidence=['private source claim'], confidence=.9) for p, r in roles.items()],
        findings=['private finding'])


@pytest.fixture
def example(tmp_path):
    repo = tmp_path / 'repo'; repo.mkdir()
    def git(*args):
        return subprocess.run(['git', '-C', str(repo), *args], check=True, capture_output=True)
    git('init', '-q'); git('config', 'user.email', 'fixture@example.invalid'); git('config', 'user.name', 'Fixture')
    git('config', 'core.autocrlf', 'false')
    files = {p: 'private source text\n' for p in (VIEW, STORE, PAGINATION, TABLE, FORM, MOCK, TEST, OLD, DOMAIN)}
    for path, content in files.items():
        target = repo / path; target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(content, encoding='utf-8', newline='\n')
    git('add', '.'); git('commit', '-qm', 'fixture')
    rev = git('rev-parse', 'HEAD').stdout.decode().strip()
    catalog = CommittedCatalog(rev, files)
    delivered = (VIEW, STORE, MOCK, TEST, TABLE, OLD)
    bundle = Bundle(code_context=[ContextItem(relative_path=p, content=files[p]) for p in delivered])
    scope = InvestigationScope.from_task(bundle.task, bundle.requirement)
    baseline = legacy_artifact({VIEW:'candidate_target', STORE:'dependency', MOCK:'dependency', TEST:'test', OLD:'candidate_target'})
    candidate_roles = {VIEW:'candidate_target', STORE:'candidate_target', PAGINATION:'candidate_target', DOMAIN:'dependency'}
    evidence = (*candidate_roles, MOCK)
    seeds = tuple(EvidenceWindow.from_catalog(catalog, f'S{i:03d}', p, 1, 1) for i,p in enumerate(evidence,1))
    refs = {w.path:{'evidence_id':w.evidence_id,'line':1} for w in seeds}
    draft = {'task_id':scope.task_id, 'summary':'private candidate summary', 'answers':[
        {'criterion_id':'C01','status':'resolved','claim':'private claim','citations':[refs[p] for p in candidate_roles]}],
        'observed_files':[{'relative_path':p,'observed_role':r,'rationale':'private rationale','confidence':.9,
                           'criterion_ids':['C01'],'citations':[refs[p]]} for p,r in candidate_roles.items()]}
    gate = CompletionGate(scope,catalog,seeds,require_roles=True)
    report = gate.validate(json.dumps(draft),[])
    result = NS(scope=scope,revision=rev,report=report,validation_code=None,
                runtime=RuntimeResult(run_id='candidate-1',status='completed',reason='model_finished',final_output=report.model_dump_json(),reported_tokens=1234),
                initial_paths=evidence,admitted_paths=(*evidence,FORM),evidence_paths=evidence,seed_evidence=seeds,
                retrieval_events=[],diagnostics=[])
    assert assert_artifact_ready(result,scope=scope,catalog=catalog) == report
    candidate = legacy_artifact(candidate_roles)
    identity = PairIdentity.capture(bundle, revision=rev)
    return NS(repo=repo,rev=rev,bundle=bundle,scope=scope,baseline=baseline,candidate=candidate,result=result,identity=identity,catalog=catalog)


def projections(x):
    before = project_baseline(x.baseline,x.bundle,identity=x.identity,revision=x.rev)
    after = project_ready_candidate(x.candidate,x.result,identity=x.identity)
    return before,after


def test_real_gate_then_pair_diff(example):
    x=example
    before,after=projections(x)
    data=compare_pair(before,after)
    assert data['comparable'] is True
    assert data['target_diff']=={'baseline':sorted([VIEW,OLD]),'candidate':sorted([VIEW,STORE,PAGINATION]),
                                 'added':sorted([STORE,PAGINATION]),'removed':[OLD],'shared':[VIEW]}
    assert data['role_diff']['role_changes']==[{'path':STORE,'baseline':'dependency','candidate':'candidate_target'}]
    assert data['test_role_diff']['removed']==[TEST]
    assert data['semantic_correctness_verified'] is False and data['write_authorization_granted'] is False
    assert data['baseline']['validation_boundary']=='legacy_builder'
    assert data['candidate']['validation_boundary']=='artifact_readiness_gate'
    assert data['candidate']['accepted_report_sha256']
    assert data['candidate']['initial_paths']==sorted(x.result.initial_paths)


@pytest.mark.parametrize('path,baseline_state,candidate_state',[
    (VIEW,'assessed','assessed'),(TABLE,'delivered_unassessed','not_admitted'),
    (PAGINATION,'not_delivered','assessed'),(FORM,'not_delivered','admitted_not_read'),
    (MOCK,'assessed','read_unassessed'),(TEST,'assessed','not_admitted')])
def test_evidence_states(example,path,baseline_state,candidate_state):
    data=compare_pair(*projections(example))
    item=next(row for row in data['evidence_state_diff'] if row['path']==path)
    assert (item['baseline_state'],item['candidate_state'])==(baseline_state,candidate_state)


def test_metadata_is_deterministic_and_contains_no_source(example):
    before,after=projections(example)
    raw=json.dumps(compare_pair(before,after),sort_keys=True)
    assert 'private' not in raw
    assert raw==json.dumps(compare_pair(*projections(example)),sort_keys=True)
    assert example.baseline.summary=='private summary' and example.result.report.summary=='private candidate summary'


def test_blocked_is_not_empty(example):
    before,_=projections(example)
    data=unavailable_pair('pair_candidate_not_ready',baseline=before)
    assert not data['comparable'] and data['candidate'] is None
    assert all(data[k] is None for k in ('target_diff','role_diff','test_role_diff','evidence_state_diff'))
    assert data['baseline']['candidate_targets']==sorted([VIEW,OLD])


@pytest.mark.parametrize('field,value',[('task_id','OTHER'),('revision','b'*40),('bundle_sha256','c'*64),('scope_sha256','d'*64)])
def test_identity_mismatch(example,field,value):
    before,after=projections(example)
    with pytest.raises(PairError,match='pair_input_identity_mismatch'):
        compare_pair(before,replace(after,identity=replace(after.identity,**{field:value})))


@pytest.mark.parametrize('mutation',['question','source','constraint','upstream'])
def test_input_change_rejected(example,mutation):
    x=example; bundle=x.bundle.model_copy(deep=True)
    if mutation=='question': bundle.task.investigation_questions.append('other')
    if mutation=='source': bundle.code_context[0].content+='changed'
    if mutation=='constraint': bundle.requirement.constraints.append('other')
    if mutation=='upstream': bundle.upstream_artifacts.append({'task_id':'T0'})
    with pytest.raises(PairError,match='pair_input_identity_mismatch'):
        project_baseline(x.baseline,bundle,identity=x.identity,revision=x.rev)


@pytest.mark.parametrize('mutation,code',[
    ('task','pair_task_mismatch'),('outside','pair_evidence_mismatch'),('duplicate','pair_duplicate_path'),
    ('unsafe','pair_invalid_path'),('readonly','pair_read_only_mismatch')])
def test_invalid_baseline_projection(example,mutation,code):
    x=example; artifact=x.baseline.model_copy(deep=True)
    if mutation=='task': artifact.task_id='OTHER'
    if mutation=='outside': artifact.observed_files[0].relative_path=FORM
    if mutation=='duplicate': artifact.observed_files.append(artifact.observed_files[0])
    if mutation=='unsafe': artifact.observed_files[0].relative_path='../outside'
    if mutation=='readonly': artifact.read_only_paths=[VIEW]
    with pytest.raises(PairError,match=code):
        project_baseline(artifact,x.bundle,identity=x.identity,revision=x.rev)


@pytest.mark.parametrize('mutation,code',[
    ('blocked','pair_candidate_not_ready'),('missing_report','pair_candidate_not_ready'),
    ('missing_output','pair_candidate_not_ready'),('validation_error','pair_candidate_not_ready'),
    ('revision','pair_candidate_identity_mismatch'),('scope','pair_scope_mismatch'),
    ('role','pair_candidate_projection_mismatch'),('confidence','pair_candidate_projection_mismatch'),
    ('evidence','pair_evidence_mismatch'),('admission','pair_evidence_mismatch'),
    ('initial','pair_evidence_mismatch'),('run_id','pair_invalid_run_id')])
def test_invalid_candidate_projection(example,mutation,code):
    x=example; r=x.result; candidate=x.candidate.model_copy(deep=True)
    if mutation=='blocked': r.runtime.status='blocked'
    if mutation=='missing_report': r.report=None
    if mutation=='missing_output': r.runtime.final_output=None
    if mutation=='validation_error': r.validation_code='invalid_role_evidence'
    if mutation=='revision': r.revision='b'*40
    if mutation=='scope': r.scope=r.scope.model_copy(update={'objective':'changed'})
    if mutation=='role': candidate.observed_files[0].observed_role='dependency'
    if mutation=='confidence': candidate.observed_files[0].confidence=.1
    if mutation=='evidence': r.evidence_paths=tuple(p for p in r.evidence_paths if p!=VIEW)
    if mutation=='admission': r.admitted_paths=tuple(p for p in r.admitted_paths if p!=VIEW)
    if mutation=='initial': r.initial_paths=(*r.initial_paths,OLD)
    if mutation=='run_id': r.runtime.run_id=''
    with pytest.raises(PairError,match=code):
        project_ready_candidate(candidate,r,identity=x.identity)


def test_baseline_unresolved_not_hidden(example):
    example.baseline.unresolved_questions=['private unresolved question']
    data=compare_pair(*projections(example))
    assert data['baseline']['unresolved_count']==1 and 'private unresolved' not in json.dumps(data)


def test_source_direction_must_match(example):
    before,after=projections(example)
    with pytest.raises(PairError,match='pair_source_mismatch'):
        compare_pair(after,before)


def shadow_builder(x, *, enabled=True, behavior='normal'):
    from agent_core.agentic_retrieval.integration import AgenticInvestigationBuilder, to_artifact
    builder=AgenticInvestigationBuilder.__new__(AgenticInvestigationBuilder)
    builder.mode='shadow'; builder.ablation=None; builder.root=x.repo; builder.revision=x.rev
    builder.artifact_pair=enabled; logs=[]; calls=[]; builder._audit=logs.append
    async def baseline_build(*,bundle):
        calls.append('baseline')
        if behavior=='baseline_mutation': bundle.task.objective+=' changed'
        return x.baseline
    async def candidate_build(bundle,**kwargs):
        calls.append('candidate')
        if behavior=='exception': raise RuntimeError('private failure')
        if behavior=='blocked':
            x.result.runtime.status='blocked'; x.result.report=None; x.result.runtime.final_output=None
            return x.result,None
        if behavior=='candidate_mutation': bundle.task.objective+=' changed'
        if behavior=='artifact_mutation': x.baseline.summary+=' changed'
        # Match the real _candidate publication boundary.
        return x.result,to_artifact(assert_artifact_ready(x.result,scope=x.scope,catalog=x.catalog))
    builder.baseline=NS(build=baseline_build); builder._candidate=candidate_build
    return builder,logs,calls


@pytest.mark.parametrize('behavior,reason',[
    ('normal',None),('blocked','pair_candidate_not_ready'),('exception','pair_candidate_not_ready'),
    ('baseline_mutation','pair_input_identity_mismatch'),('candidate_mutation','pair_input_identity_mismatch'),
    ('artifact_mutation','pair_baseline_artifact_changed')])
def test_shadow_returns_original_and_audits_pair(example,behavior,reason):
    x=example; builder,logs,calls=shadow_builder(x,behavior=behavior)
    returned=asyncio.run(builder.build(bundle=x.bundle))
    assert returned is x.baseline and calls==['baseline','candidate'] and len(logs)==1
    assert logs[0]['consumed_artifact']=='baseline'
    pair=logs[0]['artifact_pair']; assert pair['reason']==reason
    assert pair['comparable'] is (reason is None)
    if reason is not None: assert pair['target_diff'] is None
    assert pair['write_authorization_granted'] is False
    assert 'private failure' not in json.dumps(pair)


def test_shadow_default_off_has_no_pair(example):
    builder,logs,calls=shadow_builder(example,enabled=False)
    assert asyncio.run(builder.build(bundle=example.bundle)) is example.baseline
    assert calls==['baseline','candidate'] and 'artifact_pair' not in logs[0]


def test_shadow_dirty_repo_not_comparable(example):
    x=example; builder,logs,calls=shadow_builder(x)
    (x.repo/'untracked.txt').write_text('dirty',encoding='utf-8')
    assert asyncio.run(builder.build(bundle=x.bundle)) is x.baseline
    assert not logs[0]['artifact_pair']['comparable']
    assert logs[0]['artifact_pair']['reason']=='pair_baseline_capture_failed'


def test_three_ablation_pairs_share_baseline_identity(example):
    from agent_core.agentic_retrieval.ablation import AblationPlan
    x=example; builder,logs,calls=shadow_builder(x)
    builder.ablation=AblationPlan('TASK-001',(MOCK,),(VIEW,STORE))
    original=builder._candidate
    async def grouped(bundle,*,ablation_audit):
        # Synthetic orchestration fixture, not a retrieval/ablation quality test.
        ablation_audit['removed_paths']=[]
        return await original(bundle)
    builder._candidate=grouped
    assert asyncio.run(builder.build(bundle=x.bundle)) is x.baseline
    assert calls==['baseline','candidate','candidate','candidate']
    assert [r['ablation']['group'] for r in logs]==['D0','D1','D2']
    assert all(r['artifact_pair']['comparable'] for r in logs)
    assert len({r['artifact_pair']['baseline']['artifact_sha256'] for r in logs})==1
    assert len({r['artifact_pair']['baseline']['identity']['bundle_sha256'] for r in logs})==1


@pytest.mark.parametrize('mode,flag',[('off','1'),('active','1'),('shadow','yes')])
def test_flag_refuses_nonshadow_and_invalid_values(monkeypatch,mode,flag):
    from agent_core.agentic_retrieval.integration import maybe_agentic_builder
    for key in ('FE_AGENT_V16_ABLATION_TASK','FE_AGENT_V16_ABLATION_DROP','FE_AGENT_V16_ABLATION_KEEP','FE_AGENT_V16_FROZEN_DIR'):
        monkeypatch.delenv(key,raising=False)
    monkeypatch.setenv('FE_AGENT_V16_MODE',mode); monkeypatch.setenv('FE_AGENT_V16_ARTIFACT_PAIR',flag)
    with pytest.raises(ValueError,match='FE_AGENT_V16_ARTIFACT_PAIR'):
        maybe_agentic_builder(baseline_builder=None,repository_root='unused',expected_revision='unused',report_path='unused')
