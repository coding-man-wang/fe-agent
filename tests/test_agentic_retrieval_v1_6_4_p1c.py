"""Frozen replay with real committed catalog, offline LLM and replay orchestration."""
import asyncio
import json
import subprocess
from types import SimpleNamespace as NS

import pytest

from agent_core.agentic_retrieval import frozen_input as f
from agent_core.agentic_retrieval.ablation import AblationPlan
from agent_core.agentic_retrieval.catalog import CommittedCatalog, ReadPolicy
from agent_core.agentic_retrieval.contracts import Criterion, InvestigationScope, RetrievalBudget
from agent_core.agentic_retrieval.controller import default_runtime_config
from agent_core.agentic_retrieval.evidence import EvidenceError

PATHS = ('src/a.ts', 'src/b.ts', 'src/c.ts')
POLICY = ReadPolicy(allowed_prefixes=('src',))
LLM = NS(model='fixture-model', base_url='https://example.invalid', apikey='DO_NOT_SAVE')


@pytest.fixture
def fixture(tmp_path):
    repo = tmp_path / 'repo'; repo.mkdir()
    def git(*args):
        subprocess.run(['git','-C',str(repo),*args],check=True,capture_output=True)
    git('init','-q'); git('config','user.email','test@example.invalid'); git('config','user.name','test'); git('config','core.autocrlf','false')
    for p in PATHS:
        path=repo/p; path.parent.mkdir(exist_ok=True); path.write_text('export const n = 1\n',encoding='utf-8',newline='\n')
    git('add','.'); git('commit','-qm','fixture')
    catalog=CommittedCatalog.from_git(repo,POLICY,RetrievalBudget())
    scope=InvestigationScope(task_id='T1',objective='investigate',criteria=(Criterion(criterion_id='C01',question='source'),))
    snapshot=tmp_path/'snapshot.json'
    args=dict(path=snapshot,repo=repo,catalog=catalog,scope=scope,initial_paths=PATHS,
              seed_ranges={p:[(1,1)] for p in PATHS},model_context={'task':{'title':'fixture'}},role_policy='roles',
              policy=POLICY,budget=RetrievalBudget(),config=None,aliases={'@':'src'},llm=LLM,
              plan=AblationPlan('T1',(PATHS[1],),(PATHS[0],)))
    f.capture(**args)
    frozen,digest=f.load_snapshot(snapshot,repo=repo)
    return NS(repo=repo,catalog=catalog,snapshot=snapshot,frozen=frozen,digest=digest,args=args,git=git)


def test_roundtrip(fixture):
    x=fixture
    assert x.frozen.initial_paths==PATHS and x.frozen.config==default_runtime_config()
    assert x.frozen.policy==POLICY and x.frozen.aliases=={'@':'src'}
    assert x.frozen.model_context==x.args['model_context']
    assert 'DO_NOT_SAVE' not in x.snapshot.read_text() and 'https://example.invalid' not in x.snapshot.read_text()
    x.frozen.validate_catalog(x.catalog)


def test_tampered_payload(fixture):
    x=fixture; data=json.loads(x.snapshot.read_text()); data['payload']['scope']['objective']='modified'; x.snapshot.write_text(json.dumps(data))
    with pytest.raises(ValueError,match='digest'): f.load_snapshot(x.snapshot,repo=x.repo)


def test_no_overwrite(fixture):
    with pytest.raises(FileExistsError): f.capture(**fixture.args)


def test_inside_repo_refused(fixture):
    with pytest.raises(ValueError,match='outside'): f.capture(**{**fixture.args,'path':fixture.repo/'snapshot.json'})


def test_invalid_ranges(fixture):
    with pytest.raises(ValueError,match='seed range'): fixture.frozen.model_copy(update={'seed_ranges':{p:[(1,2)] for p in PATHS}}).validate_catalog(fixture.catalog)


def test_catalog_digest_mismatch(fixture):
    with pytest.raises(ValueError,match='catalog mismatch'): fixture.frozen.model_copy(update={'catalog_digests':{}}).validate_catalog(fixture.catalog)


def test_wrong_policy_rejected(fixture):
    with pytest.raises(ValueError,match='policy'): asyncio.run(f.replay(fixture.frozen,repo=fixture.repo,policy=ReadPolicy(allowed_paths=(PATHS[0],)),llm=LLM))


@pytest.mark.parametrize('llm',[NS(model='other',base_url=LLM.base_url),NS(model=LLM.model,base_url='other')])
def test_wrong_model_rejected(fixture,llm):
    with pytest.raises(ValueError,match='model identity'): asyncio.run(f.replay(fixture.frozen,repo=fixture.repo,policy=POLICY,llm=llm))


def test_dirty_repository_rejected(fixture):
    (fixture.repo/PATHS[0]).write_text('modified')
    with pytest.raises(ValueError,match='not clean'): asyncio.run(f.replay(fixture.frozen,repo=fixture.repo,policy=POLICY,llm=LLM))


def test_revision_mismatch(fixture):
    fixture.git('commit','--allow-empty','-qm','new revision')
    with pytest.raises(ValueError,match='revision mismatch'): asyncio.run(f.replay(fixture.frozen,repo=fixture.repo,policy=POLICY,llm=LLM))


@pytest.mark.parametrize('groups,trials',[((),1),(('D0','D0'),1),(('D3',),1),(('D0',),0)])
def test_invalid_experiment(fixture,groups,trials):
    with pytest.raises(ValueError,match='groups/trials'): asyncio.run(f.replay(fixture.frozen,repo=fixture.repo,policy=POLICY,llm=LLM,groups=groups,trials=trials))


def test_replay_independent_sessions_and_no_publication(fixture,monkeypatch):
    seen=[]; backends=[]
    class Backend:
        def __init__(self,catalog,root,budget,aliases=None):
            assert set(catalog.files)==set(PATHS) and root!=fixture.repo
            backends.append(self)
        async def prepare_semantic(self,provider): assert provider is None
    class Controller:
        def __init__(self,*,llm,runtime_config): assert runtime_config==fixture.frozen.config
        async def run(self,**kwargs):
            paths=kwargs['initial_paths']; seen.append(kwargs)
            assert set(kwargs['seed_ranges'])==set(paths)
            assert kwargs['require_roles'] and kwargs['model_context']==fixture.frozen.model_context
            runtime=NS(status='blocked',reason='final_evidence_invalid',reported_tokens=100,usage_complete=True,steps=1,tool_calls=0,trace=[],candidate_output=None)
            return NS(runtime=runtime,scope=fixture.frozen.scope,initial_paths=paths,seed_evidence=[NS(path=p) for p in paths],admitted_paths=paths,evidence_paths=paths,report=None,validation_code='unresolved_criteria',retrieval_events=[])
    monkeypatch.setattr(f,'RetrievalBackend',Backend); monkeypatch.setattr(f,'AgenticRetrievalController',Controller)
    rows=asyncio.run(f.replay(fixture.frozen,repo=fixture.repo,policy=POLICY,llm=LLM,trials=2))
    assert [r['selected_paths'] for r in rows]==[list(PATHS),[PATHS[0],PATHS[2]],[PATHS[0]]]*2
    assert len(backends)==len(seen)==6 and len({id(b) for b in backends})==6
    assert len({r['experiment_id'] for r in rows})==2
    assert all(r['consumed_artifact'] is None and not r['artifact_ready'] for r in rows)
    assert rows[1]['removed_file_recovery']==0 and rows[1]['removed_file_cited_recovery'] is None
    assert fixture.frozen.initial_paths==PATHS


def test_actual_controller_replay_materializes_and_revalidates(fixture, monkeypatch):
    from test_agentic_retrieval_v1_6_1 import Backend, FakeLLM, reply
    class ReplayBackend(Backend):
        def __init__(self,catalog,root,budget,aliases=None):
            super().__init__(catalog,budget=budget)
        async def prepare_semantic(self,provider): assert provider is None
    content=json.dumps({'task_id':'T1','summary':'source','answers':[{'criterion_id':'C01','status':'resolved','claim':'declares n','citations':[{'evidence_id':'S001','line':1}]}],
                        'observed_files':[{'relative_path':PATHS[0],'observed_role':'dependency','rationale':'declares n','confidence':0.9,'criterion_ids':['C01'],'citations':[{'evidence_id':'S001','line':1}]}]})
    llm=FakeLLM([reply(content=content)]*3); llm.model=LLM.model; llm.base_url=LLM.base_url
    monkeypatch.setattr(f,'RetrievalBackend',ReplayBackend)
    rows=asyncio.run(f.replay(fixture.frozen,repo=fixture.repo,policy=POLICY,llm=llm))
    assert all(row['artifact_ready'] and row['criteria_resolved']==1 for row in rows),rows
    assert len(llm.requests)==3
    assert all(row['roles']=={PATHS[0]:'dependency'} for row in rows)
    assert [row['effective_seed_paths'] for row in rows]==[list(PATHS),[PATHS[0],PATHS[2]],[PATHS[0]]]
    for request in llm.requests:
        data=json.loads(request.input_items[1]['content'])
        assert 'ablation' not in data and 'removed_paths' not in data
        assert data['scope']==fixture.frozen.scope.model_dump(mode='json')
