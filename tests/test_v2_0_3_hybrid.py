from __future__ import annotations
import asyncio
import json
from pathlib import Path
from types import SimpleNamespace as NS
import pytest
from agent_core.benchmark.dataset_v2 import Dataset,DatasetError
from agent_core.benchmark.experiment_v2 import (DATASET_PIN,Settings,Group,Budget,Spec,EmbeddingSpec,Ledger,BudgetDenied,LeakageDenied,digest,run_suite)
from agent_core.benchmark.embedding_experiment import MeteredEmbeddingProvider,embedding_usage
from agent_core.benchmark.query_calibration import diagnose

ROOT=Path(__file__).resolve().parents[1]
@pytest.fixture(scope='module')
def d():return Dataset(ROOT/'benchmark/dataset_v2',expected_manifest_sha256=DATASET_PIN)

def budget(**kwargs):
    opts=dict(max_calls=10,max_tokens=1000,max_case_calls=5,max_case_tokens=500)
    opts.update(kwargs);return Budget(**opts)

def spec(**kwargs):
    opts=dict(mode='fixed_task_retrieval',case_ids=['CASE-021','CASE-027'],groups=[Group(name='control',settings=Settings(max_files=8,query_strategy='token_enhanced')),Group(name='treatment',settings=Settings(max_files=8,query_strategy='token_enhanced',semantic_enabled=True))],changed_variable='semantic_enabled',budget=Budget(max_calls=0,max_tokens=0,max_case_calls=0,max_case_tokens=0),embedding=EmbeddingSpec(model='fake-embedding',endpoint_sha256='a'*64,budget=budget()))
    opts.update(kwargs);return Spec(**opts)

class Client:
    def __init__(self,tokens=10,error=None,indices=None,vectors=None):
        self.embeddings=self;self.calls=[];self.tokens=tokens;self.error=error;self.indices=indices;self.vectors=vectors
    async def create(self,*,model,input):
        self.calls.append((model,input))
        if self.error:raise self.error
        return NS(model=model,usage=NS(total_tokens=self.tokens),data=[NS(index=i,embedding=(self.vectors or [[1.,0.]]*len(input))[i]) for i in (self.indices if self.indices is not None else reversed(range(len(input))))])


def test_hybrid_one_variable(d):
    s=spec();s.validate_for(d)
    a,b=[g.settings.model_dump() for g in s.groups]
    assert {k for k in a if a[k]!=b[k]}=={'semantic_enabled'}

@pytest.mark.parametrize('mutation',['no_config','two_variables','legacy','reverse','unknown_budget','bad_hash'])
def test_contract_rejects(d,mutation):
    s=spec();a,b=s.groups
    if mutation=='no_config':s=s.model_copy(update={'embedding':None})
    elif mutation=='two_variables':s=s.model_copy(update={'groups':[a,Group(name='treatment',settings=Settings(max_files=4,query_strategy='token_enhanced',semantic_enabled=True))]})
    elif mutation=='legacy':s=s.model_copy(update={'groups':[Group(name='control',settings=Settings(max_files=8)),Group(name='treatment',settings=Settings(max_files=8,semantic_enabled=True))]})
    elif mutation=='reverse':s=s.model_copy(update={'groups':[b,a]})
    elif mutation=='unknown_budget':s=s.model_copy(update={'embedding':s.embedding.model_copy(update={'budget':budget(max_unknown_calls=1)})})
    else:s=s.model_copy(update={'embedding':s.embedding.model_copy(update={'endpoint_sha256':'x'})})
    with pytest.raises(DatasetError):s.validate_for(d)


def test_batch_order_usage_and_phases():
    async def run():
        l=Ledger(budget());l.begin('a');c=Client(vectors=[[1.,0.],[0.,1.]])
        p=MeteredEmbeddingProvider(c,'m',l,batch_size=2)
        assert await p.embed(['one','two'])==[[1.,0.],[0.,1.]]
        p.phase='query';assert await p.embed(['q'])==[[1.,0.]]
        u=embedding_usage(l);assert u['calls']==2 and u['known_total_tokens']==20 and u['input_texts']==3
        assert u['phases']['index_build']['calls']==1 and u['phases']['query']['calls']==1
        assert u['provider_seconds']>=0 and l.pending is False
    asyncio.run(run())

@pytest.mark.parametrize('tokens,reason',[(None,'embedding_unknown_usage_budget'),(501,'embedding_token_budget_overrun')])
def test_unknown_and_overrun_stop(tokens,reason):
    async def run():
        l=Ledger(budget());l.begin('a');c=Client(tokens=tokens);p=MeteredEmbeddingProvider(c,'m',l)
        with pytest.raises(BudgetDenied,match=reason):await p.embed(['one'])
        with pytest.raises(BudgetDenied):await p.embed(['two'])
        assert len(c.calls)==1 and not l.pending
        assert embedding_usage(l)['unknown_calls']==int(tokens is None)
    asyncio.run(run())

@pytest.mark.parametrize('error',[RuntimeError('secret response'),asyncio.CancelledError()])
def test_failed_or_cancelled_attempt(error):
    async def run():
        l=Ledger(budget());l.begin('a');p=MeteredEmbeddingProvider(Client(error=error),'m',l)
        with pytest.raises(type(error)):await p.embed(['one'])
        assert l.usage()['unknown_calls']==1 and l.usage()['failed_calls']==1 and not l.pending
        assert 'secret response' not in json.dumps(l.events)
    asyncio.run(run())

@pytest.mark.parametrize('indices,vectors',[([0,0],None),(None,[[1.,0.],[0.]]),(None,[[0.,0.],[1.,0.]]),(None,[[float('nan'),0.],[1.,0.]])])
def test_invalid_response_retains_known_usage(indices,vectors):
    async def run():
        l=Ledger(budget());l.begin('a');p=MeteredEmbeddingProvider(Client(indices=indices,vectors=vectors),'m',l)
        with pytest.raises(DatasetError):await p.embed(['one','two'])
        assert l.usage()=={'calls':1,'known_total_tokens':10,'unknown_calls':0,'failed_calls':1}
    asyncio.run(run())


def test_request_guard_and_budget_before_dispatch():
    async def run():
        l=Ledger(budget(max_request_bytes=1024));l.begin('a');c=Client();p=MeteredEmbeddingProvider(c,'m',l)
        with pytest.raises(LeakageDenied):await p.embed(['benchmark/dataset_v2/oracles/CASE.json'])
        with pytest.raises(BudgetDenied,match='embedding_request_byte_budget'):await p.embed(['x'*2000])
        assert not c.calls and l.usage()['calls']==0
    asyncio.run(run())


def test_semantic_only_evidence_and_selection_loss():
    a,b='src/a.ts','src/b.ts';case=NS(oracle=NS(required_context_files=[a,b]))
    capture={'task_retrievals':[{'task_id':'TASK-001','task_type':'investigation','queries':['q'],'candidate_count':2,'selected_count':1,'selected_files':[{'relative_path':a}]}]}
    trace=[{'task_id':'TASK-001','task_type':'investigation','queries':[{'query':'q','returned_paths':[a],'semantic_paths':[a,b],'fused_paths':[a,b]}],'candidate_paths':[a,b],'selected_paths':[a]}]
    r=diagnose(case,capture,trace);assert r['failure_stage']=='selection_miss' and r['required_semantic_only_paths']==[b] and r['candidate_recall']==1 and r['selected_recall']==.5
    trace[0]['queries'][0]['fused_paths']=[a]
    with pytest.raises(DatasetError):diagnose(case,capture,trace)

class Adapter:
    """Synthetic adapter to test experiment accounting, not retrieval quality."""
    def __init__(self,fail=False,drift=False):self.fail=fail;self.drift=drift
    async def run(self,public,settings,ledger):
        assert set(public)=={'case_id','requirement','repository_name','base_commit_sha'}
        calls=0;chunks=0
        if settings.semantic_enabled:
            p=MeteredEmbeddingProvider(Client(tokens=None if self.fail else 10),'m',ledger.embedding)
            await p.embed(['public text']);calls=1;chunks=1
        return {'repository_revision':public['base_commit_sha'],'plan_sha256':digest(public),'effective_settings':settings.model_dump(),
                'retrieval_backend':'hybrid' if settings.semantic_enabled else 'lexical_only','embedding_calls':calls,'semantic_chunk_count':chunks,'rerank_calls':0,
                'capture':{'task_retrievals':[{'task_id':'TASK-001','task_type':'investigation','queries':['different' if settings.semantic_enabled and self.drift else 'q'],'selected_files':[]}]}}

@pytest.mark.parametrize('fail,drift',[(False,False),(True,False),(False,True)])
def test_suite_usage_and_pair_admission(d,tmp_path,fail,drift):
    r=asyncio.run(run_suite(d,spec(),{},Adapter(fail,drift),tmp_path/'r'))
    assert len(r['rows'])==4 and r['usage']['calls']==0
    g=r['summary']['groups'];assert g['control']['embedding_usage']['calls']==0
    assert g['treatment']['embedding_usage']['calls']==(1 if fail else 2)
    assert g['treatment']['embedding_usage']['unknown_calls']==int(fail)
    assert r['summary']['comparisons'][0]['complete']==(not fail and not drift)
    if fail:assert [x['status'] for x in r['rows'] if x['group']=='treatment']==['blocked','blocked']
    assert 'embedding_provider_finished' in (tmp_path/'r/events.jsonl').read_text()


def test_cli_embedding_identity_and_budget(d,monkeypatch):
    from apps.agent_cli.experiment_v2_0_2 import make_spec,check_embedding_identity
    monkeypatch.setenv('EMBEDDING_MODEL_ID','m');monkeypatch.setenv('EMBEDDING_BASE_URL','https://example.invalid/v1');monkeypatch.setenv('EMBEDDING_API_KEY','secret')
    a=NS(case_ids=None,mode='fixed_task_retrieval',comparison='hybrid',trials=1,max_embedding_calls=100,max_embedding_tokens=10000,max_case_embedding_calls=20,max_case_embedding_tokens=2000)
    s=make_spec(a,d);s.validate_for(d);check_embedding_identity(s)
    assert 'secret' not in s.model_dump_json() and 'example.invalid' not in s.model_dump_json()
    monkeypatch.setenv('EMBEDDING_MODEL_ID','different')
    with pytest.raises(DatasetError):check_embedding_identity(s)


def test_native_hybrid_real_capture_fake_provider(tmp_path,monkeypatch):
    pytest.importorskip('agent_core.benchmark.retrieval_capture');openai=pytest.importorskip('openai')
    from agent_core.benchmark.experiment_native import NativeRetrievalAdapter
    from agent_core.benchmark.dataset_quality import git,repo_identity
    repo=tmp_path/'repo';repo.mkdir();git(repo,'init');git(repo,'config','user.name','Test');git(repo,'config','user.email','test@example.com')
    (repo/'src').mkdir();(repo/'src/a.ts').write_text('export function calculateWidget() { return 42 }\n',encoding='utf-8');(repo/'src/b.ts').write_text('export const support = 42\n',encoding='utf-8')
    git(repo,'add','.');git(repo,'commit','-m','base');revision=repo_identity(repo)[0]
    clients=[]
    class Fake(Client):
        def __init__(self,**kw):super().__init__();assert kw['max_retries']==0;clients.append(self)
        async def close(self):pass
    monkeypatch.setattr(openai,'AsyncOpenAI',Fake);monkeypatch.setenv('EMBEDDING_BASE_URL','https://example.invalid/v1');monkeypatch.setenv('EMBEDDING_API_KEY','fake')
    s=spec();l=Ledger(s.budget);l.embedding=Ledger(s.embedding.budget);adapter=NativeRetrievalAdapter(repo,tmp_path/'work',s)
    public={'case_id':'SYNTHETIC','requirement':'请定位 calculateWidget。','repository_name':'test','base_commit_sha':revision}
    async def run():
        results=[]
        for g in s.groups:
            l.begin(g.name);l.embedding.begin(g.name);results.append(await adapter.run(public,g.settings,l))
        return results
    a,b=asyncio.run(run());assert a['plan_sha256']==b['plan_sha256'] and len(clients)==1
    assert a['embedding_calls']==0 and b['embedding_calls']>0 and b['semantic_chunk_count']>=2
    assert a['query_trace'][0]['queries'][0]['query']==b['query_trace'][0]['queries'][0]['query']
    assert all('semantic_paths' in q for q in b['query_trace'][0]['queries'])
    assert 'src/b.ts' in b['query_trace'][0]['candidate_paths'] and 'src/b.ts' not in a['query_trace'][0]['candidate_paths']
    assert repo_identity(repo)==(revision,b'')


def test_index_only_committed_regular_blobs():
    from agent_core.benchmark.embedding_experiment import assert_committed_index
    index=NS(files=[NS(relative_path='src/a.ts',is_indexable=True),NS(relative_path='.git',is_indexable=False)])
    assert_committed_index(index,{'src/a.ts':('100644','a'*40)})
    with pytest.raises(DatasetError):assert_committed_index(index,{})
    with pytest.raises(DatasetError):assert_committed_index(index,{'src/a.ts':('120000','a'*40)})
