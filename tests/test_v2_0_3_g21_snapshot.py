from __future__ import annotations
import asyncio
import json
from types import SimpleNamespace as NS
from pathlib import Path
import pytest
from agent_core.benchmark.dataset_v2 import Dataset,DatasetError
from agent_core.benchmark.experiment_v2 import DATASET_PIN, Ledger, digest, atomic_json
from agent_core.benchmark.embedding_experiment import MeteredEmbeddingProvider, embedding_usage
from agent_core.benchmark.index_snapshot import index_identity, load_or_build, validate_vectors
from agent_core.benchmark.retrieval_replay import selection_decisions
from test_v2_0_3_hybrid import Client, budget, spec


def configuration():
    return spec().embedding.model_copy(update={'index_lifecycle':'shared_snapshot','cache_namespace':'test-v1'})


def inputs(texts=('alpha','beta'),**kwargs):
    args=dict(revision='a'*40,repository_name='fixture',config=configuration(),chunks=[NS(chunk_id=f'file:{i}') for i in range(len(texts))],texts=list(texts))
    args.update(kwargs);return index_identity(**args)


def provider(**kwargs):
    l=Ledger(budget());l.begin('cell');return MeteredEmbeddingProvider(Client(**kwargs),'fake-embedding',l)


def test_cache_hit_across_new_provider_and_query_dimension(tmp_path):
    async def run():
        p=provider();vectors,a=await load_or_build(tmp_path,inputs(),p,['alpha','beta'])
        q=provider();v,b=await load_or_build(tmp_path,inputs(),q,['alpha','beta'])
        assert a['status']=='built' and b['status']=='hit' and a['key']==b['key'] and a['snapshot_sha256']==b['snapshot_sha256']
        assert vectors==v and q.dimension==2 and q.ledger.usage()['calls']==0 and b['original_build_usage']=={'calls':1,'known_total_tokens':10}
        q.phase='query';await q.embed(['query'])
        assert embedding_usage(q.ledger)['phases']['index_build']['calls']==0 and embedding_usage(q.ledger)['phases']['query']['calls']==1
        assert 'alpha' not in next(tmp_path.glob('*.json')).read_text() and not list(tmp_path.glob('*.lock'))
    asyncio.run(run())

@pytest.mark.parametrize('field,value',[('revision','b'*40),('repository_name','other'),('config',configuration().model_copy(update={'model':'new-model'})),('config',configuration().model_copy(update={'endpoint_sha256':'b'*64})),('config',configuration().model_copy(update={'cache_namespace':'test-v2'})),('config',configuration().model_copy(update={'chunk_lines':41}))])
def test_identity_invalidates(field,value):
    assert digest(inputs(**{field:value}))!=digest(inputs())


def test_identity_content_and_order():
    assert digest(inputs(('alpha','gamma')))!=digest(inputs())
    assert digest(inputs(('beta','alpha')))!=digest(inputs())
    with pytest.raises(DatasetError):inputs(chunks=[NS(chunk_id='x'),NS(chunk_id='x')])

@pytest.mark.parametrize('kind',['tamper','rehashed_wrong_identity','rehashed_wrong_dimension','truncated'])
def test_corrupt_cache_fails_without_provider(tmp_path,kind):
    async def run():
        await load_or_build(tmp_path,inputs(),provider(),['alpha','beta']);f=next(tmp_path.glob('*.json'));j=json.loads(f.read_text())
        if kind=='truncated':f.write_text('{',encoding='utf-8')
        else:
            if kind=='tamper':j['payload']['vectors'][0][0]=9
            elif kind=='rehashed_wrong_identity':j['payload']['identity']['revision']='c'*40;j['sha256']=digest(j['payload'])
            else:j['payload']['dimension']=3;j['sha256']=digest(j['payload'])
            atomic_json(f,j)
        q=provider()
        with pytest.raises((DatasetError,ValueError)):await load_or_build(tmp_path,inputs(),q,['alpha','beta'])
        assert q.ledger.usage()['calls']==0 and not list(tmp_path.glob('*.lock'))
    asyncio.run(run())


def test_failure_does_not_publish(tmp_path):
    p=provider(error=RuntimeError('test failure'))
    with pytest.raises(RuntimeError):asyncio.run(load_or_build(tmp_path,inputs(),p,['alpha','beta']))
    assert not list(tmp_path.iterdir()) and p.ledger.usage()['failed_calls']==1


def test_content_mismatch_and_lock_no_calls(tmp_path):
    p=provider()
    with pytest.raises(DatasetError):asyncio.run(load_or_build(tmp_path,inputs(),p,['wrong','beta']))
    (tmp_path/(digest(inputs())+'.lock')).mkdir()
    with pytest.raises(FileExistsError):asyncio.run(load_or_build(tmp_path,inputs(),p,['alpha','beta']))
    assert p.ledger.usage()['calls']==0

@pytest.mark.parametrize('vectors',[[[0.,0.]],[[float('nan')]],[[1.],[1.,2.]],[[1.]],[[True],[True]]])
def test_bad_vectors(vectors):
    with pytest.raises(DatasetError):validate_vectors(vectors,2)


def test_decision_reasons_and_parity():
    ranked=[NS(relative_path=x,size_bytes=n) for x,n in [('a',10),('b',100),('c',5),('d',1)]]
    native=NS(selected_files=[ranked[0],ranked[2]],skipped_by_budget=['b','d'],total_selected_bytes=15)
    ds=selection_decisions(ranked,native,max_files=2,max_total_bytes=20)
    assert [x['reason'] for x in ds]==['selected','max_bytes_exceeded','selected','max_files_exceeded']
    assert [x['bytes_after'] for x in ds]==[10,10,15,15]
    with pytest.raises(DatasetError):selection_decisions(ranked,native,max_files=1,max_total_bytes=20)


def test_spec_cache_policy():
    d=Dataset(Path(__file__).resolve().parents[1]/'benchmark/dataset_v2',expected_manifest_sha256=DATASET_PIN)
    s=spec().model_copy(update={'embedding':configuration()});s.validate_for(d)
    with pytest.raises(DatasetError):s.model_copy(update={'embedding':configuration().model_copy(update={'cache_namespace':None})}).validate_for(d)
    with pytest.raises(DatasetError):s.model_copy(update={'embedding':configuration().model_copy(update={'index_lifecycle':'cold_per_cell'})}).validate_for(d)


def test_native_shared_snapshot_and_replay(tmp_path,monkeypatch):
    pytest.importorskip('agent_core.benchmark.retrieval_capture');openai=pytest.importorskip('openai')
    from agent_core.benchmark.experiment_native import NativeRetrievalAdapter
    from agent_core.benchmark.dataset_quality import git,repo_identity
    from agent_core.benchmark.retrieval_replay import replay_selection
    repo=tmp_path/'repo';repo.mkdir();git(repo,'init');git(repo,'config','user.name','Test');git(repo,'config','user.email','test@example.com')
    (repo/'src').mkdir();(repo/'src/a.ts').write_text('export function calculateWidget() { return 42 }\n',encoding='utf-8');(repo/'src/b.ts').write_text('export const support = 42\n',encoding='utf-8')
    git(repo,'add','.');git(repo,'commit','-m','base');revision=repo_identity(repo)[0]
    class Fake(Client):
        def __init__(self,**kw):super().__init__()
        async def close(self):pass
    monkeypatch.setattr(openai,'AsyncOpenAI',Fake);monkeypatch.setenv('EMBEDDING_BASE_URL','https://example.invalid/v1');monkeypatch.setenv('EMBEDDING_API_KEY','fake')
    s=spec().model_copy(update={'embedding':configuration()});l=Ledger(s.budget);l.embedding=Ledger(s.embedding.budget)
    public={'case_id':'SYNTHETIC','requirement':'请定位 calculateWidget。','repository_name':'test','base_commit_sha':revision}
    async def run():
        results=[]
        for cell in ('a','b'):
            l.begin(cell);l.embedding.begin(cell)
            # new adapter/index instance; disk cache is the only shared state
            adapter=NativeRetrievalAdapter(repo,tmp_path/'work',s,tmp_path/'cache')
            results.append(await adapter.run(public,s.groups[1].settings,l))
        return results
    a,b=asyncio.run(run());assert a['index_cache']['status']=='built' and b['index_cache']['status']=='hit'
    assert a['capture']==b['capture'] or a['capture']['task_retrievals']==b['capture']['task_retrievals']
    assert embedding_usage(l.embedding,'b')['phases']['index_build']['calls']==0
    snap=b['query_trace'][0]['selection_snapshot'];base,changed,decisions=replay_selection(snap,max_files=1)
    assert base.selected_count>=2 and changed.selected_count==1 and any(d['reason']=='max_files_exceeded' for d in decisions)
    assert snap['payload']['max_total_bytes']==s.groups[1].settings.max_total_bytes*2
    assert repo_identity(repo)==(revision,b'')
    snap['payload']['ranked']=[]
    with pytest.raises(DatasetError):replay_selection(snap)


def test_suite_cache_accounting(tmp_path):
    from agent_core.benchmark.experiment_v2 import run_suite
    d=Dataset(Path(__file__).resolve().parents[1]/'benchmark/dataset_v2',expected_manifest_sha256=DATASET_PIN)
    s=spec().model_copy(update={'embedding':configuration()})
    class Adapter:
        async def run(self,public,settings,ledger):
            cache=None;calls=0
            if settings.semantic_enabled:
                p=MeteredEmbeddingProvider(Client(),s.embedding.model,ledger.embedding)
                _,cache=await load_or_build(tmp_path/'cache',inputs(),p,['alpha','beta'])
                p.phase='query';await p.embed(['query']);calls=p.ledger.usage(p.ledger.cell_id)['calls']
            return {'repository_revision':public['base_commit_sha'],'plan_sha256':digest(public),'effective_settings':settings.model_dump(),
                'retrieval_backend':'hybrid' if settings.semantic_enabled else 'lexical_only','embedding_calls':calls,'semantic_chunk_count':2 if settings.semantic_enabled else 0,
                'index_cache':cache,'rerank_calls':0,'capture':{'task_retrievals':[{'task_id':'TASK-001','task_type':'investigation','queries':['q'],'selected_files':[]}]}}
    r=asyncio.run(run_suite(d,s,{},Adapter(),tmp_path/'run'));g=r['summary']['groups']['treatment']
    assert g['index_cache']['status_counts']=={'built':1,'hit':1} and len(g['index_cache']['keys'])==1
    assert g['embedding_usage']['phases']['index_build']['calls']==1 and g['embedding_usage']['phases']['query']['calls']==2
    assert g['embedding_usage']['known_total_tokens']==30 and r['summary']['comparisons'][0]['complete']


def test_replay_rejects_missing_snapshot_before_native_import():
    from apps.agent_cli.retrieval_replay_v2_0_3 import replay_cell
    from agent_core.benchmark.experiment_v2 import grade_retrieval
    case=NS(oracle=NS(required_context_files=['src/a.ts'],useful_context_files=[],forbidden_context_files=[]))
    capture={'task_retrievals':[{'task_id':'T','task_type':'investigation','selected_files':[]}]}
    with pytest.raises(DatasetError,match='missing G2.1'):
        replay_cell(case,{'retrieval':grade_retrieval(case,capture)},{'capture':capture,'query_trace':[{'task_id':'T'}]})
