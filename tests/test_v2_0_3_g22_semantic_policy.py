from __future__ import annotations
import asyncio
from pathlib import Path
from types import SimpleNamespace as NS
import pytest
from agent_core.benchmark.dataset_v2 import Dataset, DatasetError
from agent_core.benchmark.experiment_v2 import DATASET_PIN, Settings, Group, Ledger, digest, summarize
from agent_core.benchmark.semantic_policy import filter_corpus, select_semantic_results, noise_metrics, is_lockfile
from agent_core.benchmark.index_snapshot import index_identity
from agent_core.benchmark.embedding_experiment import embedding_usage
from test_v2_0_3_hybrid import spec, budget, Client

@pytest.fixture(scope='module')
def dataset():
    return Dataset(Path(__file__).resolve().parents[1]/'benchmark/dataset_v2',expected_manifest_sha256=DATASET_PIN)


def chunk(path,i): return NS(relative_path=path,chunk_id=f'{path}:{i}')
def result(path,i,score): return NS(chunk=chunk(path,i),score=score)


def policy_spec(variable):
    base=Settings(max_files=8,query_strategy='token_enhanced',semantic_enabled=True)
    change={'semantic_corpus':'exclude_lockfiles'} if variable=='semantic_corpus' else {'semantic_diversity':'file_top_k'}
    s=spec()
    return s.model_copy(update={'changed_variable':variable,'groups':[Group(name='control',settings=base),Group(name='treatment',settings=base.model_copy(update=change))],
        'embedding':s.embedding.model_copy(update={'index_lifecycle':'shared_snapshot','cache_namespace':'g21-pilot-v1'})})

@pytest.mark.parametrize('path',['package-lock.json','nested/YARN.LOCK','pnpm-lock.yaml','uv.lock','bun.lockb'])
def test_lockfile_policy(path): assert is_lockfile(path)

@pytest.mark.parametrize('path',['package.json','src/lock.ts','src/package-lock.json.ts','AGENTS.md','src/api/users.ts'])
def test_not_lockfile(path): assert not is_lockfile(path)


def test_corpus_filter_keeps_order_and_original_input():
    all_chunks=[chunk('src/a.ts',1),chunk('package-lock.json',1),chunk('package-lock.json',2),chunk('src/b.ts',1)]
    full,f=filter_corpus(all_chunks,'all');reduced,r=filter_corpus(all_chunks,'exclude_lockfiles')
    assert full==all_chunks and len(all_chunks)==4 and reduced==[all_chunks[0],all_chunks[3]]
    assert f['excluded_chunks']==0 and r=={'policy':'exclude_lockfiles','input_chunks':4,'included_chunks':2,'excluded_chunks':2,'excluded_paths':{'package-lock.json':2}}

@pytest.mark.parametrize('chunks,policy',[([], 'all'),([chunk('uv.lock',1)],'exclude_lockfiles'),([chunk('a.ts',1)],'unknown')])
def test_bad_corpus(chunks,policy):
    with pytest.raises(DatasetError):filter_corpus(chunks,policy)


def test_file_diversity_before_cutoff():
    ranked=[result('package-lock.json',i,1-i*.01) for i in range(8)]+[result('src/a.ts',1,.5),result('src/b.ts',1,.4),result('src/a.ts',2,.3)]
    baseline=select_semantic_results(ranked,top_k=8,policy='chunk_top_k')
    treatment=select_semantic_results(ranked,top_k=8,policy='file_top_k')
    assert len(baseline)==8 and len({x.chunk.relative_path for x in baseline})==1
    assert treatment==[ranked[0],ranked[8],ranked[9]] and len(ranked)==11
    assert select_semantic_results(ranked,top_k=2,policy='file_top_k')==[ranked[0],ranked[8]]


def test_file_diversity_stable_ties_and_empty():
    ranked=[result('b.ts',2,.5),result('b.ts',1,.5),result('a.ts',1,.5)]
    assert select_semantic_results(ranked,top_k=2,policy='file_top_k')==[ranked[0],ranked[2]]
    assert select_semantic_results([],top_k=8,policy='file_top_k')==[]
    with pytest.raises(DatasetError):select_semantic_results(ranked,top_k=0,policy='file_top_k')


def test_noise_counts_are_per_query_not_distinct_suite_files():
    q={'semantic_chunks':[{'path':'package-lock.json'},{'path':'package-lock.json'},{'path':'src/a.ts'}],'semantic_paths':['package-lock.json','src/a.ts']}
    assert noise_metrics([q,q])=={'semantic_chunk_hits':6,'semantic_file_hits':4,'semantic_duplicate_chunk_hits':2,'semantic_lockfile_chunk_hits':4,'semantic_lockfile_file_hits':2}
    assert noise_metrics([{'semantic_paths':['x']}])=={}
    with pytest.raises(DatasetError):noise_metrics([{**q,'semantic_paths':['x']}])


@pytest.mark.parametrize('variable',['semantic_corpus','semantic_diversity'])
def test_policy_contract_and_identity(dataset,variable):
    s=policy_spec(variable);s.validate_for(dataset)
    a,b=[g.settings.model_dump() for g in s.groups]
    assert {k for k in a if a[k]!=b[k]}=={variable}
    assert all(g.settings.semantic_enabled for g in s.groups)
    chunks=[chunk('a.ts',1),chunk('package-lock.json',1)]
    def key(group):
        c,_=filter_corpus(chunks,group.settings.semantic_corpus)
        return digest(index_identity(revision='a'*40,repository_name='repo',config=s.embedding,chunks=c,texts=[x.chunk_id for x in c]))
    assert (key(s.groups[0])==key(s.groups[1]))==(variable=='semantic_diversity')

@pytest.mark.parametrize('mutation',['reverse','extra_variable','cold','no_semantic','nonfixed_budget','two_trials'])
def test_reject_confounding(dataset,mutation):
    s=policy_spec('semantic_diversity');a,b=s.groups
    if mutation=='reverse': s=s.model_copy(update={'groups':[b,a]})
    elif mutation=='extra_variable': s=s.model_copy(update={'groups':[a,b.model_copy(update={'settings':b.settings.model_copy(update={'semantic_corpus':'exclude_lockfiles'})})]})
    elif mutation=='cold': s=s.model_copy(update={'embedding':s.embedding.model_copy(update={'index_lifecycle':'cold_per_cell','cache_namespace':None})})
    elif mutation=='no_semantic': s=s.model_copy(update={'groups':[a,b.model_copy(update={'settings':b.settings.model_copy(update={'semantic_enabled':False})})]})
    elif mutation=='nonfixed_budget': s=s.model_copy(update={'groups':[g.model_copy(update={'settings':g.settings.model_copy(update={'max_files':12})}) for g in s.groups]})
    else: s=s.model_copy(update={'trials':2})
    with pytest.raises(DatasetError):s.validate_for(dataset)

@pytest.mark.parametrize('variable',['semantic_corpus','semantic_diversity'])
def test_cli_plans(dataset,monkeypatch,variable):
    from apps.agent_cli.experiment_v2_0_2 import make_spec
    monkeypatch.setenv('EMBEDDING_MODEL_ID','fake');monkeypatch.setenv('EMBEDDING_BASE_URL','https://example.invalid/v1')
    a=NS(mode='fixed_task_retrieval',comparison=variable,case_ids=['CASE-021'],trials=1,index_lifecycle='shared_snapshot',cache_namespace='g21-pilot-v1',max_embedding_calls=60,max_embedding_tokens=500000,max_case_embedding_calls=30,max_case_embedding_tokens=250000)
    s=make_spec(a,dataset);s.validate_for(dataset);assert s.changed_variable==variable

@pytest.mark.parametrize('variable,drift,expected',[('semantic_diversity',None,True),('semantic_diversity','vector',False),('semantic_diversity','snapshot',False),('semantic_diversity','query',False),('semantic_corpus','snapshot',True),('semantic_corpus','vector',False)])
def test_pair_admission(variable,drift,expected):
    s=policy_spec(variable).model_copy(update={'case_ids':['CASE-021']})
    rows=[]
    for g in ('control','treatment'):
        treatment=g=='treatment'
        rows.append({'group':g,'case_id':'CASE-021','trial':1,'status':'evaluated','elapsed_seconds':1,'usage':{'known_total_tokens':0,'unknown_calls':0,'calls':0},
            'retrieval':{'status':'failed','recall':.5,'precision':.5},'plan_sha256':'a'*64,'query_sha256':('b' if treatment and drift=='query' else 'c')*64,
            'query_vector_sha256':('d' if treatment and drift=='vector' else 'e')*64,'index_cache':{'status':'hit','key':'f'*64,'snapshot_sha256':('0' if treatment and drift=='snapshot' else '1')*64}})
    c=summarize(s,rows,elapsed_seconds=2)['comparisons'][0]
    assert c['complete']==expected
    if not expected:assert c['mean_recall_delta'] is None and len(c['rejected_pairs'])==1


@pytest.mark.parametrize('variable',['semantic_corpus','semantic_diversity'])
def test_native_semantic_policy_fake_provider(tmp_path,monkeypatch,variable):
    pytest.importorskip('agent_core.benchmark.retrieval_capture');openai=pytest.importorskip('openai')
    from agent_core.benchmark.experiment_native import NativeRetrievalAdapter
    from agent_core.benchmark.dataset_quality import git,repo_identity
    repo=tmp_path/'repo';repo.mkdir();git(repo,'init');git(repo,'config','user.name','Test');git(repo,'config','user.email','test@example.com')
    (repo/'src').mkdir();(repo/'src/a.ts').write_text('export function calculateWidget() { return 42 }\n',encoding='utf-8');(repo/'src/b.ts').write_text('export const support = 42\n',encoding='utf-8')
    (repo/'package-lock.json').write_text('{\n'+',\n'.join(f'  "p{i}": "calculateWidget"' for i in range(400))+'\n}\n',encoding='utf-8')
    git(repo,'add','.');git(repo,'commit','-m','base');revision=repo_identity(repo)[0]
    class Fake(Client):
        def __init__(self,**kw): super().__init__()
        async def create(self,*,model,input):
            # Force lockfile chunks ahead of sources. Queries use fixed vector.
            self.vectors=[[.6,.8] if t.startswith('path: src/') else [1.,0.] for t in input]
            return await super().create(model=model,input=input)
        async def close(self): pass
    monkeypatch.setattr(openai,'AsyncOpenAI',Fake);monkeypatch.setenv('EMBEDDING_BASE_URL','https://example.invalid/v1');monkeypatch.setenv('EMBEDDING_API_KEY','fake')
    s=policy_spec(variable);s=s.model_copy(update={'embedding':s.embedding.model_copy(update={'budget':budget(max_calls=60,max_case_calls=30,max_tokens=50000,max_case_tokens=25000)})});l=Ledger(s.budget);l.embedding=Ledger(s.embedding.budget)
    public={'case_id':'SYNTHETIC','requirement':'请定位 calculateWidget。','repository_name':'test','base_commit_sha':revision}
    async def run():
        rows=[]
        for g in s.groups:
            l.begin(g.name);l.embedding.begin(g.name)
            rows.append(await NativeRetrievalAdapter(repo,tmp_path/'work',s,tmp_path/'cache').run(public,g.settings,l))
        return rows
    a,b=asyncio.run(run());assert a['plan_sha256']==b['plan_sha256'] and a['query_vector_sha256']==b['query_vector_sha256']
    aq=a['query_trace'][0]['queries'];bq=b['query_trace'][0]['queries'];assert [q['returned_paths'] for q in aq]==[q['returned_paths'] for q in bq]
    assert any('package-lock.json' in q['returned_paths'] for q in aq)
    assert any(len(q['semantic_chunks'])>len(q['semantic_paths']) for q in aq)
    if variable=='semantic_diversity':
        assert a['index_cache']['key']==b['index_cache']['key'] and b['index_cache']['status']=='hit'
        assert all(len(q['semantic_chunks'])==len(q['semantic_paths']) for q in bq)
        assert embedding_usage(l.embedding,'treatment')['phases']['index_build']['calls']==0
    else:
        assert a['index_cache']['key']!=b['index_cache']['key'] and b['semantic_corpus']['excluded_chunks']>0
        assert all('package-lock.json' not in q['semantic_paths'] for q in bq)
    assert repo_identity(repo)==(revision,b'')

@pytest.mark.parametrize('variable',['semantic_corpus','semantic_diversity'])
def test_suite_policy_metrics_and_cache(dataset,tmp_path,variable):
    from agent_core.benchmark.experiment_v2 import run_suite
    from agent_core.benchmark.embedding_experiment import MeteredEmbeddingProvider
    from agent_core.benchmark.index_snapshot import load_or_build
    s=policy_spec(variable).model_copy(update={'case_ids':['CASE-021']})
    class Adapter:
        async def run(self,public,settings,ledger):
            chunks=[chunk('package-lock.json',i) for i in range(3)]+[chunk('src/a.ts',1),chunk('src/b.ts',1)]
            included,corpus=filter_corpus(chunks,settings.semantic_corpus)
            texts=[c.chunk_id for c in included]
            identity=index_identity(revision=public['base_commit_sha'],repository_name=public['repository_name'],config=s.embedding,chunks=included,texts=texts)
            p=MeteredEmbeddingProvider(Client(),s.embedding.model,ledger.embedding)
            _,cache=await load_or_build(tmp_path/'cache',identity,p,texts)
            p.phase='query';v=await p.embed(['query'])
            ranked=[NS(chunk=c,score=1.-i*.01) for i,c in enumerate(included)]
            hits=select_semantic_results(ranked,top_k=3,policy=settings.semantic_diversity)
            paths=list(dict.fromkeys(x.chunk.relative_path for x in hits))
            t={'task_id':'TASK-001','task_type':'investigation','queries':['query'],'candidate_count':len(paths),'selected_count':len(paths),'selected_files':[{'relative_path':x} for x in paths]}
            trace={'task_id':'TASK-001','task_type':'investigation','queries':[{'query':'query','returned_paths':[],'semantic_paths':paths,'semantic_chunks':[{'path':x.chunk.relative_path} for x in hits],'fused_paths':paths}],'candidate_paths':paths,'selected_paths':paths}
            return {'repository_revision':public['base_commit_sha'],'plan_sha256':digest(public),'effective_settings':settings.model_dump(),'retrieval_backend':'hybrid','embedding_calls':ledger.embedding.usage(ledger.cell_id)['calls'],'semantic_chunk_count':len(included),'index_cache':cache,'rerank_calls':0,'query_vector_sha256':digest(v),'semantic_corpus':corpus,'capture':{'task_retrievals':[t]},'query_trace':[trace]}
    report=asyncio.run(run_suite(dataset,s,{},Adapter(),tmp_path/'run'));summary=report['summary'];assert all(r['status']=='evaluated' for r in report['rows'])
    assert summary['comparisons'][0]['complete']
    a,b=(summary['groups'][x] for x in ('control','treatment'))
    assert a['diagnostics']['semantic_duplicate_chunk_hits']==2 and b['diagnostics']['semantic_duplicate_chunk_hits']==0
    assert a['semantic_corpus']['included_chunks_per_cell']==[5]
    if variable=='semantic_corpus':
        assert b['semantic_corpus']['excluded_chunks_per_cell']==[3] and b['diagnostics']['semantic_lockfile_chunk_hits']==0
        assert b['index_cache']['status_counts']=={'built':1}
    else:
        assert b['index_cache']['status_counts']=={'hit':1} and b['embedding_usage']['phases']['index_build']['calls']==0
