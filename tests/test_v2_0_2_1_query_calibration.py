from __future__ import annotations
import asyncio
from pathlib import Path
from types import SimpleNamespace
import pytest
from agent_core.benchmark.query_calibration import extract_terms, positive_text, diagnose, TokenQueryBuilder
from agent_core.benchmark.dataset_v2 import Dataset, DatasetError
from agent_core.benchmark.experiment_v2 import DATASET_PIN, Settings, Group, Spec, Budget, Ledger, summarize

ROOT=Path(__file__).resolve().parents[1]

@pytest.fixture(scope='module')
def d():return Dataset(ROOT/'benchmark/dataset_v2',expected_manifest_sha256=DATASET_PIN)

@pytest.mark.parametrize('text,expected',[
    ('复用 useUserSearch 与 useDebouncedValue，不修改 Store/API/Mock。',['useUserSearch','useDebouncedValue']),
    ('修改 src/views/OrdersView.vue，使用 formatMoney(total:number)。',['src/views/OrdersView.vue','formatMoney','total']),
    ('更新 keyword、pageSize、email；不新增 axios 依赖。',['pageSize','keyword','email']),
    ('Remote getUser(id) 与 requestClient',['getUser','requestClient','Remote']),
    ('只有中文的业务需求。',[]),
    ('fooBar FOOBAR fooBar',['fooBar']),
])
def test_extract_public_terms(text,expected):
    assert [x for x,k in extract_terms(text)]==expected


def test_no_oracle_or_case_mapping(d):
    # Every token must be a verbatim substring of only the public requirement.
    for cid in d.manifest.pilot_case_ids:
        text=d.cases[cid].input.agent_input()['requirement']
        for term,_ in extract_terms(text):assert term in text


def test_prohibition_suffix():
    assert positive_text('增加 searchUsers，不修改 src/api/users.ts；禁止新增 axios。')==['增加 searchUsers']


def spec():
    return Spec(mode='fixed_task_retrieval',case_ids=['CASE-029'],groups=[Group(name='control',settings=Settings(max_files=8)),Group(name='treatment',settings=Settings(max_files=8,query_strategy='token_enhanced'))],changed_variable='query_strategy',budget=Budget(max_calls=0,max_tokens=0,max_case_calls=0,max_case_tokens=0))


def test_single_variable(d):
    s=spec();s.validate_for(d)
    a,b=[g.settings.model_dump() for g in s.groups]
    assert {k for k in a if a[k]!=b[k]}=={'query_strategy'}
    s=s.model_copy(update={'groups':[s.groups[0],Group(name='treatment',settings=Settings(max_files=4,query_strategy='token_enhanced'))]})
    with pytest.raises(DatasetError):s.validate_for(d)


def evidence(candidates,selected):
    q={'query':'test','scanned_files':10,'matched_files':len(candidates),'returned_paths':candidates}
    t={'task_id':'TASK-001','task_type':'investigation','queries':['test'],'candidate_count':len(candidates),'selected_count':len(selected),'selected_files':[{'relative_path':p} for p in selected]}
    r={'task_id':'TASK-001','task_type':'investigation','queries':[q],'candidate_paths':candidates,'selected_paths':selected,'skipped_by_budget':[],'skipped_non_indexable':[]}
    return {'task_retrievals':[t]},[r]

@pytest.mark.parametrize('candidate,selected,stage',[(0,0,'no_candidates'),(1,0,'candidate_recall_miss'),(2,1,'selection_miss'),(2,2,'required_covered')])
def test_stage_attribution(candidate,selected,stage):
    paths=['src/a.ts','src/b.ts'];c=SimpleNamespace(oracle=SimpleNamespace(required_context_files=paths))
    capture,trace=evidence(paths[:candidate],paths[:selected]);r=diagnose(c,capture,trace)
    assert r['failure_stage']==stage and r['candidate_recall']==candidate/2 and r['selected_recall']==selected/2
    assert r['missed_at_candidate']==paths[candidate:] and r['lost_at_selection']==paths[selected:candidate]


def test_trace_mismatch_rejected():
    c=SimpleNamespace(oracle=SimpleNamespace(required_context_files=['src/a.ts']))
    capture,trace=evidence(['src/a.ts'],['src/a.ts']);trace[0]['queries'][0]['query']='different'
    with pytest.raises(DatasetError,match='query order'):diagnose(c,capture,trace)


def test_zero_topk_is_uninformative():
    s=spec().model_copy(update={'changed_variable':'max_files','groups':[Group(name='control',settings=Settings(max_files=4)),Group(name='treatment',settings=Settings(max_files=8))]})
    rows=[{'case_id':'CASE-029','group':g.name,'trial':1,'status':'evaluated','retrieval':{'status':'failed','recall':0.,'precision':0.},'plan_sha256':'x','usage':{'known_total_tokens':0,'unknown_calls':0,'calls':0},'elapsed_seconds':1,'diagnostics':{'candidate_count':0,'failure_stage':'no_candidates','candidate_recall':0.,'query_count':1,'queries_with_hits':0}} for g in s.groups]
    r=summarize(s,rows,elapsed_seconds=2)
    assert r['comparisons'][0]['interpretation']=='uninformative_empty_candidate_pools'
    assert r['comparisons'][0]['complete']


def test_native_query_builder_budget_and_provenance():
    pytest.importorskip('agent_core.codebase.retrieval_query')
    from agent_core.codebase.retrieval_query import RetrievalQuery
    class Base:
        def build(self,**kwargs):return [RetrievalQuery(text='useUserSearch',sources=['task'],kinds=['text'],intents=['dependency_context']),RetrievalQuery(text='原始需求',sources=['raw_requirement'],kinds=['text'],intents=['implementation_location'])]
    r=TokenQueryBuilder(Base(),3).build(task=None,raw_requirement='复用 useUserSearch 与 useDebouncedValue')
    assert [x.text for x in r]==['useUserSearch','useDebouncedValue','原始需求']
    assert r[0].sources==['raw_requirement','task'] and 'dependency_context' in r[0].intents
    assert len(TokenQueryBuilder(Base(),1).build(task=None,raw_requirement='useUserSearch useDebouncedValue'))==1


def test_native_positive_control_and_symbol_ablation(tmp_path):
    pytest.importorskip('agent_core.benchmark.retrieval_capture')
    from agent_core.benchmark.dataset_quality import git,repo_identity
    from agent_core.benchmark.experiment_native import NativeRetrievalAdapter
    # Independent fixture; synthetic identifiers not taken from the benchmark oracle.
    repo=tmp_path/'repo';repo.mkdir();git(repo,'init');git(repo,'config','user.name','Test');git(repo,'config','user.email','test@example.com')
    (repo/'src').mkdir();target='src/example.ts';(repo/target).write_text('export function calculateWidget() { return 42 }\n',encoding='utf-8')
    git(repo,'add','.');git(repo,'commit','-m','base');revision=repo_identity(repo)[0]
    a=NativeRetrievalAdapter(repo,tmp_path/'work',spec());l=Ledger(spec().budget);l.begin('a')
    p={'case_id':'SYNTHETIC','requirement':'请复用 calculateWidget 实现业务逻辑。','repository_name':'fixture','base_commit_sha':revision}
    async def run():
        x=await a.run(p,Settings(max_files=8),l);y=await a.run(p,Settings(max_files=8,query_strategy='token_enhanced'),l);return x,y
    x,y=asyncio.run(run())
    assert x['sanity']['status']==y['sanity']['status']=='passed'
    assert x['plan_sha256']==y['plan_sha256']
    assert not x['capture']['task_retrievals'][0]['selected_files']
    assert target in [f['relative_path'] for f in y['capture']['task_retrievals'][0]['selected_files']]
    assert any(q['query']=='calculateWidget' and target in q['returned_paths'] for q in y['query_trace'][0]['queries'])
    assert l.usage()['calls']==0 and repo_identity(repo)==(revision,b'')


def test_cli_freezes_correct_comparison(d):
    from apps.agent_cli.experiment_v2_0_2 import make_spec
    args=SimpleNamespace(case_ids=None,mode='fixed_task_retrieval',comparison='query_strategy',trials=1)
    s=make_spec(args,d);s.validate_for(d)
    assert s.changed_variable=='query_strategy' and len(s.case_ids)==8
    assert [g.settings.max_files for g in s.groups]==[8,8]
    assert [g.settings.query_strategy for g in s.groups]==['legacy','token_enhanced']
    args.comparison='max_files';s=make_spec(args,d);s.validate_for(d)
    assert s.changed_variable=='max_files' and [g.settings.max_files for g in s.groups]==[4,8]
