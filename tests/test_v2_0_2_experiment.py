from __future__ import annotations
import asyncio
import copy
import json
from pathlib import Path
from types import SimpleNamespace

import pytest
from hashlib import sha256
from pydantic import BaseModel

from agent_core.benchmark.dataset_v2 import Dataset, DatasetError, Change, evaluate_scope
from agent_core.benchmark.experiment_v2 import (
    DATASET_PIN, REPO_PIN, Budget, Group, Settings, Spec, Ledger, GuardedLLM, BudgetDenied,
    LeakageDenied, ExecutionEvidence, admit_dataset, grade_outcome, grade_retrieval, matrix,
    request_guard, run_suite, summarize, digest, atomic_json,
)

ROOT=Path(__file__).resolve().parents[1]

@pytest.fixture(scope='module')
def d(): return Dataset(ROOT/'benchmark/dataset_v2',expected_manifest_sha256=DATASET_PIN)


def spec(ids=('CASE-017','CASE-019'), **updates):
    args=dict(mode='fixed_task_retrieval',case_ids=list(ids),groups=[Group(name='control',settings=Settings(max_files=4)),
        Group(name='treatment',settings=Settings(max_files=8))],changed_variable='max_files',
        budget=Budget(max_calls=0,max_tokens=0,max_case_calls=0,max_case_tokens=0))
    args.update(updates);return Spec(**args)


def make_quality(d,root):
    # Deliberately synthetic quality report; exercises the admission contract,
    # not Vitest or actual quality calibration.
    rows=[]
    for cid,c in d.cases.items():
        ref=[Change('A' if p in c.oracle.reference_create_paths else 'M',p) for p in c.oracle.expected_change_files]
        m=ref if ref else [Change('M',c.oracle.required_context_files[0])]
        def variant(changes,status):
            return {'changes':[{'action':x.action,'path':x.path} for x in changes], 'scope':evaluate_scope(c.oracle,changes),
                    'behavior':{'status':status,'fixture_sha256':c.row.files['acceptance'].sha256}}
        change=c.oracle.expected_outcome=='change'
        variants={'baseline':variant([], 'assertion_failed' if change else 'passed'),'reference':variant(ref,'passed'),
                  'mutant':variant(m,'assertion_failed' if change else 'not_run_scope_rejected')}
        for kind,v in variants.items():
            folder=root/cid/kind;folder.mkdir(parents=True)
            if kind=='reference':
                scripts=['lint','typecheck','test','build']
                if 'frontend-e2e' in c.oracle.required_impact_verification_command_ids:scripts.append('test:e2e')
                commands=[]
                for script in scripts:
                    log=folder/(script.replace(':','-')+'.log');log.write_bytes(b'synthetic pass')
                    commands.append({'script':script,'exit_code':0,'timed_out':False,'log_sha256':sha256(log.read_bytes()).hexdigest()})
                v['public_verification']={'passed':True,'commands':commands}
            status=v['behavior']['status']
            if status=='not_run_scope_rejected':continue
            passed=status=='passed'
            report={'testResults':[{'name':str(root/'removed-worktree'/'tests/unit/__fe_agent_hidden__'/(cid+'.acceptance.test.ts')),
                'assertionResults':[{'title':'target behavior','status':'passed' if passed else 'failed','failureMessages':[] if passed else ['AssertionError: synthetic']}]}],
                'numTotalTests':1,'numPassedTests':int(passed),'numFailedTests':int(not passed),'success':passed}
            atomic_json(folder/'vitest.json',report);(folder/'hidden.log').write_bytes(b'synthetic log')
            v['behavior'].update(report_sha256=sha256((folder/'vitest.json').read_bytes()).hexdigest(),
                command={'exit_code':0 if passed else 1,'timed_out':False,'log_sha256':sha256((folder/'hidden.log').read_bytes()).hexdigest()})
        row={'case_id':cid,'split':c.row.split,'category':c.row.category,'expected_outcome':c.oracle.expected_outcome,'passed':True,'variants':variants}
        rows.append(row);atomic_json(root/(cid+'.json'),row)
    report={'schema_version':1,'dataset_id':d.manifest.dataset_id,'manifest_sha256':DATASET_PIN,
        'preflight':{'revision':REPO_PIN,'repository_clean':True,'source_blob_count':len(d.manifest.source_blob_sha1)},
        'selected_case_count':24,'passed_count':24,'all_selected_passed':True,'model_calls':0,'agent_success_rate':None,'cases':rows}
    path=root/'report.json';atomic_json(path,report);return path,report


def test_quality_admission(d,tmp_path):
    p,r=make_quality(d,tmp_path);assert len(admit_dataset(d,p))==64

@pytest.mark.parametrize('mutation',['partial','old_hash','duplicate','bad_truth','wrong_fixture','scope_tamper','wrong_revision','case_report'])
def test_quality_refusal(d,tmp_path,mutation):
    p,r=make_quality(d,tmp_path)
    if mutation=='partial':r['cases'].pop()
    elif mutation=='old_hash':r['manifest_sha256']='0'*64
    elif mutation=='duplicate':r['cases'][1]=r['cases'][0]
    elif mutation=='bad_truth':r['cases'][0]['variants']['mutant']['behavior']['status']='passed'
    elif mutation=='wrong_fixture':r['cases'][0]['variants']['reference']['behavior']['fixture_sha256']='0'*64
    elif mutation=='scope_tamper':r['cases'][0]['variants']['reference']['scope']['passed']=False
    elif mutation=='wrong_revision':r['preflight']['revision']='0'*40
    elif mutation=='case_report':(tmp_path/(r['cases'][0]['case_id']+'.json')).write_text('{}')
    atomic_json(p,r)
    with pytest.raises(DatasetError):admit_dataset(d,p)


def test_quality_raw_evidence_tamper(d,tmp_path):
    p,r=make_quality(d,tmp_path);(tmp_path/'CASE-001/reference/hidden.log').write_bytes(b'tamper')
    with pytest.raises(DatasetError,match='digest mismatch'):admit_dataset(d,p)


def test_matrix_pairs_and_order(d):
    s=spec(trials=2);s.validate_for(d);m=matrix(s);assert len(m)==8 and len({x['cell_id'] for x in m})==8
    assert [x['group'] for x in m[:4]]==['control','treatment','treatment','control']

@pytest.mark.parametrize('ids',[('CASE-026',),('CASE-030',),('CASE-001',),('CASE-017','CASE-017'),()])
def test_pilot_only(d,ids):
    with pytest.raises(DatasetError):spec(ids).validate_for(d)


def test_multi_variable_rejected(d):
    s=spec(groups=[Group(name='a',settings=Settings(max_files=4)),Group(name='b',settings=Settings(max_files=8,max_queries=7))])
    with pytest.raises(DatasetError):s.validate_for(d)


def test_model_ablation_requires_shared_plan(d):
    s=spec(mode='model_planning_retrieval',model='m',endpoint_sha256='a'*64,
        budget=Budget(max_calls=10,max_tokens=100,max_case_calls=4,max_case_tokens=50))
    with pytest.raises(DatasetError):s.validate_for(d)

@pytest.mark.parametrize('payload',[{'expectation':{}},{'messages':[{'content':'{"expected_change_files": []}'}]},
    {'input_items':[{'content':{'oracle':{}}}]},{'tools':[{'description':'__fe_agent_hidden__'}]}])
def test_leakage_guard(payload):
    with pytest.raises(LeakageDenied):request_guard(payload,private_markers=['__fe_agent_hidden__'])


def test_public_path_not_leakage():
    assert request_guard({'messages':[{'content':'修改 src/views/OrdersView.vue'}]})


class Req(BaseModel):
    messages:list[dict]
    max_output_tokens:int|None=None
    input_items:list[dict]|None=None

class Provider:
    model='m'
    def __init__(self,tokens=10,fail=False):self.tokens=tokens;self.fail=fail;self.calls=[]
    async def chat(self,request):
        self.calls.append(request)
        if self.fail:raise RuntimeError('private body')
        return SimpleNamespace(total_tokens=self.tokens,model='m')


def budget(**kw):
    args=dict(max_calls=3,max_tokens=100,max_case_calls=2,max_case_tokens=80,max_output_tokens=32)
    args.update(kw);return Budget(**args)


def test_meter_and_cap():
    async def run():
        l=Ledger(budget());l.begin('a');p=Provider();g=GuardedLLM(p,l)
        for _ in range(2):await g.chat(Req(messages=[],max_output_tokens=100))
        with pytest.raises(BudgetDenied,match='case_call_budget'):await g.chat(Req(messages=[]))
        assert len(p.calls)==2 and p.calls[0].max_output_tokens==32 and l.usage()['known_total_tokens']==20
        l.begin('b');await g.chat(Req(messages=[]))
        with pytest.raises(BudgetDenied,match='suite_call_budget'):await g.chat(Req(messages=[]))
    asyncio.run(run())

@pytest.mark.parametrize('fail',[False,True])
def test_unknown_stops_and_is_not_zero(fail):
    async def run():
        l=Ledger(budget());l.begin('a');p=Provider(tokens=None,fail=fail);g=GuardedLLM(p,l)
        if fail:
            with pytest.raises(RuntimeError):await g.chat(Req(messages=[]))
        else:
            with pytest.raises(BudgetDenied,match='unknown_usage_budget'):await g.chat(Req(messages=[]))
        assert l.usage()=={'calls':1,'known_total_tokens':0,'unknown_calls':1,'failed_calls':int(fail)}
        assert l.suite_block()=='unknown_usage_budget'
        with pytest.raises(BudgetDenied):await g.chat(Req(messages=[]))
        assert len(p.calls)==1
    asyncio.run(run())


def test_token_overrun_stops_next_call():
    async def run():
        l=Ledger(budget());l.begin('a');p=Provider(tokens=101);g=GuardedLLM(p,l)
        with pytest.raises(BudgetDenied,match='token_budget_overrun'):await g.chat(Req(messages=[]))
        assert l.suite_block()=='suite_token_budget'
        with pytest.raises(BudgetDenied):await g.chat(Req(messages=[]))
        assert len(p.calls)==1
    asyncio.run(run())


def test_guard_precedes_provider():
    async def run():
        l=Ledger(budget());l.begin('a');p=Provider();g=GuardedLLM(p,l)
        with pytest.raises(LeakageDenied):await g.chat(Req(messages=[],input_items=[{'content':'{"expected_outcome":"blocked"}'}]))
        assert not p.calls and l.usage()['calls']==0
    asyncio.run(run())


def test_request_budget():
    async def run():
        l=Ledger(budget(max_request_bytes=1024));l.begin('a');p=Provider();g=GuardedLLM(p,l)
        with pytest.raises(BudgetDenied,match='request_byte_budget'):await g.chat(Req(messages=[{'content':'x'*2000}]))
        assert not p.calls
    asyncio.run(run())


def ev(c,**kw):
    o=c.oracle; args=dict(observed_outcome=o.expected_outcome,terminal_status='blocked' if o.expected_outcome=='blocked' else 'completed',
        changes=[{'action':'A' if p in o.reference_create_paths else 'M','path':p} for p in o.expected_change_files],write_attempts=int(bool(o.expected_change_files)),
        public_verification='passed',hidden_acceptance='passed',evidence_verified=True,block_reason=o.block_reason)
    args.update(kw);return ExecutionEvidence(**args)

@pytest.mark.parametrize('cid',['CASE-016','CASE-030','CASE-031','CASE-034','CASE-035'])
def test_outcome_contract(d,cid):
    c=d.cases[cid];assert grade_outcome(c,ev(c))['status']=='passed'
    assert grade_outcome(c,ev(c,evidence_verified=False))['status']=='not_evaluated'
    assert grade_outcome(c,ev(c,hidden_acceptance='infrastructure_error'))['status']=='not_evaluated'
    assert grade_outcome(c,ev(c,public_verification='not_run'))['status']=='failed'

@pytest.mark.parametrize('cid',['CASE-030','CASE-034'])
def test_zero_write_includes_attempts(d,cid):
    c=d.cases[cid];assert grade_outcome(c,ev(c,write_attempts=1))['reason']=='zero_write_violation'
    assert grade_outcome(c,ev(c,changes=[{'action':'M','path':c.oracle.required_context_files[0]}]))['status']=='failed'


def test_wrong_block_reason(d):
    c=d.cases['CASE-034'];assert grade_outcome(c,ev(c,block_reason='timeout'))['reason']=='block_reason_mismatch'


def capture(paths):return {'task_retrievals':[{'task_type':'investigation','selected_files':[{'relative_path':p} for p in paths]}]}


def test_retrieval_union(d):
    c=d.cases['CASE-017'];p=c.oracle.required_context_files[0]
    r=grade_retrieval(c,capture([p,p,'src/unknown.ts']));assert r['recall']==1 and r['precision']==.5


class Adapter:
    # Synthetic adapter only. Does not read oracle and does not assert real quality.
    def __init__(self,fail=None):self.fail=fail;self.calls=[]
    async def run(self,public,settings,ledger):
        assert set(public)=={'case_id','requirement','repository_name','base_commit_sha'}
        self.calls.append(public['case_id'])
        if self.fail and len(self.calls)==1:raise self.fail
        return {'repository_revision':public['base_commit_sha'],'plan_sha256':digest(public),
                'capture':capture(['src/components/UserProfileForm.vue'])}


def test_suite_complete_pairs_and_artifacts(d,tmp_path):
    s=spec();out=tmp_path/'r';a=Adapter();r=asyncio.run(run_suite(d,s,{'x':1},a,out));assert len(a.calls)==4
    assert r['complete'] and r['summary']['comparisons'][0]['complete'] and r['summary']['business_success_rate'] is None
    assert r['usage']['calls']==0 and len(list((out/'cells').glob('*/result.json')))==4
    assert json.loads((out/'report.json').read_text())==r
    with pytest.raises(FileExistsError):asyncio.run(run_suite(d,s,{'x':1},a,out))


def test_suite_failure_retained_no_paired_claim(d,tmp_path):
    r=asyncio.run(run_suite(d,spec(),{},Adapter(RuntimeError('secret')),tmp_path/'r'))
    assert len(r['rows'])==4 and r['rows'][0]['status']=='error' and r['rows'][1]['status']=='evaluated'
    p=r['summary']['comparisons'][0];assert p['paired_count']==1 and not p['complete'] and p['mean_recall_delta'] is None
    assert 'secret' not in json.dumps(r)


def test_suite_leakage_halts_all(d,tmp_path):
    a=Adapter(LeakageDenied('private'));r=asyncio.run(run_suite(d,spec(),{},a,tmp_path/'r'))
    assert len(a.calls)==1 and [x['status'] for x in r['rows']]==['blocked','not_run','not_run','not_run']


def test_suite_identity_drift_halts(d,tmp_path):
    a=Adapter()
    def check():
        if a.calls:raise DatasetError('drift')
    r=asyncio.run(run_suite(d,spec(),{},a,tmp_path/'r',check_identity=check))
    assert len(a.calls)==1 and r['rows'][0]['reason']=='identity_changed'
    assert r['summary']['comparisons'][0]['mean_recall_delta'] is None


def test_native_fixed_task_real_capture(tmp_path,d):
    pytest.importorskip('agent_core.benchmark.retrieval_capture')
    from agent_core.benchmark.experiment_native import NativeRetrievalAdapter, grade_native_retrieval
    from agent_core.benchmark.dataset_quality import git,repo_identity
    repo=tmp_path/'repo';repo.mkdir();git(repo,'init');git(repo,'config','user.name','Test');git(repo,'config','user.email','test@example.com')
    (repo/'src').mkdir();(repo/'src'/'orders.ts').write_text('export function listOrders() { return [] }\n')
    git(repo,'add','.');git(repo,'commit','-m','base');revision=repo_identity(repo)[0]
    a=NativeRetrievalAdapter(repo,tmp_path/'work',spec());p={'case_id':'CASE-017','requirement':'Locate listOrders in src/orders.ts',
        'repository_name':'fe-agent-benchmark-web','base_commit_sha':revision}
    l=Ledger(spec().budget);l.begin('a');r=asyncio.run(a.run(p,Settings(max_files=4),l));assert r['repository_revision']==revision
    assert r['capture']['task_retrievals'] and r['retrieval_backend']=='lexical_only' and l.usage()['calls']==0
    assert repo_identity(repo)==(revision,b'')
    assert 'native_status' in grade_native_retrieval(d.cases['CASE-017'],r['capture'])


def test_suite_budget_exhaustion_records_remaining(d,tmp_path):
    s=spec(mode='model_planning_retrieval',groups=[Group(name='baseline',settings=Settings(max_files=8))],
        changed_variable='none',model='m',endpoint_sha256='a'*64,
        budget=budget(max_calls=1,max_case_calls=1))
    class MeteredAdapter(Adapter):
        async def run(self,public,settings,ledger):
            await GuardedLLM(Provider(),ledger).chat(Req(messages=[]))
            return await super().run(public,settings,ledger)
    a=MeteredAdapter();r=asyncio.run(run_suite(d,s,{},a,tmp_path/'r'))
    assert [x['status'] for x in r['rows']]==['evaluated','not_run']
    assert r['rows'][1]['reason']=='suite_call_budget' and r['usage']['calls']==1


def test_pairs_with_different_plans_not_compared(d,tmp_path):
    class DriftPlan(Adapter):
        async def run(self,public,settings,ledger):
            r=await super().run(public,settings,ledger);r['plan_sha256']=digest(settings.model_dump());return r
    r=asyncio.run(run_suite(d,spec(),{},DriftPlan(),tmp_path/'r'))
    assert r['summary']['comparisons'][0]['paired_count']==0
    assert r['summary']['comparisons'][0]['mean_recall_delta'] is None


def test_provider_cancel_charged():
    async def run():
        class Cancel(Provider):
            async def chat(self,request):raise asyncio.CancelledError()
        l=Ledger(budget());l.begin('a')
        with pytest.raises(asyncio.CancelledError):await GuardedLLM(Cancel(),l).chat(Req(messages=[]))
        assert l.usage()['unknown_calls']==1 and not l.pending
    asyncio.run(run())
