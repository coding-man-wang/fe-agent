import asyncio
import json
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace
import pytest
from agent_core.agentic_retrieval.closure import (Approval, HostOptions, RequiredEvidence, Decision, RoleReview,
    apply_review, bounded_review, guarded_surface, host_options, options_for, required_for, required_missing, review_investigation, review_test_surface, validate_host)
from agent_core.agentic_retrieval.necessity import NecessityPolicy, behavior_catalog
from agent_core.agentic_retrieval.relationship_contract import ContractRepairPlan
from agent_core.benchmark.agentic_quality_evaluator import read_jsonl,read_json,oracle_from_case
from agent_core.benchmark.closure_evaluator import evaluate_closure
from apps.agent_cli.benchmark_agentic_closure_v1_6_5 import check_closure_environment
from agent_core.llm.model import ChatResponse
from test_agentic_retrieval_v1_6_4_p2e import build_report, gate, CONTEXT, PATH, REV
from test_agentic_retrieval_v1_6_4_p2b import Surface, setup, run

POLICY=NecessityPolicy('1')
BEHAVIORS=behavior_catalog(CONTEXT)

def decision(**kw):
    return Decision(**{'path':PATH,'decision':'modify','ownership':'owner','scope':'in_scope','current':'page exists',
        'gap':'transition absent','unchanged':'owner bypassed','behavior_ids':['A01'],**kw})

def apply(report, decisions, policy=POLICY):
    return apply_review(report,RoleReview(decisions=decisions),behaviors=BEHAVIORS,policy=policy,validate=lambda raw:gate(report).validate(raw,[]))

def test_review_model_role_promotion_preserves_evidence_and_revalidates():
    a=build_report('dependency','old role'); before=a.model_dump_json()
    b=apply(a,[decision()]);assert b.observed_files[0].observed_role=='candidate_target'
    assert b.answers==a.answers and b.observed_files[0].citations==a.observed_files[0].citations
    assert a.model_dump_json()==before

@pytest.mark.parametrize('kw,reason',[
    ({'path':'src/other.ts'},'review_path_inventory_mismatch'),({'ownership':'supporting'},'modify_contract_invalid'),
    ({'scope':'protected'},'modify_contract_invalid'),({'gap':'not_applicable'},'modify_contract_invalid'),
    ({'unchanged':'not_applicable'},'modify_contract_invalid'),({'behavior_ids':[]},'modify_contract_invalid'),
    ({'behavior_ids':['A99']},'review_behavior_mismatch'),({'behavior_ids':['A01','A01']},'review_behavior_mismatch'),
    ({'decision':'unresolved'},'necessity_unresolved'),({'scope':'uncertain'},'necessity_unresolved'),
])
def test_block_invalid_decisions(kw,reason):
    with pytest.raises(ValueError,match=reason): apply(build_report('dependency'),[decision(**kw)])

def test_lightweight_supporting_file_reuse():
    d=Decision(path=PATH,decision='reuse',ownership='supporting',scope='in_scope',current='existing type sufficient')
    b=apply(build_report(),[d]); assert b.observed_files[0].observed_role=='dependency'

def test_protected_path_and_test_roles():
    with pytest.raises(ValueError,match='review_protection_mismatch'): apply(build_report(),[decision()],NecessityPolicy('1',(PATH,)))
    a=build_report('test','test assertion')
    assert apply(a,[])==a
    with pytest.raises(ValueError,match='protected_test_role'): apply(a,[],NecessityPolicy('1',(PATH,)))

@pytest.mark.parametrize('decisions',[[],[decision(),decision()]])
def test_incomplete_review_inventory(decisions):
    with pytest.raises(ValueError,match='inventory_mismatch'):apply(build_report(),decisions)

class FakeLLM:
    def __init__(self, response):self.response=response;self.calls=[]
    async def chat(self, request):self.calls.append(request);return self.response

def response(decisions=None,**kwargs):
    return ChatResponse(**{'content':RoleReview(decisions=decisions or [decision()]).model_dump_json(),'total_tokens':200,'response_status':'completed',**kwargs})

def test_actual_review_path_and_cost():
    a=build_report('dependency','legacy');llm=FakeLLM(response())
    b,audit=asyncio.run(review_investigation(llm=llm,report=a,context=CONTEXT,scope=gate(a).scope,required={},policy=POLICY,validate=lambda raw:gate(a).validate(raw,[])))
    assert b.observed_files[0].observed_role=='candidate_target' and audit['status']=='passed'
    assert audit['control']['targets']==[] and audit['treatment']['targets']==[PATH]
    assert audit['review_usage']['reported_tokens']==200 and len(llm.calls)==1 and llm.calls[0].tools is None
    assert llm.calls[0].max_output_tokens<=4096

@pytest.mark.parametrize('overrides,reason',[
    ({'content':'{"decisions":[{"path":"bad"}]}'},'review_schema_invalid'),({'total_tokens':None},'review_usage_unavailable_or_exceeded'),
    ({'total_tokens':12001},'review_usage_unavailable_or_exceeded'),({'response_status':'incomplete'},'review_incomplete_or_tools')])
def test_bounded_review_failure(overrides,reason):
    llm=FakeLLM(response(**overrides));out,audit=asyncio.run(bounded_review(llm,prompt='review',payload={},schema=RoleReview))
    assert out is None and audit['reason']==reason
    if reason=='review_schema_invalid': assert audit['validation_errors']

def test_no_paid_call_on_oversized_context_or_missing_evidence():
    llm=FakeLLM(response());out,audit=asyncio.run(bounded_review(llm,prompt='x',payload={'large':'a'*40000},schema=RoleReview))
    assert out is None and not llm.calls
    a=build_report('dependency');out,audit=asyncio.run(review_investigation(llm=llm,report=a,context=CONTEXT,scope=gate(a).scope,required={'C01':['src/missing.ts']},policy=POLICY,validate=lambda _:None))
    assert audit['reason']=='required_evidence_missing' and not llm.calls

def test_host_required_path_is_bound_to_actual_criterion():
    a=build_report();g=gate(a);opts=HostOptions(required_evidence=RequiredEvidence(revision=REV,tasks={'INV':{'C01':[PATH]}}))
    with host_options(opts):
        assert required_for(g.scope,g.catalog)=={'C01':[PATH]}
        assert required_missing(a,required_for(g.scope,g.catalog))==[]
    assert options_for(REV).required_evidence is None
    with host_options(HostOptions(required_evidence=RequiredEvidence(revision=REV,tasks={'INV':{'C99':[PATH]}}))):
        with pytest.raises(ValueError):required_for(g.scope,g.catalog)

@pytest.mark.parametrize('opts',[HostOptions(required_evidence=RequiredEvidence(revision='b'*40,tasks={})),HostOptions(approval=Approval(revision=REV,task_id='CHANGE',approved_write_paths=['../bad']))])
def test_invalid_host_options(opts):
    with pytest.raises(ValueError):validate_host(opts,REV)

def test_compact_repair_keeps_allowed_coordinates_without_necessity_text():
    a=build_report(reason='large unnecessary rationale '*30);plan=ContractRepairPlan(gate(a).scope,a,(PATH,))
    raw=json.loads(plan.payload(compact=True));legacy=plan.payload()
    assert len(plan.payload(compact=True))<len(legacy)
    assert 'rationale' not in raw['unlinked_roles'][0] and raw['allowed_citations']['C01'][0]['quote']=='const page = ref(1)'
    assert raw['criteria'][0]['criterion_id']=='C01'

@pytest.mark.parametrize('change,reason', [({'approval':None},'default_shadow'),({'revision':'b'*40},'approval_identity_mismatch'),
    ({'candidate':None},'candidate_unavailable'),({'candidate':Surface(implementation_targets=['b.ts'])},'write_boundary_changed'),
    ({'candidate':Surface(unresolved=['gap'])},'unresolved_or_disposition'),({'policy':NecessityPolicy('1',('a.ts',))},'write_paths_not_approved'),
    ({'test_review':{'status':'blocked'}},'test_obligations_not_ready')])
def test_guarded_fallback(change,reason):
    baseline=Surface();params=dict(baseline=baseline,candidate=Surface(),task_id='CHANGE',revision=REV,policy=POLICY,test_review={'status':'not_applicable'},approval=Approval(revision=REV,task_id='CHANGE',approved_write_paths=['a.ts']))
    params.update(change);selected,audit=guarded_surface(**params)
    assert selected is baseline and audit['reason']==reason and not audit['write_authorization_granted']

def test_guarded_only_live_matching_candidate_and_one_shot():
    shadow,args,_=setup();args['resolver'].result=Surface();report=run(shadow,args)
    candidate=shadow.take_candidate('CHANGE',report);assert candidate is not None and shadow.take_candidate('CHANGE',report) is None
    selected,audit=guarded_surface(baseline=args['baseline'],candidate=candidate,task_id='CHANGE',revision=REV,policy=POLICY,test_review={'status':'not_applicable'},approval=Approval(revision=REV,task_id='CHANGE',approved_write_paths=['a.ts']))
    assert selected is candidate and audit['selected']=='candidate' and not audit['write_authorization_granted']

def test_test_obligation_review_real_path_checks():
    from pydantic import BaseModel
    class Task(BaseModel):task_type:str='test';task_id:str='T'
    bundle=SimpleNamespace(task=Task(),requirement=SimpleNamespace(acceptance_criteria=['a behavior']))
    surface=Surface(implementation_targets=[],tests=['tests/a.ts'])
    def r(paths):return ChatResponse(content=json.dumps({'obligations':[{'behavior_id':'A01','status':'planned','paths':paths,'assertion':'assert state changes'}]}),total_tokens=200,response_status='completed')
    for paths,status in [(['tests/a.ts'],'passed'),(['tests/wrong.ts'],'blocked')]:
        audit=asyncio.run(review_test_surface(llm=FakeLLM(r(paths)),bundle=bundle,surface=surface,investigations=[]))
        assert audit['status']==status and audit['verified_behavior_coverage'] is None

def test_closure_evaluation_on_genuine_historical_pair_with_synthetic_review():
    root=Path(__file__).resolve().parents[1]/'examples/p2c';rows=read_jsonl(root/'CASE-006.actual.jsonl');c=rows[0]['artifact_pair']['candidate']
    after={'sha256':c['accepted_report_sha256'],'roles':c['roles'],'targets':c['candidate_targets']}
    rows[0]['closure_review']={'schema_version':1,'status':'passed','control':deepcopy(after),'treatment':after,'review_usage':{'called':True,'usage_complete':True,'reported_tokens':250,'elapsed_ms':100},'semantic_correctness_verified':False,'write_authorization_granted':False}
    quality=evaluate_closure(rows,oracle_from_case(read_json(root/'CASE-006.json')))
    assert quality['closure']['paired_count']==1 and quality['closure']['review_tokens_known']==250
    assert quality['closure']['role_recall_delta']==0
    rows[0]['closure_review']['treatment']['sha256']='bad'
    with pytest.raises(ValueError):evaluate_closure(rows,oracle_from_case(read_json(root/'CASE-006.json')))

def test_environment_guard():
    env={'FE_AGENT_V16_CLOSURE':'1','FE_AGENT_V16_NECESSITY':'1','FE_AGENT_V16_MODE':'shadow','FE_AGENT_V16_ARTIFACT_PAIR':'1','FE_AGENT_V16_SURFACE_SHADOW':'1'}
    assert check_closure_environment(env).enabled
    for k,v in [('FE_AGENT_V16_CLOSURE','0'),('FE_AGENT_V16_NECESSITY','compare'),('FE_AGENT_V16_MODE','active')]:
        with pytest.raises(ValueError):check_closure_environment({**env,k:v})
