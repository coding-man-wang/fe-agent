import asyncio
from copy import deepcopy
import json
import hashlib
from pathlib import Path
from types import SimpleNamespace

import pytest

from agent_core.agentic_retrieval.catalog import CommittedCatalog
from agent_core.agentic_retrieval.context_projection import COMPACT_ROLE_POLICY
from agent_core.agentic_retrieval.contracts import InvestigationReport, InvestigationScope, Criterion
from agent_core.agentic_retrieval.evidence import CompletionGate, EvidenceWindow, EvidenceError
from agent_core.agentic_retrieval.necessity import NecessityPolicy, behavior_catalog, review_report, run_experiment
from agent_core.benchmark.agentic_quality_evaluator import QualityInputError, oracle_from_case, read_json, read_jsonl
from agent_core.benchmark.necessity_evaluator import evaluate_necessity
from apps.agent_cli.benchmark_necessity_shadow_v1_6 import check_environment, write_inventory
from apps.agent_cli.evaluate_necessity_v1_6 import main

PATH = 'src/state.ts'
REV = 'a'*40
CONTEXT = {'requirement': {'goals':['support new transition'], 'acceptance_criteria':['changing option resets page'],
                           'non_goals':['do not modify filter']}, 'task':{'task_id':'INV'}}


def rationale(**changes):
    return json.dumps({'ownership':'owner','current':'state and page exist, no coordinating action',
        'behavior_ids':['A01'],'gap':'missing atomic state transition','unchanged':'cannot preserve encapsulation',
        'decision':'modify','scope':'in_scope', **changes})


def build_report(role='candidate_target', reason=None, path=PATH):
    quote='const page = ref(1)'
    citation={'evidence_id':'S001','path':path,'line':1,'quote':quote}
    data={'task_id':'INV','summary':'state investigation','answers':[{'criterion_id':'C01','status':'resolved',
          'claim':'state owner exists','citations':[citation]}], 'observed_files':[{'relative_path':path,
          'observed_role':role,'rationale':reason if reason is not None else rationale(),
          'confidence':0.9,'criterion_ids':['C01'],'citations':[citation]}]}
    return InvestigationReport.model_validate(data)


def gate(report):
    catalog=CommittedCatalog(REV,{report.observed_files[0].relative_path:'const page = ref(1)\n'})
    seed=EvidenceWindow.from_catalog(catalog,'S001',report.observed_files[0].relative_path,1,1)
    scope=InvestigationScope(task_id='INV',objective='investigate',criteria=(Criterion(criterion_id='C01',question='owner?'),))
    return CompletionGate(scope,catalog,(seed,),require_roles=True)


def review(report, policy=NecessityPolicy('1')):
    accepted=gate(report).validate(report.model_dump_json(),[])
    return review_report(accepted,behaviors=behavior_catalog(CONTEXT),policy=policy)


def test_real_completion_gate_and_necessity_preserve_report():
    report=build_report(); before=report.model_dump_json()
    result=review(report)
    assert result['status']=='passed' and result['issues']==[]
    assert result['assessments'][0]['citations']==[{'evidence_id':'S001','line':1,'end_line':1}]
    assert result['write_authorization_granted'] is False
    assert report.model_dump_json()==before


def test_original_gate_still_blocks_forged_citation():
    report=build_report(); value=report.model_dump(mode='json')
    value['observed_files'][0]['citations'][0]['quote']='not source'
    with pytest.raises(EvidenceError):
        gate(report).validate(json.dumps(value),[])


@pytest.mark.parametrize('role,reason,code',[
    ('candidate_target','not json','invalid_necessity_contract'),
    ('dependency',rationale(),'necessity_role_mismatch'),
    ('candidate_target',rationale(ownership='supporting'),'necessity_owner_or_scope_mismatch'),
    ('candidate_target',rationale(scope='protected'),'necessity_owner_or_scope_mismatch'),
    ('candidate_target',rationale(scope='uncertain'),'necessity_owner_or_scope_mismatch'),
    ('candidate_target',rationale(behavior_ids=['A99']),'invalid_behavior_ids'),
    ('candidate_target',rationale(behavior_ids=['A01','A01']),'invalid_behavior_ids'),
    ('candidate_target',rationale(gap=' '),'invalid_necessity_contract'),
    ('candidate_target',rationale(extra='not allowed'),'invalid_necessity_contract'),
    ('unknown',rationale(decision='unresolved',ownership='unknown',scope='uncertain'),'necessity_unresolved'),
    ('reference',rationale(decision='reuse',ownership='unknown'),'necessity_reuse_uncertain'),
    ('candidate_target',rationale()[:-1]+',"scope":"in_scope"}','invalid_necessity_contract'),
])
def test_invalid_contract_blocks(role,reason,code):
    result=review(build_report(role,reason))
    assert result['status']=='blocked' and code in {x['code'] for x in result['issues']}


@pytest.mark.parametrize('role', ['dependency','reference'])
def test_valid_reuse_and_zero_targets(role):
    assert review(build_report(role,rationale(decision='reuse',gap='none',unchanged='behavior still satisfied')))['status']=='passed'


def test_test_role_keeps_old_contract():
    assert review(build_report('test','existing assertion evidence','tests/a.test.ts'))['status']=='passed'


def test_host_protection_segment_and_casefold():
    policy=NecessityPolicy('1',('src/state.ts','src/router'))
    assert policy.protected('SRC/state.ts') and policy.protected('src/router/index.ts')
    assert not policy.protected('src/router2/index.ts')
    assert review(build_report(),policy)['status']=='blocked'
    assert review(build_report('dependency',rationale(decision='reuse',scope='protected')),policy)['status']=='passed'
    assert review(build_report('test','test',PATH),policy)['status']=='blocked'


@pytest.mark.parametrize('change',[{'mode':'active'},{'mode':'off'},{'artifact_pair':False},{'shadow_surface':False},
                                    {'ablation':object()},{'frozen':True},{'semantic':True}])
def test_enabled_rejects_unsafe_modes(change):
    args={'mode':'shadow','artifact_pair':True,'shadow_surface':True,'ablation':None}; args.update(change)
    with pytest.raises(ValueError,match='lexical-only shadow'):
        NecessityPolicy('compare').validate_mode(**args)


@pytest.mark.parametrize('mode,paths',[('garbage',()),('1',('../bad',)),('1',('src/a','src/a')),('0',('src/a',))])
def test_bad_policy(mode,paths):
    with pytest.raises(ValueError): NecessityPolicy(mode,paths)


def test_treatment_context_no_mutation_and_no_oracle():
    context=deepcopy(CONTEXT)
    original=context.copy()
    text, payload, behaviors=NecessityPolicy('1').treatment(COMPACT_ROLE_POLICY,context,context_mode='compact')
    assert text.startswith(COMPACT_ROLE_POLICY) and 'P2e Modification Necessity' in text
    assert behaviors=={'A01':'changing option resets page','G01':'support new transition'}
    assert payload['necessity_behavior_catalog']==behaviors and context==original
    assert 'expectation' not in payload
    with pytest.raises(ValueError,match='empty'):
        behavior_catalog({'requirement':{}})


def result(report,run_id):
    return SimpleNamespace(report=report,validation_code=None,runtime=SimpleNamespace(run_id=run_id,status='completed',
        reason='model_finished',reported_tokens=100,usage_complete=True,steps=2,tool_calls=1),
        initial_paths=(PATH,),evidence_paths=(PATH,))


def invoke(mode='compare', bad_b=False, bad_a=False, revision=None):
    calls=[]
    async def run(text,context):
        calls.append((text,deepcopy(context)))
        # Mutating the A context cannot leak into B or original input.
        context['requirement']['goals'].append('mutated')
        treatment='P2e Modification Necessity' in text
        if not treatment and bad_a: raise RuntimeError('A unavailable')
        report=build_report(reason='bad' if bad_b else rationale()) if treatment else build_report('dependency','old rationale')
        return result(report,'B' if treatment else 'A')
    def accept(r): return gate(r.report).validate(r.report.model_dump_json(),[])
    context=deepcopy(CONTEXT)
    output=asyncio.run(run_experiment(policy=NecessityPolicy(mode),role_policy='old',context=context,context_mode='compact',
            run_variant=run,accept_report=accept,check_revision=revision or (lambda:None),input_sha256='b'*64))
    assert context==CONTEXT
    return output,calls


def test_same_input_ab():
    (b,report,audit),calls=invoke()
    assert len(calls)==2 and calls[0][0]=='old' and calls[0][1]['requirement']==calls[1][1]['requirement']
    assert report is not None and b.runtime.run_id=='B'
    assert audit['comparable'] and audit['target_diff']['added']==[PATH]
    assert audit['control']['candidate_targets']==[] and audit['treatment']['candidate_targets']==[PATH]
    assert audit['control']['reported_tokens']==audit['treatment']['reported_tokens']==100
    assert audit['consumed_artifact']=='baseline'


def test_invalid_treatment_never_falls_back_to_control():
    (_,report,audit),_=invoke(bad_b=True)
    assert report is None and audit['control']['artifact_ready']
    assert not audit['treatment']['artifact_ready'] and audit['treatment']['candidate_targets'] is None
    assert audit['treatment']['original_readiness_passed'] and audit['treatment']['accepted_report_sha256'] is None
    assert not audit['comparable'] and audit['target_diff'] is None


def test_control_failure_does_not_fake_comparison():
    (_,report,audit),_=invoke(bad_a=True)
    assert report is not None and not audit['comparable']
    assert audit['control']['error_type']=='RuntimeError'


def test_treatment_only_one_run():
    (_,report,audit),calls=invoke(mode='1')
    assert len(calls)==1 and report is not None and audit['control'] is None


def test_revision_failure_stops_before_b():
    checks=[]
    def check():
        checks.append(1)
        if len(checks)==2: raise ValueError('revision changed')
    with pytest.raises(ValueError,match='revision changed'): invoke(revision=check)


def test_fresh_only_environment():
    env={'FE_AGENT_V16_NECESSITY':'compare','FE_AGENT_V16_MODE':'shadow','FE_AGENT_V16_ARTIFACT_PAIR':'1','FE_AGENT_V16_SURFACE_SHADOW':'1'}
    assert check_environment(env).mode=='compare'
    with pytest.raises(ValueError): check_environment({**env,'FE_AGENT_V16_ABLATION_TASK':'TASK-001'})
    with pytest.raises(ValueError): check_environment({**env,'FE_AGENT_V16_MODE':'active'})


ROOT=Path(__file__).resolve().parents[1]/'examples/p2c'


@pytest.fixture
def offline_inputs():
    # Synthetic A/B audit on the genuine historical P2b rows; B fields are real
    # historical metadata, A is deliberately synthesized for schema regression.
    rows=read_jsonl(ROOT/'CASE-006.actual.jsonl'); row=rows[0]
    c=row['artifact_pair']['candidate']
    b={'run_id':c['candidate_run_id'],'runtime_status':'completed','validation_code':None,'artifact_ready':True,
       'initial_paths':row['initial_paths'],'evidence_paths':row['evidence_paths'],'roles':c['roles'],
       'candidate_targets':c['candidate_targets'],'accepted_report_sha256':c['accepted_report_sha256'],
       'reported_tokens':row['reported_tokens'],'usage_complete':True,'elapsed_ms':row['elapsed_ms']}
    a={**deepcopy(b),'run_id':'synthetic-control','accepted_report_sha256':'c'*64,'reported_tokens':100}
    row['necessity_mode']='compare';row['necessity']={'code':'necessity_experiment','schema_version':1,'mode':'compare',
         'scope':'investigation_only','input_sha256':'d'*64,'behavior_catalog_sha256':'e'*64,
         'control':a,'treatment':b,'review':{'status':'passed','issues':[], 'semantic_correctness_verified':False,'write_authorization_granted':False},
         'comparable':True,'target_diff':{'added':[],'removed':[],'shared':c['candidate_targets']},
         'consumed_artifact':'baseline','semantic_correctness_verified':False,'write_authorization_granted':False}
    return rows,oracle_from_case(read_json(ROOT/'CASE-006.json'))


def test_offline_audit_on_real_historical_shape(offline_inputs):
    rows,o=offline_inputs; quality=evaluate_necessity(rows,o); ab=quality['necessity_ab']
    assert quality['verdict']=='target_set_failed' and ab['paired_comparable_count']==1
    assert ab['control_paired_subset']['target_role_proxy']['recall']==0
    assert ab['target_role_proxy_recall_delta']==0 and ab['both_arms_cost']['known_tokens']==34235


@pytest.mark.parametrize('field,value',[('input_sha256','bad'),('comparable',False),('target_diff',None),('write_authorization_granted',True)])
def test_reject_bad_ab_metadata(offline_inputs,field,value):
    rows,o=offline_inputs;rows[0]['necessity'][field]=value
    with pytest.raises(QualityInputError): evaluate_necessity(rows,o)


def test_reject_treatment_projection_drift(offline_inputs):
    rows,o=offline_inputs;rows[0]['necessity']['treatment']['accepted_report_sha256']='f'*64
    with pytest.raises(QualityInputError,match='projection mismatch'): evaluate_necessity(rows,o)


def test_reject_mixed_or_old_report(offline_inputs):
    rows,o=offline_inputs;rows[0].pop('necessity_mode')
    with pytest.raises(QualityInputError,match='not a P2e run'): evaluate_necessity(rows,o)


def test_offline_cli_no_overwrite(offline_inputs,tmp_path):
    rows,_=offline_inputs; report=tmp_path/'ab.jsonl';report.write_text('\n'.join(json.dumps(r) for r in rows),encoding='utf-8')
    output=tmp_path/'out.json';args=['--report',str(report),'--case',str(ROOT/'CASE-006.json'),'--output',str(output)]
    assert main(args)==0 and json.loads(output.read_text())['necessity_ab']['paired_comparable_count']==1
    assert main(args)==1


def test_manifest_bound_to_fresh_report(tmp_path):
    p=tmp_path/'agentic-retrieval-v1_6.jsonl';p.write_text('{}\n')
    case=SimpleNamespace(case_id='CASE-006',base_commit_sha=REV)
    prepared=SimpleNamespace(baseline_run_id='run')
    baseline=SimpleNamespace(run_id='run',base_commit_sha=REV,task_plan=SimpleNamespace(tasks=[
        SimpleNamespace(task_id='INV',task_type='investigation'),SimpleNamespace(task_id='CODE',task_type='code_change'),
        SimpleNamespace(task_id='TEST',task_type='test')]))
    manifest=write_inventory(p,case=case,prepared=prepared,baseline=baseline)
    data=json.loads(manifest.read_text())
    assert data['report_sha256']==hashlib.sha256(p.read_bytes()).hexdigest()
    assert data['tasks']=={'INV':'investigation','CODE':'code_change','TEST':'test'}
    with pytest.raises(FileExistsError): write_inventory(p,case=case,prepared=prepared,baseline=baseline)
    with pytest.raises(ValueError,match='identity mismatch'):
        write_inventory(p,case=case,prepared=SimpleNamespace(baseline_run_id='other'),baseline=baseline)
