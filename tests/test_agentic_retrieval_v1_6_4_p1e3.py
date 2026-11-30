"""Contract repair is opt-in, scoped, evidence preserving and fail closed."""
import asyncio
import copy
import json

import pytest

from agent_core.agentic_retrieval.budget_runtime import BudgetedInvestigationRuntime
from agent_core.agentic_retrieval.catalog import CommittedCatalog
from agent_core.agentic_retrieval.contracts import Criterion, InvestigationScope
from agent_core.agentic_retrieval.evidence import CompletionGate, EvidenceError, EvidenceWindow
from agent_core.agentic_retrieval.experiment_options import ExperimentOptions
from agent_core.agentic_retrieval.relationship_contract import analyze_relationship
from agent_core.agent.model import ToolCall
from agent_core.llm.model import ChatResponse
from agent_core.runtime.model import RuntimeConfig


def fixture_data(ceiling=None):
    files = {'src/stores/users.ts': 'const page = 1\n',
             'src/components/UserTable.vue': '<table>users</table>\n',
             'src/other.ts': 'const other = 1\n'}
    catalog = CommittedCatalog('a'*40, files)
    seeds = tuple(EvidenceWindow.from_catalog(catalog, eid, path, 1, 1)
                  for eid, path in zip(['S001','S006','S007'], files))
    scope = InvestigationScope(task_id='TASK-001', objective='inspect users pagination',
                               criteria=(Criterion(criterion_id='C08',question='selection and paging behavior'),))
    gate = CompletionGate(scope,catalog,seeds,require_roles=True,candidate_target_ceiling=ceiling)
    def role(path, name, eid):
        return {'relative_path':path,'observed_role':name,'rationale':'observed responsibility',
                'confidence':.9,'criterion_ids':['C08'],'citations':[{'evidence_id':eid,'line':1}]}
    draft = {'task_id':'TASK-001','summary':'investigation','answers':[
        {'criterion_id':'C08','status':'resolved','claim':'Store owns paging',
         'citations':[{'evidence_id':'S001','line':1}]}],
        'observed_files':[role('src/stores/users.ts','candidate_target','S001'),
                          role('src/components/UserTable.vue','dependency','S006')]}
    patch = {'updates':[{'criterion_id':'C08','supplement':'Table renders users.',
                         'citations':[{'evidence_id':'S006','line':1}]}]}
    return gate,draft,patch,role


def failure(gate,draft):
    with pytest.raises(EvidenceError) as err:
        gate.validate(json.dumps(draft),[])
    return err.value


def test_d0_relationship_diagnostics_and_merge():
    gate,draft,patch,_ = fixture_data()
    err = failure(gate,draft)
    assert err.code=='invalid_role_evidence'
    assert err.diagnostic_details['check']=='answer_link'
    assert err.relationship_diagnostics==[{'path':'src/components/UserTable.vue','observed_role':'dependency',
        'claimed_criterion_ids':['C08'],'supported_criterion_ids':[],'unsupported_criterion_ids':['C08'],
        'citation_ids':['S006'],'accepted':False,'consumable':False}]
    plan=err.contract_repair_plan
    before=plan.report.model_dump_json()
    out=gate.validate(plan.merge(json.dumps(patch)),[])
    assert out.observed_files==plan.report.observed_files
    assert out.answers[0].citations[0]==plan.report.answers[0].citations[0]
    assert len(out.answers[0].citations)==2
    assert out.answers[0].claim.startswith(plan.report.answers[0].claim)
    assert plan.report.model_dump_json()==before
    assert 'const other' not in plan.payload()


@pytest.mark.parametrize('kind,code',[('forged','invalid_citation'),('wrong_file','invalid_role_evidence'),('ceiling','new_target_requires_approval'),('duplicate','duplicate_role_path'),('unknown_criterion','invalid_role_criterion')])
def test_later_hard_error_not_masked(kind,code):
    gate,draft,_,role=fixture_data(frozenset({'src/stores/users.ts'}))
    later=role('src/other.ts','dependency','S007')
    if kind=='forged': later['citations'][0]['evidence_id']='S999'
    if kind=='wrong_file': later['citations'][0]['evidence_id']='S001'
    if kind=='ceiling': later['observed_role']='candidate_target'
    if kind=='duplicate': later=copy.deepcopy(draft['observed_files'][0])
    if kind=='unknown_criterion': later['criterion_ids']=['C99']
    draft['observed_files'].append(later)
    err=failure(gate,draft)
    assert err.code==code and err.contract_repair_plan is None
    if kind=='wrong_file': assert err.diagnostic_details['check']=='own_file'


@pytest.mark.parametrize('kind',['unknown','other_ref','wrong_range','duplicate','empty','role_edit','too_long','repeat_ref'])
def test_patch_rejects_unauthorized_or_invalid_changes(kind):
    gate,draft,patch,_=fixture_data()
    plan=failure(gate,draft).contract_repair_plan
    u=patch['updates'][0]
    if kind=='unknown': u['criterion_id']='C99'
    if kind=='other_ref': u['citations'][0]['evidence_id']='S007'
    if kind=='wrong_range': u['citations'][0]['end_line']=2
    if kind=='duplicate': patch['updates'].append(copy.deepcopy(u))
    if kind=='empty': patch['updates']=[]
    if kind=='role_edit': patch['observed_files']=[]
    if kind=='too_long': u['supplement']='x'*601
    if kind=='repeat_ref': u['citations'].append(copy.deepcopy(u['citations'][0]))
    with pytest.raises(ValueError): plan.merge(json.dumps(patch))


def test_other_gaps_prevent_contract_repair():
    gate,draft,_,_=fixture_data()
    draft['answers'][0]['citations'].append({'evidence_id':'S007','line':1})
    assert failure(gate,draft).contract_repair_plan is None


def test_multiple_failures_all_require_revalidation():
    gate,draft,patch,role=fixture_data()
    draft['observed_files'].append(role('src/other.ts','dependency','S007'))
    err=failure(gate,draft)
    assert len(err.relationship_diagnostics)==2
    with pytest.raises(EvidenceError): gate.validate(err.contract_repair_plan.merge(json.dumps(patch)),[])


def test_existing_valid_link_unchanged():
    gate,draft,patch,_=fixture_data()
    draft['answers'][0]['citations'].extend(patch['updates'][0]['citations'])
    out=gate.validate(json.dumps(draft),[])
    assert len(out.observed_files)==2
    assert analyze_relationship(out.observed_files[1],{'C08':{'src/components/UserTable.vue'}})['supported_criterion_ids']==['C08']


def run_case(*,enabled=True,steps=2,total=40000,usage=1000,patch_usage=500,mode='valid'):
    gate,draft,patch,_=fixture_data()
    requests=[]
    config=RuntimeConfig(max_steps=steps,max_total_tokens=total,max_output_tokens=8192,require_reported_usage=False)
    class Dispatcher:
        def __init__(self): self.config=config
        def schemas(self): return []
        async def execute_batch(self,calls): raise AssertionError('must never dispatch')
    class LLM:
        async def chat(self,request):
            requests.append(request)
            if len(requests)==1:
                return ChatResponse(content=json.dumps(draft),total_tokens=usage,response_status='completed')
            if mode=='exception': raise RuntimeError('private error')
            content=json.dumps(patch if mode!='invalid' else {'updates':[]})
            calls=[ToolCall(id='bad',name='read_file',arguments={})] if mode=='tool' else []
            return ChatResponse(content=content,total_tokens=patch_usage,
                response_status='incomplete' if mode=='truncated' else 'completed',tool_calls=calls)
    rt=BudgetedInvestigationRuntime(llm=LLM(),dispatcher=Dispatcher(),config=config,final_validator=gate,
        finalize_when=None,final_payload=lambda _: 'original payload',experiment_options=ExperimentOptions(contract_repair=enabled))
    result=asyncio.run(rt.run(system_prompt='inspect',user_input='task'))
    return result,requests,gate


def test_runtime_one_tool_free_repair_and_full_gate():
    result,requests,gate=run_case()
    assert result.status=='completed' and result.steps==2 and result.llm_attempts==2
    assert result.reported_tokens==1500 and result.usage_complete and result.tool_calls==0
    assert requests[1].tools is None and requests[1].max_output_tokens<=2048
    assert result.candidate_output is None
    assert gate.validate(result.final_output,[])
    assert 'contract_repair_accepted' in [e.event for e in result.trace]


@pytest.mark.parametrize('kwargs,reason',[({'enabled':False},None),({'steps':1},'step_budget_exhausted'),({'usage':None},'usage_incomplete'),({'total':2000,'usage':1600},'token_budget_exhausted')])
def test_runtime_refuses_repair(kwargs,reason):
    result,requests,_=run_case(**kwargs)
    assert result.status=='blocked' and len(requests)==1 and result.final_output is None
    if reason: assert any(e.event=='contract_repair_skipped' and e.data['reason']==reason for e in result.trace)


@pytest.mark.parametrize('kwargs',[{'mode':'invalid'},{'mode':'truncated'},{'mode':'tool'},{'mode':'exception'},{'patch_usage':None},{'patch_usage':50000}])
def test_runtime_failed_repair_never_consumed_or_retried(kwargs):
    result,requests,_=run_case(**kwargs)
    assert result.status!='completed' and result.final_output is None and len(requests)==2 and result.tool_calls==0
    if kwargs.get('mode')=='exception' or kwargs.get('patch_usage','x') is None:
        assert not result.usage_complete


def test_diagnostics_keeps_failed_role_metadata_not_claims_or_source():
    from types import SimpleNamespace
    from agent_core.agentic_retrieval.diagnostics import runtime_diagnostics
    result,_,gate=run_case(enabled=False)
    diag=runtime_diagnostics(SimpleNamespace(scope=gate.scope,runtime=result,validation_code='invalid_role_evidence'))
    events=[e for e in diag['events'] if e['event']=='unvalidated_role_diagnostics']
    assert len(events)==1
    assert events[0]['data']['relationships'][0]['consumable'] is False
    assert events[0]['data']['relationships'][0]['observed_role']=='dependency'
    raw=json.dumps(diag)
    assert 'observed responsibility' not in raw and '<table>users</table>' not in raw and 'Store owns paging' not in raw


def test_repair_accepted_diagnostics_does_not_export_patch_text():
    from types import SimpleNamespace
    from agent_core.agentic_retrieval.diagnostics import runtime_diagnostics
    result,_,gate=run_case()
    diag=runtime_diagnostics(SimpleNamespace(scope=gate.scope,runtime=result,validation_code=None))
    assert any(e['event']=='contract_repair_accepted' for e in diag['events'])
    assert 'Table renders users.' not in json.dumps(diag)
    assert diag['unvalidated_draft_states']==[]
