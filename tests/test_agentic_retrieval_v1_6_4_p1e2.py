"""Final-only output expansion and readiness-only role diagnostics."""
import asyncio
import json
from types import SimpleNamespace

import pytest
from pydantic import ValidationError

from agent_core.agentic_retrieval.experiment_options import ExperimentOptions
from agent_core.agentic_retrieval.role_coverage import role_coverage
from agent_core.agentic_retrieval.contracts import Criterion, InvestigationScope
from agent_core.agentic_retrieval.catalog import CommittedCatalog
from agent_core.agentic_retrieval.evidence import CompletionGate, EvidenceWindow


def test_default_ceiling_preserves_frozen_reserve():
    assert ExperimentOptions().finalization_limit(8192, usage_complete=True) == 8192


@pytest.mark.parametrize('value', [True, 12289, 15, '12288', 12288.0])
def test_invalid_ceiling_rejected(value):
    with pytest.raises(ValidationError):
        ExperimentOptions(finalization_output_ceiling=value)


def test_ceiling_cannot_reduce_frozen_reserve():
    with pytest.raises(ValueError, match='below frozen reserve'):
        ExperimentOptions(finalization_output_ceiling=4096).finalization_limit(8192, usage_complete=True)


def test_ceiling_and_usage_guard():
    opt = ExperimentOptions(finalization_output_ceiling=12288)
    assert opt.finalization_limit(8192, usage_complete=True) == 12288
    assert opt.finalization_limit(8192, usage_complete=False) == 8192
    assert min(opt.finalization_limit(8192, usage_complete=True), 20571 - 11059) == 9512


@pytest.fixture
def accepted_report():
    catalog = CommittedCatalog('a'*40, {'src/a.ts': 'const a = 1\n', 'tests/a.test.ts': 'test("a", () => {})\n', 'src/b.ts': 'const b = 1\n'})
    scope = InvestigationScope(task_id='T1', objective='inspect', criteria=(Criterion(criterion_id='C01', question='a'),))
    seeds = tuple(EvidenceWindow.from_catalog(catalog, eid, path, 1, 1) for eid, path in [('S001','src/a.ts'), ('S002','tests/a.test.ts'), ('S003','src/b.ts')])
    refs = [{'evidence_id': eid, 'line': 1} for eid in ['S001','S002']]
    report = CompletionGate(scope, catalog, seeds, require_roles=True).validate(json.dumps({
        'task_id':'T1', 'summary':'summary', 'answers':[{'criterion_id':'C01','status':'resolved','claim':'model claim','citations':refs}],
        'observed_files':[{'relative_path':path,'observed_role':role,'rationale':'model rationale','confidence':.8,'criterion_ids':['C01'],'citations':[ref]}
                          for path,role,ref in zip(['src/a.ts','tests/a.test.ts'],['candidate_target','test'],refs)],
    }), [])
    return report, [w.path for w in seeds]


def test_role_coverage_accepted_report_only(accepted_report):
    report, paths = accepted_report
    out = role_coverage(report, paths)
    assert out['evidence_file_count'] == 3 and out['assessed_file_count'] == 2
    assert out['unassessed_evidence_paths'] == ['src/b.ts']
    assert out['test_role_paths'] == ['tests/a.test.ts']
    assert out['candidate_target_paths'] == ['src/a.ts']
    assert out['semantic_correctness_verified'] is False
    assert out['assessments'][0]['citations'] == [{'evidence_id':'S001','line':1,'end_line':None}]
    raw = json.dumps(out)
    for secret in ['const a = 1', 'model claim', 'model rationale', 'quote']:
        assert secret not in raw
    assert role_coverage(None, paths, include_rationale=True) is None


def test_role_rationale_explicit_opt_in(accepted_report):
    report, paths = accepted_report
    before = report.model_dump_json()
    out = role_coverage(report, paths, include_rationale=True)
    assert out['rationale_included'] and out['assessments'][0]['model_rationale'] == 'model rationale'
    assert 'const a = 1' not in json.dumps(out)
    assert report.model_dump_json() == before


def test_role_coverage_rejects_inconsistent_evidence_paths(accepted_report):
    report, _ = accepted_report
    with pytest.raises(ValueError, match='evidence-backed'):
        role_coverage(report, ['src/a.ts'])


def run_runtime(ceiling=None, *, total=40000, first_usage=20000, final_status='completed', final_usage=8000, require_usage=True, final_error=None, final_calls=False):
    from agent_core.agentic_retrieval.budget_runtime import BudgetedInvestigationRuntime
    from agent_core.agent.model import ToolCall
    from agent_core.llm.model import ChatResponse
    from agent_core.runtime.model import RuntimeConfig, Observation
    cfg = RuntimeConfig(max_steps=2,max_total_tokens=total,max_output_tokens=8192,max_parallel_tools=1,compact_evidence=True,force_finalization=True,require_reported_usage=require_usage)
    requests, validated = [], []
    class Dispatcher:
        config = cfg
        def schemas(self): return [{'name':'lookup','type':'function','parameters':{'type':'object','properties':{}}}]
        async def execute_batch(self,calls):
            return [Observation(call_id=c.id,tool_name=c.name,success=True,data={'status':'ok'}) for c in calls]
    class LLM:
        async def chat(self, request):
            requests.append(request)
            if len(requests)==1 and request.tools:
                return ChatResponse(content='',tool_calls=[ToolCall(id='c1',name='lookup',arguments={})],total_tokens=first_usage)
            if final_error:
                raise final_error
            return ChatResponse(content='report',total_tokens=final_usage,response_status=final_status,
                                incomplete_reason='max_output_tokens' if final_status=='incomplete' else None,
                                tool_calls=[ToolCall(id='bad',name='lookup',arguments={})] if final_calls else [])
    runtime = BudgetedInvestigationRuntime(llm=LLM(),dispatcher=Dispatcher(),config=cfg,
        final_validator=lambda text,obs: validated.append(text) or text,
        finalize_when=None,final_payload=lambda obs:'x'*1000,
        experiment_options=ExperimentOptions(finalization_output_ceiling=ceiling))
    result=asyncio.run(runtime.run(system_prompt='rules',user_input='x'*1000))
    return result,requests,validated


def test_expansion_changes_only_forced_final_request():
    old, old_requests, _ = run_runtime()
    new, requests, validated = run_runtime(12288)
    assert old.status == new.status == 'completed'
    assert old_requests[0] == requests[0] and requests[0].max_output_tokens == 2048
    assert old_requests[1].max_output_tokens == 8192 and requests[1].max_output_tokens == 12288
    assert requests[1].tools is None and validated == ['report']
    events = [e.data for e in new.trace if e.event=='llm_started']
    assert events[0]['finalization_reserve_tokens'] == [e.data for e in old.trace if e.event=='llm_started'][0]['finalization_reserve_tokens']
    assert events[-1]['finalization_output_expanded'] is True
    assert events[-1]['max_output_tokens'] + events[-1]['estimated_input_tokens'] <= events[-1]['remaining_tokens']


def test_expansion_respects_remaining_budget():
    result, requests, _ = run_runtime(12288,total=30000)
    assert result.status == 'completed'
    event = [e.data for e in result.trace if e.event=='llm_started'][-1]
    assert 8192 < requests[-1].max_output_tokens < 12288
    assert requests[-1].max_output_tokens == event['remaining_tokens'] - event['estimated_input_tokens']


def test_missing_prior_usage_disables_expansion():
    result,requests,_ = run_runtime(12288,first_usage=None,require_usage=False)
    assert not result.usage_complete and requests[-1].max_output_tokens == 8192


@pytest.mark.parametrize('kwargs, reason', [({'final_status':'incomplete'},'incomplete_model_response'),
    ({'final_usage':25000},'token_budget_exhausted'),({'final_calls':True},'tool_calls_during_finalization'),
    ({'final_usage':None,'require_usage':False},'token_usage_unavailable')])
def test_expansion_does_not_accept_invalid_final(kwargs, reason):
    result, requests, validated = run_runtime(12288,**kwargs)
    assert requests[-1].max_output_tokens == 12288
    assert result.status=='blocked' and result.reason==reason and not validated and result.final_output is None


def test_expanded_request_is_not_retried_after_unknown_usage():
    from agent_core.agent.errors import LLMError
    result, requests, validated = run_runtime(12288, final_error=LLMError('fixture failure',retryable=True))
    assert len(requests)==2 and requests[-1].max_output_tokens==12288
    assert result.status != 'completed' and not validated and not result.usage_complete


def test_new_budget_fields_projected():
    from agent_core.agentic_retrieval.diagnostics import runtime_diagnostics
    result, _, _ = run_runtime(12288)
    scope=InvestigationScope(task_id='T1',objective='inspect',criteria=(Criterion(criterion_id='C01',question='a'),))
    data=runtime_diagnostics(SimpleNamespace(scope=scope,runtime=result,validation_code=None))
    final=[e['data'] for e in data['events'] if e['event']=='llm_started'][-1]
    assert final['finalization_output_reserve']==8192 and final['finalization_output_ceiling']==12288
    assert final['finalization_output_expanded'] is True
