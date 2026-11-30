"""Replay budget controls, checked history projection and policy derivation.

No live model or real-project writes. Git fixtures use isolated temp repos.
"""
import asyncio
import json
import subprocess
from copy import deepcopy
from math import ceil
from types import SimpleNamespace as NS

import pytest
from pydantic import ValidationError

from agent_core.agentic_retrieval.experiment_options import ExperimentOptions
from agent_core.agentic_retrieval.context_projection import observation_metadata, projection_metrics
from agent_core.agentic_retrieval.catalog import CommittedCatalog, ReadPolicy, RetrievalBudget
from agent_core.agentic_retrieval.contracts import Criterion, InvestigationScope
from agent_core.agentic_retrieval.evidence import CompletionGate, EvidenceError, EvidenceWindow


@pytest.mark.parametrize('size,ratio', [(1,0), (40459,0), (40459,.2468), (35418,.4)])
def test_legacy_estimate_unchanged(size, ratio):
    assert ExperimentOptions().estimate(size, ratio) == ceil(size * max(.3, ratio * 1.12)) + 128


def test_calibrated_preserves_initial_floor_and_high_observation():
    options = ExperimentOptions(estimation_mode='calibrated')
    assert options.estimate(40000) == ExperimentOptions().estimate(40000)
    assert options.estimate(40000, .1) == 10128
    assert options.estimate(40000, .4) == ExperimentOptions().estimate(40000, .4)
    assert options.estimate(40459, 9184/37217) < ExperimentOptions().estimate(40459, 9184/37217)


@pytest.mark.parametrize('kwargs', [{'estimation_mode':'unsafe'}, {'final_reasoning_effort':'none'}, {'history_mode':'truncate'}, {'max_total_tokens':999999}])
def test_invalid_options_rejected(kwargs):
    with pytest.raises(ValidationError): ExperimentOptions(**kwargs)


def test_adaptive_output_floor():
    assert ExperimentOptions().minimum_exploration_output(2048) == 2048
    opt = ExperimentOptions(adaptive_exploration_output=True)
    assert opt.minimum_exploration_output(2048) == 512
    assert opt.minimum_exploration_output(128) == 128


def test_technical_spec_field_metrics_only():
    original = {'technical_spec': {'summary': 'sensitive summary', 'data_flow': ['private data flow']}}
    metrics = projection_metrics(original_context=original, projected_context=deepcopy(original), role_policy='', schema={}, mode='compact')
    fields = metrics['technical_spec_field_value_bytes']
    assert fields == {k:len(json.dumps(v, ensure_ascii=False, separators=(',',':')).encode()) for k,v in original['technical_spec'].items()}
    assert 'sensitive summary' not in json.dumps(metrics) and 'private data flow' not in json.dumps(metrics)
    assert metrics['task_context_value_bytes_before'] == metrics['task_context_value_bytes_after']


def test_observation_projection_only_removes_duplicate_source_fields():
    from agent_core.runtime.model import Observation
    obs = Observation(call_id='c1', tool_name='retrieve_evidence', success=True, evidence_id='E001', data={
        'status':'ok','candidates':[{'path':'src/a.ts','start_line':1,'end_line':2}],
        'evidence':{'lines':['source'], 'numbered_lines':[{'line':1,'content':'source'}],
                    'registered_evidence_id':'E001','next_line':2}})
    failed = Observation(call_id='c2', tool_name='read_file', success=False, error_code='invalid_arguments', data={'message':'correct range'})
    before = obs.model_dump(mode='json')
    items = observation_metadata([obs, failed])
    assert items[0]['data']['evidence'] == {'registered_evidence_id':'E001','next_line':2}
    assert items[0]['evidence_id'] == 'E001' and items[0]['data']['candidates'] == obs.data['candidates']
    assert items[1]['error_code'] == 'invalid_arguments' and items[1]['data'] == failed.data
    assert obs.model_dump(mode='json') == before


def answer(cid, eid):
    return {'criterion_id':cid,'status':'resolved','claim':'declared source','citations':[{'evidence_id':eid,'line':1}]}


def role(path, cid, eid):
    return {'relative_path':path,'observed_role':'dependency','rationale':'source role','confidence':.9,
            'criterion_ids':[cid],'citations':[{'evidence_id':eid,'line':1}]}


def test_gate_details_distinguish_own_file_and_answer_link():
    catalog = CommittedCatalog('a'*40, {'src/a.ts':'const a = 1\n', 'src/b.ts':'const b = 2\n'})
    scope = InvestigationScope(task_id='T1',objective='source',criteria=(Criterion(criterion_id='C01',question='a'),Criterion(criterion_id='C02',question='b')))
    seeds = tuple(EvidenceWindow.from_catalog(catalog, eid, path, 1, 1) for eid,path in [('S001','src/a.ts'),('S002','src/b.ts')])
    gate = CompletionGate(scope,catalog,seeds,require_roles=True)
    base = {'task_id':'T1','summary':'source','answers':[answer('C01','S001'),answer('C02','S002')]}
    for assessment, check, ids in [(role('src/a.ts','C01','S002'),'own_file',['S002']), (role('src/a.ts','C02','S001'),'answer_link',['S001'])]:
        with pytest.raises(EvidenceError) as err:
            gate.validate(json.dumps({**base,'observed_files':[assessment]}), [])
        assert err.value.code == 'invalid_role_evidence'
        assert err.value.repair_feedback is None
        assert err.value.diagnostic_details == {'check':check,'path':'src/a.ts','criterion_ids':assessment['criterion_ids'],'citation_ids':ids}
    valid = gate.validate(json.dumps({**base,'observed_files':[role('src/a.ts','C01','S001'),role('src/b.ts','C02','S002')]}), [])
    assert len(valid.answers)==2


class FakeLLM:
    def __init__(self, replies=()):
        self.replies=iter(replies)
        self.requests=[]
        self.model='fixture-model'
        self.base_url='https://example.invalid'
    async def chat(self, request):
        self.requests.append(request.model_copy(deep=True))
        return next(self.replies)


def runtime_test(options, *, max_steps=3, total=6000, reported=2000, history_payload=None):
    from agent_core.agent.model import ToolCall
    from agent_core.llm.model import ChatResponse
    from agent_core.runtime.model import RuntimeConfig, Observation
    from agent_core.agentic_retrieval.budget_runtime import BudgetedInvestigationRuntime
    cfg = RuntimeConfig(max_steps=max_steps,max_total_tokens=total,max_output_tokens=2048,max_parallel_tools=1,compact_evidence=True,force_finalization=True)
    class Dispatcher:
        config = cfg
        def schemas(self): return [{'name':'lookup','type':'function','parameters':{'type':'object','properties':{}}}]
        async def execute_batch(self,calls):
            return [Observation(call_id=c.id,tool_name=c.name,success=True,data={'status':'ok'}) for c in calls]
    llm = FakeLLM([ChatResponse(content='', tool_calls=[ToolCall(id='c1',name='lookup',arguments={})], total_tokens=reported,prompt_tokens=300,completion_tokens=reported-300),
                   ChatResponse(content='report',total_tokens=800,prompt_tokens=500,completion_tokens=300)])
    runtime = BudgetedInvestigationRuntime(llm=llm,dispatcher=Dispatcher(),config=cfg,final_validator=lambda text,obs:text,
        finalize_when=None,final_payload=lambda obs:'x'*1000,experiment_options=options,history_payload=history_payload)
    result = asyncio.run(runtime.run(system_prompt='rules',user_input='x'*1000))
    return result,llm


def test_reasoning_effort_only_changes_forced_finalization():
    result,llm = runtime_test(ExperimentOptions(final_reasoning_effort='low'), max_steps=2)
    assert result.status=='completed' and result.reported_tokens==2800
    assert len(llm.requests)==2 and llm.requests[0].reasoning_effort is None
    assert llm.requests[1].reasoning_effort=='low' and llm.requests[1].tools is None
    started=[e.data for e in result.trace if e.event=='llm_started']
    assert [e['reasoning_effort'] for e in started]==[None,'low']


def test_adaptive_exploration_preserves_final_reserve():
    default,llm = runtime_test(ExperimentOptions())
    adaptive,other = runtime_test(ExperimentOptions(adaptive_exploration_output=True))
    assert default.status==adaptive.status=='completed'
    assert llm.requests[1].tools is None and other.requests[1].tools
    assert 512 <= other.requests[1].max_output_tokens < 2048
    event=next(e.data for e in adaptive.trace if e.event=='llm_started' and e.step==2)
    assert event['estimated_input_tokens']+event['max_output_tokens']+event['finalization_reserve_tokens'] <= event['remaining_tokens']
    assert adaptive.reported_tokens==2800 and adaptive.tool_calls==1


def test_actual_usage_overrun_blocks_before_dispatch():
    result,llm = runtime_test(ExperimentOptions(estimation_mode='calibrated',adaptive_exploration_output=True), reported=6001)
    assert result.reason=='token_budget_exhausted' and result.status=='blocked'
    assert result.tool_calls==0 and len(llm.requests)==1


def test_calibration_is_used_only_after_usage_observation():
    result,_ = runtime_test(ExperimentOptions(estimation_mode='calibrated',adaptive_exploration_output=True))
    started=[e.data for e in result.trace if e.event=='llm_started']
    assert started[0]['estimated_input_tokens']==ExperimentOptions().estimate(started[0]['input_bytes'])
    assert started[1]['observed_token_byte_ratio']>0
    assert started[1]['estimated_input_tokens']==ExperimentOptions(estimation_mode='calibrated').estimate(started[1]['input_bytes'],started[1]['observed_token_byte_ratio'])


@pytest.fixture
def frozen_fixture(tmp_path):
    from agent_core.agentic_retrieval import frozen_input as f
    from agent_core.agentic_retrieval.ablation import AblationPlan
    repo=tmp_path/'repo'; repo.mkdir()
    def git(*args): subprocess.run(['git','-C',str(repo),*args],check=True,capture_output=True)
    git('init','-q'); git('config','user.name','fixture'); git('config','user.email','fixture@example.invalid'); git('config','core.autocrlf','false')
    paths=('src/a.ts','src/b.ts','src/c.ts')
    for path,content in {**{p:'export const n = 1\n' for p in paths},'package.json':'{"scripts":{"test":"vitest run"}}\n','vitest.config.ts':'export default {}\n','.env':'SECRET=hidden\n'}.items():
        file=repo/path; file.parent.mkdir(exist_ok=True); file.write_text(content,encoding='utf-8',newline='\n')
    git('add','.'); git('commit','-qm','fixture')
    policy=ReadPolicy(allowed_prefixes=('src',)); budget=RetrievalBudget()
    catalog=CommittedCatalog.from_git(repo,policy,budget)
    scope=InvestigationScope(task_id='T1',objective='source',criteria=(Criterion(criterion_id='C01',question='source'),))
    snapshot=tmp_path/'original.json'
    llm=FakeLLM()
    f.capture(path=snapshot,repo=repo,catalog=catalog,scope=scope,initial_paths=paths,seed_ranges={p:[(1,1)] for p in paths},model_context={'technical_spec':{'summary':'keep'}},role_policy='roles',policy=policy,budget=budget,config=None,aliases=None,llm=llm,plan=AblationPlan('T1',(paths[1],),(paths[0],)))
    frozen,digest=f.load_snapshot(snapshot,repo=repo)
    return NS(f=f,repo=repo,git=git,policy=policy,snapshot=snapshot,frozen=frozen,digest=digest,llm=llm,output=tmp_path/'derived.json')


def test_derive_snapshot_preserves_original_and_seed_contract(frozen_fixture):
    x=frozen_fixture; original=x.snapshot.read_bytes()
    metadata=x.f.derive_snapshot(x.snapshot,x.output,repo=x.repo,policy=x.policy,extra_files=('package.json','vitest.config.ts'))
    new,digest=x.f.load_snapshot(x.output,repo=x.repo)
    assert x.snapshot.read_bytes()==original and metadata['parent_sha256']==x.digest
    assert digest!=x.digest and metadata['snapshot_sha256']==digest
    assert new.policy.allowed_prefixes==x.policy.allowed_prefixes and new.policy.allowed_paths==('package.json','vitest.config.ts')
    assert new.model_dump(exclude={'policy','catalog_digests'})==x.frozen.model_dump(exclude={'policy','catalog_digests'})
    assert set(new.catalog_digests)==set(x.frozen.catalog_digests)|{'package.json','vitest.config.ts'}
    assert not x.llm.requests
    with pytest.raises(FileExistsError): x.f.derive_snapshot(x.snapshot,x.output,repo=x.repo,policy=x.policy,extra_files=('package.json',))


@pytest.mark.parametrize('paths',[(),('package.json','package.json'),('src/a.ts',),('.env',),('missing.json',),('../package.json',)])
def test_derivation_rejects_unapproved_invalid_or_missing_paths(frozen_fixture,paths):
    x=frozen_fixture
    with pytest.raises(ValueError): x.f.derive_snapshot(x.snapshot,x.output,repo=x.repo,policy=x.policy,extra_files=paths)
    assert not x.output.exists()


def test_derivation_requires_original_policy_and_clean_revision(frozen_fixture):
    x=frozen_fixture
    with pytest.raises(ValueError,match='base policy'):
        x.f.derive_snapshot(x.snapshot,x.output,repo=x.repo,policy=ReadPolicy(allowed_paths=('src/a.ts',)),extra_files=('package.json',))
    with pytest.raises(ValueError,match='outside'):
        x.f.derive_snapshot(x.snapshot,x.repo/'derived.json',repo=x.repo,policy=x.policy,extra_files=('package.json',))
    (x.repo/'package.json').write_text('{}')
    with pytest.raises(ValueError,match='not clean'):
        x.f.derive_snapshot(x.snapshot,x.output,repo=x.repo,policy=x.policy,extra_files=('package.json',))
    assert not x.output.exists()


def test_real_controller_projected_history_preserves_ledger_and_revalidates(frozen_fixture,monkeypatch):
    from agent_core.agent.model import ToolCall
    from agent_core.llm.model import ChatResponse
    from agent_core.agentic_retrieval.retrieval import Candidate
    x=frozen_fixture
    class Backend:
        def __init__(self,catalog,root,budget,aliases=None):
            self.catalog=catalog; self.budget=budget; self.semantic=None; self.diagnostics=[]
        async def prepare_semantic(self,provider): assert provider is None
        def reset_runtime_caches(self): self.diagnostics.clear()
        async def find(self,gap): return [Candidate(path='src/b.ts',line=1,end_line=1,channel='path')]
    monkeypatch.setattr(x.f,'RetrievalBackend',Backend)
    # D2 retains only src/a.ts; b.ts must be recovered and cited using E001.
    args={'criterion_id':'C01','query':'src/b.ts','strategy':'path','read_if_unique':True}
    call=ToolCall(id='c1',name='retrieve_evidence',arguments=args)
    response=ChatResponse(content='',tool_calls=[call],total_tokens=200,prompt_tokens=100,completion_tokens=100,
        output_items=[{'type':'reasoning','summary':[{'type':'summary_text','text':'long provider history '*400}]},
                      {'type':'function_call','name':call.name,'call_id':call.id,'arguments':json.dumps(args)}])
    report={'task_id':'T1','summary':'source','answers':[{'criterion_id':'C01','status':'resolved','claim':'sources','citations':[{'evidence_id':'S001','line':1},{'evidence_id':'E001','line':1}]}],
            'observed_files':[role('src/a.ts','C01','S001'),role('src/b.ts','C01','E001')]}
    llm=FakeLLM([response,ChatResponse(content=json.dumps(report),total_tokens=300,prompt_tokens=200,completion_tokens=100)])
    options=ExperimentOptions(history_mode='projected',estimation_mode='calibrated',adaptive_exploration_output=True)
    rows=asyncio.run(x.f.replay(x.frozen,repo=x.repo,policy=x.policy,llm=llm,groups=('D2',),context_mode='compact',experiment_options=options))
    row=rows[0]
    assert row['artifact_ready'] and row['roles']=={'src/a.ts':'dependency','src/b.ts':'dependency'} and row['criteria_resolved']==1, row
    assert row['experiment_options']==options.model_dump(mode='json') and row['comparison_digest']==x.digest
    assert row['reported_tokens']==500 and row['tool_calls']==1 and row['removed_file_recovery']==.5
    request=llm.requests[1]
    assert len(request.input_items)==2 and request.tools
    data=json.loads(request.input_items[1]['content'])
    assert [w['evidence_id'] for w in data['seed_evidence']]==['S001','E001']
    assert data['scope']==x.frozen.scope.model_dump(mode='json') and data['admitted_paths']==['src/a.ts','src/b.ts']
    assert data['tool_results'][0]['evidence_id']=='E001' and 'numbered_lines' not in data['tool_results'][0]['data']['evidence']
    assert any(e['event']=='history_projection' and e['data']['applied'] for e in row['runtime_diagnostics']['events'])


def test_projected_history_rejects_reasoning_replay_before_model(frozen_fixture):
    x=frozen_fixture
    frozen=x.frozen.model_copy(update={'config':x.frozen.config.model_copy(update={'replay_reasoning':True})})
    with pytest.raises(ValueError,match='reasoning replay'):
        asyncio.run(x.f.replay(frozen,repo=x.repo,policy=x.policy,llm=x.llm,experiment_options=ExperimentOptions(history_mode='projected')))
    assert not x.llm.requests


def test_adaptive_output_still_forces_final_when_minimum_cannot_fit():
    result,llm=runtime_test(ExperimentOptions(adaptive_exploration_output=True),reported=3000)
    assert result.status=='completed' and llm.requests[1].tools is None
    assert any(e.event=='finalization_started' and e.data['reason']=='finalization_token_reserve' for e in result.trace)


def test_provider_rejection_does_not_silently_downgrade():
    from agent_core.agent.errors import LLMError
    from agent_core.runtime.model import RuntimeConfig
    from agent_core.agentic_retrieval.budget_runtime import BudgetedInvestigationRuntime
    from agent_core.agentic_retrieval.diagnostics import runtime_diagnostics
    cfg=RuntimeConfig(max_steps=1)
    class Dispatcher:
        config=cfg
        def schemas(self): return []
    class LLM:
        requests=[]
        async def chat(self,request):
            self.requests.append(request)
            raise LLMError('provider secret message',retryable=False,status_code=400)
    llm=LLM()
    runtime=BudgetedInvestigationRuntime(llm=llm,dispatcher=Dispatcher(),config=cfg,final_validator=lambda text,obs:text,
        finalize_when=None,final_payload=lambda obs:'x',experiment_options=ExperimentOptions(final_reasoning_effort='low'))
    result=asyncio.run(runtime.run(system_prompt='rules',user_input='x'))
    assert result.status=='failed' and result.reason=='runtime_error' and len(llm.requests)==1
    assert llm.requests[0].reasoning_effort=='low'
    trace=runtime_diagnostics(NS(runtime=result,scope=NS(criteria=[]),validation_code=None))
    assert any(e['event']=='runtime_error' and e['data']=={'error_type':'LLMError','status_code':400} for e in trace['events'])
    assert 'provider secret message' not in json.dumps(trace)


def test_technical_spec_unknown_keys_do_not_leak_in_metrics():
    context={'technical_spec':{'summary':'hello','private dynamic field':'secret'}}
    metrics=projection_metrics(original_context=context,projected_context=context,role_policy='',schema={},mode='compact')
    assert metrics['technical_spec_field_value_bytes']=={'summary':7}
    assert metrics['technical_spec_other_field_value_bytes']==8
    assert 'private dynamic field' not in json.dumps(metrics) and 'secret' not in json.dumps(metrics)


def test_history_keeps_provider_chain_if_projection_is_larger():
    result,llm=runtime_test(ExperimentOptions(history_mode='projected',adaptive_exploration_output=True),history_payload=lambda obs,feedback:'larger '*10000)
    assert result.status=='completed' and len(llm.requests[1].input_items)>2
    event=next(e.data for e in result.trace if e.event=='history_projection')
    assert not event['applied'] and event['after_bytes']>event['before_bytes']
    assert result.tool_calls==1 and result.reported_tokens==2800


def test_derive_cli_needs_no_model_credentials(frozen_fixture,monkeypatch,capsys):
    import sys
    from apps.agent_cli import replay_investigation_v1_6 as cli
    x=frozen_fixture
    for key in ('LLM_MODEL_ID','LLM_API_KEY','LLM_BASE_URL'):
        monkeypatch.delenv(key,raising=False)
    monkeypatch.setattr(sys,'argv',['replay','--repo',str(x.repo),'--snapshot',str(x.snapshot),
                                  '--output',str(x.output),'--allow-prefix','src','--derive-add-file','package.json'])
    assert asyncio.run(cli.main())==0
    new,digest=x.f.load_snapshot(x.output,repo=x.repo)
    assert new.policy.allowed_paths==('package.json',) and digest!=x.digest
    assert x.digest in capsys.readouterr().out
