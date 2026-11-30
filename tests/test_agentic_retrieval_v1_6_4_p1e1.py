"""P1e-1: closed-loop tool feedback, no automatic admission or gate relaxation."""
import asyncio
import json
import subprocess
from types import SimpleNamespace as NS

import pytest
from pydantic import BaseModel

from agent_core.agent.model import ToolCall
from agent_core.agentic_retrieval.budget_runtime import evidence_data, model_observation
from agent_core.agentic_retrieval.catalog import CommittedCatalog, ReadPolicy
from agent_core.agentic_retrieval.context_projection import observation_metadata
from agent_core.agentic_retrieval.contracts import Criterion, InvestigationScope, RetrievalBudget
from agent_core.agentic_retrieval.controller import AgenticRetrievalController, build_prompt, default_runtime_config
from agent_core.agentic_retrieval.diagnostics import runtime_diagnostics
from agent_core.agentic_retrieval.evidence import CompletionGate, EvidenceError, EvidenceLedger, EvidenceWindow
from agent_core.agentic_retrieval.experiment_options import ExperimentOptions
from agent_core.agentic_retrieval.retrieval import RetrievalBackend
from agent_core.agentic_retrieval.session import ProgressTracker, ReadWindowArgs, RetrievalSession, tool_registry
from agent_core.llm.model import ChatResponse
from agent_core.runtime.dispatcher import ToolDispatcher
from agent_core.runtime.model import RuntimeConfig
from agent_core.runtime.read_feedback import ReadFailure, ReadFailureCode
from agent_core.tools.base import Tool
from agent_core.tools.registry import ToolRegistry

A = 'src/a.ts'
B = 'src/b.ts'
TEST = 'tests/unit/a.test.ts'
OUTSIDE = 'outside.json'


@pytest.fixture
def catalog(tmp_path):
    def git(*args):
        subprocess.run(['git', '-C', str(tmp_path), *args], check=True, capture_output=True)
    git('init', '-q')
    git('config', 'user.name', 'fixture')
    git('config', 'user.email', 'fixture@example.invalid')
    git('config', 'core.autocrlf', 'false')
    for path, text in {A:'export const a = 1\nexport const page = 1\n',
                       B:'export const b = 2\n', TEST:'test("a", () => expect(a).toBe(1))\n',
                       OUTSIDE:'OUTSIDE_PRIVATE_CONTENT\n', '.env':'PRIVATE_KEY=secret\n'}.items():
        dest = tmp_path / path
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_text(text, encoding='utf-8', newline='\n')
    git('add', '.')
    git('commit', '-qm', 'source fixture')
    return CommittedCatalog.from_git(tmp_path, ReadPolicy(allowed_prefixes=('src','tests')), RetrievalBudget())


@pytest.fixture
def scope():
    return InvestigationScope(task_id='T1', objective='read actual values', criteria=(
        Criterion(criterion_id='C01', question='value of a?', required_paths=(A,)),
        Criterion(criterion_id='C02', question='value of b?', required_paths=(B,)),
    ))


def backend(catalog, budget=None):
    # Exercise the actual deterministic RetrievalBackend.find path branch.
    # No symbol, lexical, graph or semantic backend is needed for this fixture.
    result = RetrievalBackend.__new__(RetrievalBackend)
    result.catalog = catalog
    result.budget = budget or RetrievalBudget()
    result.semantic = None
    result.diagnostics = []
    return result


def session(catalog, scope, *, budget=None, config=None, initial=(A,)):
    return RetrievalSession(backend(catalog, budget), scope, initial,
                            config or default_runtime_config())


def dispatch(s, *calls):
    dispatcher = ToolDispatcher(tool_registry(s, enabled=True), allowed_names={'read_file','retrieve_evidence'}, config=s.config)
    return asyncio.run(dispatcher.execute_batch(list(calls)))


def call(cid, name, **args):
    return ToolCall(id=cid, name=name, arguments=args)


def read(s, path, **kwargs):
    return dispatch(s, call('r', 'read_file', path=path, **kwargs))[0]


def test_not_admitted_feedback_is_actionable_but_no_state_change(catalog, scope):
    s = session(catalog, scope)
    state = (tuple(s.admitted), set(s.coverage), s.used_chars, tuple(s.delivered))
    obs = read(s, B)
    assert not obs.success and obs.error_code == 'read_not_admitted'
    assert obs.evidence_id is None and evidence_data(obs) is None
    assert obs.data['retryable'] is True and obs.data['path'] == B
    hint = obs.data['next_action']
    assert hint == {'tool':'retrieve_evidence','arguments_hint':{'strategy':'path','query':B,'read_if_unique':True}}
    assert 'criterion_id' not in hint['arguments_hint']
    assert 'criterion_id' in obs.data['message']
    assert (tuple(s.admitted), set(s.coverage), s.used_chars, tuple(s.delivered)) == state
    assert s.retrieval_events == []
    assert json.loads(model_observation(obs))['data'] == obs.data
    assert observation_metadata([obs])[0]['data'] == obs.data
    ledger = EvidenceLedger.from_observations(catalog, s.seeds, [obs])
    assert [w.path for w in ledger.windows] == [A]


@pytest.mark.parametrize('path,code', [(OUTSIDE,'read_outside_catalog'), ('src/missing.ts','read_outside_catalog'),
                                       ('.env','read_unsafe_path'), ('../secret','read_unsafe_path'),
                                       ('C:/private/file.ts','read_unsafe_path'), ('/secret','read_unsafe_path')])
def test_unavailable_or_unsafe_path_never_echoed(catalog, scope, path, code):
    s = session(catalog, scope)
    obs = read(s, path)
    assert not obs.success and obs.error_code == code
    assert obs.data['retryable'] is False
    assert 'path' not in obs.data and 'next_action' not in obs.data
    text = json.dumps(obs.model_dump(mode='json'))
    assert path not in text and 'OUTSIDE_PRIVATE_CONTENT' not in text and 'PRIVATE_KEY' not in text
    assert list(s.admitted) == [A] and s.delivered == []
    assert s.diagnostics[-1] == {'code':code}


def test_admission_budget_exhausted_is_not_retryable(catalog, scope):
    s = session(catalog, scope, budget=RetrievalBudget(max_files=1, initial_max_files=1))
    obs = read(s, B)
    assert not obs.success and obs.error_code == 'read_admission_budget_exhausted'
    assert obs.data['retryable'] is False and 'next_action' not in obs.data
    assert list(s.admitted) == [A] and s.delivered == []


def test_evidence_budget_exhausted_is_not_retryable(catalog, scope):
    # Seed the first file up to the complete-line budget, then ask for another.
    cap = sum(len(line)+1 for line in catalog.files[A].splitlines())
    s = session(catalog, scope, budget=RetrievalBudget(max_seed_chars=cap, max_evidence_chars=cap))
    assert s.used_chars == cap
    obs = read(s, B)
    assert not obs.success and obs.error_code == 'evidence_or_output_budget_exhausted'
    assert obs.data['retryable'] is False and 'next_action' not in obs.data
    assert list(s.admitted) == [A]
    # Already-covered evidence is still reusable; no new read budget needed.
    covered = read(s, A)
    assert covered.success and covered.data['read_status'] == 'already_covered'


def test_range_empty_can_correct_range_without_new_admission(catalog, scope):
    s = session(catalog, scope)
    obs = read(s, A, start_line=100)
    assert not obs.success and obs.error_code == 'read_range_empty'
    assert obs.data['file_line_count'] == 2 and obs.data['retryable'] is True
    assert 'next_action' not in obs.data
    assert list(s.admitted) == [A] and s.delivered == []


def test_empty_file_cannot_be_recovered_by_range_retry(scope):
    c = CommittedCatalog('a'*40, {A:''})
    s = session(c, scope, initial=(A,))
    obs = read(s, A)
    assert not obs.success and obs.error_code == 'read_range_empty'
    assert obs.data['file_line_count'] == 0 and obs.data['retryable'] is False


def test_schema_failure_remains_dispatcher_failure(catalog, scope):
    s = session(catalog, scope)
    obs = read(s, A, start_line=3, end_line=1)
    assert obs.error_code == 'invalid_arguments' and not obs.success
    assert 'range_rule' in obs.data
    assert not s.diagnostics and not s.delivered


def test_feedback_then_retrieval_admits_only_checked_path(catalog, scope):
    s = session(catalog, scope)
    denied = read(s, B)
    hint = denied.data['next_action']
    call_args = {'criterion_id':'C02', **hint['arguments_hint']}
    admitted = dispatch(s, call('locate', hint['tool'], **call_args))[0]
    assert admitted.success and admitted.data['evidence']['path'] == B
    assert admitted.data['evidence']['registered_evidence_id'] == 'E001'
    assert list(s.admitted) == [A,B] and len(s.delivered) == 1
    assert s.retrieval_events[0]['routing_status'] == 'explicit_path_matched'
    assert s.retrieval_events[0]['admitted_paths'] == [B]
    assert read(s,B).data['read_status'] == 'already_covered'


def test_long_authorized_path_does_not_emit_invalid_query(scope):
    path = 'src/' + 'nested/'*33 + 'target.ts'
    assert 240 < len(path) <= 300
    c = CommittedCatalog('a'*40, {path:'export const target=1\n'})
    s = session(c, scope, initial=())
    obs = read(s, path)
    assert obs.error_code == 'read_not_admitted' and obs.data['path'] == path
    assert obs.data['retryable'] is True and 'next_action' not in obs.data
    assert '240' in obs.data['message'] and not s.admitted


class EmptyArgs(BaseModel):
    pass


class FixtureTool(Tool):
    description = 'fixture tool'
    args_schema = EmptyArgs
    def __init__(self, name, payload):
        self._name = name
        self.payload = payload
    @property
    def name(self):
        return self._name
    async def execute(self, arguments):
        return self.payload


def dispatch_fixture(name, payload, config=None):
    registry = ToolRegistry()
    registry.register(FixtureTool(name,payload))
    dispatcher = ToolDispatcher(registry, allowed_names={name}, config=config or RuntimeConfig())
    return asyncio.run(dispatcher.execute_batch([call('x',name)]))[0]


def test_arbitrary_failure_dict_still_dropped_even_for_read_tool():
    obs = dispatch_fixture('read_file', {'success':False,'error_code':'read_not_admitted',
                                          'path':'PRIVATE','next_action':{'tool':'write_file'},'secret':'PRIVATE'})
    assert not obs.success and obs.error_code == 'tool_reported_failure' and obs.data is None
    assert 'PRIVATE' not in obs.output()


def test_typed_failure_from_wrong_tool_not_forwarded():
    obs = dispatch_fixture('search_code', ReadFailure(ReadFailureCode.NOT_ADMITTED,path=B))
    assert not obs.success and obs.error_code == 'tool_reported_failure' and obs.data is None


def test_typed_failure_output_limit_applies():
    path = 'src/' + 'x'*230 + '.ts'
    obs = dispatch_fixture('read_file', ReadFailure(ReadFailureCode.NOT_ADMITTED,path=path),
                           RuntimeConfig(max_tool_output_bytes=512))
    assert not obs.success and obs.error_code == 'tool_output_too_large' and obs.data is None


@pytest.mark.parametrize('code,kwargs', [('read_not_admitted',{'path':B}),
                                         (ReadFailureCode.NOT_ADMITTED,{'path':'../x'}),
                                         (ReadFailureCode.NOT_ADMITTED,{}),
                                         (ReadFailureCode.OUTSIDE_CATALOG,{'path':B}),
                                         (ReadFailureCode.EMPTY_RANGE,{'line_count':True}),
                                         (ReadFailureCode.EMPTY_RANGE,{'line_count':-1}),
                                         (ReadFailureCode.UNSAFE_PATH,{'line_count':10})])
def test_typed_failure_rejects_malformed_feedback(code,kwargs):
    with pytest.raises(ValueError): ReadFailure(code,**kwargs)


def test_failure_does_not_count_as_progress(catalog, scope):
    s = session(catalog, scope)
    tracker = ProgressTracker(s)
    first = dispatch(s, call('r1','read_file',path=B))[0]
    second = dispatch(s, call('r2','read_file',path=B))[0]
    assert tracker((first,)) is None
    assert tracker((first,second)) == 'no_retrieval_progress'
    assert not s.delivered and s.retrieval_events == []


def draft_answer(cid,eid):
    return {'criterion_id':cid,'status':'resolved','claim':'verified source value',
            'citations':[{'evidence_id':eid,'line':1}]}


def assessment(path,cid,eid,role='dependency'):
    return {'relative_path':path,'observed_role':role,'rationale':'verified source role',
            'confidence':.9,'criterion_ids':[cid],'citations':[{'evidence_id':eid,'line':1}]}


def valid_report():
    return {'task_id':'T1','summary':'verified source',
            'answers':[draft_answer('C01','S001'),draft_answer('C02','E001')],
            'observed_files':[assessment(A,'C01','S001'),assessment(B,'C02','E001')]}


def reply(*calls,content='',tokens=200,raw_items=None):
    return ChatResponse(content=content,tool_calls=list(calls),total_tokens=tokens,prompt_tokens=tokens-50,
                        completion_tokens=50,response_status='completed',output_items=raw_items)


@pytest.mark.parametrize('history_mode',['legacy','projected'])
def test_real_controller_consumes_feedback_recovers_and_accepts_report(catalog,scope,history_mode):
    class RecoveringLLM:
        def __init__(self): self.requests=[]
        async def chat(self,request):
            self.requests.append(request.model_copy(deep=True))
            step=len(self.requests)
            if step==1:
                r=call('r1','read_file',path=B)
                # Deliberately large provider replay history to exercise the
                # projected path, not just the fallback to legacy messages.
                raw=[{'type':'reasoning','summary':[{'type':'summary_text','text':'fixture history '*500}]},
                     {'type':'function_call','name':r.name,'call_id':r.id,'arguments':json.dumps(r.arguments)}]
                return reply(r,raw_items=raw,tokens=200)
            if step==2:
                if history_mode=='projected':
                    assert len(request.input_items)==2
                    data=json.loads(request.input_items[1]['content'])
                    assert data['admitted_paths']==[A]
                    assert [w['evidence_id'] for w in data['seed_evidence']]==['S001']
                    obs=data['tool_results'][0]
                else:
                    outputs=[i for i in request.input_items if i.get('type')=='function_call_output']
                    assert len(outputs)==1
                    obs=json.loads(outputs[0]['output'])
                assert obs['success'] is False and obs['error_code']=='read_not_admitted'
                assert not obs.get('evidence_id')
                hint=obs['data']['next_action']
                return reply(call('r2',hint['tool'],criterion_id='C02',**hint['arguments_hint']),tokens=300)
            assert step==3 and request.tools is None
            payload=json.loads(request.input_items[1]['content'])
            assert [w['evidence_id'] for w in payload['seed_evidence']]==['S001','E001']
            return reply(content=json.dumps(valid_report()),tokens=400)
    llm=RecoveringLLM()
    config=default_runtime_config().model_copy(update={'max_steps':3})
    options=ExperimentOptions(history_mode=history_mode)
    result=asyncio.run(AgenticRetrievalController(llm=llm,runtime_config=config,context_mode='compact',experiment_options=options).run(
        backend=backend(catalog),scope=scope,initial_paths=(A,),require_roles=True,candidate_target_ceiling=frozenset({A})))
    assert result.runtime.status=='completed', result.runtime.model_dump()
    assert result.validation_code is None and result.report is not None
    assert result.admitted_paths==(A,B) and result.evidence_paths==(A,B)
    assert result.runtime.tool_calls==2 and result.runtime.reported_tokens==900 and result.runtime.steps==3
    assert result.runtime.observations[0].success is False and result.runtime.observations[0].evidence_id is None
    assert result.runtime.observations[1].evidence_id=='E001'
    assert result.report.answers[1].citations[0].path==B
    assert result.report.answers[1].citations[0].quote=='export const b = 2'
    assert json.loads(result.runtime.final_output)==result.report.model_dump(mode='json')
    events=runtime_diagnostics(result)['events']
    assert [e['data'] for e in events if e['event']=='tool_result']==[
        {'tool':'read_file','success':False,'error_code':'read_not_admitted'},
        {'tool':'retrieve_evidence','success':True,'error_code':None},
    ]
    if history_mode=='projected':
        assert any(e['event']=='history_projection' and e['data']['applied'] for e in events)


def test_diagnostics_only_exports_safe_outcome_fields():
    trace=[NS(step=1,event='tool_result',data={'tool':'read_file','success':False,'error_code':'read_not_admitted','path':'PRIVATE','call_id':'PRIVATE','data':'PRIVATE'}),
           NS(step=1,event='tool_result',data={'tool':'PRIVATE','success':False,'error_code':'PRIVATE'}),
           NS(step=1,event='tool_result',data={'tool':'read_file','success':'PRIVATE'})]
    value=runtime_diagnostics(NS(scope=NS(criteria=[]),runtime=NS(trace=trace,candidate_output=None),validation_code=None))
    assert value['events']==[
        {'step':1,'event':'tool_result','data':{'tool':'read_file','success':False,'error_code':'read_not_admitted'}},
        {'step':1,'event':'tool_result','data':{'tool':'unknown','success':False,'error_code':'other'}},
    ]
    assert 'PRIVATE' not in json.dumps(value)


def test_role_prompt_matches_existing_gate_without_relaxation(catalog,scope):
    for mode in ('legacy','compact'):
        for final in (False,True):
            prompt=build_prompt(context_mode=mode,require_roles=True,final=final)
            assert 'answer.citations' in prompt and '不得凑引用' in prompt
    seeds=(EvidenceWindow.from_catalog(catalog,'S001',A,1,1),
           EvidenceWindow.from_catalog(catalog,'S002',B,1,1),
           EvidenceWindow.from_catalog(catalog,'S003',TEST,1,1))
    gate=CompletionGate(scope,catalog,seeds,require_roles=True,candidate_target_ceiling=frozenset({A,TEST}))
    base={'task_id':'T1','summary':'source','answers':[draft_answer('C01','S001'),draft_answer('C02','S002')],
          'observed_files':[assessment(A,'C01','S001'),assessment(B,'C02','S002')]}
    bad={**base,'observed_files':[*base['observed_files'],assessment(TEST,'C01','S003','test')]}
    with pytest.raises(EvidenceError) as exc:
        gate.validate(json.dumps(bad),[])
    assert exc.value.code=='invalid_role_evidence' and exc.value.diagnostic_details['check']=='answer_link'
    assert exc.value.repair_feedback is None
    # Correct link is not permission to promote a path beyond the ceiling.
    unauthorized={**base,'observed_files':[assessment(A,'C01','S001'),assessment(B,'C02','S002','candidate_target')]}
    with pytest.raises(EvidenceError) as exc:
        gate.validate(json.dumps(unauthorized),[])
    assert exc.value.code=='new_target_requires_approval'
    assert gate.validate(json.dumps(base),[]).answers[0].status=='resolved'


def test_rejected_read_cannot_be_cited_as_evidence(catalog,scope):
    s=session(catalog,scope)
    failed=read(s,B)
    gate=CompletionGate(scope,catalog,s.seeds,require_roles=True)
    with pytest.raises(EvidenceError):
        gate.validate(json.dumps(valid_report()),[failed])


def test_repeated_rejections_end_at_existing_no_progress_threshold(catalog,scope):
    unresolved = {'task_id':'T1','summary':'b unavailable',
        'answers':[draft_answer('C01','S001'),
                   {'criterion_id':'C02','status':'unresolved','claim':'no b evidence',
                    'citations':[], 'gap':{'criterion_id':'C02','question':'value of b?',
                    'reason':'no admitted source','strategy':'path','query':B}}],
        'observed_files':[assessment(A,'C01','S001')]}
    class RepeatingLLM:
        def __init__(self): self.requests=[]
        async def chat(self,request):
            self.requests.append(request.model_copy(deep=True))
            step=len(self.requests)
            if step <= 2:
                return reply(call(f'r{step}','read_file',path=B),tokens=200)
            assert step==3 and request.tools is None
            return reply(content=json.dumps(unresolved),tokens=400)
    llm=RepeatingLLM()
    result=asyncio.run(AgenticRetrievalController(llm=llm).run(
        backend=backend(catalog),scope=scope,initial_paths=(A,),require_roles=True))
    assert result.runtime.status=='blocked' and result.validation_code=='unresolved_criteria', result.runtime.model_dump()
    assert result.runtime.tool_calls==2 and result.runtime.reported_tokens==800 and result.runtime.steps==3
    assert result.admitted_paths==result.evidence_paths==(A,) and result.report is None
    assert all(not obs.success and obs.evidence_id is None for obs in result.runtime.observations)
    assert any(e.event=='finalization_started' and e.data['reason']=='no_retrieval_progress' for e in result.runtime.trace)
