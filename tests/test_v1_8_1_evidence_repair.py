"""Deterministic regression tests. No external LLM calls or production writes."""
import asyncio
import json
from pathlib import Path
import shutil
from types import SimpleNamespace

import pytest

from agent_core.agent.model import ToolCall
from agent_core.extensions.host import ExtensionHost, ExtensionPolicy
from agent_core.extensions.runtime import (
    SourceGate, SourceValidationError, build_dispatcher, parse_extension_report,
    run_extensions, source_repair_message,
)
from agent_core.llm.model import ChatResponse
from agent_core.runtime.engine import AgentRuntime
from agent_core.runtime.model import Observation, RuntimeConfig
from apps.agent_cli import skill_mcp_v1_8 as cli

ROOT = Path(__file__).resolve().parents[1]


def observation(call_id='call-1', tool='skill_load', data=None):
    return Observation(call_id=call_id, tool_name=tool, success=True,
                       data={'body': 'exact source text'} if data is None else data)


def report(call_id='call-1', quote='source text', **fields):
    return json.dumps({'findings': [dict(call_id=call_id, quote=quote, claim='source', **fields)]})


def test_v181_complete_fence_only_and_duplicate_json_keys():
    gate = SourceGate({'skill_load'})
    valid = report()
    assert parse_extension_report('```json\n' + valid + '\n```').findings[0].call_id == 'call-1'
    gate('```json\n' + valid + '\n```', [observation()])
    for invalid in ('prose\n' + valid, valid + '\ntrailing', '{"findings":[],"findings":[]}'):
        with pytest.raises(SourceValidationError, match='invalid_extension_report_schema'):
            gate(invalid, [observation()])


@pytest.mark.parametrize('candidate,code', [
    (report(call_id='invented'), 'missing_source_observation'),
    (report(quote='invented quote'), 'invalid_source_quote'),
    (report(path='src/a.ts', line=1), 'external_source_not_repository_evidence'),
    ('{"findings":[],"unresolved_questions":["missing"]}', 'unresolved_extension_questions'),
    ('{"findings":[]}', 'required_extension_source_missing'),
])
def test_v181_provenance_rejection_codes(candidate, code):
    with pytest.raises(SourceValidationError) as caught:
        SourceGate({'skill_load'})(candidate, [observation()])
    assert caught.value.code == code


def test_v181_missing_required_path_and_forged_repository_quote():
    obs = observation('r', 'read_file', {'path':'src/a.ts','start_line':1,'end_line':1,'lines':['const x = 1']})
    valid = report('r', 'const x', path='src/a.ts', line=1)
    SourceGate({'read_file'}, ['src/a.ts'])(valid, [obs])
    with pytest.raises(SourceValidationError, match='required_repository_path_missing'):
        SourceGate({'read_file'}, ['src/a.ts','src/b.ts'])(valid, [obs])
    with pytest.raises(SourceValidationError, match='invalid_repository_quote'):
        SourceGate({'read_file'})(report('r', 'const x = 2', path='src/a.ts', line=1), [obs])
    with pytest.raises(SourceValidationError, match='duplicate_source_observation'):
        SourceGate({'read_file'})(valid, [obs, obs])


def test_v181_no_repair_for_unavailable_observations_or_unresolved_questions():
    err = SourceValidationError('required_extension_source_missing')
    assert source_repair_message(err, [observation()], required={'mcp_missing'}) is None
    assert source_repair_message(err, [observation()], required_paths=['src/missing.ts']) is None
    assert source_repair_message(SourceValidationError('unresolved_extension_questions'), [observation()]) is None


class RepairLLM(cli.ScriptedDemoLLM):
    def __init__(self, outcome='valid'):
        super().__init__()
        self.outcome = outcome
        self.requests = []

    async def chat(self, request):
        self.requests.append(request)
        response = await super().chat(request)
        if self.step == 3 or self.step > 3 and self.outcome == 'invalid':
            return response.model_copy(update={'content': report('invented', 'forged')})
        if self.step > 3 and self.outcome == 'tool':
            return response.model_copy(update={'content':'', 'tool_calls':[
                ToolCall(id='extra', name='skill_load', arguments={'name':'frontend-pagination'})]})
        return response


async def exercise(outcome='valid', max_steps=8, max_total_tokens=40000, enabled=True):
    policy = ExtensionPolicy.load(ROOT/'examples/v18/policy.json')
    model = RepairLLM(outcome)
    cfg = RuntimeConfig(max_steps=max_steps, max_total_tokens=max_total_tokens,
                        max_parallel_tools=1, max_llm_retries=0)
    async with ExtensionHost(policy, ROOT, cli.DEMO_TASK) as host:
        if enabled:
            result = await run_extensions(host, model, cfg, required=cli.REQUIRED, task=cli.DEMO_TASK)
        else:
            runtime = AgentRuntime(llm=model, dispatcher=build_dispatcher(host,cfg),
                                   config=cfg, final_validator=SourceGate(cli.REQUIRED))
            result = await runtime.run(system_prompt='Use the tools, then report.', user_input=cli.DEMO_TASK)
    return result, model


def test_v181_repair_is_one_budgeted_turn_without_tools():
    result, model = asyncio.run(exercise())
    assert result.status == 'completed', result.model_dump()
    assert result.final_output and result.candidate_output is None
    assert result.steps == 4 and result.llm_attempts == 4 and result.tool_calls == 5
    assert result.reported_tokens == 400
    assert len(result.observations) == 5
    assert model.requests[-1].tool_choice == 'none'
    assert 'missing_source_observation' in model.requests[-1].input_items[-1]['content']
    assert sum(e.event == 'final_repair_started' for e in result.trace) == 1
    assert [e.data['validation_code'] for e in result.trace if e.event=='final_validation_failed'] == ['missing_source_observation']


@pytest.mark.parametrize('outcome,steps,tokens,enabled,reason,calls', [
    ('invalid',8,40000,True,'final_evidence_invalid',4),
    ('tool',8,40000,True,'tool_calls_during_finalization',4),
    ('valid',3,40000,True,'final_evidence_invalid',3),
    ('valid',8,300,True,'final_evidence_invalid',3),
    ('valid',8,40000,False,'final_evidence_invalid',3),
])
def test_v181_repair_fails_closed(outcome, steps, tokens, enabled, reason, calls):
    result, model = asyncio.run(exercise(outcome,steps,tokens,enabled))
    assert result.status == 'blocked' and result.reason == reason, result.model_dump()
    assert result.final_output is None and result.candidate_output is not None
    assert result.llm_attempts == calls and len(model.requests) == calls
    assert result.tool_calls == 5 and len(result.observations) == 5


@pytest.mark.parametrize('diagnostics', [False, True])
def test_v181_cli_blocked_reports_and_explicit_raw_opt_in(tmp_path, monkeypatch, diagnostics):
    shutil.copytree(ROOT/'examples/v18', tmp_path/'examples/v18')
    monkeypatch.setattr(cli, 'ScriptedDemoLLM', lambda: RepairLLM('invalid'))
    args = SimpleNamespace(root=str(tmp_path), mode='smoke', policy=None, task=None,
        require_tool=None, require_path=None, repo=None, allow_file=None, execute=True,
        diagnostics=diagnostics)
    assert asyncio.run(cli.execute(args)) == 2
    directory, = (tmp_path/'.fe-agent/extensions_v18').iterdir()
    summary = json.loads((directory/'summary.json').read_text(encoding='utf-8'))
    validation = json.loads((directory/'validation_report.json').read_text(encoding='utf-8'))
    manifest = json.loads((directory/'evidence_manifest.json').read_text(encoding='utf-8'))
    assert summary['status']=='blocked' and summary['semantic_acceptance_verified'] is False
    assert summary['final_repair_attempts']==1
    assert validation['failures'][-1]['code']=='missing_source_observation'
    assert len(manifest)==5 and all('call_id_sha256' in item and 'data' not in item for item in manifest)
    assert not (directory/'final.json').exists()
    raw = directory/'rejected_candidate.json'
    assert raw.exists() == diagnostics
    if diagnostics:
        data = json.loads(raw.read_text(encoding='utf-8'))
        assert data['observations'] and 'forged' in data['untrusted_candidate']
