import json
from types import SimpleNamespace

import pytest

from agent_core.agentic_retrieval.context_budget import context_budget_attribution
from agent_core.agentic_retrieval.diagnostics import runtime_diagnostics


@pytest.mark.parametrize('payload', [
    {'scope': {'question': '中文问题'}, 'task_context': {'secret': 'NOT_LOGGED'}, 'seed_evidence': [{'code': 'a\n"b"\\c'}]},
    {'scope': {}, 'task_context': {}, 'seed_evidence': []},
    {'unknown': 'value'},
    {},
])
def test_exact_partition(payload):
    items = [{'role':'system','content':'系统'}, {'role':'user','content':json.dumps(payload, ensure_ascii=False, separators=(',', ':'))}]
    schemas = [{'name':'read_file'}]
    actual = context_budget_attribution(items, schemas)
    expected = len(json.dumps({'input':items,'tools':schemas}, ensure_ascii=False, separators=(',', ':')).encode())
    assert actual['total_bytes'] == expected == sum(actual['component_bytes'].values())
    assert min(actual['component_bytes'].values()) >= 0
    assert 'NOT_LOGGED' not in json.dumps(actual)


def test_history_and_tool_removal():
    items = [{'role':'system','content':'S'}, {'role':'user','content':'{"scope":{}}'}]
    extra = {'type':'function_call_output','call_id':'call1','output':'PRIVATE_SOURCE'}
    first = context_budget_attribution(items, [{'name':'read_file'}])
    second = context_budget_attribution([*items, extra], [{'name':'read_file'}])
    final = context_budget_attribution(items, [])
    assert first['component_bytes']['history'] == final['component_bytes']['history'] == 0
    assert second['component_bytes']['history'] > 0
    assert final['component_bytes']['tool_schema'] == 2
    assert 'PRIVATE_SOURCE' not in json.dumps(second)


@pytest.mark.parametrize('content', ['plain text', '{ "scope": {} }', '[1,2]', 'null'])
def test_noncanonical_user_content(content):
    stats = context_budget_attribution([{'role':'system','content':'S'},{'role':'user','content':content}], [])
    assert stats['component_bytes']['scope'] == 0
    assert sum(stats['component_bytes'].values()) == stats['total_bytes']


def test_diagnostic_projection():
    stats = context_budget_attribution([], [])
    event = SimpleNamespace(step=1,event='llm_started',data={'context_budget':stats,'private':'discard'})
    result = SimpleNamespace(scope=SimpleNamespace(criteria=[]), runtime=SimpleNamespace(trace=[event],candidate_output=None),validation_code=None)
    assert runtime_diagnostics(result)['events'][0]['data'] == {'context_budget':stats}
