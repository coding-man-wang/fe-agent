import pytest
from agent_core.agentic_retrieval import context_projection as p
from copy import deepcopy
from hashlib import sha256


def test_known_policy(monkeypatch):
    text = 'reviewed original policy'
    monkeypatch.setattr(p, 'KNOWN_ROLE_POLICY', sha256(text.encode()).hexdigest())
    assert p.project_role_policy(text) == p.COMPACT_ROLE_POLICY
    assert p.project_role_policy(text+' ') == text+' '

@pytest.mark.parametrize('text', ['', 'custom rules', '不得修改用户列表\n'])
def test_unknown_policy(text):
    assert p.project_role_policy(text) == text


def test_projection_preserves_input_and_constraints():
    scope = {'task_id':'T','objective':'O','criteria':[{'question':'Q'}], 'non_goals':['N'],'constraints':['C']}
    context = {'task':{'task_id':'T','objective':'O','investigation_questions':['Q'],'obligations':['keep']}, 'requirement':{'non_goals':['N'],'constraints':['C'],'acceptance_criteria':['A']}, 'technical_spec':{'technical_decisions':['D']}, 'engineering_rules':['R'], 'custom':{'x':1}}
    original = deepcopy(context)
    assert p.project_task_context(context, scope) == {'task':{'obligations':['keep']},'requirement':{'acceptance_criteria':['A']},'technical_spec':{'technical_decisions':['D']},'engineering_rules':['R'],'custom':{'x':1}}
    assert context == original


def test_distinct_values_not_removed():
    context = {'task':{'task_id':'different','objective':'other','investigation_questions':['Q2','Q1']},'requirement':{'constraints':['extra'],'non_goals':['other']}}
    scope = {'task_id':'T','objective':'O','criteria':[{'question':'Q1'},{'question':'Q2'}],'constraints':['C'],'non_goals':['N']}
    assert p.project_task_context(context, scope) == context


def test_schema_only_titles_removed():
    schema = {'title':'Root','type':'object','required':['title'],'properties':{'title':{'title':'Title','type':'string','minLength':1},'other':{'anyOf':[{'title':'N','type':'null'},{'$ref':'#/$defs/T'}]}} , '$defs':{'T':{'title':'T','type':'integer','minimum':1}}}
    original = deepcopy(schema)
    result = p.compact_schema(schema)
    assert result['properties']['title'] == {'type':'string','minLength':1}
    assert result['required'] == ['title']
    assert result['$defs']['T'] == {'type':'integer','minimum':1}
    assert result['properties']['other']['anyOf'][1] == {'$ref':'#/$defs/T'}
    assert schema == original


def test_schema_default_objects_unchanged():
    schema = {'default':{'title':'meaningful'},'examples':[{'title':'example'}],'description':'important'}
    assert p.compact_schema(schema) == schema


def test_empty_context():
    assert p.project_task_context({}, {}) == {}


def test_metrics_do_not_contain_source_or_context_values():
    import json
    original = {'task': {'objective': 'sensitive context'}}
    projected = {'task': {}}
    data = p.projection_metrics(original_context=original, projected_context=projected, role_policy='private policy', schema={'title':'private title'}, mode='compact')
    assert data['task_context_value_bytes_after'] < data['task_context_value_bytes_before']
    assert data['schema_value_bytes_after'] < data['schema_value_bytes_before']
    assert not data['role_policy_compacted']
    serialized = json.dumps(data)
    assert 'private' not in serialized and 'sensitive' not in serialized
