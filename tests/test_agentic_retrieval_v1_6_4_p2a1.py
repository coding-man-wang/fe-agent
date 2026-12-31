import pytest
from types import SimpleNamespace
from agent_core.agentic_retrieval.runtime_profile import RuntimeProfile
from agent_core.agentic_retrieval.experiment_options import ExperimentOptions


@pytest.fixture
def config():
    return SimpleNamespace(max_total_tokens=40000, max_steps=8, max_tool_calls=16,
                           max_output_tokens=8192, replay_reasoning=False)


@pytest.mark.parametrize('mode', ['off', 'shadow', 'active'])
def test_legacy(mode):
    p = RuntimeProfile.resolve('legacy', mode=mode)
    assert p.context_mode == 'legacy'
    assert p.experiment_options == ExperimentOptions()
    assert p.controller_kwargs() == {}


def test_empty():
    assert RuntimeProfile.resolve('', mode='shadow').name == 'legacy'


def test_optimized():
    p = RuntimeProfile.resolve('p1_optimized', mode='shadow')
    assert p.controller_kwargs() == {'context_mode': 'compact', 'experiment_options': ExperimentOptions(
        estimation_mode='calibrated', history_mode='projected', adaptive_exploration_output=True,
        final_reasoning_effort='low', finalization_output_ceiling=12288, contract_repair=True)}


@pytest.mark.parametrize('mode', ['off', 'active'])
def test_shadow_only(mode):
    with pytest.raises(ValueError, match='shadow-only'):
        RuntimeProfile.resolve('p1_optimized', mode=mode)


@pytest.mark.parametrize('name', ['unknown', 'optimized', 'p2'])
def test_unknown(name):
    with pytest.raises(ValueError):
        RuntimeProfile.resolve(name, mode='shadow')


def test_invalid_mode():
    with pytest.raises(ValueError):
        RuntimeProfile.resolve('legacy', mode='bad')


def test_budget(config):
    before = vars(config).copy()
    p = RuntimeProfile('p1_optimized')
    audit = p.audit(config)
    assert vars(config) == before
    assert audit['max_total_tokens'] == 40000
    assert audit['max_steps'] == 8
    assert audit['max_tool_calls'] == 16
    assert audit['finalization_output_reserve'] == 8192
    assert audit['finalization_output_ceiling'] == 12288


def test_replay(config):
    config.replay_reasoning = True
    with pytest.raises(ValueError, match='incompatible'):
        RuntimeProfile('p1_optimized').validate_config(config)


def test_ceiling(config):
    config.max_output_tokens = 16384
    with pytest.raises(ValueError, match='ceiling'):
        RuntimeProfile('p1_optimized').validate_config(config)


def test_legacy_ceiling(config):
    config.max_output_tokens = 16384
    assert RuntimeProfile().audit(config)['finalization_output_ceiling'] == 16384


def test_audit(config):
    p = RuntimeProfile('p1_optimized')
    assert p.audit(config) == p.audit(config)
    assert set(p.audit(config)) == {'name', 'context_mode', 'experiment_options', 'max_total_tokens',
                                    'max_steps', 'max_tool_calls', 'finalization_output_reserve',
                                    'finalization_output_ceiling'}
