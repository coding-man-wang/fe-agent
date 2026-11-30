from types import SimpleNamespace as NS
import json
import pytest

from agent_core.agentic_retrieval.catalog import safe_path, ReadPolicy
from agent_core.agentic_retrieval.query_routing import path_query_shape, stem_matches
from agent_core.agentic_retrieval.diagnostics import runtime_diagnostics

FILES = ('src/api/requestClient.ts', 'src/types/domain.ts',
         'src/components/PaginationBar.vue', 'src/other/PaginationBar.vue')

@pytest.mark.parametrize('query,kind,expected', [
    ('PaginationBar.vue slot pageSize', 'explicit', list(FILES[2:])),
    ('src/components/PaginationBar.vue', 'explicit', [FILES[2]]),
    ('package.json test scripts vitest playwright', 'explicit', []),
    ('src/missing/PaginationBar.vue', 'explicit', []),
    ('UserQuery PageResult pageSize type definition', 'implicit', []),
    ('requestClient request params', 'implicit', []),
    ('../src/types/domain.ts', 'unsafe', []),
    ('/src/types/domain.ts', 'unsafe', []),
    ('C:/src/types/domain.ts', 'unsafe', []),
    ('src\\types\\domain.ts', 'unsafe', []),
    ('.env.json', 'unsafe', []),
])
def test_path_shape(query, kind, expected):
    assert path_query_shape(query, FILES, is_safe=safe_path) == (kind, expected)


def test_stem_match_only_catalog():
    assert stem_matches(['requestClient', 'domain'], FILES) == [FILES[0], FILES[1]]
    assert stem_matches(['request', 'package'], FILES) == []


def test_policy_not_expanded():
    policy = ReadPolicy(allowed_prefixes=('src', 'tests'))
    assert not policy.permits('package.json')
    assert path_query_shape('package.json scripts', FILES, is_safe=safe_path) == ('explicit', [])


@pytest.mark.parametrize('raw,expected', [
    ('{"answers":[{"criterion_id":"C01","status":"unresolved","claim":"SECRET"}]}', [{'criterion_id':'C01','status':'unresolved'}]),
    ('{"answers":[{"criterion_id":[],"status":"resolved"}]}', []),
    ('{"answers":[{"criterion_id":"C99","status":"resolved"}]}', []),
    ('{"answers":null}', []),
    ('{', []),
    (None, []),
])
def test_diagnostics(raw, expected):
    result = NS(scope=NS(criteria=[NS(criterion_id='C01', question='What?')]),
                runtime=NS(candidate_output=raw, trace=[NS(step=2,event='llm_completed',data={'reasoning_tokens':123,'content':'SECRET'}), NS(step=2,event='tool_result',data={'source':'SECRET'})]),
                validation_code='unresolved_criteria')
    d = runtime_diagnostics(result)
    assert d['unvalidated_draft_states'] == expected
    assert d['events'] == [{'step':2,'event':'llm_completed','data':{'reasoning_tokens':123}}]
    assert 'SECRET' not in json.dumps(d)


def test_committed_catalog_does_not_expose_root_manifest(tmp_path):
    import subprocess
    from agent_core.agentic_retrieval.catalog import CommittedCatalog
    from agent_core.agentic_retrieval.contracts import RetrievalBudget
    def git(*args):
        subprocess.run(['git', '-C', str(tmp_path), *args], check=True, capture_output=True)
    git('init', '-q'); git('config', 'user.name', 'Fixture'); git('config', 'user.email', 'fixture@example.invalid')
    (tmp_path / 'package.json').write_text('{"scripts": {}}', encoding='utf-8')
    source = tmp_path / 'src' / 'types' / 'domain.ts'
    source.parent.mkdir(parents=True)
    source.write_text('export interface UserQuery { pageSize: number }\n', encoding='utf-8')
    git('add', '.'); git('commit', '-qm', 'fixture')
    policy = ReadPolicy(allowed_prefixes=('src','tests'))
    catalog = CommittedCatalog.from_git(tmp_path, policy, RetrievalBudget())
    assert set(catalog.files) == {'src/types/domain.ts'}
    assert path_query_shape('package.json test scripts vitest playwright', catalog.files, is_safe=safe_path) == ('explicit', [])
    with catalog.mirror() as root:
        assert not (root / 'package.json').exists()
        assert (root / 'src/types/domain.ts').is_file()


@pytest.mark.parametrize('query,expected', [
    ('UserQuery PageResult pageSize type definition', {'src/types/domain.ts'}),
    ('requestClient request params', {'src/api/requestClient.ts'}),
    ('PaginationBar.vue slot pageSize', {'src/components/PaginationBar.vue', 'src/other/PaginationBar.vue'}),
    ('package.json test scripts vitest playwright', set()),
    ('../src/types/domain.ts', set()),
])
def test_backend_path_routing(query, expected):
    import asyncio
    from agent_core.agentic_retrieval.retrieval import RetrievalBackend, Candidate
    from agent_core.agentic_retrieval.contracts import EvidenceGap, RetrievalBudget
    backend = RetrievalBackend.__new__(RetrievalBackend)
    backend.catalog = NS(files={p: 'source\n' for p in FILES})
    backend.budget = RetrievalBudget()
    backend.diagnostics = []
    calls = []
    def symbols(gap):
        calls.append(gap.query)
        if gap.query in ('UserQuery', 'PageResult'):
            return [Candidate(path='src/types/domain.ts', channel='symbol'),
                    Candidate(path='package.json', channel='symbol')]
        return []
    backend._symbols = symbols
    backend._lexical = lambda *args: NS(results=[])
    gap = EvidenceGap(criterion_id='C01', question='What?', reason='Missing', strategy='path', query=query)
    result = asyncio.run(backend.find(gap))
    assert {hit.path for hit in result} == expected
    assert len(calls) <= 4
    if query.startswith(('package.json', '../', 'PaginationBar.vue')):
        assert not calls
