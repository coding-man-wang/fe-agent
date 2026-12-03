"""Controlled ablation regression; no external model required."""
import asyncio
from types import SimpleNamespace as NS
import pytest
from agent_core.agentic_retrieval.ablation import AblationPlan, AblationPreconditionError, comparison_digest, recovery_metrics

@pytest.fixture(autouse=True)
def isolate_frozen_capture_env(monkeypatch):
    monkeypatch.delenv("FE_AGENT_V16_FROZEN_DIR", raising=False)


PATHS = ('src/view.vue', 'src/store.ts', 'src/mock.ts', 'src/type.ts', 'tests/test.ts')
RANGES = {p: [(1, 3)] for p in PATHS}
PLAN = AblationPlan('TASK-001', PATHS[2:4], PATHS[:2])
ENV = {'FE_AGENT_V16_ABLATION_TASK': 'TASK-001', 'FE_AGENT_V16_ABLATION_DROP': ';'.join(PATHS[2:4]), 'FE_AGENT_V16_ABLATION_KEEP': ';'.join(PATHS[:2])}

@pytest.mark.parametrize('group,expected', [('D0', PATHS), ('D1', (PATHS[0], PATHS[1], PATHS[4])), ('D2', PATHS[:2])])
def test_seed_selection(group, expected):
    allowed = set(PATHS)
    selected, ranges, removed = PLAN.select(group, PATHS, RANGES, allowed)
    assert selected == expected
    assert set(ranges) == set(selected)
    assert set(removed) == set(PATHS) - set(selected)
    assert allowed == set(PATHS) and RANGES == {p: [(1,3)] for p in PATHS}
    ranges[selected[0]].append((5,6))
    assert RANGES[selected[0]] == [(1,3)]

@pytest.mark.parametrize('mode', ['off','active'])
def test_shadow_only(mode):
    with pytest.raises(ValueError): AblationPlan.from_env(ENV, mode=mode)

def test_default_off():
    assert AblationPlan.from_env({},mode='off') is None
    assert AblationPlan.from_env(ENV,mode='shadow') == PLAN

def test_partial_configuration_rejected():
    with pytest.raises(ValueError): AblationPlan.from_env({'FE_AGENT_V16_ABLATION_TASK':'TASK-001'},mode='shadow')

@pytest.mark.parametrize('drop,keep', [(('src/mock.ts','src/mock.ts'),PATHS[:2]), (('src/view.vue',),PATHS[:2]), (('../secret',),PATHS[:2]), (('src/*.ts',),PATHS[:2])])
def test_invalid_plan(drop,keep):
    with pytest.raises(ValueError): AblationPlan('TASK-001',drop,keep)

@pytest.mark.parametrize('paths,ranges,allowed', [(PATHS[:-2],RANGES,PATHS), (PATHS,{**RANGES,PATHS[2]:[]},PATHS), (PATHS,RANGES,PATHS[:-1])])
def test_invalid_preconditions(paths,ranges,allowed):
    with pytest.raises(AblationPreconditionError): PLAN.select('D1',paths,ranges,allowed)

def test_nested_ablation_required():
    plan=AblationPlan('TASK-001',PATHS[2:],PATHS[:2])
    with pytest.raises(AblationPreconditionError): plan.select('D2',PATHS,RANGES,PATHS)

def test_digest_stable_and_sensitive():
    assert comparison_digest({'a':1,'b':2}) == comparison_digest({'b':2,'a':1})
    assert comparison_digest({'a':1}) != comparison_digest({'a':2})

def result(initial=PATHS[:2]):
    return NS(initial_paths=initial,admitted_paths=PATHS,seed_evidence=[NS(path=p) for p in initial],evidence_paths=PATHS[:4],report=NS(answers=[NS(citations=[NS(path=PATHS[2])])],observed_files=[NS(relative_path=PATHS[3])]))

def test_recovery_distinguishes_read_cited_role():
    m=recovery_metrics(PATHS[2:],result(),artifact_ready=True)
    assert m['ablation_applied'] and m['recovered_paths']==sorted(PATHS[2:4])
    assert m['admitted_recovered_paths']==sorted(PATHS[2:])
    assert m['unrecovered_paths']==[PATHS[4]]
    assert m['removed_file_recovery']==2/3 and m['removed_file_cited_recovery']==1/3
    assert m['role_recovered_paths']==[PATHS[3]]

def test_unready_report_not_counted_as_valid_citations():
    m=recovery_metrics(PATHS[2:],result(),artifact_ready=False)
    assert m['cited_recovered_paths']==[] and m['removed_file_cited_recovery'] is None

def test_contaminated_seed_invalidates_recovery():
    m=recovery_metrics(PATHS[2:],result(PATHS[:3]),artifact_ready=True)
    assert not m['ablation_applied'] and m['removed_file_recovery'] is None

def test_d0_has_no_removed_denominator():
    m=recovery_metrics((),result(PATHS),artifact_ready=True)
    assert m['removed_file_recovery'] is None

def test_integration_runs_three_groups_and_returns_same_baseline():
    from agent_core.agentic_retrieval.integration import AgenticInvestigationBuilder
    baseline=object(); calls=[]; ids=[]
    async def baseline_build(*,bundle):
        calls.append(('baseline',bundle)); return baseline
    async def one(bundle,base,elapsed,*,group=None,experiment_id=None):
        assert base is baseline
        ids.append(experiment_id)
        calls.append((group,bundle)); return object()
    builder=AgenticInvestigationBuilder.__new__(AgenticInvestigationBuilder)
    builder.mode='shadow'; builder.ablation=PLAN; builder.baseline=NS(build=baseline_build); builder._build_one=one
    bundle=NS(task=NS(task_id='TASK-001'))
    assert asyncio.run(builder.build(bundle=bundle)) is baseline
    assert calls==[(g,bundle) for g in ('baseline','D0','D1','D2')]
    assert ids[0] and len(set(ids))==1


def test_integration_other_task_keeps_baseline_and_records_skip():
    from agent_core.agentic_retrieval.integration import AgenticInvestigationBuilder
    baseline=object(); logs=[]
    async def baseline_build(*,bundle): return baseline
    async def one(*args,**kwargs): pytest.fail('nonselected task must not run a candidate')
    builder=AgenticInvestigationBuilder.__new__(AgenticInvestigationBuilder)
    builder.mode='shadow'; builder.ablation=PLAN; builder.baseline=NS(build=baseline_build)
    builder._build_one=one; builder._audit=logs.append; builder.revision='revision'
    assert asyncio.run(builder.build(bundle=NS(task=NS(task_id='TASK-002')))) is baseline
    assert len(logs)==1 and logs[0]['status']=='skipped' and logs[0]['consumed_artifact']=='baseline'


def test_integration_candidate_only_filters_seeds(monkeypatch):
    from contextlib import nullcontext
    from agent_core.agentic_retrieval import integration as m
    from agent_core.agentic_retrieval.integration import AgenticInvestigationBuilder
    calls=[]
    catalog=NS(files=dict.fromkeys(PATHS,'source'),mirror=lambda: nullcontext('mirror'))
    def dump(**kwargs): return {'config':'same'}
    scope=NS(model_dump=dump)
    context={'task':{'id':'TASK-001'}}
    monkeypatch.setattr(m,'assert_clean_revision',lambda *args: None)
    monkeypatch.setattr(m,'CommittedCatalog',NS(from_git=lambda *args,**kwargs: catalog))
    monkeypatch.setattr(m,'InvestigationScope',NS(from_task=lambda *args: scope))
    monkeypatch.setattr(m,'_source_ranges',lambda *args:(PATHS,RANGES))
    monkeypatch.setattr(m,'_safe_model_context',lambda *args: context)
    monkeypatch.setattr(m,'_role_policy',lambda *args: 'policy')
    async def semantic(*args): pass
    monkeypatch.setattr(m,'RetrievalBackend',lambda *args,**kwargs:NS(prepare_semantic=semantic))
    async def run(**kwargs):
        calls.append(kwargs)
        return NS(report=None,runtime=NS(status='blocked'))
    monkeypatch.setattr(m,'AgenticRetrievalController',lambda **kwargs:NS(run=run))
    builder=AgenticInvestigationBuilder.__new__(AgenticInvestigationBuilder)
    builder.mode='shadow'; builder.ablation=PLAN; builder.baseline=object()
    builder.root='repo'; builder.revision='revision'; builder.policy=NS(model_dump=dump)
    builder.budget=NS(model_dump=dump); builder.config=None; builder.aliases=None
    builder.embedding_provider=None; builder.runtime_llm=object()
    bundle=NS(task=NS(task_id='TASK-001'),requirement=object())
    audits=[]
    for group in ('D0','D1','D2'):
        audit={'group':group}; audits.append(audit)
        _,candidate=asyncio.run(builder._candidate(bundle,ablation_audit=audit))
        assert candidate is None
    assert [c['initial_paths'] for c in calls]==[PATHS,(PATHS[0],PATHS[1],PATHS[4]),PATHS[:2]]
    assert all(c['model_context']==context and c['scope'] is scope and c['candidate_target_ceiling'] is None and c['require_roles'] for c in calls)
    assert len({a['comparison_digest'] for a in audits})==1
    assert all(set(c['seed_ranges'])==set(c['initial_paths']) for c in calls)
    assert RANGES=={p:[(1,3)] for p in PATHS}


def test_real_git_catalog_keeps_removed_paths_readable(tmp_path):
    import subprocess
    from agent_core.agentic_retrieval.catalog import CommittedCatalog, ReadPolicy
    from agent_core.agentic_retrieval.contracts import RetrievalBudget
    def git(*args):
        subprocess.run(['git','-C',str(tmp_path),*args],check=True,capture_output=True)
    git('init','-q'); git('config','user.name','Fixture'); git('config','user.email','fixture@example.invalid')
    for path in PATHS:
        file=tmp_path/path; file.parent.mkdir(parents=True,exist_ok=True)
        file.write_text('export const a = 1\n',encoding='utf-8')
    git('add','.'); git('commit','-qm','fixture')
    catalog=CommittedCatalog.from_git(tmp_path,ReadPolicy(allowed_prefixes=('src','tests')),RetrievalBudget())
    ranges={p:[(1,1)] for p in PATHS}
    selected,_,removed=PLAN.select('D2',PATHS,ranges,catalog.files)
    assert selected==PATHS[:2] and removed==PATHS[2:]
    with catalog.mirror() as root:
        for path in removed:
            assert catalog.files[path]=='export const a = 1\n'
            assert (root/path).read_text(encoding='utf-8')=='export const a = 1\n'
