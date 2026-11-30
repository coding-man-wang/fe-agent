"""Publication boundary regression; no external model required."""
import json
from types import SimpleNamespace as NS
import pytest
from agent_core.agentic_retrieval.catalog import CommittedCatalog, ReadPolicy
from agent_core.agentic_retrieval.contracts import InvestigationScope, Criterion, RetrievalBudget, InvestigationReport
from agent_core.agentic_retrieval.evidence import EvidenceWindow, EvidenceError
from agent_core.agentic_retrieval.readiness import assert_artifact_ready, role_comparison
import subprocess

@pytest.fixture
def fixture(tmp_path):
    def git(*args):
        subprocess.run(['git','-C',str(tmp_path),*args],check=True,capture_output=True)
    git('init','-q'); git('config','user.name','Fixture'); git('config','user.email','fixture@example.invalid')
    (tmp_path/'src').mkdir(); (tmp_path/'src/a.ts').write_text('export const a = 1\n',encoding='utf-8')
    git('add','.'); git('commit','-qm','fixture')
    catalog=CommittedCatalog.from_git(tmp_path,ReadPolicy(allowed_prefixes=('src',)),RetrievalBudget())
    scope=InvestigationScope(task_id='T1',objective='inspect',criteria=(Criterion(criterion_id='C01',question='value'),))
    seed=EvidenceWindow.from_catalog(catalog,'S001','src/a.ts',1,1)
    citation=dict(evidence_id='S001',path='src/a.ts',line=1,quote='export const a = 1')
    report=dict(task_id='T1',summary='a is 1',answers=[dict(criterion_id='C01',status='resolved',claim='a is 1',citations=[citation])],observed_files=[dict(relative_path='src/a.ts',observed_role='dependency',rationale='value',confidence=.9,criterion_ids=['C01'],citations=[citation])])
    result=NS(revision=catalog.revision,scope=scope,seed_evidence=(seed,),report=InvestigationReport.model_validate(report),runtime=NS(status='completed',final_output=json.dumps(report),observations=[]),evidence_paths=('src/a.ts',),admitted_paths=('src/a.ts',))
    return result,scope,catalog

def check(fixture,ceiling=None):
    r,s,c=fixture
    return assert_artifact_ready(r,scope=s,catalog=c,ceiling=ceiling)

def test_ready(fixture):
    assert check(fixture)==fixture[0].report

@pytest.mark.parametrize('field,value,code',[('revision','bad','artifact_identity_mismatch'),('evidence_paths',(),'artifact_evidence_mismatch'),('admitted_paths',(),'artifact_evidence_mismatch'),('report',None,'artifact_not_completed')])
def test_invalid_metadata(fixture,field,value,code):
    setattr(fixture[0],field,value)
    with pytest.raises(EvidenceError) as exc: check(fixture)
    assert exc.value.code==code

def test_roles_required(fixture):
    r=fixture[0]; r.report=r.report.model_copy(update={'observed_files':()}); r.runtime.final_output=r.report.model_dump_json()
    with pytest.raises(EvidenceError) as exc: check(fixture)
    assert exc.value.code=='missing_file_assessment'

def test_report_mismatch(fixture):
    r=fixture[0]; r.report=r.report.model_copy(update={'summary':'changed'})
    with pytest.raises(EvidenceError) as exc: check(fixture)
    assert exc.value.code=='artifact_report_mismatch'

def test_ceiling(fixture):
    r=fixture[0]; role=r.report.observed_files[0].model_copy(update={'observed_role':'candidate_target'}); r.report=r.report.model_copy(update={'observed_files':(role,)}); r.runtime.final_output=r.report.model_dump_json()
    with pytest.raises(EvidenceError) as exc: check(fixture,frozenset())
    assert exc.value.code=='new_target_requires_approval'

def test_no_candidate_not_removal(fixture):
    diff=role_comparison(fixture[0].report,None)
    assert not diff['comparable'] and diff['removed_paths'] is None

def test_role_difference(fixture):
    r=fixture[0].report; other=r.model_copy(update={'observed_files':(r.observed_files[0].model_copy(update={'observed_role':'reference'}),)})
    assert role_comparison(r,other)['role_changes']==[{'path':'src/a.ts','baseline':'dependency','candidate':'reference'}]
