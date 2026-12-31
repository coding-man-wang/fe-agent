import copy
import hashlib
import json
import shutil
import subprocess
from pathlib import Path

import pytest

from agent_core.benchmark.agentic_quality_evaluator import QualityInputError, evaluate, oracle_from_case, read_json, read_jsonl
from agent_core.benchmark.test_obligation_evaluator import build_obligations, evaluate_test_obligations, task_inventory, blob_sha
from apps.agent_cli.evaluate_test_obligations_v1_6 import main

ROOT=Path(__file__).resolve().parents[1]
P=ROOT/'examples/p2c'
D=ROOT/'examples/p2d'


@pytest.fixture
def inputs():
    return (read_json(P/'CASE-006.json'),read_json(D/'CASE-006.obligations.json'),read_json(D/'CASE-006.task-inventory.json'),read_jsonl(P/'CASE-006.actual.jsonl'))


def run(inputs):
    case,contract,manifest,rows=inputs
    tasks,inv=task_inventory(manifest,case,hashlib.sha256((P/'CASE-006.actual.jsonl').read_bytes()).hexdigest())
    quality=evaluate(rows,oracle_from_case(case),expected_inventory=inv)
    obs,source=build_obligations(case,contract,snapshot=D/'reviewed_sources')
    return evaluate_test_obligations(quality,case,tasks,obs,source)


def test_actual_case(inputs):
    result=run(inputs); b,c=result['baseline'],result['candidate']
    assert result['review_status_counts']=={'covered':0,'partial':3,'missing':3,'unknown':2}
    assert b['planned_coverage']==c['planned_coverage']==1
    assert b['resolved_plan_coverage']==1 and c['resolved_plan_coverage']==0
    assert b['verified_behavior_coverage'] is c['verified_behavior_coverage'] is None
    assert len(c['existing_test_write_paths'])==2
    assert c['new_test_create_paths']==['tests/unit/UsersView.test.ts']
    assert c['creation_necessity_verified'] is False
    assert len(c['code_change_test_hints'])==2
    assert c['outside_allowed_test_writes']==c['forbidden_write_hits']==[]
    assert all(r['behavior_verified'] is False for r in c['obligations'])
    assert [r['plan_status'] for r in c['obligations']]==['write_planned_unresolved_or_partial']*6+['scope_verification_required']*2
    assert result['write_authorization_granted'] is False


def test_code_change_hints_are_not_writes(inputs):
    case,contract,manifest,rows=inputs
    # A test task returning a no-op does not grant write intent, even with test hints.
    for row in rows[-2:]:
        pair=row['surface_shadow']; c=pair['candidate']; c['execution_disposition']='no_change_required'; c['create_files']=[]
        b=pair['baseline']; pair['diff']['execution_disposition']['candidate']='no_change_required'
        pair['diff']['create_files']={'added':[],'removed':b['create_files'],'shared':[]}
    result=run(inputs)['candidate']
    assert result['code_change_test_hints']
    assert result['test_write_paths']==[] and result['planned_coverage']==0


def test_missing_test_row_unknown(inputs):
    inputs[3].pop()
    c=run(inputs)['candidate']
    assert c['missing_test_task_ids']==['TASK-006']
    assert c['planned_coverage'] is None and c['resolved_plan_coverage'] is None


def test_blocked_candidate_unknown(inputs):
    inputs[3][-1]['surface_shadow'].update(comparable=False,reason='surface_candidate_unavailable',candidate=None,diff=None,resolver_invoked=False)
    c=run(inputs)['candidate']
    assert c['planned_coverage'] is None and c['missing_test_task_ids']==['TASK-006']


@pytest.mark.parametrize('field,value',[('revision','a'*40),('case_id','CASE-999'),('report_sha256','b'*64)])
def test_manifest_identity(inputs,field,value):
    inputs[2][field]=value
    with pytest.raises(QualityInputError):run(inputs)


def test_unknown_task_kind(inputs):
    inputs[2]['tasks']['TASK-005']='unknown'
    with pytest.raises(QualityInputError):run(inputs)


@pytest.mark.parametrize('field,value',[('behavior','wrong'),('behavior_index',2),('kind','guess'),('review_status','pass'),('write_groups',[['src/stores/users.ts']])])
def test_bad_obligation(inputs,field,value):
    inputs[1]['obligations'][0][field]=value
    with pytest.raises(QualityInputError):run(inputs)


def test_missing_behavior(inputs):
    inputs[1]['obligations'].pop()
    with pytest.raises(QualityInputError,match='incomplete acceptance'):run(inputs)


def test_review_requires_citation(inputs):
    inputs[1]['obligations'][2]['citations']=[]
    with pytest.raises(QualityInputError,match='citation'):run(inputs)


@pytest.mark.parametrize('field,value',[('start_line',0),('end_line',500),('contains','nonexistent'),('path','../unsafe')])
def test_source_anchor_validation(inputs,field,value):
    inputs[1]['obligations'][2]['citations'][0][field]=value
    with pytest.raises(QualityInputError):run(inputs)


def test_source_digest(inputs,tmp_path):
    case,contract,_,_=inputs
    shutil.copytree(D/'reviewed_sources',tmp_path/'sources')
    f=tmp_path/'sources/tests/unit/usersStore.test.ts';f.write_bytes(f.read_bytes()+b'\n')
    with pytest.raises(QualityInputError,match='digest mismatch'):build_obligations(case,contract,snapshot=tmp_path/'sources')


def test_required_groups_and_alternatives(inputs):
    inputs[1]['obligations'][0]['write_groups']=[['tests/unit/UsersView.test.ts','tests/e2e/users.spec.ts'],['tests/unit/UsersView.pagination.test.ts']]
    c=run(inputs)['candidate']
    assert c['planned_count']==5 and c['obligations'][0]['plan_status']=='missing_write_plan'


def test_existing_creation_rejected(inputs):
    pair=inputs[3][-1]['surface_shadow']; c=pair['candidate']; b=pair['baseline']; c['create_files'].append('tests/unit/usersStore.test.ts')
    pair['diff']['create_files']={'added':['tests/unit/usersStore.test.ts'],'removed':[],'shared':b['create_files']}
    with pytest.raises(QualityInputError,match='already exists'):run(inputs)


def test_new_path_requires_create_intent(inputs):
    pair=inputs[3][-1]['surface_shadow']; c=pair['candidate']; b=pair['baseline']; c['create_files']=[]
    pair['diff']['create_files']={'added':[],'removed':b['create_files'],'shared':[]}
    with pytest.raises(QualityInputError,match='missing create intent'):run(inputs)


def test_scope_invariant_not_proven(inputs):
    c=run(inputs)['candidate']
    assert all(r['plan_status']=='scope_verification_required' for r in c['obligations'][-2:])


def test_reviewed_reuse_not_execution(inputs):
    o=inputs[1]['obligations'][5]; o['review_status']='covered';o['write_groups']=[]
    c=run(inputs)['candidate'];r=c['obligations'][5]
    assert r['plan_status']=='reviewed_reuse_pending_execution' and r['behavior_verified'] is False


def test_git_committed_source_ignores_worktree(inputs,tmp_path):
    case,contract,_,_=inputs
    repo=tmp_path/'repo';repo.mkdir()
    shutil.copytree(D/'reviewed_sources/tests',repo/'tests')
    def git(*a):return subprocess.check_output(['git','-C',str(repo),*a]).decode().strip()
    git('init','-q');git('add','.');git('-c','user.name=Test','-c','user.email=test@example.invalid','commit','-qm','fixture')
    rev=git('rev-parse','HEAD');case['base_commit_sha']=contract['revision']=rev
    contract['test_inventory']={str(p.relative_to(repo)).replace('\\','/'):blob_sha(p.read_bytes()) for p in (repo/'tests').rglob('*.ts')}
    (repo/'tests/unit/usersStore.test.ts').write_text('modified working tree')
    obs,source=build_obligations(case,contract,repository=repo)
    assert len(obs)==8 and source.repository==repo
    contract['test_inventory'].pop('tests/unit/usersStore.test.ts')
    with pytest.raises(QualityInputError,match='committed tree'):build_obligations(case,contract,repository=repo)


def test_cli(tmp_path):
    output=tmp_path/'result.json'
    args=['--report',str(P/'CASE-006.actual.jsonl'),'--case',str(P/'CASE-006.json'),'--obligations',str(D/'CASE-006.obligations.json'),'--task-inventory',str(D/'CASE-006.task-inventory.json'),'--reviewed-sources',str(D/'reviewed_sources'),'--output',str(output)]
    assert main(args)==0
    r=json.loads(output.read_text());assert r['verdict']=='target_set_failed' and r['inventory_source']=='report_bound_task_manifest'
    assert r['test_obligations']['candidate']['resolved_plan_coverage']==0
    assert main(args)==1
