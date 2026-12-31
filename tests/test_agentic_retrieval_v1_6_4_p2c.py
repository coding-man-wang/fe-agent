import copy
import json
from pathlib import Path

import pytest

from agent_core.benchmark.agentic_quality_evaluator import (
    QualityInputError, evaluate, evidence_metrics, forbidden_hits, inventory_from_trace,
    metrics, oracle_from_case, read_json, read_jsonl, surface_metrics,
)
from apps.agent_cli.evaluate_agentic_quality_v1_6 import main

ROOT = Path(__file__).resolve().parents[1] / 'examples' / 'p2c'


@pytest.fixture
def case():
    return read_json(ROOT / 'CASE-006.json')


@pytest.fixture
def oracle(case):
    return oracle_from_case(case)


@pytest.fixture
def rows():
    return read_jsonl(ROOT / 'CASE-006.actual.jsonl')


def test_real_regression(rows, oracle):
    r=evaluate(rows,oracle)
    assert r['verdict']=='target_set_failed'
    assert r['investigation']['coverage']['comparable']==1
    assert r['change_surface']['coverage']['comparable']==5
    assert r['investigation']['candidate_observed']['evidence']['required_recall']==1
    assert r['investigation']['candidate_observed']['target_role_proxy']['recall']==0
    assert r['change_surface']['baseline_observed']['production_targets']['recall']==1
    c=r['change_surface']['candidate_observed']
    assert c['production_targets']['recall']==0
    assert c['production_targets']['fn']==['src/stores/users.ts','src/views/UsersView.vue']
    assert c['tests']['required_metrics'] is None
    assert len(c['tests']['paths'])==3
    assert c['dispositions']['insufficient_evidence']==2
    assert c['dispositions']['no_change_required']==1
    assert r['cost']['surface_elapsed_ms']['known_sum']==353386.46
    assert r['cost']['investigation_reported_tokens']['known_sum']==34135
    assert r['surface_target_missing_attribution']['read_but_no_target_role']==c['production_targets']['fn']
    assert r['write_authorization_granted'] is False


def test_blocked_surface_not_empty(rows,oracle):
    p=rows[1]['surface_shadow'];p.update(comparable=False,reason='surface_candidate_unavailable',candidate=None,diff=None,resolver_invoked=False)
    r=evaluate(rows,oracle);s=r['change_surface']
    assert r['verdict']=='incomplete'
    assert s['candidate_complete_observed'] is None
    assert s['tasks'][0]['candidate_targets'] is None
    assert s['coverage']['comparable']==4
    assert s['baseline_paired_subset'] is not None


def test_blocked_investigation_not_empty(rows,oracle):
    p=rows[0]['artifact_pair'];p.update(comparable=False,reason='pair_candidate_not_ready',candidate=None)
    rows[0]['artifact_ready']=False
    r=evaluate(rows[:1],oracle)
    assert r['verdict']=='incomplete'
    assert r['investigation']['candidate_observed'] is None
    assert r['investigation']['tasks'][0]['candidate_targets'] is None


def test_missing_surface(rows,oracle):
    r=evaluate(rows[:1],oracle)
    assert r['change_surface']['candidate_observed'] is None
    assert r['verdict']=='incomplete'


@pytest.mark.parametrize('field,value',[('revision','b'*40),('mode','active'),('ablation',{}),('task_id','')])
def test_invalid_row_identity(rows,oracle,field,value):
    rows[0][field]=value
    with pytest.raises(QualityInputError): evaluate(rows,oracle)


def test_duplicate_task(rows,oracle):
    with pytest.raises(QualityInputError,match='duplicate'): evaluate(rows+[rows[0]],oracle)


@pytest.mark.parametrize('field,value',[('write_authorization_granted',True),('semantic_correctness_verified',True),('schema_version',2)])
def test_pair_flags(rows,oracle,field,value):
    rows[1]['surface_shadow'][field]=value
    with pytest.raises(QualityInputError): evaluate(rows,oracle)


@pytest.mark.parametrize('field,value',[('candidate_sha256','f'*64),('baseline_sha256','f'*64),('candidate_run_id','other'),('task_id','missing')])
def test_upstream_link(rows,oracle,field,value):
    rows[1]['surface_shadow']['upstream_pairs'][0][field]=value
    with pytest.raises(QualityInputError): evaluate(rows,oracle)


def test_wrong_diff(rows,oracle):
    rows[1]['surface_shadow']['diff']['implementation_targets']['removed']=[]
    with pytest.raises(QualityInputError,match='diff'): evaluate(rows,oracle)


def test_wrong_input_digest(rows,oracle):
    rows[1]['surface_shadow']['input_sha256']['investigations']=['f'*64]
    with pytest.raises(QualityInputError,match='digest'): evaluate(rows,oracle)


def test_projection_role_mismatch(rows,oracle):
    rows[0]['artifact_pair']['candidate']['candidate_targets']=['src/stores/users.ts']
    with pytest.raises(QualityInputError,match='projection'): evaluate(rows,oracle)


def test_projection_identity_mismatch(rows,oracle):
    rows[0]['artifact_pair']['candidate']['identity']['scope_sha256']='f'*64
    with pytest.raises(QualityInputError,match='pair mismatch'): evaluate(rows,oracle)


def test_trace_inventory(rows,oracle):
    trace=[{'event_type':'investigation_recorded' if i==0 else 'surface_resolved','task_id':r['task_id']} for i,r in enumerate(rows)]
    inv=inventory_from_trace(trace)
    r=evaluate(rows,oracle,expected_inventory=inv)
    assert r['change_surface']['coverage']['inventory_verified']
    r=evaluate(rows[:-1],oracle,expected_inventory=inv)
    assert r['verdict']=='incomplete'
    assert r['change_surface']['coverage']['missing_task_ids']==['TASK-006']


def test_no_oracle_from_candidate(case):
    case['expectation']['expected_change_files']=[]
    with pytest.raises(QualityInputError): oracle_from_case(case)


def test_legacy_case(case):
    case['schema_version']=1;case['expectation']={'expected_files':['src/a.ts'],'forbidden_files':['src/b.ts']}
    o=oracle_from_case(case)
    assert o['required_targets']==o['required_context']=={'src/a.ts'}
    assert o['forbidden_context']==set()


def test_forbidden_directory(oracle):
    assert forbidden_hits({'src/router/index.ts','src/router2/index.ts'},oracle['forbidden_change'])=={'src/router/index.ts'}
    m=surface_metrics({'src/router/index.ts'},oracle)
    assert not m['target_set_passed']
    assert m['forbidden_hits']==['src/router/index.ts']


def test_unknown_context_not_automatic_fp(oracle):
    e=evidence_metrics({'src/a.ts'},oracle)
    assert e['unclassified_paths']==['src/a.ts']
    assert e['forbidden_hits']==[]


def test_allowed_optional_precision(oracle):
    e=oracle['required_targets'];a={'tests/e2e/users.spec.ts'}
    m=surface_metrics(e|a,oracle)
    assert m['target_set_passed'] and m['precision']==2/3 and m['allowed_extra']==list(a)


def test_empty_metric():
    assert metrics(set(),set())['recall']==1
    assert metrics(set(),{'a'})['precision']==0


def test_supplement(case,rows):
    s={'schema_version':1,'case_id':case['case_id'],'revision':case['base_commit_sha'],'required_test_targets':['tests/e2e/users.spec.ts']}
    r=evaluate(rows,oracle_from_case(case,s))
    assert r['change_surface']['candidate_observed']['tests']['required_metrics']['recall']==1
    s['revision']='f'*40
    with pytest.raises(QualityInputError): oracle_from_case(case,s)


def test_cli(tmp_path):
    output=tmp_path/'report.json';args=['--report',str(ROOT/'CASE-006.actual.jsonl'),'--case',str(ROOT/'CASE-006.json'),'--output',str(output)]
    assert main(args+['--strict'])==2
    assert json.loads(output.read_text())['verdict']=='target_set_failed'
    assert main(args)==1  # no overwrite
    assert main(args[:-1]+[str(ROOT/'CASE-006.json')])==1


def test_invalid_jsonl(tmp_path):
    p=tmp_path/'bad.jsonl';p.write_text('{}\nnot-json\n')
    with pytest.raises(QualityInputError,match=':2:'): read_jsonl(p)
