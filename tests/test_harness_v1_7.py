"""Deterministic v1.7 unit/integration tests; no provider calls or external repo."""
from pathlib import Path
from types import SimpleNamespace as NS
import hashlib
import json
import subprocess
from dataclasses import replace
import pytest

from agent_core.harness.run_control import (
    AuditLog, HarnessBlocked, RunControl, RunPolicy, activate, current_control,
    changed_paths, classify, digest, exclusive_session, head, inspect_session,
    path_set, safe_path, atomic_json,
)


def git(root,*args):
    return subprocess.check_output(['git','-C',str(root),*args], stderr=subprocess.STDOUT).decode().strip()


class Model:
    def __init__(self, data): self.data=data
    def model_dump(self, mode='json'): return self.data
    def model_dump_json(self): return json.dumps(self.data)
    def __getattr__(self,key): return self.data[key]


class Meter:
    def __init__(self): self.calls=[]
    def mark(self): return len(self.calls)
    def snapshot(self,start_index=0):
        calls=self.calls[start_index:]
        return {'calls':len(calls),'known_total_tokens':sum(x or 0 for x in calls),
                'usage_missing_calls':sum(x is None for x in calls), 'usage_complete':all(x is not None for x in calls)}


class Proposal:
    task_id='TASK-001'
    def __init__(self,path='a.txt',data=b'after\n'):
        self.patches=[NS(relative_path=path,after_sha256=hashlib.sha256(data).hexdigest())]
    def model_dump(self,mode='json'):
        return {'task_id':self.task_id,'patches':[vars(x) for x in self.patches]}


@pytest.fixture
def setup(tmp_path):
    repo=tmp_path/'repo';repo.mkdir();root=tmp_path/'agent';root.mkdir()
    git(repo,'init','-b','main');git(repo,'config','user.email','test@example.invalid');git(repo,'config','user.name','Harness Test')
    (repo/'a.txt').write_bytes(b'before\n');(repo/'protected').mkdir();(repo/'protected'/'b.txt').write_bytes(b'protected\n')
    git(repo,'add','.');git(repo,'commit','-m','base')
    rev=head(repo)
    policy=RunPolicy(case_id='CASE-TEST',revision=rev,approved_paths=('a.txt',),protected_prefixes=('protected',),approval_mode='explicit_scope')
    meter=Meter();rid='1'*32
    run_root=root/'.fe-agent'/'benchmark'/'full_execution'/rid
    run_root.mkdir(parents=True)
    service=NS(fe_agent_root=root,benchmark_repository=repo,context_policy_mode='baseline',experimental_context_active=False,
               model_usage_meter=meter,run_id=rid,run_root=run_root)
    case=NS(case_id='CASE-TEST',base_commit_sha=rev)
    def control(**kwargs):
        pol=kwargs.pop('policy',policy)
        ctl=RunControl(root=root,repository=repo,policy=pol,**kwargs)
        ctl.bind(service,case);ctl.task_start(NS(task_id='TASK-001',task_type='code_change'),rev)
        return ctl
    return NS(repo=repo,root=root,rev=rev,policy=policy,meter=meter,service=service,case=case,control=control)


def workspace(s, ctl):
    wt=ctl.run_root/'worktrees'/'test';wt.parent.mkdir(parents=True,exist_ok=True)
    git(s.repo,'worktree','add','-b','harness-test',str(wt),s.rev)
    return NS(status='ready',task_id='TASK-001',proposal_id='2'*64,base_commit_sha=s.rev,
              repository_root=str(s.repo),worktree_path=str(wt),branch_name='harness-test',workspace_id='3'*64)


@pytest.mark.parametrize('path',['../x','/a','a//b','a\\b','a/../b','C:/foo','a/.git/x','a/.fe-agent/b','a/CON.txt','a/b.','a/b ','a\x00b'])
def test_invalid_paths(path):
    with pytest.raises(ValueError): safe_path(path)


def test_case_alias_and_protected():
    with pytest.raises(ValueError): path_set(['a','A'])
    with pytest.raises(ValueError): RunPolicy('C','a'*40,approved_paths=['src/X'],protected_prefixes=['SRC'])
    p=RunPolicy('C','a'*40,approved_paths=['src2/x'],protected_prefixes=['src'])
    assert p.permits(['src2/x']) and not p.permits(['src/a']) and not p.permits([])


@pytest.mark.parametrize('changes',[{'max_total_tokens':True},{'max_unknown_attempts':-1},{'max_elapsed_seconds':float('inf')},{'approval_mode':'always'},{'max_task_attempts':41}])
def test_invalid_policy(changes):
    with pytest.raises(ValueError): RunPolicy('C','a'*40,**changes)


def test_context_scope(setup):
    ctl=setup.control()
    assert current_control() is None
    with activate(ctl):
        assert current_control() is ctl
        with pytest.raises(RuntimeError):
            with activate(ctl): pass
    assert current_control() is None


def test_audit_tamper(tmp_path):
    p=tmp_path/'events.jsonl';a=AuditLog(p);a.append('first',k=1);a.append('second')
    assert len(AuditLog.read(p))==2
    p.write_bytes(p.read_bytes().replace(b'"k":1',b'"k":2'))
    with pytest.raises(ValueError,match='chain'): AuditLog.read(p)


def test_audit_partial_tail(tmp_path):
    p=tmp_path/'events.jsonl';a=AuditLog(p);a.append('first');p.write_bytes(p.read_bytes()+b'{')
    with pytest.raises(ValueError,match='tail'): AuditLog.read(p)


def test_lock(tmp_path):
    with exclusive_session(tmp_path):
        with pytest.raises(HarnessBlocked,match='session_busy'):
            with exclusive_session(tmp_path): pass
    with exclusive_session(tmp_path): pass


def test_dirty_source(setup):
    (setup.repo/'a.txt').write_text('dirty')
    ctl=RunControl(root=setup.root,repository=setup.repo,policy=setup.policy)
    with pytest.raises(HarnessBlocked,match='source_revision_or_dirty'): ctl.bind(setup.service,setup.case)


def test_call_budget(setup):
    s=setup;ctl=s.control(policy=replace(s.policy,max_task_attempts=1))
    assert ctl.before_provider(s.meter,Model({'a':1}))>0
    s.meter.calls.append(100)
    ctl.check('already_paid')
    with pytest.raises(HarnessBlocked,match='task_attempt_budget'): ctl.before_provider(s.meter,Model({}))
    with pytest.raises(HarnessBlocked,match='task_attempt_budget'): ctl.check('before_commit')


def test_token_overshoot_at_boundary(setup):
    s=setup;ctl=s.control(policy=replace(s.policy,max_task_tokens=50))
    s.meter.calls.append(51)
    with pytest.raises(HarnessBlocked,match='task_token_budget'): ctl.task_start(NS(task_id='T2',task_type='test'),s.rev)


def test_missing_usage(setup):
    s=setup;ctl=s.control(policy=replace(s.policy,max_unknown_attempts=0));s.meter.calls.append(None)
    with pytest.raises(HarnessBlocked,match='unknown_usage_budget'): ctl.check('before_apply')


def test_request_limit(setup):
    s=setup;ctl=s.control(policy=replace(s.policy,max_request_bytes=20))
    with pytest.raises(HarnessBlocked,match='request_byte_budget'): ctl.before_provider(s.meter,Model({'large':'x'*30}))
    assert s.meter.mark()==0


def test_timeout(setup):
    s=setup;clock=[0];ctl=s.control(policy=replace(s.policy,max_elapsed_seconds=10,max_provider_seconds=8),clock=lambda:clock[0])
    clock[0]=7;assert ctl.before_provider(s.meter,Model({}))==3
    clock[0]=10
    with pytest.raises(HarnessBlocked,match='elapsed_budget'): ctl.check('commit')


def test_deny_approval(setup):
    s=setup;ctl=s.control(policy=replace(s.policy,approval_mode='deny'))
    with pytest.raises(HarnessBlocked,match='approval_required'): ctl.authorize(Proposal(),NS(proposal_id='2'*64),s.rev)
    assert not ctl.approvals


def test_scope_denial(setup):
    s=setup;ctl=s.control()
    with pytest.raises(HarnessBlocked,match='proposal_scope_denied'): ctl.authorize(Proposal('protected/b.txt'),NS(proposal_id='2'*64),s.rev)


def test_human_denial(setup):
    s=setup;ctl=s.control(policy=replace(s.policy,approval_mode='interactive'),approver=lambda *args:False)
    with pytest.raises(HarnessBlocked,match='approval_denied'): ctl.authorize(Proposal(),NS(proposal_id='2'*64),s.rev)
    assert not list(ctl.directory.rglob('receipt.json'))


def test_proposal_mutated_during_approval(setup):
    s=setup;p=Proposal();r=NS(proposal_id='2'*64)
    def approver(*args):
        p.patches[0].after_sha256='f'*64;return True
    ctl=s.control(policy=replace(s.policy,approval_mode='interactive'),approver=approver)
    with pytest.raises(HarnessBlocked,match='proposal_changed_during_approval'): ctl.authorize(p,r,s.rev)


def test_real_git_apply_commit_guard(setup):
    s=setup;ctl=s.control();p=Proposal();r=NS(proposal_id='2'*64);w=workspace(s,ctl)
    ctl.authorize(p,r,s.rev);ctl.before_apply(w,p,r)
    root=Path(w.worktree_path);(root/'a.txt').write_bytes(b'after\n')
    ctl.before_commit(w,p,r,s.rev);git(root,'add','a.txt');git(root,'commit','-m','test')
    ctl.after_commit(w,p,r,s.rev,NS(parent_sha=s.rev,commit_sha=head(root)))
    assert head(s.repo)==s.rev and not changed_paths(s.repo)
    assert any(x['event']=='commit_observed' for x in ctl.audit.events)


def test_scope_drift_at_commit(setup):
    s=setup;ctl=s.control();p=Proposal();r=NS(proposal_id='2'*64);w=workspace(s,ctl)
    ctl.authorize(p,r,s.rev);ctl.before_apply(w,p,r)
    root=Path(w.worktree_path);(root/'a.txt').write_bytes(b'after\n');(root/'new.txt').write_bytes(b'extra')
    with pytest.raises(HarnessBlocked,match='actual_write_scope_mismatch'): ctl.before_commit(w,p,r,s.rev)


def test_after_hash_drift(setup):
    s=setup;ctl=s.control();p=Proposal();r=NS(proposal_id='2'*64);w=workspace(s,ctl)
    ctl.authorize(p,r,s.rev);ctl.before_apply(w,p,r);(Path(w.worktree_path)/'a.txt').write_bytes(b'wrong')
    with pytest.raises(HarnessBlocked,match='actual_after_hash_mismatch'): ctl.before_commit(w,p,r,s.rev)


def test_duplicate_apply(setup):
    s=setup;ctl=s.control();p=Proposal();r=NS(proposal_id='2'*64);w=workspace(s,ctl)
    ctl.authorize(p,r,s.rev);ctl.before_apply(w,p,r)
    with pytest.raises(HarnessBlocked,match='duplicate_or_dirty_apply'): ctl.before_apply(w,p,r)


def test_modified_approved_proposal(setup):
    s=setup;ctl=s.control();p=Proposal();r=NS(proposal_id='2'*64);w=workspace(s,ctl)
    ctl.authorize(p,r,s.rev);p.patches[0].after_sha256='f'*64
    with pytest.raises(HarnessBlocked,match='approval_binding_mismatch'): ctl.before_apply(w,p,r)


def test_checkpoint_and_summary(setup):
    s=setup;ctl=s.control();data={'run_id':s.service.run_id,'case_id':s.case.case_id,'base_commit_sha':s.rev,
       'status':'completed','tasks':[], 'evaluation':{'status':'passed','verification_passed':True,'hidden_acceptance_passed':True}}
    record=Model(data);p=s.root/'.fe-agent'/'benchmark'/'full_execution'/'runs'/(record.run_id+'.json')
    atomic_json(p,data);ctl.record_saved(record,p);out=ctl.finish(record)
    assert out['verdict']['category']=='accepted'
    assert inspect_session(s.root,ctl.session_id)['checkpoint_matches_native_record']
    data['status']='running';atomic_json(p,data)
    assert not inspect_session(s.root,ctl.session_id)['checkpoint_matches_native_record']


@pytest.mark.parametrize('record,category',[
    ({'status':'failed','error':'harness_v17:task_token_budget'},'policy_block'),
    ({'status':'failed','tasks':[{'status':'failed','verification_status':'failed'}]},'verification'),
    ({'status':'failed','tasks':[{'status':'failed','unresolved_execution_obligation_ids':['O1']}]},'evidence_or_obligation'),
    ({'status':'completed','evaluation':{'status':'failed','failure_reasons':['missing_required_impact']}},'acceptance'),
    ({'status':'running'},'unfinished'),
    ({'status':'failed','tasks':[{'status':'failed','proposal_id':'x'}]},'execution_uncertain'),
    ({'status':'failed'},'unknown'),
])
def test_classification(record,category): assert classify(record)['category']==category


def test_unbound_identity_failure_remains_inspectable(setup):
    s=setup;ctl=RunControl(root=s.root,repository=s.repo,policy=s.policy)
    s.service.run_root=s.root/'wrong'
    with pytest.raises(HarnessBlocked,match='run_root_mismatch') as caught:
        ctl.bind(s.service,s.case)
    ctl.finish(error=caught.value)
    result=inspect_session(s.root,ctl.session_id)
    assert result['full_run_id'] is None and result['summary']['verdict']['code']=='run_root_mismatch'


def test_concurrent_meter_attempt_blocked(setup):
    s=setup;ctl=s.control()
    original=s.meter.snapshot
    s.meter.snapshot=lambda start_index=0: {**original(start_index),'in_flight_calls':1}
    with pytest.raises(HarnessBlocked,match='concurrent_provider_attempt'):
        ctl.before_provider(s.meter,Model({}))


def test_finished_native_run_over_budget_not_v17_accepted(setup):
    s=setup;clock=[0];ctl=s.control(policy=replace(s.policy,max_elapsed_seconds=1),clock=lambda:clock[0])
    clock[0]=2
    record=Model({'status':'completed','tasks':[], 'evaluation':{'status':'passed','verification_passed':True,'hidden_acceptance_passed':True}})
    summary=ctl.finish(record)
    assert summary['native_status']=='completed' and summary['verdict']['code']=='elapsed_budget'


def test_v181_legacy_policy_digest_unchanged(setup):
    s = setup
    legacy = s.policy.json()
    assert 'max_active_seconds' not in legacy
    assert 'max_approval_wait_seconds' not in legacy
    path = s.root / 'legacy_policy.json'
    atomic_json(path, legacy)
    assert digest(RunPolicy.load(path).json()) == digest(legacy)


def test_v181_two_approvals_exclude_wait_from_active_budget(setup):
    s = setup
    clock = [0]
    def approve(*args):
        clock[0] += 40
        return True
    ctl = s.control(policy=replace(s.policy, approval_mode='interactive',
        max_elapsed_seconds=200, max_active_seconds=20, max_approval_wait_seconds=60,
        max_provider_seconds=100), clock=lambda: clock[0], approver=approve)
    clock[0] = 5
    ctl.authorize(Proposal(), NS(proposal_id='2'*64), s.rev)
    clock[0] += 5
    ctl.authorize(Proposal(data=b'other\n'), NS(proposal_id='3'*64), s.rev)
    assert len(ctl.approvals) == 2
    assert ctl.before_provider(s.meter, Model({})) == 10
    assert len([e for e in ctl.audit.events if e['event']=='approval_wait_finished']) == 2
    summary = ctl.finish()
    assert summary['elapsed_seconds'] == 90
    assert summary['active_elapsed_seconds'] == 10
    assert summary['approval_wait_seconds'] == 80
    clock[0] += 10
    with pytest.raises(HarnessBlocked, match='active_elapsed_budget'):
        ctl.check('before_patch_apply')


@pytest.mark.parametrize('wall, wait_limit, waited, code', [
    (40, 60, 40, 'elapsed_budget'),
    (100, 30, 30, 'approval_wait_budget'),
])
def test_v181_expired_approval_never_creates_receipt(setup, wall, wait_limit, waited, code):
    s = setup
    clock = [0]
    def approve(*args):
        clock[0] += waited
        return True
    ctl = s.control(policy=replace(s.policy, approval_mode='interactive',
        max_elapsed_seconds=wall, max_active_seconds=20, max_approval_wait_seconds=wait_limit),
        clock=lambda: clock[0], approver=approve)
    with pytest.raises(HarnessBlocked, match=code):
        ctl.authorize(Proposal(), NS(proposal_id='2'*64), s.rev)
    assert not ctl.approvals and not ctl.applied
    assert not list(ctl.directory.rglob('receipt.json'))


def test_v181_approval_still_checks_token_budget(setup):
    s = setup
    clock = [0]
    def approve(*args):
        clock[0] += 40
        s.meter.calls.append(51)
        return True
    ctl = s.control(policy=replace(s.policy, approval_mode='interactive',
        max_elapsed_seconds=100, max_active_seconds=20, max_task_tokens=50),
        clock=lambda: clock[0], approver=approve)
    with pytest.raises(HarnessBlocked, match='task_token_budget'):
        ctl.authorize(Proposal(), NS(proposal_id='2'*64), s.rev)
    assert not list(ctl.directory.rglob('receipt.json'))
