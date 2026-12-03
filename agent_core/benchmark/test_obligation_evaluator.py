"""P2d: offline behavioral test-obligation review, never a runtime permission gate."""
from __future__ import annotations

import hashlib
import subprocess
from pathlib import Path

from agent_core.benchmark.agentic_quality_evaluator import (
    forbidden_hits, hexid, oracle_from_case, paths, require,
)

KINDS = {'investigation', 'code_change', 'test', 'verification'}
REVIEW_STATES = {'covered', 'partial', 'missing', 'unknown'}


def blob_sha(data: bytes) -> str:
    return hashlib.sha1(f'blob {len(data)}\0'.encode() + data).hexdigest()


def _keys(obj, expected, label):
    require(isinstance(obj, dict) and set(obj) == set(expected), f'{label}: invalid fields')


def _identity(obj, case):
    require(type(obj.get('schema_version')) is int and obj['schema_version'] == 1
            and obj.get('case_id') == case['case_id']
            and obj.get('revision') == case['base_commit_sha'], 'P2d identity mismatch')


def task_inventory(manifest, case, report_sha256):
    _keys(manifest, {'schema_version','case_id','revision','report_sha256','source','tasks'}, 'task inventory')
    _identity(manifest, case)
    hexid(report_sha256,64,'report digest')
    require(manifest['report_sha256'] == report_sha256, 'task inventory report digest mismatch')
    require(isinstance(manifest['source'], str) and bool(manifest['source'].strip()), 'inventory provenance required')
    tasks=manifest['tasks']
    require(isinstance(tasks,dict) and bool(tasks) and all(isinstance(k,str) and k and v in KINDS for k,v in tasks.items()), 'invalid task inventory')
    return tasks, {'investigation':{k for k,v in tasks.items() if v=='investigation'},
                   'change_surface':{k for k,v in tasks.items() if v in {'code_change','test'}}}


class ReviewedSources:
    """Review fixture or immutable Git revision; never reads working-tree source."""
    def __init__(self, *, revision, inventory, repository=None, snapshot=None):
        require((repository is None) != (snapshot is None), 'choose repository or reviewed snapshot')
        self.revision=revision
        self.inventory=inventory
        self.repository=repository
        self.snapshot=snapshot
        if repository is not None:
            actual=self._git('ls-tree','-r','-z',revision,'--','tests').split(b'\0')
            self.tree={}
            for row in actual:
                if not row: continue
                meta,name=row.split(b'\t',1); mode,kind,sha=meta.decode('ascii').split()
                if kind=='blob': self.tree[name.decode('utf-8')]=sha
            require(self.tree==inventory,'reviewed test inventory differs from committed tree')
        else:
            self.tree=dict(inventory)

    def _git(self,*args):
        result=subprocess.run(['git','-C',str(self.repository),*args],capture_output=True,check=False,timeout=30)
        require(result.returncode==0, 'cannot read committed repository revision')
        return result.stdout

    def read(self,path):
        require(path in self.tree, f'{path}: not in reviewed test inventory')
        if self.repository is not None:
            data=self._git('show',f'{self.revision}:{path}')
        else:
            target=(Path(self.snapshot)/path).resolve()
            require(target.is_relative_to(Path(self.snapshot).resolve()), 'snapshot path escapes root')
            data=target.read_bytes()
        require(blob_sha(data)==self.tree[path], f'{path}: reviewed source digest mismatch')
        return data.decode('utf-8').splitlines()


def build_obligations(case, contract, *, repository=None, snapshot=None):
    """Acceptance behavior inventory + explicit reviewer mapping. No heuristic claims of coverage."""
    _keys(contract, {'schema_version','case_id','revision','review_source','test_inventory','obligations'}, 'obligation contract')
    _identity(contract,case)
    require(isinstance(contract['review_source'],str) and bool(contract['review_source'].strip()),'review provenance required')
    inventory=contract['test_inventory']; require(isinstance(inventory,dict),'invalid test inventory')
    paths(list(inventory),'test inventory paths')
    require(all(p.startswith('tests/') for p in inventory),'inventory restricted to tests/')
    for sha in inventory.values(): hexid(sha,40,'review blob')
    source=ReviewedSources(revision=case['base_commit_sha'],inventory=inventory,repository=repository,snapshot=snapshot)
    behaviors=case['expectation']['expected_behaviors']
    require(isinstance(behaviors,list) and bool(behaviors) and all(isinstance(b,str) and b for b in behaviors),'invalid acceptance behaviors')
    o=oracle_from_case(case); allowed=o['allowed_change']
    obligations=contract['obligations']; require(isinstance(obligations,list) and len(obligations)==len(behaviors),'incomplete acceptance behavior mapping')
    result=[]; seen=set()
    for item in obligations:
        _keys(item,{'id','behavior_index','behavior','kind','review_status','review_note','citations','write_groups','protected_paths'},'obligation')
        idx=item['behavior_index']; oid=item['id']
        require(type(idx) is int and 1<=idx<=len(behaviors) and idx not in seen and oid==f'B{idx:02d}' and item['behavior']==behaviors[idx-1], 'behavior mapping mismatch')
        seen.add(idx)
        require(item['kind'] in {'behavior_test','scope_invariant'},'invalid obligation kind')
        require(item['review_status'] in REVIEW_STATES and isinstance(item['review_note'],str) and bool(item['review_note'].strip()),'invalid review status/note')
        groups=item['write_groups']; require(isinstance(groups,list),'invalid write groups')
        normalized=[]
        for group in groups:
            g=paths(group,'write alternatives'); require(bool(g) and g<=allowed and all(p.startswith('tests/') for p in g),'write alternatives not allowed by case'); normalized.append(sorted(g))
        require(len({tuple(g) for g in normalized})==len(normalized),'duplicate write group')
        protected=paths(item['protected_paths'],'protected paths')
        if item['kind']=='scope_invariant':
            require(bool(protected) and not normalized,'scope invariant needs protected paths, not test write groups')
        else:
            require(not protected and (bool(normalized) or item['review_status']=='covered'),'behavior needs write alternatives or reviewed reuse')
        citations=item['citations']; require(isinstance(citations,list),'invalid citations')
        if item['review_status'] in {'partial','covered'}: require(bool(citations),'positive coverage review needs source citation')
        for c in citations:
            _keys(c,{'path','start_line','end_line','contains'},'review citation')
            lines=source.read(c['path']); a,b=c['start_line'],c['end_line']
            require(type(a) is int and type(b) is int and 1<=a<=b<=len(lines),'invalid review window')
            require(isinstance(c['contains'],str) and bool(c['contains']) and c['contains'] in '\n'.join(lines[a-1:b]),'review anchor mismatch')
        result.append({**item,'write_groups':normalized,'protected_paths':sorted(protected)})
    return sorted(result,key=lambda x:x['behavior_index']),source


def _side(quality, tasks, obligations, source, side, oracle):
    surf=quality['change_surface']; projections={}
    for row in surf['tasks']:
        tid=row['task_id']; p=row[f'{side}_projection']
        require(tid in tasks and tasks[tid] in {'test','code_change'},'surface task type mismatch')
        if p is not None: projections[tid]=p
    expected={tid for tid,t in tasks.items() if t in {'test','code_change'}}
    test_ids={tid for tid,t in tasks.items() if t=='test'}
    missing=expected-set(projections)
    missing_test=test_ids-set(projections)
    ready_writes=set(); tentative=set(); hints=set(); creates=set(); all_writes=set()
    for tid,p in projections.items():
        tests=set(p['tests']); created=set(p['create_files']); targets=set(p['implementation_targets'])
        if tasks[tid]=='code_change':
            hints|=tests; all_writes|=targets
            require(not created,'code change task must not create test files')
            continue
        require(not targets,'test task must not carry production targets')
        if p['execution_disposition']!='change_required': continue
        all_writes|=tests; creates|=created
        (tentative if p['unresolved_count'] else ready_writes).update(tests)
        require(created<=tests,'create target outside tests')
        require(all(p.startswith('tests/') for p in tests),'test write outside reviewed tests root')
        require(not (created & set(source.tree)),'create target already exists in reviewed revision')
        require(not (tests-created-set(source.tree)),'new test path missing create intent')
    proposed=ready_writes|tentative
    reports=[]
    for o in obligations:
        groups=o['write_groups']
        matches=[sorted(set(g)&proposed) for g in groups]
        ready_matches=[sorted(set(g)&ready_writes) for g in groups]
        # Missing task rows make absent plan matches unknown, not false negatives.
        if o['kind']=='scope_invariant':
            hits=sorted(forbidden_hits(all_writes,set(o['protected_paths'])))
            state='planned_scope_violation' if hits else 'scope_verification_required'
        else:
            hits=[]
            if o['review_status']=='covered' and not groups: state='reviewed_reuse_pending_execution'
            elif not missing_test and all(ready_matches): state='write_planned'
            elif all(matches): state='write_planned_unresolved_or_partial'
            elif missing_test: state='unknown_incomplete_plan'
            else: state='missing_write_plan'
        reports.append({'id':o['id'],'behavior':o['behavior'],'kind':o['kind'],'review_status':o['review_status'],
                        'review_note':o['review_note'],'citations':o['citations'],'write_groups':groups,
                        'matched_write_paths_by_group':matches,'resolved_write_paths_by_group':ready_matches,
                        'protected_path_hits':hits,'plan_status':state,'behavior_verified':False})
    behavior=[r for r in reports if r['kind']=='behavior_test']
    planned=sum(r['plan_status'] in {'write_planned','write_planned_unresolved_or_partial','reviewed_reuse_pending_execution'} for r in behavior)
    resolved=sum(r['plan_status'] in {'write_planned','reviewed_reuse_pending_execution'} for r in behavior)
    return {'missing_surface_task_ids':sorted(missing),'missing_test_task_ids':sorted(missing_test),
            'test_write_paths':sorted(proposed),'resolved_test_write_paths':sorted(ready_writes),'tentative_test_write_paths':sorted(tentative-ready_writes),
            'code_change_test_hints':sorted(hints),'existing_test_write_paths':sorted(proposed&set(source.tree)),
            'new_test_create_paths':sorted(creates),'creation_necessity_verified':False,
            'outside_allowed_test_writes':sorted(proposed-oracle['allowed_change']),
            'forbidden_write_hits':sorted(forbidden_hits(all_writes,oracle['forbidden_change'])),
            'obligations':reports,'behavior_obligation_count':len(behavior),'planned_count':planned,
            'planned_coverage':None if missing_test or not behavior else planned/len(behavior),
            'resolved_plan_count':resolved,'resolved_plan_coverage':None if missing_test or not behavior else resolved/len(behavior),
            'verified_behavior_coverage':None}


def evaluate_test_obligations(quality, case, tasks, obligations, source):
    require(quality['case_id']==case['case_id'] and quality['revision']==case['base_commit_sha'],'quality report identity mismatch')
    oracle=oracle_from_case(case)
    b=_side(quality,tasks,obligations,source,'baseline',oracle)
    c=_side(quality,tasks,obligations,source,'candidate',oracle)
    return {'schema_version':1,'case_id':case['case_id'],'revision':case['base_commit_sha'],
            'review_evidence_source':'committed_git_tree' if source.repository is not None else 'bundled_review_snapshot',
            'review_status_counts':{s:sum(o['review_status']==s for o in obligations) for s in sorted(REVIEW_STATES)},
            'baseline':b,'candidate':c,'semantic_correctness_verified':False,'write_authorization_granted':False,
            'limitations':['manual source review, not automatic test semantics inference',
                           'path plan coverage is not assertion or execution coverage',
                           'test task type comes from report-bound inventory, not filename inference',
                           'scope invariants require independent diff/protocol verification',
                           'new test creation is proposed, not proven necessary']}
