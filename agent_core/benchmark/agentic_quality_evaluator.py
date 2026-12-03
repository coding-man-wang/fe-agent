"""Offline P2c evaluator. Never import from or supply oracle data to Agent Runtime."""
from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path
from typing import Any


class QualityInputError(ValueError):
    pass


def require(ok: bool, message: str) -> None:
    if not ok:
        raise QualityInputError(message)


def paths(value: Any, label: str) -> set[str]:
    require(isinstance(value, list), f"{label}: expected list")
    require(all(isinstance(p, str) and p and not p.startswith('/') and
                not any(x in p for x in ('\\', ':', '*', '?', '\x00')) and
                all(x not in ('', '.', '..') for x in p.split('/')) for p in value),
            f"{label}: invalid repository-relative path")
    require(len(set(value)) == len(value), f"{label}: duplicate path")
    return set(value)


def digest(value: Any) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False,
                                     separators=(',', ':')).encode()).hexdigest()


def hexid(value: Any, length: int, label: str) -> None:
    require(isinstance(value, str) and re.fullmatch(f'[0-9a-f]{{{length}}}', value) is not None,
            f"{label}: invalid digest")


def read_json(path: Path) -> dict:
    obj = json.loads(path.read_text(encoding='utf-8-sig'))
    require(isinstance(obj, dict), f'{path}: expected JSON object')
    return obj


def read_jsonl(path: Path) -> list[dict]:
    rows = []
    for i, line in enumerate(path.read_text(encoding='utf-8-sig').splitlines(), 1):
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except ValueError as exc:
            raise QualityInputError(f'{path}:{i}: invalid JSON') from exc
        require(isinstance(row, dict), f'{path}:{i}: expected JSON object')
        rows.append(row)
    require(bool(rows), f'{path}: empty report')
    return rows


def oracle_from_case(case: dict, supplement: dict | None = None) -> dict:
    version = case.get('schema_version', 1)
    require(version in (1, 2), 'unsupported BenchmarkCase schema')
    cid, rev = case.get('case_id'), case.get('base_commit_sha')
    require(isinstance(cid, str) and cid.startswith('CASE-'), 'invalid case id')
    hexid(rev, 40, 'case revision')
    e = case['expectation']
    required = paths(e['expected_files'] if version == 1 else e['required_context_files'], 'required context')
    targets = paths(e['expected_files'] if version == 1 else e['expected_change_files'], 'required targets')
    require(bool(required) and bool(targets), 'BenchmarkCase requires nonempty context and change oracle')
    useful = paths(e.get('useful_context_files', []) if version == 2 else [], 'useful context')
    forbidden_context = paths(e.get('forbidden_context_files', []) if version == 2 else [], 'forbidden context')
    allowed = paths(e.get('allowed_change_files', []) if version == 2 else [], 'allowed change')
    forbidden = paths(e.get('forbidden_files', []) if version == 1 else e.get('forbidden_change_files', []), 'forbidden change')
    require(not (forbidden_hits(required, forbidden_context) or forbidden_hits(targets | allowed, forbidden)), 'conflicting oracle paths')
    extra = supplement or {}
    require(not (set(extra) - {'schema_version', 'case_id', 'revision', 'required_test_targets', 'required_create_files'}), 'unknown supplemental oracle field')
    if supplement is not None:
        require(extra.get('schema_version') == 1 and extra.get('case_id') == cid and extra.get('revision') == rev, 'supplement identity mismatch')
    test = paths(extra['required_test_targets'], 'required tests') if 'required_test_targets' in extra else None
    create = paths(extra['required_create_files'], 'required create files') if 'required_create_files' in extra else None
    require(test is None or test <= allowed, 'required tests must be permitted by case')
    require(create is None or create <= allowed, 'required creates must be permitted by case')
    require(test is None or create is None or create <= test, 'required creates must be required tests when both defined')
    return {'case_id': cid, 'revision': rev, 'required_context': required, 'useful_context': useful,
            'forbidden_context': forbidden_context, 'required_targets': targets, 'allowed_change': allowed,
            'forbidden_change': forbidden, 'required_tests': test, 'required_creates': create}


def metrics(predicted: set[str], expected: set[str], allowed: set[str] | None = None) -> dict:
    matched, missing = predicted & expected, expected - predicted
    optional = (predicted - expected) & (allowed or set())
    extra = predicted - expected
    return {'predicted': sorted(predicted), 'expected': sorted(expected), 'tp': sorted(matched),
            'fp': sorted(extra), 'fn': sorted(missing), 'allowed_extra': sorted(optional),
            'unexpected': sorted(extra - optional),
            'precision': len(matched) / len(predicted) if predicted else (0.0 if expected else 1.0),
            'recall': len(matched) / len(expected) if expected else 1.0}


def forbidden_hits(predicted: set[str], rules: set[str]) -> set[str]:
    # A forbidden directory also forbids descendants; match path segments, never substrings.
    return {p for p in predicted if any(p == r or p.startswith(r + '/') for r in rules)}


def evidence_metrics(predicted: set[str], o: dict) -> dict:
    m = metrics(predicted, o['required_context'], o['useful_context'])
    # Unknown context is not necessarily irrelevant: only explicit forbidden is a violation.
    return {'paths': m['predicted'], 'required_hits': m['tp'], 'required_missing': m['fn'],
            'required_recall': m['recall'], 'useful_hits': sorted(predicted & o['useful_context']),
            'forbidden_hits': sorted(forbidden_hits(predicted, o['forbidden_context'])),
            'unclassified_paths': sorted(predicted - o['required_context'] - o['useful_context'] - forbidden_hits(predicted, o['forbidden_context']))}


def surface_metrics(predicted: set[str], o: dict) -> dict:
    m = metrics(predicted, o['required_targets'], o['allowed_change'])
    m['forbidden_hits'] = sorted(forbidden_hits(predicted, o['forbidden_change']))
    m['target_set_passed'] = not (m['fn'] or m['unexpected'] or m['forbidden_hits'])
    return m


def test_metrics(predicted: set[str], expected: set[str] | None, o: dict) -> dict:
    return {'paths': sorted(predicted), 'required_metrics': None if expected is None else metrics(predicted, expected, o['allowed_change']),
            'outside_allowed_change': sorted(predicted - o['allowed_change']),
            'forbidden_hits': sorted(forbidden_hits(predicted, o['forbidden_change']))}


def projection(p: dict, tid: str, revision: str, source: str) -> dict:
    require(isinstance(p, dict), f'{tid}: missing {source} projection')
    i = p['identity']
    require(p['source'] == source and i['task_id'] == tid and i['revision'] == revision, f'{tid}: identity mismatch')
    for k in ('bundle_sha256', 'scope_sha256'):
        hexid(i[k], 64, f'{tid}: {k}')
    hexid(p['artifact_sha256'], 64, 'artifact sha256')
    roles = p['roles']
    require(isinstance(roles, dict), f'{tid}: invalid roles')
    paths(list(roles), 'role paths')
    require(set(roles.values()) <= {'candidate_target', 'dependency', 'reference', 'test', 'unknown'}, 'invalid role')
    evidence = paths(p['evidence_paths'], 'evidence')
    require(set(roles) <= evidence, 'role path outside evidence')
    require(paths(p['candidate_targets'], 'candidate targets') == {k for k,v in roles.items() if v == 'candidate_target'}, 'target projection mismatch')
    require(paths(p['test_role_paths'], 'test roles') == {k for k,v in roles.items() if v == 'test'}, 'test projection mismatch')
    if source == 'candidate':
        require(evidence <= paths(p['admitted_paths'], 'admitted'), 'evidence outside admission')
        hexid(p['accepted_report_sha256'], 64, 'accepted report')
        require(p['unresolved_count'] == 0, 'candidate unresolved')
        require(p['evidence_kind'] == 'validated_read_windows' and p['validation_boundary'] == 'artifact_readiness_gate', 'candidate not validated')
        require(isinstance(p['candidate_run_id'], str) and bool(p['candidate_run_id']), 'missing candidate run id')
    else:
        require(p['evidence_kind'] == 'delivered_context', 'invalid baseline evidence kind')
    return p


FIELDS = ('implementation_targets', 'dependencies', 'references', 'tests', 'create_files')
DISPOSITIONS = {'change_required', 'no_change_required', 'insufficient_evidence', None}


def surface(p: dict, tid: str) -> dict:
    require(isinstance(p, dict) and p['task_id'] == tid, 'surface task mismatch')
    hexid(p['sha256'], 64, 'surface sha256')
    for field in FIELDS:
        paths(p[field], field)
    require(set(p['create_files']) <= set(p['tests']), 'create outside tests')
    require(p['execution_disposition'] in DISPOSITIONS, 'invalid disposition')
    require(type(p['unresolved_count']) is int and p['unresolved_count'] >= 0, 'invalid unresolved count')
    return p


def flags(pair: dict, stage: str) -> None:
    require(pair['schema_version'] == 1 and pair['stage'] == stage, 'unsupported pair schema')
    require(type(pair['comparable']) is bool, 'invalid comparable flag')
    require(pair['write_authorization_granted'] is False and pair['semantic_correctness_verified'] is False, 'not an unverified shadow pair')


def union(items: list[dict], key: str) -> set[str]:
    return set().union(*(set(p[key]) for p in items))


def role_attribution(items: list[dict], o: dict) -> dict:
    evidence = union(items, 'evidence_paths')
    targets = union(items, 'candidate_targets')
    assessed = set().union(*(set(p['roles']) for p in items))
    missing = o['required_targets'] - targets
    return {'not_in_evidence': sorted(missing - evidence), 'read_or_delivered_unassessed': sorted((missing & evidence) - assessed),
            'assessed_non_target': sorted(missing & assessed)}


def _count_cost(rows: list[dict], field: str) -> dict:
    values = [r.get(field) for r in rows]
    known = [v for v in values if type(v) in (int, float) and v >= 0]
    return {'known_sum': round(sum(known), 3), 'known_count': len(known), 'row_count': len(rows),
            'complete': len(known) == len(rows)}


def evaluate(rows: list[dict], o: dict, *, expected_inventory: dict | None = None) -> dict:
    """One fresh run per JSONL. Case-level union, never fabricate task-level truth."""
    revision = o['revision']
    inv, surf = {}, {}
    for r in rows:
        tid = r.get('task_id')
        require(isinstance(tid, str) and bool(tid), 'missing task id')
        require(r.get('revision') == revision and r.get('mode') == 'shadow', f'{tid}: wrong revision/mode')
        require('ablation' not in r, 'ablation rows are not ordinary case pairs')
        keys = [k for k in ('artifact_pair', 'surface_shadow') if k in r]
        require(len(keys) == 1, f'{tid}: expected exactly one pair')
        k = keys[0]; p = r[k]; dest = inv if k == 'artifact_pair' else surf
        require(tid not in dest, f'{tid}: duplicate stage/task (mixed runs?)')
        dest[tid] = (r, p)
    require(bool(inv), 'no investigation pair rows')
    require(not (inv.keys() & surf.keys()), 'task cannot be both investigation and surface')
    if expected_inventory is not None:
        for key, actual in [('investigation', inv), ('change_surface', surf)]:
            require(set(actual) <= set(expected_inventory[key]), f'unexpected {key} task')
    b_inv, c_inv, b_surf, c_surf = [], [], [], []
    paired_b_inv, paired_b_surf = [], []
    inv_tasks, surf_tasks = [], []
    ready = {}
    for tid, (r,p) in sorted(inv.items()):
        flags(p, 'investigation')
        b = projection(p['baseline'], tid, revision, 'baseline') if p['baseline'] is not None else None
        if b is not None: b_inv.append(b)
        require(r.get('consumed_artifact') == 'baseline', 'baseline not consumed')
        if p['comparable']:
            require(b is not None and p['reason'] is None and r.get('artifact_ready') is True, 'inconsistent comparable investigation')
            c = projection(p['candidate'], tid, revision, 'candidate')
            require(c['identity'] == b['identity'] and c['candidate_run_id'] == r['candidate_run_id'], 'investigation pair mismatch')
            c_inv.append(c); paired_b_inv.append(b); ready[tid] = (b,c)
        else:
            require(p['candidate'] is None and isinstance(p['reason'], str), 'noncomparable investigation carries candidate')
        inv_tasks.append({'task_id': tid, 'comparable': p['comparable'], 'reason': p['reason'], 'runtime_status': r.get('status'),
                          'criteria_total': r.get('criteria_total'), 'criteria_resolved': r.get('criteria_resolved'),
                          'baseline_evidence': sorted(b['evidence_paths']) if b is not None else None,
                          'candidate_evidence': sorted(c['evidence_paths']) if p['comparable'] else None,
                          'candidate_targets': sorted(c['candidate_targets']) if p['comparable'] else None,
                          'candidate_roles': c['roles'] if p['comparable'] else None})
    for tid,(r,p) in sorted(surf.items()):
        flags(p, 'change_surface')
        require(p['task_id'] == tid and p['revision'] == revision and p['consumed_surface'] == 'baseline', 'surface identity/isolation mismatch')
        b = surface(p['baseline'], tid); b_surf.append(b)
        c = None
        if p['comparable']:
            require(p['resolver_invoked'] is True and p['reason'] is None, 'inconsistent comparable surface')
            c = surface(p['candidate'], tid)
            links = p['upstream_pairs']; require(isinstance(links,list) and bool(links), 'missing upstream pairs')
            ids = set()
            for link in links:
                iid = link['task_id']; require(iid not in ids and iid in ready, 'missing/duplicate accepted investigation link'); ids.add(iid)
                bi,ci = ready[iid]
                require(link['baseline_sha256'] == bi['artifact_sha256'] and link['candidate_sha256'] == ci['artifact_sha256'] and link['candidate_run_id'] == ci['candidate_run_id'], 'upstream artifact digest mismatch')
            inp = p['input_sha256']; hexid(inp['bundle'],64,'surface bundle'); hexid(inp['selection'],64,'surface selection')
            require(sorted(inp['investigations']) == sorted(ready[i][0]['artifact_sha256'] for i in ids), 'upstream input digest mismatch')
            for field in FIELDS:
                before,after = set(b[field]),set(c[field]); d = p['diff'][field]
                require(set(d['added']) == after-before and set(d['removed']) == before-after and set(d['shared']) == before&after, 'surface diff mismatch')
            require(p['diff']['execution_disposition'] == {'baseline':b['execution_disposition'],'candidate':c['execution_disposition']}, 'disposition diff mismatch')
            c_surf.append(c); paired_b_surf.append(b)
        else:
            require(p['candidate'] is None and p['diff'] is None and isinstance(p['reason'],str), 'noncomparable surface carries candidate')
        surf_tasks.append({'task_id':tid,'comparable':p['comparable'],'reason':p['reason'],'resolver_invoked':p['resolver_invoked'],
                           'baseline_disposition':b['execution_disposition'],'candidate_disposition':None if c is None else c['execution_disposition'],
                           'baseline_unresolved_count':b['unresolved_count'],'candidate_unresolved_count':None if c is None else c['unresolved_count'],
                           'baseline_targets':b['implementation_targets'],'candidate_targets':None if c is None else c['implementation_targets'],
                           'disposition_changed':None if c is None else b['execution_disposition'] != c['execution_disposition'],
                           'baseline_projection':b,'candidate_projection':c})
    def coverage(key, entries, candidates):
        expected = None if expected_inventory is None else set(expected_inventory[key])
        missing = None if expected is None else sorted(expected - set(entries))
        return {'observed':len(entries),'comparable':len(candidates),'all_observed_comparable':bool(entries) and len(entries)==len(candidates),
                'inventory_verified':expected is not None and not missing,'missing_task_ids':missing,
                'complete':bool(entries) and len(entries)==len(candidates) and (expected is None or not missing)}
    ic = coverage('investigation',inv,c_inv); sc = coverage('change_surface',surf,c_surf)
    def im(items):
        if not items: return None
        return {'evidence':evidence_metrics(union(items,'evidence_paths'),o),
                'target_role_proxy':metrics(union(items,'candidate_targets'),o['required_targets']),
                'target_role_missing_attribution':role_attribution(items,o),
                'test_roles':{'paths':sorted(union(items,'test_role_paths')),
                              'required_role_proxy':None if o['required_tests'] is None else metrics(union(items,'test_role_paths'),o['required_tests'])}}
    def sm(items):
        if not items: return None
        return {'production_targets':surface_metrics(union(items,'implementation_targets'),o),
                'tests':test_metrics(union(items,'tests'),o['required_tests'],o),
                'create_files':test_metrics(union(items,'create_files'),o['required_creates'],o),
                'dispositions':{str(d):sum(p['execution_disposition']==d for p in items) for d in sorted(DISPOSITIONS,key=str)},
                'unresolved_task_count':sum(p['unresolved_count']>0 for p in items)}
    bi,ci,bs,cs=im(b_inv),im(c_inv),sm(b_surf),sm(c_surf)
    # Missing/blocked candidate rows never become an empty prediction. Partial observed metrics stay diagnostic.
    complete = ic['complete'] and sc['complete']
    if not complete:
        verdict = 'incomplete'
    elif not cs['production_targets']['target_set_passed']:
        verdict = 'target_set_failed'
    elif any(p['execution_disposition'] in ('insufficient_evidence', None) for p in c_surf):
        verdict = 'surface_not_ready'
    else:
        verdict = 'target_set_passed_not_semantic_acceptance'
    return {'schema_version':1,'case_id':o['case_id'],'revision':revision,
            'evaluation_scope':'single_run_case_union','inventory_source':'trace' if expected_inventory is not None else 'observed_rows_only',
            'verdict':verdict,'semantic_correctness_verified':False,'write_authorization_granted':False,
            'investigation':{'coverage':ic,'tasks':inv_tasks,'baseline_observed':bi,'baseline_paired_subset':im(paired_b_inv),'candidate_observed':ci,'candidate_complete_observed':ci if ic['complete'] else None},
            'change_surface':{'coverage':sc,'tasks':surf_tasks,'baseline_observed':bs,'baseline_paired_subset':sm(paired_b_surf),'candidate_observed':cs,'candidate_complete_observed':cs if sc['complete'] else None},
            'surface_target_missing_attribution':None if not complete else {
                'missing_from_investigation_evidence':sorted(set(cs['production_targets']['fn']) - union(c_inv,'evidence_paths')),
                'read_but_no_target_role':sorted((set(cs['production_targets']['fn']) & union(c_inv,'evidence_paths')) - union(c_inv,'candidate_targets')),
                'target_role_present_but_not_in_surface':sorted(set(cs['production_targets']['fn']) & union(c_inv,'candidate_targets'))},
            'cost':{'investigation_reported_tokens':_count_cost([r for r,p in inv.values()],'reported_tokens'),
                    'investigation_usage_complete':all(r.get('usage_complete') is True for r,p in inv.values()),
                    'investigation_elapsed_ms':_count_cost([r for r,p in inv.values()],'elapsed_ms'),
                    'surface_elapsed_ms':_count_cost([p for r,p in surf.values()],'elapsed_ms'),
                    'surface_tokens':None},
            'limitations':['case-level target role is a proxy, not a task-level oracle','baseline evidence is delivered context, candidate evidence is validated read windows','surface tests on code-change tasks may be verification hints, not write obligations','no semantic/code execution proof','without trace inventory, completeness applies only to observed rows']}


def inventory_from_trace(rows: list[dict]) -> dict:
    result = {'investigation':set(),'change_surface':set()}
    kinds={'investigation_recorded':'investigation','surface_resolved':'change_surface'}
    for r in rows:
        if r.get('event_type') in kinds:
            tid=r.get('task_id'); require(isinstance(tid,str) and bool(tid),'invalid trace task')
            group=result[kinds[r['event_type']]]; require(tid not in group,'duplicate trace event'); group.add(tid)
    require(bool(result['investigation']) and bool(result['change_surface']),'trace missing task inventory')
    return result
