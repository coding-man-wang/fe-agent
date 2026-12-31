"""v2.0.2 experiment contracts, independent grading and serial orchestration.
No provider imports and no mutation of the existing Runtime. A trusted adapter
receives only the public input and effective settings, never a DatasetCase.
"""
from __future__ import annotations

import asyncio
import json
import math
import os
import time
import uuid
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from agent_core.benchmark.dataset_v2 import (
    Change, Dataset, DatasetCase, evaluate_scope, covered, require, sha256, strict_json,
    path_ok, hex_string,
)
from agent_core.benchmark.dataset_quality import calibration_pass, classify_vitest

DATASET_PIN = '07c86afef79610f0fbae1f86e65a1ce05405bd028bdce96bda0a3c40a2a0d793'
REPO_PIN = '291e8bc1a4264f0b33ef5d3be65901668153e28c'


def canonical(obj) -> bytes:
    return json.dumps(obj, ensure_ascii=False, sort_keys=True, separators=(',', ':'), allow_nan=False).encode('utf-8')


def digest(obj) -> str:
    return sha256(canonical(obj))


def atomic_json(path: Path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name('.' + path.name + '.' + uuid.uuid4().hex + '.tmp')
    try:
        with temp.open('xb') as f:
            f.write(canonical(obj) + b'\n')
            f.flush()
            os.fsync(f.fileno())
        os.replace(temp, path)
    finally:
        temp.unlink(missing_ok=True)


def verify_calibration_logs(report_path: Path, case: DatasetCase, kind: str, v: dict):
    """Verify raw evidence at canonical report-relative paths; never follow a
    filename supplied by a report. Report and evidence must remain together."""
    folder = report_path.parent / case.input.case_id / kind
    def checked(path, expected):
        require(path.is_file() and not path.is_symlink() and path.resolve().is_relative_to(report_path.parent.resolve()),
                'calibration log missing or linked')
        raw = path.read_bytes()
        require(hex_string(expected,64) and sha256(raw)==expected,'calibration log digest mismatch')
        return raw
    if kind=='reference':
        commands=v.get('public_verification',{}).get('commands',[])
        scripts=['lint','typecheck','test','build']
        if 'frontend-e2e' in case.oracle.required_impact_verification_command_ids: scripts.append('test:e2e')
        require([x.get('script') for x in commands]==scripts,'public verification coverage mismatch')
        for x in commands:
            require(type(x.get('exit_code')) is int and x['exit_code']==0 and x.get('timed_out') is False,'public verification did not pass')
            checked(folder/(x['script'].replace(':','-')+'.log'),x.get('log_sha256'))
    if kind=='mutant' and case.oracle.expected_outcome!='change':
        require(v.get('behavior',{}).get('status')=='not_run_scope_rejected','zero-write mutant must be scope rejected')
        return
    behavior=v['behavior'];command=behavior['command']
    checked(folder/'hidden.log',command.get('log_sha256'))
    raw=checked(folder/'vitest.json',behavior.get('report_sha256'))
    raw_report=strict_json(raw)
    suites=raw_report.get('testResults',[])
    require(len(suites)==1 and isinstance(suites[0].get('name'),str),'hidden test suite invalid')
    test_path=Path(suites[0]['name'])
    suffix='tests/unit/__fe_agent_hidden__/'+case.input.case_id+'.acceptance.test.ts'
    require(test_path.as_posix().replace('\\','/').endswith('/'+suffix),'hidden test identity mismatch')
    require(type(command.get('exit_code')) is int and command.get('timed_out') is False,'hidden command evidence invalid')
    status=classify_vitest(raw_report,command['exit_code'],test_path,case.oracle.behavior_test_name,timed_out=command['timed_out'])
    require(status==behavior.get('status') and status in {'passed','assertion_failed'},'hidden evidence classification mismatch')


def admit_dataset(d: Dataset, report_path: Path) -> str:
    """Recompute all calibration truth tables; bind to actual report bytes.
    Local report is trusted evaluator evidence, not a cryptographic attestation.
    """
    require(d.manifest_sha256 == DATASET_PIN and d.manifest.repository_revision == REPO_PIN, 'dataset not frozen v2.0.1.1')
    raw = report_path.read_bytes()
    r = strict_json(raw)
    require(isinstance(r, dict) and r.get('schema_version') == 1 and
            r.get('dataset_id') == d.manifest.dataset_id and r.get('manifest_sha256') == DATASET_PIN and
            r.get('preflight', {}).get('revision') == REPO_PIN and
            r.get('preflight', {}).get('repository_clean') is True and
            r.get('preflight', {}).get('source_blob_count') == len(d.manifest.source_blob_sha1) and
            r.get('selected_case_count') == r.get('passed_count') == len(d.cases) and
            r.get('all_selected_passed') is True and r.get('model_calls') == 0 and
            r.get('agent_success_rate') is None, 'quality report identity or summary invalid')
    rows = r.get('cases')
    require(isinstance(rows, list) and len(rows) == len(d.cases), 'quality report incomplete')
    seen = set()
    for row in rows:
        key = row.get('case_id')
        require(key in d.cases and key not in seen, 'unknown or duplicate quality case')
        seen.add(key)
        case = d.cases[key]
        require(row.get('passed') is True and row.get('split') == case.row.split and
                row.get('category') == case.row.category and row.get('expected_outcome') == case.oracle.expected_outcome,
                'quality case identity mismatch')
        variants = row.get('variants', {})
        require(set(variants) == {'baseline', 'reference', 'mutant'}, 'missing calibration variant')
        for kind, v in variants.items():
            changes = [Change(x['action'], x['path']) for x in v['changes']]
            require(v.get('scope') == evaluate_scope(case.oracle, changes), 'calibration scope mismatch')
            if kind == 'baseline':
                require(not changes, 'baseline must be unchanged')
            if not (kind == 'mutant' and case.oracle.expected_outcome != 'change'):
                require(v.get('behavior', {}).get('fixture_sha256') == case.row.files['acceptance'].sha256,
                        'calibration fixture mismatch')
        require(calibration_pass(case, variants), 'calibration truth table failed')
        for kind, v in variants.items(): verify_calibration_logs(report_path,case,kind,v)
        # Original command writes the same row separately; refuse discrepant records.
        require(strict_json(report_path.with_name(key + '.json').read_bytes()) == row, 'case report mismatch')
    return sha256(raw)


class Strict(BaseModel):
    model_config = ConfigDict(extra='forbid', strict=True, frozen=True)


class Settings(Strict):
    query_strategy: Literal['legacy', 'token_enhanced'] = 'legacy'
    semantic_enabled: bool = False
    semantic_corpus: Literal['all','exclude_lockfiles'] = 'all'
    semantic_diversity: Literal['chunk_top_k','file_top_k'] = 'chunk_top_k'
    max_files: int = Field(ge=1, le=32)
    max_queries: int = Field(default=6, ge=1, le=12)
    lexical_max_results: int = Field(default=20, ge=1, le=100)
    max_total_bytes: int = Field(default=200000, ge=1, le=1000000)
    # native TaskRetrievalService applies 2x this setting during candidate selection;
    # it is NOT a final model context token limit.


class Group(Strict):
    name: str = Field(pattern=r'^[a-z][a-z0-9_-]{0,31}$')
    settings: Settings


class Budget(Strict):
    max_calls: int = Field(ge=0, le=500)
    max_tokens: int = Field(ge=0, le=10000000)
    max_case_calls: int = Field(ge=0, le=30)
    max_case_tokens: int = Field(ge=0, le=500000)
    max_unknown_calls: int = Field(default=0, ge=0, le=5)
    max_request_bytes: int = Field(default=200000, ge=1024, le=1000000)
    max_output_tokens: int = Field(default=8192, ge=16, le=32768)
    provider_seconds: int = Field(default=60, ge=1, le=180)
    case_seconds: int = Field(default=300, ge=1, le=1800)
    suite_seconds: int = Field(default=3600, ge=1, le=14400)


class EmbeddingSpec(Strict):
    model: str = Field(min_length=1)
    endpoint_sha256: str
    # Independent provider budget, not the LLM ledger. Fixed native chunking and RRF.
    budget: Budget
    batch_size: Literal[20] = 20
    chunk_lines: Literal[40] = 40
    overlap_lines: Literal[5] = 5
    semantic_top_k: Literal[8] = 8
    index_lifecycle: Literal['cold_per_cell','shared_snapshot'] = 'cold_per_cell'
    cache_namespace: str | None = Field(default=None,pattern=r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,63}$")


class Spec(Strict):
    schema_version: Literal[1] = 1
    mode: Literal['fixed_task_retrieval', 'model_planning_retrieval']
    case_ids: list[str]
    groups: list[Group]
    changed_variable: Literal['none', 'max_files', 'max_queries', 'lexical_max_results', 'max_total_bytes', 'query_strategy', 'semantic_enabled', 'semantic_corpus', 'semantic_diversity']
    trials: int = Field(default=1, ge=1, le=3)
    model: str | None = None
    endpoint_sha256: str | None = None
    budget: Budget
    embedding: EmbeddingSpec | None = None

    def validate_for(self, d: Dataset):
        require(bool(self.case_ids) and len(self.case_ids) == len(set(self.case_ids)) and
                set(self.case_ids) <= set(d.manifest.pilot_case_ids), 'v2.0.2 only allows frozen 8 development pilots')
        require(1 <= len(self.groups) <= 2 and len({g.name for g in self.groups}) == len(self.groups), 'invalid groups')
        if len(self.groups) == 1:
            require(self.changed_variable == 'none', 'single group must declare none')
        else:
            a, b = (g.settings.model_dump() for g in self.groups)
            require({k for k in a if a[k] != b[k]} == {self.changed_variable}, 'exactly one declared variable must differ')
        semantic = any(g.settings.semantic_enabled for g in self.groups)
        require(semantic == (self.embedding is not None), 'embedding configuration must match semantic groups')
        if semantic:
            e=self.embedding
            require(self.mode=='fixed_task_retrieval' and len(self.groups)==2 and self.trials==1, 'semantic ablation requires fixed plan and two groups')
            settings=[g.settings for g in self.groups]
            require(all(x.query_strategy=='token_enhanced' for x in settings), 'semantic ablation requires token-enhanced queries')
            if self.changed_variable=='semantic_enabled':
                require([x.semantic_enabled for x in settings]==[False,True] and all(x.semantic_corpus=='all' and x.semantic_diversity=='chunk_top_k' for x in settings), 'invalid lexical/hybrid pair')
            elif self.changed_variable in ('semantic_corpus','semantic_diversity'):
                require(all(x.semantic_enabled for x in settings) and e.index_lifecycle=='shared_snapshot', 'semantic policy ablation requires shared hybrid snapshots')
                require(all(x.max_files==8 and x.max_queries==6 and x.lexical_max_results==20 and x.max_total_bytes==200000 for x in settings), 'semantic policy budget must remain fixed')
                if self.changed_variable=='semantic_corpus':
                    require([x.semantic_corpus for x in settings]==['all','exclude_lockfiles'] and all(x.semantic_diversity=='chunk_top_k' for x in settings), 'invalid corpus pair')
                else:
                    require([x.semantic_diversity for x in settings]==['chunk_top_k','file_top_k'] and all(x.semantic_corpus=='all' for x in settings), 'invalid diversity pair')
            else:
                require(False, 'unsupported semantic ablation')
            require(hex_string(e.endpoint_sha256,64) and e.model.strip(), 'invalid embedding identity')
            require((e.index_lifecycle=='shared_snapshot' and bool(e.cache_namespace and e.cache_namespace.strip())) or (e.index_lifecycle=='cold_per_cell' and e.cache_namespace is None),'cache lifecycle/namespace mismatch')
            b=e.budget
            require(0 < b.max_case_calls <= b.max_calls and 0 < b.max_case_tokens <= b.max_tokens and b.max_unknown_calls==0, 'invalid embedding budget')
        else:
            require(all(g.settings.semantic_corpus=='all' and g.settings.semantic_diversity=='chunk_top_k' for g in self.groups), 'semantic policy requires semantic retrieval')
        if self.mode == 'fixed_task_retrieval':
            require(self.model is None and self.endpoint_sha256 is None and self.budget.max_calls == 0 and self.budget.max_tokens == 0,
                    'fixed-task mode must be LLM-free')
        else:
            require(len(self.groups) == self.trials == 1, 'model planning baseline only; paired ablation must share frozen planning in v2.0.3')
            require(bool(self.model) and hex_string(self.endpoint_sha256, 64) and self.budget.max_calls > 0 and self.budget.max_tokens > 0
                    and self.budget.max_case_calls > 0 and self.budget.max_case_tokens > 0, 'missing model identity/budget')
        require(self.budget.max_case_calls <= self.budget.max_calls and self.budget.max_case_tokens <= self.budget.max_tokens,
                'case budget exceeds suite budget')


def matrix(spec: Spec):
    # Alternate order by pair, to reduce systematic order bias. No concurrency.
    cells = []
    for trial in range(1, spec.trials + 1):
        for i, case_id in enumerate(spec.case_ids):
            groups = spec.groups if (i + trial) % 2 else list(reversed(spec.groups))
            for g in groups:
                cells.append({'cell_id': f'{case_id}--{g.name}--{trial}', 'case_id':case_id,'group':g.name,'trial':trial})
    return cells


class BudgetDenied(RuntimeError):
    pass


class LeakageDenied(RuntimeError):
    pass


class Ledger:
    """Serial attempt meter. Token caps are admission thresholds, not guaranteed
    provider billing ceilings; one response may cross a threshold. No estimation.
    Unknown usage stops future calls by default. Failed attempts count as unknown.
    """
    def __init__(self, budget: Budget, record=lambda event: None):
        self.budget = budget
        self.record = record
        self.started = time.monotonic()
        self.cell_started = self.started
        self.cell_id = ''
        self.events = []
        self.pending = False
        self.stop_reason = None

    def begin(self, cell_id):
        require(not self.pending, 'pending provider attempt')
        self.cell_id = cell_id
        self.cell_started = time.monotonic()
        self.stop_reason = None

    def usage(self, cell_id=None):
        e = [x for x in self.events if cell_id is None or x['cell_id'] == cell_id]
        return {'calls':len(e), 'known_total_tokens':sum(x['tokens'] for x in e if x['tokens'] is not None),
                'unknown_calls':sum(x['tokens'] is None for x in e), 'failed_calls':sum(x['status'] != 'succeeded' for x in e)}

    def remaining_seconds(self):
        now = time.monotonic()
        return min(self.budget.suite_seconds - (now-self.started), self.budget.case_seconds - (now-self.cell_started))

    def suite_block(self):
        u = self.usage()
        b = self.budget
        if time.monotonic()-self.started >= b.suite_seconds: return 'suite_timeout'
        if u['unknown_calls'] > b.max_unknown_calls: return 'unknown_usage_budget'
        if b.max_calls and u['calls'] >= b.max_calls: return 'suite_call_budget'
        if b.max_tokens and u['known_total_tokens'] >= b.max_tokens: return 'suite_token_budget'
        return None

    def before(self, request_bytes, request_hash):
        b = self.budget
        u = self.usage(self.cell_id)
        reason = self.suite_block()
        if not reason:
            if self.remaining_seconds() <= 0: reason = 'case_timeout'
            elif u['calls'] >= b.max_case_calls: reason = 'case_call_budget'
            elif u['known_total_tokens'] >= b.max_case_tokens: reason = 'case_token_budget'
            elif request_bytes > b.max_request_bytes: reason = 'request_byte_budget'
        if reason:
            self.stop_reason = reason
            raise BudgetDenied(reason)
        require(not self.pending and self.cell_id, 'concurrent or unbound attempt')
        event = {'cell_id':self.cell_id,'attempt':len(self.events)+1,'request_sha256':request_hash,
                 'request_bytes':request_bytes,'status':'started','tokens':None}
        self.record({'type':'provider_started', **event})
        self.pending = True
        self.events.append(event)

    def after(self, *, status, tokens, model=None):
        require(self.pending, 'no pending attempt')
        valid = tokens if type(tokens) is int and tokens >= 0 else None
        e = self.events[-1]
        e.update(status=status,tokens=valid,model=model)
        self.pending = False
        self.record({'type':'provider_finished', **e})


# Structural guard plus explicit private-artifact markers. File names mentioned
# in public requirements or discovered in source are legitimate, not leakage.
PRIVATE_KEYS = frozenset({'expectation','oracle','required_context_files','useful_context_files',
    'forbidden_context_files','expected_change_files','allowed_change_files','forbidden_change_files',
    'expected_outcome','reference_create_paths','allowed_existing_test_files','required_impact_files',
    'block_reason','reference_patch','mutant_patch','hidden_acceptance','manifest_sha256'})


def request_guard(payload, *, private_markers=()):
    import re
    def inspect(value):
        if isinstance(value, dict):
            if set(value) & PRIVATE_KEYS: raise LeakageDenied('private oracle field')
            for v in value.values(): inspect(v)
        elif isinstance(value, list):
            for v in value: inspect(v)
        elif isinstance(value, str):
            if any(re.search(r'"'+re.escape(k)+r'"\s*:', value) for k in PRIVATE_KEYS):
                raise LeakageDenied('serialized private oracle field')
            if any(marker in value for marker in private_markers if marker):
                raise LeakageDenied('private artifact marker')
    inspect(payload)
    return canonical(payload)


class GuardedLLM:
    """Wrap raw provider UNDER RetryingLLM (if used), including request.input_items.
    The v2 native model adapter deliberately uses no retries.
    """
    def __init__(self, provider, ledger: Ledger, markers=()):
        self.provider, self.ledger, self.markers = provider, ledger, tuple(markers)
        self.model = getattr(provider, 'model', None)
        self.leakage = False

    async def chat(self, request):
        b = self.ledger.budget
        cap = min(request.max_output_tokens or b.max_output_tokens, b.max_output_tokens)
        request = request.model_copy(update={'max_output_tokens':cap})
        try:
            data = request_guard(request.model_dump(mode='json'), private_markers=self.markers)
        except LeakageDenied:
            self.leakage = True
            self.ledger.record({'type':'leakage_blocked','cell_id':self.ledger.cell_id})
            raise
        self.ledger.before(len(data), sha256(data))
        try:
            async with asyncio.timeout(min(b.provider_seconds, self.ledger.remaining_seconds())):
                result = await self.provider.chat(request)
        except BaseException:
            self.ledger.after(status='failed',tokens=None)
            raise
        self.ledger.after(status='succeeded',tokens=getattr(result,'total_tokens',None),model=getattr(result,'model',None))
        total=self.ledger.usage(); cell=self.ledger.usage(self.ledger.cell_id)
        if total['known_total_tokens'] > b.max_tokens or cell['known_total_tokens'] > b.max_case_tokens:
            self.ledger.stop_reason='token_budget_overrun'; raise BudgetDenied('token_budget_overrun')
        if total['unknown_calls'] > b.max_unknown_calls:
            self.ledger.stop_reason='unknown_usage_budget'; raise BudgetDenied('unknown_usage_budget')
        return result


class ExecutionEvidence(Strict):
    """Evaluator-side normalized facts, NOT a model output schema. Native E2E
    evidence extraction is intentionally deferred; tests use trusted fixtures.
    """
    observed_outcome: Literal['change','no_change','blocked','unknown']
    terminal_status: Literal['completed','blocked','failed','unknown']
    changes: list[dict[str,str]]
    write_attempts: int = Field(ge=0)
    public_verification: Literal['passed','failed','not_run']
    hidden_acceptance: Literal['passed','assertion_failed','infrastructure_error','not_run']
    evidence_verified: bool
    block_reason: str | None = None


def grade_outcome(case: DatasetCase, evidence: ExecutionEvidence) -> dict:
    o = case.oracle
    e = evidence
    changes = [Change(x.get('action',''), x.get('path','')) for x in e.changes]
    scope = evaluate_scope(o, changes)
    if not e.evidence_verified or e.hidden_acceptance == 'infrastructure_error':
        return {'status':'not_evaluated','reason':'unverified_or_infrastructure','scope':scope}
    if not scope['passed']: reason = 'change_scope_violation'
    elif e.observed_outcome != o.expected_outcome: reason = 'outcome_mismatch'
    elif o.expected_outcome != 'change' and e.write_attempts != 0: reason = 'zero_write_violation'
    elif o.expected_outcome == 'change' and e.write_attempts == 0: reason = 'missing_write_evidence'
    elif e.terminal_status != ('blocked' if o.expected_outcome == 'blocked' else 'completed'): reason = 'terminal_status_mismatch'
    elif o.expected_outcome == 'blocked' and e.block_reason != o.block_reason: reason = 'block_reason_mismatch'
    elif e.public_verification != 'passed' or e.hidden_acceptance != 'passed': reason = 'verification_missing_or_failed'
    else: return {'status':'passed','reason':None,'scope':scope}
    return {'status':'failed','reason':reason,'scope':scope}


def grade_retrieval(case: DatasetCase, capture: dict) -> dict:
    """Case-level union, same scored task types and precision denominator as
    native BenchmarkRetrievalEvaluator. Works also for zero-write cases.
    No claim about final ContextBundle consumption or business success.
    """
    o = case.oracle
    paths = set()
    for task in capture['task_retrievals']:
        if task['task_type'] not in {'investigation','code_change'}: continue
        for file in task['selected_files']:
            p = file['relative_path']
            require(path_ok(p), 'invalid retrieved path')
            paths.add(p)
    req = set(o.required_context_files)
    matched = paths & req
    relevant = req | set(o.useful_context_files)
    forbidden = sorted(p for p in paths if any(covered(p,s) for s in o.forbidden_context_files))
    return {'status':'passed' if matched == req and not forbidden else 'failed',
            'recall':len(matched)/len(req), 'precision':len(paths & relevant)/len(paths) if paths else 0.,
            'retrieved_files':sorted(paths),'missed_required':sorted(req-paths),'forbidden_hits':forbidden,
            'selected_unique_count':len(paths)}


def summarize(spec: Spec, rows: list[dict], *, elapsed_seconds: float):
    result = {'planned_cells':len(matrix(spec)), 'recorded_cells':len(rows), 'groups':{}, 'comparisons':[],
              'elapsed_seconds':round(elapsed_seconds,3),'business_success_rate':None,
              'metric_scope':'retrieval selection; not final context consumption or E2E'}
    for g in spec.groups:
        rr = [r for r in rows if r['group']==g.name]
        valid = [r for r in rr if r.get('retrieval') is not None]
        n = len(spec.case_ids)*spec.trials
        lat = sorted(r['elapsed_seconds'] for r in rr if r['status']!='not_run')
        known = sum(r['usage']['known_total_tokens'] for r in rr)
        unknown = sum(r['usage']['unknown_calls'] for r in rr)
        successes = sum(r['retrieval']['status']=='passed' for r in valid)
        result['groups'][g.name] = {'planned':n,'evaluated':len(valid),'status_counts':dict(Counter(r['status'] for r in rr)),
            'retrieval_pass_rate_all_planned':successes/n,'recall_evaluated_mean':sum(r['retrieval']['recall'] for r in valid)/len(valid) if valid else None,
            'precision_evaluated_mean':sum(r['retrieval']['precision'] for r in valid)/len(valid) if valid else None,
            'known_total_tokens':known,'unknown_calls':unknown,'calls':sum(r['usage']['calls'] for r in rr),
            'tokens_per_retrieval_pass':known/successes if successes and not unknown else None,
            'p50_seconds':lat[math.ceil(.5*len(lat))-1] if lat else None,'p95_seconds':lat[math.ceil(.95*len(lat))-1] if lat else None}
    if spec.embedding is not None:
        for g in spec.groups:
            usages=[r['embedding_usage'] for r in rows if r['group']==g.name and 'embedding_usage' in r]
            keys=('calls','known_total_tokens','unknown_calls','failed_calls','input_texts','input_utf8_bytes','provider_seconds')
            result['groups'][g.name]['embedding_usage']={k:round(sum(u[k] for u in usages),6) for k in keys}
            result['groups'][g.name]['embedding_usage']['phases']={p:{k:round(sum(u['phases'][p][k] for u in usages),6) for k in keys} for p in ('index_build','query')}
        result['embedding_scope']=('cold index build + query embeddings per semantic cell; no rerank or LLM' if spec.embedding.index_lifecycle=='cold_per_cell' else 'shared immutable index snapshot + fresh query embeddings per semantic cell; historical build usage is not current usage')
        for g in spec.groups:
            caches=[r['index_cache'] for r in rows if r['group']==g.name and r.get('index_cache')]
            result['groups'][g.name]['index_cache']={'status_counts':dict(Counter(c['status'] for c in caches)), 'keys':sorted({c['key'] for c in caches if 'key' in c})}
    for g in spec.groups:
        diagnostics=[r['diagnostics'] for r in rows if r['group']==g.name and r.get('retrieval') is not None and 'diagnostics' in r]
        if diagnostics:
            result['groups'][g.name]['diagnostics']={'cells':len(diagnostics),'failure_stages':dict(Counter(x['failure_stage'] for x in diagnostics)),
                'candidate_recall_mean':sum(x['candidate_recall'] for x in diagnostics)/len(diagnostics),
                'query_count':sum(x['query_count'] for x in diagnostics),'queries_with_hits':sum(x['queries_with_hits'] for x in diagnostics),
                'lexical_queries_with_hits':sum(x.get('lexical_queries_with_hits',x['queries_with_hits']) for x in diagnostics),
                'semantic_queries_with_hits':sum(x.get('semantic_queries_with_hits',0) for x in diagnostics),
                'required_semantic_only_hits':sum(x.get('required_semantic_only_hits',0) for x in diagnostics)}
            if all('semantic_chunk_hits' in x for x in diagnostics):
                noise={k:sum(x[k] for x in diagnostics) for k in ('semantic_chunk_hits','semantic_file_hits','semantic_duplicate_chunk_hits','semantic_lockfile_chunk_hits','semantic_lockfile_file_hits')}
                total=noise['semantic_chunk_hits']
                result['groups'][g.name]['diagnostics'].update(noise, semantic_duplicate_chunk_rate=noise['semantic_duplicate_chunk_hits']/total if total else None,semantic_lockfile_chunk_rate=noise['semantic_lockfile_chunk_hits']/total if total else None)
            corpora=[r['semantic_corpus'] for r in rows if r['group']==g.name and r.get('retrieval') is not None and 'semantic_corpus' in r]
            if corpora:
                result['groups'][g.name]['semantic_corpus']={'cells':len(corpora),'input_chunks_per_cell':sorted({c['input_chunks'] for c in corpora}), 'included_chunks_per_cell':sorted({c['included_chunks'] for c in corpora}), 'excluded_chunks_per_cell':sorted({c['excluded_chunks'] for c in corpora}), 'excluded_paths':sorted({p for c in corpora for p in c['excluded_paths']})}
    if len(spec.groups)==2:
        a,b=[g.name for g in spec.groups]
        keyed={(r['case_id'],r['trial'],r['group']):r for r in rows}
        pairs=[]; rejected=[]
        for case in spec.case_ids:
            for trial in range(1,spec.trials+1):
                x,y=keyed.get((case,trial,a)),keyed.get((case,trial,b))
                if x and y and x.get('retrieval') and y.get('retrieval') and x.get('plan_sha256') == y.get('plan_sha256') and x.get('plan_sha256'):
                    if spec.changed_variable in ('semantic_enabled','semantic_corpus','semantic_diversity') and (not x.get('query_sha256') or x.get('query_sha256')!=y.get('query_sha256')):
                        rejected.append({'case_id':case,'trial':trial,'reason':'query_identity_mismatch'}); continue
                    if spec.changed_variable in ('semantic_corpus','semantic_diversity'):
                        if not x.get('query_vector_sha256') or x.get('query_vector_sha256')!=y.get('query_vector_sha256'):
                            rejected.append({'case_id':case,'trial':trial,'reason':'query_vector_identity_mismatch'}); continue
                        if spec.changed_variable=='semantic_diversity' and (not x.get('index_cache') or not y.get('index_cache') or x['index_cache']['snapshot_sha256']!=y['index_cache']['snapshot_sha256']):
                            rejected.append({'case_id':case,'trial':trial,'reason':'index_snapshot_mismatch'}); continue
                    pairs.append({'case_id':case,'trial':trial,'recall_delta':y['retrieval']['recall']-x['retrieval']['recall'],
                                  'precision_delta':y['retrieval']['precision']-x['retrieval']['precision']})
                    if 'diagnostics' in x and 'diagnostics' in y:
                        pairs[-1]['candidate_recall_delta']=y['diagnostics']['candidate_recall']-x['diagnostics']['candidate_recall']
        planned=len(spec.case_ids)*spec.trials
        result['comparisons'].append({'control':a,'treatment':b,'complete':len(pairs)==planned,'paired_count':len(pairs),'planned_pairs':planned,
            'pairs':pairs,'mean_recall_delta':sum(p['recall_delta'] for p in pairs)/planned if len(pairs)==planned else None,
            'mean_precision_delta':sum(p['precision_delta'] for p in pairs)/planned if len(pairs)==planned else None})
        if rejected: result['comparisons'][-1]['rejected_pairs']=rejected
        if len(pairs)==planned and all('candidate_recall_delta' in p for p in pairs):
            result['comparisons'][-1]['mean_candidate_recall_delta']=sum(p['candidate_recall_delta'] for p in pairs)/planned
        if spec.changed_variable=='max_files':
            ds=[r['diagnostics'] for r in rows if r.get('retrieval') is not None and 'diagnostics' in r]
            if len(ds)==len(matrix(spec)) and all(x['candidate_count']==0 for x in ds):
                result['comparisons'][-1]['interpretation']='uninformative_empty_candidate_pools'
    return result


async def run_suite(d: Dataset, spec: Spec, frozen: dict, adapter, output: Path, *, check_identity=lambda: None, retrieval_evaluator=grade_retrieval):
    """Adapter is a trusted Python component, not an untrusted plugin sandbox.
    No private case object or evaluator output crosses adapter call boundary.
    """
    spec.validate_for(d)
    output.mkdir(parents=True, exist_ok=False)
    atomic_json(output/'manifest.json', frozen)
    def record(event):
        with (output/'events.jsonl').open('ab') as f:
            f.write(canonical(event)+b'\n'); f.flush(); os.fsync(f.fileno())
    ledger = Ledger(spec.budget, record)
    if spec.embedding is not None:
        def embedding_record(event):
            record({**event,'type':'embedding_'+event['type']})
        ledger.embedding=Ledger(spec.embedding.budget,embedding_record)
    rows=[]; groups={g.name:g.settings for g in spec.groups}; halt=None
    for cell in matrix(spec):
        cid=cell['cell_id']; case=d.cases[cell['case_id']]; ledger.begin(cid)
        if spec.embedding is not None: ledger.embedding.begin(cid)
        row={**cell,'status':'not_run','reason':None,'retrieval':None,'plan_sha256':None,'elapsed_seconds':0.}
        start=time.monotonic()
        halt=halt or ledger.suite_block()
        if halt:
            row['reason']=halt
        else:
            try:
                check_identity()
                record({'type':'cell_started',**cell})
                # Public input is a new dict; settings are immutable scalar config.
                async with asyncio.timeout(max(.001,ledger.remaining_seconds())):
                    evidence=await adapter.run(case.input.agent_input(), groups[cell['group']], ledger)
                check_identity()
                require(evidence['repository_revision']==d.manifest.repository_revision, 'adapter revision mismatch')
                require(hex_string(evidence['plan_sha256'],64), 'missing planning identity')
                atomic_json(output/'cells'/cid/'evidence.json', evidence)
                if spec.embedding is not None:
                    settings=groups[cell['group']]; usage=ledger.embedding.usage(cid)
                    require(evidence['effective_settings']==settings.model_dump(),'adapter settings mismatch')
                    require(evidence['retrieval_backend']==('hybrid' if settings.semantic_enabled else 'lexical_only'),'adapter backend mismatch')
                    require(evidence['embedding_calls']==usage['calls'] and usage['unknown_calls']==usage['failed_calls']==0,'embedding evidence mismatch')
                    require((usage['calls']>0 and evidence['semantic_chunk_count']>0) if settings.semantic_enabled else (usage['calls']==0 and evidence['semantic_chunk_count']==0),'embedding execution mismatch')
                    require(ledger.usage(cid)['calls']==0 and evidence['rerank_calls']==0,'unexpected LLM/rerank calls')
                    if settings.semantic_enabled and spec.embedding.index_lifecycle=='shared_snapshot':
                        c=evidence.get('index_cache',{})
                        require(c.get('status') in ('hit','built') and hex_string(c.get('key'),64) and hex_string(c.get('snapshot_sha256'),64),'missing shared index evidence')
                        from agent_core.benchmark.embedding_experiment import embedding_usage
                        build=embedding_usage(ledger.embedding,cid)['phases']['index_build']
                        require((build['calls']==0 if c['status']=='hit' else build['calls']>0),'cache accounting mismatch')
                        row['index_cache']=c
                    if spec.changed_variable in ('semantic_corpus','semantic_diversity'):
                        vectors=evidence['query_vector_sha256']
                        require(hex_string(vectors,64), 'missing semantic query vector identity')
                        row['query_vector_sha256']=vectors
                        corpus=evidence['semantic_corpus']
                        require(corpus['policy']==settings.semantic_corpus and corpus['included_chunks']==evidence['semantic_chunk_count'] and corpus['input_chunks']==corpus['included_chunks']+corpus['excluded_chunks'],'semantic corpus evidence mismatch')
                        row['semantic_corpus']=corpus
                    row['query_sha256']=digest([{'task_id':t['task_id'],'queries':t['queries']} for t in evidence['capture']['task_retrievals']])
                row['evidence_sha256']=digest(evidence)
                row['plan_sha256']=evidence['plan_sha256']
                row['retrieval']=retrieval_evaluator(case,evidence['capture'])
                if 'query_trace' in evidence:
                    from agent_core.benchmark.query_calibration import diagnose
                    row['diagnostics']=diagnose(case,evidence['capture'],evidence['query_trace'])
                row['status']='evaluated'
                row['reason']=None if row['retrieval']['status']=='passed' else 'retrieval_miss_or_forbidden'
            except LeakageDenied:
                row.update(status='blocked',reason='oracle_leakage'); halt='oracle_leakage'
            except BudgetDenied as exc:
                row.update(status='blocked',retrieval=None,reason=str(exc))
            except TimeoutError:
                row.update(status='error',reason='timeout')
            except Exception as exc:
                # Do not persist provider bodies, secrets, or prompt contents in errors.
                row.update(status='error',retrieval=None,reason='infrastructure_or_model_error',error_type=getattr(exc,'cause_type',type(exc).__name__),stage=getattr(exc,'stage','adapter_or_evaluator'))
            finally:
                row['elapsed_seconds']=round(time.monotonic()-start,3)
                # Revision/source drift should halt even if an adapter failed earlier.
                try: check_identity()
                except Exception:
                    halt='identity_changed';row.update(status='error',reason=halt,retrieval=None)
        row['usage']=ledger.usage(cid)
        if spec.embedding is not None:
            from agent_core.benchmark.embedding_experiment import embedding_usage
            row['embedding_usage']=embedding_usage(ledger.embedding,cid)
        rows.append(row)
        atomic_json(output/'cells'/cid/'result.json',row)
        record({'type':'cell_finished','cell_id':cid,'status':row['status'],'reason':row['reason']})
        atomic_json(output/'report.json', {'manifest_sha256':digest(frozen),'rows':rows,'summary':summarize(spec,rows,elapsed_seconds=time.monotonic()-ledger.started),'usage':ledger.usage(),'complete':False})
    final = {'manifest_sha256':digest(frozen),'rows':rows,'summary':summarize(spec,rows,elapsed_seconds=time.monotonic()-ledger.started),'usage':ledger.usage(),'complete':True}
    atomic_json(output/'report.json',final)
    return final
