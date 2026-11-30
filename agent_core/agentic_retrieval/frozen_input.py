"""Host-owned, non-executable snapshot for lexical-only investigation replay.

Digest detects accidental changes, not malicious re-signing. Treat snapshots as
sensitive trusted local input; replay requires independent read authorization.
"""
from __future__ import annotations

import json
from dataclasses import asdict
from pathlib import Path
from time import perf_counter
from typing import Literal, Any
from uuid import uuid4

from pydantic import Field

from agent_core.runtime.model import RuntimeConfig
from .ablation import AblationPlan, comparison_digest, recovery_metrics
from .catalog import CommittedCatalog, ReadPolicy, assert_clean_revision
from .contracts import Contract, InvestigationScope, RetrievalBudget
from .controller import AgenticRetrievalController, default_runtime_config
from .diagnostics import runtime_diagnostics
from .evidence import EvidenceError
from .experiment_options import ExperimentOptions
from .readiness import assert_artifact_ready
from .role_coverage import role_coverage
from .retrieval import RetrievalBackend

MAX_SNAPSHOT_BYTES = 2_000_000


class FrozenInput(Contract):
    version: Literal[1] = 1
    revision: str
    scope: InvestigationScope
    initial_paths: tuple[str, ...]
    seed_ranges: dict[str, list[tuple[int, int]]]
    model_context: dict[str, Any]
    role_policy: str
    policy: ReadPolicy
    budget: RetrievalBudget
    config: RuntimeConfig
    aliases: dict[str, str] | None = None
    model_id: str = Field(min_length=1, max_length=200)
    endpoint_digest: str
    catalog_digests: dict[str, str]
    ablation: dict[str, Any]

    def plan(self):
        plan = AblationPlan(self.ablation['task_id'], tuple(self.ablation['partial_drop']), tuple(self.ablation['strong_keep']))
        if set(self.ablation) != {'task_id', 'partial_drop', 'strong_keep'} or plan.task_id != self.scope.task_id:
            raise ValueError('invalid ablation identity')
        return plan

    def validate_catalog(self, catalog):
        if self.revision != catalog.revision or self.catalog_digests != {p: catalog.digest(p) for p in catalog.files}:
            raise ValueError('frozen catalog mismatch')
        if not all(self.policy.permits(p) for p in catalog.files):
            raise ValueError('catalog outside frozen policy')
        if len(set(self.initial_paths)) != len(self.initial_paths) or set(self.seed_ranges) != set(self.initial_paths):
            raise ValueError('invalid frozen seed set')
        for path, ranges in self.seed_ranges.items():
            if path not in catalog.files or not ranges or any(not 1 <= a <= b <= len(catalog.files[path].splitlines()) for a, b in ranges):
                raise ValueError('invalid frozen seed range')
        self.plan().select('D2', self.initial_paths, self.seed_ranges, catalog.files)
        AgenticRetrievalController(llm=None, runtime_config=self.config)


def outside(path, repo):
    path = Path(path).resolve()
    if path.is_relative_to(Path(repo).resolve()):
        raise ValueError('snapshot/report must be outside investigated repository')
    return path


def write_new(path, payload, *, repo):
    path = outside(path, repo)
    encoded = json.dumps(payload, ensure_ascii=False, allow_nan=False, indent=2).encode('utf-8')
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('xb') as stream:
        stream.write(encoded)


def capture(*, path, repo, catalog, scope, initial_paths, seed_ranges, model_context, role_policy, policy, budget, config, aliases, llm, plan):
    frozen = FrozenInput(revision=catalog.revision, scope=scope, initial_paths=initial_paths,
                         seed_ranges=seed_ranges, model_context=model_context, role_policy=role_policy,
                         policy=policy, budget=budget, config=config or default_runtime_config(),
                         aliases=aliases, model_id=getattr(llm, 'model', None),
                         endpoint_digest=comparison_digest(getattr(llm, "base_url", None)),
                         catalog_digests={p: catalog.digest(p) for p in catalog.files}, ablation=asdict(plan))
    frozen.validate_catalog(catalog)
    payload = frozen.model_dump(mode='json')
    envelope = {'payload': payload, 'sha256': comparison_digest(payload)}
    if len(json.dumps(envelope, ensure_ascii=False, indent=2).encode('utf-8')) > MAX_SNAPSHOT_BYTES:
        raise ValueError('snapshot too large')
    write_new(path, envelope, repo=repo)
    return envelope['sha256']


def load_snapshot(path, *, repo):
    path = outside(path, repo)
    with path.open('rb') as stream:
        raw = stream.read(MAX_SNAPSHOT_BYTES + 1)
    if len(raw) > MAX_SNAPSHOT_BYTES:
        raise ValueError('snapshot too large')
    envelope = json.loads(raw)
    if set(envelope) != {'payload', 'sha256'} or comparison_digest(envelope['payload']) != envelope['sha256']:
        raise ValueError('snapshot digest mismatch')
    return FrozenInput.model_validate(envelope['payload']), envelope['sha256']


def derive_snapshot(source, output, *, repo, policy, extra_files):
    """Derive a new snapshot with only host-approved exact file additions.

    Original policy must be independently supplied; never widen prefixes.
    Preserve every other frozen input and verify both committed catalogs.
    """
    output = outside(output, repo)
    if output.exists():
        raise FileExistsError("derived snapshot already exists")
    frozen, parent_digest = load_snapshot(source, repo=repo)
    if policy != frozen.policy:
        raise ValueError('explicit base policy must equal frozen policy')
    if not extra_files or len(set(extra_files)) != len(extra_files) or any(policy.permits(p) for p in extra_files):
        raise ValueError('provide unique new exact file authorizations')
    assert_clean_revision(repo, frozen.revision)
    old = CommittedCatalog.from_git(repo, policy, frozen.budget, revision=frozen.revision)
    frozen.validate_catalog(old)
    expanded = ReadPolicy(allowed_prefixes=policy.allowed_prefixes,
                          allowed_paths=(*policy.allowed_paths, *extra_files))
    new = CommittedCatalog.from_git(repo, expanded, frozen.budget, revision=frozen.revision)
    if set(new.files) != set(old.files) | set(extra_files) or any(new.digest(p) != old.digest(p) for p in old.files):
        raise ValueError('unexpected catalog change')
    derived = FrozenInput.model_validate({**frozen.model_dump(mode='json'),
        'policy': expanded.model_dump(mode='json'),
        'catalog_digests': {p: new.digest(p) for p in new.files}})
    derived.validate_catalog(new)
    payload = derived.model_dump(mode='json')
    envelope = {'payload': payload, 'sha256': comparison_digest(payload)}
    if len(json.dumps(envelope, ensure_ascii=False, indent=2).encode('utf-8')) > MAX_SNAPSHOT_BYTES:
        raise ValueError('snapshot too large')
    assert_clean_revision(repo, frozen.revision)
    write_new(output, envelope, repo=repo)
    return {'parent_sha256': parent_digest, 'snapshot_sha256': envelope['sha256'], 'added_files': list(extra_files)}


async def replay(frozen, *, repo, policy, llm, groups=('D0','D1','D2'), trials=1, context_mode='legacy', experiment_options=None, include_role_rationale=False):
    options = experiment_options or ExperimentOptions()
    options.finalization_limit(frozen.config.max_output_tokens, usage_complete=True)
    if options.history_mode == "projected" and frozen.config.replay_reasoning:
        raise ValueError("projected history is incompatible with provider reasoning replay")
    if context_mode not in {'legacy', 'compact'}:
        raise ValueError('invalid context mode')
    if policy != frozen.policy:
        raise ValueError('explicit replay policy must equal frozen policy')
    if (getattr(llm, 'model', None) != frozen.model_id
            or comparison_digest(getattr(llm, 'base_url', None)) != frozen.endpoint_digest):
        raise ValueError('model identity mismatch')
    if not 1 <= trials <= 10 or not groups or len(set(groups)) != len(groups) or not set(groups) <= {'D0','D1','D2'}:
        raise ValueError('invalid replay groups/trials')
    assert_clean_revision(repo, frozen.revision)
    catalog = CommittedCatalog.from_git(repo, policy, frozen.budget, revision=frozen.revision)
    frozen.validate_catalog(catalog)
    plan = frozen.plan()
    rows = []
    for trial in range(1, trials + 1):
        experiment_id = str(uuid4())
        for group in groups:
            started = perf_counter()
            paths, ranges, removed = plan.select(group, frozen.initial_paths, frozen.seed_ranges, catalog.files)
            with catalog.mirror() as root:
                backend = RetrievalBackend(catalog, root, frozen.budget, aliases=frozen.aliases)
                await backend.prepare_semantic(None)
                result = await AgenticRetrievalController(llm=llm, runtime_config=frozen.config,
                    **({'context_mode': context_mode} if context_mode != 'legacy' else {}),
                    **({'experiment_options': options} if options != ExperimentOptions() else {})).run(
                    backend=backend, scope=frozen.scope, initial_paths=paths, seed_ranges=ranges,
                    mode='adaptive', model_context=frozen.model_context, role_policy=frozen.role_policy,
                    require_roles=True, candidate_target_ceiling=None)
            assert_clean_revision(repo, frozen.revision)
            ready = False
            readiness_code = None
            try:
                report = assert_artifact_ready(result, scope=frozen.scope, catalog=catalog)
                ready = True
            except EvidenceError as exc:
                readiness_code = exc.code
                report = None
            rows.append({'trial': trial, 'experiment_id': experiment_id, 'group': group,
                         'task_id': frozen.scope.task_id, 'revision': frozen.revision,
                         'context_mode': context_mode,
                         'experiment_options': options.model_dump(mode='json'),
                         'comparison_digest': comparison_digest(frozen.model_dump(mode='json')),
                         'candidate_run_id': getattr(result.runtime, 'run_id', None),
                         'initial_paths': list(result.initial_paths), 'admitted_paths': list(result.admitted_paths),
                         'evidence_paths': list(result.evidence_paths),
                         'consumed_artifact': None, 'artifact_ready': ready, 'readiness_code': readiness_code,
                         'status': result.runtime.status, 'reason': result.runtime.reason,
                         'validation_code': result.validation_code, 'reported_tokens': result.runtime.reported_tokens,
                         'usage_complete': result.runtime.usage_complete, 'steps': result.runtime.steps,
                         'tool_calls': result.runtime.tool_calls, 'elapsed_ms': round((perf_counter()-started)*1000,2),
                         'criteria_total': len(frozen.scope.criteria), 'criteria_resolved': len(report.answers) if ready else 0,
                         'roles': {x.relative_path:x.observed_role for x in report.observed_files} if ready else None,
                         'role_coverage': role_coverage(report, result.evidence_paths, include_rationale=include_role_rationale),
                         'selected_paths': list(paths), 'removed_paths': list(removed),
                         **recovery_metrics(removed, result, artifact_ready=ready),
                         'runtime_diagnostics': runtime_diagnostics(result), 'retrieval_events': result.retrieval_events,
                         'diagnostics': getattr(result, 'diagnostics', [])})
    return rows
