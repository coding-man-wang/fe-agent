"""Host-only, shadow-only controlled seed-context ablation.

The plan is not part of the model payload or the read policy.
"""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
import re


class AblationPreconditionError(ValueError):
    code = "ablation_precondition_failed"


@dataclass(frozen=True)
class AblationPlan:
    task_id: str
    partial_drop: tuple[str, ...]
    strong_keep: tuple[str, ...]

    def __post_init__(self):
        if not re.fullmatch(r'[A-Za-z0-9_.-]{1,80}', self.task_id):
            raise ValueError('ablation requires an exact task id')
        for paths in (self.partial_drop, self.strong_keep):
            if not paths or len(set(paths)) != len(paths):
                raise ValueError('ablation path lists must be nonempty and unique')
            if any(not p or p.startswith('/') or any(x in p for x in ('\\', ':', '*', '?')) or any(x in ('', '.', '..') for x in p.split('/')) for p in paths):
                raise ValueError('ablation requires exact relative file paths')
        if set(self.partial_drop) & set(self.strong_keep):
            raise ValueError('partial drop and strong keep must be disjoint')

    @classmethod
    def from_env(cls, env, *, mode):
        keys = ('FE_AGENT_V16_ABLATION_TASK', 'FE_AGENT_V16_ABLATION_DROP', 'FE_AGENT_V16_ABLATION_KEEP')
        values = [env.get(k, '').strip() for k in keys]
        if not any(values):
            return None
        if mode != 'shadow' or not all(values):
            raise ValueError('ablation requires shadow mode and all three ablation settings')
        return cls(values[0], tuple(p.strip() for p in values[1].split(';')), tuple(p.strip() for p in values[2].split(';')))

    def select(self, group, paths, ranges, catalog_paths):
        original = tuple(dict.fromkeys(paths))
        allowed = set(catalog_paths)
        available = set(original)
        # Experimental precondition: every selected path has a real authorized
        # source range. Never claim a deliberate removal of an absent seed.
        if not available <= allowed or any(not ranges.get(p) for p in original):
            raise AblationPreconditionError('ablation baseline contains unauthorized or unseedable paths')
        partial, keep = set(self.partial_drop), set(self.strong_keep)
        if not (partial | keep) <= available:
            raise AblationPreconditionError('ablation requested path is absent from baseline context')
        strong_drop = available - keep
        if not partial < strong_drop:
            raise AblationPreconditionError('D2 must remove strictly more paths than D1')
        if group not in ('D0', 'D1', 'D2'):
            raise ValueError('unknown ablation group')
        removed = set() if group == 'D0' else partial if group == 'D1' else strong_drop
        selected = tuple(p for p in original if p not in removed)
        return selected, {p: list(ranges[p]) for p in selected}, tuple(p for p in original if p in removed)


def comparison_digest(payload):
    return hashlib.sha256(json.dumps(payload, sort_keys=True, ensure_ascii=False, separators=(',', ':'), allow_nan=False).encode('utf-8')).hexdigest()


def recovery_metrics(removed, result, *, artifact_ready):
    removed = set(removed)
    initial = set(result.initial_paths)
    seeds = {w.path for w in result.seed_evidence}
    admitted = set(result.admitted_paths)
    evidence = set(result.evidence_paths)
    cited = {c.path for a in result.report.answers for c in a.citations} if artifact_ready and result.report else set()
    roles = {x.relative_path for x in result.report.observed_files} if artifact_ready and result.report else set()
    applied = not (removed & (initial | seeds))
    return {
        'effective_seed_paths': sorted(seeds),
        'ablation_applied': applied,
        'admitted_recovered_paths': sorted(removed & admitted),
        'recovered_paths': sorted(removed & evidence),
        'unrecovered_paths': sorted(removed - evidence),
        'cited_recovered_paths': sorted(removed & cited),
        'role_recovered_paths': sorted(removed & roles),
        'removed_file_recovery': len(removed & evidence) / len(removed) if removed and applied else None,
        'removed_file_cited_recovery': len(removed & cited) / len(removed) if removed and applied and artifact_ready else None,
    }
