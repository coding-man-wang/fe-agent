"""Revalidate the accepted report at the Harness publication boundary.

No role inference, oracle input, repository writes or model calls here.
"""
from .evidence import CompletionGate, EvidenceError, EvidenceLedger


def assert_artifact_ready(result, *, scope, catalog, ceiling=None):
    if result.runtime.status != 'completed' or result.report is None or not result.runtime.final_output:
        raise EvidenceError('artifact_not_completed', 'no accepted report')
    if result.revision != catalog.revision or result.scope != scope:
        raise EvidenceError('artifact_identity_mismatch', 'task contract or revision mismatch')
    report = CompletionGate(scope, catalog, result.seed_evidence, require_roles=True,
                            candidate_target_ceiling=ceiling).validate(
                                result.runtime.final_output, result.runtime.observations)
    if report != result.report:
        raise EvidenceError('artifact_report_mismatch', 'accepted report differs from published report')
    ledger = EvidenceLedger.from_observations(catalog, result.seed_evidence, result.runtime.observations)
    actual_paths = {w.path for w in ledger.windows}
    if actual_paths != set(result.evidence_paths) or not actual_paths <= set(result.admitted_paths):
        raise EvidenceError('artifact_evidence_mismatch', 'evidence provenance differs from admitted paths')
    return report


def role_comparison(baseline, candidate):
    """Compare all roles (not just production targets); absence is not removal."""
    def roles(artifact):
        return {item.relative_path: item.observed_role for item in artifact.observed_files}
    before = roles(baseline) if baseline is not None else None
    after = roles(candidate) if candidate is not None else None
    comparable = before is not None and after is not None
    return {'comparable': comparable, 'baseline_roles': before, 'candidate_roles': after,
            'added_paths': sorted(after.keys() - before.keys()) if comparable else None,
            'removed_paths': sorted(before.keys() - after.keys()) if comparable else None,
            'role_changes': [{'path': p, 'baseline': before[p], 'candidate': after[p]}
                             for p in sorted(before.keys() & after.keys()) if before[p] != after[p]] if comparable else None}
