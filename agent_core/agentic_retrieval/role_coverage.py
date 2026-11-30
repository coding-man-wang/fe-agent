"""Replay diagnostics only: caller supplies a readiness-validated report.

Provenance checks are not a semantic proof of a model's rationale. No quotes,
claims, raw drafts or tool history are exported. Rationale is explicitly opt-in.
"""
from .contracts import InvestigationReport


def role_coverage(report: InvestigationReport | None, evidence_paths, *, include_rationale=False):
    if report is None:
        return None
    evidence = set(evidence_paths)
    assessed = {a.relative_path for a in report.observed_files}
    if not assessed <= evidence:
        raise ValueError('role coverage requires evidence-backed assessments')
    assessments = []
    for item in sorted(report.observed_files, key=lambda a: a.relative_path):
        row = {
            'path': item.relative_path, 'role': item.observed_role,
            'criterion_ids': list(item.criterion_ids), 'confidence': item.confidence,
            'citations': [{'evidence_id': c.evidence_id, 'line': c.line,
                           'end_line': c.end_line} for c in item.citations],
        }
        if include_rationale:
            row['model_rationale'] = item.rationale
        assessments.append(row)
    return {
        'evidence_file_count': len(evidence), 'assessed_file_count': len(assessed),
        'unassessed_evidence_paths': sorted(evidence - assessed),
        'test_role_paths': sorted(a.relative_path for a in report.observed_files if a.observed_role == 'test'),
        'candidate_target_paths': sorted(a.relative_path for a in report.observed_files if a.observed_role == 'candidate_target'),
        'assessments': assessments,
        'rationale_included': bool(include_rationale),
        'semantic_correctness_verified': False,
    }
