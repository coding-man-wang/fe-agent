"""Host-owned, metadata-only investigation comparison (P2a).

This is not a ResolvedChangeSurface, an oracle, or a write permission. The
candidate must come from the existing assert_artifact_ready -> to_artifact
publication boundary; a stored JSON audit row cannot establish readiness.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from math import isfinite
import re

from .ablation import comparison_digest
from .catalog import safe_path
from .contracts import InvestigationScope


class PairError(ValueError):
    def __init__(self, code: str):
        self.code = code
        super().__init__(code)


def _paths(values, *, unique=True):
    paths = tuple(values)
    if any(not isinstance(p, str) or not safe_path(p) for p in paths):
        raise PairError("pair_invalid_path")
    if unique and len(paths) != len(set(paths)):
        raise PairError("pair_duplicate_path")
    return tuple(sorted(set(paths)))


@dataclass(frozen=True)
class PairIdentity:
    task_id: str
    revision: str
    bundle_sha256: str
    scope_sha256: str

    @classmethod
    def capture(cls, bundle, *, revision):
        if not isinstance(revision, str) or not re.fullmatch(
            r"(?:[0-9a-f]{40}|[0-9a-f]{64})", revision
        ):
            raise PairError("pair_invalid_revision")
        scope = InvestigationScope.from_task(bundle.task, bundle.requirement)
        return cls(
            scope.task_id,
            revision,
            comparison_digest(bundle.model_dump(mode="json")),
            comparison_digest(scope.model_dump(mode="json")),
        )

    def assert_bundle(self, bundle, *, revision):
        if self != self.capture(bundle, revision=revision):
            raise PairError("pair_input_identity_mismatch")


@dataclass(frozen=True)
class RoleEntry:
    path: str
    role: str
    confidence: float


def _roles(artifact):
    entries = []
    for item in artifact.observed_files:

        if item.observed_role not in {
            "candidate_target",
            "dependency",
            "reference",
            "test",
            "unknown",
        }:
            raise PairError("pair_invalid_role")
        if (
            isinstance(item.confidence, bool)
            or not isinstance(item.confidence, (int, float))
            or not isfinite(item.confidence)
            or not 0 <= item.confidence <= 1
        ):
            raise PairError("pair_invalid_confidence")
        entries.append(
            RoleEntry(item.relative_path, item.observed_role, float(item.confidence))
        )
    _paths(e.path for e in entries)
    return tuple(sorted(entries, key=lambda entry: entry.path))


@dataclass(frozen=True)
class ArtifactProjection:
    identity: PairIdentity
    source: str
    artifact_sha256: str
    roles: tuple[RoleEntry, ...]
    evidence_paths: tuple[str, ...]
    admitted_paths: tuple[str, ...] | None
    read_only_paths: tuple[str, ...]
    unresolved_count: int
    candidate_run_id: str | None = None
    accepted_report_sha256: str | None = None
    initial_paths: tuple[str, ...] | None = None

    def paths_for(self, role):
        return tuple(e.path for e in self.roles if e.role == role)

    def as_metadata(self):
        return {
            "source": self.source,
            "identity": asdict(self.identity),
            "artifact_sha256": self.artifact_sha256,
            "candidate_run_id": self.candidate_run_id,
            "initial_paths": (
                list(self.initial_paths) if self.initial_paths is not None else None
            ),
            "accepted_report_sha256": self.accepted_report_sha256,
            "roles": {e.path: e.role for e in self.roles},
            "role_confidence": {e.path: e.confidence for e in self.roles},
            "candidate_targets": list(self.paths_for("candidate_target")),
            "test_role_paths": list(self.paths_for("test")),
            "evidence_paths": list(self.evidence_paths),
            "evidence_kind": (
                "delivered_context"
                if self.source == "baseline"
                else "validated_read_windows"
            ),
            "validation_boundary": (
                "legacy_builder"
                if self.source == "baseline"
                else "artifact_readiness_gate"
            ),
            "admitted_paths": (
                list(self.admitted_paths) if self.admitted_paths is not None else None
            ),
            "read_only_paths": list(self.read_only_paths),
            "unassessed_evidence_paths": sorted(
                set(self.evidence_paths) - {e.path for e in self.roles}
            ),
            "unresolved_count": self.unresolved_count,
        }


def _project(
    artifact,
    identity,
    *,
    source,
    evidence_paths,
    admitted_paths=None,
    candidate_run_id=None,
    accepted_report_sha256=None,
    initial_paths=None,
):
    if artifact.task_id != identity.task_id:
        raise PairError("pair_task_mismatch")
    roles = _roles(artifact)
    role_paths = {e.path for e in roles}
    paths = _paths(evidence_paths)
    admitted = _paths(admitted_paths) if admitted_paths is not None else None
    if not role_paths <= set(paths) or (
        admitted is not None and not set(paths) <= set(admitted)
    ):
        raise PairError("pair_evidence_mismatch")
    readonly = _paths(artifact.read_only_paths)
    if not set(readonly) <= role_paths or any(
        e.path in readonly and e.role in {"candidate_target", "test"} for e in roles
    ):
        raise PairError("pair_read_only_mismatch")
    return ArtifactProjection(
        identity,
        source,
        comparison_digest(artifact.model_dump(mode="json")),
        roles,
        paths,
        admitted,
        readonly,
        len(artifact.unresolved_questions),
        candidate_run_id,
        accepted_report_sha256,
        initial_paths,
    )


def project_baseline(artifact, bundle, *, identity, revision):
    """Baseline was accepted by its legacy builder, not the v1.6 evidence gate."""
    identity.assert_bundle(bundle, revision=revision)
    paths = _paths((item.relative_path for item in bundle.code_context), unique=False)
    return _project(artifact, identity, source="baseline", evidence_paths=paths)


def project_ready_candidate(artifact, result, *, identity):
    """Only called with an artifact returned after the existing readiness gate."""
    if (
        artifact is None
        or result.report is None
        or result.runtime.status != "completed"
        or not result.runtime.final_output
    ):
        raise PairError("pair_candidate_not_ready")
    if (
        result.revision != identity.revision
        or result.scope.task_id != identity.task_id
        or result.report.task_id != identity.task_id
    ):
        raise PairError("pair_candidate_identity_mismatch")
    if comparison_digest(result.scope.model_dump(mode="json")) != identity.scope_sha256:
        raise PairError("pair_scope_mismatch")
    if result.validation_code is not None or any(
        a.status != "resolved" for a in result.report.answers
    ):
        raise PairError("pair_candidate_not_ready")
    if artifact.unresolved_questions or _roles(result.report) != _roles(artifact):
        raise PairError("pair_candidate_projection_mismatch")
    run_id = result.runtime.run_id
    if not isinstance(run_id, str) or not run_id or len(run_id) > 80:
        raise PairError("pair_invalid_run_id")
    admitted = _paths(result.admitted_paths)
    initial = _paths(result.initial_paths)
    if not set(initial) <= set(admitted):
        raise PairError("pair_evidence_mismatch")
    return _project(
        artifact,
        identity,
        source="candidate",
        evidence_paths=result.evidence_paths,
        admitted_paths=admitted,
        candidate_run_id=run_id,
        accepted_report_sha256=comparison_digest(result.report.model_dump(mode="json")),
        initial_paths=initial,
    )


def _diff(before, after):
    before, after = set(before), set(after)
    return {
        "baseline": sorted(before),
        "candidate": sorted(after),
        "added": sorted(after - before),
        "removed": sorted(before - after),
        "shared": sorted(before & after),
    }


def _state(projection, path):
    roles = {e.path: e.role for e in projection.roles}
    if path in roles:
        return "assessed"
    if projection.source == "baseline":
        return (
            "delivered_unassessed"
            if path in projection.evidence_paths
            else "not_delivered"
        )
    if path in projection.evidence_paths:
        return "read_unassessed"
    return "admitted_not_read" if path in projection.admitted_paths else "not_admitted"


def unavailable_pair(reason, *, baseline=None):
    """An unavailable artifact is not an empty artifact. Never calculate diffs."""
    return {
        "schema_version": 1,
        "stage": "investigation",
        "comparable": False,
        "reason": reason,
        "baseline": baseline.as_metadata() if baseline is not None else None,
        "candidate": None,
        "target_diff": None,
        "role_diff": None,
        "test_role_diff": None,
        "evidence_state_diff": None,
        "semantic_correctness_verified": False,
        "write_authorization_granted": False,
    }


def compare_pair(baseline, candidate):
    """Compare raw investigation roles, not resolver-approved implementation targets."""
    if baseline.source != "baseline" or candidate.source != "candidate":
        raise PairError("pair_source_mismatch")
    if baseline.identity != candidate.identity:
        raise PairError("pair_input_identity_mismatch")
    before = {e.path: e.role for e in baseline.roles}
    after = {e.path: e.role for e in candidate.roles}
    roles = _diff(before, after)
    roles["role_changes"] = [
        {"path": p, "baseline": before[p], "candidate": after[p]}
        for p in roles["shared"]
        if before[p] != after[p]
    ]
    all_paths = sorted(set(baseline.evidence_paths) | set(candidate.admitted_paths))
    return {
        **unavailable_pair(None, baseline=baseline),
        "comparable": True,
        "candidate": candidate.as_metadata(),
        "target_diff": _diff(
            baseline.paths_for("candidate_target"),
            candidate.paths_for("candidate_target"),
        ),
        "role_diff": roles,
        "test_role_diff": _diff(
            baseline.paths_for("test"), candidate.paths_for("test")
        ),
        "evidence_state_diff": [
            {
                "path": p,
                "baseline_state": _state(baseline, p),
                "candidate_state": _state(candidate, p),
                "baseline_role": before.get(p),
                "candidate_role": after.get(p),
            }
            for p in all_paths
        ],
    }
