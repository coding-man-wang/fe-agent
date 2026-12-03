"""P2b: run-scoped, audit-only candidate surface resolution.

No artifact-store writes, oracle, patch generation or execution authorization.
Only a complete set of accepted upstream investigation pairs may be substituted.
"""
from dataclasses import dataclass
import hashlib
import json
from time import perf_counter


def digest(model):
    return hashlib.sha256(json.dumps(model.model_dump(mode="json"),
        sort_keys=True, ensure_ascii=False, separators=(",", ":"),
        allow_nan=False).encode("utf-8")).hexdigest()


@dataclass(frozen=True)
class AcceptedPair:
    revision: str
    baseline_digest: str
    candidate_digest: str
    candidate_json: str
    run_id: str


def input_identity(bundle, selection, investigations, executions):
    return (digest(bundle), digest(selection),
            tuple(digest(a) for a in investigations),
            tuple(digest(a) for a in executions))


class ShadowSurface:
    def __init__(self, revision, *, max_resolutions=8):
        self.revision = revision
        self._pairs = {}
        self._attempted = set()
        self._resolved = {}
        self.max_resolutions = max_resolutions

    def invalidate(self, task_id):
        self._pairs.pop(task_id, None)
        self._resolved.clear()

    def capture(self, baseline, candidate, *, revision, run_id):
        # Caller is the live, successful Artifact Pair boundary, not JSON audit.
        if revision != self.revision or baseline.task_id != candidate.task_id or not run_id:
            raise ValueError("surface_pair_identity_mismatch")
        if candidate.unresolved_questions:
            raise ValueError("surface_candidate_unresolved")
        self._pairs[baseline.task_id] = AcceptedPair(
            revision, digest(baseline), digest(candidate),
            candidate.model_dump_json(), run_id)

    def candidate_investigations(self, investigations):
        result=[]
        for a in investigations:
            pair=self._pairs[a.task_id]
            if pair.baseline_digest != digest(a): raise ValueError("surface_upstream_identity_mismatch")
            candidate=type(a).model_validate_json(pair.candidate_json)
            if digest(candidate)!=pair.candidate_digest: raise ValueError("surface_candidate_identity_mismatch")
            result.append(candidate)
        return result

    def take_candidate(self, task_id, report):
        # One-shot live object, never reconstruct authorization from JSONL.
        candidate=self._resolved.pop(task_id,None)
        if candidate is None or not report.get("comparable") or digest(candidate)!=report["candidate"]["sha256"]:
            return None
        return candidate

    async def compare(self, *, bundle, selection, investigations, executions,
                      expected_ids, baseline, resolver, assert_revision,
                      fail_on_unresolved=False, baseline_inputs=None):
        task_id = bundle.task.task_id
        self._resolved.pop(task_id, None)
        start = perf_counter()
        report = {"schema_version": 1, "stage": "change_surface",
                  "task_id": task_id, "revision": self.revision,
                  "comparable": False, "reason": None, "baseline": None,
                  "candidate": None, "diff": None, "upstream_pairs": [],
                  "consumed_surface": "baseline", "write_authorization_granted": False,
                  "semantic_correctness_verified": False, "resolver_invoked": False}
        def stop(reason):
            report["reason"] = reason
            report["elapsed_ms"] = round((perf_counter()-start)*1000, 2)
            return report
        try:
            report["baseline"] = surface_metadata(baseline)
            if baseline.task_id != task_id:
                return stop("surface_task_identity_mismatch")
            ids = [a.task_id for a in investigations]
            if not expected_ids or len(ids) != len(set(ids)) or set(ids) != set(expected_ids):
                return stop("surface_upstream_incomplete")
            candidates = []
            for artifact in investigations:
                pair = self._pairs.get(artifact.task_id)
                if pair is None:
                    return stop("surface_candidate_unavailable")
                if pair.revision != self.revision or pair.baseline_digest != digest(artifact):
                    return stop("surface_upstream_identity_mismatch")
                candidate = type(artifact).model_validate_json(pair.candidate_json)
                if candidate.task_id != artifact.task_id or digest(candidate) != pair.candidate_digest:
                    return stop("surface_candidate_identity_mismatch")
                candidates.append(candidate)
                report["upstream_pairs"].append({"task_id": artifact.task_id,
                    "baseline_sha256": pair.baseline_digest,
                    "candidate_sha256": pair.candidate_digest, "candidate_run_id": pair.run_id})
            if task_id in self._attempted or len(self._attempted) >= self.max_resolutions:
                return stop("surface_resolution_budget_exhausted")
            assert_revision()
            # Copy all inputs. Keep downstream bundle/selection/execution facts
            # identical; replace only explicit upstream investigation artifacts.
            original = input_identity(bundle, selection, investigations, executions)
            if baseline_inputs is None or original != baseline_inputs:
                return stop("surface_baseline_input_mismatch")
            baseline_digest = digest(baseline)
            self._attempted.add(task_id)
            report["resolver_invoked"] = True
            candidate_surface = await resolver.resolve(
                bundle=bundle.model_copy(deep=True), selection=selection.model_copy(deep=True),
                upstream_investigations=candidates,
                upstream_executions=[a.model_copy(deep=True) for a in executions])
            assert_revision()
            if (original != input_identity(bundle, selection, investigations, executions)
                    or baseline_digest != digest(baseline)):
                return stop("surface_input_changed")
            if candidate_surface.task_id != task_id:
                return stop("surface_task_identity_mismatch")
            if fail_on_unresolved and candidate_surface.unresolved:
                return stop("surface_candidate_unresolved")
            report["input_sha256"] = {"bundle": original[0], "selection": original[1],
                                      "investigations": list(original[2]), "executions": list(original[3])}
            report["candidate"] = surface_metadata(candidate_surface)
            report["diff"] = surface_diff(report["baseline"], report["candidate"])
            report["comparable"] = True
            self._resolved[task_id] = candidate_surface.model_copy(deep=True)
            return stop(None)
        except Exception as exc:
            report["error_type"] = type(exc).__name__
            return stop("surface_shadow_failed")


FIELDS = ("implementation_targets", "dependencies", "references", "tests", "create_files")


def surface_metadata(surface):
    return {"task_id": surface.task_id, "sha256": digest(surface),
            **{key: sorted(getattr(surface, key)) for key in FIELDS},
            "execution_disposition": surface.execution_disposition,
            "unresolved_count": len(surface.unresolved)}


def surface_diff(before, after):
    diff = {}
    for key in FIELDS:
        a, b = set(before[key]), set(after[key])
        diff[key] = {"added": sorted(b-a), "removed": sorted(a-b), "shared": sorted(a&b)}
    diff["execution_disposition"] = {"baseline": before["execution_disposition"],
                                     "candidate": after["execution_disposition"]}
    return diff
