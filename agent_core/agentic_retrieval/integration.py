"""Opt-in adapter for HarnessV1Coordinator.investigation_builder.

Shadow returns exactly the original builder's result; active consumes only a
validated report. Neither mode changes the patch writer or Scope Guard.
"""

from __future__ import annotations

import json
import logging
import os
from pathlib import Path
from time import perf_counter
from typing import Literal
from uuid import uuid4

from agent_core.change_surface.errors import InvestigationArtifactBuildError
from agent_core.change_surface.investigation import InvestigationArtifactBuilder
from agent_core.change_surface.model import (
    InvestigationArtifact,
    ObservedRepositoryFile,
)
from agent_core.llm.retrying import RetryingLLM
from agent_core.runtime.model import RuntimeConfig

from .catalog import CommittedCatalog, ReadPolicy, assert_clean_revision
from .contracts import InvestigationReport, InvestigationScope, RetrievalBudget
from .controller import AgenticRetrievalController
from .evidence import EvidenceError
from .retrieval import RetrievalBackend
from .diagnostics import runtime_diagnostics
from .readiness import assert_artifact_ready, role_comparison
from .ablation import (
    AblationPlan,
    AblationPreconditionError,
    comparison_digest,
    recovery_metrics,
)
from .artifact_pair import (
    PairError,
    PairIdentity,
    compare_pair,
    project_baseline,
    project_ready_candidate,
    unavailable_pair,
)

logger = logging.getLogger(__name__)


def _source_ranges(bundle, catalog: CommittedCatalog):
    """Use baseline range metadata; re-read only complete committed lines.

    Full files are checked against their original text (newline normalization
    is allowed). Partial/symbol windows are rebuilt from declared source ranges,
    not from rendered context text or a guessed line mapping.
    """
    paths = []
    ranges: dict[str, list[tuple[int, int]]] = {}
    for item in bundle.code_context:
        path = item.relative_path
        if path not in paths:
            paths.append(path)
        if path not in catalog.files:
            continue
        lines = catalog.files[path].splitlines()
        ranges.setdefault(path, [])
        if item.content_mode == "full_file":
            if item.content.splitlines() != lines:
                raise EvidenceError(
                    "baseline_source_mismatch",
                    "baseline file differs from pinned commit",
                )
            if lines:
                ranges[path].append((1, len(lines)))
        elif item.content_mode == "symbol_window":
            for segment in item.segments:
                if not 1 <= segment.start_line <= segment.end_line <= len(lines):
                    raise EvidenceError(
                        "baseline_range_mismatch", "invalid source segment"
                    )
                ranges[path].append((segment.start_line, segment.end_line))
        else:
            # Existing char-clipped context can end inside a line. Only accept
            # complete baseline lines as seed evidence; clipped tail is omitted.
            if item.start_line is None or item.end_line is None:
                continue
            start, end = item.start_line, item.end_line
            if not 1 <= start <= end <= len(lines):
                raise EvidenceError("baseline_range_mismatch", "invalid source range")
            delivered = item.content.splitlines()
            source = lines[start - 1 : end]
            complete = 0
            for original, actual in zip(source, delivered):
                if original != actual:
                    break
                complete += 1
            if complete:
                ranges[path].append((start, start + complete - 1))
            # A mismatch before the last delivered line is not normal clipping.
            if complete < max(0, len(delivered) - 1) or len(delivered) > len(source):
                raise EvidenceError(
                    "baseline_source_mismatch",
                    "baseline range differs from pinned source",
                )
    return tuple(paths), ranges


def _role_policy(builder: InvestigationArtifactBuilder) -> str:
    # Preserve the actual existing Responsibility Ownership / cross-layer /
    # minimal-change policy. The v1.6 prompt defines the new JSON contract.
    prompt = builder._build_system_prompt(schema={})
    marker = "\nJSON Schema："
    if marker not in prompt:
        raise ValueError("InvestigationArtifactBuilder prompt contract changed")
    return prompt.rsplit(marker, 1)[0].strip()


def _safe_model_context(builder, bundle):
    payload = builder._build_payload(bundle=bundle)
    payload.pop("code_context", None)
    payload.pop("context_budget", None)
    if isinstance(payload.get("repository"), dict):
        payload["repository"].pop("root_path", None)
    # Upstream artifacts are application metadata, not verified current-source
    # evidence. Preserve execution identity/paths only, not embedded code or
    # previous model claims that may fall outside this read policy.
    upstream = []
    for item in payload.get("upstream_artifacts", []):
        if not isinstance(item, dict):
            continue
        metadata = {
            k: item[k]
            for k in ("artifact_type", "task_id", "repository_revision")
            if k in item and isinstance(item[k], str)
        }
        data = item.get("payload", item.get("data", item))
        if isinstance(data, dict):
            for k in ("task_id", "repository_revision"):
                if k in data and isinstance(data[k], str):
                    metadata[k] = data[k]
            if metadata.get("artifact_type") == "execution" and isinstance(
                data.get("changed_files"), list
            ):
                metadata["changed_files"] = [
                    p if isinstance(p, str) else {"relative_path": p["relative_path"]}
                    for p in data["changed_files"]
                    if isinstance(p, str)
                    or (isinstance(p, dict) and isinstance(p.get("relative_path"), str))
                ]
        if metadata:
            upstream.append(metadata)
    payload["upstream_artifacts"] = upstream
    return payload


def _cite(citation) -> str:
    end = citation.end_line or citation.line
    location = str(citation.line) if end == citation.line else f"{citation.line}-{end}"
    return f"[{citation.evidence_id}] {citation.path}:{location}\n{citation.quote}"


def to_artifact(
    report: InvestigationReport, *, read_only_paths=()
) -> InvestigationArtifact:
    """Caller must first pass CompletionGate; do not map locators to write roles."""
    if any(answer.status != "resolved" for answer in report.answers):
        raise ValueError("unresolved report cannot be consumed")
    return InvestigationArtifact(
        task_id=report.task_id,
        summary="；".join(answer.claim for answer in report.answers),
        observed_files=[
            ObservedRepositoryFile(
                relative_path=item.relative_path,
                observed_role=item.observed_role,
                confidence=item.confidence,
                evidence=[
                    f"{item.rationale}\n{_cite(citation)}"
                    for citation in item.citations
                ],
            )
            for item in report.observed_files
        ],
        findings=[
            f"{answer.claim}\n" + "\n".join(_cite(c) for c in answer.citations)
            for answer in report.answers
        ],
        unresolved_questions=[],
        read_only_paths=list(read_only_paths),
    )


def _targets(artifact):
    return (
        sorted(
            item.relative_path
            for item in artifact.observed_files
            if item.observed_role == "candidate_target"
        )
        if artifact is not None
        else []
    )


class AgenticInvestigationBuilder:
    def __init__(
        self,
        *,
        baseline_builder: InvestigationArtifactBuilder,
        repository_root: str | Path,
        expected_revision: str,
        read_policy: ReadPolicy,
        mode: Literal["shadow", "active"],
        report_path: Path,
        budget: RetrievalBudget | None = None,
        runtime_config: RuntimeConfig | None = None,
        runtime_llm=None,
        embedding_provider=None,
        approved_target_candidates: tuple[str, ...] = (),
        aliases=None,
        ablation: AblationPlan | None = None,
        artifact_pair: bool = False,
    ):
        if mode not in {"shadow", "active"}:
            raise ValueError("invalid integration mode")
        if any(not read_policy.permits(path) for path in approved_target_candidates):
            raise ValueError("approved target candidate is outside read policy")
        if ablation is not None and mode != "shadow":
            raise ValueError("ablation is shadow-only")
        if type(artifact_pair) is not bool or (artifact_pair and mode != "shadow"):
            raise ValueError("artifact pair comparison is shadow-only")
        self.artifact_pair = artifact_pair
        self.ablation = ablation
        self.baseline = baseline_builder
        self.llm = baseline_builder.llm  # preserve existing builder interface
        self.runtime_llm = runtime_llm if runtime_llm is not None else self.llm
        # Runtime owns retries. The ordinary baseline builder keeps its own policy.
        while isinstance(self.runtime_llm, RetryingLLM):
            self.runtime_llm = self.runtime_llm.llm
        self.root = Path(repository_root).resolve(strict=True)
        self.revision = expected_revision
        self.policy = read_policy
        self.mode = mode
        self.report_path = Path(report_path).resolve()
        if self.report_path.is_relative_to(self.root):
            raise ValueError("audit path must be outside the investigated repository")
        self.budget = budget or RetrievalBudget()
        self.config = runtime_config
        self.embedding_provider = embedding_provider
        self.approved_target_candidates = frozenset(approved_target_candidates)
        self.aliases = aliases

    def _audit(self, data: dict):
        self.report_path.parent.mkdir(parents=True, exist_ok=True)
        with self.report_path.open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(data, ensure_ascii=False, allow_nan=False) + "\n")

    async def _candidate(self, bundle, *, ablation_audit=None):
        # The legacy fresh preparation uses the working tree for Baseline.
        # Require it to match the approved commit before treating its selection
        # as a comparable initial context. Candidate source itself is pinned.
        assert_clean_revision(self.root, self.revision)
        catalog = CommittedCatalog.from_git(
            self.root, self.policy, self.budget, revision=self.revision
        )
        scope = InvestigationScope.from_task(bundle.task, bundle.requirement)
        initial_paths, seed_ranges = _source_ranges(bundle, catalog)
        model_context = _safe_model_context(self.baseline, bundle)
        role_policy = _role_policy(self.baseline)

        # Opt-in capture of the unablated, sanitized candidate input, once per batch.
        snapshot_dir = os.getenv("FE_AGENT_V16_FROZEN_DIR", "").strip()
        if (
            snapshot_dir
            and ablation_audit is not None
            and ablation_audit["group"] == "D0"
        ):
            from .frozen_input import capture

            if (
                self.mode != "shadow"
                or self.ablation is None
                or self.embedding_provider is not None
            ):
                raise ValueError("frozen capture requires lexical-only shadow ablation")
            snapshot_path = Path(snapshot_dir) / (
                ablation_audit["experiment_id"] + ".json"
            )
            digest = capture(
                path=snapshot_path,
                repo=self.root,
                catalog=catalog,
                scope=scope,
                initial_paths=initial_paths,
                seed_ranges=seed_ranges,
                model_context=model_context,
                role_policy=role_policy,
                policy=self.policy,
                budget=self.budget,
                config=self.config,
                aliases=self.aliases,
                llm=self.runtime_llm,
                plan=self.ablation,
            )
            ablation_audit.update(
                snapshot_path=str(snapshot_path.resolve()), snapshot_sha256=digest
            )
        if ablation_audit is not None:
            if self.mode != "shadow" or self.ablation is None:
                raise ValueError("ablation is shadow-only")
            ablation_audit.update(
                original_paths=list(initial_paths),
                comparison_digest=comparison_digest(
                    {
                        "revision": self.revision,
                        "scope": scope.model_dump(mode="json"),
                        "initial_paths": initial_paths,
                        "seed_ranges": seed_ranges,
                        "model_context": model_context,
                        "role_policy": role_policy,
                        "budget": self.budget.model_dump(mode="json"),
                        "read_policy": self.policy.model_dump(mode="json"),
                        "semantic_enabled": self.embedding_provider is not None,
                        "runtime_config": (
                            self.config.model_dump(mode="json") if self.config else None
                        ),
                    }
                ),
            )
            initial_paths, seed_ranges, removed = self.ablation.select(
                ablation_audit["group"], initial_paths, seed_ranges, catalog.files
            )
            ablation_audit.update(
                selected_paths=list(initial_paths), removed_paths=list(removed)
            )
        if self.mode == "active":
            # Reading a new file does not automatically extend the original
            # investigation's candidate-target upper bound. Newly discovered
            # write candidates require a separate host approval.
            ceiling = (
                frozenset(path for path in initial_paths if path in catalog.files)
                | self.approved_target_candidates
            )
        else:
            ceiling = None
        with catalog.mirror() as root:
            backend = RetrievalBackend(catalog, root, self.budget, aliases=self.aliases)
            await backend.prepare_semantic(self.embedding_provider)
            result = await AgenticRetrievalController(
                llm=self.runtime_llm, runtime_config=self.config
            ).run(
                backend=backend,
                scope=scope,
                initial_paths=initial_paths,
                seed_ranges=seed_ranges,
                mode="adaptive",
                model_context=model_context,
                role_policy=role_policy,
                require_roles=True,
                candidate_target_ceiling=ceiling,
            )
        assert_clean_revision(self.root, self.revision)
        candidate = None
        if result.report is not None and result.runtime.status == "completed":
            try:
                report = assert_artifact_ready(
                    result, scope=scope, catalog=catalog, ceiling=ceiling
                )
            except EvidenceError as exc:
                result.diagnostics.append(
                    {"code": "artifact_readiness_blocked", "validation_code": exc.code}
                )
            else:
                # All dynamically read evidence outside the host ceiling remains read-only,
                # including evidence not used in a role assessment.
                read_only = sorted(
                    path
                    for path in result.evidence_paths
                    if ceiling is not None and path not in ceiling
                )
                candidate = to_artifact(report, read_only_paths=read_only)
        return result, candidate

    async def build(self, *, bundle) -> InvestigationArtifact:
        # Shadow uses the original result object and never puts the candidate
        # artifact into the run-scoped ArtifactStore.
        pair_kwargs = {}
        pair_enabled = (
            getattr(self, "artifact_pair", False)
            and self.mode == "shadow"
            and (self.ablation is None or bundle.task.task_id == self.ablation.task_id)
        )
        baseline_identity = None
        if pair_enabled:
            try:
                assert_clean_revision(self.root, self.revision)
                baseline_identity = PairIdentity.capture(bundle, revision=self.revision)
            except Exception as exc:
                pair_kwargs["pair_capture_error"] = (
                    exc.code
                    if isinstance(exc, PairError)
                    else "pair_baseline_capture_failed"
                )
        baseline_started = perf_counter()
        baseline = (
            await self.baseline.build(bundle=bundle) if self.mode == "shadow" else None
        )
        baseline_elapsed_ms = (
            round((perf_counter() - baseline_started) * 1000, 2)
            if baseline is not None
            else None
        )
        if baseline_identity is not None:
            try:
                assert_clean_revision(self.root, self.revision)
                pair_kwargs["baseline_projection"] = project_baseline(
                    baseline, bundle, identity=baseline_identity, revision=self.revision
                )
            except Exception as exc:
                pair_kwargs["pair_capture_error"] = (
                    exc.code
                    if isinstance(exc, PairError)
                    else "pair_baseline_capture_failed"
                )
        if self.ablation is not None:
            if bundle.task.task_id != self.ablation.task_id:
                try:
                    self._audit(
                        {
                            "task_id": bundle.task.task_id,
                            "revision": self.revision,
                            "mode": "shadow",
                            "status": "skipped",
                            "reason": "ablation_task_not_selected",
                            "consumed_artifact": "baseline",
                            "artifact_ready": False,
                        }
                    )
                except Exception:
                    logger.warning("v1.6 shadow audit failed", exc_info=True)
                return baseline
            # Same task, baseline, scope, source revision and configuration.
            # Each group creates a new controller/backend/session in _candidate.
            experiment_id = str(uuid4())
            for group in ("D0", "D1", "D2"):
                await self._build_one(
                    bundle,
                    baseline,
                    baseline_elapsed_ms,
                    group=group,
                    experiment_id=experiment_id,
                    **pair_kwargs,
                )
            return baseline
        return await self._build_one(
            bundle, baseline, baseline_elapsed_ms, **pair_kwargs
        )

    async def _build_one(
        self,
        bundle,
        baseline,
        baseline_elapsed_ms,
        *,
        group=None,
        experiment_id=None,
        baseline_projection=None,
        pair_capture_error=None,
    ):
        started = perf_counter()
        data = {
            "task_id": bundle.task.task_id,
            "revision": self.revision,
            "mode": self.mode,
            "baseline_targets": _targets(baseline),
            "baseline_elapsed_ms": baseline_elapsed_ms,
            "consumed_artifact": "baseline" if baseline is not None else None,
            "artifact_ready": False,
            "role_comparison": role_comparison(baseline, None),
        }
        candidate = None
        result = None
        candidate_bundle = None
        candidate_identity = None
        pair_enabled = getattr(self, "artifact_pair", False) and self.mode == "shadow"
        ablation_audit = (
            {"group": group, "experiment_id": experiment_id, "ablation_applied": False}
            if group is not None
            else None
        )
        if ablation_audit is not None:
            data["ablation"] = ablation_audit
        try:
            candidate_bundle = bundle.model_copy(deep=True)
            if (
                pair_enabled
                and baseline_projection is not None
                and pair_capture_error is None
            ):
                try:
                    candidate_identity = PairIdentity.capture(
                        candidate_bundle, revision=self.revision
                    )
                    if candidate_identity != baseline_projection.identity:
                        raise PairError("pair_input_identity_mismatch")
                except Exception as exc:
                    pair_capture_error = (
                        exc.code
                        if isinstance(exc, PairError)
                        else "pair_candidate_capture_failed"
                    )
            if ablation_audit is None:
                result, candidate = await self._candidate(candidate_bundle)
            else:
                result, candidate = await self._candidate(
                    candidate_bundle, ablation_audit=ablation_audit
                )
                ablation_audit.update(
                    recovery_metrics(
                        ablation_audit["removed_paths"],
                        result,
                        artifact_ready=candidate is not None,
                    )
                )
            data.update(
                status=result.runtime.status,
                reason=result.runtime.reason,
                candidate_run_id=result.runtime.run_id,
                validation_code=result.validation_code,
                reported_tokens=result.runtime.reported_tokens,
                usage_complete=result.runtime.usage_complete,
                steps=result.runtime.steps,
                tool_calls=result.runtime.tool_calls,
                initial_paths=list(result.initial_paths),
                admitted_paths=list(result.admitted_paths),
                evidence_paths=list(result.evidence_paths),
                candidate_targets=_targets(candidate),
                read_only_paths=(
                    list(candidate.read_only_paths) if candidate is not None else []
                ),
                added_targets=(
                    sorted(set(_targets(candidate)) - set(_targets(baseline)))
                    if baseline is not None
                    else []
                ),
                removed_targets=(
                    sorted(set(_targets(baseline)) - set(_targets(candidate)))
                    if baseline is not None and candidate is not None
                    else []
                ),
                retrieval_events=result.retrieval_events,
                diagnostics=result.diagnostics,
            )
            data["runtime_diagnostics"] = runtime_diagnostics(result)
            data.update(
                artifact_ready=candidate is not None,
                role_comparison=role_comparison(baseline, candidate),
                criteria_total=len(result.scope.criteria),
                criteria_resolved=(
                    sum(a.status == "resolved" for a in result.report.answers)
                    if result.report
                    else 0
                ),
                consumed_artifact=(
                    "baseline"
                    if self.mode == "shadow"
                    else ("candidate" if candidate is not None else None)
                ),
            )
            if candidate is None and self.mode == "active":
                raise InvestigationArtifactBuildError(
                    f"v1.6 investigation blocked: {result.validation_code or result.runtime.reason}"
                )
        except Exception as exc:
            if (
                isinstance(exc, AblationPreconditionError)
                and ablation_audit is not None
            ):
                ablation_audit["precondition_error"] = str(exc)
            if "status" not in data:
                data.update(
                    status="failed", reason=getattr(exc, "code", type(exc).__name__)
                )
            data["error_type"] = type(exc).__name__
            if self.mode == "active":
                data["elapsed_ms"] = round((perf_counter() - started) * 1000, 2)
                self._audit(data)
                raise
        if pair_enabled:
            # Pair evaluation is audit-only. Never replace or suppress the legacy artifact.
            pair = unavailable_pair(
                pair_capture_error or "pair_baseline_unavailable",
                baseline=baseline_projection,
            )
            try:
                if pair_capture_error is not None or baseline_projection is None:
                    pass
                elif (
                    not data["artifact_ready"]
                    or "error_type" in data
                    or candidate is None
                ):
                    pair = unavailable_pair(
                        "pair_candidate_not_ready", baseline=baseline_projection
                    )
                else:
                    assert_clean_revision(self.root, self.revision)
                    candidate_identity.assert_bundle(
                        candidate_bundle, revision=self.revision
                    )
                    baseline_projection.identity.assert_bundle(
                        bundle, revision=self.revision
                    )
                    if (
                        comparison_digest(baseline.model_dump(mode="json"))
                        != baseline_projection.artifact_sha256
                    ):
                        raise PairError("pair_baseline_artifact_changed")
                    projection = project_ready_candidate(
                        candidate, result, identity=candidate_identity
                    )
                    pair = compare_pair(baseline_projection, projection)
            except Exception as exc:
                pair = unavailable_pair(
                    (
                        exc.code
                        if isinstance(exc, PairError)
                        else "pair_comparison_failed"
                    ),
                    baseline=baseline_projection,
                )
            data["artifact_pair"] = pair
        data["elapsed_ms"] = round((perf_counter() - started) * 1000, 2)
        if self.mode == "shadow":
            try:
                self._audit(data)
            except Exception:
                logger.warning("v1.6 shadow audit failed", exc_info=True)
            assert baseline is not None
            return baseline
        self._audit(data)
        if candidate is None:
            raise InvestigationArtifactBuildError(
                "v1.6 investigation has no accepted artifact"
            )
        # Recheck just before crossing the existing Harness artifact boundary.
        assert_clean_revision(self.root, self.revision)
        return candidate


def make_embedding_provider(enabled: bool):
    if not enabled:
        return None
    from agent_core.codebase.openai_embedding import OpenAIEmbeddingProvider

    return OpenAIEmbeddingProvider(
        model=os.environ["EMBEDDING_MODEL_ID"],
        api_key=os.environ["EMBEDDING_API_KEY"],
        base_url=os.getenv("EMBEDDING_BASE_URL"),
        batch_size=20,
    )


def maybe_agentic_builder(
    *, baseline_builder, repository_root, expected_revision, report_path
):
    """Default off; explicit host-only environment settings for fresh Harness runs."""
    mode = os.getenv("FE_AGENT_V16_MODE", "off").strip().lower()
    ablation = AblationPlan.from_env(os.environ, mode=mode)
    pair_flag = os.getenv("FE_AGENT_V16_ARTIFACT_PAIR", "0").strip()
    if pair_flag not in {"0", "1"} or (pair_flag == "1" and mode != "shadow"):
        raise ValueError("FE_AGENT_V16_ARTIFACT_PAIR must be 0 or shadow-only 1")
    if os.getenv("FE_AGENT_V16_FROZEN_DIR", "").strip() and (
        ablation is None or os.getenv("FE_AGENT_V16_ENABLE_SEMANTIC") == "1"
    ):
        raise ValueError("frozen capture requires lexical-only shadow ablation")
    if mode == "off":
        return baseline_builder
    if mode not in {"shadow", "active"}:
        raise ValueError("FE_AGENT_V16_MODE must be off, shadow or active")

    def values(key):
        return tuple(
            x.strip().rstrip("/") for x in os.getenv(key, "").split(";") if x.strip()
        )

    return AgenticInvestigationBuilder(
        baseline_builder=baseline_builder,
        repository_root=repository_root,
        expected_revision=expected_revision,
        read_policy=ReadPolicy(
            allowed_prefixes=values("FE_AGENT_V16_READ_PREFIXES"),
            allowed_paths=values("FE_AGENT_V16_READ_FILES"),
        ),
        mode=mode,
        report_path=report_path,
        ablation=ablation,
        artifact_pair=pair_flag == "1",
        approved_target_candidates=values("FE_AGENT_V16_APPROVED_TARGET_CANDIDATES"),
        embedding_provider=make_embedding_provider(
            os.getenv("FE_AGENT_V16_ENABLE_SEMANTIC") == "1"
        ),
    )
