from __future__ import annotations

from datetime import datetime, timezone
import hashlib
from pathlib import Path
from typing import Any
from uuid import uuid4
import logging
import subprocess

from agent_core.benchmark.full_execution_active_preflight import ActivePreflightDecision
from agent_core.benchmark.full_execution_guarded_preview import (
    run_full_execution_guarded_preview,
)
from agent_core.benchmark.full_execution_guarded_active import (
    run_full_execution_guarded_active,
)
from agent_core.benchmark.selection_evidence_binding import json_digest

from agent_core.benchmark.full_execution_context_shadow import (
    FullExecutionContextShadowObserver,
)
from agent_core.benchmark.shadow_audit import (
    JsonlShadowAuditStore,
)
from agent_core.context.model import TaskContextBundle

logger = logging.getLogger(__name__)
from agent_core.artifacts.store import JsonTaskArtifactStore
from agent_core.benchmark.acceptance import HiddenAcceptanceRunner
from agent_core.benchmark.case_model import BenchmarkCase
from agent_core.benchmark.committed_snapshot import (
    CommittedSnapshotWorktreeManager,
)
from agent_core.benchmark.execution_decision import (
    RuntimeExecutionDecisionPolicy,
)
from agent_core.benchmark.execution_evaluator import (
    FullExecutionEvaluator,
)
from agent_core.benchmark.execution_model import (
    FullExecutionRunRecord,
    FullExecutionTaskRecord,
    VerificationExecutionAttempt,
)
from agent_core.benchmark.execution_store import (
    FullExecutionRunStore,
)
from agent_core.benchmark.execution_surface import (
    ProductionExecutionSurfacePolicy,
    TestExecutionSurfacePolicy,
)
from agent_core.benchmark.final_verification import (
    FinalVerificationPlanner,
)
from agent_core.benchmark.git_diff import GitDiffCollector
from agent_core.benchmark.git_workspace import (
    RunScopedGitWorkspaceManager,
)
from agent_core.benchmark.impact_verification import (
    ImpactAwareVerificationPlanner,
)
from agent_core.benchmark.task_verification import (
    TaskVerificationCommandPolicy,
)
from agent_core.benchmark.text_model import (
    LLMTextModelAdapter,
)
from agent_core.benchmark.verification_policy import (
    build_frontend_verification_policy,
)
from agent_core.benchmark.workspace_dependencies import (
    NodeModulesWorkspaceProvisioner,
)
from agent_core.change_surface.model import (
    ResolvedChangeSurface,
)
from agent_core.codebase.impact import (
    RepositoryChangeImpactAnalyzer,
)
from agent_core.codebase.model import RepositoryProfile
from agent_core.codebase.task_context_selection import (
    TaskContextSelectionResult,
    TaskContextSelectionService,
)
from agent_core.coding.agent import ReadOnlyCodingAgent
from agent_core.coding.approval_store import ApprovalStore
from agent_core.coding.completion_store import (
    TaskCompletionStore,
)
from agent_core.coding.execution_artifact import (
    TaskExecutionArtifactBuilder,
)
from agent_core.coding.execution_journal import (
    ExecutionJournalStore,
)
from agent_core.coding.handoff import (
    AnalysisArtifactStore,
    calculate_messages_hash,
)
from agent_core.coding.orchestration_model import (
    TaskAnalysisRecord,
)
from agent_core.coding.patch_generator import PatchGenerator, PatchGenerationNoop
from agent_core.coding.patch_planner import PatchPlanner
from agent_core.coding.preparation import ExecutionPreparer
from agent_core.coding.reviewer import PatchReviewer
from agent_core.coding.snapshot import FileSnapshotBuilder
from agent_core.coding.verification_executor import (
    VerificationExecutor,
)
from agent_core.coding.verification_plan import (
    VerificationPlan,
)
from agent_core.coding.verification_store import (
    VerificationStore,
)
from agent_core.coding.workspace_execution import (
    WorkspaceExecutionService,
    WorkspaceExecutionError,
)
from agent_core.git.commit_service import (
    AgentGitCommitService,
)
from agent_core.git.workspace_store import GitWorkspaceStore
from agent_core.harness.coordinator import (
    HarnessV1Coordinator,
)
from agent_core.harness.trace import (
    JsonlHarnessTraceStore,
)
from agent_core.llm.base import LLM
from agent_core.sdd.model import (
    RequirementSpec,
    TaskPlan,
    TechnicalSpec,
)
from agent_core.sdd.task_graph import (
    topological_sort_tasks,
)
from agent_core.coding.verification_repair import (
    VerificationRepairService,
    VerificationRepairCorrectionFeedback,
)
from agent_core.coding.verification_repair_integrity import (
    VerificationRepairIntegrityGuard,
)
from agent_core.policies.resolver import (
    EngineeringPolicyResolver,
)
from agent_core.benchmark.execution_plan import (
    ExecutionPlanCompressor,
)
from agent_core.benchmark.execution_obligation import (
    ExecutionObligationGate,
)
from agent_core.benchmark.verification_strategy import (
    VerificationStrategyResolver,
    VerificationStrategyGuard,
    merge_effective_policy,
    VerificationStrategyPlan,
    VerificationStrategyPatchGenerator,
)
from agent_core.benchmark.obligation_evidence import ObligationEvidenceEnricher
import json

from agent_core.benchmark.d5_candidate_evidence import (
    analyze_d5_candidates,
)


class FullExecutionBenchmarkError(RuntimeError):
    pass


def _read_clean_snapshot_revision(repository_root: Path) -> str:
    """Read live HEAD and reject changes anywhere the final builders may read."""

    def git(*args):
        return subprocess.run(
            ["git", "-C", str(repository_root), *args],
            check=True,
            capture_output=True,
            text=True,
            timeout=10,
        ).stdout.strip()

    revision = git("rev-parse", "HEAD")
    if git("status", "--porcelain", "--untracked-files=all"):
        raise FullExecutionBenchmarkError("Guarded Preview snapshot is dirty")
    if git("rev-parse", "HEAD") != revision:
        raise FullExecutionBenchmarkError("Guarded Preview revision changed")
    return revision


def _build_final_execution_context(
    *,
    coordinator,
    repository_root,
    requirement,
    technical_spec,
    repository,
    index,
    base_bundle,
    selection,
    execution_surface,
    engineering_rules,
    task_plan,
    obligation_enricher,
    strategy_resolver,
):
    """The single final build pipeline for the consumed baseline and trial."""
    bundle = coordinator.build_resolved_context(
        repository_root=repository_root,
        requirement=requirement,
        technical_spec=technical_spec,
        repository=repository,
        index=index,
        bundle=base_bundle,
        selection=selection,
        surface=execution_surface,
        engineering_rules=engineering_rules,
        task_plan=task_plan,
    )
    enrichment = obligation_enricher.enrich(
        repository_root=repository_root,
        bundle=bundle,
    )
    bundle = enrichment.bundle
    strategy = None
    if bundle.task.task_type == "test":
        strategy = strategy_resolver.resolve(
            repository_root=repository_root,
            task=bundle.task,
            repository=repository,
            code_context=bundle.code_context,
            execution_surface=execution_surface,
            requirement_acceptance_criteria=requirement.acceptance_criteria,
            technical_testing_strategy=technical_spec.testing_strategy,
        )
        bundle = bundle.model_copy(
            deep=True,
            update={"verification_strategy": strategy.model_dump(mode="json")},
        )
    return bundle, enrichment, strategy


def _context_selection_diagnostics(
    context_selection: TaskContextSelectionResult,
) -> dict[str, Any]:
    """仅记录阅读结果及来源；不生成影响范围或修改权限。"""
    retrieval_paths = [
        item.relative_path
        for item in context_selection.retrieval_selection.selected_files
    ]
    selected_paths = [
        item.relative_path for item in context_selection.selection.selected_files
    ]
    retrieval_path_set = set(retrieval_paths)

    # 兼容旧结果对象与未配置新字段的测试替身。
    symbol_paths = getattr(context_selection, "symbol_added_files", [])
    if not isinstance(symbol_paths, (list, tuple)):
        symbol_paths = []
    symbol_path_set = set(symbol_paths)
    symbol_added_paths = [path for path in selected_paths if path in symbol_path_set]
    graph_added_paths = [
        path
        for path in selected_paths
        if path not in retrieval_path_set and path not in symbol_path_set
    ]
    symbol_issues = getattr(context_selection, "symbol_issues", [])
    if not isinstance(symbol_issues, (list, tuple)):
        symbol_issues = []
    symbol_error = getattr(context_selection, "symbol_error", None)
    if not isinstance(symbol_error, str):
        symbol_error = None

    return {
        "context_retrieval_mode": context_selection.retrieval_mode,
        "semantic_fallback_reason": context_selection.semantic_error,
        "retrieval_files": retrieval_paths,
        "selected_context_files": selected_paths,
        "graph_added_files": graph_added_paths,
        "symbol_added_files": symbol_added_paths,
        "symbol_fallback_reason": symbol_error,
        "symbol_issues": list(symbol_issues),
    }


class FullExecutionBenchmarkService:
    """
    Full Execution Benchmark。

    当前执行模型：

        investigation
            ↓
        skip（历史分析证据已由 Prepared Input 提供）

        code_change
            ↓
        production-only Side Effect
            ↓
        staged structural verification
            ↓
        commit

        test
            ↓
        test-only Side Effect
            ↓
        staged unit verification
            ↓
        commit

        verification
            ↓
        final run-level verification
            ↓
        不修改代码、不产生 commit

        hidden acceptance
            ↓
        final evaluation
    """

    def __init__(
        self,
        *,
        fe_agent_root: str | Path,
        benchmark_repository: str | Path,
        baseline_run_id: str,
        llm: LLM,
        coordinator: HarnessV1Coordinator,
        context_selection_service: TaskContextSelectionService,
        context_shadow_observer: FullExecutionContextShadowObserver | None = None,
        context_guarded_preflight: ActivePreflightDecision | None = None,
        experimental_context_active: bool = False,
        context_experiment_identity: dict[str, Any] | None = None,
        model_usage_meter=None,
    ) -> None:
        if type(experimental_context_active) is not bool:
            raise ValueError("experimental_context_active must be a boolean")
        if experimental_context_active and context_guarded_preflight is None:
            raise ValueError("Experimental Active requires an explicit preflight")
        if context_guarded_preflight is not None and context_shadow_observer is None:
            raise ValueError("Guarded Preview requires a Shadow observer")
        self.fe_agent_root = Path(fe_agent_root).resolve(strict=True)

        self.benchmark_repository = Path(benchmark_repository).resolve(strict=True)

        self.baseline_run_id = baseline_run_id

        self.llm = llm

        self.coordinator = coordinator

        self.run_id = uuid4().hex

        self.run_root = (
            self.fe_agent_root
            / ".fe-agent"
            / "benchmark"
            / "full_execution"
            / self.run_id
        )

        self.run_root.mkdir(
            parents=True,
            exist_ok=True,
        )

        self.workspace_root = self.run_root / "worktrees"

        self.snapshot_root = self.run_root / "committed_snapshots"

        self.runtime_state_root = self.run_root / "state"

        self.runtime_state_root.mkdir(
            parents=True,
            exist_ok=True,
        )

        self.store = FullExecutionRunStore(self.fe_agent_root)

        self.context_selection_service = context_selection_service

        self.context_shadow_observer = context_shadow_observer
        self.context_guarded_preflight = context_guarded_preflight
        self.experimental_context_active = experimental_context_active
        self.context_experiment_identity = dict(context_experiment_identity or {})
        self.model_usage_meter = model_usage_meter
        self.context_policy_mode = (
            "active_experiment"
            if experimental_context_active
            else (
                "preview"
                if context_guarded_preflight is not None
                else "shadow" if context_shadow_observer is not None else "baseline"
            )
        )

    def _with_run_usage(self, record):
        if self.model_usage_meter is None:
            return record
        return record.model_copy(
            deep=True, update={"model_usage": self.model_usage_meter.snapshot()}
        )

    def _with_task_usage(self, record, start_index):
        if self.model_usage_meter is None:
            return record
        return record.model_copy(
            deep=True,
            update={"model_usage": self.model_usage_meter.snapshot(start_index)},
        )

    def _create_run_scoped_coordinator(
        self,
    ) -> HarnessV1Coordinator:
        """
        为当前 Full Execution Run 创建
        独立 Harness Artifact Store。

        baseline coordinator 只作为
        历史证据来源。

        本次执行产生的 execution artifact
        只能写入：

            full_execution/<run_id>/harness

        防止污染 historical baseline。
        """

        harness_root = self.run_root / "harness"

        harness_root.mkdir(
            parents=True,
            exist_ok=True,
        )

        run_store = JsonTaskArtifactStore(root=(harness_root / "artifacts"))

        # 只复制静态 / 历史分析证据。
        #
        # execution 不允许从 baseline
        # 复制，否则会污染本次 Run 的
        # 真实执行事实。
        run_store.seed_from(
            source=self.coordinator.store,
            artifact_types={
                "investigation",
                "change_surface",
                "replan",
            },
        )

        return HarnessV1Coordinator(
            store=run_store,
            investigation_builder=(self.coordinator.investigation_builder),
            surface_resolver=(self.coordinator.surface_resolver),
            context_policy=(self.coordinator.context_policy),
            scope_guard=(self.coordinator.scope_guard),
            policy=(self.coordinator.policy),
            trace_store=(JsonlHarnessTraceStore(path=(harness_root / "trace.jsonl"))),
        )

    async def _observe_context_shadow(
        self,
        *,
        repository_root: Path,
        repository_revision: str,
        raw_requirement: str,
        selection_result: TaskContextSelectionResult,
        bundle: TaskContextBundle,
    ) -> dict:
        """
        Best-effort Shadow Observation。

        即使 Shadow 本身或 Audit 写入失败，
        也不能改变正式 Coding Workflow。
        """
        if self.context_shadow_observer is None:
            return {
                "status": "off",
                "applied": False,
            }

        try:
            report = await self.context_shadow_observer.observe(
                repository_root=repository_root,
                repository_revision=repository_revision,
                raw_requirement=raw_requirement,
                selection_result=selection_result,
                bundle=bundle,
            )

        except Exception as exc:
            logger.exception("Full Execution Shadow Hook Failed")

            report = {
                "policy_version": "v1.4.9-P4-B-D1",
                "event_type": "full_execution_context_shadow",
                "mode": "shadow",
                "task_id": bundle.task.task_id,
                "repository_revision": repository_revision,
                "status": "error",
                "reason": ("shadow_hook_exception:" + type(exc).__name__),
                "applied": False,
            }

        # 审计文件属于当前 Run，
        # 不写入历史 Baseline Artifact Store。
        try:
            JsonlShadowAuditStore(path=(self.run_root / "context_shadow.jsonl")).append(
                report
            )

        except Exception:
            logger.exception("Full Execution Shadow Audit Failed")

        return report

    async def run(
        self,
        *,
        case: BenchmarkCase,
        task_plan: TaskPlan,
        requirement: RequirementSpec,
        technical_spec: TechnicalSpec,
        repository: RepositoryProfile,
        engineering_rules: list[str],
        task_surfaces: dict[
            str,
            ResolvedChangeSurface,
        ],
    ) -> FullExecutionRunRecord:

        # v1.7: explicit opt-in run supervisor
        from agent_core.harness.run_control import current_control
        run_control = current_control()
        if run_control is not None:
            run_control.bind(self, case)

        preflight = self.context_guarded_preflight
        if preflight is not None and not (
            preflight.status == "passed"
            and case.case_id == preflight.case_id == "CASE-006"
            and preflight.task_id == "TASK-002"
            and preflight.approved_revision
            == preflight.current_revision
            == case.base_commit_sha
            and preflight.canary_sha256
            and preflight.applied is False
            and preflight.production_ready is False
            and preflight.active_execution_enabled is False
        ):
            raise FullExecutionBenchmarkError(
                "Guarded Preview preflight does not match this run"
            )

        if self.experimental_context_active:
            identity = self.context_experiment_identity
            required = (
                "case_sha256",
                "prepared_input_sha256",
                "upstream_artifacts_sha256",
                "model_config_sha256",
                "canary_sha256",
                "approved_revision",
            )
            if (
                any(not identity.get(key) for key in required)
                or identity["case_sha256"] != json_digest(case.model_dump(mode="json"))
                or identity["approved_revision"] != case.base_commit_sha
                or identity["canary_sha256"] != preflight.canary_sha256
            ):
                raise FullExecutionBenchmarkError(
                    "Experimental Active identity does not match this run"
                )

        # ==================================
        # v1.3C
        #
        # Execution Plan Compression
        #
        # Logical Plan 继续作为：
        #
        #     reasoning / provenance truth
        #
        # Execution Plan 只决定：
        #
        #     Runtime granularity
        #
        # Baseline Surface 只允许用于：
        #
        #     compression decision
        #
        # 绝不允许直接成为当前 Revision
        # 的 Write Permission。
        # ==================================

        compression = ExecutionPlanCompressor().compress(
            task_plan=task_plan,
            task_surfaces=(task_surfaces),
        )

        execution_task_plan = compression.execution_task_plan

        # v1.9.6: an opt-in, validated task-boundary continuation. Legacy
        # execution remains unchanged when the supervisor has no such hook.
        workflow_start = None
        prepare_workflow = getattr(run_control, "prepare_workflow", None)
        if prepare_workflow is not None:
            workflow_start = prepare_workflow(
                service=self, case=case, task_plan=task_plan, compression=compression,
                requirement=requirement, technical_spec=technical_spec,
                engineering_rules=engineering_rules, task_surfaces=task_surfaces,
            )

        record = FullExecutionRunRecord(
            run_id=self.run_id,
            baseline_run_id=(self.baseline_run_id),
            case_id=case.case_id,
            base_commit_sha=(case.base_commit_sha),
            context_policy_mode=self.context_policy_mode,
            context_experiment_identity=self.context_experiment_identity,
            execution_plan_compression=(compression.summary),
        )

        if workflow_start is not None and workflow_start.task_records:
            record = record.model_copy(deep=True, update={
                "tasks": [FullExecutionTaskRecord.model_validate(t) for t in workflow_start.task_records],
                "final_commit_sha": workflow_start.revision,
                "final_workspace_root": str(workflow_start.current_root),
            })

        self.store.save(self._with_run_usage(record))

        run_coordinator = self._create_run_scoped_coordinator()
        if workflow_start is not None:
            workflow_start.seed_execution_artifacts(run_coordinator.store)

        text_model = LLMTextModelAdapter(llm=self.llm)

        policy_resolver = EngineeringPolicyResolver()

        verification_strategy_resolver = VerificationStrategyResolver()

        verification_strategy_guard = VerificationStrategyGuard()

        coding_agent = ReadOnlyCodingAgent(model=text_model)

        execution_obligation_gate = ExecutionObligationGate()

        obligation_evidence_enricher = ObligationEvidenceEnricher(max_added_files=2)

        verification_repair_service = VerificationRepairService(model=text_model)

        verification_repair_integrity_guard = VerificationRepairIntegrityGuard()

        analysis_store = AnalysisArtifactStore(self.runtime_state_root)

        approval_store = ApprovalStore(self.runtime_state_root)

        journal_store = ExecutionJournalStore(self.runtime_state_root)

        verification_store = VerificationStore(self.runtime_state_root)

        completion_store = TaskCompletionStore(self.runtime_state_root)

        verification_policy = build_frontend_verification_policy()

        impact_verification_planner = ImpactAwareVerificationPlanner()

        final_verification_planner = FinalVerificationPlanner()

        task_verification_policy = TaskVerificationCommandPolicy()

        production_surface_policy = ProductionExecutionSurfacePolicy()

        test_surface_policy = TestExecutionSurfacePolicy()

        runtime_execution_policy = RuntimeExecutionDecisionPolicy()

        impact_analyzer = RepositoryChangeImpactAnalyzer(max_depth=2)

        reviewer = PatchReviewer()

        workspace_manager = RunScopedGitWorkspaceManager(
            run_id=self.run_id,
            repository_root=(self.benchmark_repository),
            workspace_root=(self.workspace_root),
            store=GitWorkspaceStore(self.runtime_state_root),
        )

        dependency_provisioner = NodeModulesWorkspaceProvisioner(
            dependency_source_root=(self.benchmark_repository)
        )

        commit_service = AgentGitCommitService()

        snapshot_manager = CommittedSnapshotWorktreeManager(
            repository_root=(self.benchmark_repository),
            snapshot_root=(self.snapshot_root),
        )

        current_root = workflow_start.current_root if workflow_start is not None else self.benchmark_repository

        current_sha = workflow_start.revision if workflow_start is not None else case.base_commit_sha

        task_records: list[FullExecutionTaskRecord] = list(record.tasks)

        completed_final_verification_keys: set[
            tuple[
                str,
                tuple[str, ...],
            ]
        ] = set()

        try:
            for task in topological_sort_tasks(execution_task_plan):
                if workflow_start is not None and task.task_id in workflow_start.reused_task_ids:
                    continue  # Prior completion is independently verified, not replayed.
                if run_control is not None:
                    run_control.task_start(task, current_sha)
                task_usage_start = (
                    self.model_usage_meter.mark()
                    if self.model_usage_meter is not None
                    else 0
                )
                # ==================================
                # Investigation
                # ==================================

                if task.task_type == "investigation":
                    task_records.append(
                        FullExecutionTaskRecord(
                            task_id=(task.task_id),
                            task_type=(task.task_type),
                            status=("skipped_non_code_task"),
                        )
                    )

                    record = record.model_copy(
                        deep=True,
                        update={"tasks": (task_records)},
                    )

                    self.store.save(self._with_run_usage(record))

                    continue

                # ==================================
                # Final Verification
                #
                # 不经过 Coding Agent。
                # 不产生 Patch。
                # 不产生 Commit。
                #
                # 验证当前最新 Revision。
                # ==================================

                if task.task_type == "verification":
                    final_plan = final_verification_planner.build(
                        base_command_ids=list(
                            case.expectation.verification_command_ids
                        ),
                        task_records=(task_records),
                    )

                    verification_key = (
                        current_sha,
                        tuple(final_plan.final_command_ids),
                    )

                    if verification_key in completed_final_verification_keys:
                        task_record = FullExecutionTaskRecord(
                            task_id=(task.task_id),
                            task_type=(task.task_type),
                            coalesced_task_ids=(
                                compression.coalesced_task_ids_for_leader(task.task_id)
                            ),
                            status="skipped_redundant_verification",
                            base_commit_sha=(current_sha),
                            context_revision=current_sha,
                            planned_verification=final_plan,
                        )

                        task_records.append(
                            self._with_task_usage(task_record, task_usage_start)
                        )

                        record = record.model_copy(
                            deep=True,
                            update={"tasks": task_records},
                        )

                        self.store.save(self._with_run_usage(record))

                        continue

                    verification_run_id = hashlib.sha256(
                        (
                            f"{case.case_id}:"
                            f"{task.task_id}:"
                            f"{current_sha}:"
                            "final-verification-v1"
                        ).encode("utf-8")
                    ).hexdigest()

                    # current_root 是最后一个成功
                    # Side Effect Task 对应的
                    # 最新 Worktree。
                    #
                    # node_modules 已存在时这里只做
                    # readiness validation。
                    dependency_provisioner.provision(current_root)

                    verification_plan = VerificationPlan(
                        proposal_id=(verification_run_id),
                        task_id=(task.task_id),
                        command_ids=list(final_plan.final_command_ids),
                    )

                    executor = VerificationExecutor(
                        repository_root=(current_root),
                        policy=(verification_policy),
                    )

                    if run_control is not None:
                        run_control.check("before_final_verification")
                    result = await executor.run(plan=(verification_plan))

                    executed_command_ids = [
                        check.command_id
                        for check in result.checks
                        if (check.command_id is not None)
                    ]

                    task_record = FullExecutionTaskRecord(
                        task_id=(task.task_id),
                        task_type=(task.task_type),
                        status=(
                            "completed" if (result.status == "passed") else "failed"
                        ),
                        base_commit_sha=(current_sha),
                        context_revision=(current_sha),
                        planned_verification=(final_plan),
                        scheduled_verification_command_ids=list(
                            final_plan.final_command_ids
                        ),
                        executed_verification_command_ids=(executed_command_ids),
                        verification_status=(
                            "succeeded" if (result.status == "passed") else "failed"
                        ),
                        verification_checks=list(result.checks),
                        error=(
                            None
                            if (result.status == "passed")
                            else ("Final Verification " "failed")
                        ),
                    )

                    task_records.append(
                        self._with_task_usage(task_record, task_usage_start)
                    )

                    record = record.model_copy(
                        deep=True,
                        update={"tasks": (task_records)},
                    )

                    self.store.save(self._with_run_usage(record))

                    if result.status != "passed":
                        raise (
                            FullExecutionBenchmarkError("Final Verification " "failed")
                        )

                    self.store.save(self._with_run_usage(record))

                    if result.status != "passed":
                        raise (
                            FullExecutionBenchmarkError("Final Verification " "failed")
                        )

                    # Final Verification 已成功。
                    #
                    # 记录：
                    # 当前 Revision + 当前 Verification Commands
                    # 已经完成过最终验证。
                    completed_final_verification_keys.add(verification_key)

                    continue

                # ==================================
                # Side Effect Task
                #
                # 当前支持：
                #
                # code_change
                # test
                #
                # 重要：
                #
                # task_surfaces 是 Full Execution
                # 开始前生成的 Prepared / Baseline
                # 分析结果。
                #
                # Repository 在多 Task 执行过程中
                # 会不断产生新的 Commit，
                # 因此不能直接使用旧 Surface
                # 作为当前 Task 的最终执行判断。
                #
                # 当前 Task 必须：
                #
                # latest commit
                #     ↓
                # fresh context
                #     ↓
                # fresh change surface
                #     ↓
                # side effect decision
                # ==================================

                # 目前仍保留 task_surfaces 参数，
                # 用来验证 Prepared Input 完整性。
                #
                # 但它不再决定：
                #
                # - 当前是否需要修改
                # - 当前修改哪些文件
                # - 当前是否 evidence insufficient
                #
                # 后续可以单独清理这个历史参数。
                if task.task_id not in task_surfaces:
                    raise FullExecutionBenchmarkError(
                        f"{task.task_id} " "缺少 Prepared " "ResolvedChangeSurface"
                    )

                task_record = FullExecutionTaskRecord(
                    task_id=task.task_id,
                    task_type=task.task_type,
                    coalesced_task_ids=(
                        compression.coalesced_task_ids_for_leader(task.task_id)
                    ),
                    status="failed",
                    base_commit_sha=(current_sha),
                )

                analysis_root: Path | None = None

                try:
                    # ==================================
                    # Snapshot
                    #
                    # 当前 Task 必须基于最新成功
                    # Commit 创建只读分析快照。
                    # ==================================

                    analysis_root = await snapshot_manager.create(
                        task_id=(task.task_id),
                        commit_sha=(current_sha),
                    )

                    if self.context_guarded_preflight is not None:
                        if _read_clean_snapshot_revision(analysis_root) != current_sha:
                            raise FullExecutionBenchmarkError(
                                "Guarded Preview snapshot revision mismatch"
                            )

                    # ==================================
                    # Current Revision Context
                    #
                    # 每个 Task 都基于当前最新 Commit
                    # 重新计算：
                    #
                    # 1. File Index
                    # 2. Retrieval
                    # 3. Semantic Index
                    # 4. Dependency Graph
                    # 5. Final Selection
                    #
                    # 不能复用上一个 Repository
                    # Revision 的 Context。
                    # ==================================

                    context_selection = await self.context_selection_service.select(
                        repository_root=(analysis_root),
                        repository_revision=(current_sha),
                        task=task,
                        raw_requirement=(case.requirement),
                        requirement_spec=(requirement),
                    )

                    task_record = task_record.model_copy(
                        deep=True,
                        update={
                            "context_revision": (current_sha),
                            **_context_selection_diagnostics(context_selection),
                        },
                    )

                    current_index = context_selection.index

                    selection = context_selection.selection

                    current_repository = repository.model_copy(
                        deep=True,
                        update={"root_path": (str(analysis_root))},
                    )

                    # ==================================
                    # Base Current Context
                    #
                    # 这里先建立一份完全基于
                    # current_sha 的 Context。
                    #
                    # 注意：
                    #
                    # 此时还没有决定当前 Task
                    # 最终允许修改哪些文件。
                    # ==================================

                    base_bundle = self._base_bundle_for_task(
                        task=task,
                        requirement=(requirement),
                        technical_spec=(technical_spec),
                        repository=(current_repository),
                        current_root=(analysis_root),
                        selection=(selection),
                        engineering_rules=(engineering_rules),
                    )

                    # ==================================
                    # Fresh Change Surface
                    #
                    # 关键修复：
                    #
                    # 不再使用 Full Execution
                    # 开始前计算的旧 Surface。
                    #
                    # 当前 Task 必须结合：
                    #
                    # - 当前 Repository Revision
                    # - 当前 Retrieval
                    # - 当前代码 Context
                    # - 上游 Investigation
                    # - 本次 Run 已完成的
                    #   Execution Artifacts
                    #
                    # 重新判断：
                    #
                    # 当前还需要修改什么？
                    # ==================================

                    surface = await run_coordinator.resolve_change_surface(
                        bundle=base_bundle,
                        selection=selection,
                        task_plan=(execution_task_plan),
                    )

                    task_record = task_record.model_copy(
                        deep=True,
                        update={
                            "execution_disposition": (surface.execution_disposition),
                        },
                    )

                    # ==================================
                    # Fresh No-op
                    #
                    # 原计划可能要求修改，
                    # 但前序 Task 已经完成了工作。
                    #
                    # 当前最新代码确认无需继续修改，
                    # 当前 Task 动态变成 no-op。
                    # ==================================

                    if surface.execution_disposition == "no_change_required":
                        task_record = task_record.model_copy(
                            deep=True,
                            update={
                                "status": ("skipped_no_change"),
                                "error": None,
                            },
                        )

                        task_records.append(
                            self._with_task_usage(task_record, task_usage_start)
                        )

                        record = record.model_copy(
                            deep=True,
                            update={"tasks": (task_records)},
                        )

                        self.store.save(self._with_run_usage(record))

                        continue

                    # ==================================
                    # Fresh Insufficient Evidence
                    #
                    # 只有真正查看过当前最新
                    # Repository State 后，
                    # 仍然无法确定安全修改范围，
                    # 才允许阻断。
                    # ==================================

                    if surface.execution_disposition == "insufficient_evidence":
                        unresolved_detail = (
                            " | ".join(surface.unresolved)
                            if surface.unresolved
                            else ("未提供具体 " "unresolved detail")
                        )

                        raise (
                            FullExecutionBenchmarkError(
                                "InsufficientEvidence: "
                                "基于当前最新 "
                                "Repository State "
                                "仍无法确定安全修改范围: " + unresolved_detail
                            )
                        )

                    # ==================================
                    # Task-type Write Boundary
                    #
                    # Change Surface：
                    #     当前哪些文件相关 /
                    #     哪些文件可能需要修改
                    #
                    # Execution Surface：
                    #     当前生命周期阶段
                    #     真正允许写哪些文件
                    #
                    # code_change:
                    #     production writable
                    #
                    # test:
                    #     tests writable
                    # ==================================

                    if task.task_type == "code_change":
                        execution_surface = production_surface_policy.apply(surface)

                    elif task.task_type == "test":
                        execution_surface = test_surface_policy.apply(surface)

                    else:
                        raise (
                            FullExecutionBenchmarkError(
                                "不支持的 " "Side Effect Task: " f"{task.task_type}"
                            )
                        )

                    # ==================================
                    # Current Surface 无可写目标
                    #
                    # 例如：
                    #
                    # Impact / Dependency 很多，
                    # 但当前生命周期阶段
                    # 没有真正允许修改的文件。
                    # ==================================

                    if not (execution_surface.requires_patch()):
                        task_record = task_record.model_copy(
                            deep=True,
                            update={
                                "status": ("skipped_no_production_change"),
                                "error": None,
                            },
                        )

                        task_records.append(
                            self._with_task_usage(task_record, task_usage_start)
                        )

                        record = record.model_copy(
                            deep=True,
                            update={"tasks": (task_records)},
                        )

                        self.store.save(self._with_run_usage(record))

                        continue

                    # ==================================
                    # Final Resolved Context
                    #
                    # 使用刚刚重新计算出来的
                    # Fresh Surface，
                    # 构造真正交给 Coding Agent
                    # 的代码上下文。
                    # ==================================

                    def build_final_context(current_selection):
                        return _build_final_execution_context(
                            coordinator=run_coordinator,
                            repository_root=analysis_root,
                            requirement=requirement,
                            technical_spec=technical_spec,
                            repository=current_repository,
                            index=current_index,
                            base_bundle=base_bundle,
                            selection=current_selection,
                            execution_surface=execution_surface,
                            engineering_rules=engineering_rules,
                            task_plan=execution_task_plan,
                            obligation_enricher=obligation_evidence_enricher,
                            strategy_resolver=verification_strategy_resolver,
                        )

                    bundle, obligation_enrichment, verification_strategy = (
                        build_final_context(selection)
                    )
                    task_record = task_record.model_copy(
                        deep=True,
                        update={
                            "selected_context_files": [
                                item.relative_path for item in bundle.code_context
                            ],
                            "obligation_evidence_files": obligation_enrichment.added_files,
                            "obligation_evidence_evicted_files": obligation_enrichment.evicted_files,
                            "verification_strategy": (
                                verification_strategy.model_dump(mode="json")
                                if verification_strategy is not None
                                else None
                            ),
                        },
                    )

                    # D5-A: diagnostic-only evidence.
                    # Do not mutate Selection or final Context.
                    if (
                        self.context_shadow_observer is not None
                        or self.context_guarded_preflight is not None
                    ):
                        try:
                            d5_report = analyze_d5_candidates(
                                selection_result=context_selection,
                                final_bundle=bundle,
                                surface=execution_surface,
                                obligation_evidence_files=(
                                    obligation_enrichment.added_files
                                ),
                            )

                            d5_report["case_id"] = case.case_id

                            # Store outside the execution Worktree.
                            # No source or prompt content is persisted.
                            report_path = (
                                self.run_root
                                / f"d5_candidate_evidence_{task.task_id}.json"
                            )
                            temporary = report_path.with_suffix(".tmp")

                            temporary.write_text(
                                json.dumps(
                                    d5_report,
                                    ensure_ascii=False,
                                    indent=2,
                                ),
                                encoding="utf-8",
                            )
                            temporary.replace(report_path)

                        except Exception:
                            # Diagnostic must not grant or block
                            # the original execution.
                            logger.exception("D5 candidate diagnostic unavailable")

                    effective_policy = policy_resolver.resolve(
                        task=task,
                        project_rules=list(bundle.engineering_rules),
                    )

                    # ==================================
                    # Runtime-derived Policy
                    #
                    # Project Policy：
                    #   长期工程规范
                    #
                    # Verification Strategy Policy：
                    #   当前 Revision / 当前 Runtime
                    #   推导出的动态 Proof Constraint
                    # ==================================

                    if verification_strategy is not None:
                        effective_policy = merge_effective_policy(
                            effective_policy,
                            (verification_strategy.to_policy_rules()),
                        )

                    task_record = task_record.model_copy(
                        deep=True,
                        update={
                            "applied_policy_rule_ids": (effective_policy.rule_ids())
                        },
                    )

                    # ======================================
                    # v1.4.9-P4-B-D1
                    # Full Execution Context Shadow
                    #
                    # 观察已经完成以下处理的最终 Bundle：
                    # - Fresh Change Surface
                    # - Role-aware Context
                    # - Obligation Evidence Enrichment
                    # - Verification Strategy（如存在）
                    #
                    # 不调用第二次 Retrieval。
                    # Preview 保留 Baseline；显式实验 Active 仅释放已校验候选。
                    # 不扩大 Write Permission。
                    # ======================================

                    guarded_report = None
                    guarded_result = None
                    guarded_field = (
                        "context_guarded_active"
                        if self.experimental_context_active
                        else "context_guarded_preview"
                    )
                    if self.context_guarded_preflight is not None:

                        def audit_preview(report):
                            JsonlShadowAuditStore(
                                path=self.run_root / (guarded_field + ".jsonl")
                            ).append(report)

                        guarded_args = dict(
                            repository_root=analysis_root,
                            raw_requirement=case.requirement,
                            selection_result=context_selection,
                            final_baseline_bundle=bundle,
                            execution_surface=execution_surface,
                            obligation_evidence_files=obligation_enrichment.added_files,
                            preflight=self.context_guarded_preflight,
                            get_current_revision=lambda: _read_clean_snapshot_revision(
                                analysis_root
                            ),
                            build_final_context=lambda current: build_final_context(
                                current
                            )[0],
                            observer=self.context_shadow_observer,
                            audit_sink=audit_preview,
                        )
                        if self.experimental_context_active:
                            guarded_result = await run_full_execution_guarded_active(
                                **guarded_args,
                                experimental_active_enabled=True,
                            )
                            guarded_report = guarded_result.report
                        else:
                            guarded_report = await run_full_execution_guarded_preview(
                                **guarded_args
                            )
                        task_record = task_record.model_copy(
                            deep=True,
                            update={guarded_field: guarded_report.to_dict()},
                        )
                        if guarded_report.status == "blocked":
                            raise FullExecutionBenchmarkError(
                                "Guarded Preview blocked: " + guarded_report.reason
                            )
                        if guarded_result is not None:
                            if guarded_result.bundle is None:
                                raise FullExecutionBenchmarkError(
                                    "Guarded Active did not release a safe context"
                                )
                            bundle = guarded_result.bundle
                            task_record = task_record.model_copy(
                                deep=True,
                                update={
                                    "selected_context_files": [
                                        item.relative_path
                                        for item in bundle.code_context
                                    ]
                                },
                            )
                    elif self.context_shadow_observer is not None:
                        shadow_report = await self._observe_context_shadow(
                            repository_root=analysis_root,
                            repository_revision=current_sha,
                            raw_requirement=case.requirement,
                            selection_result=context_selection,
                            bundle=bundle,
                        )

                        task_record = task_record.model_copy(
                            deep=True,
                            update={
                                "context_shadow_status": (shadow_report.get("status")),
                                "context_shadow_reason": (shadow_report.get("reason")),
                                "context_shadow_bundle_sha256": (
                                    shadow_report.get("bundle_sha256_before")
                                ),
                            },
                        )

                    # ==================================
                    # Coding Analysis
                    # ==================================

                    messages = coding_agent.prepare_messages(bundle)

                    if self.context_shadow_observer is not None:
                        # 仅保存最终模型消息的摘要，
                        # 不将源码、Prompt 写入审计日志。
                        task_record = task_record.model_copy(
                            deep=True,
                            update={
                                "context_shadow_message_sha256": json_digest(
                                    {
                                        "system_message": messages.system_message,
                                        "user_message": messages.user_message,
                                    }
                                ),
                            },
                        )

                    def assert_context_consumable():
                        nonlocal task_record
                        if guarded_report is None:
                            return
                        try:
                            if guarded_result is not None:
                                guarded_result.assert_fresh()
                            expected_digest = (
                                getattr(guarded_report, "consumed_bundle_sha256", "")
                                or guarded_report.baseline_bundle_sha256
                            )
                            consumption_matches = (
                                _read_clean_snapshot_revision(analysis_root)
                                == current_sha
                                and json_digest(bundle.model_dump(mode="json"))
                                == expected_digest
                            )
                        except Exception:
                            consumption_matches = False
                        if not consumption_matches:
                            blocked_report = {
                                **guarded_report.to_dict(),
                                "status": "blocked",
                                "reason": "changed_before_model_consumption",
                                "snapshot_matched": False,
                                "audit_recorded": False,
                                "applied": False,
                                "active_execution_enabled": False,
                            }
                            try:
                                audit_preview(
                                    {**blocked_report, "audit_recorded": True}
                                )
                                blocked_report["audit_recorded"] = True
                            except Exception:
                                logger.exception("Guarded context blocked audit failed")
                            task_record = task_record.model_copy(
                                deep=True,
                                update={guarded_field: blocked_report},
                            )
                            raise FullExecutionBenchmarkError(
                                "Guarded context changed before model consumption"
                            )

                    assert_context_consumable()

                    analysis_messages = messages

                    analysis_attempts = 1

                    analysis = await coding_agent.analyze_prepared(
                        bundle=bundle,
                        messages=analysis_messages,
                    )

                    # ==================================
                    # Runtime Reconciliation
                    # ==================================

                    runtime_decision = runtime_execution_policy.decide(
                        analysis,
                        surface=execution_surface,
                    )

                    # ==================================
                    # Bounded Reconciliation Review
                    #
                    # 第一次分析：
                    #
                    #   no proposed changes
                    #       +
                    #   blocking evidence gap
                    #
                    # 不立刻降低 Safety Gate，
                    # 而是基于同一份最新 Revision Context
                    # 给 Agent 一次重新判断机会。
                    #
                    # 第二次仍 blocking：
                    #     Harness 正常阻断。
                    #
                    # 第二次确认无需修改：
                    #     skip_runtime_noop。
                    # ==================================

                    if (
                        runtime_decision.action == "block_insufficient_evidence"
                        and not analysis.proposed_changes
                    ):
                        analysis_messages = (
                            coding_agent.prepare_runtime_reconciliation_messages(
                                messages
                            )
                        )

                        assert_context_consumable()
                        analysis = await coding_agent.analyze_prepared(
                            bundle=bundle,
                            messages=(analysis_messages),
                        )

                        analysis_attempts += 1

                        runtime_decision = runtime_execution_policy.decide(
                            analysis,
                            surface=(execution_surface),
                        )

                    # ==================================
                    # v1.3C
                    # Execution Obligation Gate
                    # ==================================

                    obligation_decision = execution_obligation_gate.evaluate(
                        task=task,
                        analysis=analysis,
                    )

                    # ==================================
                    # Bounded Execution Obligation Review
                    #
                    # 第一次 Analysis 已经完成。
                    #
                    # 如果 Compression Obligation
                    # 唯一问题是 unresolved，
                    # 在任何 Side Effect 前允许：
                    #
                    #     Review × 1
                    #
                    # 注意：
                    #
                    # Review 不能修改 Coding Proposal，
                    # 只能重新判断 obligation_coverage。
                    # ==================================

                    if not obligation_decision.allowed and (
                        obligation_decision.unresolved_obligation_ids
                    ):
                        obligation_review_messages = (
                            coding_agent.prepare_execution_obligation_review_messages(
                                messages=(analysis_messages),
                                previous_result=analysis,
                                unresolved_ids=(
                                    obligation_decision.unresolved_obligation_ids
                                ),
                            )
                        )

                        assert_context_consumable()
                        analysis = await coding_agent.review_execution_obligations(
                            bundle=bundle,
                            messages=(obligation_review_messages),
                            previous_result=analysis,
                            unresolved_ids=(
                                obligation_decision.unresolved_obligation_ids
                            ),
                        )

                        # 最终 Analysis 确实经过了
                        # 这一份 Review Message，
                        # 因此 Artifact Identity
                        # 也应该绑定最终消息。
                        analysis_messages = obligation_review_messages

                        analysis_attempts += 1

                        obligation_decision = execution_obligation_gate.evaluate(
                            task=task,
                            analysis=analysis,
                        )

                    # ==================================
                    # Observability First
                    # ==================================

                    task_record = task_record.model_copy(
                        deep=True,
                        update={
                            ("expected_execution_" "obligation_ids"): (
                                obligation_decision.expected_obligation_ids
                            ),
                            ("satisfied_execution_" "obligation_ids"): (
                                obligation_decision.satisfied_obligation_ids
                            ),
                            ("unresolved_execution_" "obligation_ids"): (
                                obligation_decision.unresolved_obligation_ids
                            ),
                        },
                    )

                    if not (obligation_decision.allowed):
                        raise (
                            FullExecutionBenchmarkError(
                                "ExecutionObligation"
                                "Incomplete: " + " | ".join(obligation_decision.reasons)
                            )
                        )
                    # ==================================
                    # Publish Final Analysis
                    #
                    # 注意：
                    # 发布的是最终真正被 Harness
                    # 用于 Runtime Decision 的分析结果。
                    # ==================================

                    context_hash = calculate_messages_hash(analysis_messages)

                    analysis_record = TaskAnalysisRecord(
                        task_id=(task.task_id),
                        status="succeeded",
                        attempts=(analysis_attempts),
                        result=analysis,
                        context_hash=(context_hash),
                    )

                    artifact, _ = analysis_store.publish(
                        bundle=bundle,
                        record=(analysis_record),
                        context_hash=(context_hash),
                    )

                    if runtime_decision.action == "skip_runtime_noop":
                        task_record = task_record.model_copy(
                            deep=True,
                            update={
                                "status": ("skipped_runtime_noop"),
                                "error": None,
                            },
                        )

                        task_records.append(
                            self._with_task_usage(task_record, task_usage_start)
                        )

                        record = record.model_copy(
                            deep=True,
                            update={"tasks": (task_records)},
                        )

                        self.store.save(self._with_run_usage(record))

                        continue

                    if runtime_decision.action == ("block_insufficient_evidence"):
                        raise (
                            FullExecutionBenchmarkError(
                                "RuntimeInsufficientEvidence: "
                                + (runtime_decision.reason)
                            )
                        )

                    # ==================================
                    # Patch Plan
                    # ==================================

                    snapshot = FileSnapshotBuilder(analysis_root).build(bundle)

                    patch_plan = PatchPlanner().plan(
                        artifact=(artifact),
                        snapshot=(snapshot),
                    )

                    if not patch_plan.targets:
                        raise (
                            FullExecutionBenchmarkError(
                                "Runtime invariant "
                                "violated: continue "
                                "decision produced an "
                                "empty PatchPlan"
                            )
                        )

                    plan_decision = run_coordinator.guard_patch_plan(
                        plan=(patch_plan),
                        surface=(execution_surface),
                    )

                    if not (plan_decision.allowed):
                        raise (
                            FullExecutionBenchmarkError(
                                "; ".join(plan_decision.reasons)
                            )
                        )

                    # ==================================
                    # Patch Proposal
                    # ==================================
                    assert_context_consumable()
                    preparation = ExecutionPreparer(
                        repository_root=(analysis_root),
                        artifact_store=(analysis_store),
                        message_provider=(coding_agent),
                    ).prepare(
                        task_id=(task.task_id),
                        artifact_id=(artifact.artifact_id),
                        bundle=bundle,
                        # 必须使用产生最终 Analysis
                        # 的实际消息。
                        messages=(analysis_messages),
                    )

                    try:
                        assert_context_consumable()
                        strategy_generation = await VerificationStrategyPatchGenerator(
                            repository_root=(analysis_root),
                            model=text_model,
                            guard=(verification_strategy_guard),
                            max_corrections=1,
                        ).generate(
                            artifact=artifact,
                            plan=patch_plan,
                            preparation=preparation,
                            effective_policy=(effective_policy),
                            strategy=(verification_strategy),
                        )

                        proposal = strategy_generation.proposal

                        task_record = task_record.model_copy(
                            deep=True,
                            update={
                                ("test_strategy_" "proposal_correction_count"): (
                                    strategy_generation.correction_count
                                ),
                            },
                        )

                    except PatchGenerationNoop as noop:
                        # ==================================
                        # Late No-op Reconciliation
                        #
                        # Coding Analysis / PatchPlan
                        # 认为可能需要修改，
                        #
                        # 但 Patch Generation 在读取
                        # 当前真实文件后确认：
                        #
                        # 所有 Target 的最终内容
                        # 与当前内容完全一致。
                        #
                        # 此时：
                        #
                        # - 没有产生 Side Effect
                        # - 不创建 Workspace
                        # - 不产生 Commit
                        # - 不把它当成系统失败
                        #
                        # 对 test Task：
                        # 仍然保留对应测试类型，
                        # 让 Final Verification 执行。
                        # ==================================

                        noop_verification = None

                        if task.task_type == "test":
                            noop_verification = (
                                impact_verification_planner.build_for_test_files(
                                    base_command_ids=list(
                                        case.expectation.verification_command_ids
                                    ),
                                    test_files=list(noop.paths),
                                )
                            )

                        task_record = task_record.model_copy(
                            deep=True,
                            update={
                                "status": ("skipped_runtime_noop"),
                                "planned_verification": (noop_verification),
                                "error": None,
                            },
                        )

                        task_records.append(
                            self._with_task_usage(task_record, task_usage_start)
                        )

                        record = record.model_copy(
                            deep=True,
                            update={"tasks": (task_records)},
                        )

                        self.store.save(self._with_run_usage(record))

                        continue

                    proposal_decision = run_coordinator.guard_patch_proposal(
                        proposal=(proposal),
                        surface=(execution_surface),
                    )

                    if not (proposal_decision.allowed):
                        raise (
                            FullExecutionBenchmarkError(
                                "; ".join(proposal_decision.reasons)
                            )
                        )

                    planned_changed_files = sorted(
                        patch.relative_path for patch in proposal.patches
                    )

                    # ==================================
                    # Impact Analysis
                    # ==================================

                    planned_impact = impact_analyzer.analyze(
                        changed_files=(planned_changed_files),
                        graph=(context_selection.graph),
                        index=(current_index),
                        repository_revision=(current_sha),
                        # 使用原始 surface。
                        #
                        # Production Policy
                        # 会把 tests 转为只读；
                        # Test Policy 会改变
                        # production/test write
                        # boundary。
                        #
                        # Impact Analysis 需要
                        # 原始 Change Surface 中的
                        # 测试证据。
                        known_test_files=list(surface.tests),
                    )

                    # ==================================
                    # Impact-aware Verification Plan
                    # ==================================

                    planned_verification = impact_verification_planner.build(
                        base_command_ids=list(
                            case.expectation.verification_command_ids
                        ),
                        impact=(planned_impact),
                    )

                    task_record = task_record.model_copy(
                        deep=True,
                        update={
                            "planned_impact": (planned_impact),
                            "planned_verification": (planned_verification),
                        },
                    )

                    # ==================================
                    # Review / Approval
                    # ==================================

                    review = reviewer.prepare(proposal)

                    task_record = task_record.model_copy(
                        deep=True,
                        update={
                            "proposal_id": (review.proposal_id),
                            "proposed_files": (
                                sorted(
                                    patch.relative_path for patch in (proposal.patches)
                                )
                            ),
                        },
                    )

                    if run_control is not None:
                        run_control.authorize(proposal, review, current_sha)

                    approval_store.record_decision(
                        review=review,
                        decision="approved",
                        reason=(
                            "benchmark "
                            "auto-approval: "
                            "schema + evidence + "
                            "change-surface "
                            "scope guard passed"
                        ),
                    )

                    # ==================================
                    # Workspace
                    # ==================================

                    workspace = await workspace_manager.create(
                        task_id=(task.task_id),
                        proposal_id=(review.proposal_id),
                        base_commit_sha=(current_sha),
                    )

                    task_record = task_record.model_copy(
                        deep=True,
                        update={"workspace_id": (workspace.workspace_id)},
                    )

                    self._assert_proposal_matches_execution_workspace(
                        proposal=proposal,
                        execution_root=Path(workspace.worktree_path),
                        analysis_root=(analysis_root),
                        commit_sha=(current_sha),
                    )

                    dependency_provisioner.provision(workspace.worktree_path)

                    # ==================================
                    # Staged Verification
                    #
                    # planned:
                    #   Impact Analysis 认为应该考虑
                    #
                    # scheduled:
                    #   当前生命周期阶段真正安排
                    #
                    # executed:
                    #   Runtime 真正执行
                    # ==================================

                    task_command_ids = task_verification_policy.for_task(
                        task=task,
                        base_command_ids=list(planned_verification.final_command_ids),
                    )

                    verification_plan = VerificationPlan(
                        proposal_id=(review.proposal_id),
                        task_id=(task.task_id),
                        command_ids=list(task_command_ids),
                        execution_mode=(
                            "collect_all" if task.task_type == "test" else "fail_fast"
                        ),
                    )

                    task_record = task_record.model_copy(
                        deep=True,
                        update={
                            "scheduled_verification_command_ids": (
                                list(task_command_ids)
                            ),
                        },
                    )

                    # ==================================
                    # Side Effect Execution
                    #
                    # Verification-guided
                    # Bounded Repair
                    #
                    # v1：
                    #
                    # - 仅 test Task；
                    # - 最多修复一次；
                    # - 文件集合不能变化；
                    # - Patch Action 不能变化；
                    # - 新 Proposal 必须使用
                    #   新 Workspace；
                    # - 新 Workspace 仍从同一个
                    #   current_sha 创建。
                    # ==================================

                    MAX_VERIFICATION_REPAIRS = 1

                    # ==================================
                    # Repair Proposal Correction Budget
                    #
                    # Repair Proposal 在真正产生
                    # Side Effect 之前，
                    # 如果被 Integrity Guard 拒绝，
                    # 最多允许根据结构化 violation
                    # 重新生成一次 Proposal。
                    #
                    # 注意：
                    #
                    # 这不属于第二次 Verification Repair，
                    # 因为：
                    #
                    # - 没有创建 Workspace
                    # - 没有 Apply
                    # - 没有重新 Verification
                    # ==================================

                    MAX_REPAIR_PROPOSAL_CORRECTIONS = 1

                    verification_attempts = list(task_record.verification_attempts)

                    repair_count = 0

                    active_proposal = proposal

                    active_review = review

                    active_workspace = workspace

                    active_verification_plan = verification_plan

                    execution = None

                    while True:

                        try:
                            execution = await WorkspaceExecutionService(
                                runtime_root=(self.runtime_state_root),
                                approval_store=(approval_store),
                                journal_store=(journal_store),
                                verification_store=(verification_store),
                                completion_store=(completion_store),
                                verification_policy=(verification_policy),
                            ).execute(
                                workspace=(active_workspace),
                                proposal=(active_proposal),
                                verification_plan=(active_verification_plan),
                            )

                        except WorkspaceExecutionError as exc:

                            # ==================================
                            # 只有真正产生了 Verification
                            # failed Record，
                            # 才属于可考虑 Repair 的失败。
                            #
                            # Binding / Apply / Identity
                            # 等错误绝不能进入 LLM Repair。
                            # ==================================

                            if not verification_store.exists(active_review.proposal_id):
                                raise

                            failed_verification = verification_store.load(
                                active_review.proposal_id
                            )

                            if failed_verification.result is None:
                                raise

                            failed_checks = list(failed_verification.result.checks)

                            failed_command_ids = [
                                check.command_id
                                for check in failed_checks
                                if (check.command_id is not None)
                            ]

                            verification_attempts.append(
                                VerificationExecutionAttempt(
                                    attempt=(len(verification_attempts) + 1),
                                    kind=("initial" if repair_count == 0 else "repair"),
                                    proposal_id=(active_review.proposal_id),
                                    workspace_id=(active_workspace.workspace_id),
                                    status="failed",
                                    command_ids=(failed_command_ids),
                                    checks=failed_checks,
                                    error=(f"{type(exc).__name__}: " f"{exc}"),
                                )
                            )

                            task_record = task_record.model_copy(
                                deep=True,
                                update={
                                    "workspace_id": (active_workspace.workspace_id),
                                    "proposal_id": (active_review.proposal_id),
                                    "verification_status": (failed_verification.status),
                                    "verification_checks": (failed_checks),
                                    "executed_verification_command_ids": (
                                        failed_command_ids
                                    ),
                                    "verification_attempts": (verification_attempts),
                                    "verification_repair_count": (repair_count),
                                },
                            )

                            # ==================================
                            # Bounded Repair Eligibility
                            # ==================================

                            if task.task_type != "test":
                                raise

                            if repair_count >= MAX_VERIFICATION_REPAIRS:
                                raise

                            if failed_verification.status != "failed":
                                raise

                            # ==================================
                            # Verification Feedback
                            # → Repair Proposal
                            #
                            # 注意：
                            #
                            # repository_root 使用
                            # analysis_root，
                            # 即当前 Task 的 Base Revision。
                            #
                            # 失败 Workspace 的文件
                            # 不作为新的 Base。
                            #
                            # failed proposal 的 after_content
                            # 已经在 active_proposal 中提供。
                            # ==================================

                            # ==================================
                            # Verification Feedback
                            # → Repair Proposal
                            #
                            # Repair Proposal 允许在
                            # Side Effect 发生之前，
                            # 根据 Integrity Guard Feedback
                            # 做一次 Bounded Correction。
                            #
                            # 注意：
                            #
                            # correction != verification retry
                            #
                            # correction 期间：
                            #
                            # - 不创建 Workspace
                            # - 不 Apply Patch
                            # - 不运行 Verification
                            # - 不增加 repair_count
                            #
                            # ==================================

                            correction_feedback: list[
                                VerificationRepairCorrectionFeedback
                            ] = []

                            repaired_proposal = None

                            for correction_attempt in range(
                                MAX_REPAIR_PROPOSAL_CORRECTIONS + 1
                            ):

                                # ==================================
                                # Generate Repair Proposal
                                #
                                # 非常重要：
                                #
                                # 无论第几次 Correction，
                                # proposal 始终使用
                                # active_proposal。
                                #
                                # active_proposal 是真正经历
                                # Verification Failure 的 Proposal。
                                #
                                # 不能把上一份被 Integrity Guard
                                # 拒绝的 Repair Proposal
                                # 当成新的 baseline。
                                # ==================================

                                assert_context_consumable()
                                repair_result = (
                                    await verification_repair_service.repair(
                                        proposal=(active_proposal),
                                        verification=(failed_verification),
                                        bundle=bundle,
                                        repository_root=(analysis_root),
                                        effective_policy=(effective_policy),
                                        correction_feedback=(correction_feedback),
                                    )
                                )

                                # ==================================
                                # Repair explicitly says:
                                #
                                # 当前 Patch Boundary 内
                                # 无法安全修复。
                                #
                                # 这时不能继续 Correction。
                                # ==================================

                                if repair_result.proposal is None:
                                    raise (
                                        FullExecutionBenchmarkError(
                                            "VerificationRepair"
                                            "NotPossible: " + repair_result.reason
                                        )
                                    ) from exc

                                candidate_proposal = repair_result.proposal

                                # ==================================
                                # Scope Guard
                                #
                                # 每一份 Correction Proposal
                                # 都必须重新经过 Scope Guard。
                                #
                                # Repair / Correction
                                # 都不会获得新的写权限。
                                # ==================================

                                repair_decision = run_coordinator.guard_patch_proposal(
                                    proposal=(candidate_proposal),
                                    surface=(execution_surface),
                                )

                                # ==================================
                                # v1.3D
                                #
                                # Repair 同样不能通过
                                # 换一种不可观察的 Proof Strategy
                                # 绕过失败。
                                # ==================================

                                strategy_repair_decision = (
                                    verification_strategy_guard.evaluate(
                                        strategy=(verification_strategy),
                                        proposal=(candidate_proposal),
                                    )
                                )

                                if not (repair_decision.allowed):
                                    raise (
                                        FullExecutionBenchmarkError(
                                            "Verification Repair "
                                            "越过 Change Surface: "
                                            + "; ".join(repair_decision.reasons)
                                        )
                                    ) from exc

                                # ==================================
                                # Verification Repair Integrity
                                #
                                # IMPORTANT:
                                #
                                # baseline 始终是：
                                #
                                #     active_proposal
                                #
                                # 即真正 Verification Failed
                                # 的 Proposal。
                                #
                                # 不能改成：
                                #
                                #     previous repair candidate
                                #
                                # 否则连续 Correction
                                # 可能逐步降低 Verification Strength。
                                # ==================================

                                integrity_result = (
                                    verification_repair_integrity_guard.evaluate(
                                        failed_proposal=(active_proposal),
                                        repaired_proposal=(candidate_proposal),
                                    )
                                )

                                # ==================================
                                # Integrity Passed
                                #
                                # 当前 Candidate 才正式成为
                                # 可以进入 Reviewer /
                                # Workspace 的 Repair Proposal。
                                # ==================================

                                if (
                                    strategy_repair_decision.allowed
                                    and integrity_result.allowed
                                ):
                                    repaired_proposal = candidate_proposal

                                    break

                                # ==================================
                                # Integrity Failed
                                #
                                # 已耗尽 Correction Budget。
                                #
                                # Fail closed。
                                #
                                # 绝不能：
                                #
                                # - 忽略 violation
                                # - 自动放宽 Guard
                                # - 继续创建 Workspace
                                # ==================================

                                # ==================================
                                # Correction Budget Exhausted
                                #
                                # Strategy Guard / Integrity Guard
                                # 任意一个仍失败，
                                # 并且已经没有 Correction Budget，
                                # 必须 Fail Closed。
                                # ==================================

                                if (
                                    correction_attempt
                                    >= MAX_REPAIR_PROPOSAL_CORRECTIONS
                                ):

                                    violation_messages: list[str] = []

                                    if not (strategy_repair_decision.allowed):
                                        violation_messages.append(
                                            (
                                                "VerificationStrategy: "
                                                + strategy_repair_decision.format_message()
                                            )
                                        )

                                    if not (integrity_result.allowed):
                                        violation_messages.append(
                                            (
                                                "VerificationIntegrity: "
                                                + integrity_result.format_message()
                                            )
                                        )

                                    raise (
                                        FullExecutionBenchmarkError(
                                            "VerificationRepair"
                                            "CorrectionExhausted: "
                                            + " | ".join(violation_messages)
                                        )
                                    ) from exc

                                # ==================================
                                # Structured Integrity Feedback
                                #
                                # 把确定性 Harness Gate
                                # 发现的问题转成
                                # Repair Service 能消费的
                                # 结构化 Feedback。
                                #
                                # 下一轮模型不能自己猜：
                                #
                                # “为什么上一份 Proposal
                                #  被拒绝？”
                                #
                                # Harness 明确告诉它。
                                # ==================================

                                correction_feedback = []

                                # ----------------------------------
                                # Verification Strategy Violations
                                # ----------------------------------

                                correction_feedback.extend(
                                    VerificationRepairCorrectionFeedback(
                                        code=violation.code,
                                        relative_path=(violation.relative_path),
                                        message=(violation.message),
                                    )
                                    for violation in (
                                        strategy_repair_decision.violations
                                    )
                                )

                                # ----------------------------------
                                # Verification Integrity Violations
                                # ----------------------------------

                                correction_feedback.extend(
                                    VerificationRepairCorrectionFeedback(
                                        code=violation.code,
                                        relative_path=(violation.relative_path),
                                        message=(violation.message),
                                    )
                                    for violation in integrity_result.violations
                                )

                            # ==================================
                            # Defensive Invariant
                            #
                            # 正常情况下：
                            #
                            # - Repair Not Possible 已 raise
                            # - Integrity exhausted 已 raise
                            # - 成功则 repaired_proposal != None
                            #
                            # 此处只是防御性检查。
                            # ==================================

                            if repaired_proposal is None:
                                raise (
                                    FullExecutionBenchmarkError(
                                        "Verification Repair "
                                        "没有生成通过 Integrity Gate "
                                        "的 Proposal"
                                    )
                                ) from exc

                            # ==================================
                            # Repair Review / Approval
                            # ==================================

                            repaired_review = reviewer.prepare(repaired_proposal)

                            if run_control is not None:
                                run_control.authorize(repaired_proposal, repaired_review, current_sha)

                            approval_store.record_decision(
                                review=repaired_review,
                                decision="approved",
                                reason=(
                                    "benchmark auto-approval: "
                                    "verification-guided "
                                    "bounded repair; "
                                    "same change-surface + "
                                    "same patch boundary"
                                ),
                            )

                            # ==================================
                            # Repair 必须使用新 Workspace
                            #
                            # Proposal ID 已经变化，
                            # Workspace ID 自然变化。
                            #
                            # base_commit_sha 仍然是
                            # current_sha。
                            #
                            # 不继承失败 Workspace。
                            # ==================================

                            repaired_workspace = await workspace_manager.create(
                                task_id=(task.task_id),
                                proposal_id=(repaired_review.proposal_id),
                                base_commit_sha=(current_sha),
                            )

                            self._assert_proposal_matches_execution_workspace(
                                proposal=(repaired_proposal),
                                execution_root=Path(repaired_workspace.worktree_path),
                                analysis_root=(analysis_root),
                                commit_sha=(current_sha),
                            )

                            dependency_provisioner.provision(
                                repaired_workspace.worktree_path
                            )

                            repaired_verification_plan = VerificationPlan(
                                proposal_id=(repaired_review.proposal_id),
                                task_id=(task.task_id),
                                command_ids=list(task_command_ids),
                                execution_mode=(
                                    active_verification_plan.execution_mode
                                ),
                            )

                            repair_count += 1

                            active_proposal = repaired_proposal

                            active_review = repaired_review

                            active_workspace = repaired_workspace

                            active_verification_plan = repaired_verification_plan

                            task_record = task_record.model_copy(
                                deep=True,
                                update={
                                    "workspace_id": (active_workspace.workspace_id),
                                    "proposal_id": (active_review.proposal_id),
                                    "proposed_files": (
                                        sorted(
                                            patch.relative_path
                                            for patch in active_proposal.patches
                                        )
                                    ),
                                    "verification_repair_count": (repair_count),
                                    "verification_attempts": (verification_attempts),
                                },
                            )

                            continue

                        # ==================================
                        # Verification succeeded
                        # ==================================

                        assert execution is not None

                        success_checks = []

                        if execution.verification.result is not None:
                            success_checks = list(execution.verification.result.checks)

                        success_command_ids = [
                            check.command_id
                            for check in success_checks
                            if (check.command_id is not None)
                        ]

                        verification_attempts.append(
                            VerificationExecutionAttempt(
                                attempt=(len(verification_attempts) + 1),
                                kind=("initial" if repair_count == 0 else "repair"),
                                proposal_id=(active_review.proposal_id),
                                workspace_id=(active_workspace.workspace_id),
                                status="succeeded",
                                command_ids=(success_command_ids),
                                checks=(success_checks),
                                error=None,
                            )
                        )

                        task_record = task_record.model_copy(
                            deep=True,
                            update={
                                "verification_attempts": (verification_attempts),
                                "verification_repair_count": (repair_count),
                            },
                        )

                        break

                    # ==================================
                    # 后续 Commit / Artifact
                    # 必须使用最终成功的 Proposal
                    # 和 Workspace。
                    # ==================================

                    proposal = active_proposal

                    review = active_review

                    workspace = active_workspace

                    verification_plan = active_verification_plan

                    verification_checks = []

                    if execution.verification.result is not None:
                        verification_checks = list(execution.verification.result.checks)

                    executed_command_ids = [
                        check.command_id
                        for check in verification_checks
                        if (check.command_id is not None)
                    ]

                    # ==================================
                    # Commit
                    # ==================================

                    if run_control is not None:
                        run_control.before_commit(workspace, proposal, review, current_sha)
                    commit = await commit_service.commit(
                        workspace=(workspace),
                        message=(
                            f"benchmark("
                            f"{case.case_id}"
                            f"): "
                            f"{task.task_id} "
                            f"{task.title}"
                        ),
                    )

                    if run_control is not None:
                        run_control.after_commit(workspace, proposal, review, current_sha, commit)

                    # ==================================
                    # Execution Artifact
                    # ==================================

                    execution_artifact = TaskExecutionArtifactBuilder.build(
                        journal=(execution.journal),
                        completion=(execution.completion),
                        verification=(execution.verification),
                        base_revision=(current_sha),
                        result_revision=(commit.commit_sha),
                    )

                    run_coordinator.record_execution(
                        task=task,
                        artifact=(execution_artifact),
                    )

                    # ==================================
                    # Persist Task Execution Facts
                    # ==================================

                    task_record = task_record.model_copy(
                        deep=True,
                        update={
                            "status": ("completed"),
                            "workspace_id": (workspace.workspace_id),
                            "proposal_id": (review.proposal_id),
                            "proposed_files": (
                                sorted(
                                    patch.relative_path for patch in (proposal.patches)
                                )
                            ),
                            "scheduled_verification_command_ids": (
                                list(verification_plan.command_ids)
                            ),
                            "executed_verification_command_ids": (executed_command_ids),
                            "verification_status": (execution.verification.status),
                            "verification_checks": (verification_checks),
                            "completion_status": (execution.completion.status),
                            "commit_sha": (commit.commit_sha),
                            "error": None,
                        },
                    )

                    current_root = Path(workspace.worktree_path).resolve(strict=True)

                    current_sha = commit.commit_sha

                except Exception as exc:
                    error_message = f"{type(exc).__name__}: " f"{exc}"

                    verification_status = task_record.verification_status

                    verification_checks = list(task_record.verification_checks)

                    executed_verification_command_ids = list(
                        task_record.executed_verification_command_ids
                    )

                    # WorkspaceExecutionService
                    # 在 Verification 失败后只抛出
                    # compact gate error。
                    #
                    # VerificationStore 中保存了
                    # 真正的命令执行事实，
                    # 这里把它重新写回 Task Record。
                    if task_record.proposal_id and (
                        verification_store.exists(task_record.proposal_id)
                    ):
                        verification_record = verification_store.load(
                            task_record.proposal_id
                        )

                        verification_status = verification_record.status

                        if verification_record.result is not None:
                            verification_checks = list(
                                verification_record.result.checks
                            )

                            executed_verification_command_ids = [
                                check.command_id
                                for check in verification_checks
                                if (check.command_id is not None)
                            ]

                            failed_checks = [
                                check
                                for check in verification_checks
                                if (check.status == "failed")
                            ]

                            if failed_checks:
                                details = "\n\n".join(
                                    (
                                        f"[{check.name}] "
                                        f"{check.status}\n"
                                        f"{check.details}"
                                    )
                                    for check in failed_checks
                                )

                                error_message += (
                                    "\nVerification " "failed checks:\n" + details
                                )

                        elif verification_record.error:
                            error_message += "\nVerification " "workflow error: " + (
                                verification_record.error
                            )

                    task_record = task_record.model_copy(
                        deep=True,
                        update={
                            "verification_status": (verification_status),
                            "verification_checks": (verification_checks),
                            "executed_verification_command_ids": (
                                executed_verification_command_ids
                            ),
                            "error": (error_message),
                        },
                    )

                    task_records.append(
                        self._with_task_usage(task_record, task_usage_start)
                    )

                    record = record.model_copy(
                        deep=True,
                        update={"tasks": (task_records)},
                    )

                    self.store.save(self._with_run_usage(record))

                    raise

                finally:
                    if analysis_root is not None:
                        await snapshot_manager.remove(
                            analysis_root,
                            allow_missing=True,
                        )

                task_records.append(
                    self._with_task_usage(task_record, task_usage_start)
                )

                record = record.model_copy(
                    deep=True,
                    update={"tasks": (task_records)},
                )

                self.store.save(self._with_run_usage(record))

            # ==================================
            # Hidden Acceptance
            # ==================================

            if run_control is not None:
                run_control.check("before_hidden_acceptance")
            hidden = await HiddenAcceptanceRunner(
                fixture_root=(self.fe_agent_root / "benchmark" / "acceptance")
            ).run(
                case_id=(case.case_id),
                repository_root=(current_root),
            )

            # ==================================
            # Actual Change Set
            # ==================================

            actual_files = await GitDiffCollector().changed_files(
                repository_root=(self.benchmark_repository),
                base_commit_sha=(case.base_commit_sha),
                head_commit_sha=(current_sha),
            )

            # ==================================
            # Evaluation
            # ==================================

            evaluation = FullExecutionEvaluator().evaluate(
                case=case,
                actual_change_files=(actual_files),
                task_records=(task_records),
                hidden_acceptance=(hidden),
            )

            completed = record.model_copy(
                deep=True,
                update={
                    "status": ("completed"),
                    "finished_at": (datetime.now(timezone.utc)),
                    "final_commit_sha": (current_sha),
                    "final_workspace_root": (str(current_root)),
                    "tasks": (task_records),
                    "hidden_acceptance": (hidden),
                    "evaluation": (evaluation),
                    "error": None,
                },
            )

            completed = self._with_run_usage(completed)
            self.store.save(completed)

            return completed

        except Exception as exc:
            failed = record.model_copy(
                deep=True,
                update={
                    "status": "failed",
                    "finished_at": (datetime.now(timezone.utc)),
                    "final_commit_sha": (current_sha),
                    "final_workspace_root": (str(current_root)),
                    "tasks": (task_records),
                    "error": (f"{type(exc).__name__}: " f"{exc}"),
                },
            )

            failed = self._with_run_usage(failed)
            self.store.save(failed)

            return failed

    @staticmethod
    def _assert_proposal_matches_execution_workspace(
        *,
        proposal,
        execution_root: Path,
        analysis_root: Path,
        commit_sha: str,
    ) -> None:
        """
        在 Apply 前确保：

            analysis snapshot
            execution workspace

        对 Proposal 目标文件拥有完全一致的
        base 内容。

        防止 Proposal 基于旧 Revision
        被错误应用到新 Workspace。
        """

        for patch in proposal.patches:
            path = execution_root / patch.relative_path

            if patch.action == "create":

                if path.exists() or path.is_symlink():
                    raise (
                        FullExecutionBenchmarkError(
                            "Proposal create target "
                            "在 execution workspace "
                            "已经存在: "
                            f"path="
                            f"{patch.relative_path}, "
                            f"commit="
                            f"{commit_sha}"
                        )
                    )

                continue

            path = execution_root / patch.relative_path

            try:
                actual = hashlib.sha256(path.read_bytes()).hexdigest()

            except OSError as exc:
                raise (
                    FullExecutionBenchmarkError(
                        "Execution workspace "
                        "无法读取 Proposal 目标: "
                        f"{patch.relative_path}"
                    )
                ) from exc

            if actual != patch.expected_sha256:
                raise (
                    FullExecutionBenchmarkError(
                        "Proposal base 与 "
                        "execution workspace "
                        "不一致: "
                        f"path="
                        f"{patch.relative_path}, "
                        f"commit="
                        f"{commit_sha}, "
                        f"expected="
                        f"{patch.expected_sha256}, "
                        f"actual="
                        f"{actual}, "
                        f"analysis_root="
                        f"{analysis_root}, "
                        f"execution_root="
                        f"{execution_root}"
                    )
                )

    @staticmethod
    def _base_bundle_for_task(
        *,
        task,
        requirement,
        technical_spec,
        repository,
        current_root,
        selection,
        engineering_rules,
    ):
        # Import here to keep benchmark
        # module dependencies one-directional.
        from agent_core.context.builder import (
            ProjectContextBuilder,
        )

        return ProjectContextBuilder().build(
            repository_root=(current_root),
            requirement=(requirement),
            technical_spec=(technical_spec),
            task=task,
            repository=(repository),
            selection=(selection),
            engineering_rules=(engineering_rules),
            max_files=8,
            max_total_chars=40_000,
            max_chars_per_file=10_000,
        )
