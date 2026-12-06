import json
from collections import defaultdict

from pydantic import ValidationError

from agent_core.change_surface.errors import ChangeSurfaceResolutionError
from agent_core.change_surface.model import (
    InvestigationArtifact,
    ResolvedChangeSurface,
)
from agent_core.codebase.model import HybridRelevantFileSelection
from agent_core.context.model import TaskContextBundle
from agent_core.llm.base import LLM
from agent_core.llm.model import ChatRequest, Message
from agent_core.artifacts.execution_model import (
    TaskExecutionArtifact,
)
from agent_core.change_surface.create_target_policy import (
    CreateTargetPolicy,
    CreateTargetPolicyError,
)


class ChangeSurfaceResolver:
    """
    把 Planner 假设 + Retrieval + Investigation Facts
    解析成真实执行范围。

    关键原则：
    - Retrieval 相关性不等于修改权限；
    - code_change 的生产修改目标必须有上游 Investigation candidate_target 证据；
    - test Task 只能修改测试文件，生产代码只能作为 dependency/reference；
    - code_change 可以被 Repository Evidence 判定为 no-op；
    - Runtime 会对模型角色结果做确定性归一化与校验。
    """

    def __init__(
        self,
        *,
        llm: LLM,
        max_validation_retries: int = 1,
        min_candidate_confidence: float = 0.70,
    ) -> None:
        if max_validation_retries < 0:
            raise ValueError("max_validation_retries 不能小于 0")
        if not 0.0 <= min_candidate_confidence <= 1.0:
            raise ValueError("min_candidate_confidence 必须位于 0~1")

        self.llm = llm
        self.max_validation_retries = max_validation_retries
        self.min_candidate_confidence = min_candidate_confidence

    async def resolve(
        self,
        *,
        bundle: TaskContextBundle,
        selection: HybridRelevantFileSelection,
        upstream_investigations: list[InvestigationArtifact],
        upstream_executions: list[TaskExecutionArtifact] | None = None,
    ) -> ResolvedChangeSurface:
        execution_artifacts = list(upstream_executions or [])
        if bundle.task.task_type not in {"code_change", "test"}:
            raise ChangeSurfaceResolutionError(
                "ChangeSurfaceResolver 只处理 code_change / test Task"
            )

        schema = ResolvedChangeSurface.model_json_schema()
        available_paths = self._available_paths(
            bundle=bundle,
            selection=selection,
            investigations=upstream_investigations,
        )
        category_by_path = self._category_by_path(
            bundle=bundle,
            selection=selection,
        )
        investigation_roles = self._investigation_roles(upstream_investigations)
        candidate_targets = self._candidate_target_paths(upstream_investigations)

        from agent_core.change_surface.production_create_policy import ProductionCreatePolicy

        creatable_production_paths = (
            ProductionCreatePolicy.discover(bundle.repository.root_path)
            if bundle.task.task_type == "code_change" else []
        )
        creatable_test_roots: list[str] = []

        if bundle.task.task_type == "test":
            creatable_test_roots = CreateTargetPolicy.discover_test_roots(
                bundle.repository.root_path
            )

        # Only current repository evidence may supply canonical test targets.
        # No Benchmark Oracle or hidden acceptance data enters this stage.
        component_source_paths: set[str] = set()
        if bundle.task.task_type == "test":
            component_source_paths.update(
                item.relative_path for item in bundle.code_context
            )
            component_source_paths.update(
                item.relative_path for item in selection.selected_files
            )
            component_source_paths.update(
                change.relative_path
                for execution in execution_artifacts
                for change in execution.changed_files
            )
        canonical_test_targets = CreateTargetPolicy.canonical_component_test_targets(
            component_source_paths
        )

        payload = {
            "task": (bundle.task.model_dump(mode="json")),
            "requirement": (bundle.requirement.model_dump(mode="json")),
            "technical_spec": (bundle.technical_spec.model_dump(mode="json")),
            # ==================================
            # Current Repository Code
            #
            # Investigation 提供的是：
            # “之前观察到了什么”
            #
            # code_context 提供的是：
            # “当前代码实际是什么”
            #
            # candidate_target 只能提供修改资格，
            # 当前源码决定它是否真的仍需修改。
            # ==================================
            "code_context": [
                {
                    "relative_path": (item.relative_path),
                    "category": (item.category),
                    "language": (item.language),
                    "content": (item.content),
                }
                for item in bundle.code_context
            ],
            "retrieved_files": [
                {
                    "relative_path": (item.relative_path),
                    "category": (item.category),
                    "context_role": (item.context_role),
                    "matched_intents": list(item.matched_intents),
                    "target_match_type": (item.target_match_type),
                    "target_match_value": (item.target_match_value),
                    "rerank_rank": (item.rerank_rank),
                    "rerank_score": (item.rerank_score),
                    "reasons": list(item.reasons),
                }
                for item in selection.selected_files
            ],
            "upstream_investigations": [
                item.model_dump(mode="json") for item in upstream_investigations
            ],
            "upstream_executions": [
                item.model_dump(mode="json") for item in execution_artifacts
            ],
            "available_paths": sorted(available_paths),
            "runtime_candidate_targets": sorted(candidate_targets),
            "creatable_test_roots": (creatable_test_roots),
            "canonical_test_targets": sorted(set(canonical_test_targets.values())),
            "creatable_production_paths": creatable_production_paths,
        }

        request = ChatRequest(
            messages=[
                Message(
                    role="system",
                    content=self._build_system_prompt(schema=schema),
                ),
                Message(
                    role="user",
                    content=json.dumps(payload, ensure_ascii=False, indent=2),
                ),
            ]
        )

        response = await self.llm.chat(request)
        raw_output = response.content
        last_error: Exception | None = None

        for attempt in range(self.max_validation_retries + 1):
            try:
                surface = self._parse_surface(raw_output)
                surface = self._normalize_task_roles(
                    surface=surface,
                    task_type=bundle.task.task_type,
                    category_by_path=category_by_path,
                )
                surface = self._enforce_investigation_boundary(
                    surface=surface,
                    task_type=bundle.task.task_type,
                    candidate_targets=candidate_targets,
                    investigation_roles=investigation_roles,
                )
                if bundle.task.task_type == "test":
                    surface = self._normalize_test_create_paths(
                        surface=surface,
                        canonical_targets=canonical_test_targets,
                    )
                surface = self._derive_execution_disposition(
                    surface=surface,
                    task_type=bundle.task.task_type,
                )

                surface = ResolvedChangeSurface.model_validate(surface.model_dump(mode="json"))
                self._validate_surface(
                    surface=surface,
                    expected_task_id=(bundle.task.task_id),
                    available_paths=(available_paths),
                    task_type=(bundle.task.task_type),
                    candidate_targets=(candidate_targets),
                    category_by_path=(category_by_path),
                    repository_root=(bundle.repository.root_path),
                    creatable_test_roots=(creatable_test_roots),
                    creatable_production_paths=creatable_production_paths,
                )

                # v1.6: check persisted read-only provenance AFTER existing
                # role normalization and Surface validation, before return.
                from agent_core.agentic_retrieval.write_guard import assert_read_only_paths
                assert_read_only_paths(surface, upstream_investigations)

                return surface

            except (
                ValidationError,
                json.JSONDecodeError,
                ValueError,
                ChangeSurfaceResolutionError,
            ) as exc:
                last_error = exc

                if attempt >= self.max_validation_retries:
                    break

                raw_output = await self._repair_output(
                    raw_output=raw_output,
                    error=exc,
                    schema=schema,
                    expected_task_id=(bundle.task.task_id),
                    task_type=(bundle.task.task_type),
                    available_paths=(available_paths),
                    candidate_targets=(candidate_targets),
                    creatable_test_roots=(creatable_test_roots),
                    creatable_production_paths=creatable_production_paths,
                )

        error_detail = self._format_error(last_error)
        output_preview = self._preview(raw_output)

        raise ChangeSurfaceResolutionError(
            "LLM 返回的 ResolvedChangeSurface 在自动修复后仍不满足契约。\n"
            f"validation_error: {error_detail}\n"
            f"raw_output_preview: {output_preview}"
        ) from last_error

    @staticmethod
    def _normalize_test_create_paths(
        *,
        surface: ResolvedChangeSurface,
        canonical_targets: dict[str, str],
    ) -> ResolvedChangeSurface:
        """Keep tests/create_files synchronized before the existing scope checks.

        Only model-proposed *new* files can be normalized. Existing targets are
        never silently renamed or promoted to write targets.
        """
        replacements = {
            path: CreateTargetPolicy.canonicalize_component_test_create_path(
                path, canonical_targets
            )
            for path in surface.create_files
        }
        changes = {
            original: new
            for original, new in replacements.items()
            if original != new
        }
        if not changes:
            return surface

        new_tests = [changes.get(path, path) for path in surface.tests]
        new_creates = [changes.get(path, path) for path in surface.create_files]
        if (
            len(new_tests) != len(set(new_tests))
            or len(new_creates) != len(set(new_creates))
        ):
            raise ChangeSurfaceResolutionError(
                "TEST_TARGET_COLLISION: multiple proposed test paths "
                "normalize to the same canonical path"
            )

        return surface.model_copy(
            deep=True,
            update={
                "tests": new_tests,
                "create_files": new_creates,
                "rationale": [
                    *surface.rationale,
                    *[
                        "test-target-canonicalization: "
                        f"{old} -> {new} (current repository Vue source evidence)"
                        for old, new in sorted(changes.items())
                    ],
                ],
            },
        )

    @staticmethod
    def _build_system_prompt(
        *,
        schema: dict,
    ) -> str:
        return f"""
你是 Change Surface Resolver。
你的工作是根据当前 Task、Repository Retrieval Evidence 和上游 InvestigationArtifact，
区分：真正要修改的生产文件、只读依赖、参考文件、需要修改的测试文件，以及证据不足的问题。

核心语义：
- implementation_targets = 生产实现代码的修改目标。
- tests = 测试代码的修改目标。
- dependencies = 必须理解但默认只读。
- references = 类似/邻接实现，仅作参考。

硬性规则：
1. 已有文件必须来自 available_paths；仅 create_files 可使用明确授权的不存在路径。
2. 同一个 relative_path 只能出现在一个角色列表中。
3. 不要把“相关”“可能需要”“最可能”“如果需要”直接等价成“必须修改”。
4. 已有 implementation_targets 必须有 InvestigationArtifact candidate_target 证据；生产 create target 仅可来自 creatable_production_paths。
5. candidate_target 只是修改资格（eligibility），不是修改义务（obligation）。
   即使文件存在 candidate_target 证据，
   仍然必须判断当前 Task 是否真的需要修改它。
   Minimal Change 不等于最少文件数量。

    确定 implementation_targets 时必须维持现有 Responsibility Boundary：
    
    1. 如果 candidate_target 是 Requirement 所改变状态、
       行为或不变量的 owner，
       不要仅因为调用方可以绕过 owner 直接完成行为，
       就将 owner 从 implementation_targets 移除。
    
    2. 不得为了减少修改文件数量，
       将状态转换、不变量维护或 domain behavior
       泄漏到原本只负责 orchestration / presentation 的调用方。
    
    3. 最小必要修改集合应同时满足：
       - Requirement 行为完整；
       - 现有模块职责保持一致；
       - 状态不变量由其 owner 维护；
       - 不引入重复或平行实现。
6. implementation_targets 应是满足当前 Task 的最小必要修改集合。
   如果修改另一个已确认 target 即可完成当前 Task，
   不要因为某文件“也可以修改”就把它加入 implementation_targets。
7. 对 UI 组合关系：
   如果父级页面能够通过组合现有子组件并新增同级 UI 完成需求，
   不应仅因子组件位于相关区域就修改子组件。
8. 对已有文件，没有 candidate_target 证据只能作为只读依赖或 unresolved；不存在的明确授权 create target 适用创建规则。
9. 如果 Repository Evidence 已证明当前 Task 目标由现有实现满足，允许 implementation_targets 为空。不要为了 task_type=code_change 强行找文件修改。
10. 如果是否需要修改仍缺少关键代码证据，implementation_targets 可以为空，并把缺失事实放 unresolved。
11. test Task：测试文件只能放 tests；生产代码只能作为 dependencies/references，不能放 implementation_targets。
12. code_change Task：测试文件不能放 implementation_targets；如确实需要同步修改测试，放 tests。
13. Requirement non_goals / constraints 明确禁止修改的区域，不得进入 implementation_targets 或 tests。
14. API/Mock/Router 等若需求明确“不修改”，但理解实现需要它们，放 dependencies。
15. 优先使用 InvestigationArtifact 中的实际代码事实，而不是 rerank rank。
16. unresolved 只记录真正影响执行决策的未知事实，不重复改写同一个问题。
17. rationale 要说明为什么一个文件是 target/dependency/reference/test，禁止使用“排名高所以修改”。
18. execution_disposition 可以留 null；Runtime 会根据最终角色和 unresolved 重新计算。
19. 不得读取 Benchmark Oracle。
20. 只能输出 JSON 对象。不要 Markdown、不要 ```json code fence、不要解释文字。
21. 只能使用 Schema 中存在的字段；不要添加额外字段。
22. upstream_executions 是已经由 Runtime 确认 completed、
    applied 且 verification passed 的事实，
    它比 Planner 对“上游将会做什么”的假设更可靠。

23. upstream_executions.changed_files 只能证明：
    “某个上游 Task 已经真实修改并验证了这个文件”；
    不代表当前 Task 也必须再次修改该文件。

24. 如果 upstream_executions 已证明某个依赖 Task 已执行，
    不要再把“该 Task 是否已经执行”写入 unresolved。

25. Execution Artifact 只能确认修改事实和验证状态。
    对修改后的具体函数名、DOM、接口或行为，
    仍应优先依据当前 code_context 中的真实代码，
    不得凭 changed_files 猜测实现细节。

26. 如果 InvestigationArtifact 与 Execution Artifact
    对上游状态存在时间上的冲突，
    Execution Artifact 表示更晚的已完成状态，
    应优先用于判断上游 Task 是否已经执行。
27. code_context 表示当前 Repository Revision 中真实存在的源码内容。

    判断“当前 Task 现在是否仍然需要修改”时，
    必须优先检查 code_context。

    Planner、InvestigationArtifact 描述的是更早阶段的分析，
    不能因为原始计划说需要修改，
    就忽略当前代码已经发生变化的事实。

28. InvestigationArtifact 的 candidate_target
    仍然负责控制“哪些生产文件有资格被修改”。

    但 candidate_target 只代表：

        这个文件允许成为修改目标

    不代表：

        当前 Revision 中它仍然必须修改。

29. upstream_executions 与 code_context
    应结合使用：

    upstream_executions 证明前序 Task
    已经真实修改并验证了哪些文件；

    code_context 用于确认这些修改之后，
    当前代码是否已经满足当前 Task。

30. 如果：

    - upstream_executions 表明前序 Task 已修改相关文件；
    - 并且当前 code_context 已经证明
      当前 Task 的目标得到满足；

    则允许返回：

        implementation_targets = []
        tests = []
        unresolved = []
        execution_disposition = "no_change_required"

    不要因为 Initial Task Plan 原本是 code_change，
    就强行寻找新的修改目标。

31. 如果当前 code_context 与旧的
    InvestigationArtifact 对“代码当前状态”的描述冲突：

    - 当前代码状态以 code_context 为准；
    - 修改资格仍然受 Investigation
      candidate_target 边界约束。

    也就是说：

        Current Code 决定“还需不需要改”
        Investigation 决定“允许改谁”
32. 必须区分 Domain Contract Change
    与 Existing Contract Consumption。

    Domain Contract Change 表示：
    Requirement 改变了一个领域模型自身的契约，
    例如：

    - 新增或删除字段；
    - 修改字段允许值；
    - 修改 enum / union 的成员；
    - 改变字段语义；
    - 改变状态转换规则；
    - 改变由该 domain owner 维护的不变量。

    只有这类情况下，
    domain/type owner 才因为自身职责发生变化
    而形成修改义务。

33. Existing Contract Consumption 表示：

    新的 UI、筛选、查询、API 或业务流程
    开始使用一个已经存在的字段或类型，

    但当前 code_context 已经完整表达
    Requirement 所需要的值和语义。

    这种情况下，
    不得仅因为新功能引用该类型，
    就将对应 domain/type 文件
    放入 implementation_targets。

    它应该优先作为 dependency。

34. 不得仅为了以下优化把文件加入
    implementation_targets：

    - 提取新的 type alias；
    - 新建 Query interface；
    - 消除少量字符串 literal 重复；
    - 为未来扩展提前抽象；
    - 仅为了代码风格统一；
    - 仅因为“这样更优雅”；
    - 仅因为多个修改文件都会引用同一个已有类型。

    如果不进行这些重构，
    当前 Requirement 仍然可以在保持现有职责边界的情况下
    正确完成，
    则这些修改不属于 Minimal Necessary Change。

35. 对每个准备加入 implementation_targets 的已有文件，
    都必须进行一次反事实检查：

        “如果保持这个文件当前内容完全不变，
         是否仍然可以在维持现有责任边界、
         contract 和 invariant 的前提下
         正确完成当前 Task？”

    如果答案是“可以”，
    则该文件不应该进入 implementation_targets，
    应根据用途降级为 dependency 或 reference。

36. Responsibility Ownership 不能被解释为：

        “只要某个文件定义了 Requirement 中出现的数据类型，
         这个文件就必须修改。”

    Ownership 只有在该文件自身负责维护的：

    - contract
    - state
    - behavior
    - invariant

    因 Requirement 发生实际变化时，
    才形成修改义务。

    仅仅“使用已有 contract”
    不构成修改 owner 的理由。
    36.1 必须区分：

        Existing Contract Consumption
    
        与
    
        Behavioral Contract Propagation。
    
        Existing Contract Consumption
        只说明某个已有 domain/type contract
        本身无需改变。
    
        它不代表负责消费、转换、传播、
        Mock 或执行该 Contract 的行为模块
        也无需变化。
    
    36.2 如果 Requirement 改变的是行为语义，
         必须检查每一个由 candidate_target
         所拥有的 Runtime Path。
    
         当存在多个等价运行路径，例如：
    
            Remote / Mock
            Network / Cache
            Server / Client fallback
    
         并且 Requirement 要求这些路径
         保持一致行为，
    
         则每个当前仍未实现新语义的 owner
         都属于 Minimal Necessary Change。
    
    36.3 不允许因为更高层调用方可以补偿行为，
         就错误移除底层行为 owner。
    
         例如 Requirement 要求：
    
            Mock 与 Remote
            使用相同 filtering semantics
    
         如果 Mock implementation 当前仍返回
         未过滤数据，
    
         即使 View 可以在客户端再次过滤，
    
         也不能据此判断：
    
            Mock implementation
            不需要修改。
    
         因为这会改变现有责任边界，
         并且 Mock Runtime Path 本身仍未满足契约。
    
    36.4 对每一个 candidate_target 的反事实检查
         必须基于该文件自己的 Responsibility。
    
         正确问题是：
    
            “如果这个文件保持不变，
             它所负责的行为、Runtime Path
             或 Contract Implementation
             是否已经满足 Requirement？”
    
         而不是：
    
            “其他文件是否能绕过它
             完成最终可见效果？”
    
    36.5 Domain definition 与
         Contract implementation
         必须分别判断。
    
         例如：
    
            domain/type 已经存在
            pending | paid | cancelled
    
         只证明：
    
            domain definition
            可能无需修改。
    
         如果 API adapter、Mock service、
         store 或其他行为模块当前尚未
         正确传播或实现这些状态对应的新行为，
    
         它们仍可以是 implementation_targets。
37. create_files 表示当前 Repository 中尚不存在、
    已通过创建路径策略准入的 Prospective Write Target；
    不代表 Patch 已获执行审批。

38. 创建目标必须同时属于对应可写角色，不能在 available_paths 中。
    - test Task：仅 tests，必须位于 creatable_test_roots 中。
    - code_change Task：仅 implementation_targets，且必须精确匹配 creatable_production_paths 中的一个路径。
    - creatable_production_paths 是外部可信策略提供的创建许可，不是创建义务；空列表表示禁止生产创建。
    - 必须基于需求与真实已有源码说明创建的必要性；rationale 说明创建文件、既有调用方和相关证据。
    - 不允许创建新目录，不允许虚构新文件的已有代码，不得覆盖既有文件。

39. 如果 test Task 需要新增测试，
    但当前没有同功能测试文件，
    不应仅因为“文件当前不存在”
    就返回 insufficient_evidence。

    如果：
    - production code context 已足够；
    - Repository test stack 已知；
    - creatable_test_roots 非空；

    可以选择创建新的测试文件。

40. 对 test Task：

    如果目标主要是组件、Store、API、
    Mock 等可独立验证行为，
    优先考虑 tests/unit/*.test.ts。

    只有 Task 明确要求浏览器交互、
    页面级流程或 E2E 行为时，
    才优先选择 tests/e2e/*.spec.ts。

41. create target 没有 code_context.content
    是正常事实。

    不得为尚不存在的文件虚构源码。

42. 禁止未授权生产文件、配置、依赖清单和目录创建；只允许上述受控创建。
43. 对 test Task，新建组件单测文件时，
    优先使用输入中的 canonical_test_targets（根据当前 Repository 的 Vue 源文件推导）。
    不得自行改变组件名的大小写，或随意新增 .pagination 等命名后缀。
    如果规范目标已存在，优先复用现有测试文件并遵守已有 Surface 边界；
    不得为了绕开现有文件检查而另起一个相似名称。
    canonical_test_targets 不等于写入授权，仍需满足 create_files 校验。
JSON Schema：
{json.dumps(schema, ensure_ascii=False, indent=2)}
""".strip()

    @staticmethod
    def _extract_json_text(
        raw_output: str,
    ) -> str:
        text = (raw_output or "").strip()

        if not text:
            raise ValueError("LLM 返回空内容")

        if text.startswith("```"):
            lines = text.splitlines()
            if lines:
                lines = lines[1:]
            if lines and lines[-1].strip() == "```":
                lines = lines[:-1]
            text = "\n".join(lines).strip()

        start = text.find("{")
        end = text.rfind("}")

        if start == -1 or end == -1 or end < start:
            raise ValueError("LLM 输出中没有完整 JSON 对象")

        return text[start : end + 1]

    @classmethod
    def _parse_surface(
        cls,
        raw_output: str,
    ) -> ResolvedChangeSurface:
        json_text = cls._extract_json_text(raw_output)
        data = json.loads(json_text)

        if not isinstance(data, dict):
            raise ValueError("ResolvedChangeSurface 顶层必须是 JSON object")

        return ResolvedChangeSurface.model_validate(data)

    async def _repair_output(
        self,
        *,
        raw_output: str,
        error: Exception,
        schema: dict,
        expected_task_id: str,
        task_type: str,
        available_paths: set[str],
        candidate_targets: set[str],
        creatable_test_roots: list[str],
        creatable_production_paths: list[str] | None = None,
    ) -> str:
        repair_request = ChatRequest(
            messages=[
                Message(
                    role="system",
                    content=f"""
你正在修复一个 ResolvedChangeSurface JSON。

上一次输出没有通过 Runtime Validation。
你只能修复 JSON 契约和文件角色，不能扩大任务范围。

硬性规则：
1. task_id 必须严格等于 {expected_task_id!r}。
2. 当前 task_type={task_type!r}。
3. 已有文件必须来自 available_paths；create_files 仅允许对应授权列表。
4. 已有 implementation_targets 只能来自 runtime_candidate_targets；生产 create target 仅可来自 creatable_production_paths。
5. test Task 的测试文件放 tests，生产代码不得放 implementation_targets。
6. 同一个文件只能属于 implementation_targets/dependencies/references/tests 中一个角色。
7. 没有足够证据时，从修改目标移除，并放 dependencies/references；确实阻塞执行时再写 unresolved。
8. 现有实现已满足 Task 时，允许没有任何 implementation target。
9. 不要添加 Schema 外字段。
10. 只返回 JSON，不要 Markdown，不要解释。
11. runtime_candidate_targets 只代表修改资格，
    不代表这些文件当前都必须修改。

12. 如果当前文件的 domain contract
    已经完整支持 Requirement 所需的字段、状态和值，
    而 Requirement 只是使用这个已有 contract，
    不要为了提取 type alias、Query type
    或减少 literal 重复而把该文件加入
    implementation_targets。

13. 修复过程中不得扩大原有修改范围。
    如果某个文件保持不变仍然可以正确完成当前 Task，
    应从 implementation_targets 移除，
    并按用途放入 dependencies 或 references。
14. Existing Contract Consumption
    只用于判断已有 domain/type
    定义是否需要变化。

    不要因此移除一个自身行为
    仍未满足 Requirement 的
    implementation owner。

15. 如果 Requirement 要求多个 Runtime Path
    具有相同行为，例如：

        Remote / Mock
        Network / Cache
        Server / Client fallback

    则必须分别判断这些路径自身
    是否已经满足新行为。

    不能因为某个上层调用方
    可以补偿结果，
    就把仍然违反行为契约的 owner
    从 implementation_targets 删除。

16. Minimal Change 的反事实问题必须是：

        “该文件自己的职责是否已经满足 Requirement？”

    而不是：

        “其他文件能否绕过这个文件完成需求？”
17. test Task 可以使用 create_files，
    但只能选择 creatable_test_roots
    下当前不存在的测试文件。

18. test create_files 必须同时放入 tests；code_change create_files 必须同时放入 implementation_targets。

19. 仅允许保留明确授权且有需求依据的生产 create target；不得为了修复 JSON 扩大范围。
JSON Schema：
{json.dumps(schema, ensure_ascii=False, indent=2)}
""".strip(),
                ),
                Message(
                    role="user",
                    content=json.dumps(
                        {
                            "validation_error": self._format_error(error),
                            "available_paths": sorted(available_paths),
                            "runtime_candidate_targets": sorted(candidate_targets),
                            "previous_output": raw_output,
                            "creatable_test_roots": (creatable_test_roots),
                            "creatable_production_paths": creatable_production_paths or [],
                        },
                        ensure_ascii=False,
                        indent=2,
                    ),
                ),
            ]
        )

        response = await self.llm.chat(repair_request)
        return response.content

    @staticmethod
    def _available_paths(
        *,
        bundle: TaskContextBundle,
        selection: HybridRelevantFileSelection,
        investigations: list[InvestigationArtifact],
    ) -> set[str]:
        paths = {item.relative_path for item in bundle.code_context}
        paths.update(item.relative_path for item in selection.selected_files)

        for artifact in investigations:
            paths.update(item.relative_path for item in artifact.observed_files)

        return paths

    @staticmethod
    def _category_by_path(
        *,
        bundle: TaskContextBundle,
        selection: HybridRelevantFileSelection,
    ) -> dict[str, str]:
        result: dict[str, str] = {}
        for item in selection.selected_files:
            result[item.relative_path] = item.category
        for item in bundle.code_context:
            result[item.relative_path] = item.category
        return result

    @staticmethod
    def _investigation_roles(
        investigations: list[InvestigationArtifact],
    ) -> dict[str, set[str]]:
        roles: dict[str, set[str]] = defaultdict(set)
        for artifact in investigations:
            for item in artifact.observed_files:
                roles[item.relative_path].add(item.observed_role)
        return roles

    def _candidate_target_paths(
        self,
        investigations: list[InvestigationArtifact],
    ) -> set[str]:
        return {
            item.relative_path
            for artifact in investigations
            for item in artifact.observed_files
            if item.observed_role == "candidate_target"
            and item.confidence >= self.min_candidate_confidence
        }

    @classmethod
    def _normalize_task_roles(
        cls,
        *,
        surface: ResolvedChangeSurface,
        task_type: str,
        category_by_path: dict[str, str],
    ) -> ResolvedChangeSurface:
        implementation_targets: list[str] = []
        dependencies = list(surface.dependencies)
        references = list(surface.references)
        tests = list(surface.tests)
        rationale = list(surface.rationale)

        for path in surface.implementation_targets:
            if cls._is_test_file(path, category_by_path):
                tests.append(path)
                rationale.append(
                    f"runtime-role-normalization: {path} 是测试文件，"
                    "从 implementation_targets 移入 tests"
                )
                continue

            if task_type == "test":
                dependencies.append(path)
                rationale.append(
                    f"runtime-role-normalization: test Task 不修改生产文件 {path}，"
                    "降级为 dependency"
                )
                continue

            implementation_targets.append(path)

        return surface.model_copy(
            deep=True,
            update={
                "implementation_targets": cls._unique(implementation_targets),
                "dependencies": cls._unique(dependencies),
                "references": cls._unique(references),
                "tests": cls._unique(tests),
                "rationale": rationale,
            },
        )

    @classmethod
    def _enforce_investigation_boundary(
        cls,
        *,
        surface: ResolvedChangeSurface,
        task_type: str,
        candidate_targets: set[str],
        investigation_roles: dict[str, set[str]],
    ) -> ResolvedChangeSurface:
        if task_type != "code_change":
            return surface

        implementation_targets: list[str] = []
        dependencies = list(surface.dependencies)
        references = list(surface.references)
        tests = list(surface.tests)
        unresolved = list(surface.unresolved)
        rationale = list(surface.rationale)

        for path in surface.implementation_targets:
            if path in candidate_targets or path in surface.create_files:
                implementation_targets.append(path)
                continue

            roles = investigation_roles.get(path, set())
            if "reference" in roles:
                references.append(path)
                downgraded_role = "reference"
            elif "test" in roles:
                tests.append(path)
                downgraded_role = "test"
            else:
                dependencies.append(path)
                downgraded_role = "dependency"

            rationale.append(
                "runtime-evidence-boundary: "
                f"{path} 缺少高置信度 Investigation candidate_target 证据，"
                f"从 implementation_target 降级为 {downgraded_role}"
            )
            unresolved.append(
                f"{path} 缺少足够 Repository Evidence 证明必须修改；"
                "如后续仍需要修改，应先补充 Investigation。"
            )

        return surface.model_copy(
            deep=True,
            update={
                "implementation_targets": cls._unique(implementation_targets),
                "dependencies": cls._unique(dependencies),
                "references": cls._unique(references),
                "tests": cls._unique(tests),
                "unresolved": cls._unique(unresolved),
                "rationale": rationale,
            },
        )

    @staticmethod
    def _derive_execution_disposition(
        *,
        surface: ResolvedChangeSurface,
        task_type: str,
    ) -> ResolvedChangeSurface:
        has_change = bool(
            surface.tests if task_type == "test" else surface.implementation_targets
        )

        if has_change:
            disposition = "change_required"
        elif surface.unresolved:
            disposition = "insufficient_evidence"
        else:
            disposition = "no_change_required"

        return surface.model_copy(
            deep=True,
            update={"execution_disposition": disposition},
        )

    @classmethod
    def _validate_surface(
        cls,
        *,
        surface: ResolvedChangeSurface,
        expected_task_id: str,
        available_paths: set[str],
        task_type: str,
        candidate_targets: set[str],
        category_by_path: dict[
            str,
            str,
        ],
        repository_root: str,
        creatable_test_roots: list[str],
        creatable_production_paths: list[str] | None = None,
    ) -> None:
        if surface.task_id != expected_task_id:
            raise ChangeSurfaceResolutionError(
                f"Surface task_id 不一致: expected={expected_task_id}, "
                f"actual={surface.task_id}"
            )

        create_paths = set(surface.create_files)

        # create target 当前天然
        # 不应该属于 available_paths。
        existing_used = {
            *surface.implementation_targets,
            *surface.dependencies,
            *surface.references,
            *surface.tests,
        } - create_paths

        invalid = sorted(existing_used - available_paths)

        if invalid:
            raise (
                ChangeSurfaceResolutionError(
                    "ResolvedChangeSurface " "引用了未知已有文件: " + ", ".join(invalid)
                )
            )

        # ==================================
        # Prospective Create Boundary
        # ==================================

        from agent_core.change_surface.production_create_policy import ProductionCreatePolicy

        for path in surface.create_files:
            if path in available_paths:
                raise ChangeSurfaceResolutionError(f"create target already exists in Repository State: {path}")
            try:
                if task_type == "test" and path in surface.tests:
                    CreateTargetPolicy.validate_test_create_path(
                        repository_root=repository_root, relative_path=path,
                        allowed_roots=creatable_test_roots,
                    )
                elif task_type == "code_change" and path in surface.implementation_targets:
                    if path not in (creatable_production_paths or []):
                        raise CreateTargetPolicyError("production create was not admitted by the initial policy")
                    ProductionCreatePolicy.validate(repository_root=repository_root, relative_path=path)
                    if not any(item.strip() for item in surface.rationale):
                        raise CreateTargetPolicyError("production create requires rationale")
                else:
                    raise CreateTargetPolicyError("create target role does not match task type")
            except CreateTargetPolicyError as exc:
                raise ChangeSurfaceResolutionError(f"非法 create target: {path}; {exc}") from exc

        if task_type == "test" and surface.implementation_targets:
            raise ChangeSurfaceResolutionError(
                "test Task 不允许包含生产 implementation_targets"
            )

        test_targets = [
            path
            for path in surface.implementation_targets
            if cls._is_test_file(path, category_by_path)
        ]
        if test_targets:
            raise ChangeSurfaceResolutionError(
                "测试文件不能出现在 implementation_targets: "
                + ", ".join(sorted(test_targets))
            )

        if task_type == "code_change":
            unsupported = sorted(
                set(surface.implementation_targets) - candidate_targets - create_paths
            )
            if unsupported:
                raise ChangeSurfaceResolutionError(
                    "implementation_targets 缺少 Investigation candidate_target 证据: "
                    + ", ".join(unsupported)
                )

    @staticmethod
    def _is_test_file(
        path: str,
        category_by_path: dict[str, str],
    ) -> bool:
        normalized = path.replace("\\", "/").casefold()
        return (
            category_by_path.get(path) == "test"
            or normalized.startswith("tests/")
            or "/tests/" in normalized
            or normalized.endswith(".spec.ts")
            or normalized.endswith(".test.ts")
            or normalized.endswith(".spec.tsx")
            or normalized.endswith(".test.tsx")
            or normalized.endswith(".spec.js")
            or normalized.endswith(".test.js")
        )

    @staticmethod
    def _unique(items: list[str]) -> list[str]:
        return list(dict.fromkeys(item for item in items if item))

    @staticmethod
    def _format_error(
        error: Exception | None,
    ) -> str:
        if error is None:
            return "unknown validation error"

        if isinstance(error, ValidationError):
            details = []
            for item in error.errors(include_url=False):
                location = ".".join(str(part) for part in item.get("loc", ()))
                message = item.get("msg", "validation error")
                error_type = item.get("type", "unknown")
                details.append(f"{location or '<root>'}: {message} [{error_type}]")
            return "; ".join(details)

        return str(error)

    @staticmethod
    def _preview(
        text: str,
        *,
        limit: int = 4000,
    ) -> str:
        normalized = (text or "").strip()
        if len(normalized) <= limit:
            return normalized
        return normalized[:limit] + "...<truncated>"
