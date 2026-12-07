import hashlib
import json
import re
from pathlib import Path, PurePosixPath
from typing import Protocol

from agent_core.coding.handoff import (
    AnalysisArtifact,
    AnalysisArtifactStore,
    calculate_messages_hash,
)
from agent_core.coding.preparation_model import (
    ExecutionPreparation,
)
from agent_core.context.model import (
    CodeContextItem,
    RenderedContext,
    TaskContextBundle,
)
from agent_core.change_surface.create_target_policy import (
    CreateTargetPolicy,
    CreateTargetPolicyError,
)
from agent_core.change_surface.production_create_policy import (
    ProductionCreatePolicy,
)


class PreparationError(ValueError):
    """执行前校验未通过。"""


class PreparedMessageProvider(Protocol):

    def prepare_messages(
        self,
        bundle: TaskContextBundle,
    ) -> RenderedContext: ...


class ExecutionPreparer:

    def __init__(
        self,
        *,
        repository_root: str | Path,
        artifact_store: AnalysisArtifactStore,
        message_provider: PreparedMessageProvider,
    ) -> None:

        self.root = Path(repository_root).resolve(strict=True)

        if not self.root.is_dir():
            raise PreparationError("仓库根路径不是目录")

        self.artifact_store = artifact_store

        self.message_provider = message_provider

        self.create_target_policy = CreateTargetPolicy()

    def prepare(
        self,
        *,
        task_id: str,
        artifact_id: str,
        bundle: TaskContextBundle,
        messages: RenderedContext | None = None,
    ) -> ExecutionPreparation:

        # 1. 读取并校验 Artifact。
        artifact = self.artifact_store.load(artifact_id)

        self._validate_artifact_integrity(artifact)

        # 2. 校验当前 Task。
        if artifact.task_id != task_id:
            raise PreparationError("Artifact 不属于当前 Task")

        if bundle.task.task_id != task_id:
            raise PreparationError("Context 不属于当前 Task")

        if artifact.result.execution_status != "not_executed":
            raise PreparationError("分析结果不能声明已经执行")

        # ==================================
        # Final Analysis Message Identity
        #
        # 如果 Coding Analysis 经过：
        #
        # - Runtime Reconciliation Review
        # - Execution Obligation Review
        #
        # Artifact 必须绑定真正产生最终
        # Analysis 的那份 Messages。
        #
        # 普通调用保持 backward compatible，
        # 仍可以重新 render 基础 Context。
        # ==================================

        actual_messages = (
            messages
            if messages is not None
            else (self.message_provider.prepare_messages(bundle))
        )

        actual_context_hash = calculate_messages_hash(actual_messages)

        if actual_context_hash != artifact.context_hash:
            raise PreparationError("Context Hash 不一致：" "当前上下文与分析时不同")

        # 4. 检查 Context 所引用的实际文件。
        context_paths: set[str] = set()

        for item in bundle.code_context:

            normalized = self._normalize_path(item.relative_path)

            if normalized in context_paths:
                raise PreparationError(f"重复的 Code Context 文件: {normalized}")

            context_paths.add(normalized)

            self._validate_code_freshness(item)

        # ==================================
        # 5. 检查模型提出的修改目标
        # ==================================

        surface_data = bundle.change_surface or {}

        writable_paths = {
            *surface_data.get(
                "implementation_targets",
                [],
            ),
            *surface_data.get(
                "tests",
                [],
            ),
        }

        create_paths = set(
            surface_data.get(
                "create_files",
                [],
            )
        )

        proposed_paths: list[str] = []

        for change in artifact.result.proposed_changes:

            normalized = self._normalize_path(change.relative_path)

            if normalized not in writable_paths:
                raise PreparationError(
                    "修改目标超出 " "Change Surface: " f"{normalized}"
                )

            if change.action == "modify":
                if normalized not in context_paths:
                    raise PreparationError(
                        "modify 目标不在" "已验证 Context 中: " f"{normalized}"
                    )

                if normalized in create_paths:
                    raise PreparationError(
                        "create target " "不能作为 modify: " f"{normalized}"
                    )

            elif change.action == "create":

                if normalized not in create_paths:
                    raise PreparationError(
                        "create target "
                        "未经过 "
                        "Change Surface "
                        "批准: "
                        f"{normalized}"
                    )

                # Prospective targets have no original source. Do not admit
                # them through the existing-file evidence path.
                if normalized in context_paths:
                    raise PreparationError(
                        f"create target 已存在于 Code Context: {normalized}"
                    )

                self._validate_create_target(
                    task_type=bundle.task.task_type,
                    relative_path=normalized,
                    surface_data=surface_data,
                )

            else:
                raise PreparationError("未知 change action: " f"{change.action}")

            proposed_paths.append(normalized)

        return ExecutionPreparation(
            task_id=task_id,
            artifact_id=(artifact.artifact_id),
            context_hash=(artifact.context_hash),
            proposed_paths=sorted(set(proposed_paths)),
            checked_context_paths=sorted(context_paths),
            checks_passed=[
                "artifact_integrity",
                "task_consistency",
                "context_consistency",
                "repository_freshness",
                "path_boundary",
                "prospective_create_boundary",
            ],
        )

    def _validate_create_target(
        self,
        *,
        task_type: str,
        relative_path: str,
        surface_data: dict,
    ) -> None:
        """Recheck the role and trusted creation policy on the analysis snapshot.

        The caller already verified membership in create_files and the
        writable surface, plus absence from Code Context. Neither a model
        proposal nor a Surface alone confers permission to create a source
        file. BatchPatchApplyService rechecks the production grant in the
        actual execution workspace before staging and committing.
        """
        roles = {
            role
            for role in ("implementation_targets", "tests", "dependencies", "references")
            if relative_path in surface_data.get(role, [])
        }
        try:
            if task_type == "test" and roles == {"tests"}:
                self.create_target_policy.validate_test_create_path(
                    repository_root=self.root,
                    relative_path=relative_path,
                )
            elif task_type == "code_change" and roles == {"implementation_targets"}:
                ProductionCreatePolicy.validate(
                    repository_root=self.root,
                    relative_path=relative_path,
                )
            else:
                raise PreparationError(
                    "create target role does not match task type: "
                    f"{task_type}: {relative_path}; roles={sorted(roles)}"
                )
        except CreateTargetPolicyError as exc:
            raise PreparationError(
                f"create target authorization failed: {relative_path}; {exc}"
            ) from exc

    def _validate_artifact_integrity(
        self,
        artifact: AnalysisArtifact,
    ) -> None:

        # 与 ArtifactStore.publish() 使用相同的
        # ID 计算规则。
        identity_payload = json.dumps(
            {
                "task_id": artifact.task_id,
                "context_hash": (artifact.context_hash),
                "result": (artifact.result.model_dump(mode="json")),
            },
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
        )

        expected_id = hashlib.sha256(identity_payload.encode("utf-8")).hexdigest()

        if expected_id != artifact.artifact_id:
            raise PreparationError("Artifact 内容完整性校验失败")

    def _normalize_path(
        self,
        relative_path: str,
    ) -> str:

        if not relative_path:
            raise PreparationError("文件路径不能为空")

        # 统一只接受 Repository Index 使用的
        # POSIX 风格相对路径。
        if "\\" in relative_path:
            raise PreparationError("文件路径不能包含反斜杠")

        if "\x00" in relative_path or ":" in relative_path:
            raise PreparationError("文件路径包含非法字符")

        if re.match(
            r"^[A-Za-z]:",
            relative_path,
        ):
            raise PreparationError("不允许 Windows 绝对路径")

        path = PurePosixPath(relative_path)

        if path.is_absolute():
            raise PreparationError("不允许绝对路径")

        if any(part in {"", ".", ".."} for part in relative_path.split("/")):
            raise PreparationError("不允许路径穿越或非规范路径")

        return path.as_posix()

    def _resolve_repository_file(
        self,
        relative_path: str,
    ) -> Path:

        normalized = self._normalize_path(relative_path)

        try:
            resolved = (self.root / normalized).resolve(strict=True)

        except (
            OSError,
            RuntimeError,
        ) as exc:
            raise PreparationError(f"无法解析文件路径: {normalized}") from exc

        if not resolved.is_relative_to(self.root):
            raise PreparationError("文件解析后位于仓库范围之外: " f"{normalized}")

        if not resolved.is_file():
            raise PreparationError(f"目标不是普通文件: {normalized}")

        return resolved

    def _validate_code_freshness(
        self,
        item: CodeContextItem,
    ) -> None:

        path = self._resolve_repository_file(item.relative_path)

        try:
            current_content = path.read_text(encoding="utf-8")

        except (
            UnicodeDecodeError,
            OSError,
        ) as exc:
            raise PreparationError(
                "无法读取当前代码文件: " f"{item.relative_path}"
            ) from exc

        if item.content_mode == "full_file":

            if current_content != item.content:
                raise PreparationError("代码文件已经发生变化: " f"{item.relative_path}")

            return

        if item.content_mode == "truncated":

            if not current_content.startswith(item.content):
                raise PreparationError(
                    "截断上下文对应的代码已变化: " f"{item.relative_path}"
                )

            return

        if item.content_mode == "semantic_chunk":

            if item.start_line is None or item.end_line is None:
                raise PreparationError("Semantic Chunk 缺少行号")

            if item.end_line < item.start_line:
                raise PreparationError("Semantic Chunk 行号非法")

            lines = current_content.splitlines()

            current_chunk = "\n".join(lines[item.start_line - 1 : item.end_line])

            if not current_chunk.startswith(item.content):
                raise PreparationError(
                    "Semantic Chunk 已过期: " f"{item.relative_path}"
                )

            return

        # ======================================
        # v1.4.9-P4-B-D1
        # Symbol Window Freshness Validation
        #
        # 与 SymbolWindowBuilder._render_spans()
        # 的渲染协议严格保持一致。
        # ======================================
        if item.content_mode == "symbol_window":

            if not item.segments:
                raise PreparationError("Symbol Window 缺少 Source Segments")

            if item.start_line is not None or item.end_line is not None:
                raise PreparationError("Symbol Window 不能伪装为连续源码范围")

            if item.missing_symbol_ids:
                raise PreparationError(
                    "Symbol Window 存在未覆盖的必要 Symbol: "
                    + ", ".join(item.missing_symbol_ids)
                )

            if item.content_chars != len(item.content):
                raise PreparationError("Symbol Window 内容长度元数据不一致")

            # 此项只能发现长度变化，不能替代完整
            # Source SHA-256 校验。
            if item.source_file_chars != len(current_content):
                raise PreparationError(
                    "Symbol Window 源码长度已发生变化: " f"{item.relative_path}"
                )

            # 注意：必须使用 split("\n")。
            # 与 SymbolWindowBuilder._source_lines()
            # 保持完全相同的行号语义。
            lines = current_content.split("\n")

            parts: list[str] = []
            previous_end = 0

            for segment in item.segments:

                start = segment.start_line
                end = segment.end_line

                if start < 1 or end < start or end > len(lines):
                    raise PreparationError(
                        "Symbol Window 行号非法或越界: "
                        f"{item.relative_path}:"
                        f"{start}-{end}"
                    )

                # Builder 已合并重叠或相邻段。
                # 因此这里拒绝乱序、重叠及相邻段。
                if previous_end > 0 and start <= previous_end + 1:
                    raise PreparationError(
                        "Symbol Window Segments "
                        "存在乱序、重叠或未合并的相邻范围: "
                        f"{item.relative_path}"
                    )

                parts.append("\n".join(lines[start - 1 : end]))

                previous_end = end

            # Builder 在非连续片段之间使用
            # 两个换行符，不添加任何虚构源码。
            reconstructed = "\n\n".join(parts)

            if reconstructed != item.content:
                raise PreparationError("Symbol Window 已过期: " f"{item.relative_path}")

            return

        raise PreparationError(f"未知的内容模式: {item.content_mode}")
