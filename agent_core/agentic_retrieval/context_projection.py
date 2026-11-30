"""Opt-in replay projection; never changes scope, evidence, or permissions."""
import json
from copy import deepcopy
from hashlib import sha256

KNOWN_ROLE_POLICY = 'ec8672d6451ba49ae32aed79c72ece76c515402de1595ce819d848dfcf7ce010'
COMPACT_ROLE_POLICY = '''职责判断规则：仅基于已提供的真实源码证据判断，不得使用排名、相关性、目录匹配或依赖图作为修改必要性证据。
Minimal Change Principle：在满足需求且维持架构职责、封装和状态不变量的前提下选择最小必要生产修改面，而非单纯减少文件数。candidate_target 必须有自身职责、状态、行为或契约需要改变的证据；可实现、相邻或可选位置不足以证明必须修改。父层可完成且子组件契约不变时子组件为 dependency；多个方案未能证明必要性时保守标 dependency，设计选择记为未解决问题。
Responsibility Ownership：需求改变核心状态、业务不变量或状态转换时，优先修改其 owner；延续现有 action/method 封装，不因调用方可直接操作状态而排除 owner，不将 owner 行为泄漏到调用方。相邻 UI 只有自身契约或行为必须变化才是候选。
Domain Contract Change：领域字段、允许值、语义、不变量、转换规则变化时其 owner 可为 candidate_target（如新增 refunded 状态）。Existing Contract Consumption：既有类型足够表达需求时为 dependency；不得仅为别名、重复 literal、整洁、未来抽象或 Query interface 而修改类型，除非需求、工程规则、架构或代码契约证明必要。定义了相关类型不等于拥有修改义务。
Cross-layer Contract Propagation：既有类型无需改变不代表其实现无需改变。逐一检查 Remote API/Mock、cache/network、server/client fallback 等实际 Runtime Path；要求一致行为时，每条不满足新行为契约的 implementation owner 都可为候选。不得通过调用方绕过真正 owner（例如客户端过滤代替要求一致的 Mock 过滤）。反事实检查：文件不变时，它自身负责的路径是否仍符合新契约且维持职责边界，而非最终 UI 是否看起来正确。若能满足，原则上不是 candidate_target。
dependency=需要理解但原则上不修改；reference=类似或邻接实现；test=测试文件；unknown=证据不足。Requirement/TechnicalSpec 明确不修改的模块，如需理解优先 dependency。
upstream_artifacts 的 execution 表明上游已实际 Apply 且 Verification Passed；changed_files 只证明上游修改和验证，不证明当前修改必要性。当前代码事实仍以已提供源码为准，不根据文件名猜测。不得读取或使用 Benchmark Oracle/expected_files，不声称执行过修改或测试。'''


def project_role_policy(policy: str) -> str:
    # Only the reviewed exact policy may be replaced. Unknown/custom policies
    # retain all text, including formatting. This is version selection, not auth.
    if sha256(policy.encode('utf-8')).hexdigest() == KNOWN_ROLE_POLICY:
        return COMPACT_ROLE_POLICY
    return policy


def project_task_context(context: dict, scope: dict) -> dict:
    """Remove only exact duplicates with documented equivalent meaning.

    All other fields, including unknown metadata, remain intact. Do not drop
    engineering rules, technical decisions, goals, acceptance or obligations.
    """
    result = deepcopy(context)
    task = result.get('task')
    if isinstance(task, dict):
        for key in ('task_id', 'objective'):
            if key in task and key in scope and task[key] == scope[key]:
                del task[key]
        questions = task.get('investigation_questions')
        criteria = scope.get('criteria', [])
        if isinstance(questions, list) and questions == [c['question'] for c in criteria]:
            del task['investigation_questions']
    requirement = result.get('requirement')
    if isinstance(requirement, dict):
        for key in ('non_goals', 'constraints'):
            if key in requirement and key in scope and requirement[key] == scope[key]:
                del requirement[key]
    return result


def compact_schema(schema: dict) -> dict:
    """Remove generated display titles, not properties or validation keywords."""
    def visit(node):
        if not isinstance(node, dict):
            return deepcopy(node)
        out = {}
        for key, value in node.items():
            if key == 'title' and isinstance(value, str):
                continue
            if key in ('properties', '$defs', 'patternProperties') and isinstance(value, dict):
                out[key] = {name: visit(child) for name, child in value.items()}
            elif key in ('anyOf', 'allOf', 'oneOf', 'prefixItems') and isinstance(value, list):
                out[key] = [visit(child) for child in value]
            elif key in ('items', 'additionalProperties', 'not', 'if', 'then', 'else') and isinstance(value, dict):
                out[key] = visit(value)
            else:
                out[key] = deepcopy(value)
        return out
    return visit(schema)


def projection_metrics(*, original_context, projected_context, role_policy, schema, mode):
    """Unescaped component value sizes; not additive runtime-envelope bytes."""
    def size(value):
        return len(json.dumps(value, ensure_ascii=False, separators=(",", ":")).encode("utf-8"))
    compact = mode == "compact"
    after_policy = project_role_policy(role_policy) if compact else role_policy
    after_schema = compact_schema(schema) if compact else schema
    fields = ("task", "requirement", "technical_spec", "repository", "engineering_rules", "upstream_artifacts")
    spec = original_context.get("technical_spec")
    spec = spec if isinstance(spec, dict) else {}
    spec_fields = ("summary", "solution_approach", "affected_modules", "reuse_plan", "data_flow", "technical_decisions", "open_questions")
    return {
        "code": "context_projection", "context_mode": mode,
        "role_policy_compacted": after_policy != role_policy,
        "role_policy_bytes_before": len(role_policy.encode("utf-8")),
        "role_policy_bytes_after": len(after_policy.encode("utf-8")),
        "schema_value_bytes_before": size(schema), "schema_value_bytes_after": size(after_schema),
        "task_context_value_bytes_before": size(original_context),
        "task_context_value_bytes_after": size(projected_context),
        "technical_spec_field_value_bytes": {key: size(spec[key]) for key in spec_fields if key in spec},
        "technical_spec_other_field_value_bytes": sum(size(value) for key, value in spec.items() if key not in spec_fields),
        "task_field_value_bytes": {key: {
            "before": size(original_context[key]) if key in original_context else 0,
            "after": size(projected_context[key]) if key in projected_context else 0,
        } for key in fields},
    }


def observation_metadata(observations):
    """Keep tool outcomes/locators; source text is in the verified ledger.

    Never mutate observations. Only remove the two known duplicate line fields
    from registered source windows, not arbitrary nested result fields.
    """
    result = []
    for observation in observations:
        item = observation.model_dump(mode="json", exclude={"call_id", "duration_ms"}, exclude_none=True)
        if observation.success and observation.evidence_id:
            data = item.get("data")
            if isinstance(data, dict) and observation.tool_name == "retrieve_evidence":
                data = data.get("evidence")
            if isinstance(data, dict) and observation.tool_name in {"retrieve_evidence", "read_file"}:
                data.pop("lines", None)
                data.pop("numbered_lines", None)
        result.append(item)
    return result
