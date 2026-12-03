"""P2e shadow-only necessity experiment. No oracle, authority or role rewriting.

The existing rationale string carries a small structured contract, so the
accepted report and original CompletionGate remain authoritative and unchanged.
"""
from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass
from hashlib import sha256
import json
from time import perf_counter
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, StringConstraints, ValidationError

from .catalog import safe_path
from .context_projection import project_role_policy

ShortText = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=240)]
BehaviorId = Annotated[str, StringConstraints(pattern=r"^[AG][0-9]{2,4}$")]


class NecessityAssessment(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, strict=True)
    ownership: Literal["owner", "supporting", "unknown"]
    current: ShortText
    behavior_ids: list[BehaviorId] = Field(min_length=1, max_length=8)
    gap: ShortText
    unchanged: ShortText
    decision: Literal["modify", "reuse", "unresolved"]
    scope: Literal["in_scope", "protected", "uncertain"]


def _digest(value):
    return sha256(json.dumps(value, ensure_ascii=False, sort_keys=True,
                             separators=(",", ":"), allow_nan=False).encode("utf-8")).hexdigest()


def behavior_catalog(context):
    """Only existing runtime requirement goals/acceptance, never case expectation."""
    requirement = context.get("requirement", {})
    out = {}
    for prefix, key in (("A", "acceptance_criteria"), ("G", "goals")):
        values = requirement.get(key, [])
        if not isinstance(values, (list, tuple)) or len(values) > 100:
            raise ValueError("necessity_invalid_behavior_catalog")
        for index, value in enumerate(values, 1):
            if not isinstance(value, str) or not value.strip():
                raise ValueError("necessity_invalid_behavior_catalog")
            out[f"{prefix}{index:02d}"] = value
    if not out:
        raise ValueError("necessity_behavior_catalog_empty")
    return out


@dataclass(frozen=True)
class NecessityPolicy:
    mode: Literal["0", "1", "compare"] = "0"
    protected_paths: tuple[str, ...] = ()

    def __post_init__(self):
        if self.mode not in {"0", "1", "compare"}:
            raise ValueError("FE_AGENT_V16_NECESSITY must be 0, 1 or compare")
        if (len(self.protected_paths) > 50 or len(set(self.protected_paths)) != len(self.protected_paths)
                or any(not safe_path(p) for p in self.protected_paths)):
            raise ValueError("invalid necessity protected path/prefix")
        if self.mode == "0" and self.protected_paths:
            raise ValueError("necessity protected paths require enabled policy")

    @property
    def enabled(self):
        return self.mode != "0"

    @classmethod
    def from_env(cls, env):
        return cls(env.get("FE_AGENT_V16_NECESSITY", "0").strip(),
                   tuple(p.strip().rstrip("/") for p in env.get(
                       "FE_AGENT_V16_NECESSITY_PROTECTED_PATHS", "").split(";") if p.strip()))

    def validate_mode(self, *, mode, artifact_pair, shadow_surface, ablation, frozen=False,
                      semantic=False):
        if self.enabled and (mode != "shadow" or not artifact_pair or not shadow_surface
                             or ablation is not None or frozen or semantic):
            raise ValueError("necessity requires lexical-only shadow, artifact pair and surface shadow; no ablation/frozen capture")

    def protected(self, path):
        # Case-fold conservatively on Windows; match segments, not substrings.
        path = path.casefold()
        return any(path == p.casefold() or path.startswith(p.casefold() + "/")
                   for p in self.protected_paths)

    def treatment(self, role_policy, context, *, context_mode):
        behaviors = behavior_catalog(context)
        # Compact before appending; preserve exact known-policy projection and
        # unknown/custom rules verbatim. Controller's second projection is a no-op.
        base = project_role_policy(role_policy) if context_mode == "compact" else role_policy
        extra = '''
P2e Modification Necessity（修改必要性）规则：调查不仅回答当前事实，还要对照目标行为判断现有实现是否缺少能力。
1. 对已评估的每个非 test 文件（包含 dependency/reference/unknown），rationale 必须是一个 JSON 对象序列化后的字符串，不能是 Markdown。字段固定：ownership(owner/supporting/unknown), current(当前源码能力), behavior_ids(引用 necessity_behavior_catalog 的 A/G ID), gap(现有能力与目标行为的缺口；若无则说明原因), unchanged(文件不变是否仍能满足目标且保持职责边界), decision(modify/reuse/unresolved), scope(in_scope/protected/uncertain)。每个文本字段最多240字，ID最多8个。
2. modify 只能对应 candidate_target，必须是职责 owner、in_scope，且自身证据表明确有缺口。现有字段/类型/方法存在不等于目标行为已经实现；检查状态转换、事件入口、调用链、实际契约与默认值。不能因为调用者可绕过 owner 就降级真正 owner。不要以相关性、文件名、Baseline 结果或文件数量作为判断依据。
3. reuse 对应 dependency/reference：在不修改自身且不破坏职责边界时可以满足需求，或自身仅提供可复用能力；说明具体理由。即便 owner 已完整满足目标，也应 reuse。unresolved 对应 unknown：无法判断是否需改时明确证据缺口，不能猜测。禁止为了通过检查而将 unknown 强行改成 modify/reuse。
4. non_goals、constraints、工程规则及 necessity_protected_paths 中明确禁止修改的文件不得判为 candidate_target；protected/uncertain 不得 modify。测试角色沿用旧规则，但不能把受保护路径判为 test。路径保护不能等价于读取禁止。只使用原有真实引用、已解决 criterion；引用必须支撑自身职责和当前能力。不得引入 Oracle 或额外写权限。
5. 最终仍返回原 JSON Schema；只改变非 test rationale 的内部格式，不增加 schema 字段。简洁回答，先判断每项职责与目标行为，再决定角色。即使没有任何生产文件需要改，也允许零 candidate_target，必须以实际证据为依据。
'''.strip()
        payload = deepcopy(context)
        payload["necessity_behavior_catalog"] = behaviors
        payload["necessity_protected_paths"] = list(self.protected_paths)
        return base + "\n\n" + extra, payload, behaviors


def _unique_object(pairs):
    obj = {}
    for key, value in pairs:
        if key in obj:
            raise ValueError("duplicate necessity key")
        obj[key] = value
    return obj


def review_report(report, *, behaviors, policy):
    """Validate an *already accepted* report. Structure/provenance, not entailment.

    No model role changes. Block the treatment artifact on unresolved or invalid
    necessity reasoning rather than silently passing the old candidate through.
    """
    assessments, issues = [], []
    for item in report.observed_files:
        path, role = item.relative_path, item.observed_role
        if policy.protected(path) and role in {"candidate_target", "test"}:
            issues.append({"path": path, "code": "protected_write_role"})
        if role == "test":
            continue
        try:
            value = json.loads(item.rationale, object_pairs_hook=_unique_object)
            entry = NecessityAssessment.model_validate(value)
        except (ValueError, TypeError, ValidationError):
            issues.append({"path": path, "code": "invalid_necessity_contract"})
            continue
        if len(set(entry.behavior_ids)) != len(entry.behavior_ids) or not set(entry.behavior_ids) <= behaviors.keys():
            issues.append({"path": path, "code": "invalid_behavior_ids"})
        expected = {"modify": {"candidate_target"}, "reuse": {"dependency", "reference"},
                    "unresolved": {"unknown"}}[entry.decision]
        if role not in expected:
            issues.append({"path": path, "code": "necessity_role_mismatch"})
        if entry.decision == "modify" and (entry.ownership != "owner" or entry.scope != "in_scope"):
            issues.append({"path": path, "code": "necessity_owner_or_scope_mismatch"})
        if entry.decision == "reuse" and (entry.ownership == "unknown" or entry.scope == "uncertain"):
            issues.append({"path": path, "code": "necessity_reuse_uncertain"})
        if policy.protected(path) and entry.scope != "protected":
            issues.append({"path": path, "code": "necessity_protection_mismatch"})
        if entry.decision == "unresolved":
            issues.append({"path": path, "code": "necessity_unresolved"})
        assessments.append({"path": path, "role": role, "confidence": item.confidence,
                            **entry.model_dump(mode="json"), "criterion_ids": list(item.criterion_ids),
                            "citations": [{"evidence_id": c.evidence_id, "line": c.line,
                                           "end_line": c.end_line or c.line} for c in item.citations]})
    return {"status": "passed" if not issues else "blocked", "issues": issues,
            "assessments": assessments, "semantic_correctness_verified": False,
            "write_authorization_granted": False}


def _summary(result, report, elapsed):
    r = result.runtime
    return {"run_id": r.run_id, "runtime_status": r.status, "reason": r.reason,
            "validation_code": result.validation_code, "artifact_ready": report is not None,
            "reported_tokens": r.reported_tokens, "usage_complete": r.usage_complete,
            "elapsed_ms": round(elapsed * 1000, 2), "steps": r.steps, "tool_calls": r.tool_calls,
            "initial_paths": list(result.initial_paths), "evidence_paths": list(result.evidence_paths),
            "roles": {f.relative_path: f.observed_role for f in report.observed_files} if report is not None else None,
            "candidate_targets": sorted(f.relative_path for f in report.observed_files
                                        if f.observed_role == "candidate_target") if report is not None else None,
            "accepted_report_sha256": _digest(report.model_dump(mode="json")) if report is not None else None}


async def run_experiment(*, policy, role_policy, context, context_mode, run_variant,
                         accept_report, check_revision, input_sha256):
    """Same-input A/B at Investigation boundary. Only B can reach ShadowSurface.

    run_variant builds a fresh backend/controller for each arm; accept_report
    invokes original readiness. Neither control result nor a failed B is published.
    """
    if not policy.enabled:
        raise ValueError("necessity experiment disabled")
    treatment_policy, treatment_context, behaviors = policy.treatment(role_policy, context, context_mode=context_mode)
    control = None
    if policy.mode == "compare":
        started = perf_counter()
        check_revision()
        try:
            a = await run_variant(role_policy, deepcopy(context))
            ra = accept_report(a)
            control = _summary(a, ra, perf_counter() - started)
        except Exception as exc:
            control = {"artifact_ready": False, "error_type": type(exc).__name__,
                       "elapsed_ms": round((perf_counter() - started) * 1000, 2),
                       "roles": None, "candidate_targets": None}
        # Revision failure must never be swallowed by the control exception path.
        check_revision()
    started = perf_counter()
    check_revision()
    b = await run_variant(treatment_policy, treatment_context)
    check_revision()
    rb = accept_report(b)
    summary = _summary(b, rb, perf_counter() - started)
    review = (review_report(rb, behaviors=behaviors, policy=policy) if rb is not None else
              {"status": "upstream_not_ready", "issues": [], "assessments": [],
               "semantic_correctness_verified": False, "write_authorization_granted": False})
    accepted = rb if review["status"] == "passed" else None
    summary["original_readiness_passed"] = rb is not None
    summary["original_report_sha256"] = summary["accepted_report_sha256"]
    summary["artifact_ready"] = accepted is not None
    # Do not confuse blocked output with a valid empty target set.
    if accepted is None:
        summary["accepted_report_sha256"] = None
        summary["roles"] = None
        summary["candidate_targets"] = None
    comparable = bool(control and control["artifact_ready"] and summary["artifact_ready"])
    diff = None
    if comparable:
        before, after = set(control["candidate_targets"]), set(summary["candidate_targets"])
        diff = {"added": sorted(after - before), "removed": sorted(before - after), "shared": sorted(before & after)}
    audit = {"code": "necessity_experiment", "schema_version": 1, "mode": policy.mode,
             "input_sha256": input_sha256, "behavior_catalog_sha256": _digest(behaviors),
             "protected_paths": list(policy.protected_paths), "control": control, "treatment": summary,
             "review": review, "comparable": comparable, "target_diff": diff,
             "scope": "investigation_only", "consumed_artifact": "baseline",
             "semantic_correctness_verified": False, "write_authorization_granted": False}
    return b, accepted, audit
