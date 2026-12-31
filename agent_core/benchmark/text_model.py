from __future__ import annotations

import json
import logging

from agent_core.llm.base import LLM
from agent_core.llm.model import ChatRequest, Message

logger = logging.getLogger(__name__)


class BenchmarkTextModelError(ValueError):
    """A provider response could not satisfy the text-model JSON contract."""

    def __init__(self, message: str, *, code: str = "invalid_json", retryable: bool = True):
        super().__init__(message)
        self.code = code
        self.retryable = retryable


def _unique_object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise BenchmarkTextModelError("LLM JSON 包含重复字段", code="duplicate_key")
        result[key] = value
    return result


def _reject_constant(_value):
    raise BenchmarkTextModelError("LLM JSON 包含非有限数值", code="non_finite_number")


def _load_json(value: str):
    return json.loads(value, object_pairs_hook=_unique_object, parse_constant=_reject_constant)


def extract_json_object(text: str) -> str:
    """Normalize common provider formatting without weakening downstream schemas."""
    if not isinstance(text, str) or not text.strip():
        raise BenchmarkTextModelError("LLM 返回空正文", code="empty_content")
    value = text.strip()
    if value.startswith("```"):
        lines = value.splitlines()
        if lines and lines[0].strip().startswith("```"):
            lines = lines[1:]
        if lines and lines[-1].strip() == "```":
            lines = lines[:-1]
        value = "\n".join(lines).strip()

    try:
        parsed = _load_json(value)
    except json.JSONDecodeError:
        # Retain legacy support for a single object surrounded by prose. Do not
        # salvage a nested object from an array or a malformed top-level object.
        start = value.find("{")
        end = value.rfind("}")
        if start < 0 or end <= start:
            raise BenchmarkTextModelError(
                "LLM 返回内容中找不到 JSON object", code="missing_object"
            ) from None
        if value.startswith("["):
            raise BenchmarkTextModelError("LLM 返回内容不是合法 JSON object") from None
        # An array in surrounding prose is not a JSON object either.
        if value[:start].rstrip().endswith("[") or value[end + 1:].lstrip().startswith("]"):
            raise BenchmarkTextModelError("LLM JSON 顶层必须是 object", code="non_object") from None
        try:
            parsed = _load_json(value[start : end + 1])
        except json.JSONDecodeError:
            raise BenchmarkTextModelError("LLM 返回内容不是合法 JSON object") from None
    if not isinstance(parsed, dict):
        raise BenchmarkTextModelError("LLM JSON 顶层必须是 object", code="non_object")
    try:
        return json.dumps(parsed, ensure_ascii=False, allow_nan=False)
    except ValueError:
        raise BenchmarkTextModelError("LLM JSON 包含非有限数值", code="non_finite_number") from None


def _response_diagnostics(response) -> str:
    """Only bounded metadata; never include the prompt, response body or secret."""
    status = getattr(response, "response_status", None)
    reason = getattr(response, "incomplete_reason", None)
    known_status = {"completed", "incomplete", "failed", "cancelled", "queued", "in_progress"}
    known_reason = {"max_output_tokens", "content_filter"}
    status_label = status if isinstance(status, str) and status in known_status else "unspecified" if status is None else "other"
    reason_label = reason if isinstance(reason, str) and reason in known_reason else "unspecified" if reason is None else "other"
    content = getattr(response, "content", None)
    fields = [f"response_status={status_label}", f"incomplete_reason={reason_label}",
              f"content_chars={len(content) if isinstance(content, str) else 0}"]
    for field in ("completion_tokens", "reasoning_tokens"):
        count = getattr(response, field, None)
        fields.append(f"{field}={count if type(count) is int and count >= 0 else 'unknown'}")
    return "; ".join(fields)


def _extract_response(response) -> str:
    status = getattr(response, "response_status", None)
    reason = getattr(response, "incomplete_reason", None)
    if reason == "content_filter":
        raise BenchmarkTextModelError("LLM 响应受内容过滤限制", code="content_filter", retryable=False)
    if status == "incomplete" or reason == "max_output_tokens":
        raise BenchmarkTextModelError(
            "LLM 响应未完成", code="incomplete_response",
            retryable=reason in (None, "max_output_tokens"),
        )
    if status is not None and status != "completed":
        raise BenchmarkTextModelError("LLM 响应状态非 completed", code="non_completed_response", retryable=False)
    if getattr(response, "tool_calls", None):
        raise BenchmarkTextModelError("TextModel 收到非预期 tool call", code="unexpected_tool_call", retryable=False)
    return extract_json_object(getattr(response, "content", None))


class LLMTextModelAdapter:
    """Adapt generic LLM.chat to JSON-only TextModel.complete.

    Format retry is independent of transport retry. Repeat the same messages at
    most once; never feed back invalid provider text or mutate the context hash.
    Calls still pass through the existing MeteredLLM and Harness provider gate.
    Schema/evidence validation remains the consumer's responsibility.
    """

    def __init__(self, *, llm: LLM, max_format_retries: int = 1) -> None:
        if type(max_format_retries) is not int or max_format_retries not in (0, 1):
            raise ValueError("max_format_retries must be 0 or 1")
        self.llm = llm
        self.max_format_retries = max_format_retries

    async def complete(self, *, system_message: str, user_message: str) -> str:
        failures: list[str] = []
        max_attempts = 1 + self.max_format_retries
        for attempt in range(1, max_attempts + 1):
            # Build an identical request on each attempt. Do not catch provider,
            # cancellation, timeout or Harness errors as format errors.
            response = await self.llm.chat(
                ChatRequest(
                    messages=[
                        Message(role="system", content=system_message),
                        Message(role="user", content=user_message),
                    ],
                    tool_choice="none",
                )
            )
            try:
                return _extract_response(response)
            except BenchmarkTextModelError as exc:
                detail = f"attempt={attempt}; code={exc.code}; {_response_diagnostics(response)}"
                failures.append(detail)
                if not exc.retryable or attempt == max_attempts:
                    raise BenchmarkTextModelError(
                        f"{exc}; JSON output contract failed ({' | '.join(failures)})",
                        code=exc.code, retryable=False,
                    ) from None
                logger.warning("TextModel JSON format retry: %s", detail)
        raise AssertionError("unreachable format retry state")
