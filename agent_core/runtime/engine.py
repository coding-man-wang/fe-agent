import asyncio
import json
from collections import Counter
from collections.abc import Callable
from time import perf_counter
from uuid import uuid4

from agent_core.agent.retry import RetryPolicy, retry_async
from agent_core.llm.base import LLM
from agent_core.llm.model import ChatRequest, Message
from .dispatcher import ToolDispatcher
from .model import RuntimeConfig, RuntimeEvent, RuntimeResult, Observation
from .protocol import function_output, replay_items

FinalValidator = Callable[[str, list[Observation]], None]


class AgentRuntime:
    def __init__(
        self,
        *,
        llm: LLM,
        dispatcher: ToolDispatcher,
        config: RuntimeConfig,
        final_validator: FinalValidator | None = None,
        finalize_when: Callable[[tuple[Observation, ...]], str | None] | None = None,
        finalization_message: str | None = None,
        final_repair_message: Callable[[Exception, list[Observation]], str | None] | None = None,
    ):
        if dispatcher.config != config:
            raise ValueError("dispatcher and runtime must share the same policy")
        self.llm = llm
        self.dispatcher = dispatcher
        self.config = config
        self.final_validator = final_validator
        self.finalize_when = finalize_when
        self.finalization_message = finalization_message
        self.final_repair_message = final_repair_message

    async def run(self, *, system_prompt: str, user_input: str) -> RuntimeResult:
        config = self.config
        started = perf_counter()
        result = RuntimeResult(
            run_id=str(uuid4()), status="blocked", reason="not_started"
        )
        items = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_input},
        ]
        seen_ids: set[str] = set()
        actions: Counter[str] = Counter()
        evidence_sequence = 0
        repair_pending: str | None = None
        repair_attempted = False

        def trace(event: str, **data):
            result.trace.append(RuntimeEvent(step=result.steps, event=event, data=data))

        def finish(status, reason, output=None):
            result.status, result.reason, result.final_output = status, reason, output
            result.duration_ms = round((perf_counter() - started) * 1000, 2)
            trace("run_finished", status=status, reason=reason)
            return result

        trace("run_started")
        try:
            async with asyncio.timeout(config.timeout_seconds):
                schemas = self.dispatcher.schemas()
                for step in range(1, config.max_steps + 1):
                    if result.reported_tokens >= config.max_total_tokens:
                        return finish("blocked", "token_budget_exhausted")

                    # ==================================
                    # Finalization Policy
                    # ==================================

                    # v1.6 optional convergence policy; default v1.5 behavior is unchanged.
                    policy_final_reason = (
                        self.finalize_when(tuple(result.observations))
                        if self.finalize_when is not None else None
                    )
                    force_final = repair_pending is not None or bool(policy_final_reason) or (
                        config.force_finalization and (
                            step == config.max_steps
                            or result.tool_calls >= config.max_tool_calls
                        )
                    )

                    request_items = items

                    if force_final:
                        request_items = [
                            *items,
                            {
                                "role": "user",
                                "content": repair_pending or self.finalization_message or (
                                    "系统调查预算已经耗尽。"
                                    "现在进入最终报告阶段。"
                                    "不得再调用工具。"
                                    "仅基于已有成功读取的代码证据，"
                                    "输出符合 Schema 的 JSON 调查报告。"
                                    "无法确认的必要证据写入 "
                                    "unresolved_questions。"
                                ),
                            },
                        ]

                    tool_choice = (
                        "none"
                        if force_final and schemas
                        else "auto" if schemas else None
                    )

                    size = len(
                        json.dumps(
                            {
                                "input": request_items,
                                "tools": schemas,
                                "tool_choice": tool_choice,
                            },
                            ensure_ascii=False,
                        ).encode()
                    )
                    if size > config.max_input_bytes:
                        return finish("blocked", "input_budget_exhausted")
                    remaining = config.max_total_tokens - result.reported_tokens
                    if remaining < 16:
                        return finish("blocked", "token_budget_exhausted")
                    result.steps = step

                    if force_final:
                        trace(
                            "finalization_started",
                            reason=("final_report_repair" if repair_pending is not None else policy_final_reason) or (
                                "tool_budget_exhausted"
                                if result.tool_calls >= config.max_tool_calls
                                else "last_model_step"
                            ),
                        )

                    trace("llm_started", input_bytes=size)
                    request = ChatRequest(
                        messages=[
                            Message(
                                role="system",
                                content=system_prompt,
                            ),
                            Message(
                                role="user",
                                content=user_input,
                            ),
                        ],
                        input_items=request_items,
                        tools=schemas or None,
                        tool_choice=tool_choice,
                        max_output_tokens=min(
                            config.max_output_tokens,
                            remaining,
                        ),
                        replay_reasoning=config.replay_reasoning,
                    )

                    async def call_model():
                        result.llm_attempts += 1
                        if repair_pending is not None:
                            trace("final_repair_started")
                        return await self.llm.chat(request)

                    def on_retry(number, delay, error):
                        # A failed request can still be billed; usage is incomplete.
                        result.usage_complete = False
                        trace(
                            "llm_retry",
                            number=number,
                            delay=delay,
                            error_type=type(error).__name__,
                        )

                    response = await retry_async(
                        call_model,
                        RetryPolicy(
                            max_retries=config.max_llm_retries,
                            initial_delay=0.25,
                            max_delay=1.0,
                        ),
                        on_retry,
                    )
                    usage = response.total_tokens
                    if (
                        usage is None
                        and response.prompt_tokens is not None
                        and response.completion_tokens is not None
                    ):
                        usage = response.prompt_tokens + response.completion_tokens
                    if usage is None:
                        result.usage_complete = False
                    else:
                        result.reported_tokens += usage
                    trace(
                        "llm_completed",
                        reported_tokens=usage,
                        tool_call_count=len(response.tool_calls),
                    )
                    if usage is None and config.require_reported_usage:
                        return finish("blocked", "token_usage_unavailable")
                    if result.reported_tokens > config.max_total_tokens:
                        return finish("blocked", "token_budget_exhausted")
                    if response.response_status not in (None, "completed"):
                        return finish("blocked", "incomplete_model_response")
                    calls = response.tool_calls

                    if force_final and calls:
                        trace(
                            "finalization_violation",
                            tool_call_count=len(calls),
                        )

                        return finish(
                            "blocked",
                            "tool_calls_during_finalization",
                        )

                    if not calls:
                        if not response.content.strip():
                            return finish("blocked", "empty_final_output")
                        if self.final_validator is not None:
                            try:

                                self.final_validator(
                                    response.content,
                                    result.observations,
                                )

                            except Exception as exc:

                                # 保留未通过验收的模型候选输出。
                                # 仅供诊断、审计以及后续修复使用。
                                result.candidate_output = response.content

                                trace(
                                    "final_validation_failed",
                                    validation_code=getattr(
                                        exc,
                                        "code",
                                        "unknown_validation_error",
                                    ),
                                    error_type=type(exc).__name__,
                                )

                                if (
                                    self.final_repair_message is not None
                                    and not repair_attempted
                                    and step < config.max_steps
                                    and result.reported_tokens < config.max_total_tokens
                                ):
                                    message = self.final_repair_message(exc, result.observations)
                                    if message:
                                        repair_attempted = True
                                        repair_pending = message
                                        trace("final_repair_scheduled")
                                        # Keep original observations; correction uses the same
                                        # budgeted runtime, and tools are disabled on the next turn.
                                        items.append({"role": "assistant", "content": response.content})
                                        continue
                                return finish(
                                    "blocked",
                                    "final_evidence_invalid",
                                )
                        result.candidate_output = None
                        return finish("completed", "model_finished", response.content)
                    # Reserve an additional turn for consuming observations.
                    if step == config.max_steps:
                        return finish("blocked", "step_budget_exhausted")
                    if result.reported_tokens >= config.max_total_tokens:
                        return finish("blocked", "token_budget_exhausted")
                    if result.tool_calls + len(calls) > config.max_tool_calls:
                        return finish("blocked", "tool_budget_exhausted")
                    ids = [c.id for c in calls]
                    if (
                        any(not i or len(i) > 256 for i in ids)
                        or len(set(ids)) != len(ids)
                        or seen_ids.intersection(ids)
                    ):
                        return finish("blocked", "invalid_or_duplicate_call_id")
                    keys = [
                        json.dumps(
                            [c.name, c.arguments], sort_keys=True, ensure_ascii=False
                        )
                        for c in calls
                    ]
                    next_actions = actions + Counter(keys)
                    if any(
                        n > config.max_repeated_actions for n in next_actions.values()
                    ):
                        return finish("blocked", "repeated_action_limit")
                    try:
                        replay = replay_items(response)
                    except (ValueError, TypeError, KeyError):
                        return finish("blocked", "invalid_tool_protocol")
                    if (
                        len(json.dumps([*items, *replay], ensure_ascii=False).encode())
                        > config.max_input_bytes
                    ):
                        return finish("blocked", "input_budget_exhausted")
                    items.extend(replay)
                    seen_ids.update(ids)
                    actions = next_actions
                    result.tool_calls += len(calls)
                    # ==================================
                    # Tool Batch Execution
                    # ==================================

                    observations = await self.dispatcher.execute_batch(calls)

                    # ==================================
                    # Evidence Identity
                    # ==================================

                    for observation in observations:

                        if (
                            config.compact_evidence
                            and observation.success
                            and observation.tool_name == "read_file"
                        ):
                            evidence_sequence += 1

                            observation.evidence_id = f"E{evidence_sequence:03d}"

                    # ==================================
                    # Observation Recording
                    # ==================================

                    result.observations.extend(observations)

                    # ==================================
                    # Observation Feedback
                    # ==================================

                    for observation in observations:
                        trace(
                            "tool_result",
                            call_id=observation.call_id,
                            evidence_id=observation.evidence_id,
                            tool=observation.tool_name,
                            success=observation.success,
                            error_code=observation.error_code,
                            duration_ms=observation.duration_ms,
                        )

                        output = observation.output()

                        items.append(
                            function_output(
                                observation.call_id,
                                output,
                            )
                        )
                return finish("blocked", "step_budget_exhausted")
        except TimeoutError:
            return finish("blocked", "run_timeout")
        except Exception as exc:
            trace("runtime_error", error_type=type(exc).__name__)
            return finish("failed", "runtime_error")
