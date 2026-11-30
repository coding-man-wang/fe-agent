"""Project only bounded runtime metadata, never provider history or source text."""
import json

from agent_core.runtime.read_feedback import ReadFailureCode

_TOOL_ERRORS = frozenset({"tool_not_allowed", "arguments_too_large", "invalid_arguments",
                          "tool_reported_failure", "tool_output_too_large", "tool_timeout",
                          "tool_execution_failed", *(code.value for code in ReadFailureCode)})

_FIELDS = {
    'llm_started': ('input_bytes', 'estimated_input_tokens', 'finalization_reserve_tokens', 'remaining_tokens', 'max_output_tokens', 'phase', 'context_budget', 'reasoning_effort', 'estimation_mode', 'observed_token_byte_ratio', 'effective_estimation_mode', 'estimated_token_byte_ratio', 'exploration_estimate', 'exploration_output_reserve', 'minimum_exploration_output', 'adaptive_exploration_output', 'history_mode', 'finalization_output_reserve', 'finalization_output_ceiling', 'finalization_output_expanded'),
    'runtime_error': ('error_type', 'status_code'),
    'history_projection': ('before_bytes', 'after_bytes', 'applied'),
    'llm_completed': ('reported_tokens', 'prompt_tokens', 'completion_tokens', 'reasoning_tokens', 'response_status', 'incomplete_reason', 'tool_call_count'),
    'finalization_started': ('reason', 'projected_input_bytes', 'history_input_bytes'),
    'final_validation_failed': ('validation_code', 'error_type', 'gate_details', 'repair_feedback'),
    'budget_preflight_blocked': ('remaining_tokens', 'estimated_input_tokens'),
    'exploration_draft_truncated': (),
    'evidence_repair_started': ('validation_code', 'unresolved_criterion_ids', 'missing_role_paths', 'unresolved_target_paths', 'remaining_tokens', 'used_tool_calls', 'remaining_steps'),
    'evidence_repair_skipped': ('reason', 'validation_code'),
    'evidence_repair_accepted': (),
    'unvalidated_role_diagnostics': ('relationships',),
    'contract_repair_skipped': ('reason',),
    'contract_repair_started': ('remaining_tokens', 'estimated_input_tokens', 'max_output_tokens', 'input_bytes'),
    'contract_repair_completed': ('reported_tokens', 'prompt_tokens', 'completion_tokens', 'reasoning_tokens', 'response_status', 'incomplete_reason', 'tool_call_count'),
    'contract_repair_rejected': ('reason', 'validation_code'),
    'contract_repair_accepted': (),
}


def runtime_diagnostics(result):
    criteria = [{'criterion_id': c.criterion_id, 'question': c.question} for c in result.scope.criteria]
    ids = {c['criterion_id'] for c in criteria}
    events = []
    for event in getattr(result.runtime, "trace", ()):
        if event.event == "tool_result":
            # Export only bounded, host-defined values; never raw call IDs,
            # arbitrary tool names, arguments, paths or tool output.
            data = event.data
            if type(data.get("success")) is not bool:
                continue
            tool = data.get("tool")
            error = data.get("error_code")
            events.append({"step": event.step, "event": "tool_result", "data": {
                "tool": tool if isinstance(tool, str) and tool in {"read_file", "retrieve_evidence"} else "unknown",
                "success": data["success"],
                "error_code": error if error is None or isinstance(error, str) and error in _TOOL_ERRORS else "other",
            }})
        elif event.event in _FIELDS:
            events.append({'step': event.step, 'event': event.event,
                           'data': {k: event.data[k] for k in _FIELDS[event.event] if k in event.data}})
    states = []
    raw = getattr(result.runtime, "candidate_output", None)
    if isinstance(raw, str) and raw and len(raw) <= 200_000:
        try:
            value = json.loads(raw)
            for answer in value.get('answers', [])[:len(ids)]:
                if isinstance(answer, dict) and isinstance(answer.get('criterion_id'), str) and answer.get('criterion_id') in ids and answer.get('status') in ('resolved', 'unresolved'):
                    states.append({'criterion_id': answer['criterion_id'], 'status': answer['status']})
        except (ValueError, TypeError, AttributeError):
            pass
    return {'criteria': criteria, 'events': events, 'unvalidated_draft_states': states,
            'validation_code': result.validation_code}
