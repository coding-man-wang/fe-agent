"""Content-free byte attribution for the exact runtime input envelope.

Byte counts are not tokenizer measurements. Provider usage is separate.
"""
import json


def _bytes(value):
    return len(json.dumps(value, ensure_ascii=False, separators=(',', ':')).encode('utf-8'))


def context_budget_attribution(items, schemas):
    """Partition serialized bytes without persisting payload text or dynamic keys.

    For a JSON user message, account for each known field's encoded content,
    including the extra escaping imposed by the outer JSON string. All remaining
    structural bytes belong to other_payload. Non-JSON input remains intact.
    """
    counts = dict.fromkeys(('system_prompt', 'scope', 'task_context',
                           'seed_evidence', 'tool_schema', 'history', 'other_payload'), 0)
    total = _bytes({'input': items, 'tools': schemas})
    counts['tool_schema'] = _bytes(schemas)
    for index, item in enumerate(items):
        if index == 0 and item.get('role') == 'system':
            counts['system_prompt'] += _bytes(item)
        elif index == 1 and item.get('role') == 'user':
            content = item.get('content')
            if isinstance(content, str):
                try:
                    payload = json.loads(content)
                except (ValueError, TypeError):
                    continue
                # Only attribute canonical payloads. For formatted JSON, preserve
                # exact accounting by leaving the user item in other_payload.
                if isinstance(payload, dict) and content == json.dumps(payload, ensure_ascii=False, separators=(',', ':')):
                    for name in ('scope', 'task_context', 'seed_evidence'):
                        if name in payload:
                            inner = json.dumps(payload[name], ensure_ascii=False, separators=(',', ':'))
                            counts[name] += _bytes(inner) - 2  # outer string quotes
        else:
            counts['history'] += _bytes(item)
    counts['other_payload'] = total - sum(counts.values())
    return {'total_bytes': total, 'component_bytes': counts}
