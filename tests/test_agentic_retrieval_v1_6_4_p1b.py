"""One bounded repair within the existing investigation Runtime; offline LLM fixtures."""
import asyncio
import json

import pytest

from test_agentic_retrieval_v1_6_1 import (
    catalog, scope, run, reply, lookup, report, Backend, FakeLLM, API, MOCK, call,
)
from agent_core.agentic_retrieval.catalog import CommittedCatalog
from agent_core.agentic_retrieval.controller import AgenticRetrievalController, default_runtime_config
from agent_core.agentic_retrieval.diagnostics import runtime_diagnostics


def events(result, name):
    return [event.data for event in result.runtime.trace if event.event == name]


def execute(catalog, scope, replies, *, config=None, **kwargs):
    llm = FakeLLM(replies)
    result = asyncio.run(AgenticRetrievalController(llm=llm, runtime_config=config).run(
        backend=Backend(catalog), scope=scope, initial_paths=(API, MOCK), **kwargs))
    return result, llm


def role(path, eid, cid, *, role_name="dependency"):
    return {"relative_path": path, "observed_role": role_name, "rationale": "source role",
            "confidence": 0.9, "criterion_ids": [cid], "citations": [
                {"evidence_id": eid, "path": path, "line": 2,
                 "quote": "return []" if path == MOCK else "listOrders = () => mockListOrders()"}]}


def assessed_report():
    data = json.loads(report(mock_id="S002"))
    data["observed_files"] = [role(API, "S001", "C01", role_name="candidate_target"),
                              role(MOCK, "S002", "C02")]
    return json.dumps(data)


def test_repair_recovers_new_evidence_and_accepts_canonical_report(catalog, scope):
    first = json.loads(report(unresolved=True))
    first["answers"][1]["claim"] = "UNTRUSTED_DRAFT_MARKER"
    result, llm = run(catalog, scope, [reply(content=json.dumps(first), tokens=100),
        reply(lookup(read_if_unique=True), tokens=200), reply(content=report(), tokens=300)])
    assert result.runtime.status == "completed", result.runtime.model_dump()
    assert result.validation_code is None and result.report is not None
    assert result.runtime.steps == result.runtime.llm_attempts == 3
    assert result.runtime.reported_tokens == 600 and result.runtime.tool_calls == 1
    assert result.runtime.candidate_output is None
    assert result.runtime.observations[0].evidence_id == "E001"
    assert {API, MOCK} == set(result.evidence_paths)
    assert json.loads(result.runtime.final_output) == result.report.model_dump(mode="json")
    repaired = json.loads(llm.requests[1].input_items[1]["content"])
    assert repaired["phase"] == "evidence_repair"
    assert repaired["repair_feedback"]["unresolved_criterion_ids"] == ["C02"]
    assert repaired["scope"] == scope.model_dump(mode="json")
    assert "UNTRUSTED_DRAFT_MARKER" not in json.dumps(llm.requests[1].input_items)
    assert llm.requests[1].tools and llm.requests[1].messages[1].content == llm.requests[1].input_items[1]["content"]
    assert len(events(result, "evidence_repair_started")) == len(events(result, "evidence_repair_accepted")) == 1
    assert events(result, "evidence_repair_started")[0]["remaining_tokens"] == 39900
    assert any(e["event"] == "evidence_repair_started" for e in runtime_diagnostics(result)["events"])


def test_repair_preserves_existing_observation_and_evidence_id(catalog, scope):
    result, llm = run(catalog, scope, [reply(lookup(read_if_unique=True), tokens=100),
        reply(content=report(unresolved=True), tokens=200), reply(content=report(), tokens=300)])
    assert result.runtime.status == "completed", result.runtime.model_dump()
    assert len(result.runtime.observations) == result.runtime.tool_calls == 1
    assert result.runtime.reported_tokens == 600
    assert events(result, "evidence_repair_started")[0]["used_tool_calls"] == 1
    assert len(llm.requests[2].input_items) == 2
    projected = json.loads(llm.requests[2].input_items[1]["content"])
    assert {w["evidence_id"] for w in projected["seed_evidence"]} == {"S001", "E001"}
    assert result.report.answers[1].citations[0].evidence_id == "E001"


def test_second_invalid_report_does_not_open_another_repair(catalog, scope):
    result, llm = run(catalog, scope, [reply(content=report(unresolved=True)), reply(content=report(unresolved=True))])
    assert result.runtime.status == "blocked" and result.runtime.reason == "final_evidence_invalid"
    assert result.validation_code == "unresolved_criteria" and result.report is None
    assert result.runtime.final_output is None and result.runtime.candidate_output
    assert len(llm.requests) == 2
    assert len(events(result, "evidence_repair_started")) == 1
    assert events(result, "evidence_repair_skipped")[0]["reason"] == "repair_limit"


@pytest.mark.parametrize("updates,tokens,reason", [
    ({"max_steps": 1}, 20, "forced_finalization"),
    ({"max_steps": 2}, 20, "step_or_tool_availability"),
    ({}, 35000, "token_budget_reserve"),
    ({"require_reported_usage": False}, None, "usage_incomplete"),
])
def test_repair_eligibility_rejects_insufficient_resources(catalog, scope, updates, tokens, reason):
    config = default_runtime_config().model_copy(update=updates)
    result, llm = run(catalog, scope, [reply(content=report(unresolved=True), tokens=tokens)], config=config)
    assert result.runtime.status == "blocked" and result.report is None
    assert len(llm.requests) == 1
    assert not events(result, "evidence_repair_started")
    assert events(result, "evidence_repair_skipped")[0]["reason"] == reason


def test_fixed_context_never_repairs(catalog, scope):
    result, llm = run(catalog, scope, [reply(content=report(unresolved=True))], mode="fixed_context")
    assert result.runtime.status == "blocked" and len(llm.requests) == 1
    assert not events(result, "evidence_repair_started")
    assert llm.requests[0].tools is None


def test_missing_required_path_never_repairs_even_without_scope_preflight(catalog, scope):
    # Build restricted catalog from the same committed fixture; no access to MOCK.
    restricted = CommittedCatalog(catalog.revision, {API: catalog.files[API]})
    result, llm = run(restricted, scope, [reply(content=report(unresolved=True))], scope_preflight=False)
    assert result.runtime.status == "blocked" and result.validation_code == "unresolved_criteria"
    assert not events(result, "evidence_repair_started") and len(llm.requests) == 1


@pytest.mark.parametrize("failure", ["identity", "coverage", "bad_quote", "bad_reference", "missing_required"])
def test_hard_validation_failure_never_repairs(catalog, scope, failure):
    data = json.loads(report(unresolved=True))
    if failure == "identity":
        data["task_id"] = "wrong"
    elif failure == "coverage":
        data["answers"].pop()
    elif failure == "bad_quote":
        data["answers"][0]["citations"][0]["quote"] = "fabricated"
    elif failure == "bad_reference":
        data["answers"][0]["citations"][0]["evidence_id"] = "S999"
    else:
        data["answers"][1] = dict(data["answers"][0], criterion_id="C02")
    result, llm = run(catalog, scope, [reply(content=json.dumps(data))])
    assert result.runtime.status == "blocked" and result.report is None
    assert not events(result, "evidence_repair_started") and len(llm.requests) == 1
    assert result.validation_code in {"report_identity_mismatch", "criterion_coverage_mismatch",
        "citation_text_mismatch", "invalid_citation", "required_evidence_missing"}


def test_missing_roles_can_be_repaired_from_existing_evidence(catalog, scope):
    result, llm = execute(catalog, scope, [reply(content=report(mock_id="S002")),
        reply(content=assessed_report())], require_roles=True)
    assert result.runtime.status == "completed" and result.validation_code is None
    assert result.runtime.tool_calls == 0 and len(llm.requests) == 2
    feedback = events(result, "evidence_repair_started")[0]
    assert feedback["validation_code"] == "missing_file_assessment"
    assert feedback["missing_role_paths"] == sorted([API, MOCK])
    assert len(result.report.observed_files) == 2


def target_gap_report():
    data = json.loads(report(unresolved=True))
    data["answers"][1]["citations"] = role(MOCK, "S002", "C02")["citations"]
    data["observed_files"] = [role(MOCK, "S002", "C02", role_name="candidate_target")]
    return data


def test_unresolved_target_can_be_repaired(catalog, scope):
    result, _ = execute(catalog, scope, [reply(content=json.dumps(target_gap_report())),
        reply(content=assessed_report())], require_roles=True)
    assert result.runtime.status == "completed" and result.validation_code is None
    feedback = events(result, "evidence_repair_started")[0]
    assert feedback["validation_code"] == "unresolved_target"
    assert feedback["unresolved_target_paths"] == [MOCK]


def test_unresolved_target_does_not_mask_later_unauthorized_role(catalog, scope):
    data = target_gap_report()
    data["observed_files"].append(role(API, "S001", "C01", role_name="candidate_target"))
    result, llm = execute(catalog, scope, [reply(content=json.dumps(data))],
        candidate_target_ceiling=frozenset({MOCK}))
    assert result.runtime.status == "blocked" and result.validation_code == "new_target_requires_approval"
    assert not events(result, "evidence_repair_started") and len(llm.requests) == 1


def test_unresolved_target_does_not_mask_later_forged_role_citation(catalog, scope):
    data = target_gap_report()
    bad = role(API, "S001", "C01")
    bad["citations"][0]["quote"] = "forged"
    data["observed_files"].append(bad)
    result, llm = execute(catalog, scope, [reply(content=json.dumps(data))])
    assert result.runtime.status == "blocked" and result.validation_code == "citation_text_mismatch"
    assert not events(result, "evidence_repair_started") and len(llm.requests) == 1


def test_duplicate_provider_call_id_still_blocked_across_repair(catalog, scope):
    result, llm = run(catalog, scope, [reply(lookup(read_if_unique=True)),
        reply(content=report(unresolved=True)), reply(lookup(read_if_unique=True))])
    assert result.runtime.status == "blocked" and result.runtime.reason == "invalid_or_duplicate_call_id"
    assert result.runtime.tool_calls == 1 and len(llm.requests) == 3
    assert len(result.runtime.observations) == 1


def test_repeated_action_limit_still_applies_across_repair(catalog, scope):
    config = default_runtime_config().model_copy(update={"max_repeated_actions": 1})
    result, llm = run(catalog, scope, [reply(lookup(read_if_unique=True)),
        reply(content=report(unresolved=True)), reply(lookup(id="different", read_if_unique=True)),
        reply(content=report(unresolved=True))], config=config)
    assert result.runtime.status == "blocked" and result.runtime.tool_calls == 1
    assert len(llm.requests) == 4 and llm.requests[-1].tools is None
    assert any(e["reason"] == "repeated_action_limit" for e in events(result, "finalization_started"))


def test_total_usage_cannot_reset_during_repair(catalog, scope):
    result, llm = run(catalog, scope, [reply(content=report(unresolved=True), tokens=100),
        reply(lookup(read_if_unique=True), tokens=40000)])
    assert result.runtime.status == "blocked" and result.runtime.reason == "token_budget_exhausted"
    assert result.runtime.reported_tokens == 40100 and result.runtime.tool_calls == 0
    assert len(llm.requests) == 2 and result.report is None


def test_repair_consumes_remaining_tool_budget_not_new_budget(catalog, scope):
    config = default_runtime_config().model_copy(update={"max_tool_calls": 2})
    result, llm = run(catalog, scope, [reply(lookup(read_if_unique=True)),
        reply(content=report(unresolved=True)), reply(call("read", "read_file", path=MOCK)),
        reply(content=report())], config=config)
    assert result.runtime.status == "completed", result.runtime.model_dump()
    assert result.runtime.tool_calls == 2 and len(result.runtime.observations) == 2
    assert llm.requests[-1].tools is None
    assert any(e["reason"] == "tool_budget_exhausted" for e in events(result, "finalization_started"))
    final = json.loads(llm.requests[-1].input_items[1]["content"])
    assert final["phase"] == "final_report_no_tools"
    assert final["repair_feedback"]["unresolved_criterion_ids"] == ["C02"]
    assert {w["evidence_id"] for w in final["seed_evidence"]} == {"S001", "E001"}


def test_unauthorized_read_during_repair_cannot_register_evidence(catalog, scope):
    result, llm = run(catalog, scope, [reply(content=report(unresolved=True)),
        reply(call("forbidden", "read_file", path="src/.env.local")),
        reply(content=report(unresolved=True))])
    assert result.runtime.status == "blocked" and result.report is None
    assert result.runtime.tool_calls == 1 and len(llm.requests) == 3
    assert not result.runtime.observations[0].success
    assert result.runtime.observations[0].evidence_id is None
    assert set(result.evidence_paths) == {API}
    assert "src/.env.local" not in result.admitted_paths


def test_evidence_ids_and_read_coverage_survive_repair(catalog, scope):
    # First locate, then read only line 1. After repair read line 2, which
    # must obtain E002, not overwrite E001 or duplicate S001.
    config = default_runtime_config().model_copy(update={"max_steps": 5})
    result, llm = run(catalog, scope, [reply(lookup()),
        reply(call("partial", "read_file", path=MOCK, start_line=1, end_line=1)),
        reply(content=report(unresolved=True)),
        reply(call("remaining", "read_file", path=MOCK, start_line=2, end_line=3)),
        reply(content=report(mock_id="E002"))], config=config)
    assert result.runtime.status == "completed", result.runtime.model_dump()
    assert result.runtime.tool_calls == 3 and result.runtime.steps == 5
    assert [o.evidence_id for o in result.runtime.observations] == [None, "E001", "E002"]
    assert result.report.answers[1].citations[0].evidence_id == "E002"
    final = json.loads(llm.requests[-1].input_items[1]["content"])
    assert {w["evidence_id"] for w in final["seed_evidence"]} == {"S001", "E001", "E002"}
