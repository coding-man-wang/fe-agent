"""Offline P2e A/B evaluator; never imported by the runtime or model prompt."""
from __future__ import annotations

from math import isfinite

from .agentic_quality_evaluator import (
    evaluate, evidence_metrics, hexid, metrics, paths, require,
)

ROLES = {"candidate_target", "dependency", "reference", "test", "unknown"}


def _validate_arm(arm, label):
    require(isinstance(arm, dict) and type(arm.get("artifact_ready")) is bool, f"{label}: invalid arm")
    if not arm["artifact_ready"]:
        require(arm.get("roles") is None and arm.get("candidate_targets") is None,
                f"{label}: blocked arm must not contain predictions")
        return
    require(arm.get("runtime_status") == "completed" and arm.get("validation_code") is None,
            f"{label}: ready arm did not complete runtime")
    require(isinstance(arm.get("run_id"), str) and bool(arm["run_id"]), f"{label}: missing run id")
    hexid(arm.get("accepted_report_sha256"), 64, f"{label} report digest")
    roles = arm.get("roles")
    require(isinstance(roles, dict) and all(v in ROLES for v in roles.values()), f"{label}: invalid roles")
    evidence = paths(arm["evidence_paths"], f"{label} evidence")
    require(paths(list(roles), f"{label} role paths") <= evidence, f"{label}: role outside evidence")
    require(paths(arm["candidate_targets"], f"{label} targets") == {p for p, v in roles.items() if v == "candidate_target"},
            f"{label}: inconsistent target projection")


def _cost(arms):
    tokens = [a.get("reported_tokens") for a in arms]
    elapsed = [a.get("elapsed_ms") for a in arms]
    valid = lambda x: type(x) in (int, float) and isfinite(x) and x >= 0
    return {"known_tokens": sum(t for t in tokens if valid(t)),
            "token_usage_complete": bool(arms) and all(valid(t) and a.get("usage_complete") is True for t,a in zip(tokens,arms)),
            "known_elapsed_ms": round(sum(t for t in elapsed if valid(t)), 2),
            "elapsed_complete": bool(arms) and all(valid(t) for t in elapsed),
            "arm_count": len(arms)}


def evaluate_necessity(rows, oracle, *, expected_inventory=None):
    """P2c evaluates B's downstream surfaces; compare A/B investigation only."""
    quality = evaluate(rows, oracle, expected_inventory=expected_inventory)
    pairs = []
    control_arms, treatment_arms = [], []
    paired_a, paired_b = [], []
    modes = set()
    for row in rows:
        if "artifact_pair" not in row:
            continue
        tid, pair = row["task_id"], row["artifact_pair"]
        mode = row.get("necessity_mode")
        require(mode in {"1", "compare"}, f"{tid}: not a P2e run")
        modes.add(mode)
        audit = row.get("necessity")
        if audit is None:
            require(not row.get("artifact_ready") and not pair["comparable"], f"{tid}: ready artifact missing necessity audit")
            pairs.append({"task_id":tid, "comparable":False, "reason":"necessity_audit_unavailable"})
            continue
        require(isinstance(audit, dict) and audit.get("schema_version") == 1 and audit.get("code") == "necessity_experiment"
                and audit.get("mode") == mode and audit.get("scope") == "investigation_only", f"{tid}: invalid necessity audit")
        require(audit.get("semantic_correctness_verified") is False and audit.get("write_authorization_granted") is False
                and audit.get("consumed_artifact") == "baseline", f"{tid}: isolation violation")
        hexid(audit.get("input_sha256"), 64, f"{tid} shared input")
        hexid(audit.get("behavior_catalog_sha256"), 64, f"{tid} behavior catalog")
        b, a = audit.get("treatment"), audit.get("control")
        _validate_arm(b, f"{tid} treatment")
        treatment_arms.append(b)
        require(b.get("run_id") == row.get("candidate_run_id"), f"{tid}: treatment run mismatch")
        require(b["artifact_ready"] is row.get("artifact_ready"), f"{tid}: treatment readiness mismatch")
        require(b.get("reported_tokens") == row.get("reported_tokens"), f"{tid}: treatment cost mismatch")
        if mode == "compare":
            _validate_arm(a, f"{tid} control")
            require(a.get("run_id") != b.get("run_id"), f"{tid}: duplicate arm run id")
            if "initial_paths" in a:
                require(a["initial_paths"] == b["initial_paths"], f"{tid}: initial paths differ")
            control_arms.append(a)
        else:
            require(a is None, f"{tid}: unexpected control")
        review = audit.get("review")
        require(isinstance(review, dict) and review.get("status") in {"passed", "blocked", "upstream_not_ready"}
                and review.get("semantic_correctness_verified") is False and review.get("write_authorization_granted") is False,
                f"{tid}: invalid review")
        require((review["status"] == "passed") == b["artifact_ready"], f"{tid}: gate mismatch")
        if pair["comparable"]:
            c = pair["candidate"]
            require(b["artifact_ready"] and c["candidate_run_id"] == b["run_id"]
                    and c["accepted_report_sha256"] == b["accepted_report_sha256"]
                    and c["roles"] == b["roles"]
                    and set(c["evidence_paths"]) == set(b["evidence_paths"]), f"{tid}: P2a treatment projection mismatch")
        comparable = bool(a and a["artifact_ready"] and b["artifact_ready"])
        require(audit.get("comparable") is comparable, f"{tid}: comparability mismatch")
        diff = None
        if comparable:
            before,after = set(a["candidate_targets"]),set(b["candidate_targets"])
            diff = {"added":sorted(after-before),"removed":sorted(before-after),"shared":sorted(before&after)}
            paired_a.append(a); paired_b.append(b)
        require(audit.get("target_diff") == diff, f"{tid}: target diff mismatch")
        pairs.append({"task_id":tid, "comparable":comparable, "input_sha256":audit["input_sha256"],
                      "control_ready":a["artifact_ready"] if a is not None else None,
                      "treatment_ready":b["artifact_ready"],"artifact_pair_comparable":pair["comparable"],
                      "review_status":review["status"],"issues":review.get("issues", []),
                      "target_diff":diff})
    require(len(modes)==1, "mixed necessity modes")
    def score(arms):
        if not arms:
            return None
        evidence=set().union(*(set(a["evidence_paths"]) for a in arms))
        targets=set().union(*(set(a["candidate_targets"]) for a in arms))
        return {"evidence":evidence_metrics(evidence,oracle),"target_role_proxy":metrics(targets,oracle["required_targets"])}
    a_metrics,b_metrics = score(paired_a),score(paired_b)
    quality["necessity_ab"] = {"schema_version":1,"mode":next(iter(modes)),
        "scope":"same_initial_input_investigation_only", "observed_task_count":len(pairs),
        "paired_comparable_count":len(paired_a), "all_observed_pairs_comparable":bool(pairs) and len(paired_a)==len(pairs),
        "inventory_verified":quality["investigation"]["coverage"]["inventory_verified"],
        "tasks":pairs,"control_paired_subset":a_metrics,"treatment_paired_subset":b_metrics,
        "target_role_proxy_recall_delta":None if a_metrics is None else b_metrics["target_role_proxy"]["recall"]-a_metrics["target_role_proxy"]["recall"],
        "control_cost":_cost(control_arms),"treatment_cost":_cost(treatment_arms),
        "both_arms_cost":_cost(control_arms+treatment_arms),
        "limitations":["same initial inputs, not identical realized retrieval or stochastic model outputs",
                       "only treatment is forwarded to P2b shadow resolver; downstream control is legacy baseline, not A",
                       "case-level role proxy, not task-level oracle", "structure and provenance checks do not prove semantic correctness"],
        "semantic_correctness_verified":False,"write_authorization_granted":False}
    return quality
