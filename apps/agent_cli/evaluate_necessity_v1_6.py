"""Offline P2e report evaluation (P2c + same-input investigation A/B)."""
import argparse
import hashlib
import json
from pathlib import Path
import sys

from agent_core.benchmark.agentic_quality_evaluator import (
    inventory_from_trace, oracle_from_case, read_json, read_jsonl,
)
from agent_core.benchmark.necessity_evaluator import evaluate_necessity


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--report", required=True, type=Path)
    p.add_argument("--case", required=True, type=Path)
    p.add_argument("--trace", type=Path)
    p.add_argument("--output", required=True, type=Path)
    a = p.parse_args(argv)
    try:
        sources = {"report":a.report,"case":a.case}
        if a.trace:
            sources["trace"] = a.trace
        if a.output.resolve() in {x.resolve() for x in sources.values()}:
            raise ValueError("output must not overwrite input")
        result = evaluate_necessity(read_jsonl(a.report),oracle_from_case(read_json(a.case)),
            expected_inventory=inventory_from_trace(read_jsonl(a.trace)) if a.trace else None)
        result["input_files"] = {k:{"name":v.name,"sha256":hashlib.sha256(v.read_bytes()).hexdigest()} for k,v in sources.items()}
        a.output.parent.mkdir(parents=True,exist_ok=True)
        with a.output.open("x",encoding="utf-8",newline="\n") as f:
            json.dump(result,f,ensure_ascii=False,indent=2,allow_nan=False); f.write("\n")
    except (OSError, ValueError, KeyError, TypeError, AttributeError) as exc:
        print(f"P2e input/output error: {exc}",file=sys.stderr)
        return 1
    ab=result["necessity_ab"]
    print(json.dumps({"verdict":result["verdict"],"observed_task_count":ab["observed_task_count"],
                      "paired_comparable_count":ab["paired_comparable_count"],
                      "target_role_proxy_recall_delta":ab["target_role_proxy_recall_delta"],
                      "output":str(a.output)},ensure_ascii=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
