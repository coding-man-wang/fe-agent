"""Offline CLI: no model calls, no runtime writes."""
import argparse
import hashlib
import json
from pathlib import Path
import sys

from agent_core.benchmark.agentic_quality_evaluator import (
    QualityInputError, evaluate, inventory_from_trace, oracle_from_case, read_json, read_jsonl,
)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--report', required=True, type=Path)
    p.add_argument('--case', required=True, type=Path)
    p.add_argument('--trace', type=Path)
    p.add_argument('--supplement', type=Path)
    p.add_argument('--output', required=True, type=Path)
    p.add_argument('--strict', action='store_true', help='exit 2 unless complete target-set pass with verified trace inventory')
    a = p.parse_args(argv)
    sources = {'report':a.report,'case':a.case}
    if a.trace: sources['trace']=a.trace
    if a.supplement: sources['supplement']=a.supplement
    try:
        if a.output.resolve() in {x.resolve() for x in sources.values()}:
            raise QualityInputError('output must not overwrite input')
        oracle=oracle_from_case(read_json(a.case),read_json(a.supplement) if a.supplement else None)
        result=evaluate(read_jsonl(a.report),oracle,expected_inventory=inventory_from_trace(read_jsonl(a.trace)) if a.trace else None)
        result['input_files']={k:{'name':v.name,'sha256':hashlib.sha256(v.read_bytes()).hexdigest()} for k,v in sources.items()}
        a.output.parent.mkdir(parents=True,exist_ok=True)
        # Exclusive creation: old evaluations must remain immutable.
        with a.output.open('x',encoding='utf-8',newline='\n') as f:
            json.dump(result,f,ensure_ascii=False,indent=2);f.write('\n')
    except (OSError,ValueError,KeyError,TypeError,AttributeError) as exc:
        print(f'P2c input/output error: {exc}',file=sys.stderr)
        return 1
    print(json.dumps({'verdict':result['verdict'],'investigation_coverage':result['investigation']['coverage'],'surface_coverage':result['change_surface']['coverage'],'output':str(a.output)},ensure_ascii=True))
    if a.strict and (result['verdict']!='target_set_passed_not_semantic_acceptance' or result['inventory_source']!='trace'):
        return 2
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
