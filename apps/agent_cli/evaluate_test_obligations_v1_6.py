"""Offline P2d CLI; composes the P2c quality evaluator without altering runtime."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys

from agent_core.benchmark.agentic_quality_evaluator import evaluate, oracle_from_case, read_json, read_jsonl, require
from agent_core.benchmark.test_obligation_evaluator import build_obligations, evaluate_test_obligations, task_inventory


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    for arg in ('report','case','obligations','task-inventory','output'):
        parser.add_argument('--'+arg,required=True,type=Path)
    source=parser.add_mutually_exclusive_group(required=True)
    source.add_argument('--repository',type=Path)
    source.add_argument('--reviewed-sources',type=Path)
    args=parser.parse_args(argv)
    files={k:getattr(args,k) for k in ('report','case','obligations','task_inventory')}
    try:
        require(args.output.resolve() not in {v.resolve() for v in files.values()},'output must not overwrite input')
        digests={k:hashlib.sha256(v.read_bytes()).hexdigest() for k,v in files.items()}
        case=read_json(args.case)
        manifest=read_json(args.task_inventory)
        tasks,inventory=task_inventory(manifest,case,digests['report'])
        quality=evaluate(read_jsonl(args.report),oracle_from_case(case),expected_inventory=inventory)
        # P2c accepts an expected inventory; distinguish our external manifest from trace evidence.
        quality['inventory_source']='report_bound_task_manifest'
        quality['limitations'].append('task inventory supplied externally; no independent trace authentication')
        obligations,source=build_obligations(case,read_json(args.obligations),repository=args.repository,snapshot=args.reviewed_sources)
        quality['test_obligations']=evaluate_test_obligations(quality,case,tasks,obligations,source)
        quality['input_files']={k:{'name':v.name,'sha256':digests[k]} for k,v in files.items()}
        require(all(hashlib.sha256(v.read_bytes()).hexdigest()==digests[k] for k,v in files.items()),'input changed during evaluation')
        args.output.parent.mkdir(parents=True,exist_ok=True)
        with args.output.open('x',encoding='utf-8',newline='\n') as f:
            json.dump(quality,f,ensure_ascii=False,indent=2);f.write('\n')
    except (OSError,ValueError,KeyError,TypeError,AttributeError,subprocess.SubprocessError) as exc:
        print(f'P2d input/output error: {exc}',file=sys.stderr);return 1
    c=quality['test_obligations']['candidate']
    print(json.dumps({'p2c_verdict':quality['verdict'],'planned_coverage':c['planned_coverage'],'resolved_plan_coverage':c['resolved_plan_coverage'],'verified_behavior_coverage':None,'output':str(args.output)},ensure_ascii=True))
    return 0


if __name__=='__main__':
    raise SystemExit(main())
