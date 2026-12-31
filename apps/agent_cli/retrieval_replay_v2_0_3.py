"""Offline selector replay from G2.1 evidence. No model, embedding or search calls."""
from __future__ import annotations
import argparse
import json
import sys
from pathlib import Path
from agent_core.benchmark.dataset_v2 import Dataset, require, strict_json
from agent_core.benchmark.dataset_quality import validate_repository, safe_external_dir
from agent_core.benchmark.experiment_v2 import DATASET_PIN, Spec, matrix, digest, admit_dataset, grade_retrieval, atomic_json
from agent_core.benchmark.retrieval_replay import replay_selection
from apps.agent_cli.experiment_v2_0_2 import ROOT, source_identity


def read(path):
    require(path.is_file() and not path.is_symlink() and path.stat().st_size<=128*1024*1024,'invalid replay artifact')
    return strict_json(path.read_bytes())


def verify_run(folder, cell, confirmation, d, repository, quality_report):
    frozen=read(folder/'manifest.json')
    require(digest(frozen)==confirmation and frozen.get('experiment_version') in ('v2.0.3-g2.1','v2.0.3-g2.2'),'replay manifest confirmation/version mismatch')
    spec=Spec.model_validate(frozen['spec']);spec.validate_for(d)
    require(frozen['matrix']==matrix(spec),'replay matrix mismatch')
    require(frozen['dataset_sha256']==d.manifest_sha256 and frozen['repository_revision']==d.manifest.repository_revision,'replay dataset identity mismatch')
    require(admit_dataset(d,quality_report)==frozen['quality_report_sha256'],'replay quality evidence changed')
    validate_repository(d,repository)
    # A commit of exactly the same effective source is allowed; executable
    # sources, Python/platform/dependencies must match the recorded run.
    a=source_identity(ROOT);b=frozen['agent']
    require({k:v for k,v in a.items() if k!='git_head'}=={k:v for k,v in b.items() if k!='git_head'},'replay executable source/environment changed')
    matches=[x for x in matrix(spec) if x['cell_id']==cell];require(len(matches)==1,'unknown replay cell')
    report=read(folder/'report.json');require(report['complete'] is True and report['manifest_sha256']==confirmation,'run report incomplete or mismatched')
    rows=[x for x in report['rows'] if x['cell_id']==cell];require(len(rows)==1,'replay cell missing/duplicate')
    base=folder/'cells'/cell
    row=read(base/'result.json');evidence=read(base/'evidence.json')
    require(row==rows[0] and row['status']=='evaluated' and all(row[k]==v for k,v in matches[0].items()),'replay row mismatch')
    require(digest(evidence)==row['evidence_sha256'] and evidence['repository_revision']==frozen['repository_revision'],'replay evidence mismatch')
    require(evidence['plan_sha256']==row['plan_sha256'] and digest(evidence['preparation'])==row['plan_sha256'],'replay plan mismatch')
    require(evidence['rerank_calls']==0 and evidence['business_execution'] is False,'unsupported replay scope')
    return row,evidence


def replay_cell(case,row,evidence,max_files=None):
    capture=evidence['capture'];tasks=capture['task_retrievals'];trace=evidence['query_trace']
    require(len(tasks)==len(trace)>0,'replay task count mismatch')
    baseline=grade_retrieval(case,capture)
    require(all(row['retrieval'].get(k)==v for k,v in baseline.items()),'original evaluator mismatch')
    changed=[];details=[]
    for task,t in zip(tasks,trace):
        require(task['task_id']==t['task_id'] and 'selection_snapshot' in t,'missing G2.1 selection snapshot')
        snap=t['selection_snapshot'];p=snap['payload']
        require(p['task']['task_id']==task['task_id'] and [q['text'] for q in p['query_specs']]==task['queries'],'replay query/task mismatch')
        a,b,decisions=replay_selection(snap,max_files=max_files)
        require([x.relative_path for x in a.selected_files]==[x['relative_path'] for x in task['selected_files']],'original selected paths mismatch')
        changed.append({**task,'selected_files':[x.model_dump(mode='json') for x in b.selected_files]})
        details.append({'task_id':task['task_id'],'snapshot_sha256':snap['sha256'],'original_max_files':p['max_files'],
                        'max_files':p['max_files'] if max_files is None else max_files,'effective_max_total_bytes':p['max_total_bytes'],
                        'original_selected':[x.relative_path for x in a.selected_files],'replayed_selected':[x.relative_path for x in b.selected_files],
                        'decisions':decisions,'skipped_non_indexable':b.skipped_non_indexable})
    result=grade_retrieval(case,{**capture,'task_retrievals':changed})
    return {'status':'replayed','cell_id':row['cell_id'],'source_evidence_sha256':row['evidence_sha256'],'baseline_parity':True,
            'changed_variable':'none' if max_files is None else 'max_files','baseline':baseline,'replayed':result,'tasks':details,
            'model_calls':0,'embedding_calls':0,'rerank_calls':0,'metric_scope':'offline native selector only; not a fresh retrieval or business execution'}


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--repository',type=Path,required=True);p.add_argument('--quality-report',type=Path,required=True)
    p.add_argument('--run-dir',type=Path,required=True);p.add_argument('--cell',required=True);p.add_argument('--confirm',required=True)
    p.add_argument('--max-files',type=int);p.add_argument('--output',type=Path)
    a=p.parse_args(argv)
    try:
        d=Dataset(ROOT/'benchmark/dataset_v2',expected_manifest_sha256=DATASET_PIN)
        folder=safe_external_dir(a.run_dir,a.repository,d.root)
        row,evidence=verify_run(folder,a.cell,a.confirm,d,a.repository,a.quality_report)
        out=replay_cell(d.cases[row['case_id']],row,evidence,a.max_files)
        if a.output:
            path=safe_external_dir(a.output,a.repository,d.root)
            require(not path.exists() and not path.is_relative_to(folder),'replay output must be new and outside source run')
            atomic_json(path,out)
        print(json.dumps(out,ensure_ascii=False,indent=2));return 0
    except Exception as exc:
        print(f'Replay blocked: {type(exc).__name__}: {exc}',file=sys.stderr);return 2

if __name__=='__main__':raise SystemExit(main())
