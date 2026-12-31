"""Freeze and run v2.0.2 read-only experiments. Default plan never calls a model."""
from __future__ import annotations

import argparse
import asyncio
import importlib.metadata
import json
import os
import platform
import sys
import uuid
from pathlib import Path

from agent_core.benchmark.dataset_v2 import Dataset, require, sha256, strict_json
from agent_core.benchmark.dataset_quality import git, repo_identity, validate_repository, safe_external_dir
from agent_core.benchmark.experiment_v2 import DATASET_PIN, Budget, EmbeddingSpec, Group, Settings, Spec, admit_dataset, atomic_json, digest, matrix, run_suite
from agent_core.benchmark.experiment_native import NativeRetrievalAdapter, grade_native_retrieval

ROOT=Path(__file__).resolve().parents[2]


def source_identity(root):
    # The local overlay can be uncommitted. Hash effective Python sources plus
    # tracked dependency/packaging metadata, rather than treating HEAD as enough.
    files={}
    for directory in ('agent_core','apps'):
        for p in sorted((root/directory).rglob('*.py')):
            require(not p.is_symlink() and p.resolve().is_relative_to(root), 'linked agent source')
            files[p.relative_to(root).as_posix()]=sha256(p.read_bytes())
    for name in ('pyproject.toml','uv.lock'):
        p=root/name
        if p.is_file(): files[name]=sha256(p.read_bytes())
    require(bool(files),'agent source empty')
    versions={}
    for package in ('pydantic','openai','tree-sitter','tree-sitter-language-pack','httpx','numpy'):
        try: versions[package]=importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError: versions[package]=None
    return {'git_head':git(root,'rev-parse','HEAD').decode().strip(), 'source_sha256':digest(files),
            'source_files':files,'python':platform.python_version(),'platform':platform.platform(),'dependencies':versions}


def endpoint_hash():
    return sha256(os.environ.get('LLM_BASE_URL','').encode('utf-8'))


def embedding_endpoint_hash():
    return sha256(os.environ.get('EMBEDDING_BASE_URL','').encode('utf-8'))


def check_embedding_identity(spec):
    if spec.embedding is not None:
        require(bool(os.environ.get('EMBEDDING_API_KEY')) and bool(os.environ.get('EMBEDDING_BASE_URL')) and
                os.environ.get('EMBEDDING_MODEL_ID')==spec.embedding.model and embedding_endpoint_hash()==spec.embedding.endpoint_sha256,
                'embedding provider identity/config mismatch')


def freeze(d,spec,quality,repo,agent_root):
    spec.validate_for(d)
    quality_sha=admit_dataset(d,quality)
    validate_repository(d,repo)
    require(not d.root.is_relative_to(repo.resolve()),'oracle directory must not be inside Web')
    if spec.mode=='model_planning_retrieval':
        require(bool(os.environ.get('LLM_API_KEY')) and bool(os.environ.get('LLM_BASE_URL')) and
                os.environ.get('LLM_MODEL_ID')==spec.model and endpoint_hash()==spec.endpoint_sha256,'provider identity/config mismatch')
    check_embedding_identity(spec)
    return {'schema_version':1,'experiment_version':'v2.0.3-g2.2','dataset_id':d.manifest.dataset_id,
            'dataset_sha256':d.manifest_sha256,'quality_report_sha256':quality_sha,
            'repository_revision':d.manifest.repository_revision,'agent':source_identity(agent_root),
            'spec':spec.model_dump(mode='json'),'matrix':matrix(spec),
            'backend':('hybrid_policy_ablation' if spec.changed_variable in ('semantic_corpus','semantic_diversity') else 'lexical_vs_hybrid') if spec.embedding is not None else 'lexical_only','retry_policy':'none','sdk_retries':0,'seed':None,
            'scope':'retrieval_selection_only','holdout_enabled':False}


def make_spec(a,d):
    ids=a.case_ids or d.manifest.pilot_case_ids
    if getattr(a,'comparison','query_strategy')not in ('hybrid','semantic_corpus','semantic_diversity'):
        require(getattr(a,'index_lifecycle','cold_per_cell')=='cold_per_cell' and getattr(a,'cache_namespace',None) is None,'cache config requires hybrid comparison')
    if a.mode=='fixed_task_retrieval':
        embedding=None
        if getattr(a,'comparison','query_strategy')in ('hybrid','semantic_corpus','semantic_diversity'):
            require(a.trials==1,'hybrid pilot requires one trial per case')
            groups=[Group(name='control',settings=Settings(max_files=8,query_strategy='token_enhanced')),
                    Group(name='treatment',settings=Settings(max_files=8,query_strategy='token_enhanced',semantic_enabled=True))]
            variable='semantic_enabled'
            comparison=a.comparison
            if comparison in ('semantic_corpus','semantic_diversity'):
                base=Settings(max_files=8,query_strategy='token_enhanced',semantic_enabled=True)
                changed={'semantic_corpus':'exclude_lockfiles'} if comparison=='semantic_corpus' else {'semantic_diversity':'file_top_k'}
                groups=[Group(name='control',settings=base),Group(name='treatment',settings=base.model_copy(update=changed))]
                variable=comparison
            require(bool(os.environ.get('EMBEDDING_MODEL_ID')),'missing EMBEDDING_MODEL_ID')
            embedding=EmbeddingSpec(model=os.environ['EMBEDDING_MODEL_ID'],endpoint_sha256=embedding_endpoint_hash(),
                index_lifecycle=getattr(a,'index_lifecycle','cold_per_cell'),cache_namespace=getattr(a,'cache_namespace',None),
                budget=Budget(max_calls=a.max_embedding_calls,max_tokens=a.max_embedding_tokens,
                    max_case_calls=a.max_case_embedding_calls,max_case_tokens=a.max_case_embedding_tokens,
                    max_unknown_calls=0,max_request_bytes=200000,provider_seconds=60,case_seconds=300,suite_seconds=3600))
        elif getattr(a,'comparison','query_strategy')=='query_strategy':
            groups=[Group(name='control',settings=Settings(max_files=8)),Group(name='treatment',settings=Settings(max_files=8,query_strategy='token_enhanced'))]
            variable='query_strategy'
        else:
            groups=[Group(name='control',settings=Settings(max_files=4)),Group(name='treatment',settings=Settings(max_files=8))]
            variable='max_files'
        return Spec(mode=a.mode,case_ids=ids,groups=groups,changed_variable=variable,trials=a.trials,
            embedding=embedding,budget=Budget(max_calls=0,max_tokens=0,max_case_calls=0,max_case_tokens=0,case_seconds=300 if embedding else 120,suite_seconds=3600 if embedding else 1800))
    require(getattr(a,'comparison','query_strategy')=='query_strategy','comparison flag is fixed-task only')
    require(a.trials==1,'native model baseline supports one trial per case')
    return Spec(mode=a.mode,case_ids=ids,groups=[Group(name='baseline',settings=Settings(max_files=8))],changed_variable='none',
        trials=1,model=os.environ.get('LLM_MODEL_ID'),endpoint_sha256=endpoint_hash(),
        budget=Budget(max_calls=a.max_calls,max_tokens=a.max_tokens,max_case_calls=a.max_case_calls,
                      max_case_tokens=a.max_case_tokens,max_output_tokens=a.max_output_tokens))


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--dataset',type=Path,default=ROOT/'benchmark/dataset_v2')
    sub=p.add_subparsers(dest='command',required=True)
    for name in ('plan','run'):
        s=sub.add_parser(name)
        s.add_argument('--repository',type=Path,required=True)
        s.add_argument('--quality-report',type=Path,required=True)
        s.add_argument('--manifest',type=Path,required=True)
        if name=='plan':
            s.add_argument('--mode',choices=['fixed_task_retrieval','model_planning_retrieval'],default='fixed_task_retrieval')
            s.add_argument('--comparison',choices=['query_strategy','max_files','hybrid','semantic_corpus','semantic_diversity'],default='query_strategy')
            s.add_argument('--case',action='append',dest='case_ids');s.add_argument('--trials',type=int,default=1)
            s.add_argument('--max-calls',type=int,default=40);s.add_argument('--max-tokens',type=int,default=400000)
            s.add_argument('--max-case-calls',type=int,default=5);s.add_argument('--max-case-tokens',type=int,default=60000)
            s.add_argument('--max-output-tokens',type=int,default=8192)
            s.add_argument('--index-lifecycle',choices=['cold_per_cell','shared_snapshot'],default='cold_per_cell')
            s.add_argument('--cache-namespace',help='Explicit embedding deployment/revision namespace; change if provider model changes')
            s.add_argument('--max-embedding-calls',type=int,default=240)
            s.add_argument('--max-embedding-tokens',type=int,default=2000000)
            s.add_argument('--max-case-embedding-calls',type=int,default=30)
            s.add_argument('--max-case-embedding-tokens',type=int,default=250000)
        else:
            s.add_argument('--work-root',type=Path,required=True)
            s.add_argument('--output',type=Path)
            s.add_argument('--execute-model',action='store_true')
            s.add_argument('--execute-embedding',action='store_true',help='Authorize code/query transmission to the configured embedding provider and possible charges')
            s.add_argument('--confirm',required=True,help='Full manifest SHA256 printed by plan')
    a=p.parse_args(argv)
    try:
        d=Dataset(a.dataset,expected_manifest_sha256=DATASET_PIN)
        repo=a.repository.resolve(strict=True)
        manifest=safe_external_dir(a.manifest,repo,d.root)
        if a.command=='plan':
            require(not manifest.exists(),'manifest already exists; use a new file')
            spec=make_spec(a,d); frozen=freeze(d,spec,a.quality_report,repo,ROOT)
            atomic_json(manifest,frozen)
            print(json.dumps({'status':'planned','manifest':str(manifest),'confirmation':digest(frozen),
                 'cells':len(frozen['matrix']),'mode':spec.mode,'model_calls':0,'embedding_calls_at_plan':0,'budget':spec.budget.model_dump(),'embedding':spec.embedding.model_dump() if spec.embedding else None},indent=2))
            return 0
        frozen=strict_json(manifest.read_bytes());spec=Spec.model_validate(frozen['spec'])
        require(digest(frozen)==a.confirm,'manifest confirmation mismatch')
        require(freeze(d,spec,a.quality_report,repo,ROOT)==frozen,'experiment identity changed; re-plan explicitly')
        require(spec.mode!='model_planning_retrieval' or a.execute_model,'paid execution requires --execute-model')
        require(spec.embedding is None or a.execute_embedding,'paid embedding requires --execute-embedding')
        work=safe_external_dir(a.work_root,repo,d.root)
        output=safe_external_dir(a.output or ROOT/'.fe-agent/benchmark/experiment_v2'/uuid.uuid4().hex[:12],repo,d.root)
        require(not work.is_relative_to(ROOT) and not ROOT.is_relative_to(work),'work-root must be external to agent repository')
        before=repo_identity(repo)
        # Full source and quality identity checked per cell. Dataset is reopened
        # so post-plan mutation of individual artifacts cannot pass admission.
        def check():
            fresh=Dataset(d.root,expected_manifest_sha256=DATASET_PIN)
            require(admit_dataset(fresh,a.quality_report)==frozen['quality_report_sha256'],'quality evidence changed')
            require(repo_identity(repo)==before,'original Web checkout changed')
            require(source_identity(ROOT)==frozen['agent'],'agent source/environment changed')
            check_embedding_identity(spec)
            if spec.mode=='model_planning_retrieval':
                require(os.environ.get('LLM_MODEL_ID')==spec.model and endpoint_hash()==spec.endpoint_sha256,'provider identity changed')
        cache_root=safe_external_dir(ROOT/'.fe-agent/benchmark/embedding_index_v1',repo,d.root)
        require(not cache_root.is_relative_to(work) and not work.is_relative_to(cache_root),'cache/work path overlap')
        require(not cache_root.is_relative_to(output) and not output.is_relative_to(cache_root),'cache/output path overlap')
        report=asyncio.run(run_suite(d,spec,frozen,NativeRetrievalAdapter(repo,work,spec,cache_root),output,check_identity=check,retrieval_evaluator=grade_native_retrieval))
        print(json.dumps({'status':'recorded','report':str(output/'report.json'),'summary':report['summary']},ensure_ascii=False,indent=2))
        return 0 if all(r['status']=='evaluated' for r in report['rows']) else 1
    except Exception as exc:
        print(f'Experiment blocked: {type(exc).__name__}: {exc}',file=sys.stderr)
        return 2


if __name__=='__main__':
    raise SystemExit(main())
