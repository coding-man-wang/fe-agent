"""Opt-in extension runtime: deterministic smoke or explicit real-model run."""
from __future__ import annotations
import argparse
import asyncio
import json
import os
from pathlib import Path
import sys
from uuid import uuid4
from agent_core.extensions.host import ExtensionHost, ExtensionPolicy
from agent_core.extensions.runtime import run_extensions, parse_extension_report
from agent_core.extensions.common import ExtensionError, encode, digest
from agent_core.agent.model import ToolCall
from agent_core.llm.base import LLM
from agent_core.llm.model import ChatResponse
from agent_core.runtime.model import RuntimeConfig

DEMO_TASK='Review users pagination and pageSize using the selected skill, its checklist, demo MCP contract, resource rules and review prompt. Cite each source and distinguish fixture from actual repository facts.'
REQUIRED={'skill_load','skill_reference','mcp_frontend_contract','mcp_frontend_resource_rules','mcp_frontend_prompt_review'}


class ScriptedDemoLLM(LLM):
    """Deterministic test driver, not an actual LLM or quality result."""
    def __init__(self): self.step=0
    async def chat(self,request):
        self.step+=1
        skill_id='demo:frontend-pagination' if 'demo:frontend-pagination' in request.messages[0].content else 'frontend-pagination'
        if self.step==1:
            assert REQUIRED<={x['name'] for x in request.tools}
            assert 'Pagination review workflow' not in request.messages[0].content
            calls=[ToolCall(id='s1',name='skill_load',arguments={'name':skill_id}),ToolCall(id='m1',name='mcp_frontend_contract',arguments={'arguments':{'domain':'users'}}),ToolCall(id='m2',name='mcp_frontend_resource_rules',arguments={}),ToolCall(id='m3',name='mcp_frontend_prompt_review',arguments={'arguments':{'domain':'users'}})]
        elif self.step==2:
            calls=[ToolCall(id='s2',name='skill_reference',arguments={'name':skill_id,'path':'references/checklist.md'})]
        else:
            quotes=[('s1','Check the single source of truth'),('m1','size 10 or 20'),('m2','preserve filters'),('m3','review state, API and tests'),('s2','resets page to 1')]
            return ChatResponse(content=json.dumps({'findings':[{'call_id':i,'quote':q,'claim':q} for i,q in quotes],'unresolved_questions':[]}),total_tokens=100,prompt_tokens=80,completion_tokens=20)
        return ChatResponse(content='',tool_calls=calls,total_tokens=100,prompt_tokens=80,completion_tokens=20)


async def execute(args):
    root=Path(args.root).resolve(strict=True)
    fixture=args.mode in {'smoke','benchmark'}
    policy_path=args.policy or str(root/'examples/v18'/('policy.json' if fixture else 'general-policy.json'))
    policy=ExtensionPolicy.load(policy_path)
    if fixture and policy.skill_root is not None:
        # The legacy fixture file remains for backwards-regression tests only.
        # The actual CLI exercises the same dynamic catalog as normal tasks.
        from agent_core.extensions.discovery import SkillSources, ExtraSkillRoot
        fixture_root=(root/policy.skill_root).resolve(strict=True)
        if not fixture_root.is_relative_to(root):
            raise ExtensionError('fixture_root_outside_project')
        data=policy.model_dump(mode='json')
        data.update(skill_root=None,allowed_skills=[],skill_sources=SkillSources(builtin=False,extra_roots=[ExtraSkillRoot(name='demo',path=str(fixture_root))]).model_dump(mode='json'))
        policy=ExtensionPolicy.model_validate(data)
    if args.mode=='discover':
        from agent_core.extensions.discovery import SkillCatalog, SkillSources
        from agent_core.extensions.common import Audit
        if policy.skill_root is not None:
            raise ExtensionError('discover_requires_multi_source_policy')
        audit=Audit()
        catalog=SkillCatalog(sources=policy.skill_sources or SkillSources(),agent_root=root,audit=audit,
                             project_root=Path(args.repo).resolve(strict=True) if args.repo else None,
                             max_payload_bytes=policy.max_payload_bytes)
        print(json.dumps({'status':'passed','skills':catalog.catalog(),'candidates':catalog.search(args.task,policy.top_k) if args.task else [],'events':audit.events,'model_calls_started':False,'mcp_process_started':False},ensure_ascii=True,indent=2))
        return 0
    task=DEMO_TASK if fixture else args.task
    if not task or not task.strip(): raise ExtensionError('generic_run_requires_task')
    required=set(REQUIRED if fixture else (args.require_tool or ()))
    if fixture and (args.task or args.require_tool): raise ExtensionError('fixture_uses_fixed_task_and_required_sources')
    if args.mode=='smoke' and (args.repo or args.allow_file): raise ExtensionError('smoke_uses_fixed_fixture')
    if not args.execute: raise ExtensionError('explicit_execute_required')
    if args.allow_file and not args.repo: raise ExtensionError('allow_file_requires_repo')
    snapshot=None
    project_root=Path(args.repo).resolve(strict=True) if args.repo else None
    if args.allow_file:
        from agent_core.runtime.repository import Snapshot
        snapshot=Snapshot.from_git(args.repo,args.allow_file)
        if fixture:
            required.add('read_file')
            task+='\nInspect actual approved committed source with read_file and cite its path and line; distinguish demo MCP rules from repository facts.'
    required_paths=list(args.allow_file or ()) if fixture else list(args.require_path or ())
    report_dir=root/'.fe-agent'/'extensions_v18'/uuid4().hex
    report_dir.mkdir(parents=True,exist_ok=False)
    host=ExtensionHost(policy,root,task,project_root=project_root)
    report={'schema_version':1,'mode':args.mode,'status':'failed','model_calls_started':False,'repository_write_authorization_granted':False,'policy_sha256':digest(encode(policy.model_dump(mode='json'))),'scripted_model':args.mode=='smoke','repository_revision':snapshot.revision if snapshot else None,'fixture_policy':fixture}
    try:
        async with host:
            if args.mode=='smoke': llm=ScriptedDemoLLM()
            else:
                from dotenv import load_dotenv
                from agent_core.llm.openai import OpenAILLM
                load_dotenv(root/'.env')
                llm=OpenAILLM(model=os.environ['LLM_MODEL_ID'],apikey=os.environ['LLM_API_KEY'],base_url=os.environ['LLM_BASE_URL'])
            config=RuntimeConfig(max_steps=8,max_tool_calls=12,max_total_tokens=40000,max_output_tokens=4096,timeout_seconds=300,max_llm_retries=0,max_parallel_tools=1,require_reported_usage=True,force_finalization=True)
            result=await run_extensions(host,llm,config,required=required,task=task,snapshot=snapshot,required_paths=required_paths)
            report['model_calls_started']=args.mode!='smoke' and result.llm_attempts>0
            observed={o.tool_name for o in result.observations if o.success}
            report.update(status=result.status,reason=result.reason,selected_skills=host.selected,successful_tools=sorted(observed),required_tools=sorted(required),steps=result.steps,tool_calls=result.tool_calls,reported_tokens=result.reported_tokens if args.mode!='smoke' else None,usage_complete=result.usage_complete if args.mode!='smoke' else None,semantic_acceptance_verified=False)
            report['failed_tools']=[{'name':o.tool_name,'error_code':o.error_code} for o in result.observations if not o.success]
            failures = [event for event in result.trace if event.event == 'final_validation_failed']
            report['validation_failures'] = [
                {'step': event.step, 'code': event.data.get('validation_code'),
                 'error_type': event.data.get('error_type')} for event in failures
            ]
            report['final_repair_attempts'] = sum(event.event == 'final_repair_started' for event in result.trace)
            # Metadata-only manifest. IDs are hashed; never store source text by default.
            manifest = [{'call_id_sha256': digest(o.call_id.encode('utf-8')), 'tool': o.tool_name,
                         'success': o.success, 'error_code': o.error_code} for o in result.observations]
            (report_dir/'evidence_manifest.json').write_bytes(encode(manifest)+b'\n')
            (report_dir/'validation_report.json').write_bytes(encode({
                'failures': report['validation_failures'], 'repair_attempts': report['final_repair_attempts'],
                'status': result.status, 'reason': result.reason,
                'required_tools': sorted(required), 'required_paths': sorted(required_paths)})+b'\n')
            if getattr(args, 'diagnostics', False) and result.status != 'completed' and result.candidate_output is not None:
                # Explicit opt-in: raw failed report + actual observations can contain sensitive data.
                (report_dir/'rejected_candidate.json').write_bytes(encode({
                    'untrusted_candidate': result.candidate_output,
                    'required_tools': sorted(required), 'required_paths': sorted(required_paths),
                    'observations': [o.model_dump(mode='json') for o in result.observations]})+b'\n')
            if result.status=='completed':
                parsed = parse_extension_report(result.final_output)
                report['verdict']='source_contract_passed_not_semantic_acceptance' if parsed.findings else 'no_sources_cited_not_semantic_acceptance'
            else: report['verdict']='source_contract_not_passed'
            # Only persist validated final output; local report may contain untrusted text.
            if result.status=='completed':
                (report_dir/'final.json').write_bytes(encode(parsed.model_dump(mode='json', exclude_none=True))+b'\n')
    except Exception as exc:
        report.update(status='failed',error_type=type(exc).__name__,verdict='experiment_failed')
        if isinstance(exc,ExtensionError): report['error_code']=str(exc)
        (report_dir/'final.json').unlink(missing_ok=True)
    finally:
        host.audit.save(report_dir/'events.jsonl')
        (report_dir/'summary.json').write_bytes(encode(report)+b'\n')
    print(json.dumps({**report,'report_dir':str(report_dir)},ensure_ascii=True,indent=2))
    return 0 if report['status']=='completed' else 2


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('mode',choices=['discover','smoke','benchmark','run'])
    p.add_argument('--root',default='.')
    p.add_argument('--policy',help='Host-approved extension policy (default depends on mode)')
    p.add_argument('--execute',action='store_true',help='Authorize launching the configured trusted local MCP server')
    p.add_argument('--repo',help='Optional real repository; read only explicit committed paths')
    p.add_argument('--allow-file',action='append')
    p.add_argument('--task')
    p.add_argument('--diagnostics',action='store_true',help='Opt in to local raw rejected candidate and observations; may contain sensitive source text')
    p.add_argument('--require-tool',action='append')
    p.add_argument('--require-path',action='append',help='Require a citation to an explicitly approved committed path')
    args=p.parse_args()
    return asyncio.run(execute(args))

if __name__=='__main__': raise SystemExit(main())
