from __future__ import annotations

import asyncio
import json
from pathlib import Path

import pytest
from pydantic import BaseModel, ValidationError

from agent_core.agent.model import ToolCall
from agent_core.extensions.common import Audit, ExtensionError, encode, digest
from agent_core.extensions.discovery import SkillCatalog, SkillSources, ExtraSkillRoot
from agent_core.extensions.host import ExtensionHost, ExtensionPolicy
from agent_core.extensions.runtime import SourceGate, run_extensions
from agent_core.extensions.workflow import (ActivationGate, inject_task_skill_context,
    prepare_task_skill_context, load_workflow_policy)
from agent_core.llm.base import LLM
from agent_core.llm.model import ChatResponse
from agent_core.runtime.model import Observation, RuntimeConfig

ROOT=Path(__file__).resolve().parents[1]


def make_skill(root, name, description='Vue pagination and state management 分页状态', body='Use exact code evidence.', extra='', ref=True):
    folder=root/name
    folder.mkdir(parents=True,exist_ok=True)
    (folder/'SKILL.md').write_text(f'---\nname: {name}\ndescription: {description}\n{extra}---\n{body}\n',encoding='utf-8')
    if ref:
        (folder/'references').mkdir(exist_ok=True)
        (folder/'references'/'check.md').write_text('Check page reset.',encoding='utf-8')
    return folder


def extras(root, **kwargs):
    return SkillSources(builtin=False,extra_roots=[ExtraSkillRoot(name='team',path=str(root))],**kwargs)


def catalog(tmp_path, policy=None, **kwargs):
    return SkillCatalog(sources=policy or extras(tmp_path),agent_root=tmp_path,audit=Audit(),**kwargs)


def test_standard_minimum_and_optional_fields(tmp_path):
    make_skill(tmp_path,'new-skill',extra='license: MIT\ncompatibility: local\nmetadata:\n  version: "1.2"\nallowed-tools: Bash(git:*)\n')
    c=catalog(tmp_path)
    assert c.catalog()[0]['version']=='1.2'
    assert c.catalog()[0]['name']=='team:new-skill'
    assert 'Use exact code' not in str(c.catalog())
    c.search('pagination')
    assert c.load('team:new-skill')['references']==['references/check.md']
    assert c.reference('team:new-skill','references/check.md')['text']=='Check page reset.'


def test_auto_new_skill_no_code_or_policy_edit(tmp_path):
    policy=extras(tmp_path)
    assert not catalog(tmp_path,policy).entries
    make_skill(tmp_path,'new-skill')
    assert 'team:new-skill' in catalog(tmp_path,policy).entries


def test_source_qualified_collision_and_project_trust(tmp_path,monkeypatch):
    agent=tmp_path/'agent'; home=tmp_path/'home'; project=tmp_path/'project'; external=tmp_path/'team'
    for root in (agent/'skills/builtin',home/'.agents/skills',project/'.agents/skills',external):
        make_skill(root,'common')
    monkeypatch.setattr(Path,'home',classmethod(lambda cls:home))
    s=SkillSources(user=True,trusted_projects=[str(project)],extra_roots=[ExtraSkillRoot(name='team',path=str(external))])
    c=SkillCatalog(sources=s,agent_root=agent,audit=Audit(),project_root=project)
    assert set(c.entries)=={'builtin:common','user:common','project:common','team:common'}
    assert any(e['event']=='skill_name_collision' for e in c.audit.events)
    s.trusted_projects=[]
    c=SkillCatalog(sources=s,agent_root=agent,audit=Audit(),project_root=project)
    assert 'project:common' not in c.entries


def test_trusted_original_repo_can_bind_snapshot(tmp_path):
    origin=tmp_path/'origin'; origin.mkdir()
    snapshot=tmp_path/'snapshot'; make_skill(snapshot/'.agents/skills','repo-skill')
    s=SkillSources(builtin=False,trusted_projects=[str(origin)])
    c=catalog(tmp_path,s,project_root=snapshot,trusted_project_root=origin)
    assert set(c.entries)=={'project:repo-skill'}


def test_dynamic_discovery_from_empty_initial(tmp_path):
    make_skill(tmp_path,'extra-skill','Playwright browser e2e tests')
    c=catalog(tmp_path)
    assert c.select('pagination')==[]
    with pytest.raises(ExtensionError): c.load('team:extra-skill')
    assert c.search('playwright')[0]['name']=='team:extra-skill'
    assert c.load('team:extra-skill')['source']=='skill'


def test_disabled_skill_not_searchable(tmp_path):
    make_skill(tmp_path,'off')
    c=catalog(tmp_path,extras(tmp_path,disabled=['team:off']))
    assert not c.entries and not c.search('pagination')


@pytest.mark.parametrize('name',['BadName','bad--name','bad_underscore','bad-'])
def test_bad_standard_name_rejected_without_blocking_others(tmp_path,name):
    make_skill(tmp_path,name); make_skill(tmp_path,'good')
    c=catalog(tmp_path)
    assert set(c.entries)=={'team:good'}
    assert any(e['event']=='skill_rejected' for e in c.audit.events)


def test_blank_or_duplicate_yaml_rejected(tmp_path):
    make_skill(tmp_path,'bad',description='" "'); make_skill(tmp_path,'dup',extra='name: dup\n'); make_skill(tmp_path,'good')
    assert set(catalog(tmp_path).entries)=={'team:good'}


def test_assets_and_references_automatic_but_scripts_denied(tmp_path):
    d=make_skill(tmp_path,'review')
    (d/'assets').mkdir(); (d/'assets/template.json').write_text('{}')
    (d/'scripts').mkdir(); (d/'scripts/evil.py').write_text('raise Exception()')
    (d/'references/credentials.json').write_text('not for context')
    c=catalog(tmp_path); c.search('pagination'); loaded=c.load('team:review')
    assert set(loaded['references'])=={'references/check.md','assets/template.json'}
    for path in ['scripts/evil.py','../SKILL.md','references/credentials.json','/etc/passwd']:
        with pytest.raises(ExtensionError): c.reference('team:review',path)


def test_symlink_skill_and_resource_ignored(tmp_path):
    root=tmp_path/'root'; outside=tmp_path/'outside'; outside.mkdir()
    d=make_skill(root,'safe'); (outside/'secret.md').write_text('secret')
    try:
        (d/'references/linked.md').symlink_to(outside/'secret.md')
        (root/'linked').symlink_to(d,target_is_directory=True)
    except OSError:
        pytest.skip('symlink creation unavailable')
    c=catalog(root); assert set(c.entries)=={'team:safe'}
    c.search('pagination'); assert c.load('team:safe')['references']==['references/check.md']


def test_root_symlink_denied(tmp_path):
    actual=tmp_path/'actual'; actual.mkdir(); link=tmp_path/'link'
    try: link.symlink_to(actual,target_is_directory=True)
    except OSError: pytest.skip('symlink creation unavailable')
    with pytest.raises(ExtensionError,match='linked_skill_root_denied'): catalog(link)


def test_hash_drift_between_activation_and_injection(tmp_path):
    d=make_skill(tmp_path,'review'); c=catalog(tmp_path); c.search('pagination'); c.load('team:review')
    (d/'references/check.md').write_text('changed')
    with pytest.raises(ExtensionError,match='reference_changed'): c.assert_fresh()


def test_activation_budget(tmp_path):
    make_skill(tmp_path,'alpha'); make_skill(tmp_path,'beta')
    c=catalog(tmp_path,extras(tmp_path,max_activated=1)); c.search('pagination'); c.load('team:alpha')
    with pytest.raises(ExtensionError,match='skill_activation_budget'): c.load('team:beta')


def test_discovery_budget(tmp_path):
    make_skill(tmp_path,'large',body='a'*2000)
    with pytest.raises(ExtensionError,match='skill_discovery_budget'): catalog(tmp_path,extras(tmp_path,max_discovery_bytes=1024))


def test_payload_budget_atomic(tmp_path):
    make_skill(tmp_path,'large',body='a'*1500)
    c=SkillCatalog(sources=extras(tmp_path),agent_root=tmp_path,audit=Audit(),max_payload_bytes=1024)
    c.search('pagination')
    with pytest.raises(ExtensionError,match='skill_context_budget'): c.load('team:large')
    assert not c.loaded and c.loaded_bytes==0


class Task(BaseModel):
    task_id: str='TASK-1'
    task_type: str='code_change'
    title: str='pagination'
    objective: str='check state'


class Messages(BaseModel):
    system_message: str='base system'
    user_message: str='{"task_id":"TASK-1","engineering_rules":["keep API"],"change_surface":{"implementation_targets":["a.ts"]},"code_context":[]}'


class ScriptLLM(LLM):
    def __init__(self, mode='dynamic'):
        self.n=0;self.mode=mode;self.requests=[]
    async def chat(self,request):
        self.n+=1;self.requests.append(request)
        calls=[];content=''
        if self.mode=='none': content='{"use_skills":[]}'
        elif self.mode=='forge': content='{"use_skills":["team:review"]}'
        elif self.n==1: calls=[ToolCall(id='search',name='search_skills',arguments={'query':'pagination'})]
        elif self.n==2: calls=[ToolCall(id='load',name='skill_load',arguments={'name':'team:review'})]
        elif self.n==3: calls=[ToolCall(id='ref',name='skill_reference',arguments={'name':'team:review','path':'references/check.md'})]
        else: content='{"use_skills":["team:review"]}'
        return ChatResponse(content=content,tool_calls=calls,prompt_tokens=50,completion_tokens=20,total_tokens=70)


def prepare(tmp_path,llm,task=None):
    root=tmp_path/'skills';root.mkdir(exist_ok=True)
    make_skill(root,'review')
    policy=ExtensionPolicy(skill_sources=extras(root))
    return asyncio.run(prepare_task_skill_context(policy=policy,agent_root=tmp_path,project_root=tmp_path,trusted_project_root=tmp_path,task=task or Task(),revision='a'*40,llm=llm,audit_root=tmp_path/'audit'))


def test_actual_runtime_dynamic_activation_and_messages(tmp_path):
    llm=ScriptLLM();ctx=prepare(tmp_path,llm,Task(title='unrelated'))
    assert llm.n==4 and ctx['activated_skills']==['team:review']
    assert 'Use exact code evidence.' not in llm.requests[0].messages[0].content
    assert len(ctx['artifacts'])==2
    before=Messages(); after=inject_task_skill_context(before,ctx,task_id='TASK-1',revision='a'*40)
    a=json.loads(after.user_message); b=json.loads(before.user_message)
    assert a.pop('skill_context')==ctx and a==b
    assert digest(encode(after.model_dump()))!=digest(encode(before.model_dump()))
    summary=json.loads(next((tmp_path/'audit').rglob('summary.json')).read_text(encoding='utf-8'))
    assert summary['status']=='prepared' and summary['tool_calls']==3 and summary['context_sha256']==digest(encode(ctx))
    assert 'Use exact code' not in str(summary)


def test_optional_no_activation_does_not_change_message(tmp_path):
    assert prepare(tmp_path,ScriptLLM('none')) is None
    m=Messages(); assert inject_task_skill_context(m,None,task_id='TASK-1',revision='a'*40) is m


def test_forged_activation_blocks(tmp_path):
    with pytest.raises(ExtensionError,match='task_skill_activation_blocked'): prepare(tmp_path,ScriptLLM('forge'))
    summary=json.loads(next((tmp_path/'audit').rglob('summary.json')).read_text(encoding='utf-8'))
    assert summary['status']=='failed'


def test_empty_catalog_no_model_call(tmp_path):
    root=tmp_path/'empty';root.mkdir();llm=ScriptLLM()
    ctx=asyncio.run(prepare_task_skill_context(policy=ExtensionPolicy(skill_sources=extras(root)),agent_root=tmp_path,project_root=tmp_path,trusted_project_root=tmp_path,task=Task(),revision='a'*40,llm=llm,audit_root=tmp_path/'audit'))
    assert ctx is None and llm.n==0


def test_task_revision_identity(tmp_path):
    ctx=prepare(tmp_path,ScriptLLM())
    with pytest.raises(ExtensionError): inject_task_skill_context(Messages(),ctx,task_id='TASK-2',revision='a'*40)
    with pytest.raises(ExtensionError): inject_task_skill_context(Messages(),ctx,task_id='TASK-1',revision='b'*40)


def test_workflow_mcp_not_allowed(tmp_path):
    policy=ExtensionPolicy.load(ROOT/'examples/v18/policy.json')
    p=tmp_path/'policy.json'; p.write_bytes(encode(policy.model_dump(mode='json')))
    with pytest.raises(ExtensionError): load_workflow_policy(p)


def test_generic_source_gate_no_fixture_required():
    SourceGate(set())('{"findings":[],"unresolved_questions":[]}',[])
    with pytest.raises(ExtensionError): SourceGate({'mcp_frontend_contract'})('{"findings":[],"unresolved_questions":[]}',[])


def test_discovery_no_legacy_or_model_permission(tmp_path):
    make_skill(tmp_path,'review',extra='allowed-tools: Bash(git:*)\n')
    async def check():
        async with ExtensionHost(ExtensionPolicy(skill_sources=extras(tmp_path)),tmp_path,'unrelated') as host:
            assert host.allowed_names=={'search_skills','skill_load','skill_reference'}
            assert host.selected==[]
            r=await host.registry.get('search_skills').execute({'query':'pagination'})
            assert r['candidates'][0]['name']=='team:review'
            assert (await host.registry.get('skill_load').execute({'name':'team:review'}))['source']=='skill'
    asyncio.run(check())


def test_real_git_worktree_project_skill_revision(tmp_path):
    import subprocess
    origin=tmp_path/'origin'; origin.mkdir()
    def git(*args):
        return subprocess.run(['git','-C',str(origin),*args],check=True,capture_output=True).stdout
    git('init'); git('config','user.email','test@example.invalid'); git('config','user.name','Test')
    d=make_skill(origin/'.agents/skills','project-review',body='Committed skill guidance.')
    git('add','.agents/skills'); git('commit','-m','skill fixture')
    revision=git('rev-parse','HEAD').decode().strip()
    snapshot=tmp_path/'snapshot'; git('worktree','add','--detach',str(snapshot),revision)
    try:
        (d/'SKILL.md').write_text('Uncommitted changes',encoding='utf-8')
        s=SkillSources(builtin=False,trusted_projects=[str(origin)])
        c=SkillCatalog(sources=s,agent_root=tmp_path,audit=Audit(),project_root=snapshot,trusted_project_root=origin)
        c.search('pagination')
        assert c.load('project:project-review')['body'].strip()=='Committed skill guidance.'
    finally:
        git('worktree','remove','--force',str(snapshot))


def test_generic_runtime_no_required_fixture_tools(tmp_path):
    class NoneLLM(LLM):
        async def chat(self,request):
            assert 'mcp_frontend_contract' not in request.messages[0].content
            return ChatResponse(content='{"findings":[],"unresolved_questions":[]}',prompt_tokens=10,completion_tokens=10,total_tokens=20)
    async def check():
        async with ExtensionHost(ExtensionPolicy(skill_sources=SkillSources(builtin=False)),tmp_path,'unrelated') as host:
            result=await run_extensions(host,NoneLLM(),RuntimeConfig(),task='unrelated')
            assert result.status=='completed' and result.tool_calls==0
    asyncio.run(check())


def test_activation_duplicate_rejected():
    obs=Observation(call_id='a',tool_name='skill_load',success=True,data={'source':'skill','name':'team:review'})
    with pytest.raises(ExtensionError):
        ActivationGate(2)('{"use_skills":["team:review","team:review"]}',[obs])
