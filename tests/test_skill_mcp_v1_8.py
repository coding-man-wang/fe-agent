from pathlib import Path
import asyncio
import json
import sys
import pytest
from pydantic import ValidationError
from agent_core.extensions.common import Audit, ExtensionError, decode, safe_file
from agent_core.extensions.skills import SkillRegistry
from agent_core.extensions.host import ExtensionPolicy, ExtensionHost, schema_validator
from agent_core.extensions.mcp_stdio import StdioMCPClient
from agent_core.extensions.runtime import SourceGate, run_extensions, build_dispatcher
from agent_core.runtime.model import RuntimeConfig, Observation
from agent_core.agent.model import ToolCall
from apps.agent_cli.skill_mcp_v1_8 import DEMO_TASK, REQUIRED, ScriptedDemoLLM

ROOT=Path(__file__).resolve().parents[1]
POLICY=ROOT/'examples/v18/policy.json'


def run(coro): return asyncio.run(coro)
def policy(): return ExtensionPolicy.load(POLICY)

def skills(tmp_path, body='body marker', ref='test text'):
    d=tmp_path/'alpha'; (d/'references').mkdir(parents=True)
    (d/'SKILL.md').write_text('---\nname: alpha\ndescription: alpha description\nkeywords: [pagination, 分页]\nreferences: [references/check.md]\n---\n'+body,encoding='utf-8')
    (d/'references/check.md').write_text(ref,encoding='utf-8')
    return d

@pytest.mark.parametrize('query,expected',[('pagination',True),('分页功能',True),('paginationExtra',False),('css',False)])
def test_skill_select(tmp_path,query,expected):
    skills(tmp_path); reg=SkillRegistry(tmp_path,['alpha'],Audit())
    meta=reg.select(query)
    assert bool(meta)==expected and 'body marker' not in str(meta)


def test_skill_progressive(tmp_path):
    skills(tmp_path); reg=SkillRegistry(tmp_path,['alpha'],Audit()); reg.select('分页')
    with pytest.raises(ExtensionError): reg.reference('alpha','references/check.md')
    assert reg.load('alpha')['body']=='body marker'
    assert reg.reference('alpha','references/check.md')['text']=='test text'
    with pytest.raises(ExtensionError): reg.select('pagination')

@pytest.mark.parametrize('path',['../x','/x','C:/x','references/../SKILL.md','references\\check.md','references/check.md/'])
def test_path_denied(tmp_path,path):
    skills(tmp_path)
    with pytest.raises((ExtensionError,OSError)): safe_file(tmp_path,path)

@pytest.mark.parametrize('which',['SKILL.md','references/check.md'])
def test_digest_drift(tmp_path,which):
    d=skills(tmp_path); reg=SkillRegistry(tmp_path,['alpha'],Audit()); reg.select('pagination')
    if which!='SKILL.md': reg.load('alpha')
    (d/which).write_text('changed',encoding='utf-8')
    with pytest.raises(ExtensionError): reg.load('alpha') if which=='SKILL.md' else reg.reference('alpha',which)


def test_unselected(tmp_path):
    skills(tmp_path); reg=SkillRegistry(tmp_path,['alpha'],Audit()); reg.select('css')
    with pytest.raises(ExtensionError): reg.load('alpha')

@pytest.mark.parametrize('extra',['name: alpha','evil: true','description: &a hello\nkeywords: *a'])
def test_bad_metadata(tmp_path,extra):
    d=skills(tmp_path); p=d/'SKILL.md'; p.write_text(p.read_text(encoding='utf-8').replace('\n---\nbody',f'\n{extra}\n---\nbody'),encoding='utf-8')
    with pytest.raises((ExtensionError,ValidationError)): SkillRegistry(tmp_path,['alpha'],Audit())

@pytest.mark.parametrize('schema',[{'type':'string'},{'type':'object','properties':{'a':{'$ref':'https://example.invalid'}}},{'type':'object','properties':{'a':{'type':'not-type'}}}])
def test_bad_schema(schema):
    with pytest.raises(Exception): schema_validator(schema)


def test_json_duplicate():
    with pytest.raises(ExtensionError): decode(b'{"x":1,"x":2}')


def test_policy_deny_untrusted():
    obj=policy().model_dump(); obj['servers'][0]['trusted_read_only']=False
    with pytest.raises(ValidationError): ExtensionPolicy.model_validate(obj)


def test_real_subprocess_all_mcp():
    async def f():
        h=ExtensionHost(policy(),ROOT,DEMO_TASK)
        async with h:
            assert REQUIRED==h.allowed_names
            assert 'not_approved' not in str(h.allowed_names)
            t=h.registry.get('mcp_frontend_contract')
            assert t.to_schema()['parameters']['properties']['arguments']['required']==['domain']
            result=await t.execute({'arguments':{'domain':'users'}})
            assert result['structured']['allowed_page_sizes']==[10,20]
            assert (await h.registry.get('mcp_frontend_resource_rules').execute({}))['uri']=='fe://frontend/rules'
            assert (await h.registry.get('mcp_frontend_prompt_review').execute({'arguments':{'domain':'users'}}))['source']=='mcp_prompt'
            client=h.clients['frontend']; proc=client.process
        assert proc.returncode is not None and not client.ready
        assert any(e['event']=='mcp_closed' for e in h.audit.events)
    run(f())

@pytest.mark.parametrize('args',[{}, {'domain':'orders'},{'domain':10},{'domain':'users','unexpected':True}])
def test_mcp_argument_validation(args):
    async def f():
        async with ExtensionHost(policy(),ROOT,DEMO_TASK) as h:
            before=h.clients['frontend'].sequence
            with pytest.raises(ExtensionError): await h.registry.get('mcp_frontend_contract').execute({'arguments':args})
            assert h.clients['frontend'].sequence==before
    run(f())


def test_dispatcher_unknown_tool():
    async def f():
        async with ExtensionHost(policy(),ROOT,DEMO_TASK) as h:
            dispatcher=build_dispatcher(h,RuntimeConfig())
            result=await dispatcher.execute_batch([ToolCall(id='x',name='not_approved',arguments={})])
            assert not result[0].success and result[0].error_code=='tool_not_allowed'
    run(f())


def test_host_budget_and_close():
    async def f():
        p=policy(); p.max_extension_calls=1
        async with ExtensionHost(p,ROOT,DEMO_TASK) as h:
            t=h.registry.get('skill_load'); await t.execute({'name':'frontend-pagination'})
            with pytest.raises(ExtensionError): await t.execute({'name':'frontend-pagination'})
        with pytest.raises(ExtensionError): await t.execute({'name':'frontend-pagination'})
    run(f())


def test_full_runtime_scripted():
    async def f():
        async with ExtensionHost(policy(),ROOT,DEMO_TASK) as h:
            result=await run_extensions(h,ScriptedDemoLLM(),RuntimeConfig(max_steps=8,max_parallel_tools=1),required=REQUIRED,task=DEMO_TASK)
            assert result.status=='completed', result.model_dump()
            assert result.steps==3 and result.tool_calls==5
            assert all(o.success for o in result.observations)
    run(f())

@pytest.mark.parametrize('call,quote,success,required',[('fake','fact',True,'a'),('id','invented',True,'a'),('id','fact',False,'a'),('id','fact',True,'b')])
def test_gate_rejects(call,quote,success,required):
    obs=Observation(call_id='id',tool_name='a',success=success,data={'text':['fact']})
    content=json.dumps({'findings':[{'call_id':call,'quote':quote,'claim':'claim'}]})
    with pytest.raises(ExtensionError): SourceGate({required})(content,[obs])


def test_gate_valid():
    SourceGate({'a'})(json.dumps({'findings':[{'call_id':'id','quote':'fact','claim':'claim'}]}),[Observation(call_id='id',tool_name='a',success=True,data={'text':['fact']})])

@pytest.mark.parametrize('mode',['timeout','wrong_id','bad_frame','server_request','wrong_version'])
def test_transport_fail_closed(tmp_path,mode):
    p=tmp_path/'server.py'
    p.write_text('''import json,sys,time
mode=sys.argv[1]
for line in sys.stdin:
 r=json.loads(line)
 if 'id' not in r: continue
 i=r['id']
 if r['method']=='initialize':
  result={'protocolVersion':'wrong' if mode=='wrong_version' else '2025-06-18','capabilities':{'tools':{}},'serverInfo':{'name':'test'}}
  print(json.dumps({'jsonrpc':'2.0','id':i,'result':result}),flush=True)
 elif mode=='timeout': time.sleep(5)
 elif mode=='wrong_id': print(json.dumps({'jsonrpc':'2.0','id':i+1,'result':{}}),flush=True)
 elif mode=='server_request': print(json.dumps({'jsonrpc':'2.0','id':99,'method':'sampling/createMessage','params':{}}),flush=True)
 else: print('not json',flush=True)
''')
    async def f():
        client=StdioMCPClient([sys.executable,str(p),mode],tmp_path,Audit(),timeout=5)
        if mode=='wrong_version':
            with pytest.raises(ExtensionError): await client.__aenter__()
            assert client.process is None
            return
        async with client:
            client.timeout=.3
            with pytest.raises(Exception): await client.request('tools/list')
            assert client.poisoned
            with pytest.raises(ExtensionError): await client.request('tools/list')
        assert client.process is None
    run(f())


def test_paginated_catalog(tmp_path):
    p=tmp_path/'server.py'; p.write_text('''import sys,json
for line in sys.stdin:
 r=json.loads(line)
 if 'id' not in r: continue
 if r['method']=='initialize': result={'protocolVersion':'2025-06-18','capabilities':{'tools':{}},'serverInfo':{'name':'test'}}
 elif 'cursor' not in r['params']: result={'tools':[{'name':'a'}],'nextCursor':'next'}
 else: result={'tools':[{'name':'b'}]}
 print(json.dumps({'jsonrpc':'2.0','id':r['id'],'result':result}),flush=True)
''')
    async def f():
        async with StdioMCPClient([sys.executable,str(p)],tmp_path,Audit()) as c: assert await c.list_all('tools')==[{'name':'a'},{'name':'b'}]
    run(f())


def test_repo_quote_and_source_separation():
    obs=Observation(call_id='r',tool_name='read_file',success=True,data={'path':'src/users.ts','start_line':3,'end_line':3,'lines':['const pageSize = 10']})
    valid={'call_id':'r','path':'src/users.ts','line':3,'quote':'pageSize = 10','claim':'default 10'}
    def check(row): SourceGate({'read_file'})(json.dumps({'findings':[row]}),[obs])
    check(valid)
    for bad in ({'path':'other.ts'},{'line':2},{'quote':'pageSize = 20'}):
        with pytest.raises(ExtensionError): check({**valid,**bad})
    external=Observation(call_id='r',tool_name='mcp_tool',success=True,data={'text':['const pageSize = 10']})
    with pytest.raises(ExtensionError): SourceGate({'mcp_tool'})(json.dumps({'findings':[valid]}),[external])


def test_real_git_snapshot_extension_dispatch(tmp_path):
    import subprocess
    from agent_core.runtime.repository import Snapshot, repository_registry
    def git(*args): return subprocess.run(['git','-C',str(tmp_path),*args],check=True,capture_output=True).stdout
    git('init'); git('config','user.email','test@example.invalid'); git('config','user.name','Test')
    (tmp_path/'users.ts').write_text('const pageSize = 10\n'); git('add','users.ts'); git('commit','-m','fixture')
    snapshot=Snapshot.from_git(tmp_path,['users.ts'])
    (tmp_path/'users.ts').write_text('changed outside snapshot\n')
    async def f():
        async with ExtensionHost(policy(),ROOT,DEMO_TASK) as h:
            d=build_dispatcher(h,RuntimeConfig(),base_registry=repository_registry(snapshot),base_allowed={'read_file'})
            result=await d.execute_batch([ToolCall(id='x',name='read_file',arguments={'path':'users.ts'})])
            assert result[0].success and result[0].data['lines']==['const pageSize = 10']
            assert 'mcp_frontend_contract' in {s['name'] for s in d.schemas()}
    run(f())


def test_failed_skill_load_does_not_admit_reference(tmp_path):
    skills(tmp_path,body='x'*1500); reg=SkillRegistry(tmp_path,['alpha'],Audit(),max_payload_bytes=1024); reg.select('分页')
    with pytest.raises(ExtensionError): reg.load('alpha')
    with pytest.raises(ExtensionError): reg.reference('alpha','references/check.md')


def test_required_paths_gate():
    obs=Observation(call_id='a',tool_name='read_file',success=True,data={'path':'a.ts','start_line':1,'end_line':1,'lines':['source']})
    report=json.dumps({'findings':[{'call_id':'a','path':'a.ts','line':1,'quote':'source','claim':'source'}]})
    with pytest.raises(ExtensionError): SourceGate({'read_file'},['a.ts','b.ts'])(report,[obs])


def test_oversized_response_closes_process(tmp_path):
    p=tmp_path/'server.py'; p.write_text('''import sys,json
for line in sys.stdin:
 r=json.loads(line)
 if 'id' not in r: continue
 if r['method']=='initialize': result={'protocolVersion':'2025-06-18','capabilities':{'tools':{}},'serverInfo':{'name':'test'}}
 else: result={'tools':[{'name':'a'*200000}]}
 print(json.dumps({'jsonrpc':'2.0','id':r['id'],'result':result}),flush=True)
''')
    async def f():
        async with StdioMCPClient([sys.executable,str(p)],tmp_path,Audit(),max_message_bytes=1024) as c:
            proc=c.process
            with pytest.raises(Exception): await c.list_all('tools')
            assert c.poisoned
        assert proc.returncode is not None
    run(f())
