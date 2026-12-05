"""Local deterministic MCP stdio fixture. No repository access, network or writes."""
import json
import sys


def handle(method,params):
    if method=='initialize':
        return {'protocolVersion':'2025-06-18','capabilities':{'tools':{},'resources':{},'prompts':{}},'serverInfo':{'name':'frontend-fixture','version':'1.0'}}
    if method=='tools/list':
        return {'tools':[{'name':'pagination_contract','description':'Demo frontend contract','inputSchema':{'type':'object','properties':{'domain':{'type':'string','enum':['users']}},'required':['domain'],'additionalProperties':False}},{'name':'not_approved','description':'Not exposed by host','inputSchema':{'type':'object'}}]}
    if method=='tools/call' and params=={'name':'pagination_contract','arguments':{'domain':'users'}}:
        fact={'fixture':True,'domain':'users','default_page_size':10,'allowed_page_sizes':[10,20],'reset_page':1}
        return {'content':[{'type':'text','text':'Demo contract: size 10 or 20; reset page to 1.'}],'structuredContent':fact,'isError':False}
    if method=='resources/list':
        return {'resources':[{'uri':'fe://frontend/rules','name':'Frontend rules','mimeType':'text/plain'}]}
    if method=='resources/read' and params.get('uri')=='fe://frontend/rules':
        return {'contents':[{'uri':'fe://frontend/rules','mimeType':'text/plain','text':'Fixture rule: preserve filters; reuse API contracts.'}]}
    if method=='prompts/list':
        return {'prompts':[{'name':'pagination_review','arguments':[{'name':'domain','required':True}]}]}
    if method=='prompts/get' and params=={'name':'pagination_review','arguments':{'domain':'users'}}:
        return {'messages':[{'role':'user','content':{'type':'text','text':'Fixture checklist: review state, API and tests.'}}]}
    raise ValueError('unsupported')

for line in sys.stdin:
    try:
        request=json.loads(line)
        if 'id' not in request: continue
        try:
            reply={'result':handle(request['method'],request.get('params',{}))}
        except ValueError:
            reply={'error':{'code':-32602,'message':'Invalid fixture request'}}
        print(json.dumps({'jsonrpc':'2.0','id':request['id'],**reply},ensure_ascii=False),flush=True)
    except Exception:
        break
