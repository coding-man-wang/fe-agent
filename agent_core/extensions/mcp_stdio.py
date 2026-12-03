"""Bounded MCP 2025-06-18 stdio subset. No remote HTTP, server sampling or roots."""
from __future__ import annotations
import asyncio
import os
from pathlib import Path
import sys
from .common import Audit, ExtensionError, decode, encode

VERSION = '2025-06-18'


class StdioMCPClient:
    def __init__(self, command: list[str], cwd: Path, audit: Audit, *, timeout=5.0, max_message_bytes=65536, max_requests=32):
        self.command = command
        self.cwd = cwd
        self.audit = audit
        self.timeout = timeout
        self.max_message_bytes = max_message_bytes
        self.max_requests = max_requests
        self.process = None
        self.lock = asyncio.Lock()
        self.sequence = 0
        self.ready = False
        self.poisoned = False
        self.capabilities = {}

    async def __aenter__(self):
        # A locally installed server is trusted executable code, not sandboxed.
        env = {k:v for k,v in os.environ.items() if k.upper() in {'PATH','SYSTEMROOT','WINDIR','COMSPEC','TEMP','TMP','LANG','LC_ALL'}}
        env['PYTHONUTF8']='1'
        command = [sys.executable,*self.command[1:]] if self.command[0]=='python' else self.command
        self.process = await asyncio.create_subprocess_exec(*command, cwd=self.cwd, env=env, stdin=asyncio.subprocess.PIPE, stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.DEVNULL, limit=self.max_message_bytes)
        try:
            result = await self._rpc('initialize', {'protocolVersion':VERSION,'capabilities':{},'clientInfo':{'name':'fe-agent','version':'1.8'}})
            if result.get('protocolVersion')!=VERSION or not isinstance(result.get('capabilities'),dict) or not isinstance(result.get('serverInfo'),dict):
                raise ExtensionError('unsupported_mcp_handshake')
            self.capabilities = result['capabilities']
            async with asyncio.timeout(self.timeout):
                await self._send({'jsonrpc':'2.0','method':'notifications/initialized'})
            self.ready = True
            self.audit.record('mcp_initialized', protocol=VERSION)
            return self
        except BaseException:
            await self.close()
            raise

    async def __aexit__(self,*args):
        await self.close()

    async def close(self):
        self.ready = False
        if self.process is None:
            return
        proc = self.process
        self.process = None
        if proc.stdin:
            proc.stdin.close()
        # Drain bounded chunks while closing, otherwise a paused stdout pipe can
        # prevent Process.wait() from completing after an oversized response.
        async def drain():
            while await proc.stdout.read(8192):
                pass
        drain_task=asyncio.create_task(drain())
        try:
            try:
                async with asyncio.timeout(1):
                    await proc.wait()
            except TimeoutError:
                if proc.returncode is None:
                    try: proc.kill()
                    except ProcessLookupError: pass
                async with asyncio.timeout(3):
                    await proc.wait()
        finally:
            drain_task.cancel()
            await asyncio.gather(drain_task,return_exceptions=True)
        self.audit.record('mcp_closed', returncode=proc.returncode)

    async def _send(self, message):
        if self.process is None or self.process.returncode is not None:
            raise ExtensionError('mcp_not_connected')
        raw = encode(message)+b'\n'
        if len(raw)>self.max_message_bytes:
            raise ExtensionError('mcp_request_too_large')
        self.process.stdin.write(raw)
        await self.process.stdin.drain()

    async def _rpc(self, method, params):
        async with self.lock:
            if self.poisoned or self.sequence>=self.max_requests:
                raise ExtensionError('mcp_session_unavailable')
            self.sequence += 1
            request_id=self.sequence
            self.audit.record('mcp_request', method=method, request_id=request_id)
            try:
                async with asyncio.timeout(self.timeout):
                    await self._send({'jsonrpc':'2.0','id':request_id,'method':method,'params':params})
                    for _ in range(16):
                        line=await self.process.stdout.readline()
                        if not line or len(line)>self.max_message_bytes or not line.endswith(b'\n'):
                            raise ExtensionError('mcp_invalid_frame')
                        message=decode(line)
                        if not isinstance(message,dict) or message.get('jsonrpc')!='2.0':
                            raise ExtensionError('mcp_invalid_message')
                        # No server-initiated requests or mutable discovery catalogs.
                        if 'method' in message:
                            if 'id' in message or message['method'] not in {'notifications/message','notifications/progress'}:
                                raise ExtensionError('mcp_unsolicited_message')
                            continue
                        if type(message.get('id')) is not int or message['id']!=request_id:
                            raise ExtensionError('mcp_response_id_mismatch')
                        if 'error' in message:
                            raise ExtensionError('mcp_remote_error')
                        if not isinstance(message.get('result'),dict):
                            raise ExtensionError('mcp_invalid_result')
                        self.audit.record('mcp_response',method=method,request_id=request_id,status='ok',bytes=len(line))
                        return message['result']
                    raise ExtensionError('mcp_notification_limit')
            except BaseException as exc:
                # A late response must never be mistaken for a subsequent request.
                self.poisoned=True
                self.audit.record('mcp_response',method=method,request_id=request_id,status='failed',error_type=type(exc).__name__)
                raise

    async def request(self,method,params=None):
        capability=method.split('/')[0]
        if not self.ready or capability not in self.capabilities or method not in {'tools/list','tools/call','resources/list','resources/read','prompts/list','prompts/get'}:
            raise ExtensionError('mcp_method_denied')
        return await self._rpc(method,params or {})

    async def list_all(self, kind: str):
        rows=[]; seen=set(); cursor=None
        for _ in range(8):
            result=await self.request(f'{kind}/list', {'cursor':cursor} if cursor else {})
            page=result.get(kind)
            if not isinstance(page,list) or any(not isinstance(x,dict) for x in page):
                raise ExtensionError('mcp_invalid_catalog')
            rows.extend(page)
            if len(rows)>128:
                raise ExtensionError('mcp_catalog_limit')
            cursor=result.get('nextCursor')
            if cursor is None:
                return rows
            if not isinstance(cursor,str) or not cursor or cursor in seen:
                raise ExtensionError('mcp_invalid_cursor')
            seen.add(cursor)
        raise ExtensionError('mcp_page_limit')
