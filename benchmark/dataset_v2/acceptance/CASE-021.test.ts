import { describe, it, expect, vi, beforeEach, afterEach } from 'vitest'
import { createPinia, setActivePinia } from 'pinia'
import { useUsersStore } from '@/stores/users'
beforeEach(() => setActivePinia(createPinia()))
import { listUsers } from '@/api/users'
import type { User,PageResult } from '@/types/domain'
vi.mock('@/api/users',()=>({listUsers:vi.fn()}))
function deferred<T>(){let resolve!:(x:T)=>void;let reject!:(x:Error)=>void;const promise=new Promise<T>((a,b)=>{resolve=a;reject=b});return {promise,resolve,reject}}
const result=(id:string):PageResult<User>=>({items:[{id,name:id,email:'a@b.com',role:'viewer',status:'active',createdAt:'2026-01-01'}],total:1,page:1,pageSize:10})
it('target behavior',async()=>{const s=useUsersStore();const a=deferred<PageResult<User>>(),b=deferred<PageResult<User>>();vi.mocked(listUsers).mockReset().mockReturnValueOnce(a.promise).mockReturnValueOnce(b.promise);const p1=s.fetchUsers();const p2=s.fetchUsers();a.resolve(result('old'));await p1;expect(s.loading).toBe(true);b.resolve(result('new'));await p2;expect(s.items[0].id).toBe('new');expect(s.loading).toBe(false);const c=deferred<PageResult<User>>(),d=deferred<PageResult<User>>();vi.mocked(listUsers).mockReturnValueOnce(c.promise).mockReturnValueOnce(d.promise);const p3=s.fetchUsers(),p4=s.fetchUsers();d.resolve(result('latest'));await p4;c.reject(new Error('stale error'));await p3;expect(s.error).toBe('');expect(s.items[0].id).toBe('latest')})
