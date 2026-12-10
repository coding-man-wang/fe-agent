import { describe, it, expect, vi, beforeEach, afterEach } from 'vitest'
import { mount,flushPromises } from '@vue/test-utils'
import { createRouter,createMemoryHistory } from 'vue-router'
import View from '@/views/UserDetailView.vue'
import { getUser } from '@/api/users'
import type { User } from '@/types/domain'
vi.mock('@/api/users',()=>({getUser:vi.fn()}))
const user=(id:string):User=>({id,name:'Name '+id,email:'a@example.com',role:'viewer',status:'active',createdAt:'2026-01-01'})
it('target behavior',async()=>{const router=createRouter({history:createMemoryHistory(),routes:[{path:'/users/:id',component:View}]});await router.push('/users/A');await router.isReady();let old!:(x:User)=>void;vi.mocked(getUser).mockReset().mockReturnValueOnce(new Promise(r=>{old=r})).mockResolvedValueOnce(user('B'));const w=mount(View,{global:{plugins:[router]}});try{await router.push('/users/B');await flushPromises();expect(getUser).toHaveBeenCalledWith('B');expect(w.text()).toContain('Name B');old(user('A'));await flushPromises();expect(w.text()).not.toContain('Name A');expect((w.get('input[aria-label="Name"]').element as HTMLInputElement).value).toBe('Name B');await w.get('form').trigger('submit');expect(w.text()).toContain('Saved locally');vi.mocked(getUser).mockRejectedValueOnce(new Error('missing user'));await router.push('/users/C');await flushPromises();expect(w.text()).toContain('missing user');expect(w.text()).not.toContain('Saved locally');vi.mocked(getUser).mockResolvedValueOnce(user('D'));await router.push('/users/D');await flushPromises();expect(w.text()).toContain('Name D');expect(w.text()).not.toContain('missing user')}finally{w.unmount()}})
