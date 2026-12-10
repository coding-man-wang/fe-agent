import { describe, it, expect, vi, beforeEach, afterEach } from 'vitest'
import { mount } from '@vue/test-utils'
import { createPinia,setActivePinia } from 'pinia'
import Header from '@/components/AppHeader.vue'
import { useSessionStore } from '@/stores/session'
it('target behavior',async()=>{const p=createPinia();setActivePinia(p);const s=useSessionStore();s.userName='Other';s.role='viewer';s.authenticated=false;const w=mount(Header,{global:{plugins:[p]}});try{expect(w.text()).toContain('Other');const b=w.findAll('button').find(x=>x.text()==='Reset session');expect(b).toBeDefined();await b!.trigger('click');expect([s.userName,s.role,s.authenticated,s.canManageUsers]).toEqual(['Benchmark Admin','admin',true,true]);expect(w.text()).toContain('Benchmark Admin');expect(w.text()).toContain('admin')}finally{w.unmount()}})
