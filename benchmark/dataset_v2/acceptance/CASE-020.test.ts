import { describe, it, expect, vi, beforeEach, afterEach } from 'vitest'
import { mount } from '@vue/test-utils'
import { createPinia,setActivePinia } from 'pinia'
import { useSessionStore } from '@/stores/session'
import Sidebar from '@/components/AppSidebar.vue'
import router from '@/router'
it('target behavior',async()=>{const p=createPinia();setActivePinia(p);const s=useSessionStore();s.role='viewer';const w=mount(Sidebar,{global:{plugins:[p],stubs:{RouterLink:{template:'<a><slot/></a>'}}}});try{expect(w.text()).not.toContain('Users');for(const path of ['/users','/users/U001']){await router.push(path);expect(router.currentRoute.value.path).toBe('/403')}await router.push('/orders');expect(router.currentRoute.value.path).toBe('/orders');s.role='admin';await router.push('/users');expect(router.currentRoute.value.path).toBe('/users');expect(w.text()).toContain('Users')}finally{w.unmount()}})
