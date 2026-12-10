import { describe, it, expect, vi, beforeEach, afterEach } from 'vitest'
import { mount } from '@vue/test-utils'
import type { Component } from 'vue'
import UserTable from '@/components/UserTable.vue'
it('target behavior',async()=>{const files=import.meta.glob('/src/components/UserEmptyState.vue');const load=files['/src/components/UserEmptyState.vue'];expect(load).toBeDefined();const c=(await load!() as {default:Component}).default;const w=mount(UserTable,{props:{users:[]},global:{stubs:{RouterLink:{template:'<a><slot/></a>'}}}});try{expect(w.getComponent(c).get('[role="status"]').text()).toBe('No users found.');await w.setProps({users:[{id:'U1',name:'Alice',email:'a@b.com',role:'viewer',status:'active',createdAt:'2026-01-01'}]});expect(w.findComponent(c).exists()).toBe(false);expect(w.findAll('thead th').map(x=>x.text())).toEqual(['Name','Email','Role','Status']);expect(w.find('tbody tr').text()).toContain('Alice')}finally{w.unmount()}})
