import { describe, it, expect, vi, beforeEach, afterEach } from 'vitest'
import { mount } from '@vue/test-utils'
import UserFilters from '@/components/UserFilters.vue'
import { users } from '@/mocks/database'
import { mockListUsers } from '@/mocks/service'
it('target behavior',async()=>{const w=mount(UserFilters,{props:{keyword:'',status:'all'}});try{expect(w.get('select').findAll('option').map(o=>o.attributes('value'))).toEqual(expect.arrayContaining(['all','active','disabled','pending']));await w.get('select').setValue('pending');expect(w.emitted('update:status')?.at(-1)).toEqual(['pending']);expect(w.get('option[value="pending"]').text()).toBe('Pending');const all=await mockListUsers({page:1,pageSize:100,status:'all'});expect(all.total).toBe(users.length);for(const status of ['pending','active','disabled'] as const){const r=await mockListUsers({page:1,pageSize:100,status});expect(r.total).toBeGreaterThan(0);expect(r.items.map(x=>x.id)).toEqual(users.filter(x=>x.status===status).map(x=>x.id))}}finally{w.unmount()}})
