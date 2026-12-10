import { describe, it, expect, vi, beforeEach, afterEach } from 'vitest'
import { mount, flushPromises } from '@vue/test-utils'
import { createPinia, setActivePinia } from 'pinia'
import UsersView from '@/views/UsersView.vue'
import { useUsersStore } from '@/stores/users'
function setup() {
  const pinia=createPinia(); setActivePinia(pinia)
  const store=useUsersStore(); const fetch=vi.spyOn(store,'fetchUsers').mockResolvedValue(undefined)
  const wrapper=mount(UsersView,{global:{plugins:[pinia],stubs:{RouterLink:true}}})
  fetch.mockClear(); return {store,fetch,wrapper}
}

it('target behavior',async()=>{const {store,fetch,wrapper:w}=setup();try{expect(store.pageSize).toBe(10);store.total=37;store.page=2;store.keyword='X';store.status='active';const select=w.findAll('select').find(x=>x.findAll('option').map(o=>o.attributes('value')).includes('20'));expect(select).toBeDefined();await select!.setValue('20');await flushPromises();expect([store.pageSize,store.page,store.totalPages,store.keyword,store.status]).toEqual([20,1,2,'X','active']);expect(fetch).toHaveBeenCalledTimes(1);store.page=2;await select!.setValue('10');expect([store.pageSize,store.page,store.totalPages]).toEqual([10,1,4]);expect(fetch).toHaveBeenCalledTimes(2)}finally{w.unmount()}})
