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

it('target behavior',async()=>{const {store,fetch,wrapper:w}=setup();try{store.keyword='Alice';store.status='disabled';store.page=3;store.pageSize=20;const b=w.findAll('button').find(x=>x.text()==='Reset filters');expect(b).toBeDefined();await b!.trigger('click');await flushPromises();expect([store.keyword,store.status,store.page,store.pageSize]).toEqual(['','all',1,20]);expect(fetch).toHaveBeenCalledTimes(1);expect((w.get('input[aria-label="Search users"]').element as HTMLInputElement).value).toBe('')}finally{w.unmount()}})
