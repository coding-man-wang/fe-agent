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
import { nextTick } from 'vue'
afterEach(()=>vi.useRealTimers())
it('target behavior',async()=>{vi.useFakeTimers();const {store,fetch,wrapper:w}=setup();try{store.page=3;const input=w.get('input[aria-label="Search users"]');await input.setValue('a');await vi.advanceTimersByTimeAsync(100);await input.setValue('ab');expect((input.element as HTMLInputElement).value).toBe('ab');await vi.advanceTimersByTimeAsync(299);expect(fetch).not.toHaveBeenCalled();expect(store.keyword).toBe('');await vi.advanceTimersByTimeAsync(1);await nextTick();expect(fetch).toHaveBeenCalledTimes(1);expect([store.keyword,store.page]).toEqual(['ab',1])}finally{w.unmount()}})
