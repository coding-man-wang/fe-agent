import { describe, it, expect, vi, beforeEach, afterEach } from 'vitest'
import { createPinia, setActivePinia } from 'pinia'
import { useUsersStore } from '@/stores/users'
beforeEach(() => setActivePinia(createPinia()))

it('target behavior',()=>{const s=useUsersStore();s.pageSize=20;s.page=3;s.setKeyword('Alice');expect([s.keyword,s.page,s.pageSize]).toEqual(['Alice',1,20]);s.page=2;s.setStatus('disabled');expect([s.status,s.page,s.pageSize]).toEqual(['disabled',1,20])})
