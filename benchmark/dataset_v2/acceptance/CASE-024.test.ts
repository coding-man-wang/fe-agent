import { describe, it, expect, vi, beforeEach, afterEach } from 'vitest'
import { createPinia, setActivePinia } from 'pinia'
import { useUsersStore } from '@/stores/users'
beforeEach(() => setActivePinia(createPinia()))

it('target behavior',()=>{const s=useUsersStore();s.total=37;s.setPage(2);for(const v of [NaN,Infinity,-Infinity]){s.setPage(v);expect(s.page).toBe(2)}s.setPage(3.9);expect(s.page).toBe(3);s.setPage(-5);expect(s.page).toBe(1);s.setPage(100);expect(s.page).toBe(4)})
