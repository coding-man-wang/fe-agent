import { describe, it, expect, vi, beforeEach, afterEach } from 'vitest'
import { createPinia,setActivePinia } from 'pinia'
import { useSessionStore } from '@/stores/session'
it('target behavior',()=>{setActivePinia(createPinia());const s=useSessionStore();expect(s.canManageUsers).toBe(true);s.role='operator';expect(s.canManageUsers).toBe(true);s.role='viewer';expect(s.canManageUsers).toBe(false);expect(s.authenticated).toBe(true)})
