import { describe, it, expect, vi, beforeEach, afterEach } from 'vitest'
import { mount } from '@vue/test-utils'
import Form from '@/components/UserProfileForm.vue'

it('target behavior', async()=>{const w=mount(Form,{props:{initialName:'A',initialEmail:'a@example.com'}});try{for(const n of [29,30]){await w.get('input[aria-label="Name"]').setValue('X'.repeat(n));expect(w.get('button').attributes('disabled')).toBeUndefined()}await w.get('form').trigger('submit');expect(w.emitted('submit')?.at(-1)).toEqual([{name:'X'.repeat(30),email:'a@example.com'}]);await w.get('input[aria-label="Name"]').setValue('X'.repeat(31));expect(w.get('button').attributes('disabled')).toBeDefined();expect(w.text()).toContain('30');await w.get('form').trigger('submit');expect(w.emitted('submit')).toHaveLength(1)}finally{w.unmount()}})
