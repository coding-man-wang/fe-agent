import { describe, it, expect, vi, beforeEach, afterEach } from 'vitest'
import { mount } from '@vue/test-utils'
import Form from '@/components/UserProfileForm.vue'

it('target behavior',async()=>{const w=mount(Form,{props:{initialName:'Al',initialEmail:'a@example.com'}});try{for(const name of [' A ','','   ']){await w.get('input[aria-label="Name"]').setValue(name);expect(w.get('button').attributes('disabled')).toBeDefined()}await w.get('input[aria-label="Name"]').setValue(' Ab ');await w.get('form').trigger('submit');expect(w.emitted('submit')?.at(-1)).toEqual([{name:'Ab',email:'a@example.com'}]);await w.get('input[aria-label="Name"]').setValue('A'.repeat(21));expect(w.get('button').attributes('disabled')).toBeDefined()}finally{w.unmount()}})
