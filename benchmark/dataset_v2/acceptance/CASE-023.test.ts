import { describe, it, expect, vi, beforeEach, afterEach } from 'vitest'
import { mount } from '@vue/test-utils'
import Form from '@/components/UserProfileForm.vue'

it('target behavior',async()=>{const w=mount(Form,{props:{initialName:'Alice',initialEmail:'a@example.com'}});try{for(const e of ['bad name@example.com','x@@example.com','x@example','x@ example.com']){await w.get('input[aria-label="Email"]').setValue(e);expect(w.get('button').attributes('disabled')).toBeDefined();await w.get('form').trigger('submit')}expect(w.emitted('submit')).toBeUndefined();await w.get('input[aria-label="Email"]').setValue(' a+b@example.com ');await w.get('form').trigger('submit');expect(w.emitted('submit')?.at(-1)).toEqual([{name:'Alice',email:'a+b@example.com'}])}finally{w.unmount()}})
