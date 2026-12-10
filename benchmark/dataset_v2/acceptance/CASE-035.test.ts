import { describe, it, expect, vi, beforeEach, afterEach } from 'vitest'
import { mount } from '@vue/test-utils'
import Form from '@/components/UserProfileForm.vue'

it('target behavior',async()=>{const w=mount(Form,{props:{initialName:'Alice',initialEmail:'a@example.com'}});try{await w.get('input[aria-label="Name"]').setValue('X'.repeat(21));expect(w.get('button').attributes('disabled')).toBeDefined();await w.get('form').trigger('submit');expect(w.emitted('submit')).toBeUndefined()}finally{w.unmount()}})
