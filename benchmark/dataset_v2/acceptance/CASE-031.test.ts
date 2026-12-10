import { describe, it, expect, vi, beforeEach, afterEach } from 'vitest'
import { mount } from '@vue/test-utils'
import PaginationBar from '@/components/PaginationBar.vue'
it('target behavior',async()=>{const w=mount(PaginationBar,{props:{page:1,totalPages:3}});try{expect(w.findAll('button')[0].attributes('disabled')).toBeDefined();expect(w.findAll('button')[1].attributes('disabled')).toBeUndefined();await w.findAll('button')[1].trigger('click');expect(w.emitted('change')?.at(-1)).toEqual([2]);await w.setProps({page:3});expect(w.findAll('button')[1].attributes('disabled')).toBeDefined();await w.findAll('button')[0].trigger('click');expect(w.emitted('change')?.at(-1)).toEqual([2])}finally{w.unmount()}})
