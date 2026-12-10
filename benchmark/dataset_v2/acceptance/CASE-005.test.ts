import { describe, it, expect, vi, beforeEach, afterEach } from 'vitest'
import { mount, flushPromises } from '@vue/test-utils'
afterEach(()=>{vi.unstubAllEnvs();vi.doUnmock('@/api/requestClient');vi.resetModules()})
it('target behavior',async()=>{vi.stubEnv('VITE_API_MODE','mock');vi.resetModules();const {default:View}=await import('@/views/OrdersView.vue');const {orders}=await import('@/mocks/database');const w=mount(View);try{await vi.waitFor(()=>expect(w.findAll('tbody tr')).toHaveLength(orders.length));expect(w.find('select').exists()).toBe(true);for(const s of ['paid','pending','cancelled','all']){await w.get('select').setValue(s);await vi.waitFor(()=>expect(w.findAll('tbody tr').map(r=>r.findAll('td')[0].text())).toEqual(orders.filter(o=>s==='all'||o.status===s).map(o=>o.id)))} }finally{w.unmount()}
vi.stubEnv('VITE_API_MODE','remote');vi.resetModules();const request=vi.fn().mockResolvedValue([]);vi.doMock('@/api/requestClient',()=>({request}));const {default:Remote}=await import('@/views/OrdersView.vue');const remote=mount(Remote);try{await flushPromises();await remote.get('select').setValue('paid');await flushPromises();expect(request).toHaveBeenCalledWith(expect.objectContaining({method:'GET',url:'/orders',params:expect.objectContaining({status:'paid'})}));expect(request).toHaveBeenCalledTimes(2)}finally{remote.unmount()}})

it('regression: loading, columns and errors',async()=>{
  vi.stubEnv('VITE_API_MODE','remote');vi.resetModules();
  const request=vi.fn().mockRejectedValue(new Error('network failed'));
  vi.doMock('@/api/requestClient',()=>({request}));
  const {default:View}=await import('@/views/OrdersView.vue');
  const w=mount(View);try{expect(w.text()).toContain('Loading');await flushPromises();expect(w.text()).toContain('network failed')}finally{w.unmount()}
  request.mockResolvedValue([{id:'R',userId:'U',total:12,status:'paid'}]);
  const ok=mount(View);try{await flushPromises();expect(ok.findAll('thead th').map(x=>x.text())).toEqual(['ID','User','Total','Status']);expect(ok.findAll('tbody tr')[0].findAll('td').map(x=>x.text())).toEqual(['R','U','$12.00','paid'])}finally{ok.unmount()}
})
