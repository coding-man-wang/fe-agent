import { describe, it, expect, vi, beforeEach, afterEach } from 'vitest'
import { mount, flushPromises } from '@vue/test-utils'
import OrdersView from '@/views/OrdersView.vue'
import { listOrders } from '@/api/orders'
import type { Order } from '@/types/domain'
vi.mock('@/api/orders', () => ({ listOrders: vi.fn() }))
const data: Order[] = [
  {id:'A',userId:'U1',total:1234.5,status:'paid',createdAt:'2026-02-01'},
  {id:'B',userId:'U2',total:20,status:'pending',createdAt:'2026-02-02'},
  {id:'C',userId:'U3',total:90,status:'cancelled',createdAt:'2026-02-03'},
]
beforeEach(() => { vi.resetAllMocks(); vi.mocked(listOrders).mockResolvedValue(data) })
import type { Component } from 'vue'
it('target behavior',async()=>{const files=import.meta.glob('/src/components/OrderStatusFilter.vue');const load=files['/src/components/OrderStatusFilter.vue'];expect(load).toBeDefined();const component=(await load!() as {default:Component}).default;const c=mount(component,{props:{status:'paid'}});try{expect((c.get('select').element as HTMLSelectElement).value).toBe('paid');await c.get('select').setValue('pending');expect(c.emitted('update:status')?.at(-1)).toEqual(['pending']);await c.setProps({status:'cancelled'});expect((c.get('select').element as HTMLSelectElement).value).toBe('cancelled')}finally{c.unmount()};const w=mount(OrdersView);try{await flushPromises();const sel=w.getComponent(component).get('select');expect(w.findAll('thead th').map(x=>x.text())).toEqual(['ID','User','Total','Status']);expect(w.findAll('tbody tr')).toHaveLength(3);for(const s of ['paid','pending','cancelled','all']){await sel.setValue(s);expect(w.findAll('tbody tr').map(x=>x.findAll('td')[0].text())).toEqual(data.filter(x=>s==='all'||x.status===s).map(x=>x.id))}expect(listOrders).toHaveBeenCalledTimes(1)}finally{w.unmount()}})

it('regression: loading and request error',async()=>{vi.mocked(listOrders).mockRejectedValueOnce(new Error('network failed'));const w=mount(OrdersView);try{expect(w.text()).toContain('Loading');await flushPromises();expect(w.text()).toContain('network failed');expect(w.findAll('tbody tr')).toHaveLength(0)}finally{w.unmount()}})
