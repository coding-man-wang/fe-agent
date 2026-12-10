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

it('target behavior',async()=>{vi.mocked(listOrders).mockResolvedValueOnce([]);const a=mount(OrdersView);try{expect(a.text()).not.toContain('No orders found.');await flushPromises();expect(a.text()).toContain('No orders found.');expect(a.findAll('tbody tr')).toHaveLength(0)}finally{a.unmount()};const b=mount(OrdersView);try{await flushPromises();expect(b.text()).not.toContain('No orders found.');expect(b.findAll('tbody tr')).toHaveLength(3)}finally{b.unmount()};vi.mocked(listOrders).mockRejectedValueOnce(new Error('offline'));const c=mount(OrdersView);try{await flushPromises();expect(c.text()).toContain('offline');expect(c.text()).not.toContain('No orders found.')}finally{c.unmount()}})
