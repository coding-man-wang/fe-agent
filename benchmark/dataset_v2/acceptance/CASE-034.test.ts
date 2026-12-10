import { describe, it, expect, vi, beforeEach, afterEach } from 'vitest'
import { mount, flushPromises } from '@vue/test-utils'
import OrdersView from '@/views/OrdersView.vue'
import { listOrders } from '@/api/orders'
import type { Order } from '@/types/domain'
vi.mock('axios',()=>({default:{get:vi.fn().mockRejectedValue(new Error('forbidden direct HTTP'))}}))
vi.mock('@/api/orders', () => ({ listOrders: vi.fn() }))
const data: Order[] = [
  {id:'A',userId:'U1',total:1234.5,status:'paid',createdAt:'2026-02-01'},
  {id:'B',userId:'U2',total:20,status:'pending',createdAt:'2026-02-02'},
  {id:'C',userId:'U3',total:90,status:'cancelled',createdAt:'2026-02-03'},
]
beforeEach(() => { vi.resetAllMocks(); vi.mocked(listOrders).mockResolvedValue(data) })

it('target behavior',async()=>{const w=mount(OrdersView);try{await flushPromises();expect(listOrders).toHaveBeenCalledTimes(1);expect(w.findAll('tbody tr')).toHaveLength(3)}finally{w.unmount()}})
