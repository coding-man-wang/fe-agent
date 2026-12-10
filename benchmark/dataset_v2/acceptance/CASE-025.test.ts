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

it('target behavior',async()=>{const files=import.meta.glob('/src/components/formatOrderTotal.ts');const load=files['/src/components/formatOrderTotal.ts'];expect(load).toBeDefined();const {formatOrderTotal}=await load!() as {formatOrderTotal:(n:number)=>string};expect([formatOrderTotal(1234.5),formatOrderTotal(0),formatOrderTotal(12.5)]).toEqual(['$1,234.50','$0.00','$12.50']);const w=mount(OrdersView);try{await flushPromises();expect(w.findAll('tbody tr')[0].findAll('td')[2].text()).toBe('$1,234.50');expect(listOrders).toHaveBeenCalledTimes(1);expect(data[0].total).toBe(1234.5)}finally{w.unmount()}})
