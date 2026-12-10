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

it('target behavior',async()=>{const files=import.meta.glob('/src/composables/useOrderSorting.ts');expect(files['/src/composables/useOrderSorting.ts']).toBeDefined();const w=mount(OrdersView);try{await flushPromises();const ids=()=>w.findAll('tbody tr').map(r=>r.findAll('td')[0].text());expect(ids()).toEqual(['A','B','C']);const select=w.get('select[aria-label="Sort total"]');for(const [v,want] of [['asc',['B','C','A']],['desc',['A','C','B']],['none',['A','B','C']]] as const){await select.setValue(v);expect(ids()).toEqual(want);expect(data.map(x=>x.id)).toEqual(['A','B','C'])}expect(listOrders).toHaveBeenCalledTimes(1)}finally{w.unmount()}})
