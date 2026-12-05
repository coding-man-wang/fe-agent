import { flushPromises, mount } from '@vue/test-utils'
import { beforeEach, describe, expect, it, vi } from 'vitest'
import type { Order } from '@/types/domain'
import OrdersView from '@/views/OrdersView.vue'
import OrderStatusFilter from '@/components/OrderStatusFilter.vue'
import { listOrders } from '@/api/orders'

vi.mock('@/api/orders', () => ({ listOrders: vi.fn() }))
const orders: Order[] = [
  { id: 'o-1', userId: 'u-1', total: 12, status: 'pending', createdAt: '2025-01-01' },
  { id: 'o-2', userId: 'u-2', total: 34, status: 'paid', createdAt: '2025-01-02' },
  { id: 'o-3', userId: 'u-3', total: 56, status: 'cancelled', createdAt: '2025-01-03' },
]

describe('CASE-016 hidden acceptance', () => {
  beforeEach(() => {
    vi.resetAllMocks()
    vi.mocked(listOrders).mockResolvedValue(orders)
  })

  it('creates a controlled reusable status component', async () => {
    const wrapper = mount(OrderStatusFilter, { props: { status: 'paid' } })
    const select = wrapper.get('select')
    expect((select.element as HTMLSelectElement).value).toBe('paid')
    expect(select.findAll('option').map(option => (option.element as HTMLOptionElement).value).sort()).toEqual(['all', 'cancelled', 'paid', 'pending'])
    await select.setValue('cancelled')
    expect(wrapper.emitted('update:status')?.at(-1)).toEqual(['cancelled'])
    await wrapper.setProps({ status: 'pending' })
    expect((select.element as HTMLSelectElement).value).toBe('pending')
    wrapper.unmount()
  })

  it('integrates the new component and filters locally without additional requests', async () => {
    const wrapper = mount(OrdersView)
    await flushPromises()
    const filter = wrapper.getComponent(OrderStatusFilter)
    const select = filter.get('select')
    expect((select.element as HTMLSelectElement).value).toBe('all')
    expect(wrapper.findAll('thead th').map(cell => cell.text())).toEqual(['ID', 'User', 'Total', 'Status'])
    expect(wrapper.findAll('tbody tr')).toHaveLength(3)
    for (const status of ['pending', 'paid', 'cancelled']) {
      await select.setValue(status)
      await flushPromises()
      const rows = wrapper.findAll('tbody tr')
      expect(rows).toHaveLength(1)
      expect(rows[0].findAll('td')[3].text()).toBe(status)
    }
    await select.setValue('all')
    await flushPromises()
    expect(wrapper.findAll('tbody tr')).toHaveLength(3)
    expect(listOrders).toHaveBeenCalledTimes(1)
    wrapper.unmount()
  })

  it('preserves failed request handling', async () => {
    vi.mocked(listOrders).mockRejectedValueOnce(new Error('network failed'))
    const wrapper = mount(OrdersView)
    expect(wrapper.text()).toContain('Loading')
    await flushPromises()
    expect(wrapper.text()).toContain('network failed')
    expect(wrapper.findAll('tbody tr')).toHaveLength(0)
    wrapper.unmount()
  })
})
