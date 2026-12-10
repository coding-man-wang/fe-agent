import { it, expect } from 'vitest'
import { mount } from '@vue/test-utils'
import type { Component } from 'vue'
import UserTable from '@/components/UserTable.vue'

it('target behavior', async () => {
  const files = import.meta.glob('/src/components/UserEmptyState.vue')
  const load = files['/src/components/UserEmptyState.vue']
  expect(load, 'UserEmptyState component must exist').toBeDefined()
  const component = (await load!() as { default: Component }).default
  const wrapper = mount(UserTable, {
    props: { users: [] },
    global: { stubs: { RouterLink: { template: '<a><slot/></a>' } } },
  })
  try {
    const empty = wrapper.findComponent(component)
    expect(empty.exists(), 'UserTable must render UserEmptyState for empty users').toBe(true)
    // A role on the component root or its descendant is valid. Missing roles
    // must fail a Vitest assertion, not throw a Vue Test Utils lookup error.
    const root = empty.element
    const status = root.matches('[role="status"]')
      ? root
      : root.querySelector('[role="status"]')
    expect(status, 'Empty state must expose role=status').not.toBeNull()
    expect(status?.textContent?.trim()).toBe('No users found.')

    await wrapper.setProps({ users: [{
      id: 'U1', name: 'Alice', email: 'a@b.com', role: 'viewer',
      status: 'active', createdAt: '2026-01-01',
    }] })
    expect(wrapper.findComponent(component).exists()).toBe(false)
    expect(wrapper.findAll('thead th').map(cell => cell.text())).toEqual(['Name', 'Email', 'Role', 'Status'])
    const rows = wrapper.findAll('tbody tr')
    expect(rows).toHaveLength(1)
    expect(rows[0]?.text()).toContain('Alice')
  } finally {
    wrapper.unmount()
  }
})
