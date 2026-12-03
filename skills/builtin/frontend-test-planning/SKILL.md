---
name: frontend-test-planning
description: Plan frontend unit tests, component tests and browser tests using Vitest and Playwright. Use for testing, verification, 测试, 验证 and regression scenarios.
---
# Test planning workflow
- Translate acceptance criteria into observable behaviors.
- Reuse the project's actual test stack and fixtures; check the real configuration.
- Prefer unit tests for deterministic state transitions and component tests for view interactions.
- Reserve browser tests for behaviors requiring realistic integration.
- Do not invent unavailable mocks or force an unobservable behavior into a test layer.
- A planned test is not a successful executed test.
