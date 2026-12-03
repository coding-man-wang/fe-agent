---
name: frontend-code-review
description: Review frontend code changes for correctness, Vue component boundaries, TypeScript contracts, accessibility and regression risks. Use for code review or 前端代码审查.
metadata:
  version: '1.0'
---
# Review workflow
- Compare intended behavior against acceptance criteria and current source evidence.
- Preserve public contracts unless the task explicitly authorizes their change.
- Check loading, error and empty states, accessibility and state ownership where relevant.
- Identify findings with real source paths and evidence. Do not claim tests have run unless execution evidence exists.
- Use only permitted verification commands and approved changes.
