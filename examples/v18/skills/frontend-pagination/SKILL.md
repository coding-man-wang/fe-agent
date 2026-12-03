---
name: frontend-pagination
description: Investigate frontend pagination state, API contract and tests.
keywords: [pagination, pageSize, 分页, 每页]
references: [references/checklist.md]
---
# Pagination review workflow
Check the single source of truth for page and pageSize. Reuse an existing API contract when possible. On pageSize changes, check page reset and reload. Preserve filter state and verify totalPages recalculation. Read the checklist reference for test cases. Do not modify source code during investigation.
