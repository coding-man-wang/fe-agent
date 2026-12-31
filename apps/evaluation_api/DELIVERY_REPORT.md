# V0.1 交付记录

- 仅新增 apps/evaluation_api 下的源代码、测试、独立依赖清单、Compose 配置、迁移与文档。
- 采用独立 venv、独立命名表/迁移 version table，不修改根项目 pyproject.toml、uv.lock 或 Agent core。
- 实现 API 设计 9 个路径，单来源白名单导入，逻辑不可变版本，split 查询，Pydantic 响应白名单，holdout requirement 隐藏。
- 现有原生 dataset 模块在适配器中直接使用，实际读取保存的 overlay 完成 adapter 测试。
- PostgreSQL 目标测试未运行（环境禁止 socket）；详见 TEST_REPORT.md。
- 不包含实时运行 Agent、前端工作台、多 Worker、SSE、Redis 和远程部署。
- 建议 Commit：feat(evaluation): 新增 V0.1 评测数据集管理与后端基础
- Git 使用建议：查看 git status / git diff；只 add apps/evaluation_api，避免提交 .env / .venv / 测试产物。
