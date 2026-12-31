# V0.1 实际测试报告

## 验证基线
- 取回用户保存的 FE-Agent v2.0.1 源码覆盖包，在隔离临时目录应用 v2.0.1.1 overlay；不打包、不覆盖用户 Agent 原始源码或数据集。
- 原生 Dataset / CaseInput.agent_input() 实际运行；manifest SHA256: 07c86afef79610f0fbae1f86e65a1ce05405bd028bdce96bda0a3c40a2a0d793。
- 实际数据集 24 Case，regression/development/holdout = 5/11/8。
- 本地真实完整 FE-Agent 仓库、Benchmark Web 及其依赖没有挂载，本报告不代表该仓库全量回归。
- Python 3.12.16；实测 FastAPI 0.141.1、SQLAlchemy 2.1.10、asyncpg 0.32.0、Alembic 1.20.1、Pydantic 2.13.4、pytest 9.2.0、httpx 0.28.1。
- 无任何模型、Embedding、Rerank 或 Benchmark 执行请求。

## 结果
| 验证 | 结果 |
|---|---|
| V0.1 pytest（真实数据集 adapter + HTTP 入口 + 服务层） | 11 passed / 1 skipped |
| 原生 tests/test_v2_0_1_dataset.py 回归（覆盖包） | 34 passed / 1 skipped，缺完整原生兼容模块 |
| compileall | 通过 |
| Alembic PostgreSQL upgrade head --sql | 通过：生成 3 表、唯一约束、索引及独立版本表；未向数据库执行 |
| OpenAPI | 9 个路径，成功生成 |
| 实际 PostgreSQL 集成 | 未执行：本环境创建 UNIX socket 失败（PermissionError: Operation not permitted） |
| Docker Compose / Windows 本地命令 | 未在当前环境实际启动，需要本地验收 |

服务层测试使用显式 fixture / stub 测试调用顺序和校验失败时不开始事务，不能替代实际数据库测试。模型依赖产生弃用警告，未造成失败。

## 待本地验证
按 README 的 PostgreSQL 集成步骤，在全新独立 *_test 库执行 test_postgres.py。该测试实际执行迁移、同时初次导入、重复导入、版本变化、回滚、应用重建、分页和响应隔离。当前已编写但未在 PostgreSQL 上执行，不能声称数据库事务和并发安全已实证。

如果本地 manifest 与历史不一致，使用本地 Dataset 的真实验证结果，不将历史 digest 写死为生产要求。
