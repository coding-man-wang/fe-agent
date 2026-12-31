# Agent Evaluation Platform V0.1

当前版本：数据集管理与后端基础。不是 FE-Agent 核心版本，也还不是并发评测平台。
本包是**完整 V0.1 应用增量**，不包含原 FE-Agent 核心和数据集。解压至已有 FE-Agent 根目录。不会覆盖 agent_core、benchmark、pyproject.toml 或 uv.lock。需要已安装 v2.0.1/v2.0.1.1 或兼容的后续 dataset_v2.py 及真实 benchmark/dataset_v2。

## 1. 本地数据库，不需要购买云服务

推荐 Windows Docker Desktop 使用 Linux 容器，Compose 将 PostgreSQL 16 映射到 127.0.0.1:55432，持久化卷 eval_pgdata 保存数据。若使用已经安装的本地 PostgreSQL，可以跳过 Compose，创建独立 evaluation 数据库及专用用户，修改应用的 EVAL_DATABASE_URL。不要连接生产数据库。

本期是无用户认证的本地开发服务；不得开放公网、绑定 0.0.0.0、配置公用代理或远程端口映射。默认口令 eval_local_only **仅为本地开发示例**，如修改 Compose 的 EVAL_POSTGRES_PASSWORD、EVAL_POSTGRES_PORT，同时更新 URL；含特殊字符的密码需要 URL 编码。首次创建卷时数据库初始化参数生效，已经存在的卷不会自动改密码。不要为解决登录问题直接删除卷。

## 2. Windows PowerShell 完整启动

在 FE-Agent 根目录（如 D:\project\fe-agent）执行。先检查压缩包只新增 apps/evaluation_api。

```powershell
# 独立 Python 环境，避免修改 FE-Agent 原有 uv.lock 或 .venv
uv venv apps/evaluation_api/.venv --python 3.12
$py = ".\apps\evaluation_api\.venv\Scripts\python.exe"
uv pip install --python $py -r apps/evaluation_api/requirements-dev.txt

# 默认配置适用时可以不复制示例 .env；需要自定义时才复制。
# 不覆盖已有 apps/evaluation_api/.env
# Copy-Item apps/evaluation_api/.env.example apps/evaluation_api/.env
docker compose -f apps/evaluation_api/compose.yaml up -d postgres
docker compose -f apps/evaluation_api/compose.yaml ps

# 等待 PostgreSQL healthy 再迁移
& $py -m alembic -c apps/evaluation_api/alembic.ini upgrade head
& $py -m alembic -c apps/evaluation_api/alembic.ini current
& $py -m uvicorn apps.evaluation_api.main:app --host 127.0.0.1 --port 8010
```

打开 http://127.0.0.1:8010/docs （Swagger）；数据库 ready 应为 200。

另开 PowerShell（FE-Agent 根目录）：

```powershell
$base = "http://127.0.0.1:8010/api/v1"
Invoke-RestMethod "$base/health/live"
Invoke-RestMethod "$base/health/ready"
Invoke-RestMethod "$base/dataset-sources"
$body = @{source_key="fe-agent-v2"} | ConvertTo-Json
$import = Invoke-RestMethod -Method Post -Uri "$base/datasets/import" -ContentType "application/json" -Body $body
$import | ConvertTo-Json
Invoke-RestMethod "$base/datasets"
Invoke-RestMethod "$base/dataset-versions/$($import.version_id)"
Invoke-RestMethod "$base/dataset-versions/$($import.version_id)/cases?split=development&limit=5"
# 同样导入一次，created=False，version_id 不变
Invoke-RestMethod -Method Post -Uri "$base/datasets/import" -ContentType "application/json" -Body $body
```

真实已冻结 v2.0.1.1 数据集应有 24 个 Case，分集 5/11/8，实际以本地 loader 校验结果为准。quality_status=unknown、repository_validation=not_run 是故意保留的，不能说明业务测试/Agent 执行成功。

Linux/macOS：
```bash
uv venv apps/evaluation_api/.venv --python 3.12
PY=apps/evaluation_api/.venv/bin/python
uv pip install --python "$PY" -r apps/evaluation_api/requirements-dev.txt
docker compose -f apps/evaluation_api/compose.yaml up -d postgres
# Wait for health.
"$PY" -m alembic -c apps/evaluation_api/alembic.ini upgrade head
"$PY" -m uvicorn apps.evaluation_api.main:app --host 127.0.0.1 --port 8010
```

停止 API：Ctrl+C。停止数据库：docker compose -f apps/evaluation_api/compose.yaml stop。正常 stop/down 不删除命名卷，不使用 down -v。

## 3. 运行测试

```powershell
$py = ".\apps\evaluation_api\.venv\Scripts\python.exe"
& $py -m pytest apps/evaluation_api/tests -q
```

默认 PostgreSQL 集成测试跳过。启用前，建立**全新独立测试 DB**（测试拒绝非 _test 后缀及存在 public 表的库，防止清除已有数据）：

```powershell
docker compose -f apps/evaluation_api/compose.yaml exec postgres createdb -U eval_user evaluation_v01_test
$env:EVAL_TEST_DATABASE_URL = "postgresql+asyncpg://eval_user:eval_local_only@127.0.0.1:55432/evaluation_v01_test"
& $py -m pytest apps/evaluation_api/tests -vv
Remove-Item Env:EVAL_TEST_DATABASE_URL
```

集成测试会在专用库创建真实 Alembic schema，验证并发导入、相同摘要幂等、版本变化不覆盖、回滚、重启、分页、脱敏和 API 错误；不会清除或自动删除测试 DB。再次执行时使用新的空库名，不要拿工作数据库测。若使用自定义密码/端口同步设置 URL。

原有数据集回归测试应仍使用原 FE-Agent 环境（根目录）：
```powershell
uv run --no-sync python -m pytest tests/test_v2_0_1_dataset.py -q
```

## 4. 调试与学习入口

main.py: router / 请求依赖与响应边界。
service.py: 文件验证→事务→导入结果，先读 adapter 再开始 DB 事务。
adapter.py: 复用 Dataset 与 CaseInput.agent_input()，不复制 Oracle 到平台。
repository.py: PostgreSQL INSERT ON CONFLICT，唯一约束，不采用先查后插。
models.py / migrations/: SQLAlchemy ORM / Alembic schema 迁移。
db.py: 每请求一个 AsyncSession，连接池随应用 lifespan 管理。

查看 ARCHITECTURE.md、TEST_REPORT.md 和源码。V0.1 没有完整前端、Worker、SSE、模型调用或并发评测；Swagger 就是本期验收入口。

## 5. 已知边界

- 原生 loader 读取并验证 manifest 及全部绑定 artifact；不调用 validate_repository、validate_patches、质量校准、Benchmark Runner 或模型。数据来源是受信任本机配置（导入期间不得同时修改文件），不是针对恶意本地并发文件写入的隔离沙箱。
- 真实冻结数据集的 native_dataset_id 同时作为逻辑 key；同 native ID + 不同合法 manifest digest 构成独立版本。未来跨 native ID 的逻辑版本族归并需要新增显式注册规则。
- HTTP 不接收任意路径，仅单个配置来源 fe-agent-v2；路径、Oracle、reference、hidden fixture 不返回。Holdout 用例要求在 API 中隐藏（本地数据库保留 Agent-facing 需求供未来受控调度）。
- 当前无认证，仅本机使用；默认本地数据库/服务，禁止公网。
- 无修改/删除版本接口，逻辑不可变；数据库管理员仍可直接修改数据，不是防篡改存储。
- socket 禁止导致本轮未能启动实际 PostgreSQL 实例，已提供独立 PostgreSQL 集成测试供本地验收。不得把离线 migration SQL 检查当成实际事务验证。
