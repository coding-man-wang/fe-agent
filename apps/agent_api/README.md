# WeaveFE Live API · V0.10.1

本阶段提供真实 PostgreSQL 业务数据、FastAPI 接口、数据库版本管理及本地 Compose 启动。现有 FE-Agent 的核心、CLI、根 pyproject.toml / uv.lock 不变；这里是独立 Python 环境。下一阶段再接入真实 Agent、Worker、事件及 Benchmark，不提供假运行接口。

## 1. 应用增量

把本包中的 `apps/agent_api/` 放到 FE-Agent 仓库（例如 `D:\project\fe-agent\apps\agent_api`）。仅添加新目录，不覆盖既有业务代码。另一个 Studio 增量包应用到 weavefe-studio 根目录。

## 2. 本地启动（推荐 Docker Desktop + Compose）

PowerShell，从 FE-Agent 根目录执行：

```powershell
cd apps/agent_api
python bootstrap_env.py
docker compose up -d --build
docker compose ps -a
docker compose logs -f migrate api
```

- bootstrap_env.py 仅创建一次新的 .env 并生成随机凭据，不覆盖现有配置；.env 已忽略。
- PostgreSQL 16 仅在容器内部网络开放；API 仅绑定宿主机 127.0.0.1:8000。
- 初始化时创建非超级管理员角色 weavefe_app，迁移服务成功后才启动 API；种子数据只补齐缺失记录。
- 首次创建数据库的数据卷不会随着容器停止而删除。不要为解决启动错误直接运行 `docker compose down -v`（会删除数据库）。修改数据库密码也不能只修改 .env；已有卷需要按数据库权限管理流程轮换凭据。
- 如果 8000 被占用，修改 .env 的 API_PORT，并同时修改 Studio 的 Vite proxy target（仅本地开发）。

另一个终端：

```powershell
Invoke-RestMethod http://127.0.0.1:8000/healthz/ready
Invoke-RestMethod 'http://127.0.0.1:8000/api/orders?page=1&page_size=20'
```

打开 http://127.0.0.1:8000/docs 查看 OpenAPI。连接失败时先看 migrate / db 日志，不使用 SQLite 或 Mock 伪装数据库可用。

## 3. Windows 本机 PostgreSQL 备用路径

如果 Docker Desktop 尚不可用，可使用已安装的 PostgreSQL 16 与 uv。先在本机 PostgreSQL 中创建专用数据库 `weavefe_dev` 及拥有该库的非超级管理员角色；不要使用现有生产数据库。无需把数据库开放至公网。

```powershell
cd D:\project\fe-agent\apps\agent_api
uv sync --locked
$env:DB_HOST = '127.0.0.1'
$env:DB_PORT = '5432'
$env:DB_NAME = 'weavefe_dev'
$env:DB_USER = 'weavefe_app'
$env:DB_PASSWORD = Read-Host '输入本地数据库密码'
$env:ADMIN_TOKEN = (uv run --locked python -c "import secrets; print(secrets.token_urlsafe(48))").Trim()
uv run --locked python -m weavefe_api.manage migrate-seed
uv run --locked python -m uvicorn weavefe_api.main:create_app --factory --host 127.0.0.1 --port 8000
```

凭据只保存在当前运行环境。支持显式 DATABASE_URL，若此前 PowerShell 设置过 DATABASE_URL，先清除或设置为正确开发库。本机路径不自动读取 FE-Agent 根目录 .env，防止误用模型或其他项目密钥。API_DOCS=0 可关闭 OpenAPI/Swagger。

## 4. 接口

| 方法 | 路径 | 权限 |
| --- | --- | --- |
| GET | /healthz/live | 公开，本地存活 |
| GET | /healthz/ready | 公开，真实数据库版本 |
| GET | /api/orders?keyword=&status=&page=1&page_size=20 | 公开示例数据 |
| GET | /api/orders/{id} | 公开示例数据 |
| GET | /api/customers?keyword=&page=1&page_size=20 | 公开示例数据 |
| GET | /api/customers/{id} | 公开示例数据 |
| GET | /api/auth/me | Bearer 管理员 |
| POST | /api/customers | Bearer 管理员 |
| POST | /api/orders | Bearer 管理员 |
| PATCH | /api/orders/{id}/status | Bearer 管理员 |

status 省略表示全部，合法值为 已完成 / 处理中 / 待支付。金额数据库类型 NUMERIC(12,2)，API 返回数字以兼容 Studio。确切 ID 冲突 409；验证失败 422；找不到 404；数据库异常 503。样本为项目预设的虚构业务数据，禁止将真实隐私业务数据放到公开读接口中。

身份暂用高熵服务端 Bearer token（没有注册、密码登录或用户中心）；管理写入只能通过授权接口，Studio 读取不需要 token。Docker 模式可从本地 .env 获取 ADMIN_TOKEN，不要粘贴给他人或写入 Vite 环境。API 未开放跨域，下一阶段延续同源反代。

### 写入验证（本地 Compose）

```powershell
$token = ((Get-Content .env | Where-Object { $_ -like 'ADMIN_TOKEN=*' }) -replace '^ADMIN_TOKEN=', '')
$headers = @{ Authorization = "Bearer $token" }
Invoke-RestMethod -Method Post -Uri http://127.0.0.1:8000/api/customers -Headers $headers -ContentType 'application/json' -Body (@{id='CUST-DEMO';name='Demo Customer'} | ConvertTo-Json)
Invoke-RestMethod -Method Post -Uri http://127.0.0.1:8000/api/orders -Headers $headers -ContentType 'application/json' -Body (@{id='ORD-DEMO';customer_id='CUST-DEMO';amount=19.99;status='待支付'} | ConvertTo-Json)
Remove-Variable token,headers
```

重复创建返回 409，而不是覆盖；如重试测试请使用新的 ID。也可通过 Swagger 执行。注意 PowerShell 5 中文 JSON 编码：必要时使用 `-Body ([Text.Encoding]::UTF8.GetBytes($json))`。

## 5. 测试

```powershell
uv sync --locked
# 使用专用测试库、拥有 CREATE SCHEMA 权限的测试角色（不是生产库）。
$env:TEST_DATABASE_URL = Read-Host '输入测试 PostgreSQL URL（postgresql+psycopg://...）'
uv run --locked python -m pytest -q
```

测试每例创建随机 schema，结束后仅删除自己的 schema；验证迁移、权限、查询、约束和真实持久化。没有 PostgreSQL 配置会明确失败（不跳过，不替换 SQLite）。测试不调用大模型。

## 6. 版本边界

本地阶段，不是公网生产部署，Compose 尚需在实际 Docker 环境执行验收。没有 Agent run、SSE、Worker、Benchmark 或付费模型调用。数据卷不等于异地备份；云端发布前需补齐 TLS、身份策略、限流、隔离执行、迁移与备份恢复、部署验证。
