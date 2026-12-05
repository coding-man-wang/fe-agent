# FE-Agent

**一个面向前端软件研发的 Coding Agent（编码智能体）。**

FE-Agent 将自然语言需求转换为可执行的研发任务，结合仓库源码、项目规范和工具调用，完成代码调查、修改范围分析、补丁生成及测试验证。它不仅关注 AI 能否生成代码，也关注代码是否改得正确、是否超出授权范围，以及执行过程能否被检查和追溯。

项目使用 Python 开发，提供命令行入口，并通过独立的 [前端 Benchmark 仓库](https://github.com/coding-man-wang/fe-agent-benchmark-web) 验证研发任务的执行效果。

![Python](https://img.shields.io/badge/Python-3.12%2B-blue?logo=python&logoColor=white) ![uv](https://img.shields.io/badge/Package%20manager-uv-purple) ![LLM](https://img.shields.io/badge/LLM-OpenAI%20compatible-16836a) ![MCP](https://img.shields.io/badge/Extensions-Skill%20%2F%20MCP-555555)

## 1. 项目介绍

在实际前端项目中，一个看似简单的需求，例如“用户列表支持每页显示 10 或 20 条数据”，可能涉及页面组件、状态管理、接口参数、公共组件以及测试用例。

直接将需求交给大模型，容易遇到以下问题：找不到关键代码、引入过多无关上下文、修改不该修改的文件，或在没有完成验证的情况下宣告任务完成。

FE-Agent 将这些问题拆解为多个可检查的工程环节：先理解需求、找到相关代码，再确定哪些文件需要修改，最后在明确的权限和执行规则下生成补丁、验证结果。

## 2. 核心能力

| 能力 | 说明 |
| --- | --- |
| 需求分析与任务规划（SDD） | 将自然语言需求转换为结构化规格、技术方案和研发任务，建立任务之间的依赖关系。 |
| 代码检索与上下文工程（Context Engineering） | 结合关键词检索、语义检索、符号索引、依赖关系和可选的 Rerank，筛选相关源码并控制上下文大小。 |
| 自主检索（Agentic Retrieval） | 当已有源码不足以回答调查问题时，Agent 可以通过搜索、读取等工具继续获取证据，并根据预算和证据要求决定是否结束调查。 |
| 修改范围分析（Change Surface） | 根据需求与源码证据，区分需要修改的文件、只读参考文件及受保护范围，为代码生成提供明确边界。 |
| Agent Runtime（智能体运行时） | 管理模型调用、工具执行、观察结果回传、多轮循环、超时、重试和调用预算。 |
| Harness（执行控制） | 在执行前后检查文件权限、证据、仓库版本和补丁范围；受控运行入口支持审批、运行预算与审计记录。 |
| 代码修改与持久化执行（Durable Workflow） | 生成修改计划与补丁，通过版本校验、执行日志、检查点及恢复机制管理文件变更。 |
| 测试与结果验证 | 根据任务及影响范围选择验证命令，并检查实际修改、测试结果与验收要求。 |
| Skill 与 MCP 扩展 | 按任务发现和加载研发技能，通过受信任的 MCP 服务访问工具、资源和提示词，并校验结果引用的来源。 |

## 3. 整体架构

```mermaid
flowchart TD
    A[用户需求] --> B[需求分析与任务规划]
    B --> C[代码检索与上下文构建]
    C --> D[仓库调查]
    D --> E[修改范围分析]
    E --> F[Coding Agent / 修改计划]
    F --> G[补丁生成与审查]
    G --> H[受控补丁执行]
    H --> I[测试与验收]
    I --> J[执行结果与报告]

    K[Agent Runtime] -. 多轮模型与工具调用 .-> D
    K -. 工具执行 .-> L[Skill / MCP 扩展]
    M[Harness / Policy] -. 权限与证据校验 .-> D
    M -. 修改范围校验 .-> G
    M -. 审批与版本校验 .-> H
    N[Workflow / Artifacts] -. 状态与产物记录 .-> E
    N -. 检查点与恢复 .-> H
    N -. 验证记录 .-> J
```

上图展示各模块的职责与关联。不同 CLI 入口可以独立运行调查、扩展或完整执行流程，并非每次运行都会经过所有模块。

### 自主检索：Agent 如何找到足够的代码证据？

传统检索通常一次性选出相关文件，再交给模型。FE-Agent 的自主检索允许模型在调查过程中使用工具补充信息，例如先读取页面，再沿着调用关系调查 Store 或 API，避免仅凭文件名称推测代码行为。

```mermaid
flowchart TD
    A[调查目标与允许读取的范围] --> B[初始检索]
    B --> C[Agent 分析已有证据]
    C --> D{证据是否充分?}
    D -- 否 --> E{是否允许继续检索?}
    E -- 是 --> F[搜索或读取授权源码]
    F --> G[返回工具结果与证据]
    G --> C
    E -- 否 --> H[返回阻塞或证据不足结果]
    D -- 是 --> I[校验最终证据并输出调查结果]
```

检索以指定 Git Revision（仓库提交版本）下的源码为依据。初始候选、读取权限和最终证据是不同概念：找到一个文件不代表获得修改权限，模型生成的结论也需要通过证据校验。

### 受控执行：如何降低代码修改风险？

Harness 与执行工作流通过以下机制约束代码修改：

- **范围控制**：区分可修改文件、只读文件及禁止修改的路径。
- **版本校验**：使用 Git Revision 和文件摘要检查源码是否发生变化，拒绝使用过期上下文直接应用补丁。
- **审批机制**：受控运行入口可以要求人工批准具体补丁提案；审批不自动授权后续修改。
- **预算控制**：限制模型调用、Token、工具调用和运行时长等资源，达到限制时按相应策略停止或阻塞。
- **执行记录与恢复**：记录执行状态和补丁信息，在符合恢复条件时支持继续执行或回滚。
- **结果验证**：结合实际文件变更、测试命令和验收条件判断任务结果，而不是只依据模型的完成声明。

## 4. 快速开始

### 4.1 环境要求

- Python 3.12 或以上
- Git
- [uv](https://docs.astral.sh/uv/getting-started/installation/)
- 使用真实模型时，需要一个兼容 OpenAI API 的模型服务及 API Key
- 运行前端 Benchmark 时，建议使用 Node.js 22 LTS（22.12 或以上）及 npm，并安装 Playwright 所需浏览器

### 4.2 安装项目

```bash
git clone https://github.com/coding-man-wang/fe-agent.git
cd fe-agent
uv sync --locked
```

以下命令均从 `fe-agent` 仓库根目录执行。

### 4.3 无需 API Key 的快速体验

查看内置 Skill，以及与指定任务相关的候选 Skill：

```bash
uv run python -m apps.agent_cli.skill_mcp_v1_8 discover --task "Review a frontend pagination component"
```

运行 Skill / MCP Smoke Test（冒烟测试）：

```bash
uv run python -m apps.agent_cli.skill_mcp_v1_8 smoke --execute
```

该示例使用仓库内的本地 MCP Demo Server 和预设的模拟模型响应，验证技能加载、MCP 工具调用、资源读取、提示词获取及来源校验链路，不需要真实模型或 API Key。它验证的是扩展执行协议，不代表真实业务需求已通过验收。

运行报告保存在 `.fe-agent/extensions_v18/` 下，包含执行摘要、事件记录和校验通过后的输出等文件。

### 4.4 配置真实模型

将 `.env.example` 复制为 `.env`。

Windows PowerShell：

```powershell
Copy-Item .env.example .env
```

macOS / Linux：

```bash
cp .env.example .env
```

填写模型服务配置：

```dotenv
LLM_API_KEY=your-api-key
LLM_MODEL_ID=your-model-id
LLM_BASE_URL=https://api.openai.com/v1
```

如需启用语义检索或 Rerank，可继续配置对应模型服务：

| 环境变量 | 用途 |
| --- | --- |
| `EMBEDDING_MODEL_ID` / `EMBEDDING_API_KEY` / `EMBEDDING_BASE_URL` | Embedding 服务：将代码片段转换为向量，支持语义相似度检索。 |
| `RERANK_MODEL_ID` / `RERANK_API_KEY` / `RERANK_BASE_URL` | Rerank 服务：对候选检索结果进行二次排序。 |

不要将真实 API Key 提交到 Git。真实模型运行会向配置的模型服务发送任务及授权范围内的必要上下文，并可能产生费用；语义检索还可能将授权代码片段发送到 Embedding 服务。

### 4.5 运行仓库调查 Agent

下面以 FE-Agent 自身为例，让 Agent 调查 Runtime 模块，读取范围限制为 `agent_core/runtime`：

```bash
uv run python -m apps.agent_cli.runtime_investigate_v1_6 --repo . --allow-prefix agent_core/runtime --task "Explain how AgentRuntime calls tools and processes observations" --criterion "Identify the runtime loop, tool dispatcher and observation handling" --mode adaptive
```

这是只读调查，不会修改被调查的源码。默认基于 Git HEAD 中已提交的文件，而不是工作区未提交的修改。

支持以下检索模式：

| 模式 | 说明 |
| --- | --- |
| `fixed_context` | 使用固定的初始上下文完成调查。 |
| `adaptive` | 按证据缺口与预算补充检索。 |
| `full_agentic` | 使用开放程度更高的自主检索模式，仍受授权范围和预算约束。 |
| `compare` | 在同一调查目标下比较以上三种模式。 |

更多参数可通过以下命令查看：

```bash
uv run python -m apps.agent_cli.runtime_investigate_v1_6 --help
```

### 4.6 运行真实 Skill 任务

配置真实模型后，可以使用内置 Skill 进行研发任务分析：

```bash
uv run python -m apps.agent_cli.skill_mcp_v1_8 run --task "Create a test plan for a frontend pagination component" --execute
```

默认通用策略位于 [`examples/v18/general-policy.json`](examples/v18/general-policy.json)，启用内置 Skill，不默认连接外部 MCP 服务。通过 `--policy` 可以使用经过审核的自定义扩展策略。只应授权可信 MCP 服务；该扩展入口用于只读分析，不授权仓库写入。

## 5. Benchmark 与测试

### 5.1 运行自动化测试

```bash
uv run pytest tests/test_runtime_v1_5.py tests/test_agentic_retrieval_v1_6.py tests/test_harness_v1_7.py tests/test_skill_mcp_v1_8.py -v
```

以上命令选取 Runtime、自主检索、Harness 和 Skill/MCP 的回归测试。真实模型集成测试及前端验收需要相应服务与环境配置。

### 5.2 前端研发任务测评

[fe-agent-benchmark-web](https://github.com/coding-man-wang/fe-agent-benchmark-web) 是独立的 Vue 3 + TypeScript 前端应用，包含用户列表、订单列表等业务场景，用于验证 Agent 在真实项目结构中的检索、修改与测试能力。

在 FE-Agent 根目录执行以下命令，准备 CASE-006 对应的固定基线：

```bash
git clone https://github.com/coding-man-wang/fe-agent-benchmark-web.git ../fe-agent-benchmark-web
git -C ../fe-agent-benchmark-web checkout 716531d63d9103659c8738c8c3dd17ef148c2ebf
cd ../fe-agent-benchmark-web
npm ci
npx playwright install chromium
cd ../fe-agent
```

配置真实模型后，运行 CASE-006 完整执行 Benchmark：

```bash
uv run python -m apps.agent_cli.benchmark_v1_1_run --case-id CASE-006 --benchmark-repository ../fe-agent-benchmark-web --refresh-upstream
```

该入口会重新进行上游规划与调查，并执行代码修改和验证流程。请使用独立、干净的 Benchmark 仓库，不要指向日常开发中的业务仓库。执行流程可能调用真实模型、创建 Git Worktree 并运行测试命令。

如需使用带明确运行策略、审批和恢复机制的 Harness 入口，可查看：

```bash
uv run python -m apps.agent_cli.harness_v1_7 --help
```

### 5.3 评估内容

| 维度 | 检查内容 |
| --- | --- |
| 检索质量 | 是否找到必要源码、候选文件是否相关、上下文是否包含无关文件。 |
| 证据质量 | 调查结论是否有真实源码依据、必要证据是否完整。 |
| 执行范围 | 是否修改了预期文件、是否越过允许的修改范围。 |
| 功能验收 | 是否满足业务需求，相关单元测试、类型检查、构建及 E2E 测试是否通过。 |
| 运行成本 | 模型 Token 消耗、工具调用次数和运行耗时。 |

Benchmark 用例和验收测试分别维护在 [`benchmark/runnable/`](benchmark/runnable/) 和 [`benchmark/acceptance/`](benchmark/acceptance/) 下。

## 6. 项目结构

```text
fe-agent/
├── agent_core/                    # Agent 核心能力
│   ├── agent/                     # 基础模型、状态、重试与追踪
│   ├── llm/                       # LLM 适配与调用
│   ├── tools/                     # 工具定义与注册
│   ├── sdd/                       # 需求分析、规格与任务规划
│   ├── codebase/                  # 仓库索引、混合检索、依赖分析
│   ├── code_intelligence/         # AST、符号索引与符号关系
│   ├── context/                   # 上下文构建与渲染
│   ├── agentic_retrieval/         # 自主检索、证据与预算控制
│   ├── runtime/                   # Agent 多轮执行与工具调度
│   ├── change_surface/            # 源码调查与修改范围分析
│   ├── harness/                   # 执行门禁、运行控制与审计
│   ├── policies/                  # 执行规则与策略
│   ├── coding/                    # 补丁、持久化工作流与验证
│   ├── artifacts/                 # 任务产物及依赖关系
│   ├── git/                       # Git 工作区与研发流程能力
│   ├── extensions/                # Skill 发现、加载与 MCP 接入
│   └── benchmark/                 # 测评运行与结果评估
├── apps/agent_cli/                 # 命令行运行入口
├── benchmark/                      # 测评用例与验收测试
├── skills/builtin/                 # 内置前端研发 Skill
├── examples/v18/                   # Skill / MCP 示例与策略
├── tests/                          # 自动化测试
├── docs/                           # 技术设计文档
├── .env.example                    # 模型服务配置模板
├── pyproject.toml                  # Python 项目配置
└── uv.lock                         # 依赖锁定文件
```

## 7. 技术栈

| 技术 | 用途 |
| --- | --- |
| Python / asyncio | Agent 核心逻辑与异步执行 |
| OpenAI SDK | 模型调用与工具调用协议 |
| Pydantic / JSON Schema | 结构化数据、工具参数及输出契约 |
| Tree-sitter / TypeScript AST | 代码结构解析与符号分析 |
| Embedding / Rerank | 语义检索及候选结果排序 |
| Git / Worktree | 版本快照与隔离的代码执行环境 |
| Skill / MCP（stdio） | 研发知识加载和工具扩展 |
| uv / pytest | 依赖管理及自动化测试 |
| Vue 3 / TypeScript / Vitest / Playwright | 前端 Benchmark 应用与测试验证 |

