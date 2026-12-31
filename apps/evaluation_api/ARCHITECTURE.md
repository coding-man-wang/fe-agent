# V0.1 架构与面试复盘

## A. 请求链路
POST /api/v1/datasets/import
→ main.import_dataset（参数、HTTP 返回）
→ DatasetService.import_dataset（有限并发，线程读取）
→ adapter.load_snapshot（原生 Dataset 校验）
→ DatasetSnapshot（字段白名单，manifest digest + 每 Case agent_input digest）
→ AsyncSession.begin（直到 commit/rollback，短事务）
→ DatasetRepository.insert_snapshot（PostgreSQL 原子插入逻辑）
→ ImportView（首次 201、重复 200）。

### 数据模型
eval_datasets 1:N eval_dataset_versions 1:N eval_dataset_cases。
UNIQUE(dataset_key)、UNIQUE(dataset_id,manifest_sha256)、UNIQUE(dataset_version_id,case_id) 是最终竞争裁决。
摘要来自原生 loader；input_digest 是 UTF-8、sort_keys、紧凑 JSON 对允许投影的 SHA256，不等于 manifest digest。

## B. 为什么不是简单的 SELECT 再 INSERT？
两个事务可以同时读到“不存在”。数据库 INSERT ON CONFLICT DO NOTHING RETURNING 会受到唯一约束约束：
- 第一个事务插入并提交父版本和所有 Case。
- 第二个事务在相同唯一键处等待，然后读到完整版本。
- 失败的第一事务回滚，另一事务有机会成功插入。
- 已有版本校验 Case ID、split、input_digest 一致，不修改旧记录。
采用 PostgreSQL READ COMMITTED。事务期间不做文件/模型 I/O。逻辑版本在 API 层不可变，未设计数据库管理员防篡改机制。

## C. 边界
Native Dataset 是评价合同事实源；DB 保存投影与身份，不保存 oracle、参考 patch 或验收答案。
holdout requirement API 返回 null，不意味着 holdout 被盲化给仓库开发者。
本版仅验证本地合同，不验证目标 Git tree；质量校准及真实 Agent 执行未运行。

## D. V0.2 / V0.3
Experiment 关联 dataset_version_id，冻结配置、manifest digest 和 repo revision；调度前重新验证原生数据身份。V0.2 再引入 jobs/attempts/run，V0.3 实现并发 Worker。如需对多个实验版本保留源文件，后续加入内容寻址归档，而不是靠可变路径重现历史。
