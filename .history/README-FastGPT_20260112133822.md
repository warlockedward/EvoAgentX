
# FastGPT 平台接入：评估 + 自进化（EvoAgentX 集成版）

这份文档面向 **FastGPT 平台用户**，用于在 FastGPT 上实现：
- 评估闭环：批量调用 FastGPT 应用并产出评分/成本/轨迹报告
- Prompt 自进化：根据评估失败样本生成候选 systemPrompt，并导出可导入的 workflow JSON
- 结构/参数自进化（最小可用）：生成检索参数与对话历史等候选变体，用评估回归选择最优

> 安全提示：不要把 `FASTGPT_API_KEY` 粘贴到聊天或提交到仓库。推荐用环境变量注入。

## 0. 你会用到的文件

**评估与自进化脚本**
- `examples/fastgpt_evolution/fastgpt_eval.py`：跑批评估（支持 detail 轨迹、模块 trace）
- `examples/fastgpt_evolution/fastgpt_prompt_evolve.py`：根据评估报告生成候选 prompt 并导出 workflow
- `examples/fastgpt_evolution/fastgpt_structure_evolve.py`：生成候选结构/参数变体（不改拓扑，先安全搜索）

**工作流生成（EvoAgentX → FastGPT）**
- `generate_fastgpt_workflow_quickstart.py`：自动生成 FastGPT 工作流（LLM-first + deterministic fallback）
- `validate_fastgpt_workflow_json.py`：校验 quickstart 生成的 zabbix 工作流 JSON（包含固定节点名断言）
- `resume_fastgpt_workflow_from_evo_graph.py`：HITL 编辑 EvoGraph 后继续导出 FastGPT workflow
- `minimal_fastgpt_workflow_example.py`：最小 Python 示例（WorkFlowGenerator → export_fastgpt_workflow → JSON）

**kangnaix 工作流相关（用于无文件评测）**
- `examples/fastgpt_evolution/patch_kangnaix_text_input.py`：把 `readFiles` 输入改为纯文本输入
- `examples/fastgpt_evolution/patch_kangnaix_eval_entry.py`：把入口 ifElse 改为“有文本就走主流程”（评测专用）
- `examples/fastgpt_evolution/data/kangnaix_sim_eval.jsonl`：模拟评测集（无人工标注，基于规则 checks）

**FastGPT 客户端/评估器实现**
- `evoagentx/integrations/fastgpt/client.py`
- `evoagentx/integrations/fastgpt/eval.py`

**FastGPT Workflow 导出/修复/适配核心**
- `evoagentx/integrations/fastgpt/workflow_exporter.py`：`export_fastgpt_workflow` 导出入口
- `evoagentx/integrations/fastgpt/adapter.py`：EvoGraph → FastGPT nodes/edges 的主适配器
- `evoagentx/integrations/fastgpt/workflow_fixup.py`：导出后修复（handle/loop parent 等）

## 1. 前置准备

### 1.1 获取 FastGPT 应用专用 Key

FastGPT 的 `/api/v1/chat/completions` 需要使用**应用专用 key**（不是全局 key）。

### 1.2 设置环境变量

---
```bash
export FASTGPT_BASE_URL='http://<fastgpt-host>:3000/api'
export FASTGPT_API_KEY='<应用专用 key>'
export LLM_MODEL='gpt-4o-mini'
```
---
说明：
- `FASTGPT_BASE_URL` 支持填 `.../api` 或根地址，客户端会自动归一化到 `.../api/v1/chat/completions`。
- `LLM_MODEL` 是本仓库推荐的统一模型变量：只要代码路径需要选择模型（OpenAI/LiteLLM/FastGPT 工作流生成等），都会优先使用它；仍兼容 `OPENAI_MODEL` / `FASTGPT_MODEL`。
- 工作流节点默认模型优先使用 `FASTGPT_WORKFLOW_MODEL`（若设置），否则回退到 `LLM_MODEL/OPENAI_MODEL`（见 `evoagentx/utils/env.py`）。

## 2. 生成 FastGPT 工作流（自动生成 / 工具驱动 / HITL）

本仓库提供一条**可闭环**的“生成 → 校验 → 导入 → 评测”路径：

1. 输入目标（goal）自动生成 EvoGraph（LLM-first，可 deterministic fallback）
2. 自动转换为 FastGPT workflow JSON
3. 运行本仓库的校验器做格式与必需字段检查
4. 导入 FastGPT，拿到该应用的专用 key
5. 用第 3 节评估器跑回归集，进入 Prompt/结构自进化

### 2.0 最小 Python 用例（推荐先跑通）

文件：`minimal_fastgpt_workflow_example.py`（使用 `OpenAILLMConfig/OpenAILLM` + `target_platform="fastgpt"`）。
核心逻辑与示例一致：`WorkFlowGenerator.generate_workflow(...)` 生成 EvoGraph，再用 `export_fastgpt_workflow(...)` 导出 FastGPT 可导入 JSON。

最小代码片段（与脚本一致）：

---
```python
import json
import os

from evoagentx.workflow import WorkFlowGenerator
from evoagentx.models import OpenAILLMConfig, OpenAILLM
from evoagentx.integrations.fastgpt import export_fastgpt_workflow

goal = "生成可在浏览器中玩的 Tetris（俄罗斯方块）HTML 游戏代码"

openai_config = OpenAILLMConfig(
    model="gpt-4o-mini",
    openai_key=os.getenv("OPENAI_API_KEY"),
    stream=True,
    output_response=True,
)
llm = OpenAILLM(config=openai_config)

workflow_graph = WorkFlowGenerator(llm=llm).generate_workflow(goal, target_platform="fastgpt")
fastgpt_json = export_fastgpt_workflow(workflow_graph)

with open("fastgpt_workflow_export.json", "w", encoding="utf-8") as f:
    json.dump(fastgpt_json, f, ensure_ascii=False, indent=2)
```
---

`minimal_fastgpt_workflow_example.py` 同时也是一个“一键入口”：
- 默认模式：从 `--goal`（或内置默认 goal）生成 EvoGraph 并导出 FastGPT workflow JSON
- 补全模式：对 FastGPT 导出的 workflow JSON（nodes 已有但 edges 缺失）自动补齐 edges、构建 node catalog、并输出审计报告

默认行为（生产向）：
- 当环境里存在 `OPENAI_API_KEY` 时，补全模式会默认使用 LLM 做“连线规划”（并参考现有 edges 形态样本），失败会自动回退到确定性推断
- 支持 HITL：通过 `--hitl-dir` 落盘中间产物，并用 `--hitl-pause` 在关键步骤暂停等待人工复核/编辑
- 可选开启 LLM prompt trace：`--trace-llm-prompts`（建议配合 `--hitl-dir` 写入 `hitl_dir/llm_traces/`；如需写入完整 prompt 用 `--trace-llm-full`，注意可能包含业务敏感信息）

补全模式示例：

```bash
python -u minimal_fastgpt_workflow_example.py \
  --prepare-export docs/111.json \
  --out docs/111_prepared.json \
  --catalog-out .fastgpt_knowledge/node_catalog.json \
  --audit-out fastgpt_audit_report_111.json
```

HITL 示例（生成阶段可暂停并编辑产物）：

```bash
python -u minimal_fastgpt_workflow_example.py \
  --goal "为我的业务生成一个 FastGPT 工作流：..." \
  --hitl-dir ./hitl_run \
  --hitl-pause \
  --out my_business_workflow.json
```

继续（Resume）示例：

```bash
python -u minimal_fastgpt_workflow_example.py \
  --resume ./hitl_run \
  --out my_business_workflow.json
```

### 2.1 自动工作流生成（LLM-first + deterministic fallback）

脚本：`generate_fastgpt_workflow_quickstart.py`

生成并写出工作流（默认输出 `zabbix_rag_workflow_quickstart.json`）：

---
```bash
export OPENAI_API_KEY='<你的 key>'
export OPENAI_MODEL='gpt-4o'
export OPENAI_BASE_URL='<如需自定义则填写>'

# 生成模式：
# - llm_first（默认）：LLM 失败则 fallback deterministic
# - llm_only：LLM 失败直接报错
# - deterministic_only：完全不调用 LLM
export WORKFLOW_GEN_MODE='llm_first'

/opt/miniconda3/envs/evo/bin/python -u generate_fastgpt_workflow_quickstart.py
```
---
可选：自定义目标与数据集（用于生成 RAG 节点时绑定 datasetId）：

---
```bash
export WORKFLOW_GOAL='为我的业务生成一个 FastGPT 工作流：...'
export FASTGPT_DATASET_IDS='datasetId1,datasetId2'
```
---
推荐：用文件承载你的“随意定制需求”（更适合长文本、多段约束）：

- 需求模板：`examples/fastgpt_workflow_templates/goal_template.md`

---
```bash
/opt/miniconda3/envs/evo/bin/python -u generate_fastgpt_workflow_quickstart.py \
  --mode llm_only \
  --goal-file examples/fastgpt_workflow_templates/goal_template.md \
  --out my_business_workflow.json
```
---
可选：注入“可用工具/插件清单”，让生成结果更贴近你在 FastGPT 里实际拥有的插件（非常推荐）：

- 工具清单示例：`examples/fastgpt_workflow_templates/tool_catalog.example.json`

---
```bash
/opt/miniconda3/envs/evo/bin/python -u generate_fastgpt_workflow_quickstart.py \
  --mode llm_only \
  --goal-file ./my_goal.md \
  --tool-catalog ./my_tool_catalog.json \
  --out my_business_workflow.json
```
---
说明：
- `tool_catalog.json` 中的 `tool_name` 会作为候选插件名进入提示词；最终生成的 workflow 中会落在 `pluginId/tool_name` 上。
- 你需要保证 FastGPT 里存在对应插件（pluginId 一致），否则导入后节点可能不可用。

### 2.2 结构化“随意定制”（不依赖 LLM）：编辑 EvoGraph 模板再导出

如果你希望完全可控、可审计地定制工作流（不依赖 LLM），建议直接编辑 EvoGraph：

- 模板：`examples/fastgpt_workflow_templates/evo_graph_template.json`

把模板复制成你自己的 `my_evo_graph.json`，按你的想法改 `nodes/edges/agents.prompt/tool_name/dataset_ids`，然后导出：

---
```bash
/opt/miniconda3/envs/evo/bin/python -u resume_fastgpt_workflow_from_evo_graph.py \
  my_evo_graph.json \
  my_fastgpt_workflow.json

/opt/miniconda3/envs/evo/bin/python -u validate_fastgpt_workflow_json.py my_fastgpt_workflow.json
```
---
节点映射规则（EvoGraph → FastGPT）：
- 如果节点显式提供 `flowNodeType` 或 `fastgpt_flow_node_type`：优先按该类型从 `FastGPTNodeCatalog` 取模板构建节点
- `type: rag` 或 `tool_name: knowledge_base` → `datasetSearchNode`（使用 `dataset_ids`）
- `type: tool` → `flowNodeType="tool"`，并写入 `pluginId=tool_name`（是否可导入/可执行取决于你 FastGPT 侧是否存在该插件）
- `type: classify` → 优先尝试模板 `classifyQuestion`；缺少模板时回退为 `classifyNode`（分支来自 `agents[{key,label,value}]`）
- `type: loop` → `flowNodeType="loop"`；循环体可用 `children: ["nodeName", ...]` 或对子节点设置 `fastgpt_parent` 进行归属
- 其他默认 → `chatNode(systemPrompt=agents[0].prompt 或 agents[0].system_prompt)`

### 2.3 工具驱动的工作流生成（Function-calling Toolkits）

当开启 tool-calling 时，LLM 在生成过程中可以调用内置 repo 工具（例如检索/读取本仓库的实现与模板），用来减少“节点 schema/字段”类幻觉。

---
```bash
export WORKFLOW_GEN_MODE='llm_only'
export WORKFLOW_GEN_TOOLCALL=1
export WORKFLOW_TOOLCALL_TRACE=1
# export WORKFLOW_TOOLCALL_TRACE_VERBOSE=1  # 会打印工具返回片段，谨慎开启

/opt/miniconda3/envs/evo/bin/python -u generate_fastgpt_workflow_quickstart.py
```
---
说明：
- 默认生成在子进程中执行；如果你想更容易调试，可设置 `WORKFLOW_GEN_USE_SUBPROCESS=0`。
- 如果你同时提供了 `--tool-catalog`，建议把你的插件清单写全（越全越好），否则 LLM 可能生成你环境中不存在的 pluginId。

### 2.4 生成结果校验（强烈建议）

生成后先校验 JSON 是否满足最基本结构约束：

---
```bash
/opt/miniconda3/envs/evo/bin/python -u validate_fastgpt_workflow_json.py zabbix_rag_workflow_quickstart.json
```
---
### 2.5 Human-in-the-Loop（HITL）支持：落盘、暂停、编辑、继续

生成脚本支持把中间产物落盘，并允许你人工编辑后继续导出：

---
```bash
export WORKFLOW_HITL_DIR=./hitl_run
export WORKFLOW_HITL_PAUSE=1

/opt/miniconda3/envs/evo/bin/python -u generate_fastgpt_workflow_quickstart.py
```
---
你会得到：
- `./hitl_run/evo_graph.json`：EvoGraph（建议你在这里做 HITL 修改）
- `./hitl_run/fastgpt_workflow.json`：由当次 EvoGraph 转换得到的 FastGPT workflow

修改 `evo_graph.json` 后，继续导出：

---
```bash
/opt/miniconda3/envs/evo/bin/python -u resume_fastgpt_workflow_from_evo_graph.py \
  ./hitl_run/evo_graph.json \
  ./hitl_run/fastgpt_workflow.json
```
---
最后再次运行校验器并导入 FastGPT：

---
```bash
/opt/miniconda3/envs/evo/bin/python -u validate_fastgpt_workflow_json.py ./hitl_run/fastgpt_workflow.json
```
---
## 3. 评估闭环（推荐先跑通这一条）

### 3.1 评测集格式（JSONL）

一行一个样本：

---
```jsonl
{"id":"1","question":"...","answers":["期望答案1","期望答案2"],"variables":{"uid":"xxx"}}
```
---
如果你没有人工标注的 `answers`，也可以完全不提供 `answers`，改用 `checks` 做规则评测：

---
```jsonl
{"id":"1","question":"...","answers":[],"checks":{"must_contain":["规格","数量"],"must_match":["\\|.*物料编码.*\\|"]}}
```
---
### 3.2 跑批评估

---
```bash
/opt/miniconda3/envs/evo/bin/python -u examples/fastgpt_evolution/fastgpt_eval.py \
  --dataset path/to/your_eval.jsonl \
  --out fastgpt_eval_report.json \
  --trace-modules
```
---
输出：
- `fastgpt_eval_report.json`
  - `summary`: samples/success/failed/em/f1/checks_pass_rate/avg_latency_s/avg_points/avg_tokens
  - `samples[]`: 每条样本的 prediction、checks 明细、以及 `responseData`（当 `detail=true`）

## 4. kangnaix：没有上传文件时如何评测

说明：本仓库不内置 `kangnaix.json`。如果你要使用本节脚本，请先从 FastGPT 导出对应工作流 JSON，并命名为 `kangnaix.json`（或通过 `--in` 指定路径）。

注意：`patch_kangnaix_text_input.py` 目前对 `START_NODE_ID/READFILES_NODE_ID` 做了硬编码（仅适配特定版本的 kangnaix 工作流导出物）；如果你的工作流 nodeId 不一致，需要先改脚本常量或自行做等价 patch。

### 4.1 生成纯文本输入版本（不上传文件）

---
```bash
/opt/miniconda3/envs/evo/bin/python -u examples/fastgpt_evolution/patch_kangnaix_text_input.py \
  --in kangnaix.json \
  --out kangnaix_text_input.json
```
---
导入 FastGPT：`kangnaix_text_input.json`

### 4.2 如果评测仍输出为空：生成“评测专用入口版本”

这一步会把入口 ifElse 的条件改为 `userChatInput isNotEmpty`，并确保 IF 分支进入主流程。

---
```bash
/opt/miniconda3/envs/evo/bin/python -u examples/fastgpt_evolution/patch_kangnaix_eval_entry.py \
  --in kangnaix_text_input.json \
  --out kangnaix_eval_text.json
```
---
导入 FastGPT：`kangnaix_eval_text.json`

### 4.3 使用模拟评测集跑批

---
```bash
/opt/miniconda3/envs/evo/bin/python -u examples/fastgpt_evolution/fastgpt_eval.py \
  --dataset examples/fastgpt_evolution/data/kangnaix_sim_eval.jsonl \
  --out kangnaix_sim_report.json
```
---
## 5. Prompt 自进化（HITL：导入候选后再评估）

这一步会：
- 从评估报告中挑选低分/失败样本
- 用 LLM 生成多个 `systemPrompt` 候选
- 对 FastGPT workflow JSON 打补丁并导出多个候选版本

### 5.1 准备 OpenAI Key（用于生成候选 prompt）

---
```bash
export OPENAI_API_KEY='<你的 key>'
export OPENAI_MODEL='gpt-4o'
export OPENAI_BASE_URL='<如需自定义则填写>'
```
---
### 5.2 生成候选 workflow

---
```bash
/opt/miniconda3/envs/evo/bin/python -u examples/fastgpt_evolution/fastgpt_prompt_evolve.py \
  --workflow-json kangnaix_eval_text.json \
  --report kangnaix_sim_report.json \
  --node-name '物料匹配' \
  --candidates 5 \
  --out-dir fastgpt_prompt_candidates
```
---
你会得到：
- `fastgpt_prompt_candidates/manifest.json`
- `fastgpt_prompt_candidates/candidate_*.workflow.json`

把候选 workflow 导入 FastGPT 后，重复第 3 节评估（同一个评测集），对比 `checks_pass_rate + 成本`，选择最优版本。

## 6. 结构/参数自进化（最小可用，先不改拓扑）

当前提供的变体生成器会尝试：
- datasetSearchNode：`similarity`、`limit`
- chatNode：`history`

---
```bash
/opt/miniconda3/envs/evo/bin/python -u examples/fastgpt_evolution/fastgpt_structure_evolve.py \
  --workflow-json kangnaix_eval_text.json \
  --out-dir fastgpt_structure_candidates
```
---
同样导入候选 workflow 后，用相同评测集跑评估，选择最优。

## 7. 常见问题排查

### 7.1 `checks_pass_rate = 0` 且 prediction 为空

高概率原因：
- 调用的不是导入后的目标应用（key 不是应用专用 key）
- 工作流入口 ifElse 在判断 `userFiles`，纯文本评测永远走 ELSE

建议：
- 用 `examples/fastgpt_evolution/patch_kangnaix_eval_entry.py` 生成 `kangnaix_eval_text.json` 并导入
- 确认使用的是目标应用的专用 key
 
### 7.2 输出里 tokens/points 为 null 或 0

不同部署/版本返回字段不一致：
- 有的返回 `totalPoints`，有的用 `price`
- tokens 可能不返回或仅在 `detail=true` 的 `responseData` 中出现

## 8. 迭代策略（实践经验）

- 先用 `checks` 规则把“输出形态”跑通（表格/字段/熔断/新增策略）
- 再引入少量人工标注 `answers`，逐步把评估从“形态正确”升级到“语义正确”
- 自进化默认走 HITL：候选 workflow 导入前人工复核，再跑回归集

需要查看某个脚本的完整参数，请直接运行 `python -u <script.py> --help`（不要把 help 输出粘贴进 README，避免环境噪声与版本漂移）。
