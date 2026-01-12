
# FastGPT 评估与自进化（最小闭环）

## 1）评估闭环（FastGPT 执行 + 轨迹采集 + 打分）

准备：
- `FASTGPT_BASE_URL`：例如 `http://localhost:3000`
- `FASTGPT_API_KEY`：应用专用 key

运行：

---
```bash
/opt/miniconda3/envs/evo/bin/python -u examples/fastgpt_evolution/fastgpt_eval.py \
  --dataset examples/fastgpt_evolution/data/sample_eval.jsonl \
  --out fastgpt_eval_report.json \
  --trace-modules
```
---

输出：
- `fastgpt_eval_report.json`：包含 summary 与每条样本的 prediction/EM/F1/latency/points/tokens/responseData

## 2）Prompt 自进化（生成候选 prompt 补丁，HITL 导入 FastGPT 后再评估）

准备：
- 从 FastGPT 导出工作流 JSON，例如 `workflow_export.json`
- `OPENAI_API_KEY`（用于生成候选 prompt）

运行：

---
```bash
/opt/miniconda3/envs/evo/bin/python -u examples/fastgpt_evolution/fastgpt_prompt_evolve.py \
  --workflow-json workflow_export.json \
  --report fastgpt_eval_report.json \
  --candidates 5 \
  --out-dir fastgpt_prompt_candidates
```
---

输出：
- `fastgpt_prompt_candidates/manifest.json`
- 多个 `candidate_*.workflow.json`（导入 FastGPT 后再次运行评估比较）

## 3）结构/参数自进化（生成候选 workflow 参数变体，HITL 导入后再评估）

---
```bash
/opt/miniconda3/envs/evo/bin/python -u examples/fastgpt_evolution/fastgpt_structure_evolve.py \
  --workflow-json workflow_export.json \
  --out-dir fastgpt_structure_candidates
```
---

## 4）生成阶段工具调用 Trace（用于 EvoAgentX 生成器）

---
```bash
WORKFLOW_GEN_MODE=llm_only WORKFLOW_GEN_TOOLCALL=1 WORKFLOW_TOOLCALL_TRACE=1 \
/opt/miniconda3/envs/evo/bin/python -u generate_fastgpt_workflow_quickstart.py
```
---

