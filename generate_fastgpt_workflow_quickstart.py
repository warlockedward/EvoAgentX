import json
import os
import multiprocessing as mp
import traceback
from typing import Any, Dict, Optional

from dotenv import load_dotenv

from evoagentx.integrations.fastgpt.adapter import EvoToFastGPTAdapter
from evoagentx.integrations.fastgpt.workflow_fixup import fixup_fastgpt_workflow
from evoagentx.utils.env import resolve_llm_model


def _read_text_file(path: str) -> str:
    with open(path, "r", encoding="utf-8", errors="replace") as f:
        return f.read()


def _format_tool_catalog(text: str) -> str:
    try:
        obj = json.loads(text)
    except Exception:
        return ""
    if not isinstance(obj, list):
        return ""
    lines = []
    for item in obj:
        if not isinstance(item, dict):
            continue
        name = str(item.get("tool_name") or item.get("name") or "").strip()
        desc = str(item.get("description") or "").strip()
        if not name:
            continue
        if desc:
            lines.append(f"- {name}: {desc}")
        else:
            lines.append(f"- {name}")
    return "\n".join(lines).strip()


def _build_deterministic_evo_workflow(dataset_ids: Optional[list[str]] = None) -> Dict[str, Any]:
    dataset_ids = dataset_ids or ["dataset-placeholder-id"]
    return {
        "goal": "Zabbix Alert Handling",
        "nodes": [
            {
                "name": "rag_search",
                "description": "Search knowledge base for alert history and runbooks.",
                "type": "rag",
                "dataset_ids": dataset_ids,
                "inputs": [{"name": "goal", "type": "string", "description": "User goal", "required": True}],
                "outputs": [{"name": "kb_context", "type": "string", "description": "KB context", "required": True}],
                "agents": [{"name": "rag_agent", "description": "KB Retriever", "prompt": ""}],
            },
            {
                "name": "zabbix_get_item_value",
                "description": "Fetch extra metrics from Zabbix via HTTP request.",
                "type": "tool",
                "tool_name": "ZabbixGetItemValue",
                "inputs": [{"name": "goal", "type": "string", "description": "User goal", "required": True}],
                "outputs": [{"name": "http_raw", "type": "string", "description": "HTTP raw response", "required": True}],
                "agents": [{"name": "http_agent", "description": "HTTP Request", "prompt": ""}],
            },
            {
                "name": "compose_input",
                "description": "Compose final user input using alert + zabbix metrics.",
                "type": "tool",
                "tool_name": "community-textEditor",
                "inputs": [{"name": "goal", "type": "string", "description": "User goal", "required": True}],
                "outputs": [{"name": "composed_text", "type": "string", "description": "Composed text", "required": True}],
                "agents": [
                    {
                        "name": "composer",
                        "description": "Text Composer",
                        "prompt": "请使用下面<data></data>中的数据作为本次对话的补充指标（Zabbix 返回）。\n\n<data>\n{{response}}\n</data>\n\n用户告警原文:\n{{q}}",
                    }
                ],
            },
            {
                "name": "final_solution",
                "description": "Generate final solution with concrete next actions.",
                "type": "chat",
                "inputs": [{"name": "goal", "type": "string", "description": "User goal", "required": True}],
                "outputs": [{"name": "final_solution", "type": "string", "description": "Final solution", "required": True}],
                "agents": [
                    {
                        "name": "solver",
                        "description": "Solution Generator",
                        "prompt": "你是运维专家。结合用户告警、Zabbix 指标补充信息与知识库引用，输出可执行的最终处理方案：排障步骤、风险提示、回滚/验证方法。",
                    }
                ],
            },
        ],
        "edges": [
            {"source": "rag_search", "target": "final_solution"},
            {"source": "zabbix_get_item_value", "target": "compose_input"},
            {"source": "compose_input", "target": "final_solution"},
        ],
    }


def _llm_generate_evo_graph(conn, env: Dict[str, str]) -> None:
    from evoagentx.models import build_openai_llm_from_env
    from evoagentx.models.base_model import LLMOutputParser
    from evoagentx.workflow import WorkFlowGenerator
    from evoagentx.tools.builtin_repo_tools import build_generation_toolkit
    from pydantic import Field
    from typing import List

    class _SearchQueries(LLMOutputParser):
        queries: List[str] = Field(default_factory=list)

    try:
        os.environ.update(env)
        load_dotenv(override=True)

        openai_key = os.getenv("OPENAI_API_KEY")
        model = resolve_llm_model(default="gpt-4o")

        if not openai_key:
            conn.send(("error", "Missing OPENAI_API_KEY in environment/.env"))
            return

        llm = build_openai_llm_from_env(
            model_default=model,
            temperature=0,
            stream=False,
            timeout=600,
            max_tokens=8192,
            output_response=False,
            load_env=False,
        )

        goal_file = (os.getenv("WORKFLOW_GOAL_FILE") or "").strip()
        goal = ""
        if goal_file and os.path.isfile(goal_file):
            goal = _read_text_file(goal_file).strip()
        if not goal:
            goal = (os.getenv("WORKFLOW_GOAL") or "").strip()
        if not goal:
            goal = """
Create a FastGPT workflow for Zabbix Alert Handling.
1. Receive Zabbix Alert (JSON).
2. Search Knowledge Base (RAG) for history/docs related to the alert.
3. Fetch extra metrics from Zabbix (HTTP request).
4. Compose an enriched input (text editor) and generate the final solution.
""".strip()

        tool_catalog_path = (os.getenv("WORKFLOW_TOOL_CATALOG") or "").strip()
        if tool_catalog_path and os.path.isfile(tool_catalog_path):
            tool_catalog = _format_tool_catalog(_read_text_file(tool_catalog_path))
            if tool_catalog:
                goal = goal + "\n\n可用工具/插件清单（tool_name → description）：\n" + tool_catalog
        else:
            try:
                from evoagentx.integrations.fastgpt.knowledge_manager import FastGPTKnowledgeManager

                mgr = FastGPTKnowledgeManager()
                tools = mgr.load_tool_catalog()
                if tools:
                    tool_catalog = _format_tool_catalog(json.dumps(tools, ensure_ascii=False))
                    if tool_catalog:
                        goal = goal + "\n\n可用工具/插件清单（tool_name → description）：\n" + tool_catalog
            except Exception:
                pass

        if (os.getenv("WORKFLOW_GEN_TOOL_ENABLED") or "").strip() in {"1", "true", "True"}:
            docs_root = os.path.join(os.getcwd(), ".fastgpt_upstream", "document")
            if os.path.isdir(docs_root):
                try:
                    from evoagentx.integrations.fastgpt.knowledge_manager import FastGPTKnowledgeManager

                    mgr = FastGPTKnowledgeManager()
                    max_chars = int((os.getenv("FASTGPT_KNOWLEDGE_PROMPT_MAX_CHARS") or "12000").strip() or "12000")
                    ctx = mgr.load_prompt_context(max_chars=max_chars)
                    if ctx:
                        goal = goal + "\n\nFastGPT Workflow 知识（自动提取）：\n" + ctx
                except Exception:
                    ctx = ""

                if not ctx:
                    q_prompt = (
                        "为了让生成的 FastGPT 工作流更贴近实际实现，请先给出你想从 FastGPT 文档里检索的关键词。\n"
                        "只输出 JSON：{ \"queries\": [\"...\", \"...\"] }"
                    )
                    queries = llm.generate(prompt=q_prompt, parser=_SearchQueries, parse_mode="json").queries
                    queries = [x.strip() for x in queries if isinstance(x, str) and x.strip()][:6]
                    if queries:
                        import subprocess

                        excerpts = []
                        for q in queries:
                            try:
                                p = subprocess.run(
                                    ["rg", "-n", "--max-count", "20", q, docs_root],
                                    capture_output=True,
                                    text=True,
                                    check=False,
                                )
                                out = (p.stdout or "").strip()
                                if out:
                                    excerpts.append(f"Query: {q}\n{out}")
                            except Exception:
                                continue
                        if excerpts:
                            goal = goal + "\n\nFastGPT 文档检索摘录：\n" + "\n\n".join(excerpts)

        wf_generator = WorkFlowGenerator(llm=llm)
        if (os.getenv("WORKFLOW_GEN_TOOLCALL") or "").strip() in {"1", "true", "True"}:
            wf_generator.tools = [build_generation_toolkit()]
        wf_generator.init_module()

        workflow_graph = wf_generator.generate_workflow(goal=goal, target_platform="fastgpt")
        conn.send(("ok", workflow_graph.to_dict()))
    except Exception as e:
        conn.send(("error", f"{type(e).__name__}: {e}\n{traceback.format_exc()}"))


def main() -> None:
    import argparse

    load_dotenv(override=True)

    ap = argparse.ArgumentParser()
    ap.add_argument("--goal", default="")
    ap.add_argument("--goal-file", default="")
    ap.add_argument("--tool-catalog", default="")
    ap.add_argument("--out", default="")
    ap.add_argument("--mode", default="")
    ap.add_argument("--dataset-ids", default="")
    ap.add_argument("--toolcall", action="store_true")
    ap.add_argument("--repo-tools", action="store_true")
    ap.add_argument("--hitl-dir", default="")
    ap.add_argument("--hitl-pause", action="store_true")
    ap.add_argument("--timeout", default="")
    ap.add_argument("--no-subprocess", action="store_true")
    args = ap.parse_args()

    openai_key = os.getenv("OPENAI_API_KEY")
    openai_base_url = os.getenv("OPENAI_BASE_URL")
    model = resolve_llm_model(default="gpt-4o")

    os.write(1, b"Generating workflow (LLM-first, deterministic fallback)...\n")

    evo_graph_dict: Optional[Dict[str, Any]] = None
    llm_error: Optional[str] = None

    if args.goal:
        os.environ["WORKFLOW_GOAL"] = args.goal
    if args.goal_file:
        os.environ["WORKFLOW_GOAL_FILE"] = args.goal_file
    if args.tool_catalog:
        os.environ["WORKFLOW_TOOL_CATALOG"] = args.tool_catalog
    if args.mode:
        os.environ["WORKFLOW_GEN_MODE"] = args.mode
    if args.dataset_ids:
        os.environ["FASTGPT_DATASET_IDS"] = args.dataset_ids
    if args.toolcall:
        os.environ["WORKFLOW_GEN_TOOLCALL"] = "1"
    if args.repo_tools:
        os.environ["WORKFLOW_GEN_TOOL_ENABLED"] = "1"
    if args.hitl_dir:
        os.environ["WORKFLOW_HITL_DIR"] = args.hitl_dir
    if args.hitl_pause:
        os.environ["WORKFLOW_HITL_PAUSE"] = "1"
    if args.timeout:
        os.environ["WORKFLOW_GEN_TIMEOUT"] = str(args.timeout)
    if args.no_subprocess:
        os.environ["WORKFLOW_GEN_USE_SUBPROCESS"] = "0"

    gen_mode = (os.getenv("WORKFLOW_GEN_MODE") or "llm_first").strip()
    use_subprocess = (os.getenv("WORKFLOW_GEN_USE_SUBPROCESS") or "1").strip() not in {"0", "false", "False"}

    if gen_mode not in {"deterministic", "deterministic_only"}:
        env_snapshot = {
            "OPENAI_API_KEY": openai_key or "",
            "OPENAI_BASE_URL": openai_base_url or "",
            "OPENAI_MODEL": model,
            "WORKFLOW_GOAL": os.getenv("WORKFLOW_GOAL") or "",
            "WORKFLOW_GOAL_FILE": os.getenv("WORKFLOW_GOAL_FILE") or "",
            "WORKFLOW_TOOL_CATALOG": os.getenv("WORKFLOW_TOOL_CATALOG") or "",
            "WORKFLOW_GEN_TOOL_ENABLED": os.getenv("WORKFLOW_GEN_TOOL_ENABLED") or "0",
            "WORKFLOW_GEN_TOOLCALL": os.getenv("WORKFLOW_GEN_TOOLCALL") or "0",
            "WORKFLOW_TOOLCALL_TRACE": os.getenv("WORKFLOW_TOOLCALL_TRACE") or "0",
            "WORKFLOW_TOOLCALL_TRACE_VERBOSE": os.getenv("WORKFLOW_TOOLCALL_TRACE_VERBOSE") or "0",
        }

        if use_subprocess:
            ctx = mp.get_context("spawn")
            parent_conn, child_conn = ctx.Pipe(duplex=False)
            p = ctx.Process(target=_llm_generate_evo_graph, args=(child_conn, env_snapshot))
            p.start()
            timeout_s = int(os.getenv("WORKFLOW_GEN_TIMEOUT", "180"))
            p.join(timeout=timeout_s)
            if p.is_alive():
                p.terminate()
                p.join(timeout=5)
                llm_error = f"LLM generation timeout after {timeout_s}s"
            else:
                if parent_conn.poll(1):
                    status, payload = parent_conn.recv()
                    if status == "ok":
                        evo_graph_dict = payload
                    else:
                        llm_error = str(payload)
                else:
                    llm_error = f"LLM generation exited (code={p.exitcode}) without result"
        else:
            try:
                parent_conn, child_conn = mp.get_context("spawn").Pipe(duplex=False)
                _llm_generate_evo_graph(child_conn, env_snapshot)
                if parent_conn.poll(1):
                    status, payload = parent_conn.recv()
                    if status == "ok":
                        evo_graph_dict = payload
                    else:
                        llm_error = str(payload)
                else:
                    llm_error = "LLM generation did not return a result"
            except Exception as e:
                llm_error = f"{type(e).__name__}: {e}\n{traceback.format_exc()}"
    else:
        llm_error = "Generation mode is deterministic_only"

    if evo_graph_dict is None:
        if gen_mode in {"llm_only"}:
            raise RuntimeError(f"LLM-only generation failed:\n{llm_error}")
        dataset_ids_env = os.getenv("FASTGPT_DATASET_IDS", "")
        dataset_ids = [x.strip() for x in dataset_ids_env.split(",") if x.strip()] if dataset_ids_env else None
        evo_graph_dict = _build_deterministic_evo_workflow(dataset_ids=dataset_ids)

    adapter = EvoToFastGPTAdapter(evo_graph_dict)
    fastgpt_json = fixup_fastgpt_workflow(adapter.transform())

    out_path = os.path.abspath(args.out or "zabbix_rag_workflow_quickstart.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(fastgpt_json, f, indent=2, ensure_ascii=False)

    hitl_dir = (os.getenv("WORKFLOW_HITL_DIR") or "").strip()
    if hitl_dir:
        os.makedirs(hitl_dir, exist_ok=True)
        with open(os.path.join(hitl_dir, "evo_graph.json"), "w", encoding="utf-8") as f:
            json.dump(evo_graph_dict, f, indent=2, ensure_ascii=False)
        with open(os.path.join(hitl_dir, "fastgpt_workflow.json"), "w", encoding="utf-8") as f:
            json.dump(fastgpt_json, f, indent=2, ensure_ascii=False)
        os.write(1, f"HITL artifacts written to {hitl_dir}\n".encode("utf-8"))
        if (os.getenv("WORKFLOW_HITL_PAUSE") or "").strip() in {"1", "true", "True"}:
            os.write(1, b"HITL pause enabled. Edit artifacts then rerun.\n")
            return

    if llm_error:
        os.write(1, f"Wrote {out_path} (LLM not used; reason: {llm_error})\n".encode("utf-8"))
    else:
        os.write(1, f"Wrote {out_path} (LLM used)\n".encode("utf-8"))


if __name__ == "__main__":
    main()
