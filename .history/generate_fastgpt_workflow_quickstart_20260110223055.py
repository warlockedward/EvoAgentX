import json
import os
import multiprocessing as mp
from typing import Any, Dict, Optional

from dotenv import load_dotenv

from evo_fastgpt_adapter import EvoToFastGPTAdapter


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
                "agents": [{"name": "rag_agent", "description": "KB Retriever", "prompt": "{{userChatInput}}"}],
            },
            {
                "name": "alert_analysis",
                "description": "Analyze alert with retrieved context and determine next steps.",
                "type": "chat",
                "inputs": [
                    {"name": "goal", "type": "string", "description": "User goal", "required": True},
                    {"name": "kb_context", "type": "string", "description": "KB context", "required": True},
                ],
                "outputs": [{"name": "analysis", "type": "string", "description": "Analysis", "required": True}],
                "agents": [
                    {
                        "name": "analyst",
                        "description": "Alert Analyst",
                        "prompt": "Alert: {{userChatInput}}\n\nKnowledge:\n{{kb_context}}\n\nProvide root cause analysis and what extra metrics might be needed.",
                    }
                ],
            },
            {
                "name": "check_completeness",
                "description": "Check whether information is sufficient to give a final solution.",
                "type": "classify",
                "inputs": [{"name": "goal", "type": "string", "description": "User goal", "required": True}],
                "outputs": [],
                "agents": [
                    {
                        "name": "classifier",
                        "description": "Classifier",
                        "prompt": "Based on the analysis below, decide if we have enough info.\n\n{{analysis}}",
                    },
                    {"key": "sufficient", "value": "sufficient", "label": "Sufficient"},
                    {"key": "insufficient", "value": "insufficient", "label": "Insufficient"},
                ],
            },
            {
                "name": "get_zabbix_item",
                "description": "Call Zabbix API tool to get additional metrics.",
                "type": "tool",
                "tool_name": "ZabbixGetItemValue",
                "inputs": [{"name": "goal", "type": "string", "description": "User goal", "required": True}],
                "outputs": [{"name": "metric_value", "type": "string", "description": "Metric value", "required": True}],
                "agents": [
                    {
                        "name": "tool_runner",
                        "description": "Tool Runner",
                        "prompt": "Use the analysis to decide what item/metric to query.\n\n{{analysis}}",
                    }
                ],
            },
            {
                "name": "refine_analysis",
                "description": "Re-analyze with new metrics and produce the final solution.",
                "type": "chat",
                "inputs": [{"name": "goal", "type": "string", "description": "User goal", "required": True}],
                "outputs": [{"name": "final_solution", "type": "string", "description": "Final solution", "required": True}],
                "agents": [
                    {
                        "name": "refiner",
                        "description": "Refining Analyst",
                        "prompt": "Previous analysis:\n{{analysis}}\n\nNew metric:\n{{metric_value}}\n\nNow provide final solution and concrete next actions.",
                    }
                ],
            },
            {
                "name": "generate_solution",
                "description": "Generate final solution when information is sufficient.",
                "type": "chat",
                "inputs": [{"name": "goal", "type": "string", "description": "User goal", "required": True}],
                "outputs": [{"name": "final_solution", "type": "string", "description": "Final solution", "required": True}],
                "agents": [
                    {
                        "name": "solver",
                        "description": "Solution Generator",
                        "prompt": "Analysis:\n{{analysis}}\n\nProvide final solution and concrete next actions.",
                    }
                ],
            },
        ],
        "edges": [
            {"source": "rag_search", "target": "alert_analysis"},
            {"source": "alert_analysis", "target": "check_completeness"},
            {"source": "check_completeness", "target": "generate_solution", "condition": "sufficient"},
            {"source": "check_completeness", "target": "get_zabbix_item", "condition": "insufficient"},
            {"source": "get_zabbix_item", "target": "refine_analysis"},
        ],
    }


def _llm_generate_evo_graph(conn, env: Dict[str, str]) -> None:
    from evoagentx.models import OpenAILLM, OpenAILLMConfig
    from evoagentx.workflow import WorkFlowGenerator

    os.environ.update(env)
    load_dotenv(override=True)

    openai_key = os.getenv("OPENAI_API_KEY")
    openai_base_url = os.getenv("OPENAI_BASE_URL")
    model = os.getenv("OPENAI_MODEL") or os.getenv("FASTGPT_MODEL") or "gpt-4o"

    if not openai_key:
        conn.send(("error", "Missing OPENAI_API_KEY in environment/.env"))
        return

    llm_config = OpenAILLMConfig(
        model=model,
        openai_key=openai_key,
        openai_base_url=openai_base_url,
        temperature=0,
        stream=False,
        timeout=120,
        max_tokens=2000,
        output_response=False,
    )
    llm = OpenAILLM(config=llm_config)

    goal = """
Create a FastGPT workflow for Zabbix Alert Handling.
1. Receive Zabbix Alert (JSON).
2. Search Knowledge Base (RAG) for history/docs related to the alert.
3. Analyze the alert + knowledge to find root cause.
4. Check if information is sufficient to give a solution (classify: sufficient / insufficient).
5. If sufficient: Generate final solution/advice.
6. If insufficient: Call Zabbix API Tool (tool_name: ZabbixGetItemValue) to get more metrics, re-analyze, then generate final solution.
""".strip()

    wf_generator = WorkFlowGenerator(llm=llm)
    wf_generator.init_module()

    workflow_graph = wf_generator.generate_workflow(goal=goal, target_platform="fastgpt")
    conn.send(("ok", workflow_graph.to_dict()))


def main() -> None:
    load_dotenv(override=True)

    openai_key = os.getenv("OPENAI_API_KEY")
    openai_base_url = os.getenv("OPENAI_BASE_URL")
    model = os.getenv("OPENAI_MODEL") or os.getenv("FASTGPT_MODEL") or "gpt-4o"

    os.write(1, b"Generating workflow (LLM-first, deterministic fallback)...\n")

    evo_graph_dict: Optional[Dict[str, Any]] = None
    llm_error: Optional[str] = None

    ctx = mp.get_context("spawn")
    parent_conn, child_conn = ctx.Pipe(duplex=False)
    env_snapshot = {"OPENAI_API_KEY": openai_key or "", "OPENAI_BASE_URL": openai_base_url or "", "OPENAI_MODEL": model}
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

    if evo_graph_dict is None:
        dataset_ids_env = os.getenv("FASTGPT_DATASET_IDS", "")
        dataset_ids = [x.strip() for x in dataset_ids_env.split(",") if x.strip()] if dataset_ids_env else None
        evo_graph_dict = _build_deterministic_evo_workflow(dataset_ids=dataset_ids)

    adapter = EvoToFastGPTAdapter(evo_graph_dict)
    fastgpt_json = adapter.transform()

    out_path = os.path.abspath("zabbix_rag_workflow_quickstart.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(fastgpt_json, f, indent=2, ensure_ascii=False)

    if llm_error:
        os.write(1, f"Wrote {out_path} (fallback used: {llm_error})\n".encode("utf-8"))
    else:
        os.write(1, f"Wrote {out_path}\n".encode("utf-8"))


if __name__ == "__main__":
    main()
