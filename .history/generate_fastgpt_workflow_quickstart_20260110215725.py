import json
import os

from dotenv import load_dotenv

from evoagentx.models import OpenAILLM, OpenAILLMConfig
from evoagentx.workflow import WorkFlowGenerator
from evo_fastgpt_adapter import EvoToFastGPTAdapter


def main() -> None:
    load_dotenv(override=True)

    openai_key = os.getenv("OPENAI_API_KEY")
    openai_base_url = os.getenv("OPENAI_BASE_URL")
    model = os.getenv("OPENAI_MODEL") or os.getenv("FASTGPT_MODEL") or "gpt-4o"

    if not openai_key:
        raise RuntimeError("Missing OPENAI_API_KEY in environment/.env")

    print("Initializing LLM...", flush=True)
    llm_config = OpenAILLMConfig(
        model=model,
        openai_key=openai_key,
        openai_base_url=openai_base_url,
        temperature=0,
        stream=False,
        timeout=600,
        max_tokens=8192,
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

    print("Generating workflow graph (this calls your LLM)...", flush=True)
    wf_generator = WorkFlowGenerator(llm=llm)
    wf_generator.init_module()

    try:
        print("Step 1/3: generate_plan...", flush=True)
        suggestion = """
Please follow this exact high-level plan and keep outputs concise.
Return JSON only.

sub_tasks skeleton:
1) receive_alert (type=chat): take goal, output alert_json
2) rag_search (type=rag): take goal + alert_json, output kb_context
3) analyze_alert (type=chat): take goal + alert_json + kb_context, output analysis
4) check_completeness (type=classify): take goal + analysis, branches: sufficient/insufficient
5) get_more_metrics (type=tool, tool_name=ZabbixGetItemValue): take goal + analysis, output metric_value
6) refine_analysis (type=chat): take goal + analysis + metric_value, output final_solution
7) generate_solution (type=chat): take goal + analysis, output final_solution

Edges should support:
- check_completeness -> generate_solution (condition=sufficient)
- check_completeness -> get_more_metrics (condition=insufficient)
- get_more_metrics -> refine_analysis
"""
        plan = wf_generator.generate_plan(goal=goal, suggestion=suggestion, target_platform="fastgpt")
        print(f"Plan type: {type(plan)}", flush=True)

        print("Step 2/3: build_workflow_from_plan...", flush=True)
        workflow_graph = wf_generator.build_workflow_from_plan(goal=goal, plan=plan)

        print("Step 3/3: generate_agents...", flush=True)
        workflow_graph = wf_generator.generate_agents(goal=goal, workflow=workflow_graph)
    except BaseException as e:
        import traceback
        print(f"Workflow generation failed ({type(e).__name__}): {e}", flush=True)
        traceback.print_exc()
        raise

    print(f"Workflow generated: nodes={len(workflow_graph.nodes)} edges={len(workflow_graph.edges)}", flush=True)
    evo_graph_dict = workflow_graph.to_dict()
    adapter = EvoToFastGPTAdapter(evo_graph_dict)
    fastgpt_json = adapter.transform()

    out_path = os.path.abspath("zabbix_rag_workflow_quickstart.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(fastgpt_json, f, indent=2, ensure_ascii=False)

    print(out_path, flush=True)


if __name__ == "__main__":
    main()
