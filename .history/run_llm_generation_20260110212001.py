
import os
import sys
import json
from dotenv import load_dotenv
from loguru import logger

# Ensure we can import from local
sys.path.append(os.getcwd())

# Configure logger
logger.remove()
logger.add(sys.stderr, level="INFO")

from evoagentx.models import OpenAILLM, OpenAILLMConfig
from evoagentx.workflow import WorkFlowGenerator
from evo_fastgpt_adapter import EvoToFastGPTAdapter

def main():
    # 1. Load Config
    load_dotenv(override=True)
    api_key = os.getenv("OPENAI_API_KEY")
    base_url = os.getenv("OPENAI_BASE_URL")
    
    if not api_key:
        print("Error: OPENAI_API_KEY not found.")
        return

    print(f"Using LLM: {base_url} (Key: {api_key[:5]}...)")

    # 2. Init LLM
    config = OpenAILLMConfig(
        model="gpt-4o",
        openai_key=api_key,
        temperature=0.0 # Deterministic
    )
    llm = OpenAILLM(config=config)

    # 3. Init Generator
    generator = WorkFlowGenerator(llm=llm)
    generator.init_module()

    # 4. Define Goal
    goal = """
    Create a FastGPT workflow for Zabbix Alert Handling.
    Steps:
    1. Receive Zabbix Alert (JSON).
    2. Search Knowledge Base (RAG) for history/docs related to the alert.
    3. Analyze the alert + knowledge to find root cause.
    4. Check if information is sufficient to give a solution.
       - Use a 'classify' node with branches: "sufficient", "insufficient".
    5. If sufficient: Generate final solution/advice.
    6. If insufficient:
       - Call Zabbix API Tool (name: "ZabbixGetItemValue") to get more metrics.
       - Re-analyze with new data.
       - Then Generate final solution.
    """

    print("\n--- Starting Workflow Generation (This uses Real LLM) ---\n", flush=True)
    
    try:
        # Generate Plan Only first to debug
        print("Step 1: Generating Plan...", flush=True)
        # generator.generate_plan returns the parsed Pydantic object (TaskPlanningOutput) directly
        # because TaskPlanning action uses a parser.
        plan_result = generator.generate_plan(goal=goal, target_platform="fastgpt")
        
        print(f"Plan Generated. Type: {type(plan_result)}", flush=True)
        
        if hasattr(plan_result, "sub_tasks"):
            print(f"Sub-tasks count: {len(plan_result.sub_tasks)}", flush=True)
            # Serialize for inspection
            print(json.dumps([t.to_dict() for t in plan_result.sub_tasks[:2]], indent=2, ensure_ascii=False), flush=True)
            plan = plan_result
        elif isinstance(plan_result, str):
            print(f"Plan is string: {plan_result[:200]}...", flush=True)
            try:
                plan_dict = json.loads(plan_result)
                from evoagentx.actions.task_planning import TaskPlanningOutput
                plan = TaskPlanningOutput(**plan_dict)
            except Exception as e:
                print(f"Failed to parse plan string: {e}", flush=True)
                sys.exit(1)
        else:
            print(f"Unknown plan result: {plan_result}", flush=True)
            sys.exit(1)

        # Build Workflow
        print("\nStep 2: Building Workflow Graph...", flush=True)
        workflow_graph = generator.build_workflow_from_plan(goal=goal, plan=plan)
        
        print(f"Graph Built. Nodes: {len(workflow_graph.nodes)}, Edges: {len(workflow_graph.edges)}", flush=True)

        print("\nStep 3: Adapting to FastGPT...", flush=True)
        graph_dict = workflow_graph.to_dict()
        
        adapter = EvoToFastGPTAdapter(graph_dict)
        fastgpt_json = adapter.transform()
        
        output_path = "zabbix_rag_workflow_llm.json"
        with open(output_path, "w", encoding="utf-8") as f:
            json.dump(fastgpt_json, f, indent=2, ensure_ascii=False)
            
        print(f"\nSuccess! Generated: {os.path.abspath(output_path)}", flush=True)

    except Exception as e:
        print(f"\nError: {e}", flush=True)
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    main()
