
import os
import sys
import json
from dotenv import load_dotenv
from evoagentx.models import OpenAILLM, OpenAILLMConfig
# from evoagentx.actions.task_planning import TaskPlanningOutput # Causing circular import

# Ensure we can import from local
sys.path.append(os.getcwd())

# 1. Config
load_dotenv(override=True)
api_key = os.getenv("OPENAI_API_KEY")
print(f"Using API Key: {api_key[:5]}...", flush=True)

config = OpenAILLMConfig(
    model="gpt-4o",
    openai_key=api_key,
    temperature=0.0
)
llm = OpenAILLM(config=config)

# 2. Construct Prompt Manually
FASTGPT_INSTRUCTIONS = "Nodes: rag, tool, classify, chat."

GOAL = "Check Zabbix alert."

PROMPT = f"""
Goal: {GOAL}
Instructions: {FASTGPT_INSTRUCTIONS}
Return JSON sub-tasks.
"""

print("Sending Prompt to LLM...", flush=True)
try:
    response_text = llm.single_generate(
        messages=[{"role": "user", "content": PROMPT}],
        parse_mode="str" # Get raw string first to debug
    )
    print("Received Response:", flush=True)
    print(response_text[:500] + "...", flush=True)
    
    # Clean up markdown code blocks if present
    clean_text = response_text.replace("```json", "").replace("```", "").strip()
    
    plan_dict = json.loads(clean_text)
    print("\nParsed JSON successfully.", flush=True)
    
    # Convert to TaskPlanningOutput to validate against Pydantic model
    # Note: We need to map dict to WorkFlowNode objects potentially?
    # TaskPlanningOutput expects sub_tasks as List[WorkFlowNode]
    # But WorkFlowNode expects specific fields.
    
    # Let's use the Generator to build the graph from this dict
    # from evoagentx.workflow import WorkFlowGenerator
    # generator = WorkFlowGenerator(llm=llm)
    # generator.init_module()
    
    # Manually construct the plan object
    # We need to ensure the dict matches TaskPlanningOutput structure
    # which is {"sub_tasks": [...]}
    # And items are WorkFlowNode-compatible dicts.
    
    # We can pass the dict directly to build_workflow_from_plan if we mock the plan object
    # class MockPlan:
    #     def __init__(self, data):
    #         from evoagentx.workflow.workflow_graph import WorkFlowNode
    #         self.sub_tasks = [WorkFlowNode(**t) for t in data["sub_tasks"]]

    # plan = MockPlan(plan_dict)
    
    # print("\nBuilding Workflow Graph...", flush=True)
    # workflow_graph = generator.build_workflow_from_plan(goal=GOAL, plan=plan)
    
    # print("\nAdapting to FastGPT...", flush=True)
    # from evo_fastgpt_adapter import EvoToFastGPTAdapter
    # graph_dict = workflow_graph.to_dict()
    # adapter = EvoToFastGPTAdapter(graph_dict)
    # fastgpt_json = adapter.transform()
    
    # output_path = "zabbix_rag_workflow_llm_manual.json"
    # with open(output_path, "w", encoding="utf-8") as f:
    #     json.dump(fastgpt_json, f, indent=2, ensure_ascii=False)
        
    # print(f"\nSuccess! Generated: {os.path.abspath(output_path)}", flush=True)

except Exception as e:
    print(f"\nError: {e}", flush=True)
    import traceback
    traceback.print_exc()
