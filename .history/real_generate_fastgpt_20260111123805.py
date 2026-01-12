
import os
import json
import sys
from dotenv import load_dotenv
from loguru import logger

# Ensure we can import from local
sys.path.append(os.getcwd())

# Configure logger to stderr
logger.remove()
logger.add(sys.stderr, level="DEBUG")

from evoagentx.models import OpenAILLM, OpenAILLMConfig
from evoagentx.workflow import WorkFlowGenerator, WorkFlowGraph
from evo_fastgpt_adapter import EvoToFastGPTAdapter
from evoagentx.models import build_openai_llm_from_env
from evoagentx.utils.env import resolve_llm_model, resolve_openai_base_url

# 1. Config
load_dotenv(override=True)
api_key = os.getenv("OPENAI_API_KEY")
base_url = resolve_openai_base_url()

print(f"API Key: {api_key[:5]}...")
print(f"Base URL: {base_url}")

config = OpenAILLMConfig(
    model=resolve_llm_model(default="gpt-4o"),
    openai_key=api_key,
    openai_base_url=base_url,
    temperature=0.0 # Deterministic
)
llm = build_openai_llm_from_env(model_default=resolve_llm_model(default="gpt-4o"), temperature=0.0, stream=False, load_env=False)

# 2. Generator
generator = WorkFlowGenerator(llm=llm)
generator.init_module() # Explicitly init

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

print("Generating workflow plan with LLM...")
try:
    # workflow_graph = generator.generate_workflow(goal=goal, target_platform="fastgpt")
    
    # Decompose generation to see where it hangs
    print("Step 1: Generating Plan...")
    plan_content = generator.generate_plan(goal=goal, target_platform="fastgpt")
    print(f"Plan generated: {plan_content}")
    
    print("Step 2: Building Workflow...")
    workflow_graph = generator.build_workflow_from_plan(goal=goal, plan=plan_content)
    
    print("Step 3: Generating Agents...")
    workflow_graph = generator.generate_agents(goal=goal, workflow=workflow_graph)
    
except Exception as e:
    print(f"Error generating workflow: {e}")
    import traceback
    traceback.print_exc()
    sys.exit(1)

# 3. Inspect Generated Graph (Debugging)
print("\nGenerated Nodes:")
for node in workflow_graph.nodes:
    print(f"- {node.name} (Type: {getattr(node, 'type', 'N/A')})")
    if getattr(node, 'agents', None):
         print(f"  Agents: {node.agents}")

print("\nGenerated Edges:")
for edge in workflow_graph.edges:
    print(f"- {edge.source} -> {edge.target} (Condition: {getattr(edge, 'condition', 'None')})")

# 4. Adapt to FastGPT
print("\nAdapting to FastGPT JSON...")
evo_graph_dict = workflow_graph.to_dict()
adapter = EvoToFastGPTAdapter(evo_graph_dict)
fastgpt_json = adapter.transform()

# 5. Save
output_path = "zabbix_rag_workflow_real.json"
with open(output_path, "w", encoding="utf-8") as f:
    json.dump(fastgpt_json, f, indent=2, ensure_ascii=False)

print(f"\nSuccessfully generated: {os.path.abspath(output_path)}")
