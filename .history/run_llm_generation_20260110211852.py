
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

    print("\n--- Starting Workflow Generation (This uses Real LLM) ---\n")
    
    try:
        # Generate Plan Only first to debug
        print("Step 1: Generating Plan...")
        plan_json_str = generator.generate_plan(goal=goal, target_platform="fastgpt")
        
        # Parse the JSON string to inspect
        try:
            plan_data = json.loads(plan_json_str)
            print("\nGenerated Plan JSON (Partial):")
            # Print first 2 tasks to check structure
            print(json.dumps(plan_data.get("sub_tasks", [])[:2], indent=2, ensure_ascii=False))
        except:
            print(f"Raw Plan Output: {plan_json_str[:500]}...")

        # Build Workflow
        print("\nStep 2: Building Workflow Graph...")
        # Note: generate_plan returns a JSON string in current impl of TaskPlanner? 
        # Wait, TaskPlanner.execute calls llm.generate with parser=TaskPlanningOutput
        # So it should return a TaskPlanningOutput object OR a dict if parse_mode="json" returned dict?
        # Let's check TaskPlanner.execute again.
        # It calls llm.generate(..., parser=self.outputs_format, parse_mode="json")
        # OpenAILLM.generate with parse_mode="json" usually returns the parsed object if parser is Pydantic model.
        
        # However, generator.generate_plan returns `message.content`. 
        # Message content is usually string. 
        # Let's check TaskPlanner.execute return type.
        # It returns Message object.
        # But `llm.generate` returns the parsed object if parser is provided?
        # Actually OpenAILLM implementation details matter here. 
        # If llm.generate returns an object, TaskPlanner wraps it in Message?
        
        # Let's assume generator.generate_plan returns the raw string content if it fails to parse, 
        # or the TaskPlanningOutput object if it succeeds?
        # Actually, looking at `workflow_generator.py`:
        # `message: Message = task_planner.execute(...)`
        # `return message.content`
        
        # If `task_planner.execute` returns a Message, `message.content` is likely the *result* of the action.
        # If the action returned a Pydantic object, `message.content` might be that object.
        
        # Let's handle both cases.
        if isinstance(plan_json_str, str):
            # It's a string, we need to parse it to TaskPlanningOutput
            from evoagentx.actions.task_planning import TaskPlanningOutput
            # This implies the LLM failed to parse automatically or returned string
            # We try to parse it
            print("Warning: generate_plan returned string, attempting manual parse...")
            # It might be a JSON string
            plan_dict = json.loads(plan_json_str)
            plan = TaskPlanningOutput(**plan_dict)
        else:
            # It's already the object
            plan = plan_json_str

        workflow_graph = generator.build_workflow_from_plan(goal=goal, plan=plan)
        
        # Step 3: Agents
        # We can skip complex agent generation for now as we just want the structure for FastGPT
        # But we need 'agents' field populated for Classify nodes.
        # The plan generation should have included 'agents' in the sub_tasks if instructions worked.
        
        print("\nStep 3: Adapting to FastGPT...")
        graph_dict = workflow_graph.to_dict()
        
        # Debug: Check if 'type' and 'agents' are present
        print("Checking generated nodes for FastGPT fields:")
        for node in graph_dict["nodes"]:
            print(f"- {node['name']}: type={node.get('type')}, agents_count={len(node.get('agents', []))}")
            if node.get("type") == "classify":
                print(f"  Classify Agents: {node.get('agents')}")

        adapter = EvoToFastGPTAdapter(graph_dict)
        fastgpt_json = adapter.transform()
        
        output_path = "zabbix_rag_workflow_llm.json"
        with open(output_path, "w", encoding="utf-8") as f:
            json.dump(fastgpt_json, f, indent=2, ensure_ascii=False)
            
        print(f"\nSuccess! Generated: {os.path.abspath(output_path)}")

    except Exception as e:
        print(f"\nError: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    main()
