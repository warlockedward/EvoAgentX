import json
import os
import sys
import os
from evoagentx.workflow import WorkFlowGenerator
from evoagentx.models import OpenAILLMConfig, OpenAILLM
from evoagentx.integrations.fastgpt import export_fastgpt_workflow

def main():
    print("Starting FastGPT Workflow Export Demo...")
    
    # 1. 准备环境 (假设已设置 OPENAI_API_KEY)
    if not os.getenv("OPENAI_API_KEY"):
        print("Warning: OPENAI_API_KEY not set, relying on env or skipping LLM generation.")

    # 2. 定义目标
    goal = "Create a FastGPT workflow that receives a user query, searches knowledge base, and answers it."
    print(f"Goal: {goal}")
    
    # 3. 生成 EvoAgentX Workflow Graph (LLM-based)
    try:
        print("Initializing LLM and Generator...")
        OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
        openai_config = OpenAILLMConfig(
            model="gpt-4o-mini",
            openai_key=OPENAI_API_KEY,
            stream=True,
            output_response=True,
        )
        llm = OpenAILLM(config=openai_config)
        generator = WorkFlowGenerator(llm=llm)
        
        print("Generating Workflow Graph (this may take a few seconds)...")
        # Generate a standard EvoAgentX graph. 
        # The adapter will handle the conversion to FastGPT-specific structure.
        workflow_graph = generator.generate_workflow(goal=goal, target_platform="fastgpt")
        
        print(f"Generated Evo Graph with {len(workflow_graph.nodes)} nodes.")
        for node in workflow_graph.nodes:
            print(f" - Node: {node.name} (Type: {node.type or 'task'})")

        # 4. 导出为 FastGPT JSON
        print("Exporting to FastGPT JSON...")
        fastgpt_json = export_fastgpt_workflow(
            workflow_graph, 
            default_model="gpt-4o",
            include_user_guide=True
        )
        
        # 5. 保存结果
        out_path = "fastgpt_workflow_export.json"
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(fastgpt_json, f, indent=2, ensure_ascii=False)
            
        print(f"Successfully exported FastGPT workflow to {out_path}")
        print(f"JSON Stats - Nodes: {len(fastgpt_json.get('nodes', []))}, Edges: {len(fastgpt_json.get('edges', []))}")
        
    except Exception as e:
        print(f"Error during execution: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)

if __name__ == "__main__":
    main()
