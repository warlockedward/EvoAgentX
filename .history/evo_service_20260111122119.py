
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from typing import List, Dict, Any, Optional, Literal
import uvicorn
import json

# Import the adapter we just created
from evo_fastgpt_adapter import EvoToFastGPTAdapter

import os
from evoagentx.workflow.workflow_generator import WorkFlowGenerator
from evoagentx.models.openai_model import OpenAILLM, OpenAILLMConfig
from evoagentx.models.base_model import LLMConfig
from evoagentx.utils.env import resolve_llm_model, resolve_openai_base_url

# Check for API Key, use mock if not present
USE_MOCK = os.getenv("OPENAI_API_KEY") is None

if not USE_MOCK:
    # Initialize Real EvoAgentX Components
    llm_config = OpenAILLMConfig(
        model=resolve_llm_model(default="gpt-4o"),
        openai_key=os.getenv("OPENAI_API_KEY"),
        openai_base_url=resolve_openai_base_url(),
        temperature=0.0
    )
    llm = OpenAILLM(config=llm_config)
    workflow_generator = WorkFlowGenerator(llm=llm)
else:
    print("WARNING: OPENAI_API_KEY not found. Using Mock Generator.")

# Mocking EvoAgentX Generator for demonstration
class MockWorkFlowGenerator:
    def generate_workflow(self, goal: str, **kwargs):
        # Simulate generating a graph based on goal
        # Returning a dictionary that mimics WorkFlowGraph.to_dict()
        return {
            "nodes": [
                {
                    "name": "search_node",
                    "description": f"Search information about {goal}",
                    "outputs": [{"name": "search_results", "type": "string"}],
                    "agents": [{"prompt": f"Search for {goal}", "tool_names": kwargs.get("tool_names", [])}]
                },
                {
                    "name": "summarize_node",
                    "description": "Summarize findings",
                    "inputs": [{"name": "search_results", "type": "string"}],
                    "outputs": [{"name": "summary", "type": "string"}],
                    "agents": [{"prompt": "Summarize the following: {{ search_results }}"}]
                }
            ],
            "edges": [
                {"source": "search_node", "target": "summarize_node"}
            ]
        }

app = FastAPI(title="Evo-Service", description="Bridge between FastGPT and EvoAgentX")

class WorkflowRequest(BaseModel):
    prompt: str
    available_tools: List[Dict[str, Any]] = [] # Schema Registry info
    target_platform: Literal["fastgpt", "evoagentx"] = "fastgpt"
    
class OptimizationRequest(BaseModel):
    current_prompt: str
    feedback: str
    context: Optional[str] = None

class OptimizationResponse(BaseModel):
    optimized_prompt: str
    improvement_rationale: str

@app.post("/optimize-prompt", response_model=OptimizationResponse)
async def optimize_prompt(request: OptimizationRequest):
    """
    Optimize a system prompt based on user feedback using a simulated TextGrad approach.
    """
    try:
        # Simulate TextGrad optimization logic
        # In a real implementation, this would invoke the TextGrad optimizer
        
        # Meta-Prompt Simulation
        rationale = f"Analyzed feedback: '{request.feedback}'. Detected potential issues with prompt clarity or constraint handling."
        
        # Simple heuristic modification for the prototype
        optimized_prompt = request.current_prompt + "\n\n# Optimization based on feedback:\n"
        if "concise" in request.feedback.lower():
            optimized_prompt += "Ensure the output is concise and to the point."
        elif "format" in request.feedback.lower():
            optimized_prompt += "Strictly follow the requested format."
        elif "error" in request.feedback.lower():
            optimized_prompt += "Double-check for logical errors and hallucinations."
        else:
            optimized_prompt += f"Address the following feedback: {request.feedback}"
            
        return OptimizationResponse(
            optimized_prompt=optimized_prompt,
            improvement_rationale=rationale
        )
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


class WorkflowResponse(BaseModel):
    fastgpt_json: Dict[str, Any]

@app.post("/generate-workflow", response_model=WorkflowResponse)
async def generate_workflow(request: WorkflowRequest):
    """
    Generate a FastGPT workflow JSON from a natural language prompt.
    And save it to a file for manual import.
    """
    print(f"Received generation request for platform: {request.target_platform}")
    try:
        # 1. Extract tool names for EvoAgentX
        tool_names = [t.get("name") for t in request.available_tools]
        
        # 2. Call EvoAgentX Generator
        if not USE_MOCK:
            # Use Real Generator
            # Note: WorkFlowGenerator.generate_workflow returns a WorkFlowGraph object
            workflow_graph = workflow_generator.generate_workflow(
                goal=request.prompt, 
                target_platform=request.target_platform
            )
            evo_graph_dict = workflow_graph.to_dict()
        else:
            # Use Mock Generator
            generator = MockWorkFlowGenerator()
            evo_graph_dict = generator.generate_workflow(goal=request.prompt, tool_names=tool_names)
        
        # 3. Convert to FastGPT JSON using Adapter
        # Only convert if target is fastgpt, otherwise maybe return raw evo graph?
        # But the response model expects fastgpt_json. 
        # For now, we assume this endpoint is specifically for FastGPT export, 
        # so we always adapt, but the GENERATION strategy differs.
        adapter = EvoToFastGPTAdapter(evo_graph_dict, request.available_tools)
        fastgpt_json = adapter.transform()
        
        # 4. Save to file
        output_dir = "output"
        os.makedirs(output_dir, exist_ok=True)
        # Sanitize filename from prompt
        safe_filename = "".join([c for c in request.prompt if c.isalnum() or c in (' ', '-', '_')]).strip().replace(' ', '_')[:50]
        file_path = os.path.join(output_dir, f"fastgpt_workflow_{safe_filename}.json")
        
        with open(file_path, "w", encoding="utf-8") as f:
            json.dump(fastgpt_json, f, indent=2, ensure_ascii=False)
            
        print(f"Workflow saved to: {file_path}")
        
        return WorkflowResponse(fastgpt_json=fastgpt_json)
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8000)
