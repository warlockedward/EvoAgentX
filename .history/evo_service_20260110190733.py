
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from typing import List, Dict, Any, Optional
import uvicorn
import json

# Import the adapter we just created
from evo_fastgpt_adapter import EvoToFastGPTAdapter

# Mocking EvoAgentX Generator for demonstration
# In production, import: from evoagentx.workflow.workflow_generator import WorkFlowGenerator
class MockWorkFlowGenerator:
    def generate(self, goal: str, tools: List[str]):
        # Simulate generating a graph based on goal
        return {
            "nodes": [
                {
                    "name": "search_node",
                    "description": f"Search information about {goal}",
                    "outputs": [{"name": "search_results", "type": "string"}],
                    "agents": [{"prompt": f"Search for {goal}", "tool_names": tools}]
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
    
class WorkflowResponse(BaseModel):
    fastgpt_json: Dict[str, Any]

@app.post("/generate-workflow", response_model=WorkflowResponse)
async def generate_workflow(request: WorkflowRequest):
    """
    Generate a FastGPT workflow JSON from a natural language prompt.
    """
    try:
        # 1. Extract tool names for EvoAgentX
        tool_names = [t.get("name") for t in request.available_tools]
        
        # 2. Call EvoAgentX Generator (Mocked here)
        generator = MockWorkFlowGenerator()
        evo_graph_dict = generator.generate(request.prompt, tool_names)
        
        # 3. Convert to FastGPT JSON using Adapter
        adapter = EvoToFastGPTAdapter(evo_graph_dict, request.available_tools)
        fastgpt_json = adapter.transform()
        
        return WorkflowResponse(fastgpt_json=fastgpt_json)
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8000)
