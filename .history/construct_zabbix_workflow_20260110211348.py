
import json
import os
import sys
from typing import List

# Ensure we can import from local
sys.path.append(os.getcwd())

from evoagentx.workflow import WorkFlowGraph
from evoagentx.workflow.workflow_graph import WorkFlowNode, WorkFlowEdge
from evo_fastgpt_adapter import EvoToFastGPTAdapter

def create_zabbix_workflow():
    # 1. Define Nodes
    
    # Node 1: Start (Implicitly handled by Adapter as workflow_start, but we can define the first task)
    # The Adapter creates a "workflow_start" node automatically. 
    # The first task node will receive the user input.
    
    # Node 2: RAG Search
    rag_node = WorkFlowNode(
        name="rag_search",
        description="Search knowledge base for alert history",
        type="rag",
        inputs=[], # Will be connected to start
        outputs=[{"name": "context", "type": "string", "description": "Retrieved context"}],
        dataset_ids=["dataset-placeholder-id"],
        agents=[{"name": "rag_agent", "description": "Search agent", "prompt": "{{userChatInput}}"}] 
    )
    
    # Node 3: Analysis
    analysis_node = WorkFlowNode(
        name="alert_analysis",
        description="Analyze alert with context",
        type="chat",
        inputs=[
            {"name": "alert_info", "type": "string", "description": "Alert JSON data"},
            {"name": "context", "type": "string", "description": "RAG Context"}
        ],
        outputs=[{"name": "analysis", "type": "string", "description": "Analysis Result"}],
        agents=[{
            "name": "analyst",
            "description": "Alert Analyst",
            "prompt": """
            Analyze the following alert:
            {{ alert_info }}
            
            Context:
            {{ context }}
            
            Determine if we have enough info.
            """
        }]
    )
    
    # Node 4: Classify (Check Completeness)
    classify_node = WorkFlowNode(
        name="check_completeness",
        description="Check if information is sufficient",
        type="classify",
        inputs=[{"name": "analysis", "type": "string", "description": "Analysis Input"}],
        outputs=[], # Classify outputs are branches
        agents=[
            # Dummy agent for prompt
            {"name": "classifier", "description": "Classifier", "prompt": "Based on {{ analysis }}, is info sufficient?"}
        ]
    )
    # We will inject the actual branch agents in the post-processing step because WorkFlowNode validation might reject them
    # or we make them comply. Let's rely on the post-processing I added below.

    # Node 5: Tool (Get Item Value)
    tool_node = WorkFlowNode(
        name="get_zabbix_item",
        description="Get additional metrics from Zabbix",
        type="tool",
        tool_name="ZabbixGetItemValue",
        inputs=[{"name": "analysis", "type": "string", "description": "Tool Input"}],
        outputs=[{"name": "metric_value", "type": "string", "description": "Metric Value"}],
        agents=[{"name": "tool_runner", "description": "Tool Runner", "prompt": "{{ analysis }}"}]
    )
    
    # Node 6: Refine Analysis
    refine_node = WorkFlowNode(
        name="refine_analysis",
        description="Re-analyze with new metrics",
        type="chat",
        inputs=[
            {"name": "metric_value", "type": "string", "description": "New Metric"},
            {"name": "analysis", "type": "string", "description": "Previous Analysis"}
        ],
        outputs=[{"name": "final_analysis", "type": "string", "description": "Refined Analysis"}],
        agents=[{
            "name": "refiner",
            "description": "Refining Analyst",
            "prompt": """
            Previous analysis: {{ analysis }}
            New Metric: {{ metric_value }}
            
            Provide final solution.
            """
        }]
    )
    
    # Node 7: Final Solution (Sufficient Path)
    final_node = WorkFlowNode(
        name="generate_solution",
        description="Generate final solution",
        type="chat",
        inputs=[{"name": "analysis", "type": "string", "description": "Analysis Input"}],
        outputs=[{"name": "solution", "type": "string", "description": "Final Solution"}],
        agents=[{
            "name": "solver",
            "description": "Solution Generator",
            "prompt": "Generate solution based on: {{ analysis }}"
        }]
    )

    nodes = [rag_node, analysis_node, classify_node, tool_node, refine_node, final_node]
    
    # 2. Define Edges
    edges = [
        # Start -> RAG (Implicit in logic, but we need edge in graph)
        # We assume Adapter connects Start to roots. 
        # RAG is a root here.
        
        # RAG -> Analysis
        WorkFlowEdge(source="rag_search", target="alert_analysis"),
        
        # Analysis -> Classify
        WorkFlowEdge(source="alert_analysis", target="check_completeness"),
        
        # Classify -> Final (Sufficient)
        WorkFlowEdge(source="check_completeness", target="generate_solution", condition="sufficient"),
        
        # Classify -> Tool (Insufficient)
        WorkFlowEdge(source="check_completeness", target="get_zabbix_item", condition="insufficient"),
        
        # Tool -> Refine
        WorkFlowEdge(source="get_zabbix_item", target="refine_analysis"),
        
        # Refine needs Analysis output too? Yes, but graph is DAG. 
        # Variable resolution handles data flow. Edge handles control flow.
    ]
    
    # 3. Create Graph
    graph = WorkFlowGraph(
        goal="Handle Zabbix Alert",
        nodes=nodes,
        edges=edges
    )
    
    return graph

if __name__ == "__main__":
    print("Constructing Zabbix Workflow Graph...")
    graph = create_zabbix_workflow()
    
    print("Adapting to FastGPT JSON...")
    # Convert Graph to Dict (EvoToFastGPTAdapter expects dict)
    # We need to manually serialize because to_dict might not include our custom fields perfectly
    # or we can trust the object structure if Adapter was updated to handle objects.
    # The current Adapter expects DICT.
    
    # Let's use graph.to_dict() but ensure custom fields are preserved.
    # WorkFlowNode Pydantic model might strip unknown fields if not configured.
    # I added `type` to WorkFlowNode in previous thought but didn't actually edit the file?
    # Wait, I did NOT edit WorkFlowNode class definition in `workflow_graph.py`.
    # I only read it.
    # I need to ensure `type` and `tool_name` are preserved.
    
    # Hack: Convert to dict manually for the custom fields
    graph_dict = graph.to_dict()
    
    # Re-inject custom fields that might be missing in Pydantic serialization
    # if they are not defined in WorkFlowNode schema
    for node_dict in graph_dict["nodes"]:
        name = node_dict["name"]
        if name == "rag_search":
            node_dict["type"] = "rag"
            node_dict["dataset_ids"] = ["dataset-placeholder-id"]
        elif name == "check_completeness":
            node_dict["type"] = "classify"
            node_dict["agents"] = [
                {"key": "sufficient", "value": "sufficient", "label": "Sufficient"},
                {"key": "insufficient", "value": "insufficient", "label": "Insufficient"}
            ]
            # Add prompt
            node_dict["agents"].insert(0, {"prompt": "Based on {{ analysis }}, is info sufficient?"})
        elif name == "get_zabbix_item":
            node_dict["type"] = "tool"
            node_dict["tool_name"] = "ZabbixGetItemValue"
    
    # Inject condition into edges
    for edge_dict in graph_dict["edges"]:
        source = edge_dict["source"]
        target = edge_dict["target"]
        if source == "check_completeness":
            if target == "generate_solution":
                edge_dict["condition"] = "sufficient"
            elif target == "get_zabbix_item":
                edge_dict["condition"] = "insufficient"

    adapter = EvoToFastGPTAdapter(graph_dict)
    fastgpt_json = adapter.transform()
    
    output_path = "zabbix_rag_workflow_final.json"
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(fastgpt_json, f, indent=2, ensure_ascii=False)
        
    print(f"Successfully generated: {os.path.abspath(output_path)}")
