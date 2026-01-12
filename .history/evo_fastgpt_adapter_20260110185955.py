
import json
import uuid
import networkx as nx
from typing import Dict, List, Any, Optional, Tuple
from collections import defaultdict

class EvoFastGPTAdapter:
    """
    Adapter to convert EvoAgentX WorkflowGraph to FastGPT Workflow JSON.
    """
    
    def __init__(self, evo_workflow_dict: Dict[str, Any], available_tools: List[Dict] = None):
        """
        :param evo_workflow_dict: The dictionary output of EvoAgentX's WorkFlowGraph.to_dict()
        :param available_tools: List of available FastGPT tools/plugins (Schema Registry)
        """
        self.evo_workflow = evo_workflow_dict
        self.available_tools = {t["name"]: t for t in (available_tools or [])}
        
        self.nodes = []
        self.edges = []
        self.node_id_map = {}  # EvoName -> FastGPT_ID
        self.output_map = {}   # (EvoNodeName, OutputName) -> (FastGPT_NodeID, FastGPT_OutputKey)

    def _generate_id(self, prefix: str) -> str:
        return f"{prefix}-{str(uuid.uuid4())[:8]}"

    def _layout_graph(self):
        """
        Compute x, y coordinates for nodes using NetworkX.
        """
        G = nx.DiGraph()
        for node in self.evo_workflow.get("nodes", []):
            G.add_node(node["name"])
        
        for edge in self.evo_workflow.get("edges", []):
            G.add_edge(edge["source"], edge["target"])
            
        # Compute levels for multipartite layout
        for layer, nodes in enumerate(nx.topological_generations(G)):
            for node in nodes:
                G.nodes[node]["layer"] = layer
                
        pos = nx.multipartite_layout(G, subset_key="layer", align="vertical")
        
        # Scale positions to FastGPT canvas space
        layout = {}
        for node, (x, y) in pos.items():
            # NetworkX returns x in [-1, 1], y in [-1, 1] usually, or close.
            # We map layers to X (horizontal flow) and within-layer to Y.
            # But multipartite_layout puts layers on X by default? No, usually generic.
            # Let's verify: multipartite_layout usually positions layers along X axis.
            # We scale: x * 2000, y * 2000 to give enough space.
            layout[node] = {
                "x": int((x + 1) * 600), # Shift to positive
                "y": int(y * 800 + 400)  # Spread vertically
            }
        return layout

    def _resolve_variable_references(self, text: str, current_node_name: str) -> str:
        """
        Replace {{ variable }} with {{ nodeId.output }}
        """
        if not text:
            return ""
            
        # Find predecessors
        predecessors = []
        for edge in self.evo_workflow.get("edges", []):
            if edge["target"] == current_node_name:
                predecessors.append(edge["source"])
                
        # Simple string replacement (regex would be better for production)
        # We assume variable names are unique enough or explicitly mapped
        for pred_name in predecessors:
            pred_node = next((n for n in self.evo_workflow["nodes"] if n["name"] == pred_name), None)
            if not pred_node:
                continue
                
            pred_id = self.node_id_map.get(pred_name)
            
            for output in pred_node.get("outputs", []):
                var_name = output["name"]
                # Patterns to replace: {{var_name}} or {{ var_name }}
                target_ref = f"{{{{{pred_id}.{var_name}}}}}"
                text = text.replace(f"{{{{ {var_name} }}}}", target_ref)
                text = text.replace(f"{{{{{var_name}}}}}", target_ref)
                
        return text

    def convert(self) -> Dict[str, Any]:
        """
        Execute the conversion.
        """
        try:
            layout = self._layout_graph()
        except Exception as e:
            print(f"Layout failed, falling back to grid: {e}")
            layout = {n["name"]: {"x": i*500, "y": 0} for i, n in enumerate(self.evo_workflow.get("nodes", []))}

        # 1. Create Nodes
        for i, evo_node in enumerate(self.evo_workflow.get("nodes", [])):
            node_name = evo_node["name"]
            node_id = self._generate_id("node")
            self.node_id_map[node_name] = node_id
            
            # Determine Node Type
            agents = evo_node.get("agents", [])
            tool_names = agents[0].get("tool_names", []) if agents else []
            
            # If it uses tools -> Plugin/Tool Node (Simplified: we map everything to a Chat Node for now, 
            # but ideally this would be a 'Tool Call' node if FastGPT supports it explicitly in the flow)
            # FastGPT usually uses "Chat Node" which CAN call tools.
            # Or "Plugin Node" for specific HTTP calls.
            
            fastgpt_node = {
                "nodeId": node_id,
                "name": node_name,
                "intro": evo_node.get("description", ""),
                "avatar": "/imgs/module/ai.png",
                "flowNodeType": "chatNode",
                "position": layout.get(node_name, {"x": 0, "y": 0}),
                "inputs": [
                    # Standard Inputs for Chat Node
                    {"key": "model", "value": "gpt-4o", "type": "string", "label": "Model"},
                    {"key": "temperature", "value": 0, "type": "number", "label": "Temperature"},
                    {"key": "maxToken", "value": 4000, "type": "number", "label": "Max Tokens"},
                    {"key": "history", "value": 6, "type": "number", "label": "Chat History"},
                ],
                "outputs": [
                    {"id": "answer", "key": "answer", "label": "AI Answer", "type": "string"},
                    {"id": "finish", "key": "finish", "label": "Finish", "type": "source"}
                ]
            }
            
            # System Prompt
            if agents:
                prompt = agents[0].get("prompt", "") or agents[0].get("system_prompt", "")
                # We resolve references LATER, after all IDs are assigned. 
                # But we need to store the raw prompt first.
                fastgpt_node["_raw_prompt"] = prompt 
                
            # Add custom outputs defined in Evo
            for output in evo_node.get("outputs", []):
                # FastGPT Chat Node typically outputs 'answer'. 
                # If we want structured output, we might need a 'Dataset' node or post-processing.
                # For now, we map them as custom outputs (if supported) or rely on 'answer'.
                pass 

            self.nodes.append(fastgpt_node)

        # 2. Post-process Nodes (Resolve References)
        for node in self.nodes:
            raw_prompt = node.pop("_raw_prompt", "")
            # Find original name
            orig_name = next(k for k, v in self.node_id_map.items() if v == node["nodeId"])
            
            resolved_prompt = self._resolve_variable_references(raw_prompt, orig_name)
            
            node["inputs"].append({
                "key": "systemPrompt", 
                "value": resolved_prompt, 
                "type": "string", 
                "label": "System Prompt"
            })

        # 3. Create Edges
        for evo_edge in self.evo_workflow.get("edges", []):
            source_id = self.node_id_map.get(evo_edge["source"])
            target_id = self.node_id_map.get(evo_edge["target"])
            
            if source_id and target_id:
                self.edges.append({
                    "source": source_id,
                    "target": target_id,
                    "sourceHandle": f"{source_id}-source-finish", # Default handle naming convention
                    "targetHandle": f"{target_id}-target-systemPrompt" # Linking to prompt? Or just flow?
                    # Usually just flow:
                })
                
        return {
            "nodes": self.nodes,
            "edges": self.edges
        }

# Example Usage
if __name__ == "__main__":
    mock_data = {
        "nodes": [
            {
                "name": "research_task",
                "description": "Search for info",
                "outputs": [{"name": "research_summary", "type": "string"}],
                "agents": [{"prompt": "Search for {{ query }}", "tool_names": ["google_search"]}]
            },
            {
                "name": "write_task", 
                "description": "Write report",
                "inputs": [{"name": "research_summary", "type": "string"}],
                "agents": [{"prompt": "Write report based on {{ research_summary }}"}]
            }
        ],
        "edges": [
            {"source": "research_task", "target": "write_task"}
        ]
    }
    
    adapter = EvoFastGPTAdapter(mock_data)
    print(json.dumps(adapter.convert(), indent=2))
