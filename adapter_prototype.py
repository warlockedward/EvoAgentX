
import json
import uuid
from collections import defaultdict, deque
from typing import Dict, List, Any

class FastGPTAdapter:
    def __init__(self, evo_workflow: Dict[str, Any]):
        self.evo_workflow = evo_workflow
        self.nodes = []
        self.edges = []
        self.node_map = {}  # Map EvoAgentX node name to FastGPT node ID
        self.param_map = {} # Map (node_name, param_name) to FastGPT reference

    def generate_id(self, prefix: str = "") -> str:
        return f"{prefix}_{str(uuid.uuid4())[:8]}"

    def layout_nodes(self):
        """
        Simple topological sort + level-based layout
        """
        # Build graph
        graph = defaultdict(list)
        in_degree = defaultdict(int)
        all_nodes = set()
        
        for edge in self.evo_workflow.get("edges", []):
            u, v = edge["source"], edge["target"]
            graph[u].append(v)
            in_degree[v] += 1
            all_nodes.add(u)
            all_nodes.add(v)
            
        # Initialize queue with 0 in-degree nodes
        queue = deque([n for n in all_nodes if in_degree[n] == 0])
        levels = {} # node -> level
        for n in queue:
            levels[n] = 0
            
        processed = []
        
        while queue:
            u = queue.popleft()
            processed.append(u)
            
            for v in graph[u]:
                in_degree[v] -= 1
                levels[v] = max(levels.get(v, 0), levels[u] + 1)
                if in_degree[v] == 0:
                    queue.append(v)
                    
        # Assign coordinates
        level_counts = defaultdict(int)
        layout = {}
        for node_name in processed:
            lvl = levels.get(node_name, 0)
            count = level_counts[lvl]
            layout[node_name] = {
                "x": lvl * 600,
                "y": count * 400
            }
            level_counts[lvl] += 1
            
        return layout

    def resolve_variable_references(self):
        """
        Identify where each input parameter comes from (which predecessor node output).
        """
        # Pre-process outputs to know who produces what
        producer_map = {} # param_name -> node_name (Assuming unique param names for simplicity, or nearest predecessor)
        
        # In a real implementation, we need to traverse edges to find the specific predecessor.
        # Here we simplify by checking direct predecessors.
        
        node_outputs = {} # node_name -> set(output_names)
        for node in self.evo_workflow["nodes"]:
            outputs = [p["name"] for p in node.get("outputs", [])]
            node_outputs[node["name"]] = set(outputs)

        # Build reverse graph for predecessors
        predecessors = defaultdict(list)
        for edge in self.evo_workflow.get("edges", []):
            predecessors[edge["target"]].append(edge["source"])

        for node in self.evo_workflow["nodes"]:
            node_name = node["name"]
            inputs = [p["name"] for p in node.get("inputs", [])]
            
            for input_param in inputs:
                # Find which predecessor produces this input
                source_node = None
                for pred in predecessors[node_name]:
                    if input_param in node_outputs.get(pred, set()):
                        source_node = pred
                        break
                
                if source_node:
                    # Construct FastGPT reference: {{nodeId.outputName}}
                    # Note: FastGPT usually uses node ID, not name.
                    # We will format this later once node IDs are assigned.
                    self.param_map[(node_name, input_param)] = (source_node, input_param)

    def transform(self):
        layout = self.layout_nodes()
        self.resolve_variable_references()
        
        # 1. Create Nodes
        for evo_node in self.evo_workflow["nodes"]:
            node_name = evo_node["name"]
            node_id = f"node_{node_name}" # Simplified ID for readability
            self.node_map[node_name] = node_id
            
            # Basic Chat Node Structure (Simplified FastGPT Schema)
            fastgpt_node = {
                "nodeId": node_id,
                "name": node_name,
                "intro": evo_node.get("description", ""),
                "flowNodeType": "chatNode", # Mapping Strategy 1: Map all to ChatNode
                "position": layout.get(node_name, {"x":0, "y":0}),
                "inputs": [],
                "outputs": []
            }
            
            # Handle Inputs (System Prompt & Variables)
            agents = evo_node.get("agents", [])
            if agents:
                agent = agents[0] # Assuming single agent per node
                prompt_template = agent.get("prompt", "")
                
                # Replace {{variable}} with {{nodeId.variable}}
                # Logic: Iterate over mapped params for this node and replace in string
                for input_param in [p["name"] for p in evo_node.get("inputs", [])]:
                    if (node_name, input_param) in self.param_map:
                        source_node, source_param = self.param_map[(node_name, input_param)]
                        source_node_id = f"node_{source_node}"
                        
                        # FastGPT Reference Syntax (Example)
                        ref_string = f"{{{{{source_node_id}.{source_param}}}}}"
                        
                        # Replace in prompt
                        # Note: Jinja2 uses {{ var }}, so we might need to be careful not to double brace if not needed
                        # But FastGPT uses {{ }} for variable insertion.
                        prompt_template = prompt_template.replace(f"{{{{ {input_param} }}}}", ref_string)
                        prompt_template = prompt_template.replace(f"{{{{{input_param}}}}}", ref_string)
                
                # Add System Prompt Input
                fastgpt_node["inputs"].append({
                    "key": "systemPrompt",
                    "type": "string",
                    "value": prompt_template,
                    "label": "System Prompt"
                })

                # Add User Inputs (if any specific ones needed)
                # ...

            # Handle Outputs
            for output in evo_node.get("outputs", []):
                fastgpt_node["outputs"].append({
                    "id": output["name"],
                    "key": output["name"],
                    "label": output.get("description", output["name"]),
                    "type": output["type"]
                })
                
            self.nodes.append(fastgpt_node)

        # 2. Create Edges
        for evo_edge in self.evo_workflow["edges"]:
            source_id = self.node_map.get(evo_edge["source"])
            target_id = self.node_map.get(evo_edge["target"])
            
            if source_id and target_id:
                self.edges.append({
                    "source": source_id,
                    "target": target_id,
                    "sourceHandle": "source_handle_default", # Simplification
                    "targetHandle": "target_handle_default"
                })

        return {
            "nodes": self.nodes,
            "edges": self.edges
        }

# --- Usage Example ---

# Mock EvoAgentX Workflow (Snippet from recipe_meal_plan)
mock_evo_workflow = {
    "nodes": [
        {
            "name": "parse_user_goal",
            "description": "Extract preferences",
            "inputs": [{"name": "goal", "type": "string", "required": True}],
            "outputs": [{"name": "user_preferences", "type": "object", "required": True}],
            "agents": [{
                "name": "parser_agent",
                "prompt": "Extract from {{ goal }}: preferences."
            }]
        },
        {
            "name": "generate_plan",
            "description": "Generate weekly plan",
            "inputs": [{"name": "user_preferences", "type": "object", "required": True}],
            "outputs": [{"name": "meal_plan", "type": "object", "required": True}],
            "agents": [{
                "name": "planner_agent",
                "prompt": "Based on {{ user_preferences }}, create a plan."
            }]
        }
    ],
    "edges": [
        {"source": "parse_user_goal", "target": "generate_plan"}
    ]
}

if __name__ == "__main__":
    adapter = FastGPTAdapter(mock_evo_workflow)
    fastgpt_json = adapter.transform()
    print(json.dumps(fastgpt_json, indent=2))
