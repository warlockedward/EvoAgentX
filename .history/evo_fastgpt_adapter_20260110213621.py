
import json
import uuid
import re
import os
from typing import Dict, List, Any, Optional, Tuple, Set
from collections import defaultdict, deque

# Constants for Layout
NODE_WIDTH = 300
NODE_HEIGHT = 150 # Estimated height of a node card
SPACING_X = 100
SPACING_Y = 100

# Grid dimensions for the virtual grid
GRID_CELL_WIDTH = 600  # FastGPT nodes are wide
GRID_CELL_HEIGHT = 400

class NodeFactory:
    """
    Factory class to create different types of FastGPT nodes.
    """
    @staticmethod
    def create_chat_node(node_id: str, name: str, description: str, prompt: str, model: str) -> Dict:
        return {
            "nodeId": node_id,
            "name": name,
            "intro": description,
            "avatar": "/imgs/module/ai.png",
            "flowNodeType": "chatNode",
            "inputs": [
                {"key": "model", "value": model, "type": "string", "label": "Model"},
                {"key": "temperature", "value": 0, "type": "number", "label": "Temperature"},
                {"key": "maxToken", "value": 4000, "type": "number", "label": "Max Tokens"},
                {"key": "history", "value": 6, "type": "number", "label": "Chat History"},
                {"key": "userChatInput", "value": "", "type": "string", "label": "User Input"},
                # System prompt added later
            ],
            "outputs": [
                {"id": "answer", "key": "answer", "label": "AI Answer", "type": "string"},
                {"id": "finish", "key": "finish", "label": "Finish", "type": "source"}
            ],
            "_raw_prompt": prompt
        }

    @staticmethod
    def create_plugin_node(node_id: str, name: str, description: str, prompt: str, tool_name: str) -> Dict:
        return {
            "nodeId": node_id,
            "name": name,
            "intro": description,
            "avatar": "/imgs/module/plugin.png",
            "flowNodeType": "pluginNode",
            "inputs": [
                {"key": "pluginId", "value": tool_name, "type": "string", "label": "Plugin ID"},
                {"key": "input", "value": prompt, "type": "string", "label": "Input"}
            ],
            "outputs": [
                {"id": "result", "key": "text", "label": "Result", "type": "string"},
                {"id": "finish", "key": "finish", "label": "Finish", "type": "source"}
            ],
            "_raw_prompt": prompt
        }

    @staticmethod
    def create_dataset_search_node(node_id: str, name: str, description: str, prompt: str, dataset_ids: List[str]) -> Dict:
        return {
            "nodeId": node_id,
            "name": name,
            "intro": description,
            "avatar": "/imgs/module/db.png",
            "flowNodeType": "datasetSearchNode",
            "inputs": [
                {"key": "datasets", "value": dataset_ids, "type": "selectDataset", "label": "Datasets"},
                {"key": "similarity", "value": 0.5, "type": "slider", "label": "Similarity"},
                {"key": "limit", "value": 1500, "type": "number", "label": "Limit"},
                {"key": "userChatInput", "value": prompt, "type": "string", "label": "Query"}
            ],
            "outputs": [
                {"id": "quote", "key": "quote", "label": "Quote", "type": "datasetQuote"},
                {"id": "finish", "key": "finish", "label": "Finish", "type": "source"}
            ],
            "_raw_prompt": prompt
        }

    @staticmethod
    def create_classify_node(node_id: str, name: str, description: str, prompt: str, agents: List[Dict], model: str) -> Dict:
        # FastGPT Classify Node agents structure: {key, value, label}
        # Filter agents that are actual branches (have 'key')
        branches = [a for a in agents if "key" in a]
        
        return {
            "nodeId": node_id,
            "name": name,
            "intro": description,
            "avatar": "/imgs/module/classify.png",
            "flowNodeType": "classifyNode",
            "inputs": [
                {"key": "model", "value": model, "type": "string", "label": "Model"},
                {"key": "systemPrompt", "value": "", "type": "string", "label": "System Prompt"},
                {"key": "history", "value": 6, "type": "number", "label": "History"},
                {"key": "userChatInput", "value": "", "type": "string", "label": "User Input"},
                {"key": "agents", "value": branches, "type": "custom", "label": "Classify Agents"}
            ],
            "outputs": [
                {"id": agent["key"], "key": agent["key"], "label": agent["label"], "type": "source"} 
                for agent in branches
            ],
            "_raw_prompt": prompt
        }

class EvoToFastGPTAdapter:
    """
    Adapter class using a Strategy-like pattern (via internal methods) to convert
    EvoAgentX workflow structures into FastGPT JSON schema.
    """

    def __init__(self, evo_workflow: Dict[str, Any], available_tools: List[Dict] = None):
        self.evo_workflow = evo_workflow
        self.available_tools = available_tools or []
        self.default_model = (
            os.getenv("FASTGPT_MODEL")
            or os.getenv("OPENAI_MODEL")
            or os.getenv("LLM_MODEL")
            or "gpt-4o"
        )
        
        # Internal state
        self.nodes_map: Dict[str, Dict] = {} # Map Evo Name -> FastGPT Node Object
        self.node_id_map: Dict[str, str] = {} # Map Evo Name -> FastGPT Node ID
        self.edges_list: List[Dict] = []
        
        # Dependency Graph for layout
        self.adj_list = defaultdict(list)
        self.rev_adj_list = defaultdict(list)

    def transform(self) -> Dict[str, Any]:
        """
        Main execution flow (The Context).
        1. Parse Topology
        2. Generate Nodes (Logical)
        3. Calculate Layout (Positioning Strategy)
        4. Generate Edges (Connection Strategy)
        5. Resolve Variable References (Data Flow Strategy)
        """
        # 1. Parse Topology
        self._parse_topology()
        
        # 2. Generate Nodes (Logical)
        self._generate_logical_nodes()
        
        # 3. Calculate Layout
        layout_map = self._calculate_layered_layout()
        self._apply_layout(layout_map)
        
        # 4. Generate Edges
        self._generate_edges()
        
        # 5. Resolve References
        self._resolve_variable_references()
        
        return {
            "nodes": list(self.nodes_map.values()),
            "edges": self.edges_list
        }

    def _generate_id(self, prefix: str) -> str:
        return f"{prefix}-{str(uuid.uuid4())[:8]}"

    # --- Strategy 1: Topology Parsing ---
    def _parse_topology(self):
        """
        Builds adjacency lists from EvoWorkflow edges.
        """
        for edge in self.evo_workflow.get("edges", []):
            u, v = edge["source"], edge["target"]
            self.adj_list[u].append(v)
            self.rev_adj_list[v].append(u)

    # --- Strategy 2: Logical Node Generation ---
    def _generate_logical_nodes(self):
        """
        Maps EvoAgentX Tasks to FastGPT Chat Nodes.
        Also creates a Workflow Start Node.
        """
        # 1. Create Workflow Start Node
        start_node_id = self._generate_id("node")
        self.start_node_id = start_node_id # Store for later use
        
        start_node = {
            "nodeId": start_node_id,
            "name": "流程开始",
            "intro": "",
            "avatar": "/imgs/workflow/start.png",
            "flowNodeType": "workflowStart",
            "position": {"x": 0, "y": 0}, # Will be updated by layout
            "inputs": [
                {"key": "userChatInput", "value": "", "type": "string", "label": "用户问题"}
            ],
            "outputs": [
                {"id": "userChatInput", "key": "userChatInput", "label": "用户问题", "type": "source"}
            ]
        }
        self.nodes_map["workflow_start"] = start_node
        self.node_id_map["workflow_start"] = start_node_id

        # 2. Create Task Nodes
        for evo_node in self.evo_workflow.get("nodes", []):
            name = evo_node["name"]
            node_id = self._generate_id("node")
            self.node_id_map[name] = node_id
            
            # Extract prompt info (to be processed later)
            agents = evo_node.get("agents", [])
            raw_prompt = ""
            if agents:
                raw_prompt = agents[0].get("prompt", "") or agents[0].get("system_prompt", "")

            # Determine Node Type
            # Case 1: Knowledge Base Search
            if evo_node.get("type") == "rag" or evo_node.get("tool_name") == "knowledge_base":
                 dataset_ids = evo_node.get("dataset_ids", [])
                 fastgpt_node = NodeFactory.create_dataset_search_node(
                     node_id, name, evo_node.get("description", ""), raw_prompt, dataset_ids
                 )
            
            # Case 2: Explicit Tool/Plugin
            elif evo_node.get("type") == "tool":
                fastgpt_node = NodeFactory.create_plugin_node(
                    node_id, name, evo_node.get("description", ""), raw_prompt, 
                    evo_node.get("tool_name", "custom_plugin")
                )
            
            # Case 3: Classify Node
            elif evo_node.get("type") == "classify":
                fastgpt_node = NodeFactory.create_classify_node(
                    node_id, name, evo_node.get("description", ""), raw_prompt,
                    evo_node.get("agents", []), # Agents list contains branches
                    self.default_model
                )

            # Case 4: Default Chat Node
            else:
                fastgpt_node = NodeFactory.create_chat_node(
                    node_id, name, evo_node.get("description", ""), raw_prompt, self.default_model
                )
            
            fastgpt_node["_evo_outputs"] = evo_node.get("outputs", [])
            self.nodes_map[name] = fastgpt_node

    # --- Strategy 3: Layered DAG Layout ---
    def _calculate_layered_layout(self) -> Dict[str, Dict[str, int]]:
        """
        Implements the Layered DAG Layout algorithm.
        Returns a map: node_name -> {'x': int, 'y': int}
        """
        # 1. Determine Layer (Depth) for each node
        # layer(u) = max(layer(parents)) + 1
        layers: Dict[str, int] = {}
        
        # Explicitly set start node to layer 0
        layers["workflow_start"] = 0
        
        # Find original roots (nodes with no incoming edges in Evo workflow)
        all_task_nodes = set(n["name"] for n in self.evo_workflow.get("nodes", []))
        targets = set(edge["target"] for edge in self.evo_workflow.get("edges", []))
        task_roots = list(all_task_nodes - targets)
        
        # If no task roots but nodes exist (cycle?), pick arbitrary
        if not task_roots and all_task_nodes:
            task_roots = [list(all_task_nodes)[0]]
            
        # Initialize task roots at Layer 1 (after start node)
        memo_depth = {"workflow_start": 0}
        for root in task_roots:
            memo_depth[root] = 1
            
        visiting = set()

        def get_depth(node_name):
            if node_name in memo_depth:
                return memo_depth[node_name]
            if node_name in visiting:
                return 0 # Cycle detected
            
            visiting.add(node_name)
            
            parents = self.rev_adj_list[node_name]
            if not parents:
                # Should be a root, but if we are here, it wasn't caught by task_roots?
                # This case implies it's a disconnected node.
                depth = 1 
            else:
                depth = max(get_depth(p) for p in parents) + 1
            
            visiting.remove(node_name)
            memo_depth[node_name] = depth
            return depth

        for node_name in all_task_nodes:
            get_depth(node_name)
            
        # Group by layer
        layer_groups = defaultdict(list)
        for node_name, depth in memo_depth.items():
            layer_groups[depth].append(node_name)
            
        # 2. Assign Coordinates based on Grid
        layout = {}
        for depth, group in layer_groups.items():
            # Sort for stability
            group.sort()
            for i, node_name in enumerate(group):
                # X = Depth * Width
                # Y = Index * Height
                x = depth * GRID_CELL_WIDTH
                y = i * GRID_CELL_HEIGHT
                layout[node_name] = {"x": x, "y": y}
                
        return layout

    def _apply_layout(self, layout_map: Dict[str, Dict[str, int]]):
        for name, pos in layout_map.items():
            if name in self.nodes_map:
                self.nodes_map[name]["position"] = pos

    # --- Strategy 4: Edge Generation ---
    def _generate_edges(self):
        """
        Maps Evo Dependencies to FastGPT Edges.
        Connects Workflow Start to Root Nodes.
        """
        # 1. Connect Start Node to Root Nodes
        all_nodes = set(n["name"] for n in self.evo_workflow.get("nodes", []))
        targets = set(edge["target"] for edge in self.evo_workflow.get("edges", []))
        roots = list(all_nodes - targets)
        
        # If cycle/no roots, pick arbitrary (fallback)
        if not roots and all_nodes:
            roots = [list(all_nodes)[0]]
            
        start_id = self.start_node_id
        for root in roots:
            root_id = self.node_id_map.get(root)
            if root_id:
                edge = {
                    "source": start_id,
                    "target": root_id,
                    "sourceHandle": f"{start_id}-source-userChatInput",
                    # Handle different target input keys for chatNode vs pluginNode vs datasetSearchNode
                    "targetHandle": f"{root_id}-target-userChatInput",
                    "type": "default"
                }
                
                # Correction: If root is a pluginNode or datasetSearchNode, targetHandle might be different
                root_node = self.nodes_map.get(root)
                if root_node:
                    flow_type = root_node.get("flowNodeType")
                    if flow_type == "pluginNode":
                        edge["targetHandle"] = f"{root_id}-target-input"
                    elif flow_type == "datasetSearchNode":
                        edge["targetHandle"] = f"{root_id}-target-userChatInput"
                    elif flow_type == "classifyNode":
                        edge["targetHandle"] = f"{root_id}-target-userChatInput"
                
                self.edges_list.append(edge)

        # 2. Map Evo Edges
        for edge in self.evo_workflow.get("edges", []):
            u, v = edge["source"], edge["target"]
            u_id = self.node_id_map.get(u)
            v_id = self.node_id_map.get(v)
            
            if u_id and v_id:
                target_handle_key = "userChatInput"
                v_node = self.nodes_map.get(v)
                if v_node:
                    flow_type = v_node.get("flowNodeType")
                    if flow_type == "pluginNode":
                        target_handle_key = "input"
                    elif flow_type == "datasetSearchNode":
                        target_handle_key = "userChatInput"
                    elif flow_type == "classifyNode":
                        target_handle_key = "userChatInput" # Classify usually takes input from userChatInput
                
                # Determine Source Handle
                source_handle = f"{u_id}-source-finish"
                u_node = self.nodes_map.get(u)
                if u_node and u_node.get("flowNodeType") == "classifyNode":
                    # For classify node, source handle depends on the branch condition
                    condition = edge.get("condition")
                    if condition:
                        source_handle = f"{u_id}-source-{condition}"
                    else:
                        # Fallback if condition is missing, maybe default to first output?
                        # Or warn. For now, try to guess or use the first output key.
                        # This might break if condition is mandatory.
                        if u_node["outputs"]:
                             source_handle = f"{u_id}-source-{u_node['outputs'][0]['key']}"

                fastgpt_edge = {
                    "source": u_id,
                    "target": v_id,
                    "sourceHandle": source_handle,
                    "targetHandle": f"{v_id}-target-{target_handle_key}",
                    "type": "default" # or "button" if conditional
                }
                self.edges_list.append(fastgpt_edge)

    # --- Strategy 5: Variable Slot Alignment ---
    def _resolve_variable_references(self):
        """
        Replaces {{ var }} with {{ nodeId.output }}
        """
        for name, node in self.nodes_map.items():
            raw_prompt = node.pop("_raw_prompt", "")
            evo_outputs = node.pop("_evo_outputs", []) # Not currently used in ChatNode outputs, but could be
            
            # Identify parents
            parents = self.rev_adj_list[name]
            
            # Regex replacement
            # Iterate over all parents and their potential outputs
            # Assuming EvoAgentX passes data implicitly or explicitly via variable names
            
            resolved_prompt = raw_prompt

            # Resolve workflow start input
            if "{{userChatInput}}" in resolved_prompt or "{{ userChatInput }}" in resolved_prompt:
                resolved_prompt = resolved_prompt.replace("{{ userChatInput }}", f"{{{{{self.start_node_id}.userChatInput}}}}")
                resolved_prompt = resolved_prompt.replace("{{userChatInput}}", f"{{{{{self.start_node_id}.userChatInput}}}}")
            
            for parent_name in parents:
                parent_id = self.node_id_map.get(parent_name)
                # In Evo, outputs are defined in the parent node. 
                # We need to look up the parent node definition in self.evo_workflow
                parent_evo_node = next((n for n in self.evo_workflow["nodes"] if n["name"] == parent_name), None)
                
                if parent_evo_node:
                    # Check parent type for default output key
                    parent_node_obj = self.nodes_map.get(parent_name)
                    default_output_key = "answer"
                    if parent_node_obj:
                         p_type = parent_node_obj.get("flowNodeType")
                         if p_type == "pluginNode": default_output_key = "text"
                         elif p_type == "datasetSearchNode": default_output_key = "quote"
                         # ClassifyNode doesn't usually output text to prompt, it controls flow.
                         # But if it did, it might not have a general text output.

                    for output in parent_evo_node.get("outputs", []):
                        var_name = output["name"]
                        
                        # Use the correct default output key based on node type
                        fastgpt_ref = f"{{{{{parent_id}.{default_output_key}}}}}"
                        
                        resolved_prompt = resolved_prompt.replace(f"{{{{ {var_name} }}}}", fastgpt_ref)
                        resolved_prompt = resolved_prompt.replace(f"{{{{{var_name}}}}}", fastgpt_ref)
                        
                        # Handle property access like {{ var_name.title }} -> {{ parent_id.answer.title }}
                        # Regex pattern: {{ \s*var_name\.([\w\.\-]+)\s* }}
                        # Updated to support dashes in property names
                        pattern = re.compile(r"\{\{\s*" + re.escape(var_name) + r"\.([\w\.\-]+)\s*\}\}")
                        # Replacement function
                        def repl(match):
                            subpath = match.group(1)
                            return f"{{{{{parent_id}.{default_output_key}.{subpath}}}}}"
                        
                        resolved_prompt = pattern.sub(repl, resolved_prompt)

            # Add the System Prompt Input
            # Only for chatNode. For pluginNode, we already mapped 'input' above.
            # For datasetSearchNode, we mapped 'userChatInput' to prompt.
            flow_type = node.get("flowNodeType")
            
            if flow_type == "chatNode":
                node["inputs"].append({
                    "key": "systemPrompt",
                    "value": resolved_prompt,
                    "type": "string",
                    "label": "System Prompt"
                })
            elif flow_type == "classifyNode":
                 # Classify also uses systemPrompt or userChatInput
                 # We already put userChatInput logic in edges? No, inputs are data.
                 # Let's put the resolved prompt into systemPrompt
                 for inp in node["inputs"]:
                    if inp["key"] == "systemPrompt":
                        inp["value"] = resolved_prompt
            elif flow_type == "pluginNode":
                # For pluginNode, we update the 'input' field
                for inp in node["inputs"]:
                    if inp["key"] == "input":
                        inp["value"] = resolved_prompt
                        break
            elif flow_type == "datasetSearchNode":
                 # For datasetSearchNode, we update the 'userChatInput' field
                for inp in node["inputs"]:
                    if inp["key"] == "userChatInput":
                        inp["value"] = resolved_prompt
                        break
