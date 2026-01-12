
import json
import uuid
import re
import os
from typing import Dict, List, Any, Optional, Tuple, Set
from collections import defaultdict, deque

from evoagentx.utils.env import resolve_fastgpt_workflow_model

from evoagentx.integrations.fastgpt.node_catalog import FastGPTNodeCatalog

# Constants for Layout
NODE_WIDTH = 300
NODE_HEIGHT = 150 # Estimated height of a node card
SPACING_X = 100
SPACING_Y = 100

# Grid dimensions for the virtual grid
GRID_CELL_WIDTH = 600  # FastGPT nodes are wide
GRID_CELL_HEIGHT = 400


def _resolve_fastgpt_plugin_flow_node_type() -> str:
    v = (os.getenv("FASTGPT_PLUGIN_FLOW_NODE_TYPE") or "").strip()
    if v:
        return v
    try:
        if FastGPTNodeCatalog().load().get_template("tool") is not None:
            return "tool"
    except Exception:
        pass
    return "pluginModule"


def _resolve_fastgpt_http_flow_node_type() -> str:
    v = (os.getenv("FASTGPT_HTTP_FLOW_NODE_TYPE") or "").strip()
    return v or "httpRequest468"


def _is_http_node_type(flow_node_type: Any) -> bool:
    return isinstance(flow_node_type, str) and flow_node_type.startswith("httpRequest")


def _is_plugin_node_type(flow_node_type: Any) -> bool:
    return flow_node_type in {"pluginModule", "pluginNode", "tool"}


def _preferred_output_key(node: Any) -> Optional[str]:
    if not isinstance(node, dict):
        return None
    outs = node.get("outputs") or []
    keys: List[str] = []
    for o in outs:
        if not isinstance(o, dict):
            continue
        if o.get("type") == "error":
            continue
        k = o.get("key") or o.get("id")
        if isinstance(k, str) and k.strip():
            keys.append(k.strip())
    if not keys:
        return None
    for pref in ("answerText", "text", "httpRawResponse", "quoteQA"):
        if pref in keys:
            return pref
    return keys[0]

class NodeFactory:
    """
    Factory class to create different types of FastGPT nodes.
    """
    @staticmethod
    def create_from_catalog(
        *,
        node_id: str,
        name: str,
        description: str,
        flow_node_type: str,
        prompt: str = "",
        model: Optional[str] = None,
        tool_name: Optional[str] = None,
        dataset_ids: Optional[List[str]] = None,
    ) -> Dict:
        catalog = FastGPTNodeCatalog().load()
        base = catalog.get_template(flow_node_type, plugin_id=tool_name) or {}
        node = base if base else {"flowNodeType": flow_node_type, "inputs": [], "outputs": []}

        node["nodeId"] = node_id
        node["name"] = name
        node["intro"] = description
        node["flowNodeType"] = flow_node_type
        if "position" not in node:
            node["position"] = {"x": 0, "y": 0}

        if tool_name and flow_node_type == "tool":
            node["pluginId"] = tool_name
            tc = node.get("toolConfig")
            if isinstance(tc, dict):
                st = tc.get("systemTool")
                if isinstance(st, dict) and isinstance(st.get("toolId"), str):
                    st["toolId"] = tool_name

        inputs = node.get("inputs") or []
        for inp in inputs:
            if not isinstance(inp, dict):
                continue
            k = inp.get("key")
            if model and k == "model":
                inp["value"] = model
            if dataset_ids is not None and k == "datasets":
                inp["value"] = dataset_ids
            if prompt:
                if k in {"systemPrompt", "description", "system_textareaInput", "system_textarea", "code", "content", "text"}:
                    if inp.get("value") in (None, "", [], {}):
                        inp["value"] = prompt

        node["_raw_prompt"] = prompt
        return node
    @staticmethod
    def create_chat_node(node_id: str, name: str, description: str, prompt: str, model: str) -> Dict:
        catalog = FastGPTNodeCatalog().load()
        base = catalog.get_template("chatNode") or {}
        node = base if base else {
            "nodeId": node_id,
            "name": name,
            "intro": description,
            "avatar": "/imgs/workflow/AI.png",
            "flowNodeType": "chatNode",
            "showStatus": True,
            "inputs": [
                {
                    "key": "model",
                    "renderTypeList": ["settingLLMModel", "reference"],
                    "label": "core.module.input.label.aiModel",
                    "valueType": "string",
                    "type": "selectLLMModel",
                    "required": True,
                    "showTargetInApp": False,
                    "showTargetInPlugin": False,
                    "value": model,
                    "connected": False,
                    "selectedTypeIndex": 0,
                },
                {
                    "key": "temperature",
                    "renderTypeList": ["hidden"],
                    "label": "",
                    "value": 0,
                    "valueType": "number",
                    "min": 0,
                    "max": 10,
                    "step": 1,
                    "type": "hidden",
                    "showTargetInApp": False,
                    "showTargetInPlugin": False,
                    "connected": False,
                    "selectedTypeIndex": 0,
                },
                {
                    "key": "maxToken",
                    "renderTypeList": ["hidden"],
                    "label": "",
                    "value": 2000,
                    "valueType": "number",
                    "min": 100,
                    "max": 4000,
                    "step": 50,
                    "type": "hidden",
                    "showTargetInApp": False,
                    "showTargetInPlugin": False,
                    "connected": False,
                    "selectedTypeIndex": 0,
                },
                {
                    "key": "isResponseAnswerText",
                    "renderTypeList": ["hidden"],
                    "label": "",
                    "value": True,
                    "valueType": "boolean",
                    "type": "hidden",
                    "showTargetInApp": False,
                    "showTargetInPlugin": False,
                    "connected": False,
                    "selectedTypeIndex": 0,
                },
                {
                    "key": "quoteTemplate",
                    "renderTypeList": ["hidden"],
                    "label": "",
                    "valueType": "string",
                    "type": "hidden",
                    "showTargetInApp": False,
                    "showTargetInPlugin": False,
                    "connected": False,
                    "selectedTypeIndex": 0,
                },
                {
                    "key": "quotePrompt",
                    "renderTypeList": ["hidden"],
                    "label": "",
                    "valueType": "string",
                    "type": "hidden",
                    "showTargetInApp": False,
                    "showTargetInPlugin": False,
                    "connected": False,
                    "selectedTypeIndex": 0,
                },
                {
                    "key": "systemPrompt",
                    "renderTypeList": ["textarea", "reference"],
                    "max": 3000,
                    "valueType": "string",
                    "label": "core.ai.Prompt",
                    "description": "core.app.tip.chatNodeSystemPromptTip",
                    "placeholder": "core.app.tip.chatNodeSystemPromptTip",
                    "type": "textarea",
                    "showTargetInApp": True,
                    "showTargetInPlugin": True,
                    "value": prompt,
                    "connected": False,
                    "selectedTypeIndex": 0,
                },
                {
                    "key": "history",
                    "renderTypeList": ["numberInput", "reference"],
                    "valueType": "chatHistory",
                    "label": "core.module.input.label.chat history",
                    "required": True,
                    "min": 0,
                    "max": 30,
                    "value": 6,
                    "type": "numberInput",
                    "showTargetInApp": True,
                    "showTargetInPlugin": True,
                    "connected": False,
                    "selectedTypeIndex": 0,
                },
                {
                    "key": "userChatInput",
                    "renderTypeList": ["reference", "textarea"],
                    "valueType": "string",
                    "label": "问题输入",
                    "required": True,
                    "toolDescription": "用户问题",
                    "type": "custom",
                    "showTargetInApp": True,
                    "showTargetInPlugin": True,
                    "connected": False,
                    "selectedTypeIndex": 0,
                    "value": "",
                },
            ],
            "outputs": [
                {
                    "id": "answerText",
                    "type": "static",
                    "key": "answerText",
                    "valueType": "string",
                    "label": "core.module.output.label.Ai response content",
                    "description": "core.module.output.description.Ai response content",
                },
                {
                    "id": "history",
                    "type": "static",
                    "key": "history",
                    "valueType": "chatHistory",
                    "label": "core.module.output.label.New context",
                    "description": "core.module.output.description.New context",
                },
            ],
            "_raw_prompt": prompt
        }
        node["nodeId"] = node_id
        node["name"] = name
        node["intro"] = description
        node["flowNodeType"] = "chatNode"
        if "position" not in node:
            node["position"] = {"x": 0, "y": 0}
        for inp in node.get("inputs") or []:
            if isinstance(inp, dict) and inp.get("key") == "model":
                inp["value"] = model
            if isinstance(inp, dict) and inp.get("key") == "systemPrompt":
                inp["value"] = prompt
        node["_raw_prompt"] = prompt
        return node

    @staticmethod
    def create_plugin_node(node_id: str, name: str, description: str, prompt: str, tool_name: str) -> Dict:
        catalog = FastGPTNodeCatalog().load()
        flow_node_type = _resolve_fastgpt_plugin_flow_node_type()
        base = (
            catalog.get_template(flow_node_type, plugin_id=tool_name)
            or catalog.get_template(flow_node_type)
            or catalog.get_template("tool", plugin_id=tool_name)
            or catalog.get_template("tool")
            or catalog.get_template("pluginModule")
            or catalog.get_template("pluginNode")
            or {}
        )
        node = base if base else {
            "nodeId": node_id,
            "name": name,
            "intro": description,
            "avatar": "/imgs/workflow/textEditor.svg",
            "flowNodeType": flow_node_type,
            "showStatus": False,
            "inputs": [
                {
                    "key": "system_addInputParam",
                    "valueType": "dynamic",
                    "label": "动态外部数据",
                    "renderTypeList": ["addInputParam"],
                    "required": False,
                    "description": "",
                    "canEdit": False,
                    "value": "",
                    "editField": {"key": True},
                    "dynamicParamDefaultValue": {"inputType": "reference", "valueType": "string", "required": True},
                },
                {
                    "key": "文本",
                    "valueType": "string",
                    "label": "文本",
                    "renderTypeList": ["textarea"],
                    "required": True,
                    "description": "",
                    "canEdit": False,
                    "value": prompt,
                    "editField": {"key": True},
                    "maxLength": "",
                    "dynamicParamDefaultValue": {"inputType": "reference", "valueType": "string", "required": True},
                },
            ],
            "outputs": [
                {"id": "text", "type": "static", "key": "text", "valueType": "string", "label": "text", "description": ""}
            ],
            "pluginId": tool_name,
            "_raw_prompt": prompt,
        }
        node["nodeId"] = node_id
        node["name"] = name
        node["intro"] = description
        node["flowNodeType"] = flow_node_type
        if flow_node_type in {"pluginModule", "pluginNode", "tool"}:
            node["pluginId"] = tool_name
        if "position" not in node:
            node["position"] = {"x": 0, "y": 0}
        node["_raw_prompt"] = prompt
        return node

    @staticmethod
    def create_text_editor_node(node_id: str, name: str, description: str, template_text: str) -> Dict:
        return {
            "nodeId": node_id,
            "name": name,
            "intro": description,
            "avatar": "/imgs/workflow/textEditor.svg",
            "flowNodeType": _resolve_fastgpt_plugin_flow_node_type(),
            "showStatus": False,
            "position": {"x": 0, "y": 0},
            "inputs": [
                {
                    "key": "system_addInputParam",
                    "valueType": "dynamic",
                    "label": "动态外部数据",
                    "renderTypeList": ["addInputParam"],
                    "required": False,
                    "description": "",
                    "canEdit": False,
                    "value": "",
                    "editField": {"key": True},
                    "dynamicParamDefaultValue": {"inputType": "reference", "valueType": "string", "required": True},
                },
                {
                    "key": "q",
                    "valueType": "string",
                    "label": "q",
                    "renderTypeList": ["reference"],
                    "required": True,
                    "description": "",
                    "canEdit": True,
                    "editField": {"key": True},
                    "value": "",
                },
                {
                    "key": "response",
                    "valueType": "string",
                    "label": "response",
                    "renderTypeList": ["reference"],
                    "required": True,
                    "description": "",
                    "canEdit": True,
                    "editField": {"key": True},
                    "value": "",
                },
                {
                    "key": "文本",
                    "valueType": "string",
                    "label": "文本",
                    "renderTypeList": ["textarea"],
                    "required": True,
                    "description": "",
                    "canEdit": False,
                    "value": template_text,
                    "editField": {"key": True},
                    "maxLength": "",
                    "dynamicParamDefaultValue": {"inputType": "reference", "valueType": "string", "required": True},
                },
            ],
            "outputs": [{"id": "text", "type": "static", "key": "text", "valueType": "string", "label": "text", "description": ""}],
            "pluginId": "community-textEditor",
            "_raw_prompt": template_text,
        }

    @staticmethod
    def create_http_request_node(node_id: str, name: str, description: str, req_url: str) -> Dict:
        flow_node_type = _resolve_fastgpt_http_flow_node_type()
        return {
            "nodeId": node_id,
            "name": name,
            "intro": description,
            "avatar": "/imgs/workflow/http.png",
            "flowNodeType": flow_node_type,
            "showStatus": True,
            "position": {"x": 0, "y": 0},
            "inputs": [
                {
                    "key": "system_addInputParam",
                    "renderTypeList": ["addInputParam"],
                    "valueType": "dynamic",
                    "label": "",
                    "required": False,
                    "description": "core.module.input.description.HTTP Dynamic Input",
                    "editField": {"key": True, "valueType": True},
                },
                {
                    "valueType": "string",
                    "renderTypeList": ["reference"],
                    "key": "alert",
                    "label": "alert",
                    "toolDescription": "Zabbix 告警原文",
                    "required": True,
                    "canEdit": True,
                    "editField": {"key": True, "description": True},
                    "value": "",
                },
                {"key": "system_httpMethod", "renderTypeList": ["custom"], "valueType": "string", "label": "", "value": "POST", "required": True},
                {
                    "key": "system_httpReqUrl",
                    "renderTypeList": ["hidden"],
                    "valueType": "string",
                    "label": "",
                    "description": "core.module.input.description.Http Request Url",
                    "placeholder": "https://api.ai.com/getInventory",
                    "required": False,
                    "value": req_url,
                },
                {"key": "system_httpHeader", "renderTypeList": ["custom"], "valueType": "any", "value": [], "label": "", "description": "core.module.input.description.Http Request Header", "placeholder": "core.module.input.description.Http Request Header", "required": False},
                {"key": "system_httpParams", "renderTypeList": ["hidden"], "valueType": "any", "value": [], "label": "", "required": False},
                {"key": "system_httpJsonBody", "renderTypeList": ["hidden"], "valueType": "any", "value": "{\n  \"alert\": \"{{alert}}\"\n}", "label": "", "required": False},
            ],
            "outputs": [
                {"id": "system_addOutputParam", "key": "system_addOutputParam", "type": "dynamic", "valueType": "dynamic", "label": "", "editField": {"key": True, "valueType": True}},
                {"id": "httpRawResponse", "key": "httpRawResponse", "label": "原始响应", "description": "HTTP请求的原始响应。只能接受字符串或JSON类型响应数据。", "valueType": "any", "type": "static"},
            ],
        }

    @staticmethod
    def create_dataset_search_node(node_id: str, name: str, description: str, prompt: str, dataset_ids: List[str]) -> Dict:
        return {
            "nodeId": node_id,
            "name": name,
            "intro": description,
            "avatar": "/imgs/workflow/db.png",
            "flowNodeType": "datasetSearchNode",
            "showStatus": True,
            "inputs": [
                {
                    "key": "datasets",
                    "renderTypeList": ["selectDataset", "reference"],
                    "label": "core.module.input.label.Select dataset",
                    "value": dataset_ids,
                    "valueType": "selectDataset",
                    "list": [],
                    "required": True,
                },
                {"key": "similarity", "renderTypeList": ["selectDatasetParamsModal"], "label": "", "value": 0.4, "valueType": "number"},
                {"key": "limit", "renderTypeList": ["hidden"], "label": "", "value": 1500, "valueType": "number"},
                {"key": "searchMode", "renderTypeList": ["hidden"], "label": "", "valueType": "string", "value": "embedding"},
                {"key": "usingReRank", "renderTypeList": ["hidden"], "label": "", "valueType": "boolean", "value": False},
                {"key": "datasetSearchUsingExtensionQuery", "renderTypeList": ["hidden"], "label": "", "valueType": "boolean", "value": False},
                {
                    "key": "datasetSearchExtensionModel",
                    "renderTypeList": ["hidden"],
                    "label": "",
                    "valueType": "string",
                    "value": resolve_fastgpt_workflow_model(default="gpt-4o"),
                },
                {"key": "datasetSearchExtensionBg", "renderTypeList": ["hidden"], "label": "", "valueType": "string", "value": ""},
                {
                    "key": "userChatInput",
                    "renderTypeList": ["reference", "textarea"],
                    "valueType": "string",
                    "label": "用户问题",
                    "required": True,
                    "toolDescription": "需要检索的内容",
                    "value": "",
                },
            ],
            "outputs": [
                {
                    "id": "quoteQA",
                    "key": "quoteQA",
                    "label": "core.module.Dataset quote.label",
                    "description": "特殊数组格式，搜索结果为空时，返回空数组。",
                    "type": "static",
                    "valueType": "datasetQuote",
                }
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
        self.default_model = resolve_fastgpt_workflow_model(default="gpt-4o")
        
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
            "avatar": "/imgs/workflow/userChatInput.svg",
            "flowNodeType": "workflowStart",
            "position": {"x": 0, "y": 0}, # Will be updated by layout
            "inputs": [
                {
                    "key": "userChatInput",
                    "renderTypeList": ["reference", "textarea"],
                    "valueType": "string",
                    "label": "问题输入",
                    "required": True,
                    "toolDescription": "用户问题",
                    "type": "systemInput",
                    "showTargetInApp": False,
                    "showTargetInPlugin": False,
                    "connected": False,
                    "selectedTypeIndex": 0,
                    "value": [start_node_id, "userChatInput"],
                }
            ],
            "outputs": [
                {
                    "id": "userChatInput",
                    "type": "static",
                    "key": "userChatInput",
                    "valueType": "string",
                    "label": "core.module.input.label.user question",
                }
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
                tool_name = evo_node.get("tool_name", "custom_plugin")
                if tool_name == "ZabbixGetItemValue":
                    req_url = os.getenv("FASTGPT_ZABBIX_URL") or "https://your-zabbix-proxy.example/api"
                    fastgpt_node = NodeFactory.create_http_request_node(
                        node_id, name, evo_node.get("description", ""), req_url
                    )
                elif tool_name in {"community-textEditor", "textEditor"}:
                    template_text = raw_prompt or ""
                    fastgpt_node = NodeFactory.create_text_editor_node(
                        node_id, name, evo_node.get("description", ""), template_text
                    )
                else:
                    fastgpt_node = NodeFactory.create_plugin_node(
                        node_id, name, evo_node.get("description", ""), raw_prompt, tool_name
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
                self.edges_list.append(
                    {
                        "source": start_id,
                        "target": root_id,
                        "sourceHandle": f"{start_id}-source-right",
                        "targetHandle": f"{root_id}-target-left",
                    }
                )

        # 2. Map Evo Edges
        for edge in self.evo_workflow.get("edges", []):
            u, v = edge["source"], edge["target"]
            u_id = self.node_id_map.get(u)
            v_id = self.node_id_map.get(v)
            
            if u_id and v_id:
                e = {
                    "source": u_id,
                    "target": v_id,
                    "sourceHandle": f"{u_id}-source-right",
                    "targetHandle": f"{v_id}-target-left",
                }
                if "condition" in edge and edge.get("condition") is not None:
                    e["condition"] = edge.get("condition")
                self.edges_list.append(e)

    # --- Strategy 5: Variable Slot Alignment ---
    def _resolve_variable_references(self):
        start_id = self.start_node_id

        for name, node in self.nodes_map.items():
            node.pop("_raw_prompt", None)
            node.pop("_evo_outputs", None)

            if node.get("flowNodeType") == "workflowStart":
                continue

            inputs = node.get("inputs") or []
            for inp in inputs:
                if inp.get("key") == "userChatInput":
                    if not inp.get("value"):
                        inp["value"] = [start_id, "userChatInput"]
                    if isinstance(inp.get("renderTypeList"), list) and "reference" in inp["renderTypeList"]:
                        inp["connected"] = True
                        inp["selectedTypeIndex"] = 0
                    user_inp = inp
                    break
            else:
                user_inp = None

            parents = self.rev_adj_list.get(name, [])
            if not parents:
                continue

            parent_fast: List[Tuple[str, Any, Dict[str, Any]]] = []
            for p in parents:
                pid = self.node_id_map.get(p)
                pobj = self.nodes_map.get(p)
                if pid and pobj:
                    parent_fast.append((pid, pobj.get("flowNodeType"), pobj))

            if user_inp is not None:
                if node.get("flowNodeType") not in {"datasetSearchNode", "workflowStart"}:
                    chosen = next(((pid, ptype, pobj) for pid, ptype, pobj in parent_fast if _is_plugin_node_type(ptype)), None)
                    if chosen is None:
                        chosen = next(((pid, ptype, pobj) for pid, ptype, pobj in parent_fast if _is_http_node_type(ptype)), None)
                    if chosen is None:
                        chosen = next(((pid, ptype, pobj) for pid, ptype, pobj in parent_fast if ptype == "chatNode"), None)
                    if chosen is not None:
                        pid, ptype, pobj = chosen
                        out_key = _preferred_output_key(pobj)
                        if out_key:
                            user_inp["value"] = [pid, out_key]

            if _is_http_node_type(node.get("flowNodeType")):
                for inp in inputs:
                    if inp.get("key") == "alert":
                        if not inp.get("value"):
                            inp["value"] = [start_id, "userChatInput"]
                        break

            if _is_plugin_node_type(node.get("flowNodeType")) and node.get("pluginId") == "community-textEditor":
                q_inp = next((i for i in inputs if isinstance(i, dict) and i.get("key") == "q"), None)
                if q_inp is not None and not q_inp.get("value"):
                    q_inp["value"] = [start_id, "userChatInput"]

                resp_inp = next((i for i in inputs if isinstance(i, dict) and i.get("key") == "response"), None)
                if resp_inp is not None and not resp_inp.get("value"):
                    for pid, ptype, pobj in parent_fast:
                        out_key = _preferred_output_key(pobj)
                        if out_key:
                            resp_inp["value"] = [pid, out_key]
                            break

            if node.get("flowNodeType") == "chatNode":
                has_quote = any(t == "datasetSearchNode" for _, t, _ in parent_fast)
                if has_quote and not any(i.get("key") == "quoteQA" for i in inputs if isinstance(i, dict)):
                    inputs.append(
                        {
                            "key": "quoteQA",
                            "renderTypeList": ["settingDatasetQuotePrompt"],
                            "label": "",
                            "debugLabel": "知识库引用",
                            "description": "core.module.Dataset quote.Input description",
                            "valueType": "datasetQuote",
                            "type": "target",
                            "showTargetInApp": True,
                            "showTargetInPlugin": True,
                            "connected": True,
                            "selectedTypeIndex": 0,
                            "value": [next(pid for pid, t, _ in parent_fast if t == "datasetSearchNode"), "quoteQA"],
                        }
                    )
