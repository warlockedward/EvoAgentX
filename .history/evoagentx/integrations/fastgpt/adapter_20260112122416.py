
import hashlib
import json
import os
import re
import uuid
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
    return "tool"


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


def _normalize_branch_for_handle(cond: Any) -> Optional[str]:
    if cond is None:
        return None
    if isinstance(cond, bool):
        return "IF" if cond else "ELSE"
    if isinstance(cond, int):
        return f"option{cond}"
    if not isinstance(cond, str):
        return None
    s = cond.strip()
    if not s:
        return None
    low = s.lower()
    if low in {"if", "true", "yes"}:
        return "IF"
    if low in {"else", "false", "no"}:
        return "ELSE"
    m = re.match(r"else\s*if\s*(\d+)", low)
    if m:
        return f"ELSE IF {int(m.group(1))}"
    m = re.match(r"option\s*(\d+)", low)
    if m:
        return f"option{int(m.group(1))}"
    return s


def _first_user_select_option_key(node: Dict[str, Any]) -> Optional[str]:
    for inp in node.get("inputs") or []:
        if not isinstance(inp, dict) or inp.get("key") != "userSelectOptions":
            continue
        vals = inp.get("value") or []
        if not isinstance(vals, list) or not vals:
            return None
        first = vals[0]
        if isinstance(first, dict) and isinstance(first.get("key"), str) and first["key"].strip():
            return first["key"].strip()
        return None
    return None


def _ifelse_rule_count(node: Dict[str, Any]) -> int:
    for inp in node.get("inputs") or []:
        if isinstance(inp, dict) and inp.get("key") == "ifElseList":
            v = inp.get("value")
            return len(v) if isinstance(v, list) else 0
    return 0


_slug_re = re.compile(r"[^a-zA-Z0-9_]+")


def _slugify(text: str) -> str:
    t = (text or "").strip().replace("-", "_")
    t = _slug_re.sub("_", t)
    return t.strip("_").lower()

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
        plugin_id: Optional[str] = None,
        dataset_ids: Optional[List[str]] = None,
        input_overrides: Optional[Dict[str, Any]] = None,
    ) -> Dict:
        catalog = FastGPTNodeCatalog().load()
        templ = catalog.get_template(flow_node_type, plugin_id=tool_name if flow_node_type == "tool" else None)
        if not isinstance(templ, dict) or not templ:
            raise ValueError(f"Missing node template for flowNodeType={flow_node_type}. Build node_catalog.json first.")
        node = templ

        node["nodeId"] = node_id
        node["name"] = name
        node["intro"] = description
        node["flowNodeType"] = flow_node_type
        if "position" not in node:
            node["position"] = {"x": 0, "y": 0}

        if plugin_id and isinstance(plugin_id, str) and plugin_id.strip():
            node["pluginId"] = plugin_id.strip()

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

        if isinstance(input_overrides, dict) and input_overrides:
            for inp in inputs:
                if not isinstance(inp, dict):
                    continue
                k = inp.get("key")
                if not isinstance(k, str) or k not in input_overrides:
                    continue
                v = input_overrides[k]
                if isinstance(v, dict):
                    inp.update(v)
                else:
                    inp["value"] = v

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
        flow_node_type = "tool"
        base = (
            catalog.get_template(flow_node_type, plugin_id=tool_name)
            or catalog.get_template(flow_node_type)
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
        node["pluginId"] = tool_name
        tc = node.get("toolConfig")
        if isinstance(tc, dict):
            st = tc.get("systemTool")
            if isinstance(st, dict) and isinstance(st.get("toolId"), str):
                st["toolId"] = tool_name
        if "position" not in node:
            node["position"] = {"x": 0, "y": 0}
        node["_raw_prompt"] = prompt
        return node

    @staticmethod
    def create_text_editor_node(
        node_id: str, name: str, description: str, template_text: str, model: Optional[str] = None
    ) -> Dict:
        catalog = FastGPTNodeCatalog().load()
        if catalog.get_template("textEditor") is not None:
            return NodeFactory.create_from_catalog(
                node_id=node_id,
                name=name,
                description=description,
                flow_node_type="textEditor",
                prompt=template_text,
            )

        return NodeFactory.create_chat_node(
            node_id,
            name,
            description,
            template_text,
            model or resolve_fastgpt_workflow_model(default="gpt-4o"),
        )

    @staticmethod
    def create_http_request_node(node_id: str, name: str, description: str, req_url: str) -> Dict:
        flow_node_type = _resolve_fastgpt_http_flow_node_type()
        node = NodeFactory.create_from_catalog(
            node_id=node_id,
            name=name,
            description=description,
            flow_node_type=flow_node_type,
        )
        for inp in node.get("inputs") or []:
            if isinstance(inp, dict) and inp.get("key") == "system_httpReqUrl":
                inp["value"] = req_url
        return node

    @staticmethod
    def create_dataset_search_node(
        node_id: str,
        name: str,
        description: str,
        prompt: str,
        dataset_ids: List[str],
        model: Optional[str] = None,
    ) -> Dict:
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
                    "value": model or resolve_fastgpt_workflow_model(default="gpt-4o"),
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

    def __init__(
        self,
        evo_workflow: Dict[str, Any],
        available_tools: List[Dict] = None,
        *,
        default_model: Optional[str] = None,
        include_user_guide: bool = True,
        deterministic_ids: bool = False,
    ):
        self.evo_workflow = evo_workflow
        self.available_tools = available_tools or []
        self.default_model = (default_model or "").strip() or resolve_fastgpt_workflow_model(default="gpt-4o")
        self.include_user_guide = bool(include_user_guide)
        self.deterministic_ids = bool(deterministic_ids)
        
        # Internal state
        self.nodes_map: Dict[str, Dict] = {} # Map Evo Name -> FastGPT Node Object
        self.node_id_map: Dict[str, str] = {} # Map Evo Name -> FastGPT Node ID
        self.edges_list: List[Dict] = []
        self.output_producer: Dict[str, str] = {}
        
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

    def _generate_id(self, prefix: str, name: Optional[str] = None) -> str:
        if self.deterministic_ids:
            n = (name or prefix or "").strip()
            base = f"{prefix}:{n}"
            digest = hashlib.sha1(base.encode("utf-8")).hexdigest()[:10]
            slug = _slugify(n)[:24] or _slugify(prefix)[:24] or "node"
            return f"{slug}-{digest}"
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
        if self.include_user_guide:
            try:
                user_guide = NodeFactory.create_from_catalog(
                    node_id="userGuide",
                    name="系统配置",
                    description="",
                    flow_node_type="userGuide",
                )
            except Exception:
                user_guide = {
                    "nodeId": "userGuide",
                    "name": "系统配置",
                    "intro": "系统配置",
                    "avatar": "core/workflow/template/systemConfig",
                    "flowNodeType": "userGuide",
                    "position": {"x": -600, "y": -200},
                    "inputs": [],
                    "outputs": [],
                }
            self.nodes_map["userGuide"] = user_guide
            self.node_id_map["userGuide"] = "userGuide"

        # 1. Create Workflow Start Node
        start_node_id = self._generate_id("node", "workflow_start")
        self.start_node_id = start_node_id # Store for later use
        
        try:
            start_node = NodeFactory.create_from_catalog(
                node_id=start_node_id,
                name="流程开始",
                description="",
                flow_node_type="workflowStart",
                input_overrides={"userChatInput": {"value": [start_node_id, "userChatInput"], "connected": False, "selectedTypeIndex": 0}},
            )
        except Exception:
            start_node = {
                "nodeId": start_node_id,
                "name": "流程开始",
                "intro": "",
                "avatar": "/imgs/workflow/userChatInput.svg",
                "flowNodeType": "workflowStart",
                "position": {"x": 0, "y": 0},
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
                ],
            }
        self.nodes_map["workflow_start"] = start_node
        self.node_id_map["workflow_start"] = start_node_id

        # 2. Create Task Nodes
        for evo_node in self.evo_workflow.get("nodes", []):
            name = evo_node["name"]
            node_id = self._generate_id("node", name)
            self.node_id_map[name] = node_id
            
            # Extract prompt info (to be processed later)
            agents = evo_node.get("agents", [])
            raw_prompt = ""
            if agents:
                raw_prompt = agents[0].get("prompt", "") or agents[0].get("system_prompt", "")

            explicit_flow_node_type = evo_node.get("fastgpt_flow_node_type") or evo_node.get("flowNodeType")
            input_overrides = evo_node.get("fastgpt_inputs") if isinstance(evo_node.get("fastgpt_inputs"), dict) else None
            node_patch = evo_node.get("fastgpt_node_patch") if isinstance(evo_node.get("fastgpt_node_patch"), dict) else None

            # Determine Node Type
            # Case 1: Knowledge Base Search
            if explicit_flow_node_type:
                if str(explicit_flow_node_type) == "tool" and not evo_node.get("tool_name"):
                    raise ValueError(f"flowNodeType=tool requires tool_name, node={name}")
                plugin_id = evo_node.get("plugin_id") or evo_node.get("pluginId")
                if not plugin_id and str(explicit_flow_node_type) == "appModule":
                    plugin_id = evo_node.get("tool_name")
                fastgpt_node = NodeFactory.create_from_catalog(
                    node_id=node_id,
                    name=name,
                    description=evo_node.get("description", ""),
                    flow_node_type=str(explicit_flow_node_type),
                    prompt=raw_prompt,
                    model=self.default_model,
                    tool_name=evo_node.get("tool_name"),
                    plugin_id=plugin_id,
                    dataset_ids=evo_node.get("dataset_ids"),
                    input_overrides=input_overrides,
                )

            elif evo_node.get("type") == "rag" or evo_node.get("tool_name") == "knowledge_base":
                 dataset_ids = evo_node.get("dataset_ids", [])
                 fastgpt_node = NodeFactory.create_dataset_search_node(
                     node_id, name, evo_node.get("description", ""), raw_prompt, dataset_ids, self.default_model
                 )
            
            # Case 2: Explicit Tool/Plugin
            elif evo_node.get("type") == "tool":
                tool_name = evo_node.get("tool_name", "custom_plugin")
                fastgpt_node = NodeFactory.create_plugin_node(
                    node_id, name, evo_node.get("description", ""), raw_prompt, tool_name
                )
            
            # Case 3: Classify Node
            elif evo_node.get("type") == "classify":
                try:
                    fastgpt_node = NodeFactory.create_from_catalog(
                        node_id=node_id,
                        name=name,
                        description=evo_node.get("description", ""),
                        flow_node_type="classifyQuestion",
                        prompt=raw_prompt,
                        model=self.default_model,
                        input_overrides=input_overrides,
                    )
                    for inp in fastgpt_node.get("inputs") or []:
                        if isinstance(inp, dict) and inp.get("key") == "agents":
                            branches = [a for a in (evo_node.get("agents", []) or []) if isinstance(a, dict) and "key" in a]
                            inp["value"] = branches
                except Exception:
                    fastgpt_node = NodeFactory.create_classify_node(
                        node_id, name, evo_node.get("description", ""), raw_prompt,
                        evo_node.get("agents", []),
                        self.default_model
                    )

            # Case 4: Loop Node
            elif evo_node.get("type") == "loop":
                try:
                    fastgpt_node = NodeFactory.create_from_catalog(
                        node_id=node_id,
                        name=name,
                        description=evo_node.get("description", ""),
                        flow_node_type="loop",
                        prompt=raw_prompt,
                        model=self.default_model,
                        input_overrides=input_overrides,
                    )
                except Exception:
                    fastgpt_node = NodeFactory.create_chat_node(
                        node_id,
                        name,
                        evo_node.get("description", ""),
                        raw_prompt,
                        self.default_model,
                    )
                    fastgpt_node["flowNodeType"] = "loop"
                    ins = fastgpt_node.get("inputs") or []
                    if not any(isinstance(i, dict) and i.get("key") == "childrenNodeIdList" for i in ins):
                        ins.append(
                            {
                                "key": "childrenNodeIdList",
                                "renderTypeList": ["hidden"],
                                "valueType": "arrayString",
                                "label": "",
                                "value": [],
                            }
                        )
                        fastgpt_node["inputs"] = ins

            # Case 5: Default Chat Node
            else:
                fastgpt_node = NodeFactory.create_chat_node(
                    node_id, name, evo_node.get("description", ""), raw_prompt, self.default_model
                )

            if node_patch:
                for k, v in node_patch.items():
                    if k in {"nodeId", "name", "intro", "flowNodeType", "position"}:
                        continue
                    fastgpt_node[k] = v

            fastgpt_node["_evo_outputs"] = evo_node.get("outputs", [])
            for o in evo_node.get("outputs", []) or []:
                if isinstance(o, dict):
                    on = o.get("name")
                    if isinstance(on, str) and on.strip() and on.strip() not in self.output_producer:
                        self.output_producer[on.strip()] = name
            self.nodes_map[name] = fastgpt_node

        loop_children: Dict[str, List[str]] = defaultdict(list)

        loop_children_by_decl: Dict[str, List[str]] = defaultdict(list)
        for evo_node in self.evo_workflow.get("nodes", []):
            parent_name = evo_node.get("name")
            if not isinstance(parent_name, str) or parent_name not in self.nodes_map:
                continue
            parent_obj = self.nodes_map.get(parent_name) or {}
            if parent_obj.get("flowNodeType") != "loop":
                continue
            children = evo_node.get("children")
            if isinstance(children, list):
                for c in children:
                    if isinstance(c, str) and c in self.nodes_map:
                        loop_children_by_decl[parent_name].append(c)

        for parent_name, child_names in loop_children_by_decl.items():
            parent_id = self.node_id_map.get(parent_name)
            if not isinstance(parent_id, str):
                continue
            for child_name in child_names:
                child_id = self.node_id_map.get(child_name)
                child_node = self.nodes_map.get(child_name) or {}
                if isinstance(child_id, str) and child_id:
                    if "parentNodeId" not in child_node:
                        child_node["parentNodeId"] = parent_id
                    loop_children[parent_name].append(child_id)

        for evo_node in self.evo_workflow.get("nodes", []):
            name = evo_node.get("name")
            if not isinstance(name, str) or name not in self.nodes_map:
                continue
            parent_name = evo_node.get("fastgpt_parent") or evo_node.get("fastgpt_parent_name") or evo_node.get("parent")
            if not isinstance(parent_name, str) or parent_name not in self.nodes_map:
                continue
            parent_node = self.nodes_map.get(parent_name) or {}
            parent_id = self.node_id_map.get(parent_name)
            child_id = self.node_id_map.get(name)
            if not isinstance(parent_id, str) or not isinstance(child_id, str):
                continue
            child_node = self.nodes_map.get(name) or {}
            if "parentNodeId" not in child_node:
                child_node["parentNodeId"] = parent_id
            if parent_node.get("flowNodeType") == "loop":
                loop_children[parent_name].append(child_id)

        for parent_name, child_ids in loop_children.items():
            parent_node = self.nodes_map.get(parent_name)
            if not isinstance(parent_node, dict):
                continue
            inputs = parent_node.get("inputs") or []
            found = False
            for inp in inputs:
                if isinstance(inp, dict) and inp.get("key") == "childrenNodeIdList":
                    v = inp.get("value")
                    cur = [x for x in v if isinstance(x, str)] if isinstance(v, list) else []
                    for cid in child_ids:
                        if cid not in cur:
                            cur.append(cid)
                    inp["value"] = cur
                    found = True
                    break
            if not found:
                inputs.append({"key": "childrenNodeIdList", "renderTypeList": ["hidden"], "valueType": "arrayString", "label": "", "value": child_ids})
                parent_node["inputs"] = inputs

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
                source_handle = None
                target_handle = None
                if isinstance(edge, dict):
                    sh = edge.get("fastgpt_source_handle") or edge.get("sourceHandle")
                    th = edge.get("fastgpt_target_handle") or edge.get("targetHandle")
                    source_handle = sh.strip() if isinstance(sh, str) and sh.strip() else None
                    target_handle = th.strip() if isinstance(th, str) and th.strip() else None

                if source_handle is None:
                    source_node = self.nodes_map.get(u) or {}
                    source_type = source_node.get("flowNodeType")
                    cond = edge.get("condition") if isinstance(edge, dict) else None
                    branch = _normalize_branch_for_handle(cond)

                    if source_type == "ifElseNode":
                        n = _ifelse_rule_count(source_node)
                        allowed: Set[str] = {"IF", "ELSE"}
                        for i in range(1, n):
                            allowed.add(f"ELSE IF {i}")
                        b = branch or "IF"
                        if b not in allowed:
                            b = "IF"
                        source_handle = f"{u_id}-source-{b}"
                    elif source_type == "userSelect":
                        b = cond.strip() if isinstance(cond, str) and cond.strip() else None
                        opt = b or _first_user_select_option_key(source_node) or "option1"
                        source_handle = f"{u_id}-source-{opt}"
                    elif source_type == "classifyQuestion":
                        source_handle = f"{u_id}-source-{branch or 'option1'}"
                    elif isinstance(branch, str) and branch.lower() in {"catch", "error"}:
                        source_handle = f"{u_id}-source_catch-right"
                    else:
                        source_handle = f"{u_id}-source-right"

                if target_handle is None:
                    target_handle = f"{v_id}-target-left"

                e = {
                    "source": u_id,
                    "target": v_id,
                    "sourceHandle": source_handle,
                    "targetHandle": target_handle,
                }
                if "condition" in edge and edge.get("condition") is not None:
                    e["condition"] = edge.get("condition")
                self.edges_list.append(e)

    # --- Strategy 5: Variable Slot Alignment ---
    def _resolve_variable_references(self):
        start_id = self.start_node_id

        output_ref: Dict[str, Tuple[str, str]] = {}
        for out_name, producer in self.output_producer.items():
            node = self.nodes_map.get(producer)
            nid = self.node_id_map.get(producer)
            if not node or not nid:
                continue
            out_key = _preferred_output_key(node)
            if out_key:
                output_ref[out_name] = (nid, out_key)

        for name, node in self.nodes_map.items():
            outputs = node.get("_evo_outputs") or []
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
                    if not isinstance(inp, dict):
                        continue
                    rt = inp.get("renderTypeList") or []
                    if inp.get("required") and isinstance(rt, list) and "reference" in rt and not inp.get("value"):
                        inp["value"] = [start_id, "userChatInput"]
                        inp["connected"] = True
                        inp["selectedTypeIndex"] = 0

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

            for inp in inputs:
                if not isinstance(inp, dict):
                    continue
                if inp.get("key") not in {"systemPrompt", "system_textareaInput", "system_textarea", "code", "content", "text"}:
                    continue
                v = inp.get("value")
                if not isinstance(v, str) or "{{" not in v:
                    continue

                def _repl(m):
                    expr = (m.group(1) or "").strip()
                    if not expr:
                        return m.group(0)
                    parts = [p.strip() for p in expr.split(".") if p.strip()]
                    if not parts:
                        return m.group(0)
                    var = parts[0]
                    rest = "." + ".".join(parts[1:]) if len(parts) > 1 else ""
                    ref = output_ref.get(var)
                    if not ref:
                        return m.group(0)
                    nid, ok = ref
                    return f"{{{{{nid}.{ok}{rest}}}}}"

                inp["value"] = re.sub(r"\{\{\s*([^}]+?)\s*\}\}", _repl, v)
