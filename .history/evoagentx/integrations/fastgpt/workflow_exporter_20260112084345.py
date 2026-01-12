from __future__ import annotations

import hashlib
import json
import re
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple, Union

from .node_catalog import FastGPTNodeCatalog
from .workflow_fixup import fixup_fastgpt_workflow
# Avoid circular import if possible, but we need type checking
from typing import TYPE_CHECKING
if TYPE_CHECKING:
    from ...workflow.workflow_graph import WorkFlowGraph


def export_fastgpt_workflow(
    workflow: Union[WorkFlowGraph, Mapping[str, Any]],
    *,
    default_model: str = "gpt-4o",
    include_user_guide: bool = True,
    deterministic_ids: bool = True,
) -> Dict[str, Any]:
    """
    Export an EvoAgentX WorkFlowGraph to a FastGPT-compatible workflow JSON.
    
    Args:
        workflow: The WorkFlowGraph instance or its dict representation.
        default_model: The LLM model to set for ChatNodes (default: gpt-4o).
        include_user_guide: Whether to include the 'System Config' node (User Guide).
        deterministic_ids: If True, generates stable IDs based on node names.
        
    Returns:
        A dictionary representing the FastGPT workflow JSON.
    """
    # Convert WorkFlowGraph to dict if needed
    evo = workflow.to_dict() if hasattr(workflow, "to_dict") else dict(workflow)
    
    nodes = evo.get("nodes") or []
    edges = evo.get("edges") or []
    goal = str(evo.get("goal") or "").strip()
    
    if not isinstance(nodes, list):
        # Handle case where nodes might be a dict (though unexpected for to_dict)
        nodes = []
    
    exporter = _FastGPTExporter(
        goal=goal,
        nodes=[n for n in nodes if isinstance(n, dict)],
        edges=[e for e in edges if isinstance(e, dict)],
        default_model=default_model,
        include_user_guide=include_user_guide,
        deterministic_ids=deterministic_ids,
    )
    
    # Generate raw nodes/edges
    raw_export = exporter.export()
    
    # Apply fixups (handle matching, etc.)
    return fixup_fastgpt_workflow(raw_export)


class _FastGPTExporter:
    def __init__(
        self,
        *,
        goal: str,
        nodes: List[Dict[str, Any]],
        edges: List[Dict[str, Any]],
        default_model: str,
        include_user_guide: bool,
        deterministic_ids: bool,
    ):
        self.goal = goal
        # Filter valid nodes
        self.evo_nodes = [
            n for n in nodes 
            if isinstance(n.get("name"), str) and n.get("name").strip()
        ]
        self.evo_edges = edges
        self.default_model = default_model
        self.include_user_guide = include_user_guide
        self.deterministic_ids = deterministic_ids
        
        # Load catalog for templates (fallback to defaults if missing)
        self.catalog = FastGPTNodeCatalog().load()

        self.node_id_by_name: Dict[str, str] = {}
        self.nodes: List[Dict[str, Any]] = []
        self.edges: List[Dict[str, Any]] = []

    def export(self) -> Dict[str, Any]:
        # Build adjacency for topology
        incoming: Dict[str, List[str]] = {}
        outgoing: Dict[str, List[str]] = {}
        
        # Map edge definition
        for e in self.evo_edges:
            s = e.get("source")
            t = e.get("target")
            if not isinstance(s, str) or not isinstance(t, str):
                continue
            incoming.setdefault(t, []).append(s)
            outgoing.setdefault(s, []).append(t)

        # 1. Add System Config (User Guide)
        if self.include_user_guide:
            self.nodes.append(self._make_user_guide())

        # 2. Add Workflow Start
        start_id = self._make_id("workflow_start", "workflow_start")
        self.nodes.append(self._make_workflow_start(start_id))

        # 3. Topological Sort for layout and processing
        topo_names = self._topo_sort([n["name"] for n in self.evo_nodes], outgoing, incoming)
        
        # 4. Create Chat Nodes
        for idx, name in enumerate(topo_names):
            evo_node = next((n for n in self.evo_nodes if n.get("name") == name), None)
            if not isinstance(evo_node, dict):
                continue
            
            node_id = self._make_id("node", name)
            self.node_id_by_name[name] = node_id
            
            # Build prompt from description + agents
            prompt = self._build_system_prompt(evo_node)
            
            # Simple horizontal layout
            pos = {"x": 600 + idx * 400, "y": 0}
            
            self.nodes.append(
                self._make_chat_node(
                    node_id=node_id,
                    name=name,
                    description=str(evo_node.get("description") or ""),
                    prompt=prompt,
                    position=pos,
                )
            )

        # 5. Connect Nodes
        for name in topo_names:
            nid = self.node_id_by_name.get(name)
            if not isinstance(nid, str):
                continue
                
            parents = [p for p in incoming.get(name, []) if p in self.node_id_by_name]
            node = self._get_node(nid)
            
            # Case A: No parents -> Connect to Start
            if not parents:
                self._set_ref_input(node, "userChatInput", [start_id, "userChatInput"])
                self.edges.append(self._edge(start_id, nid))
                continue
                
            # Case B: One parent -> Connect directly
            if len(parents) == 1:
                pid = self.node_id_by_name[parents[0]]
                # In FastGPT, usually previous node's 'answerText' flows into next node's input
                # But typically we want to concatenate context. 
                # For simplicity, we just link them. FastGPT executes sequentially.
                # To pass data, we map 'answerText' to 'userChatInput' (or context)
                self._set_ref_input(node, "userChatInput", [pid, "answerText"])
                self.edges.append(self._edge(pid, nid))
                continue

            # Case C: Multiple parents -> Need a text concat node to merge inputs?
            # Or just pick the last one? FastGPT edges represent flow control.
            # To merge data, we'd need a textEditor node.
            concat_id = self._make_id("concat", name)
            
            # Create a concatenation text
            concat_text = self._concat_text([(self.node_id_by_name[p], p) for p in parents])
            
            concat_node = self._make_text_concat_node(
                node_id=concat_id,
                name=f"Merge inputs for {name}",
                text=concat_text,
                position={"x": node.get("position", {}).get("x", 0) - 200, "y": -200},
            )
            self.nodes.append(concat_node)
            
            # Connect all parents to concat node
            for p in parents:
                pid = self.node_id_by_name[p]
                self.edges.append(self._edge(pid, concat_id))
            
            # Connect concat to current node
            self._set_ref_input(node, "userChatInput", [concat_id, "system_text"])
            self.edges.append(self._edge(concat_id, nid))

        return {"nodes": self.nodes, "edges": self.edges}

    def _topo_sort(
        self,
        names: List[str],
        outgoing: Mapping[str, Sequence[str]],
        incoming: Mapping[str, Sequence[str]],
    ) -> List[str]:
        # Basic Kahn's algorithm
        indeg = {n: len([p for p in incoming.get(n, []) if p in names]) for n in names}
        q = [n for n in names if indeg.get(n, 0) == 0]
        out: List[str] = []
        
        while q:
            cur = q.pop(0)
            out.append(cur)
            for nxt in outgoing.get(cur, []) or []:
                if nxt not in indeg: # Target might not be in our filtered list
                    continue
                indeg[nxt] -= 1
                if indeg[nxt] == 0:
                    q.append(nxt)
        
        # Handle cycles or disconnected components (append rest)
        for n in names:
            if n not in out:
                out.append(n)
        return out

    def _make_id(self, prefix: str, name: str) -> str:
        if self.deterministic_ids:
            base = f"{prefix}:{name}"
            # Use sha1 for deterministic short ID
            digest = hashlib.sha1(base.encode("utf-8")).hexdigest()[:8]
            slug = _slugify(name)[:24] or "node"
            return f"{slug}-{digest}"
        else:
            # Fallback or random
            import uuid
            return f"{prefix}-{str(uuid.uuid4())[:8]}"

    def _make_user_guide(self) -> Dict[str, Any]:
        # Try to get from catalog, else fallback
        base = self.catalog.get_template("userGuide")
        if not base:
             base = {
                "nodeId": "userGuide",
                "name": "系统配置",
                "intro": "系统配置",
                "avatar": "core/workflow/template/systemConfig",
                "flowNodeType": "userGuide",
                "position": {"x": -600, "y": -200},
                "inputs": [],
                "outputs": [],
            }
        
        # Enforce ID and position
        node = base.copy()
        node["nodeId"] = "userGuide"
        node["position"] = {"x": -600, "y": -200}
        return node

    def _make_workflow_start(self, node_id: str) -> Dict[str, Any]:
        base = self.catalog.get_template("workflowStart")
        if not base:
            base = {
                "nodeId": node_id,
                "name": "流程开始",
                "intro": "",
                "avatar": "core/workflow/template/workflowStart",
                "flowNodeType": "workflowStart",
                "position": {"x": 0, "y": 0},
                "inputs": [
                    {
                        "key": "userChatInput",
                        "renderTypeList": ["reference", "textarea"],
                        "valueType": "string",
                        "label": "用户问题",
                        "required": True,
                        "value": "", # Placeholder
                    }
                ],
                "outputs": [
                    {
                        "id": "userChatInput",
                        "key": "userChatInput",
                        "type": "static",
                        "valueType": "string",
                        "label": "用户问题"
                    }
                ],
            }
        
        node = base.copy()
        node["nodeId"] = node_id
        node["position"] = {"x": 0, "y": 0}
        # Self-reference for start node input is common pattern in FastGPT to represent initial input
        self._set_ref_input(node, "userChatInput", [node_id, "userChatInput"])
        return node

    def _make_chat_node(
        self,
        *,
        node_id: str,
        name: str,
        description: str,
        prompt: str,
        position: Dict[str, Any],
    ) -> Dict[str, Any]:
        base = self.catalog.get_template("chatNode")
        if not base:
            base = {
                "nodeId": node_id,
                "name": name,
                "intro": description,
                "avatar": "core/workflow/template/chat",
                "flowNodeType": "chatNode",
                "showStatus": True,
                "inputs": [
                    {"key": "model", "value": self.default_model, "valueType": "string", "renderTypeList": ["selectLLMModel"]},
                    {"key": "systemPrompt", "value": prompt, "valueType": "string", "renderTypeList": ["textarea"]},
                    {"key": "history", "value": 6, "valueType": "chatHistory", "renderTypeList": ["numberInput"]},
                    {"key": "userChatInput", "value": "", "valueType": "string", "renderTypeList": ["textarea"]},
                ],
                "outputs": [
                    {"id": "answerText", "key": "answerText", "type": "static", "valueType": "string"},
                    {"id": "history", "key": "history", "type": "static", "valueType": "chatHistory"}
                ],
            }
            
        node = base.copy()
        node["nodeId"] = node_id
        node["name"] = name
        node["intro"] = description
        node["position"] = position
        
        # Set inputs
        self._set_input_value(node, "model", self.default_model)
        self._set_input_value(node, "systemPrompt", prompt)
        
        return node

    def _make_text_concat_node(
        self, *, node_id: str, name: str, text: str, position: Dict[str, Any]
    ) -> Dict[str, Any]:
        base = self.catalog.get_template("textEditor")
        if not base:
             base = {
                "nodeId": node_id,
                "name": name,
                "intro": "",
                "avatar": "core/workflow/template/textConcat",
                "flowNodeType": "textEditor",
                "position": position,
                "inputs": [
                     {"key": "system_textareaInput", "value": text, "valueType": "string", "renderTypeList": ["textarea"]}
                ],
                "outputs": [
                    {"id": "system_text", "key": "system_text", "type": "static", "valueType": "string"}
                ],
            }
            
        node = base.copy()
        node["nodeId"] = node_id
        node["name"] = name
        node["position"] = position
        self._set_input_value(node, "system_textareaInput", text)
        return node

    def _concat_text(self, parts: Iterable[Tuple[str, str]]) -> str:
        blocks: List[str] = []
        for node_id, display_name in parts:
            blocks.append(f"### {display_name} Output:\n{{{{{node_id}.answerText}}}}")
        return "\n\n".join(blocks).strip()

    def _build_system_prompt(self, evo_node: Dict[str, Any]) -> str:
        """Construct a system prompt from node metadata and agents."""
        name = str(evo_node.get("name") or "").strip()
        desc = str(evo_node.get("description") or "").strip()
        reason = str(evo_node.get("reason") or "").strip()
        
        agents = evo_node.get("agents") or []
        raw_prompt = ""
        
        # Try to find a prompt in agents
        if isinstance(agents, list) and agents:
            for a in agents:
                if isinstance(a, dict):
                    # Check common prompt keys
                    p = a.get("prompt") or a.get("system_prompt") or a.get("description")
                    if p:
                        raw_prompt = str(p).strip()
                        break
        
        # Compose final prompt
        parts = []
        parts.append(f"# Role: {name}")
        if desc:
            parts.append(f"## Task Description\n{desc}")
        if self.goal:
            parts.append(f"## Overall Goal\n{self.goal}")
        if reason:
            parts.append(f"## Context/Reasoning\n{reason}")
            
        if raw_prompt:
            parts.append(f"## Specific Instructions\n{raw_prompt}")
        else:
            parts.append("## Instructions\nPlease perform the task described above based on the input provided.")
            
        return "\n\n".join(parts).strip()

    def _edge(self, source: str, target: str) -> Dict[str, Any]:
        return {
            "source": source,
            "target": target,
            "sourceHandle": f"{source}-source-right",
            "targetHandle": f"{target}-target-left",
        }

    def _set_input_value(self, node: Dict[str, Any], key: str, value: Any) -> None:
        inputs = node.setdefault("inputs", [])
        for inp in inputs:
            if inp.get("key") == key:
                inp["value"] = value
                return
        # If not found, add it (simple fallback)
        inputs.append({"key": key, "value": value, "valueType": "string", "renderTypeList": ["hidden"]})

    def _set_ref_input(self, node: Dict[str, Any], key: str, ref: List[str]) -> None:
        inputs = node.setdefault("inputs", [])
        found = False
        for inp in inputs:
            if inp.get("key") == key:
                inp["value"] = ref
                found = True
                break
        
        if not found:
             inputs.append({
                "key": key, 
                "value": ref, 
                "valueType": "string", 
                "renderTypeList": ["reference", "textarea"]
            })

    def _get_node(self, node_id: str) -> Dict[str, Any]:
        for n in self.nodes:
            if n.get("nodeId") == node_id:
                return n
        raise KeyError(f"Node not found: {node_id}")


_slug_re = re.compile(r"[^a-zA-Z0-9_]+")

def _slugify(text: str) -> str:
    t = (text or "").strip().replace("-", "_")
    t = _slug_re.sub("_", t)
    return t.strip("_").lower()
