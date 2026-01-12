from __future__ import annotations

import copy
from typing import Any, Dict, List, Optional, Tuple


def list_nodes(workflow: Dict[str, Any], flow_node_type: Optional[str] = None) -> List[Dict[str, Any]]:
    nodes = workflow.get("nodes") or []
    if not isinstance(nodes, list):
        return []
    if flow_node_type is None:
        return [n for n in nodes if isinstance(n, dict)]
    return [n for n in nodes if isinstance(n, dict) and n.get("flowNodeType") == flow_node_type]


def find_chat_nodes(workflow: Dict[str, Any]) -> List[Dict[str, Any]]:
    return list_nodes(workflow, "chatNode")


def find_node_by_name(workflow: Dict[str, Any], name: str) -> Optional[Dict[str, Any]]:
    for n in list_nodes(workflow, None):
        if n.get("name") == name:
            return n
    return None


def patch_chat_node_system_prompt(
    workflow: Dict[str, Any],
    *,
    node_name: str,
    new_system_prompt: str,
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    wf = copy.deepcopy(workflow)
    node = find_node_by_name(wf, node_name)
    if not node or node.get("flowNodeType") != "chatNode":
        raise ValueError(f"chatNode not found by name: {node_name}")

    inputs = node.get("inputs")
    if not isinstance(inputs, list):
        raise ValueError("Invalid workflow: chatNode.inputs is not a list")

    old_prompt = None
    updated = False
    for inp in inputs:
        if isinstance(inp, dict) and inp.get("key") == "systemPrompt":
            old_prompt = inp.get("value")
            inp["value"] = new_system_prompt
            updated = True
            break
    if not updated:
        raise ValueError(f"chatNode {node_name} missing systemPrompt input")

    meta = {"node_name": node_name, "old_system_prompt": old_prompt, "new_system_prompt": new_system_prompt}
    return wf, meta

