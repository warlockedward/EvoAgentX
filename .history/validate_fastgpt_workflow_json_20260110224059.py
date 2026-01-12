import json
import os
import sys
from typing import Any, Dict, List, Set


def _node_types(nodes: List[Dict[str, Any]]) -> Set[str]:
    return {str(n.get("flowNodeType")) for n in nodes if n.get("flowNodeType") is not None}


def _find_single(nodes: List[Dict[str, Any]], flow_type: str) -> Dict[str, Any]:
    matches = [n for n in nodes if n.get("flowNodeType") == flow_type]
    if len(matches) != 1:
        raise ValueError(f"Expected exactly 1 node of type {flow_type}, got {len(matches)}")
    return matches[0]


def validate(path: str) -> None:
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)

    nodes = data.get("nodes")
    edges = data.get("edges")
    if not isinstance(nodes, list) or not isinstance(edges, list):
        raise ValueError("Invalid FastGPT workflow JSON: missing nodes/edges list")

    required_types = {"workflowStart", "datasetSearchNode", "chatNode", "classifyNode", "pluginNode"}
    present = _node_types(nodes)
    missing = sorted(required_types - present)
    if missing:
        raise ValueError(f"Missing required node types: {missing}; present={sorted(present)}")

    start = _find_single(nodes, "workflowStart")
    start_id = start["nodeId"]

    start_edges = [e for e in edges if e.get("source") == start_id]
    if not start_edges:
        raise ValueError("No outgoing edge from workflowStart")
    bad_start_edges = [e for e in start_edges if not str(e.get("targetHandle", "")).endswith("-target-userChatInput")]
    if bad_start_edges:
        raise ValueError(f"workflowStart edges must connect to userChatInput; bad={bad_start_edges[:2]}")

    classify = _find_single(nodes, "classifyNode")
    classify_id = classify["nodeId"]
    classify_outputs = [o.get("key") for o in classify.get("outputs", []) if isinstance(o, dict)]
    if set(classify_outputs) != {"sufficient", "insufficient"}:
        raise ValueError(f"classifyNode outputs must be sufficient/insufficient, got {classify_outputs}")

    classify_edges = [e for e in edges if e.get("source") == classify_id]
    handles = {e.get("sourceHandle") for e in classify_edges}
    if not any(str(h).endswith("-source-sufficient") for h in handles) or not any(
        str(h).endswith("-source-insufficient") for h in handles
    ):
        raise ValueError("classifyNode must have outgoing edges for both sufficient and insufficient branches")

    by_name = {n.get("name"): n for n in nodes if isinstance(n, dict) and n.get("name")}
    rag = by_name.get("rag_search")
    analysis = by_name.get("alert_analysis")
    if rag and analysis:
        rag_id = rag["nodeId"]
        analysis_id = analysis["nodeId"]
        e = [e for e in edges if e.get("source") == rag_id and e.get("target") == analysis_id]
        if not e:
            raise ValueError("Missing edge rag_search -> alert_analysis")
        if not str(e[0].get("sourceHandle", "")).endswith("-source-quote"):
            raise ValueError("rag_search -> alert_analysis must use sourceHandle quote")
        if not str(e[0].get("targetHandle", "")).endswith("-target-systemPrompt"):
            raise ValueError("rag_search -> alert_analysis must target systemPrompt")


def main() -> None:
    path = sys.argv[1] if len(sys.argv) > 1 else os.path.abspath("zabbix_rag_workflow_quickstart.json")
    validate(path)
    os.write(1, f"OK {path}\n".encode("utf-8"))


if __name__ == "__main__":
    main()
