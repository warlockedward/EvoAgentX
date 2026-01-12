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

    required_types = {"workflowStart", "datasetSearchNode", "chatNode"}
    present = _node_types(nodes)
    missing = sorted(required_types - present)
    if missing:
        raise ValueError(f"Missing required node types: {missing}; present={sorted(present)}")

    start = _find_single(nodes, "workflowStart")
    start_id = start["nodeId"]

    start_edges = [e for e in edges if e.get("source") == start_id]
    if not start_edges:
        raise ValueError("No outgoing edge from workflowStart")
    bad_start_edges = [
        e
        for e in start_edges
        if str(e.get("sourceHandle", "")) != f"{start_id}-source-right" or not str(e.get("targetHandle", "")).endswith("-target-left")
    ]
    if bad_start_edges:
        raise ValueError(f"workflowStart edges must use source-right and target-left; bad={bad_start_edges[:2]}")

    by_name = {n.get("name"): n for n in nodes if isinstance(n, dict) and n.get("name")}
    rag = by_name.get("rag_search")
    analysis = by_name.get("alert_analysis")
    if rag and analysis:
        rag_id = rag["nodeId"]
        analysis_id = analysis["nodeId"]
        e = [e for e in edges if e.get("source") == rag_id and e.get("target") == analysis_id]
        if not e:
            raise ValueError("Missing edge rag_search -> alert_analysis")
        if str(e[0].get("sourceHandle", "")) != f"{rag_id}-source-right":
            raise ValueError("rag_search -> alert_analysis must use source-right")
        if str(e[0].get("targetHandle", "")) != f"{analysis_id}-target-left":
            raise ValueError("rag_search -> alert_analysis must use target-left")

        analysis_inputs = analysis.get("inputs") or []
        quote_inp = next((i for i in analysis_inputs if isinstance(i, dict) and i.get("key") == "quoteQA"), None)
        if not quote_inp:
            raise ValueError("alert_analysis missing quoteQA input")
        if quote_inp.get("value") != [rag_id, "quoteQA"]:
            raise ValueError(f"alert_analysis quoteQA must reference [{rag_id}, quoteQA], got {quote_inp.get('value')}")


def main() -> None:
    path = sys.argv[1] if len(sys.argv) > 1 else os.path.abspath("zabbix_rag_workflow_quickstart.json")
    validate(path)
    os.write(1, f"OK {path}\n".encode("utf-8"))


if __name__ == "__main__":
    main()
