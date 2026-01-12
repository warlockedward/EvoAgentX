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
    start_id = start["nodeId"]
    rag = by_name.get("rag_search")
    zabbix = by_name.get("zabbix_get_item_value")
    compose = by_name.get("compose_input")
    final = by_name.get("final_solution")

    if not (rag and zabbix and compose and final):
        raise ValueError("Missing expected nodes: rag_search, zabbix_get_item_value, compose_input, final_solution")

    rag_id = rag["nodeId"]
    zabbix_id = zabbix["nodeId"]
    compose_id = compose["nodeId"]
    final_id = final["nodeId"]

    e1 = [e for e in edges if e.get("source") == rag_id and e.get("target") == final_id]
    if not e1:
        raise ValueError("Missing edge rag_search -> final_solution")

    compose_q = next((i for i in compose.get("inputs", []) if isinstance(i, dict) and i.get("key") == "q"), None)
    if not compose_q or compose_q.get("value") != [start_id, "userChatInput"]:
        raise ValueError("compose_input.q must reference workflowStart userChatInput")

    compose_resp = next((i for i in compose.get("inputs", []) if isinstance(i, dict) and i.get("key") == "response"), None)
    if not compose_resp or compose_resp.get("value") != [zabbix_id, "httpRawResponse"]:
        raise ValueError("compose_input.response must reference zabbix_get_item_value.httpRawResponse")

    final_user = next((i for i in final.get("inputs", []) if isinstance(i, dict) and i.get("key") == "userChatInput"), None)
    if not final_user or final_user.get("value") != [compose_id, "text"]:
        raise ValueError("final_solution.userChatInput must reference compose_input.text")

    final_quote = next((i for i in final.get("inputs", []) if isinstance(i, dict) and i.get("key") == "quoteQA"), None)
    if not final_quote or final_quote.get("value") != [rag_id, "quoteQA"]:
        raise ValueError("final_solution.quoteQA must reference rag_search.quoteQA")


def main() -> None:
    path = sys.argv[1] if len(sys.argv) > 1 else os.path.abspath("zabbix_rag_workflow_quickstart.json")
    validate(path)
    os.write(1, f"OK {path}\n".encode("utf-8"))


if __name__ == "__main__":
    main()
