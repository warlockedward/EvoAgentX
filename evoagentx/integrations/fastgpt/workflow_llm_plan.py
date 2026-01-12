import json
from typing import Any, Dict, List, Optional, Set, Tuple

from ...models.base_model import BaseLLM
from ...core.module_utils import parse_json_from_text
from .workflow_fixup import fixup_fastgpt_workflow
from .workflow_infer import infer_edges_for_workflow


def _node_pos(n: Dict[str, Any]) -> Tuple[float, float]:
    p = n.get("position")
    if isinstance(p, dict):
        x = p.get("x")
        y = p.get("y")
        try:
            return float(x), float(y)
        except Exception:
            return 0.0, 0.0
    return 0.0, 0.0


def _summarize_node(n: Dict[str, Any]) -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    for k in ("nodeId", "name", "flowNodeType", "pluginId", "parentNodeId", "catchError"):
        if k in n:
            out[k] = n.get(k)
    x, y = _node_pos(n)
    out["position"] = {"x": x, "y": y}

    flow = n.get("flowNodeType")
    if flow == "ifElseNode":
        for inp in n.get("inputs") or []:
            if isinstance(inp, dict) and inp.get("key") == "ifElseList":
                out["ifElseList"] = inp.get("value")
                break
    if flow == "classifyQuestion":
        for inp in n.get("inputs") or []:
            if isinstance(inp, dict) and inp.get("key") == "agents":
                out["agents"] = inp.get("value")
                break
    if flow == "userSelect":
        for inp in n.get("inputs") or []:
            if isinstance(inp, dict) and inp.get("key") == "userSelectOptions":
                out["userSelectOptions"] = inp.get("value")
                break
    if flow == "loop":
        for inp in n.get("inputs") or []:
            if isinstance(inp, dict) and inp.get("key") == "childrenNodeIdList":
                out["childrenNodeIdList"] = inp.get("value")
                break
    return out


def _validate_edges(
    *,
    nodes: List[Dict[str, Any]],
    edges: List[Dict[str, Any]],
    ignore_flow_node_types: Optional[Set[str]] = None,
) -> List[Dict[str, Any]]:
    ignore_flow_node_types = ignore_flow_node_types or {"userGuide"}
    node_ids: Set[str] = set()
    flow_by_id: Dict[str, str] = {}
    for n in nodes:
        nid = n.get("nodeId")
        if isinstance(nid, str) and nid.strip():
            node_ids.add(nid.strip())
            ft = n.get("flowNodeType")
            flow_by_id[nid.strip()] = ft if isinstance(ft, str) else ""

    out: List[Dict[str, Any]] = []
    seen: Set[Tuple[str, str, Optional[str]]] = set()

    for e in edges:
        if not isinstance(e, dict):
            continue
        s = e.get("source")
        t = e.get("target")
        if not isinstance(s, str) or not isinstance(t, str):
            continue
        s = s.strip()
        t = t.strip()
        if not s or not t or s == t:
            continue
        if s not in node_ids or t not in node_ids:
            continue
        if flow_by_id.get(t) in ignore_flow_node_types:
            continue
        cond = e.get("condition")
        if isinstance(cond, str):
            cond = cond.strip()
            if not cond:
                cond = None
        else:
            cond = None
        key = (s, t, cond)
        if key in seen:
            continue
        seen.add(key)
        ee: Dict[str, Any] = {"source": s, "target": t}
        if cond is not None:
            ee["condition"] = cond
        out.append(ee)

    start_nodes = [n for n in nodes if n.get("flowNodeType") == "workflowStart" and isinstance(n.get("nodeId"), str)]
    if len(start_nodes) == 1:
        start_id = start_nodes[0]["nodeId"]
        if isinstance(start_id, str) and start_id in node_ids:
            if not any(isinstance(e, dict) and e.get("source") == start_id for e in out):
                inferred = infer_edges_for_workflow(
                    {"nodes": nodes, "edges": []},
                    overwrite=True,
                    connect_orphans_to_start=True,
                    infer_ifelse_branches=False,
                    apply_fixup=False,
                )
                for e in inferred.get("edges") or []:
                    if isinstance(e, dict) and e.get("source") == start_id:
                        out.append({"source": start_id, "target": e.get("target")})
                out = _validate_edges(nodes=nodes, edges=out, ignore_flow_node_types=ignore_flow_node_types)
    return out


def plan_edges_with_llm(
    workflow: Dict[str, Any],
    *,
    llm: BaseLLM,
    max_nodes: int = 120,
    temperature: float = 0.0,
    seed_edges: Optional[List[Dict[str, Any]]] = None,
    reference_edge_patterns: Optional[List[Dict[str, Any]]] = None,
) -> Dict[str, Any]:
    if not isinstance(workflow, dict) or not isinstance(workflow.get("nodes"), list):
        raise ValueError("workflow must be a dict with nodes[]")
    nodes = [n for n in (workflow.get("nodes") or []) if isinstance(n, dict)]
    if not nodes:
        raise ValueError("workflow nodes[] is empty")
    if len(nodes) > max_nodes:
        raise ValueError(f"workflow has too many nodes ({len(nodes)}), max_nodes={max_nodes}")

    node_summaries = [_summarize_node(n) for n in nodes]
    if seed_edges is not None:
        seed = _validate_edges(nodes=nodes, edges=seed_edges)
    else:
        seed = infer_edges_for_workflow(
            {"nodes": nodes, "edges": []},
            overwrite=True,
            connect_orphans_to_start=True,
            infer_ifelse_branches=True,
            apply_fixup=False,
        ).get("edges", [])

    system = (
        "You are a FastGPT workflow edge planner.\n"
        "Given nodes[] for a FastGPT workflow, output edges[] connecting nodes into an executable flow.\n"
        "Return only JSON.\n"
        "Rules:\n"
        "- Every edge must reference existing nodeId.\n"
        "- Use condition for branching:\n"
        "  - ifElseNode: condition must be IF/ELSE or ELSE IF <n>.\n"
        "  - classifyQuestion: condition should be one of agents[].key when possible.\n"
        "  - catch edges: use condition='catch' when connecting an error path.\n"
        "- Do not create edges to userGuide.\n"
        "- Prefer minimal edges that represent control flow; avoid connecting everything.\n"
    )

    prompt_obj = {
        "nodes": node_summaries,
        "seed_edges": seed,
        "reference_edge_patterns": reference_edge_patterns or [],
        "output_schema": {"edges": [{"source": "nodeId", "target": "nodeId", "condition": "optional"}]},
    }
    prompt = json.dumps(prompt_obj, ensure_ascii=False, indent=2)

    out = llm.generate(
        system_message=system,
        prompt=prompt,
        parse_mode="json",
        temperature=temperature,
    )
    text = getattr(out, "content", None) or ""
    parsed = parse_json_from_text(text)
    if not isinstance(parsed, dict) or not isinstance(parsed.get("edges"), list):
        raise ValueError("LLM output must be a JSON object with edges[]")

    planned_edges = _validate_edges(nodes=nodes, edges=parsed["edges"])
    workflow2 = dict(workflow)
    workflow2["edges"] = planned_edges
    return fixup_fastgpt_workflow(workflow2)
