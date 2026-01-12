import json
from typing import Any, Dict, Iterable, List, Optional, Set, Tuple

from .workflow_fixup import fixup_fastgpt_workflow


def _iter_refs(v: Any, *, node_ids: Set[str]) -> Iterable[Tuple[str, str]]:
    if isinstance(v, list):
        if len(v) == 2 and isinstance(v[0], str) and isinstance(v[1], str) and v[0] in node_ids:
            yield (v[0], v[1])
            return
        for x in v:
            yield from _iter_refs(x, node_ids=node_ids)
        return
    if isinstance(v, dict):
        for x in v.values():
            yield from _iter_refs(x, node_ids=node_ids)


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


def _collect_input_refs(n: Dict[str, Any], *, node_ids: Set[str]) -> Set[Tuple[str, str]]:
    refs: Set[Tuple[str, str]] = set()
    for inp in n.get("inputs") or []:
        if not isinstance(inp, dict):
            continue
        for src_id, src_key in _iter_refs(inp.get("value"), node_ids=node_ids):
            refs.add((src_id, src_key))
    return refs


def _extract_ifelse_variables(n: Dict[str, Any]) -> Set[Tuple[str, str]]:
    out: Set[Tuple[str, str]] = set()
    for inp in n.get("inputs") or []:
        if not isinstance(inp, dict) or inp.get("key") != "ifElseList":
            continue
        v = inp.get("value")
        if not isinstance(v, list):
            continue
        for group in v:
            if not isinstance(group, dict):
                continue
            items = group.get("list")
            if not isinstance(items, list):
                continue
            for it in items:
                if not isinstance(it, dict):
                    continue
                var = it.get("variable")
                if (
                    isinstance(var, list)
                    and len(var) == 2
                    and isinstance(var[0], str)
                    and isinstance(var[1], str)
                    and var[0].strip()
                    and var[1].strip()
                ):
                    out.add((var[0].strip(), var[1].strip()))
        break
    return out


def _infer_ifelse_branch_edges(
    *,
    nodes: List[Dict[str, Any]],
    edges: Set[Tuple[str, str, Optional[str]]],
    node_ids: Set[str],
    ignore_flow_node_types: Set[str],
) -> None:
    by_id: Dict[str, Dict[str, Any]] = {
        n.get("nodeId"): n for n in nodes if isinstance(n.get("nodeId"), str)
    }
    for n in nodes:
        if not isinstance(n, dict) or n.get("flowNodeType") != "ifElseNode":
            continue
        sid = n.get("nodeId")
        if not isinstance(sid, str) or sid not in node_ids:
            continue

        vars_ = _extract_ifelse_variables(n)
        if not vars_:
            continue

        sx, sy = _node_pos(n)
        candidates: List[Tuple[float, float, str]] = []
        candidates_if: List[Tuple[float, float, str]] = []
        candidates_else: List[Tuple[float, float, str]] = []
        for t in nodes:
            if not isinstance(t, dict):
                continue
            tid = t.get("nodeId")
            if not isinstance(tid, str) or tid not in node_ids or tid == sid:
                continue
            if t.get("flowNodeType") in ignore_flow_node_types:
                continue
            if t.get("parentNodeId"):
                continue
            tx, ty = _node_pos(t)
            if tx <= sx:
                continue
            candidates.append((tx, ty, tid))
            refs = _collect_input_refs(t, node_ids=node_ids)
            if any(v in refs for v in vars_):
                candidates_if.append((tx, ty, tid))
            else:
                candidates_else.append((tx, ty, tid))

        def _pick(cands: List[Tuple[float, float, str]]) -> Optional[str]:
            if not cands:
                return None
            cands.sort(key=lambda it: (it[0], abs(it[1] - sy), it[2]))
            return cands[0][2]

        if_id = _pick(candidates_if)
        else_id = _pick(candidates_else)
        if if_id:
            edges.add((sid, if_id, "IF"))
        if else_id and else_id != if_id:
            edges.add((sid, else_id, "ELSE"))


def infer_edges_from_nodes(
    *,
    nodes: List[Dict[str, Any]],
    connect_orphans_to_start: bool = True,
    ignore_flow_node_types: Optional[Set[str]] = None,
) -> List[Dict[str, Any]]:
    ignore_flow_node_types = ignore_flow_node_types or {"userGuide"}

    node_ids: Set[str] = set()
    for n in nodes:
        nid = n.get("nodeId") if isinstance(n, dict) else None
        if isinstance(nid, str) and nid.strip():
            node_ids.add(nid.strip())

    start_nodes = [n for n in nodes if isinstance(n, dict) and n.get("flowNodeType") == "workflowStart"]
    if len(start_nodes) != 1:
        raise ValueError(f"Expected exactly 1 workflowStart node, got {len(start_nodes)}")
    start_id = str(start_nodes[0].get("nodeId"))

    def _ignore_node(n: Dict[str, Any]) -> bool:
        return n.get("flowNodeType") in ignore_flow_node_types

    edges: Set[Tuple[str, str]] = set()
    incoming: Dict[str, Set[str]] = {}

    for n in nodes:
        if not isinstance(n, dict):
            continue
        nid = n.get("nodeId")
        if not isinstance(nid, str) or nid not in node_ids:
            continue
        if nid == start_id or _ignore_node(n):
            continue

        refs: Set[str] = set()
        for inp in n.get("inputs") or []:
            if not isinstance(inp, dict):
                continue
            for src_id, _src_key in _iter_refs(inp.get("value"), node_ids=node_ids):
                if src_id != nid:
                    refs.add(src_id)

        for src_id in sorted(refs):
            edges.add((src_id, nid, None))
            incoming.setdefault(nid, set()).add(src_id)

    if connect_orphans_to_start:
        for n in nodes:
            if not isinstance(n, dict):
                continue
            nid = n.get("nodeId")
            if not isinstance(nid, str) or nid not in node_ids:
                continue
            if nid == start_id or _ignore_node(n):
                continue
            if n.get("parentNodeId"):
                continue
            if nid not in incoming:
                edges.add((start_id, nid, None))

    out: List[Dict[str, Any]] = []
    for s, t, cond in sorted(edges):
        e: Dict[str, Any] = {"source": s, "target": t}
        if cond is not None:
            e["condition"] = cond
        out.append(e)
    return out


def infer_edges_for_workflow(
    workflow: Dict[str, Any],
    *,
    overwrite: bool = True,
    connect_orphans_to_start: bool = True,
    infer_ifelse_branches: bool = False,
    apply_fixup: bool = True,
) -> Dict[str, Any]:
    if not isinstance(workflow, dict) or not isinstance(workflow.get("nodes"), list):
        raise ValueError("workflow must be a dict with nodes[]")

    if not overwrite and isinstance(workflow.get("edges"), list) and workflow["edges"]:
        raise ValueError("workflow already has non-empty edges")

    nodes = [n for n in (workflow.get("nodes") or []) if isinstance(n, dict)]
    ignore_flow_node_types: Set[str] = {"userGuide"}

    node_ids: Set[str] = set()
    for n in nodes:
        nid = n.get("nodeId")
        if isinstance(nid, str) and nid.strip():
            node_ids.add(nid.strip())

    base_edges: List[Dict[str, Any]] = infer_edges_from_nodes(
        nodes=nodes,
        connect_orphans_to_start=connect_orphans_to_start,
        ignore_flow_node_types=ignore_flow_node_types,
    )
    edges_set: Set[Tuple[str, str, Optional[str]]] = set()
    for e in base_edges:
        if not isinstance(e, dict):
            continue
        s = e.get("source")
        t = e.get("target")
        if not isinstance(s, str) or not isinstance(t, str):
            continue
        c = e.get("condition")
        edges_set.add((s, t, c if isinstance(c, str) else None))

    if infer_ifelse_branches:
        _infer_ifelse_branch_edges(
            nodes=nodes,
            edges=edges_set,
            node_ids=node_ids,
            ignore_flow_node_types=ignore_flow_node_types,
        )

    final_edges: List[Dict[str, Any]] = []
    for s, t, cond in sorted(edges_set):
        ee: Dict[str, Any] = {"source": s, "target": t}
        if cond is not None:
            ee["condition"] = cond
        final_edges.append(ee)

    workflow["edges"] = final_edges
    return fixup_fastgpt_workflow(workflow) if apply_fixup else workflow


def dumps(obj: Any) -> str:
    return json.dumps(obj, ensure_ascii=False, indent=2)
